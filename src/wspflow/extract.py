"""
Zero-disk patch extraction: diff two `.safetensors` checkpoints through byte-range reads, without downloading shards.

Sources (`open_source`):
  - a local `.safetensors` file or model directory (read with seek, never fully loaded),
  - a Hugging Face repo `org/repo[/subfolder][@revision]` (HTTP Range requests against `<endpoint>/<repo>/resolve/<rev>/...`,
    auth token from `huggingface_hub.get_token()` when available; the token is dropped on cross-host redirects),
  - a plain `http(s)://host/path/` prefix (mirrors, tests).

Only safetensors headers (a few KB to a few MB) and the byte ranges of the selected tensors are fetched. Tensors are
streamed in row chunks, so peak memory stays near `chunk_bytes` plus the extracted patch.

Storage produced per changed tensor:
  sparse   (default) SparseDelta rows or cols, float32 values; every written slot is checked bit-exact
           (`base + delta` cast back to the stored dtype must equal the edited raw bits, incl. -0.0 / NaN).
  replace  raw-bit ReplaceDelta of every entry whose bits differ (always byte-exact).
  low-rank rank-r LowRankDelta for chosen 2-D tensors, via a streamed float64 Gram matrix (two passes); the relative
           L2 error and ULP statistics of the reconstruction in the stored dtype are measured before anything is written.

Main API: `extract_patch(base, edited, output=None, ...)`, `inspect_sources(base, edited, ...)`, `open_source(ref)`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from .patch import LowRankDelta, ReplaceDelta, SparseDelta, WeightPatch, _write_patch

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"
DEFAULT_CHUNK_BYTES = 8 << 20
DEFAULT_GRAM_LIMIT = 8192  # max inner dimension for the streamed Gram matrix (n x n float64)
DEFAULT_SPARSE_LIMIT = 512 << 20  # max bytes of changed-row deltas held in memory per tensor

ELEM_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I16": 2, "U16": 2, "F16": 2,
              "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
FLOAT_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
INT_VIEW = {"BF16": torch.int16, "F16": torch.int16, "F32": torch.int32}
MAG_MASK = {"BF16": 0x7FFF, "F16": 0x7FFF, "F32": 0x7FFFFFFF}
NEG_ZERO = {"BF16": -0x8000, "F16": -0x8000, "F32": -0x80000000}


class ExtractError(RuntimeError):
    """Raised when a source cannot be read or a tensor cannot be extracted exactly as requested."""


# ---------------------------------------------------------------------------------------------------------- sources
@dataclass
class TensorInfo:
    key: str
    file: str
    dtype: str
    shape: Tuple[int, ...]
    start: int  # absolute byte offset in `file`
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 1


class Source:
    """Byte-range access to a (sharded) safetensors checkpoint."""

    ref: str = ""

    def __init__(self) -> None:
        self.bytes_fetched = 0
        self.requests = 0
        self._headers: Dict[str, Tuple[Dict[str, Any], int, Dict[str, str]]] = {}
        self._tensors: Optional[Dict[str, TensorInfo]] = None

    # subclasses implement
    def read(self, filename: str, start: int, end: int) -> bytes:  # [start, end)
        raise NotImplementedError

    def read_json(self, filename: str) -> Optional[dict]:
        raise NotImplementedError

    def list_files(self) -> List[str]:
        raise NotImplementedError

    # shared
    def header(self, filename: str) -> Tuple[Dict[str, Any], int, Dict[str, str]]:
        if filename not in self._headers:
            first = self.read(filename, 0, 8)
            if len(first) < 8:
                raise ExtractError(f"{self.ref}/{filename}: file too short for a safetensors header")
            n = struct.unpack("<Q", first[:8])[0]
            if n > 512 << 20:
                raise ExtractError(f"{self.ref}/{filename}: implausible header size {n}")
            raw = self.read(filename, 8, 8 + n)
            hdr = json.loads(raw.decode("utf-8"))
            meta = hdr.pop("__metadata__", None) or {}
            self._headers[filename] = (hdr, 8 + n, meta)
        return self._headers[filename]

    def files(self) -> List[str]:
        idx = self.read_json(INDEX_NAME)
        if idx is not None and "weight_map" in idx:
            return sorted(set(idx["weight_map"].values()))
        return self.list_files()

    def tensors(self) -> Dict[str, TensorInfo]:
        if self._tensors is None:
            out: Dict[str, TensorInfo] = {}
            for f in self.files():
                hdr, data_start, _ = self.header(f)
                for k, v in hdr.items():
                    a, b = v["data_offsets"]
                    out.setdefault(k, TensorInfo(k, f, v["dtype"], tuple(int(s) for s in v["shape"]),
                                                 data_start + int(a), data_start + int(b)))
            if not out:
                raise ExtractError(f"{self.ref}: no tensors found")
            self._tensors = out
        return self._tensors

    def metadata(self) -> Dict[str, Dict[str, str]]:
        return {f: dict(self.header(f)[2]) for f in self.files()}

    def read_rows(self, t: TensorInfo, r0: int, r1: int) -> torch.Tensor:
        """Rows [r0, r1) of a float tensor (1-D tensors: entries) in their stored dtype."""
        if t.dtype not in FLOAT_DTYPES:
            raise ExtractError(f"{t.key}: dtype {t.dtype} is not supported for extraction (bf16/fp16/fp32 only)")
        row = (t.shape[1] if len(t.shape) == 2 else 1) * ELEM_BYTES[t.dtype]
        if len(t.shape) > 2:
            row = int(math.prod(t.shape[1:])) * ELEM_BYTES[t.dtype]
        raw = self.read(t.file, t.start + r0 * row, t.start + r1 * row)
        if len(raw) != (r1 - r0) * row:
            raise ExtractError(f"{t.key}: short read ({len(raw)} of {(r1 - r0) * row} bytes)")
        flat = torch.frombuffer(bytearray(raw), dtype=INT_VIEW[t.dtype]).view(FLOAT_DTYPES[t.dtype])
        inner = tuple(t.shape[1:]) if len(t.shape) >= 2 else ()
        return flat.reshape((r1 - r0,) + inner)


class LocalSource(Source):
    def __init__(self, path: Union[str, Path]):
        super().__init__()
        self.path = Path(path)
        self.ref = str(self.path)
        if not self.path.exists():
            raise ExtractError(f"local source not found: {self.path}")

    def _file(self, filename: str) -> Path:
        return self.path if self.path.is_file() else self.path / filename

    def read(self, filename: str, start: int, end: int) -> bytes:
        with open(self._file(filename), "rb") as f:
            f.seek(start)
            data = f.read(max(0, end - start))
        self.bytes_fetched += len(data)
        self.requests += 1
        return data

    def read_json(self, filename: str) -> Optional[dict]:
        if self.path.is_file():
            return None
        p = self.path / filename
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def list_files(self) -> List[str]:
        if self.path.is_file():
            return [self.path.name]
        fs = sorted(p.name for p in self.path.glob("*.safetensors") if not p.name.startswith("._"))
        if not fs:
            raise ExtractError(f"no .safetensors files in {self.path}")
        return fs


class _StripAuthOnCrossHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


class HttpSource(Source):
    """Byte ranges over HTTP. `base_url` ends with '/', files are resolved relative to it."""

    def __init__(self, base_url: str, token: Optional[str] = None, ref: str = "", timeout: float = 60.0, retries: int = 3):
        super().__init__()
        self.base_url = base_url if base_url.endswith("/") else base_url + "/"
        self.ref = ref or self.base_url
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self._opener = urllib.request.build_opener(_StripAuthOnCrossHost())

    def _request(self, filename: str, rng: Optional[Tuple[int, int]] = None):
        url = self.base_url + urllib.parse.quote(filename)
        headers = {"User-Agent": "wspflow-extract"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if rng is not None:
            headers["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
        last: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                self.requests += 1
                return self._opener.open(urllib.request.Request(url, headers=headers), timeout=self.timeout)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            time.sleep(0.5 * (attempt + 1))
        raise ExtractError(f"{url}: request failed after {self.retries} attempts: {last}")

    def read(self, filename: str, start: int, end: int) -> bytes:
        if end <= start:
            return b""
        try:
            resp = self._request(filename, (start, end))
        except urllib.error.HTTPError as e:
            raise ExtractError(f"{self.ref}/{filename}: HTTP {e.code} ({'gated or private repo: log in with `hf auth login`' if e.code in (401, 403) else e.reason})") from None
        with resp:
            if resp.status == 206:
                data = resp.read()
            else:  # server ignored Range: read only the prefix we need, then drop the connection
                data = resp.read(end)[start:end]
        self.bytes_fetched += len(data)
        return data

    def read_json(self, filename: str) -> Optional[dict]:
        try:
            resp = self._request(filename)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise ExtractError(f"{self.ref}/{filename}: HTTP {e.code}") from None
        with resp:
            data = resp.read()
        self.bytes_fetched += len(data)
        return json.loads(data.decode("utf-8"))

    def list_files(self) -> List[str]:
        return [SINGLE_NAME]


def _default_token() -> Optional[str]:
    try:
        from huggingface_hub import get_token  # type: ignore

        return get_token()
    except Exception:
        try:
            from huggingface_hub import HfFolder  # type: ignore

            return HfFolder.get_token()
        except Exception:
            return None


def _endpoint(endpoint: Optional[str]) -> str:
    if endpoint:
        return endpoint.rstrip("/")
    try:
        from huggingface_hub import constants  # type: ignore

        return str(constants.ENDPOINT).rstrip("/")
    except Exception:
        return "https://huggingface.co"


def parse_repo_ref(ref: str) -> Tuple[str, str, str]:
    """`org/repo[/subfolder][@revision]` -> (repo_id, subfolder, revision). A `::subfolder` suffix is also accepted."""
    s = ref.strip()
    rev = "main"
    sub = ""
    if "::" in s:
        s, sub = s.split("::", 1)
    if "@" in s:
        s, rev = s.rsplit("@", 1)
        if ":" in rev:  # `repo@rev:path/file` (provenance strings): keep the revision only
            rev, extra = rev.split(":", 1)
            sub = sub or str(Path(extra).parent).replace("\\", "/").strip(".")
    parts = [p for p in s.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ExtractError(f"not a Hugging Face repo reference: {ref!r}")
    repo = f"{parts[0]}/{parts[1]}"
    if len(parts) > 2:
        sub = "/".join(parts[2:]) + ("/" + sub if sub else "")
    return repo, sub.strip("/"), rev


def open_source(ref: Union[str, Path, Source], token: Optional[Union[str, bool]] = None, endpoint: Optional[str] = None) -> Source:
    """Local path, `http(s)://` prefix, or HF repo reference -> `Source`. `token=False` disables auth."""
    if isinstance(ref, Source):
        return ref
    s = str(ref)
    if Path(s).exists():
        return LocalSource(s)
    tok = None if token is False else (token if isinstance(token, str) else _default_token())
    if s.startswith(("http://", "https://")) and "huggingface.co/" not in s:
        return HttpSource(s, token=tok, ref=s)
    if s.startswith(("https://huggingface.co/", "http://huggingface.co/")):
        s = s.split("huggingface.co/", 1)[1]
        for marker in ("/resolve/", "/tree/", "/blob/"):
            if marker in s:
                head, tail = s.split(marker, 1)
                rev, _, sub = tail.partition("/")
                s = f"{head}{'/' + sub if sub else ''}@{rev}"
                break
    repo, sub, rev = parse_repo_ref(s)
    url = f"{_endpoint(endpoint)}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{(sub + '/') if sub else ''}"
    return HttpSource(url, token=tok, ref=f"{repo}{'/' + sub if sub else ''}@{rev}")


# ---------------------------------------------------------------------------------------------------------- helpers
def _select(keys: Sequence[str], patterns: Optional[Sequence[str]]) -> List[str]:
    if not patterns:
        return sorted(keys)
    out = [k for k in keys if any(fnmatch.fnmatchcase(k, p) or k == p or k.endswith("." + p) for p in patterns)]
    return sorted(out)


def _rows_per_chunk(t: TensorInfo, chunk_bytes: int) -> Tuple[int, int]:
    rows = t.shape[0] if t.shape else 1
    row_bytes = max(1, t.nbytes // max(rows, 1))
    return rows, max(1, chunk_bytes // row_bytes)


def _ordinal(bits: torch.Tensor, dtype: str) -> torch.Tensor:
    """Monotone integer ordering of IEEE bit patterns (+0 and -0 both map to 0) for ULP distances."""
    b = bits.to(torch.int64)
    mag = b & MAG_MASK[dtype]
    return torch.where(b < 0, -mag, mag)


def _sample_offsets(nbytes: int, n: int, width: int) -> List[Tuple[int, int]]:
    if nbytes <= n * width:
        return [(0, nbytes)]
    step = (nbytes - width) / max(n - 1, 1)
    return [(int(i * step), int(i * step) + width) for i in range(n)]


# ---------------------------------------------------------------------------------------------------------- inspect
def inspect_sources(base: Union[str, Path, Source], edited: Union[str, Path, Source], *, tensors: Optional[Sequence[str]] = None,
                    sample: int = 0, sample_bytes: int = 4096, token: Optional[Union[str, bool]] = None,
                    endpoint: Optional[str] = None) -> Dict[str, Any]:
    """Header-level comparison of two checkpoints; with `sample > 0` also compare `sample` evenly spaced byte windows
    of every selected common tensor (a cheap screen: 'same_in_sample' is not a proof of equality)."""
    sb, se = open_source(base, token, endpoint), open_source(edited, token, endpoint)
    tb, te = sb.tensors(), se.tensors()
    common = sorted(set(tb) & set(te))
    sel = _select(common, tensors)
    rep: Dict[str, Any] = {
        "base": sb.ref, "edited": se.ref,
        "base_tensors": len(tb), "edited_tensors": len(te),
        "base_params": sum(t.numel for t in tb.values()), "base_bytes": sum(t.nbytes for t in tb.values()),
        "only_in_base": sorted(set(tb) - set(te))[:50], "only_in_edited": sorted(set(te) - set(tb))[:50],
        "n_only_in_base": len(set(tb) - set(te)), "n_only_in_edited": len(set(te) - set(tb)),
        "mismatched": [], "selected": len(sel), "sampled": [],
    }
    for k in sel:
        a, b = tb[k], te[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            rep["mismatched"].append({"key": k, "base": [a.dtype, list(a.shape)], "edited": [b.dtype, list(b.shape)]})
    if sample > 0:
        for k in sel:
            a, b = tb[k], te[k]
            if a.shape != b.shape or a.dtype != b.dtype:
                continue
            same = True
            for lo, hi in _sample_offsets(a.nbytes, sample, sample_bytes):
                if sb.read(a.file, a.start + lo, a.start + hi) != se.read(b.file, b.start + lo, b.start + hi):
                    same = False
                    break
            rep["sampled"].append({"key": k, "dtype": a.dtype, "shape": list(a.shape),
                                   "status": "same_in_sample" if same else "differs"})
        rep["sample_differs"] = [r["key"] for r in rep["sampled"] if r["status"] == "differs"]
    rep["bytes_fetched"] = {"base": sb.bytes_fetched, "edited": se.bytes_fetched}
    rep["requests"] = {"base": sb.requests, "edited": se.requests}
    return rep


# ---------------------------------------------------------------------------------------------------------- extract
def _stream_pair(sb: Source, se: Source, a: TensorInfo, b: TensorInfo, chunk_bytes: int) -> Iterator[Tuple[int, torch.Tensor, torch.Tensor]]:
    rows, step = _rows_per_chunk(a, chunk_bytes)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        if not a.shape:  # scalar
            yield 0, sb.read_rows(a, 0, 1).reshape(1), se.read_rows(b, 0, 1).reshape(1)
            return
        yield r0, sb.read_rows(a, r0, r1), se.read_rows(b, r0, r1)


def _extract_sparse_or_replace(sb, se, a: TensorInfo, b: TensorInfo, mode: str, chunk_bytes: int, sparse_limit: int):
    """One streaming pass. Returns (delta or None, info dict, base_sha, edited_sha)."""
    dt = a.dtype
    iv = INT_VIEW[dt]
    hb, he = hashlib.sha256(), hashlib.sha256()
    two_d = len(a.shape) == 2
    ncol = a.shape[1] if two_d else a.numel // (a.shape[0] if a.shape else 1)
    row_deltas: Dict[int, torch.Tensor] = {}
    held = 0
    col_changed = torch.zeros(ncol, dtype=torch.bool)
    col_unsafe = torch.zeros(ncol, dtype=torch.bool)  # base -0.0 / NaN outside changed rows: cols form would flip it
    rep_idx: List[torch.Tensor] = []
    rep_bits: List[torch.Tensor] = []
    row_mismatch = 0
    n_changed = 0
    for r0, bt, et in _stream_pair(sb, se, a, b, chunk_bytes):
        hb.update(bt.contiguous().view(torch.uint8).numpy().tobytes())
        he.update(et.contiguous().view(torch.uint8).numpy().tobytes())
        bb = bt.reshape(bt.shape[0], -1).view(iv)
        eb = et.reshape(et.shape[0], -1).view(iv)
        diff = bb != eb
        n_changed += int(diff.sum())
        if mode == "replace":
            nz = torch.nonzero(diff.reshape(-1), as_tuple=False).flatten()
            if nz.numel():
                rep_idx.append(nz + r0 * bb.shape[1])
                rep_bits.append(eb.reshape(-1)[nz].clone())
            continue
        changed_rows = diff.any(dim=1)
        col_changed |= diff.any(dim=0)
        unsafe = (bb == NEG_ZERO[dt]) | torch.isnan(bt.reshape(bb.shape).float())
        col_unsafe |= (unsafe & ~changed_rows.unsqueeze(1)).any(dim=0)
        for i in torch.nonzero(changed_rows, as_tuple=False).flatten().tolist():
            base_row = bt.reshape(bb.shape)[i].float()
            d = et.reshape(bb.shape)[i].float() - base_row
            rec = (base_row + d * 1.0).to(FLOAT_DTYPES[dt]).view(iv)
            if not torch.equal(rec, eb[i]):
                row_mismatch += int((rec != eb[i]).sum())
            row_deltas[r0 + i] = d
            held += d.numel() * 4
            if held > sparse_limit:
                raise ExtractError(f"{a.key}: more than {sparse_limit >> 20} MB of changed rows; use --low-rank or --replace")
    info: Dict[str, Any] = {"changed_entries": n_changed}
    if n_changed == 0:
        return None, info, hb.hexdigest(), he.hexdigest()
    if mode == "replace":
        rd = ReplaceDelta(torch.cat(rep_idx), torch.cat(rep_bits), a.shape,
                          {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}[dt])
        info.update({"storage": "replace", "exact": True})
        return rd, info, hb.hexdigest(), he.hexdigest()
    if row_mismatch:
        info.update({"exact": False, "mismatched_entries": row_mismatch})
        return None, info, hb.hexdigest(), he.hexdigest()
    rows = sorted(row_deltas)
    if not two_d:  # 1-D / scalar / >2-D tensors: dense delta, which also rewrites every unchanged entry as base + 0
        if bool(col_unsafe.any()):
            info.update({"exact": False, "mismatched_entries": int(col_unsafe.sum())})
            return None, info, hb.hexdigest(), he.hexdigest()
        dense = torch.zeros(a.numel, dtype=torch.float32)
        for r in rows:
            dense[r * ncol:(r + 1) * ncol] = row_deltas[r].reshape(-1)
        info.update({"storage": "dense", "exact": True})
        return dense.reshape(a.shape), info, hb.hexdigest(), he.hexdigest()
    cols = torch.nonzero(col_changed, as_tuple=False).flatten()
    nrow = a.shape[0]
    row_cost = len(rows) * ncol
    col_cost = int(cols.numel()) * nrow
    vals = torch.stack([row_deltas[r] for r in rows])
    if col_cost < row_cost and not bool(col_unsafe[cols].any()):
        full = torch.zeros((nrow, int(cols.numel())), dtype=torch.float32)
        full[torch.tensor(rows)] = vals[:, cols]
        sd = SparseDelta("cols", cols, full, a.shape)
    else:
        sd = SparseDelta("rows", torch.tensor(rows, dtype=torch.int64), vals, a.shape)
    info.update({"storage": f"sparse_{sd.kind}", "exact": True, "rows": len(rows), "cols": int(cols.numel())})
    return sd, info, hb.hexdigest(), he.hexdigest()


def _extract_lowrank(sb, se, a: TensorInfo, b: TensorInfo, rank: int, chunk_bytes: int, gram_limit: int):
    """Two streaming passes: (1) float64 Gram G = sum dC^T dC, (2) U = dC V / s plus reconstruction statistics."""
    if len(a.shape) != 2:
        raise ExtractError(f"{a.key}: low-rank extraction needs a 2-D tensor, got shape {a.shape}")
    m, n = a.shape
    if n > gram_limit:
        raise ExtractError(f"{a.key}: inner dimension {n} exceeds the Gram limit {gram_limit} (raise gram_limit)")
    dt = a.dtype
    iv = INT_VIEW[dt]
    hb, he = hashlib.sha256(), hashlib.sha256()
    G = torch.zeros((n, n), dtype=torch.float64)
    tot2 = 0.0
    for _, bt, et in _stream_pair(sb, se, a, b, chunk_bytes):
        hb.update(bt.contiguous().view(torch.uint8).numpy().tobytes())
        he.update(et.contiguous().view(torch.uint8).numpy().tobytes())
        d = et.double() - bt.double()
        G += d.T @ d
        tot2 += float((d * d).sum())
    if tot2 == 0.0:
        return None, {"changed_entries": 0}, hb.hexdigest(), he.hexdigest()
    evals, evecs = torch.linalg.eigh(G)
    order = torch.argsort(evals, descending=True)
    r = max(1, min(int(rank), n))
    lam = evals[order[:r]].clamp_min(0.0)
    V = evecs[:, order[:r]]  # [n, r]
    s = lam.sqrt()
    keep = s > s.max() * 1e-12
    V, s = V[:, keep], s[keep]
    U_parts: List[torch.Tensor] = []
    err2 = 0.0
    exact = within1 = total = changed = 0
    max_ulp = 0
    s32, Vt32 = s.float(), V.float().T.contiguous()
    for _, bt, et in _stream_pair(sb, se, a, b, chunk_bytes):
        d = et.double() - bt.double()
        Uf = ((d @ V) / s).float()
        U_parts.append(Uf)
        # reconstruction exactly as LowRankDelta.to_dense() computes it from the stored float32 factors
        Rf = ((Uf.double() * s32.double()) @ Vt32.double()).float()
        err2 += float(((d - Rf.double()) ** 2).sum())
        rec = (bt.float() + Rf).to(FLOAT_DTYPES[dt]).view(iv)
        eb = et.view(iv)
        ulp = (_ordinal(rec, dt) - _ordinal(eb, dt)).abs()
        exact += int((rec == eb).sum())
        within1 += int((ulp <= 1).sum())
        max_ulp = max(max_ulp, int(ulp.max()))
        changed += int((bt.view(iv) != eb).sum())
        total += eb.numel()
    U = torch.cat(U_parts)
    lr = LowRankDelta(U, s32, Vt32, rel_error=math.sqrt(err2 / tot2))
    info = {"storage": "lowrank", "rank": lr.rank, "changed_entries": changed, "rel_l2_error": lr.rel_error,
            "exact_match_pct": 100.0 * exact / total, "within_1ulp_pct": 100.0 * within1 / total, "max_ulp": max_ulp,
            "exact": exact == total}
    return lr, info, hb.hexdigest(), he.hexdigest()


def extract_patch(
    base: Union[str, Path, Source],
    edited: Union[str, Path, Source],
    output: Optional[Union[str, Path]] = None,
    *,
    tensors: Optional[Sequence[str]] = None,
    mode: str = "sparse",
    low_rank: Optional[int] = None,
    low_rank_tensors: Optional[Sequence[str]] = None,
    max_rel_error: Optional[float] = None,
    inspect_only: bool = False,
    sample: int = 0,
    sample_bytes: int = 4096,
    token: Optional[Union[str, bool]] = None,
    endpoint: Optional[str] = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    gram_limit: int = DEFAULT_GRAM_LIMIT,
    sparse_limit: int = DEFAULT_SPARSE_LIMIT,
    strict: bool = True,
    model_id: Optional[str] = None,
    description: str = "",
) -> Dict[str, Any]:
    """
    Diff `edited` against `base` through byte ranges and (unless `inspect_only`) build a wspflow patch.

    `tensors`: fnmatch patterns or exact keys (default: every common tensor; each selected tensor is streamed once,
    so narrow this for large models). `mode`: "sparse" (exact rows/cols, verified bit-exact) or "replace" (raw bits).
    `low_rank=r` turns the 2-D tensors matching `low_rank_tensors` (default: all selected 2-D tensors) into rank-r
    `LowRankDelta`s; `max_rel_error` rejects a low-rank tensor whose relative L2 error exceeds it.
    Returns a JSON-able report; `report["patch"]` holds the `WeightPatch` (not JSON-able) when one was built.
    With `strict=True` a tensor that cannot be stored exactly in sparse mode raises; otherwise it is skipped and listed.
    """
    if mode not in ("sparse", "replace"):
        raise ValueError("mode must be 'sparse' or 'replace'")
    t0 = time.time()
    sb, se = open_source(base, token, endpoint), open_source(edited, token, endpoint)
    if inspect_only:
        return inspect_sources(sb, se, tensors=tensors, sample=sample, sample_bytes=sample_bytes)
    tb, te = sb.tensors(), se.tensors()
    sel = _select(sorted(set(tb) & set(te)), tensors)
    if not sel:
        raise ExtractError("no common tensors match the selection")
    lr_sel = set(_select(sel, low_rank_tensors)) if low_rank else set()
    wp = WeightPatch(deltas={}, model_id=model_id or sb.ref, description=description)
    rows: List[Dict[str, Any]] = []
    base_sha: Dict[str, str] = {}
    edited_sha: Dict[str, str] = {}
    skipped: List[str] = []
    for k in sel:
        a, b = tb[k], te[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ExtractError(f"{k}: base {a.dtype}{list(a.shape)} vs edited {b.dtype}{list(b.shape)}")
        if a.dtype not in FLOAT_DTYPES:
            if sb.read(a.file, a.start, a.end) != se.read(b.file, b.start, b.end):
                raise ExtractError(f"{k}: changed tensor with unsupported dtype {a.dtype}")
            continue
        if k in lr_sel and len(a.shape) == 2:
            d, info, hb, he = _extract_lowrank(sb, se, a, b, int(low_rank), chunk_bytes, gram_limit)
            if d is not None and max_rel_error is not None and info["rel_l2_error"] > max_rel_error:
                raise ExtractError(f"{k}: rank-{low_rank} relative L2 error {info['rel_l2_error']:.3g} > {max_rel_error}")
        else:
            d, info, hb, he = _extract_sparse_or_replace(sb, se, a, b, mode, chunk_bytes, sparse_limit)
            if d is None and info.get("exact") is False:
                msg = (f"{k}: {info['mismatched_entries']} entries are not reproducible as float32 deltas in {a.dtype} "
                       "(e.g. -0.0 or NaN payloads); use mode='replace' (--replace)")
                if strict:
                    raise ExtractError(msg)
                skipped.append(k)
                rows.append({"key": k, "dtype": a.dtype, "shape": list(a.shape), "skipped": msg})
                continue
        if d is None:
            continue
        wp.set(k, d)
        base_sha[k], edited_sha[k] = hb, he
        rows.append({"key": k, "dtype": a.dtype, "shape": list(a.shape), **info})
    report: Dict[str, Any] = {"base": sb.ref, "edited": se.ref, "selected_tensors": len(sel), "changed_tensors": len(rows) - len(skipped),
                              "skipped": skipped, "tensors": rows}
    if wp.all_tensor_names():
        wp.metadata.update({"base_sha256": json.dumps(base_sha), "edited_sha256": json.dumps(edited_sha),
                            "extract_source": se.ref, "extract_mode": mode + (f"+lowrank{low_rank}" if low_rank else "")})
        report["patch"] = wp
        if output is not None:
            out = _write_patch(output, list(wp.items()), wp.metadata, wp.model_id, wp.description)
            report["saved"] = str(out)
            report["patch_bytes"] = out.stat().st_size
    report["bytes_fetched"] = {"base": sb.bytes_fetched, "edited": se.bytes_fetched}
    report["requests"] = {"base": sb.requests, "edited": se.requests}
    report["seconds"] = round(time.time() - t0, 3)
    return report


def read_header_info(ref: Union[str, Path, Source], token: Optional[Union[str, bool]] = None,
                     endpoint: Optional[str] = None) -> Dict[str, Any]:
    """Header-only summary of a checkpoint: tensor count, parameter count, data bytes, dtype mix, bytes fetched."""
    s = open_source(ref, token, endpoint)
    ts = s.tensors()
    by_dtype: Dict[str, int] = {}
    for t in ts.values():
        by_dtype[t.dtype] = by_dtype.get(t.dtype, 0) + t.numel
    return {"ref": s.ref, "files": s.files(), "tensors": len(ts), "params": sum(t.numel for t in ts.values()),
            "data_bytes": sum(t.nbytes for t in ts.values()), "params_by_dtype": by_dtype,
            "shapes": {k: [t.dtype, list(t.shape)] for k, t in ts.items()},
            "bytes_fetched": s.bytes_fetched, "requests": s.requests}
