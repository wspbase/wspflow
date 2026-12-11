"""
Lossless import of wsplab patches (`manifest.json` + `edit.npz`, optional `patch.json`) as wspflow replace patches.

wsplab stores an edit as raw IEEE bits: for tensor i of `manifest["tensors"]`,
  form "sparse": `t{i}_idx` (flat row-major entry indices) and `t{i}_val` (new bit patterns),
  form "dense" : `t{i}_bits` (the bit patterns of every entry),
with uint32 bits for float32 tensors and uint16 bits for bfloat16/float16 tensors, plus the SHA-256 of each base and
edited tensor's raw bytes. The import keeps the bits as they are (`ReplaceDelta`) and copies both SHA-256 stamps into
the patch metadata, so `verify_patch(patch, base)` proves a byte-exact replay of the edited tensors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from .patch import ReplaceDelta, WeightPatch, _write_patch

PathLike = Union[str, Path]
_BITS = {"float32": np.uint32, "bfloat16": np.uint16, "float16": np.uint16}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_wsplab(src: PathLike, check_digests: bool = True) -> WeightPatch:
    """Read a wsplab patch directory into a `WeightPatch` of `ReplaceDelta`s (no base model needed).

    If `patch.json` lists `digests` (`manifest_sha256`, `edit_sha256`), the files must hash to them."""
    src = Path(src)
    man_p, npz_p, pj_p = src / "manifest.json", src / "edit.npz", src / "patch.json"
    for p in (man_p, npz_p):
        if not p.exists():
            raise FileNotFoundError(f"wsplab patch needs {p.name} in {src}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    info: Dict[str, Any] = json.loads(pj_p.read_text(encoding="utf-8")) if pj_p.exists() else {}
    if check_digests and info.get("digests"):
        dg = info["digests"]
        for key, p in (("manifest_sha256", man_p), ("edit_sha256", npz_p)):
            if key in dg and _sha_file(p) != dg[key]:
                raise ValueError(f"{p.name} does not match patch.json digests.{key} (file changed or corrupt)")
    fv = man.get("format_version")
    if fv not in (None, 1, 2):
        raise ValueError(f"unsupported wsplab manifest format_version {fv!r} (this importer reads 1 and 2)")

    z = np.load(npz_p, allow_pickle=False)
    deltas: Dict[str, ReplaceDelta] = {}
    base_sha, edited_sha = {}, {}
    for i, t in enumerate(man["tensors"]):
        name, dtype, shape, form = t["name"], t["dtype"], tuple(t["shape"]), t.get("form", "sparse")
        if dtype not in _BITS:
            raise ValueError(f"{name}: unsupported dtype {dtype!r} (supported: {sorted(_BITS)})")
        want = _BITS[dtype]
        if form == "sparse":
            idx, val = z[f"t{i}_idx"], z[f"t{i}_val"]
            indices = torch.from_numpy(idx.astype(np.int64))
        elif form == "dense":
            val, indices = z[f"t{i}_bits"], None
        else:
            raise ValueError(f"{name}: unknown wsplab form {form!r}")
        if val.dtype != want:
            raise ValueError(f"{name}: {dtype} bits must be stored as {np.dtype(want).name}, found {val.dtype}")
        bits = torch.from_numpy(np.ascontiguousarray(val).view(np.int32 if want is np.uint32 else np.int16).copy())
        deltas[name] = ReplaceDelta(indices, bits, shape, dtype)
        deltas[name].validate()
        if "base_sha256" in t:
            base_sha[name] = t["base_sha256"]
        if "edited_sha256" in t:
            edited_sha[name] = t["edited_sha256"]

    meta: Dict[str, str] = {"source_format": "wsplab", "wsplab_manifest_format_version": str(fv),
                            "base_sha256": json.dumps(base_sha), "edited_sha256": json.dumps(edited_sha),
                            "wsplab_manifest_sha256": _sha_file(man_p), "wsplab_edit_sha256": _sha_file(npz_p)}
    for k in ("name", "license", "attribution", "editor", "kind"):
        if info.get(k):
            meta[k if k != "name" else "wsplab_name"] = str(info[k])
    if info.get("base"):
        meta["wsplab_base"] = json.dumps(info["base"])
    if info.get("evidence"):
        meta["wsplab_evidence"] = json.dumps(info["evidence"])
    desc = info.get("description") or info.get("name") or f"wsplab patch imported from {src.name}"
    return WeightPatch.from_deltas(deltas, description=desc, metadata=meta)


def import_wsplab(src: PathLike, out_path: Optional[PathLike] = None, *, model_id: str = "",
                  base: Optional[PathLike] = None, check_digests: bool = True) -> Dict[str, Any]:
    """Convert a wsplab directory to a wspflow patch file (format v4, raw-bit replace tensors).

    `base` (a local `.safetensors` file or model dir) is optional; when given, the whole base file is checked against
    `patch.json` `base.sha256` (if a single file) and `verify_patch` replays every tensor and compares it with the
    recorded edited SHA-256. Returns a report dict."""
    from .patch import verify_patch

    wp = read_wsplab(src, check_digests=check_digests)
    wp.model_id = model_id or (str(base) if base is not None else "")
    rep: Dict[str, Any] = {"source": str(src), "tensors": len(wp.all_tensor_names()),
                           "replaced_entries": sum(d.num_entries for d in wp.replace_deltas.values())}
    if out_path is not None:
        out = _write_patch(out_path, list(wp.items()), wp.metadata, wp.model_id, wp.description)
        rep["patch"] = str(out)
        rep["patch_bytes"] = out.stat().st_size
    if base is not None:
        bp = Path(base)
        want = json.loads(wp.metadata.get("wsplab_base", "{}") or "{}").get("sha256")
        if want and bp.is_file():
            rep["base_file_sha256_ok"] = _sha_file(bp) == want
        v = verify_patch(wp, bp)
        rep["verify"] = {"ok": v["ok"], "errors": v["errors"], "warnings": v["warnings"],
                         "base_sha256_ok": {t["name"]: t.get("base_sha256_ok") for t in v["tensors"]},
                         "edited_sha256_ok": {t["name"]: t.get("edited_sha256_ok") for t in v["tensors"]}}
        rep["byte_exact_replay"] = bool(v["ok"] and all(t.get("edited_sha256_ok") for t in v["tensors"]))
    return rep
