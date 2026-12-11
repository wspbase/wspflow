"""
Lazy, header-first access to Hugging Face `.safetensors` checkpoints (single file, sharded dir, or HF repo id).

Nothing here loads a full model: keys/shapes/dtypes come from the safetensors JSON headers, and tensors
(or individual rows/columns) are read on demand through memory-mapped `safe_open` slices.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
from safetensors import safe_open

ST_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32,
    "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
}


def resolve_param_key(patch_key: str, target_keys: Union[Set[str], Iterable[str]]) -> Optional[str]:
    """Map a patch tensor name onto a target key set, bridging common HF prefix differences
    (`model.layers.N` <-> `model.language_model.layers.N` <-> `language_model.model.layers.N`)."""
    keys = target_keys if isinstance(target_keys, (set, frozenset, dict)) else set(target_keys)
    if patch_key in keys:
        return patch_key
    prefixes = ("model.language_model.", "language_model.model.", "model.")
    for p in prefixes:
        if patch_key.startswith(p):
            core = patch_key[len(p):]
            for q in prefixes:
                if q != p and (q + core) in keys:
                    return q + core
            break
    return None


def resolve_model_dir(model: Union[str, Path], allow_patterns: Optional[Sequence[str]] = None) -> Path:
    """Local dir/file -> Path. Otherwise treat as HF repo id: use the local HF cache first (offline),
    then fall back to downloading. `allow_patterns` limits what gets downloaded."""
    p = Path(str(model))
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    pats = list(allow_patterns) if allow_patterns else None
    try:
        return Path(snapshot_download(repo_id=str(model), allow_patterns=pats, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=str(model), allow_patterns=pats))


def read_safetensors_header(path: Union[str, Path]) -> Tuple[Dict[str, dict], int]:
    """Return (header_dict_without___metadata__, data_start_offset)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + n


class Checkpoint:
    """Key -> shard index over a `.safetensors` file or a (sharded) model directory."""

    def __init__(self, source: Union[str, Path]):
        root = Path(str(source))
        if root.is_file():
            files = [root]
        else:
            files = sorted(p for p in root.glob("*.safetensors") if not p.name.startswith("._"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found at {root}")
        self.root = root
        self.files = files
        self._key_file: Dict[str, Path] = {}
        self._headers: Dict[Path, Tuple[Dict[str, dict], int]] = {}
        for f in files:
            hdr, _ = self._header(f)
            for k in hdr:
                self._key_file.setdefault(k, f)

    @classmethod
    def from_model(cls, model: Union[str, Path]) -> "Checkpoint":
        return cls(resolve_model_dir(model, allow_patterns=["*.safetensors", "*.json"]))

    def _header(self, f: Path) -> Tuple[Dict[str, dict], int]:
        if f not in self._headers:
            self._headers[f] = read_safetensors_header(f)
        return self._headers[f]

    def keys(self) -> Set[str]:
        return set(self._key_file)

    def resolve(self, name: str) -> Optional[str]:
        return resolve_param_key(name, self._key_file)

    def file_of(self, key: str) -> Path:
        return self._key_file[key]

    def shape(self, key: str) -> Tuple[int, ...]:
        return tuple(self._header(self._key_file[key])[0][key]["shape"])

    def dtype(self, key: str) -> torch.dtype:
        return ST_DTYPES[self._header(self._key_file[key])[0][key]["dtype"]]

    def get(self, key: str) -> torch.Tensor:
        with safe_open(str(self._key_file[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def get_rows(self, key: str, rows: Sequence[int]) -> torch.Tensor:
        with safe_open(str(self._key_file[key]), framework="pt", device="cpu") as f:
            s = f.get_slice(key)
            return torch.cat([s[int(i): int(i) + 1] for i in rows], dim=0) if len(rows) else torch.empty(0)

    def get_cols(self, key: str, cols: Sequence[int]) -> torch.Tensor:
        with safe_open(str(self._key_file[key]), framework="pt", device="cpu") as f:
            s = f.get_slice(key)
            return torch.cat([s[:, int(j): int(j) + 1] for j in cols], dim=1) if len(cols) else torch.empty(0)

    def tensor_sha256(self, key: str) -> str:
        """SHA-256 of the raw stored bytes of one tensor (dtype-exact, read straight from the file)."""
        f = self._key_file[key]
        hdr, start = self._header(f)
        a, b = hdr[key]["data_offsets"]
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            fh.seek(start + a)
            remaining = b - a
            while remaining > 0:
                chunk = fh.read(min(remaining, 1 << 24))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
        return h.hexdigest()

    # ---- helpers used by audit / simulators -------------------------------------------------
    def find_unembedding_key(self) -> Optional[str]:
        ks = self.keys()
        for cand in sorted(ks, key=len):
            if cand.endswith("lm_head.weight"):
                return cand
        emb = [k for k in ks if k.endswith("embed_tokens.weight") and not _is_vision(k)]
        return min(emb, key=len) if emb else None

    def find_final_norm_key(self) -> Optional[str]:
        cands = [k for k in self.keys() if k.endswith("norm.weight") and ".layers." not in k
                 and not _is_vision(k) and "mtp" not in k and len(self.shape(k)) == 1]
        return min(cands, key=len) if cands else None

    def config(self) -> dict:
        root = self.root if self.root.is_dir() else self.root.parent
        p = root / "config.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _is_vision(key: str) -> bool:
    k = key.lower()
    return any(s in k for s in ("visual", "vision", "vit.", "image"))


def file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


OFFSET_NORM_MODEL_TYPES = ("gemma", "qwen3_next", "qwen3_5")


def norm_gain(weight: torch.Tensor, convention: str = "auto", model_type: str = "") -> torch.Tensor:
    """Effective RMSNorm gain. 'offset' => (1 + w) (Gemma, Qwen3-Next, Qwen3.5), 'plain' => w (Llama/Qwen2/Mistral).
    'auto' uses the config model_type when known, else the value heuristic |mean(w)| < 0.5 => offset."""
    w = weight.detach().float()
    if convention == "auto":
        mt = (model_type or "").lower()
        if mt:
            convention = "offset" if mt.startswith(OFFSET_NORM_MODEL_TYPES) else "plain"
        else:
            convention = "offset" if abs(float(w.mean())) < 0.5 else "plain"
    if convention == "offset":
        return 1.0 + w
    if convention == "plain":
        return w
    raise ValueError(f"Unknown norm convention: {convention}")


def model_type_of(cfg: dict) -> str:
    mt = str(cfg.get("model_type", ""))
    tc = cfg.get("text_config") or {}
    return str(tc.get("model_type", mt)) or mt
