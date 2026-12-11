"""
Transactional `.safetensors` delta patches.

Storage kinds per tensor (all float32, all pickle-free standard safetensors):
  - dense    : the full delta tensor
  - sparse   : row- or column-indexed slices (lossless; a 1-neuron edit of a 44 MB fp32 matrix -> ~13 KB)
  - lowrank  : SVD factors U [m,r], S [r], Vt [r,n] (exact within `lowrank_tol`, or explicitly truncated)
  - replace  : raw-bit replacement, not a delta: flat entry indices + the exact IEEE bit patterns of the new values
               (uint16 for bfloat16/float16, uint32 for float32). Replays an edited checkpoint byte for byte,
               including -0.0, NaN payloads and 1-ULP edits that additive float32 deltas cannot express.

Files written without low-rank or replace tensors use the `wspflow-delta-safetensors-v2` format (readable by
wspflow 0.2); files containing low-rank tensors are tagged `-v3`, files containing replace tensors `-v4`.

Main API:
  save_patch / load_patch / apply_patch / patched (context manager) / verify_patch / diff_checkpoints /
  stamp_patch / apply_to_hf_model / from_pretrained_patched / parse_hf_reference
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

from ._shards import Checkpoint, resolve_model_dir, resolve_param_key

ROW_IDX_SUFFIX = ".__wsp_rows_idx"
ROW_VAL_SUFFIX = ".__wsp_rows_val"
COL_IDX_SUFFIX = ".__wsp_cols_idx"
COL_VAL_SUFFIX = ".__wsp_cols_val"
LR_U_SUFFIX = ".__wsp_lr_U"
LR_S_SUFFIX = ".__wsp_lr_S"
LR_VT_SUFFIX = ".__wsp_lr_Vt"
REP_IDX_SUFFIX = ".__wsp_rep_idx"
REP_BITS_SUFFIX = ".__wsp_rep_bits"
DEFAULT_PATCH_FILENAME = "patch.safetensors"
FORMAT_V2 = "wspflow-delta-safetensors-v2"
FORMAT_V3 = "wspflow-delta-safetensors-v3"
FORMAT_V4 = "wspflow-delta-safetensors-v4"
COMPRESSION_MODES = ("auto", "sparse", "lowrank", "dense")
DIFF_MODES = COMPRESSION_MODES + ("replace",)
_FLOAT_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_INT_VIEW = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}
_UINT_OF = {torch.bfloat16: torch.uint16, torch.float16: torch.uint16, torch.float32: torch.uint32}


def tensor_bytes_sha256(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw little-endian bytes (equals `Checkpoint.tensor_sha256` and `numpy.tobytes()` hashes)."""
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
DEFAULT_LOWRANK_TOL = 1e-6


# ----------------------------------------------------------------------------------------------
# Delta containers
# ----------------------------------------------------------------------------------------------
@dataclass
class SparseDelta:
    """Row-sparse (`kind="rows"`, values [k, in_dim]) or column-sparse (`kind="cols"`, values [out_dim, k]) delta."""

    kind: str
    indices: torch.Tensor
    values: torch.Tensor
    shape: Tuple[int, int]

    def __post_init__(self):
        if self.kind not in ("rows", "cols"):
            raise ValueError(f"Unknown sparse kind: {self.kind}")
        self.indices = self.indices.detach().to(torch.int64).flatten().cpu().contiguous()
        self.values = self.values.detach().float().cpu().contiguous()
        self.shape = tuple(int(s) for s in self.shape)
        k = self.indices.numel()
        exp = (k, self.shape[1]) if self.kind == "rows" else (self.shape[0], k)
        if tuple(self.values.shape) != exp:
            raise ValueError(f"SparseDelta values shape {tuple(self.values.shape)} != expected {exp}")

    def validate(self) -> None:
        lim = self.shape[0] if self.kind == "rows" else self.shape[1]
        if self.indices.numel():
            if int(self.indices.min()) < 0 or int(self.indices.max()) >= lim:
                raise ValueError(f"SparseDelta indices out of range [0, {lim})")
            if torch.unique(self.indices).numel() != self.indices.numel():
                raise ValueError("SparseDelta indices contain duplicates")
        if not torch.isfinite(self.values).all():
            raise ValueError("SparseDelta contains non-finite values")

    def to_dense(self) -> torch.Tensor:
        out = torch.zeros(self.shape, dtype=torch.float32)
        if self.kind == "rows":
            out[self.indices] = self.values
        else:
            out[:, self.indices] = self.values
        return out

    def apply_inplace(self, target: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Return `target + alpha * delta` as a new float32 CPU tensor (name kept for 0.2 compatibility)."""
        out = target.detach().float().cpu().clone()
        if tuple(out.shape) != tuple(self.shape):
            raise ValueError(f"Shape mismatch: expected {self.shape}, got {tuple(out.shape)}")
        if self.kind == "rows":
            out[self.indices] = _add(out[self.indices], self.values, alpha)
        else:
            out[:, self.indices] = _add(out[:, self.indices], self.values, alpha)
        return out

    def scaled(self, alpha: float) -> "SparseDelta":
        return SparseDelta(self.kind, self.indices.clone(), self.values * float(alpha), self.shape)

    @property
    def num_nonzero_fp32(self) -> int:
        return int((self.values.abs() > 1e-7).sum().item())

    @property
    def num_nonzero_bf16(self) -> int:
        return int((self.values.to(torch.bfloat16) != 0).sum().item())

    @property
    def norm(self) -> float:
        return float(self.values.norm().item())

    @property
    def nbytes(self) -> int:
        return self.values.numel() * 4 + self.indices.numel() * 8


@dataclass
class LowRankDelta:
    """Low-rank delta `ΔW = U @ diag(S) @ Vt` with U [m, r], S [r], Vt [r, n]."""

    U: torch.Tensor
    S: torch.Tensor
    Vt: torch.Tensor
    rel_error: float = 0.0  # ||ΔW - U S Vt||_F / ||ΔW||_F at compression time

    def __post_init__(self):
        self.U = self.U.detach().float().cpu().contiguous()
        self.S = self.S.detach().float().cpu().flatten().contiguous()
        self.Vt = self.Vt.detach().float().cpu().contiguous()
        r = self.S.numel()
        if self.U.ndim != 2 or self.Vt.ndim != 2 or self.U.shape[1] != r or self.Vt.shape[0] != r:
            raise ValueError(f"LowRankDelta factor shapes inconsistent: U{tuple(self.U.shape)} S{(r,)} Vt{tuple(self.Vt.shape)}")

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.U.shape[0]), int(self.Vt.shape[1]))

    @property
    def rank(self) -> int:
        return int(self.S.numel())

    def to_dense(self) -> torch.Tensor:
        return ((self.U.double() * self.S.double()) @ self.Vt.double()).float()

    def apply_inplace(self, target: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        out = target.detach().float().cpu()
        if tuple(out.shape) != self.shape:
            raise ValueError(f"Shape mismatch: expected {self.shape}, got {tuple(out.shape)}")
        return _add(out, self.to_dense(), alpha)

    def scaled(self, alpha: float) -> "LowRankDelta":
        return LowRankDelta(self.U.clone(), self.S * float(alpha), self.Vt.clone(), self.rel_error)

    def validate(self) -> None:
        for t in (self.U, self.S, self.Vt):
            if not torch.isfinite(t).all():
                raise ValueError("LowRankDelta contains non-finite values")

    @property
    def num_nonzero_fp32(self) -> int:
        return int((self.to_dense().abs() > 1e-7).sum().item())

    @property
    def num_nonzero_bf16(self) -> int:
        return int((self.to_dense().to(torch.bfloat16) != 0).sum().item())

    @property
    def norm(self) -> float:
        return float(self.to_dense().norm().item())

    @property
    def nbytes(self) -> int:
        return (self.U.numel() + self.S.numel() + self.Vt.numel()) * 4


@dataclass
class ReplaceDelta:
    """Raw-bit replacement of entries of one tensor (not additive).

    `indices` are flat row-major entry indices (int64), or `None` for every entry; `bits` holds the new values' IEEE
    bit patterns (uint16 for bfloat16/float16, uint32 for float32). Applying writes exactly these bits, so a replace
    patch reproduces an edited checkpoint byte for byte. The target tensor must have dtype `dtype`; there is no
    `alpha` (only alpha = 1 is allowed)."""

    indices: Optional[torch.Tensor]
    bits: torch.Tensor
    shape: Tuple[int, ...]
    dtype: str

    def __post_init__(self):
        if self.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"ReplaceDelta dtype must be one of {sorted(_FLOAT_DTYPES)}, got {self.dtype!r}")
        self.shape = tuple(int(x) for x in self.shape)
        want = _UINT_OF[self.torch_dtype]
        b = self.bits.detach().cpu().contiguous().reshape(-1)
        if b.element_size() != torch.empty(0, dtype=want).element_size() or b.is_floating_point() and b.dtype != self.torch_dtype:
            raise ValueError(f"ReplaceDelta bits must be {str(want).replace('torch.', '')} for {self.dtype}, got {b.dtype}")
        self.bits = b.view(want)
        if self.indices is not None:
            self.indices = self.indices.detach().to(torch.int64).flatten().cpu().contiguous()
            if self.indices.numel() != self.bits.numel():
                raise ValueError(f"ReplaceDelta: {self.indices.numel()} indices but {self.bits.numel()} values")
        elif self.bits.numel() != math.prod(self.shape):
            raise ValueError(f"ReplaceDelta without indices needs {math.prod(self.shape)} values, got {self.bits.numel()}")

    @property
    def torch_dtype(self) -> torch.dtype:
        return _FLOAT_DTYPES[self.dtype]

    @property
    def num_entries(self) -> int:
        return int(self.bits.numel())

    @property
    def flat_indices(self) -> torch.Tensor:
        return torch.arange(math.prod(self.shape), dtype=torch.int64) if self.indices is None else self.indices

    def values(self) -> torch.Tensor:
        """The new values in their own dtype (bit-exact view of `bits`)."""
        return self.bits.view(_INT_VIEW[self.torch_dtype]).view(self.torch_dtype)

    def validate(self) -> None:
        if self.indices is not None and self.indices.numel():
            n = math.prod(self.shape)
            if int(self.indices.min()) < 0 or int(self.indices.max()) >= n:
                raise ValueError(f"ReplaceDelta indices out of range [0, {n})")
            if torch.unique(self.indices).numel() != self.indices.numel():
                raise ValueError("ReplaceDelta indices contain duplicates")

    def check_target(self, t: torch.Tensor, name: str = "") -> None:
        if tuple(t.shape) != self.shape:
            raise ValueError(f"{name}: shape {tuple(t.shape)} != replace patch shape {self.shape}")
        if t.dtype != self.torch_dtype:
            raise ValueError(f"{name}: tensor dtype {str(t.dtype).replace('torch.', '')} != replace patch dtype {self.dtype} "
                             "(raw bits only make sense in the dtype they were taken from)")

    def replace_into(self, t: torch.Tensor) -> torch.Tensor:
        """New tensor equal to `t` with the listed entries set to exactly `bits` (same dtype and device as `t`)."""
        self.check_target(t)
        iv = _INT_VIEW[self.torch_dtype]
        out = t.detach().clone().contiguous()
        flat = out.view(-1).view(iv)
        src = self.bits.view(iv).to(out.device)
        if self.indices is None:
            flat.copy_(src)
        else:
            flat[self.indices.to(out.device)] = src
        return out

    def delta_against(self, base: torch.Tensor) -> torch.Tensor:
        """Equivalent float32 additive delta for analysis tools (lossy for -0.0 / NaN; never used to apply)."""
        return (self.replace_into(base.detach().cpu()).float() - base.detach().cpu().float()).contiguous()

    def scaled(self, alpha: float) -> "ReplaceDelta":
        if float(alpha) != 1.0:
            raise ValueError("replace (raw-bit) tensors cannot be scaled; only alpha = 1 is allowed")
        return ReplaceDelta(None if self.indices is None else self.indices.clone(), self.bits.clone(), self.shape, self.dtype)

    @property
    def nbytes(self) -> int:
        return self.bits.numel() * self.bits.element_size() + (0 if self.indices is None else self.indices.numel() * 8)

    @classmethod
    def from_tensors(cls, base: torch.Tensor, edited: torch.Tensor) -> Optional["ReplaceDelta"]:
        """Entries whose BITS differ (so -0.0 vs 0.0 and NaN payloads count); `None` if bit-identical."""
        if base.dtype != edited.dtype or tuple(base.shape) != tuple(edited.shape):
            raise ValueError(f"replace diff needs equal dtype and shape: base {base.dtype}{tuple(base.shape)} vs "
                             f"edited {edited.dtype}{tuple(edited.shape)}")
        if base.dtype not in _INT_VIEW:
            raise ValueError(f"replace storage supports bfloat16/float16/float32 tensors, not {base.dtype}")
        iv = _INT_VIEW[base.dtype]
        b = base.detach().cpu().contiguous().reshape(-1).view(iv)
        e = edited.detach().cpu().contiguous().reshape(-1).view(iv)
        idx = torch.nonzero(b != e, as_tuple=False).flatten()
        if idx.numel() == 0:
            return None
        name = str(base.dtype).replace("torch.", "")
        if idx.numel() * (8 + e.element_size()) >= e.numel() * e.element_size():
            return cls(None, e.clone(), tuple(base.shape), name)
        return cls(idx, e[idx].clone(), tuple(base.shape), name)


DeltaLike = Union[torch.Tensor, SparseDelta, LowRankDelta, ReplaceDelta]


def _dense_of(d: DeltaLike) -> torch.Tensor:
    if isinstance(d, ReplaceDelta):
        raise TypeError("this tensor is stored as a raw-bit replacement; its additive delta depends on the base weights "
                        "(use ReplaceDelta.delta_against(base_tensor))")
    return d.to_dense() if isinstance(d, (SparseDelta, LowRankDelta)) else d.detach().float().cpu().contiguous()


@dataclass
class WeightPatch:
    """In-memory zero-gradient weight-space delta patch (dense, sparse and/or low-rank tensors)."""

    deltas: Dict[str, torch.Tensor]
    sparse_deltas: Dict[str, SparseDelta] = field(default_factory=dict)
    model_id: str = ""
    description: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)
    lowrank_deltas: Dict[str, LowRankDelta] = field(default_factory=dict)
    replace_deltas: Dict[str, ReplaceDelta] = field(default_factory=dict)

    @classmethod
    def from_deltas(cls, deltas: Mapping[str, DeltaLike], **kw) -> "WeightPatch":
        wp = cls(deltas={}, **kw)
        for name, d in deltas.items():
            wp.set(name, d)
        return wp

    def set(self, name: str, d: DeltaLike) -> None:
        for store in (self.deltas, self.sparse_deltas, self.lowrank_deltas, self.replace_deltas):
            store.pop(name, None)
        if isinstance(d, SparseDelta):
            self.sparse_deltas[name] = d
        elif isinstance(d, ReplaceDelta):
            self.replace_deltas[name] = d
        elif isinstance(d, LowRankDelta):
            self.lowrank_deltas[name] = d
        else:
            self.deltas[name] = d.detach().float().cpu()

    def all_tensor_names(self) -> List[str]:
        return sorted(set(self.deltas) | set(self.sparse_deltas) | set(self.lowrank_deltas) | set(self.replace_deltas))

    @property
    def has_replace(self) -> bool:
        return bool(self.replace_deltas)

    def storage_of(self, name: str) -> str:
        if name in self.sparse_deltas:
            return f"sparse_{self.sparse_deltas[name].kind}"
        if name in self.lowrank_deltas:
            return "lowrank"
        if name in self.replace_deltas:
            return "replace"
        if name in self.deltas:
            return "dense"
        raise KeyError(f"Tensor '{name}' not in patch")

    def get(self, name: str) -> DeltaLike:
        for d in (self.sparse_deltas, self.lowrank_deltas, self.replace_deltas, self.deltas):
            if name in d:
                return d[name]
        raise KeyError(f"Tensor '{name}' not in patch")

    def items(self) -> Iterator[Tuple[str, DeltaLike]]:
        for n in self.all_tensor_names():
            yield n, self.get(n)

    def shape_of(self, name: str) -> Tuple[int, ...]:
        return tuple(self.get(name).shape)

    def get_dense_delta(self, name: str) -> torch.Tensor:
        return _dense_of(self.get(name))

    def to_dense_dict(self) -> Dict[str, torch.Tensor]:
        return {name: self.get_dense_delta(name) for name in self.all_tensor_names()}

    def scaled(self, alpha: float) -> "WeightPatch":
        """Copy with every delta multiplied by `alpha` (storage kinds preserved)."""
        return WeightPatch(
            deltas={k: v.detach().float() * float(alpha) for k, v in self.deltas.items()},
            sparse_deltas={k: v.scaled(alpha) for k, v in self.sparse_deltas.items()},
            lowrank_deltas={k: v.scaled(alpha) for k, v in self.lowrank_deltas.items()},
            replace_deltas={k: v.scaled(alpha) for k, v in self.replace_deltas.items()},
            model_id=self.model_id,
            description=self.description,
            metadata=dict(self.metadata),
        )

    def validate(self) -> None:
        for name, d in self.items():
            try:
                if isinstance(d, (SparseDelta, LowRankDelta, ReplaceDelta)):
                    d.validate()
                elif not torch.isfinite(d.float()).all():
                    raise ValueError("non-finite values in dense delta")
            except ValueError as e:
                raise ValueError(f"{name}: {e}") from None

    def summary(self) -> Dict[str, Any]:
        total_changed_fp32 = 0
        total_changed_bf16 = 0
        tensors = []
        for name, d in self.items():
            if isinstance(d, ReplaceDelta):
                n = d.num_entries
                tensors.append({"name": name, "storage": "replace", "shape": list(d.shape), "dtype": d.dtype,
                                "bits": str(d.bits.dtype).replace("torch.", ""), "replaced_entries": n,
                                "all_entries": d.indices is None, "changed_fp32": n, "changed_bf16": n})
                total_changed_fp32 += n
                total_changed_bf16 += n
                continue
            if isinstance(d, SparseDelta):
                c32, c16, l2 = d.num_nonzero_fp32, d.num_nonzero_bf16, d.norm
                row = {"name": name, "storage": f"sparse_{d.kind}", "shape": list(d.shape),
                       "active_indices": d.indices.tolist()[:16], "num_indices": int(d.indices.numel())}
            else:
                df = _dense_of(d)
                c32 = int((df.abs() > 1e-7).sum().item())
                c16 = int((df.to(torch.bfloat16) != 0).sum().item())
                l2 = float(df.norm().item())
                row = {"name": name, "storage": "dense", "shape": list(df.shape)}
                if isinstance(d, LowRankDelta):
                    row.update({"storage": "lowrank", "rank": d.rank, "lowrank_rel_error": d.rel_error})
            total_changed_fp32 += c32
            total_changed_bf16 += c16
            row.update({"changed_fp32": c32, "changed_bf16": c16, "delta_l2": round(l2, 6)})
            tensors.append(row)
        return {
            "model_id": self.model_id,
            "description": self.description,
            "num_tensors": len(tensors),
            "total_changed_fp32": total_changed_fp32,
            "total_changed_bf16": total_changed_bf16,
            "tensors": tensors,
            "metadata": self.metadata,
        }


# ----------------------------------------------------------------------------------------------
# Rollback
# ----------------------------------------------------------------------------------------------
class RollbackHandle:
    """Restores the exact (bitwise) pre-patch parameters after `apply_patch`.

    Full-tensor backups are kept for dense/low-rank deltas; only the touched rows/columns are kept for
    sparse deltas (rolling back a 1-neuron patch on a large model costs a few KB of RAM)."""

    def __init__(
        self,
        param_map: Dict[str, torch.nn.Parameter],
        backups: Dict[str, torch.Tensor],
        slice_backups: Optional[List[Tuple[str, str, torch.Tensor, torch.Tensor]]] = None,
    ):
        self._param_map = param_map
        self._backups = backups
        self._slice_backups = slice_backups or []
        self._rolled_back = False

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    @property
    def param_names(self) -> List[str]:
        return sorted(set(self._backups) | {s[0] for s in self._slice_backups})

    def changed_elements(self) -> Dict[str, int]:
        """Elements that currently differ from the backup, i.e. the *effective* edit in each parameter's own
        dtype (fp32 deltas that rounded away in bf16 are not counted)."""
        out: Dict[str, int] = {}
        for name, orig in self._backups.items():
            cur = self._param_map[name].detach().cpu()
            out[name] = out.get(name, 0) + int((cur != orig).sum().item())
        for name, kind, idx, vals in self._slice_backups:
            p = self._param_map[name].detach()
            ii = idx.to(p.device)
            if kind == "flat":  # raw-bit slices: compare bits (-0.0 vs 0.0 counts)
                iv = _INT_VIEW[p.dtype]
                cur = p.contiguous().reshape(-1).view(iv)[ii].cpu()
                out[name] = out.get(name, 0) + int((cur != vals.view(iv)).sum().item())
                continue
            cur = (p[ii] if kind == "rows" else p[:, ii]).cpu()
            out[name] = out.get(name, 0) + int((cur != vals).sum().item())
        return out

    def rollback(self) -> int:
        if self._rolled_back:
            return 0
        restored = set()
        with torch.no_grad():
            for name, kind, idx, vals in reversed(self._slice_backups):
                p = self._param_map[name]
                ii = idx.to(p.device)
                if kind == "flat":
                    iv = _INT_VIEW[p.dtype]
                    p.data.view(-1).view(iv)[ii] = vals.to(p.device).view(iv)
                elif kind == "rows":
                    p.data[ii] = vals.to(device=p.device, dtype=p.dtype)
                else:
                    p.data[:, ii] = vals.to(device=p.device, dtype=p.dtype)
                restored.add(name)
            for name, orig in self._backups.items():
                p = self._param_map[name]
                p.data.copy_(orig.to(device=p.device, dtype=p.dtype))
                restored.add(name)
        self._rolled_back = True
        return len(restored)


# ----------------------------------------------------------------------------------------------
# Compression
# ----------------------------------------------------------------------------------------------
def diff_state_dicts(
    original: Dict[str, torch.Tensor],
    edited: Dict[str, torch.Tensor],
    atol: float = 1e-7,
) -> Dict[str, torch.Tensor]:
    """Extract only modified tensors as delta tensors (W_edited - W_original)."""
    deltas: Dict[str, torch.Tensor] = {}
    for name, ed_t in edited.items():
        if name not in original:
            raise KeyError(f"Edited tensor '{name}' not found in original state dict.")
        diff = ed_t.detach().float().cpu() - original[name].detach().float().cpu()
        if diff.numel() and float(diff.abs().max().item()) > atol:
            deltas[name] = diff.contiguous()
    return deltas


def _compress_if_sparse(delta: torch.Tensor, atol: float = 0.0, ratio_threshold: Optional[float] = None) -> Optional[SparseDelta]:
    """Losslessly pack a 2D delta into row/col-indexed form when that is smaller than dense storage.
    A row/col is kept if any entry has |value| > atol (atol=0: exactly lossless)."""
    if delta.ndim != 2:
        return None
    df = delta.detach().float().cpu()
    absd = df.abs()
    rows_nz = (absd.amax(dim=1) > atol).nonzero(as_tuple=False).flatten()
    cols_nz = (absd.amax(dim=0) > atol).nonzero(as_tuple=False).flatten()
    out_dim, in_dim = df.shape
    row_cost = rows_nz.numel() * (in_dim * 4 + 8)
    col_cost = cols_nz.numel() * (out_dim * 4 + 8)
    dense_cost = out_dim * in_dim * 4
    best = min(row_cost, col_cost)
    if best == 0 or best >= dense_cost:
        return None
    if ratio_threshold is not None and best > ratio_threshold * dense_cost:
        return None
    if row_cost <= col_cost:
        return SparseDelta("rows", rows_nz, df[rows_nz], (out_dim, in_dim))
    return SparseDelta("cols", cols_nz, df[:, cols_nz], (out_dim, in_dim))


def _lowrank_from_block(block: torch.Tensor, rank: Optional[int], tol: float, max_rank: Optional[int]):
    """float64 SVD of a 2D block -> (U, S, Vt, rel_err) as float32 factors, at the smallest rank whose float32
    reconstruction is within `tol` (relative Frobenius), or at exactly `rank` when given (may be lossy)."""
    B = block.detach().double().cpu()
    nrm = float(B.norm())
    if nrm == 0.0:
        return None
    U, S, Vt = torch.linalg.svd(B, full_matrices=False)
    full = int(S.numel())

    def factors(r: int):
        u, s, vt = U[:, :r].float(), S[:r].float(), Vt[:r].float()
        err = float((B - (u.double() * s.double()) @ vt.double()).norm()) / nrm
        return u, s, vt, err

    if rank is not None:
        return factors(max(1, min(int(rank), full)))
    tail = torch.sqrt(torch.flip(torch.cumsum(torch.flip(S ** 2, [0]), 0), [0]))  # tail[i] = ||S[i:]||
    cap = full if max_rank is None else min(full, int(max_rank))
    for r in range(1, cap + 1):
        if r < full and float(tail[r]) / nrm > tol:
            continue
        res = factors(r)
        if res[3] <= tol:
            return res
    return None


def _to_lowrank(d: DeltaLike, rank: Optional[int], tol: float, max_rank: Optional[int]) -> Optional[LowRankDelta]:
    if isinstance(d, SparseDelta):  # SVD of the compact block only
        res = _lowrank_from_block(d.values, rank, tol, max_rank)
        if res is None:
            return None
        u, s, vt, err = res
        if d.kind == "rows":
            U = torch.zeros(d.shape[0], u.shape[1])
            U[d.indices] = u
            return LowRankDelta(U, s, vt, err)
        Vt = torch.zeros(vt.shape[0], d.shape[1])
        Vt[:, d.indices] = vt
        return LowRankDelta(u, s, Vt, err)
    dense = _dense_of(d)
    if dense.ndim != 2:
        return None
    res = _lowrank_from_block(dense, rank, tol, max_rank)
    return None if res is None else LowRankDelta(*res)


def encode_delta(
    d: DeltaLike,
    compression: str = "auto",
    rank: Optional[int] = None,
    lowrank_tol: float = DEFAULT_LOWRANK_TOL,
) -> DeltaLike:
    """Choose the storage form of one delta.

    - "dense"  : dense float32.
    - "sparse" : row/col-indexed if smaller than dense (lossless), else dense.
    - "lowrank": SVD factors if exact within `lowrank_tol` and smaller than dense; with an explicit `rank`
                 the delta is truncated to that rank (lossy; the relative error is recorded). Else dense.
    - "auto"   : the smallest of dense / sparse / low-rank among the candidates that are exact (low-rank:
                 within `lowrank_tol`). An explicit `rank` caps the low-rank search; it never allows loss.
    """
    if compression not in COMPRESSION_MODES:
        raise ValueError(f"Unknown compression '{compression}'. Use one of {COMPRESSION_MODES}.")
    if isinstance(d, ReplaceDelta):
        return d  # raw bits: no re-encoding
    shape = tuple(d.shape)
    dense_cost = int(math.prod(shape)) * 4
    if compression == "dense" or len(shape) != 2:
        return _dense_of(d)

    if compression == "lowrank":
        if isinstance(d, LowRankDelta) and (rank is None or int(rank) >= d.rank):
            return d  # already low-rank at (or below) the requested rank: keep factors and recorded rel_error
        lr = _to_lowrank(d, rank, lowrank_tol, None)
        if lr is not None and (rank is not None or lr.nbytes < dense_cost):
            return lr
        return _dense_of(d)

    if isinstance(d, SparseDelta) and d.nbytes < dense_cost:
        sparse: Optional[SparseDelta] = d
        alt = _compress_if_sparse(d.to_dense()) if d.indices.numel() > 1 else None
        if alt is not None and alt.nbytes < d.nbytes:
            sparse = alt
    else:
        sparse = _compress_if_sparse(_dense_of(d))
    if compression == "sparse":
        return sparse if sparse is not None else _dense_of(d)

    best_other = min(dense_cost, sparse.nbytes if sparse is not None else dense_cost)
    if isinstance(d, LowRankDelta) and d.nbytes < best_other and (rank is None or d.rank <= int(rank)):
        return d  # the given factors are an exact encoding of this delta and the smallest one
    useful_rank = (best_other - 1) // (4 * (shape[0] + shape[1] + 1))
    if rank is not None:
        useful_rank = min(useful_rank, int(rank))
    lr = _to_lowrank(sparse if sparse is not None else d, None, lowrank_tol, useful_rank) if useful_rank >= 1 else None
    if lr is not None and lr.nbytes < best_other:
        return lr
    return sparse if sparse is not None else _dense_of(d)


# ----------------------------------------------------------------------------------------------
# HF references
# ----------------------------------------------------------------------------------------------
def parse_hf_reference(ref: str) -> Optional[Tuple[str, str]]:
    """
    Parse any standard Hugging Face reference into `(repo_id, filename)`.
    Supports:
      - `https://huggingface.co/org/repo`
      - `https://huggingface.co/org/repo/blob/<rev>/patch.safetensors` (also `/resolve/`, `/raw/`, `/tree/`)
      - `hf://org/repo[/file.safetensors]`
      - `org/repo` or `org/repo/file.safetensors` (when not an existing local path)
    Returns `None` if `ref` is a local file path.
    """
    s = ref.strip()
    if Path(s).exists():
        return None

    if s.startswith(("https://huggingface.co/", "http://huggingface.co/")):
        rest = s.split("huggingface.co/", 1)[1].split("?", 1)[0].split("#", 1)[0].strip("/")
        parts = rest.split("/")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid Hugging Face URL: {ref}")
        repo_id = f"{parts[0]}/{parts[1]}"
        tail = parts[2:]
        if len(tail) >= 2 and tail[0] in ("blob", "resolve", "raw", "tree"):
            tail = tail[2:]
        filename = "/".join(tail) if tail else DEFAULT_PATCH_FILENAME
        return repo_id, filename

    if s.startswith("hf://"):
        parts = s[len("hf://"):].strip("/").split("/")
        if len(parts) < 2:
            raise ValueError(f"Expected hf://<org>/<repo>[/<file>], got: {ref}")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:]) if len(parts) >= 3 else DEFAULT_PATCH_FILENAME
        return repo_id, filename

    if "/" in s and "\\" not in s and not s.startswith((".", "/", "~")) and ":" not in s:
        parts = s.strip("/").split("/")
        if len(parts) == 2 and not parts[1].endswith(".safetensors"):
            return f"{parts[0]}/{parts[1]}", DEFAULT_PATCH_FILENAME
        if len(parts) >= 3 and parts[-1].endswith(".safetensors"):
            return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])

    return None


def resolve_patch_path(path: Union[str, Path]) -> str:
    """Resolve a local `.safetensors` path, a local dir containing `patch.safetensors`, an HF repo ID, or an HF URL."""
    p_str = str(path)
    if Path(p_str).is_dir() and (Path(p_str) / DEFAULT_PATCH_FILENAME).exists():
        return str(Path(p_str) / DEFAULT_PATCH_FILENAME)
    parsed = parse_hf_reference(p_str)
    if parsed is not None:
        from huggingface_hub import hf_hub_download

        repo_id, filename = parsed
        return hf_hub_download(repo_id=repo_id, filename=filename)
    return p_str


# ----------------------------------------------------------------------------------------------
# Save / load
# ----------------------------------------------------------------------------------------------
def _write_patch(path: Union[str, Path], items: Sequence[Tuple[str, DeltaLike]], meta: Dict[str, str],
                 model_id: str, description: str) -> Path:
    tensors: Dict[str, torch.Tensor] = {}
    sparse_shapes: Dict[str, List[int]] = {}
    storage: Dict[str, str] = {}
    lr_err: Dict[str, float] = {}
    replace_meta: Dict[str, Dict[str, Any]] = {}
    for name, d in items:
        if isinstance(d, ReplaceDelta):
            d.validate()
            tensors[name + REP_BITS_SUFFIX] = d.bits
            if d.indices is not None:
                tensors[name + REP_IDX_SUFFIX] = d.indices
            replace_meta[name] = {"shape": list(d.shape), "dtype": d.dtype}
            storage[name] = "replace"
        elif isinstance(d, SparseDelta):
            d.validate()
            idx_s, val_s = (ROW_IDX_SUFFIX, ROW_VAL_SUFFIX) if d.kind == "rows" else (COL_IDX_SUFFIX, COL_VAL_SUFFIX)
            tensors[name + idx_s] = d.indices
            tensors[name + val_s] = d.values
            sparse_shapes[name] = list(d.shape)
            storage[name] = f"sparse_{d.kind}"
        elif isinstance(d, LowRankDelta):
            d.validate()
            tensors[name + LR_U_SUFFIX], tensors[name + LR_S_SUFFIX], tensors[name + LR_VT_SUFFIX] = d.U, d.S, d.Vt
            storage[name] = "lowrank"
            lr_err[name] = float(d.rel_error)
        else:
            t = d.detach().float().cpu().contiguous()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in delta '{name}'")
            tensors[name] = t
            storage[name] = "dense"
    # safetensors refuses tensors that share storage (e.g. several SparseDeltas built from one index tensor,
    # or views of one buffer); give every stored tensor its own memory.
    seen: Dict[int, str] = {}
    for k in list(tensors):
        t = tensors[k]
        ptr = t.untyped_storage().data_ptr() if t.numel() else -1
        if ptr in seen or t.storage_offset() != 0 or t.numel() != t.untyped_storage().nbytes() // max(t.element_size(), 1):
            tensors[k] = t.contiguous().clone()
        if ptr != -1:
            seen[ptr] = k
    meta = dict(meta)
    for stale in ("lowrank_rel_error",):
        meta.pop(stale, None)
    meta.update({
        "format": FORMAT_V4 if replace_meta else (FORMAT_V3 if lr_err else FORMAT_V2),
        "model_id": model_id,
        "description": description,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_tensors": str(len(storage)),
        "sparse_shapes": json.dumps(sparse_shapes),
        "storage": json.dumps(storage),
    })
    if lr_err:
        meta["lowrank_rel_error"] = json.dumps(lr_err)
    if replace_meta:
        meta["replace"] = json.dumps(replace_meta)
    else:
        meta.pop("replace", None)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    st_save_file(tensors, str(out), metadata=meta)
    return out


def save_patch(
    path: Union[str, Path],
    patch: Union[WeightPatch, Dict[str, torch.Tensor]],
    model_id: str = "",
    description: str = "",
    extra_metadata: Optional[Dict[str, Any]] = None,
    sparse: bool = True,
    *,
    compression: Optional[str] = None,
    rank: Optional[int] = None,
    lowrank_tol: float = DEFAULT_LOWRANK_TOL,
) -> Path:
    """
    Save a patch as standard `.safetensors` with WSP metadata.

    With `compression=None` (default) every delta that is already encoded keeps its storage kind: a `LowRankDelta`
    is written as its U/S/Vt factors (with its recorded `rel_error`), a `ReplaceDelta` as raw bits, a `SparseDelta`
    as rows/cols. Plain tensors are packed as "sparse" (`sparse=True`) or "dense" (`sparse=False`), the wspflow 0.2
    behaviour. Pass `compression` explicitly to re-encode everything: "auto" for the smallest exact encoding (keeps
    given low-rank factors when they are smallest), "lowrank" with an explicit `rank` for deliberate (recorded)
    lossy truncation, "sparse"/"dense" to expand low-rank factors. See `encode_delta`.
    """
    mode = compression or ("sparse" if sparse else "dense")
    if mode not in COMPRESSION_MODES:
        raise ValueError(f"Unknown compression '{mode}'. Use one of {COMPRESSION_MODES}.")
    preserve = compression is None
    if isinstance(patch, WeightPatch):
        items = list(patch.items())
        model_id = model_id or patch.model_id
        description = description or patch.description
        meta = dict(patch.metadata)
    else:
        items = sorted(patch.items())
        meta = {}
    if not items:
        raise ValueError("Cannot save an empty patch (no modified tensors).")
    encoded = [(n, d if preserve and isinstance(d, (LowRankDelta, ReplaceDelta))
                else encode_delta(d, mode, rank=rank, lowrank_tol=lowrank_tol)) for n, d in items]
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return _write_patch(path, encoded, meta, model_id, description)


def load_patch(path: Union[str, Path, WeightPatch]) -> WeightPatch:
    """Load a dense/sparse/low-rank `.safetensors` delta patch (local path, HF repo id, `hf://`, or HF URL)."""
    if isinstance(path, WeightPatch):
        return path
    local_path = resolve_patch_path(path)

    raw: Dict[str, torch.Tensor] = {}
    with safe_open(local_path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    fmt = meta.get("format", "")
    if fmt.startswith("wspflow-delta-safetensors-v"):
        try:
            ver = int(fmt.rsplit("v", 1)[1])
        except ValueError:
            ver = 0
        if ver > 4:
            raise ValueError(f"Patch format '{fmt}' is newer than this wspflow supports (<= v4). Please upgrade.")

    elif not any(k.endswith((ROW_IDX_SUFFIX, COL_IDX_SUFFIX, LR_U_SUFFIX, REP_BITS_SUFFIX)) for k in raw):
        warnings.warn(f"{local_path}: no wspflow format metadata; every tensor is read as a DELTA. If this file is a full "
                      "edited checkpoint, convert it with wspflow.diff_checkpoints(base, edited) first "
                      "(verify_patch(..., base) detects this case).", UserWarning, stacklevel=2)

    sparse_shapes = json.loads(meta.get("sparse_shapes", "{}") or "{}")
    lr_err = json.loads(meta.get("lowrank_rel_error", "{}") or "{}")
    rep_meta = json.loads(meta.get("replace", "{}") or "{}")
    wp = WeightPatch(deltas={}, model_id=meta.get("model_id", ""), description=meta.get("description", ""), metadata=meta)
    consumed = set()
    for k in list(raw):
        if k.endswith(REP_BITS_SUFFIX):
            base = k[: -len(REP_BITS_SUFFIX)]
            if base not in rep_meta:
                raise ValueError(f"Corrupt replace entry for '{base}' (missing shape/dtype metadata)")
            idx = raw.get(base + REP_IDX_SUFFIX)
            wp.replace_deltas[base] = ReplaceDelta(idx, raw[k], tuple(rep_meta[base]["shape"]), rep_meta[base]["dtype"])
            consumed.update({k, base + REP_IDX_SUFFIX})
            continue
        for idx_s, val_s, kind in ((ROW_IDX_SUFFIX, ROW_VAL_SUFFIX, "rows"), (COL_IDX_SUFFIX, COL_VAL_SUFFIX, "cols")):
            if k.endswith(idx_s):
                base = k[: -len(idx_s)]
                if base not in sparse_shapes or (base + val_s) not in raw:
                    raise ValueError(f"Corrupt sparse entry for '{base}' (missing shape metadata or values)")
                wp.sparse_deltas[base] = SparseDelta(kind, raw[k], raw[base + val_s], tuple(sparse_shapes[base]))
                consumed.update({k, base + val_s})
        if k.endswith(LR_U_SUFFIX):
            base = k[: -len(LR_U_SUFFIX)]
            s_k, vt_k = base + LR_S_SUFFIX, base + LR_VT_SUFFIX
            if s_k not in raw or vt_k not in raw:
                raise ValueError(f"Corrupt low-rank entry for '{base}'")
            wp.lowrank_deltas[base] = LowRankDelta(raw[k], raw[s_k], raw[vt_k], float(lr_err.get(base, 0.0)))
            consumed.update({k, s_k, vt_k})
    for k, v in raw.items():
        if k not in consumed:
            wp.deltas[k] = v.float()
    return wp


# ----------------------------------------------------------------------------------------------
# Apply
# ----------------------------------------------------------------------------------------------
_resolve_param_key = resolve_param_key  # 0.2 private alias


def _add(base_fp32: torch.Tensor, delta_fp32: torch.Tensor, alpha: float) -> torch.Tensor:
    """`base + delta*alpha` in float32 with one fixed op order (so in-memory apply == shard-level apply, bitwise)."""
    return base_fp32.float() + delta_fp32.float() * float(alpha)


def apply_patch(
    model: torch.nn.Module,
    patch: Union[WeightPatch, str, Path],
    alpha: float = 1.0,
    strict: bool = True,
) -> RollbackHandle:
    """
    Apply a patch in place (`W <- W + alpha * ΔW`, computed in float32 on CPU and cast to the parameter dtype)
    under `torch.no_grad()`. Sparse deltas only read, write and back up their own rows/columns.
    Returns a `RollbackHandle` that restores the exact pre-patch weights.
    """
    wp = load_patch(patch)
    wp.validate()
    if wp.has_replace and float(alpha) != 1.0:
        raise ValueError("patch contains raw-bit replace tensors; only alpha = 1 is allowed")
    param_map = dict(model.named_parameters())
    resolved: Dict[str, str] = {}
    missing = []
    for k in wp.all_tensor_names():
        rk = resolve_param_key(k, param_map)
        if rk is None:
            missing.append(k)
        else:
            resolved[k] = rk
    if missing and strict:
        raise KeyError(f"Patch contains tensors not found in model: {missing[:5]}")
    for pk, mk in resolved.items():
        if tuple(wp.shape_of(pk)) != tuple(param_map[mk].shape):
            raise ValueError(f"Shape mismatch on '{mk}': patch {tuple(wp.shape_of(pk))} vs model {tuple(param_map[mk].shape)}")

    backups: Dict[str, torch.Tensor] = {}
    slices: List[Tuple[str, str, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for pk, mk in resolved.items():
            p = param_map[mk]
            d = wp.get(pk)
            if isinstance(d, ReplaceDelta):
                d.check_target(p, mk)
                iv = _INT_VIEW[p.dtype]
                flat = p.data.view(-1)
                ii = d.flat_indices
                slices.append((mk, "flat", ii.clone(), flat[ii.to(p.device)].detach().cpu().clone()))
                flat.view(iv)[ii.to(p.device)] = d.bits.view(iv).to(p.device)
                continue
            if isinstance(d, SparseDelta):
                ii = d.indices.to(p.device)
                cur = (p.data[ii] if d.kind == "rows" else p.data[:, ii]).detach().cpu().clone()
                slices.append((mk, d.kind, d.indices.clone(), cur))
                new = _add(cur, d.values, alpha).to(device=p.device, dtype=p.dtype)
                if d.kind == "rows":
                    p.data[ii] = new
                else:
                    p.data[:, ii] = new
            else:
                orig = p.detach().cpu().clone()
                backups[mk] = orig
                p.data.copy_(_add(orig, _dense_of(d), alpha).to(device=p.device, dtype=p.dtype))
    return RollbackHandle(param_map=param_map, backups=backups, slice_backups=slices)


@contextmanager
def patched(model: torch.nn.Module, patch: Union[WeightPatch, str, Path], alpha: float = 1.0, strict: bool = True):
    """`with patched(model, patch, alpha=0.5) as handle: ...`: applies the patch and always rolls it back
    (bit-exact), even if the body raises."""
    handle = apply_patch(model, patch, alpha=alpha, strict=strict)
    try:
        yield handle
    finally:
        handle.rollback()


# ----------------------------------------------------------------------------------------------
# Verify (no weight modification, no GPU)
# ----------------------------------------------------------------------------------------------
def verify_patch(
    patch: Union[WeightPatch, str, Path],
    base_model: Optional[Union[str, Path]] = None,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Validate a patch against a base checkpoint WITHOUT modifying anything and without a GPU:
      - every patch tensor resolves to a base key (same prefix bridging as `apply_patch`)
      - exact shape match, sparse indices in range and unique, all values finite
      - effective change count in the base storage dtype (how many fp32 deltas survive e.g. bf16 rounding)
      - if the patch carries `base_sha256` metadata (`stamp_patch` / `diff_checkpoints`), the raw bytes of each
        touched base tensor must hash to the recorded value (detects a different base revision)
    Only the touched rows/columns are read for sparse deltas (memory-mapped `safe_open` slices).
    """
    wp = load_patch(patch)
    base_id = str(base_model) if base_model is not None else wp.model_id
    report: Dict[str, Any] = {"ok": True, "base_model": base_id, "alpha": alpha, "errors": [], "warnings": [], "tensors": []}
    if not base_id:
        report["ok"] = False
        report["errors"].append("No base model given and patch metadata has no 'model_id'.")
        return report
    ck = Checkpoint.from_model(base_id)
    report["base_dir"] = str(ck.root)
    stamps = json.loads(wp.metadata.get("base_sha256", "{}") or "{}")
    edited_stamps = json.loads(wp.metadata.get("edited_sha256", "{}") or "{}")
    if wp.has_replace and float(alpha) != 1.0:
        report["errors"].append("patch contains raw-bit replace tensors; only alpha = 1 is allowed")
    tot32 = tot_eff = 0
    for name, d in wp.items():
        row: Dict[str, Any] = {"name": name, "storage": wp.storage_of(name), "shape": list(d.shape)}
        report["tensors"].append(row)
        key = ck.resolve(name)
        row["resolved_key"] = key
        if key is None:
            report["errors"].append(f"{name}: not found in base checkpoint")
            continue
        bshape, bdtype = ck.shape(key), ck.dtype(key)
        row.update({"base_shape": list(bshape), "base_dtype": str(bdtype).replace("torch.", "")})
        if tuple(bshape) != tuple(d.shape):
            report["errors"].append(f"{name}: shape {tuple(d.shape)} != base {tuple(bshape)}")
            continue
        try:
            if isinstance(d, (SparseDelta, LowRankDelta, ReplaceDelta)):
                d.validate()
            elif not torch.isfinite(d.float()).all():
                raise ValueError("non-finite values in dense delta")
        except ValueError as e:
            report["errors"].append(f"{name}: {e}")
            continue
        if isinstance(d, ReplaceDelta):
            if bdtype != d.torch_dtype:
                report["errors"].append(f"{name}: replace patch dtype {d.dtype} != base dtype {row['base_dtype']}")
                continue
            base_t = ck.get(key)
            iv = _INT_VIEW[bdtype]
            old = base_t.contiguous().reshape(-1).view(iv)[d.flat_indices]
            eff = int((old != d.bits.view(iv)).sum().item())
            row.update({"replaced_entries": d.num_entries, "changed_fp32": d.num_entries, "changed_effective": eff})
            tot32 += d.num_entries
            tot_eff += eff
            if eff == 0:
                report["warnings"].append(f"{name}: every replaced entry already has these bits in the base (no-op tensor)")
            want = stamps.get(name, stamps.get(key))
            if want is not None:
                row["base_sha256_ok"] = ck.tensor_sha256(key) == want
                if not row["base_sha256_ok"]:
                    report["errors"].append(f"{name}: base tensor SHA-256 mismatch (patch was made against a different base revision)")
            want_e = edited_stamps.get(name, edited_stamps.get(key))
            if want_e is not None:
                row["edited_sha256_ok"] = tensor_bytes_sha256(d.replace_into(base_t)) == want_e
                if not row["edited_sha256_ok"]:
                    report["errors"].append(f"{name}: replayed tensor SHA-256 != recorded edited_sha256")
            continue
        if isinstance(d, SparseDelta):
            idx = d.indices.tolist()
            base_vals = ck.get_rows(key, idx) if d.kind == "rows" else ck.get_cols(key, idx)
            vals = d.values
        else:
            base_vals, vals = ck.get(key), _dense_of(d)
        c32 = int((vals.abs() > 1e-7).sum().item())
        eff = int((_add(base_vals, vals, alpha).to(base_vals.dtype) != base_vals).sum().item())
        row.update({"changed_fp32": c32, "changed_effective": eff, "survival_ratio": round(eff / c32, 6) if c32 else 1.0})
        tot32 += c32
        tot_eff += eff
        if c32 and eff == 0:
            report["errors"].append(f"{name}: every delta rounds away in {row['base_dtype']} at alpha={alpha} (no-op tensor)")
        elif c32 and eff < 0.5 * c32:
            report["warnings"].append(f"{name}: only {eff}/{c32} changed values survive {row['base_dtype']} rounding")
        # a full edited checkpoint mistaken for a delta: Δ ≈ W, so applying it roughly doubles the weights
        bn = float(base_vals.float().norm())
        if bn > 0 and c32:
            rel_to_base = float((vals.float() - base_vals.float()).norm()) / bn
            row["delta_rel_norm"] = round(float(vals.float().norm()) / bn, 6)
            if rel_to_base < 0.05:
                report["errors"].append(f"{name}: delta ≈ base tensor (‖Δ−W‖/‖W‖ = {rel_to_base:.3g}); this looks like a full "
                                        "edited checkpoint, not a delta; convert it with diff_checkpoints(base, edited)")
        want = stamps.get(name, stamps.get(key))
        if want is not None:
            got = ck.tensor_sha256(key)
            row["base_sha256_ok"] = got == want
            if got != want:
                report["errors"].append(f"{name}: base tensor SHA-256 mismatch (patch was made against a different base revision)")
    if not stamps:
        report["warnings"].append("Patch has no base_sha256 stamp; shape checks alone cannot detect a different base revision.")
    report["total_changed_fp32"] = tot32
    report["total_changed_effective"] = tot_eff
    report["ok"] = not report["errors"]
    return report


# ----------------------------------------------------------------------------------------------
# Diff (edited checkpoint -> compact patch) and base stamping
# ----------------------------------------------------------------------------------------------
def _iter_edited(edited: Union[str, Path, Mapping[str, torch.Tensor]]) -> Iterator[Tuple[str, torch.Tensor]]:
    if isinstance(edited, Mapping):
        for k in sorted(edited):
            yield k, edited[k]
        return
    ck = Checkpoint(Path(str(edited)))
    for k in sorted(ck.keys()):
        yield k, ck.get(k)


def diff_checkpoints(
    base_model: Union[str, Path],
    edited: Union[str, Path, Mapping[str, torch.Tensor]],
    out_patch_path: Optional[Union[str, Path]] = None,
    *,
    compression: str = "auto",
    rank: Optional[int] = None,
    lowrank_tol: float = DEFAULT_LOWRANK_TOL,
    atol: float = 0.0,
    strict: bool = True,
    model_id: Optional[str] = None,
    description: str = "",
    stamp_base: bool = True,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> WeightPatch:
    """
    Extract a compact patch `ΔW = W_edited - W_base` from a full or partial edited checkpoint
    (`.safetensors` file, sharded dir, or in-memory dict) against a base HF model, one tensor at a time on CPU.

    Unchanged tensors are dropped; entries with |Δ| <= atol are zeroed (atol=0: exact).
    With `stamp_base=True` the SHA-256 of every touched base tensor is recorded so that `verify_patch` can later
    prove the patch is applied to the very same base weights.

    `compression="replace"` stores raw bits instead of deltas: every entry whose bits differ (including -0.0 vs 0.0
    and NaN payloads) is recorded with its exact new bit pattern, plus the edited tensor's SHA-256
    (`edited_sha256`), so `verify_patch` can prove a byte-exact replay. The edited tensors must have the base dtype.
    """
    if compression not in DIFF_MODES:
        raise ValueError(f"Unknown compression '{compression}'. Use one of {DIFF_MODES}.")
    ck = Checkpoint.from_model(base_model)
    edited_stamps: Dict[str, str] = {}
    wp = WeightPatch(deltas={}, model_id=model_id or str(base_model), description=description)
    stamps: Dict[str, str] = {}
    skipped: List[str] = []
    for name, t in _iter_edited(edited):
        key = ck.resolve(name)
        if key is None:
            if strict:
                raise KeyError(f"Edited tensor '{name}' not found in base model {base_model}")
            skipped.append(name)
            continue
        if tuple(ck.shape(key)) != tuple(t.shape):
            raise ValueError(f"Shape mismatch for '{name}': edited {tuple(t.shape)} vs base {ck.shape(key)}")
        if compression == "replace":
            if atol != 0:
                raise ValueError("compression='replace' is exact by construction; atol must be 0")
            rd = ReplaceDelta.from_tensors(ck.get(key), t.detach().cpu())
            if rd is None:
                continue
            wp.set(name, rd)
            edited_stamps[name] = tensor_bytes_sha256(t)
            if stamp_base:
                stamps[name] = ck.tensor_sha256(key)
            continue
        diff = t.detach().float().cpu() - ck.get(key).float()
        if atol > 0:
            diff = torch.where(diff.abs() > atol, diff, torch.zeros_like(diff))
        if not bool((diff != 0).any()):
            continue
        wp.set(name, encode_delta(diff, compression, rank=rank, lowrank_tol=lowrank_tol))
        if stamp_base:
            stamps[name] = ck.tensor_sha256(key)
    if not wp.all_tensor_names():
        raise ValueError("Edited checkpoint is identical to the base model (no delta to extract).")
    wp.metadata["diff_source"] = "<in-memory>" if isinstance(edited, Mapping) else Path(str(edited)).name
    wp.metadata["diff_atol"] = str(atol)
    if stamps:
        wp.metadata["base_sha256"] = json.dumps(stamps)
    if edited_stamps:
        wp.metadata["edited_sha256"] = json.dumps(edited_stamps)
    if skipped:
        wp.metadata["diff_skipped"] = json.dumps(skipped)
    for k, v in (extra_metadata or {}).items():
        wp.metadata[str(k)] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    if out_patch_path is not None:
        _write_patch(out_patch_path, list(wp.items()), wp.metadata, wp.model_id, wp.description)
    return wp


def stamp_patch(
    patch: Union[WeightPatch, str, Path],
    base_model: Optional[Union[str, Path]] = None,
    out_path: Optional[Union[str, Path]] = None,
) -> WeightPatch:
    """Record the SHA-256 of every base tensor the patch touches in its metadata (`base_sha256`), so that
    `verify_patch` can detect a different base revision. Saves to `out_path` if given (storage kinds kept)."""
    wp = load_patch(patch)
    base_id = str(base_model) if base_model is not None else wp.model_id
    if not base_id:
        raise ValueError("Base model not specified and patch metadata has no 'model_id'.")
    ck = Checkpoint.from_model(base_id)
    stamps = {}
    for name in wp.all_tensor_names():
        key = ck.resolve(name)
        if key is None:
            raise KeyError(f"Patch tensor '{name}' not found in base model {base_id}")
        stamps[name] = ck.tensor_sha256(key)
    wp.metadata["base_sha256"] = json.dumps(stamps)
    wp.model_id = wp.model_id or base_id
    if out_path is not None:
        _write_patch(out_path, list(wp.items()), wp.metadata, wp.model_id, wp.description)
    return wp


# ----------------------------------------------------------------------------------------------
# Shard-level HF materialization & loader
# ----------------------------------------------------------------------------------------------
def apply_to_hf_model(
    patch: Union[WeightPatch, str, Path],
    output_dir: Union[str, Path],
    base_model: Optional[str] = None,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Materialize a FULL patched Hugging Face model directory at the `.safetensors` shard level (CPU only):
    untouched shards are copied byte-for-byte; touched tensors are updated in their original dtype.
    Bitwise identical to `apply_patch` on the same base weights.
    """
    wp = load_patch(patch)
    wp.validate()
    if wp.has_replace and float(alpha) != 1.0:
        raise ValueError("patch contains raw-bit replace tensors; only alpha = 1 is allowed")
    base_id = base_model or wp.model_id
    if not base_id:
        raise ValueError("Base model not specified and patch metadata has no 'model_id'.")
    base_path = resolve_model_dir(base_id)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shard_files: List[Path] = []
    for item in base_path.iterdir():
        if item.is_file() and not item.name.startswith("._"):
            if item.suffix == ".safetensors":
                shard_files.append(item)
            else:
                shutil.copy2(item, out_path / item.name)
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors shards found in base model dir: {base_path}")

    patch_names = wp.all_tensor_names()
    applied: Dict[str, str] = {}
    patched_shards: List[str] = []
    for sf in sorted(shard_files):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            shard_keys = set(f.keys())
            shard_meta = dict(f.metadata() or {})
            matches = {}
            for pn in patch_names:
                rk = resolve_param_key(pn, shard_keys) if pn not in applied else None
                if rk is not None:
                    matches[pn] = rk
            if not matches:
                shutil.copy2(sf, out_path / sf.name)
                continue
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for pn, sk in matches.items():
            orig_t = tensors[sk]
            d = wp.get(pn)
            if tuple(d.shape) != tuple(orig_t.shape):
                raise ValueError(f"Shape mismatch on '{sk}': patch {tuple(d.shape)} vs base {tuple(orig_t.shape)}")
            if isinstance(d, ReplaceDelta):
                d.check_target(orig_t, sk)
                new = d.replace_into(orig_t)
            elif isinstance(d, SparseDelta):
                new = orig_t.clone()
                if d.kind == "rows":
                    new[d.indices] = _add(orig_t[d.indices], d.values, alpha).to(orig_t.dtype)
                else:
                    new[:, d.indices] = _add(orig_t[:, d.indices], d.values, alpha).to(orig_t.dtype)
            else:
                new = _add(orig_t, _dense_of(d), alpha).to(orig_t.dtype)
            tensors[sk] = new.contiguous()
            applied[pn] = sk
        shard_meta["wspflow_patched"] = "true"
        shard_meta["wspflow_patch_description"] = wp.description
        st_save_file(tensors, str(out_path / sf.name), metadata=shard_meta)
        patched_shards.append(sf.name)

    if len(applied) != len(patch_names):
        missing = sorted(set(patch_names) - set(applied))
        raise RuntimeError(f"Only matched {len(applied)}/{len(patch_names)} patch tensors across base shards; missing {missing[:5]}")

    prov = {
        "base_model": base_id,
        "alpha": alpha,
        "applied_tensors": sorted(applied.values()),
        "patched_shards": patched_shards,
        "patch_summary": wp.summary(),
    }
    (out_path / "wspflow_patch_info.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return prov


def from_pretrained_patched(
    patch: Union[WeightPatch, str, Path],
    base_model: Optional[str] = None,
    alpha: float = 1.0,
    dtype: Any = "auto",
    device_map: Any = "auto",
    **hf_kwargs,
):
    """One-line loader: base HF model + tokenizer with the patch applied in memory.
    Returns `(model, tokenizer, rollback_handle)`. Requires `transformers`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    wp = load_patch(patch)
    base_id = base_model or wp.model_id
    if not base_id:
        raise ValueError("Base model not specified and patch metadata has no 'model_id'.")
    if isinstance(dtype, str) and dtype != "auto":
        dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map=device_map, **hf_kwargs)
    handle = apply_patch(model, wp, alpha=alpha)
    return model, tok, handle
