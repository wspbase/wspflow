"""
Conflict detection, merging, stacking and regression bisection for WSP patches
(dense, sparse and low-rank tensors).

  inspect_conflicts(a, b)    parameter-support overlap (exact), MLP neuron overlap, output-subspace overlap
  merge_patches(a, b, mode)  "sum" | "orthogonal"; sparse-disjoint fast path keeps the result sparse and exact
  stack_patches(patches)     left fold of merge_patches (earlier patches have priority in orthogonal mode)
  bisect_patches(model, patches, eval_fn, min_score)   git-bisect over a patch stack with bit-exact rollback
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from .patch import LowRankDelta, SparseDelta, WeightPatch, apply_patch, load_patch

PatchLike = Union[WeightPatch, str, Any]

_MLP_ROW = re.compile(r"^(.*)\.(gate_proj|up_proj|w1|w3)\.weight$")
_MLP_COL = re.compile(r"^(.*)\.(down_proj|w2)\.weight$")


def _canon(name: str) -> str:
    """Prefix-insensitive name (model.language_model.layers.N == model.layers.N)."""
    for p in ("model.language_model.", "language_model.model."):
        if name.startswith(p):
            return "model." + name[len(p):]
    return name


def _subspace_basis(delta: torch.Tensor, energy_threshold: float = 0.99, max_rank: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left (U) and right (V) orthonormal bases capturing `energy_threshold` of ΔW's energy."""
    if delta.ndim != 2:
        return torch.empty(0), torch.empty(0)
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    total = float((s ** 2).sum().item())
    if total < 1e-18:
        return torch.empty((delta.shape[0], 0)), torch.empty((delta.shape[1], 0))
    cum = torch.cumsum(s ** 2, dim=0) / total
    k = int((cum < energy_threshold).sum().item()) + 1
    k = max(1, min(k, max_rank, s.shape[0]))
    return u[:, :k], vh[:k, :].T


def _support_lines(d) -> Tuple[Optional[str], Set[int]]:
    """('rows'|'cols', indices) describing which full rows/cols a delta touches (sparse: exact; dense: nonzero)."""
    if isinstance(d, SparseDelta):
        return d.kind, set(d.indices.tolist())
    return None, set()


def _mask(d) -> torch.Tensor:
    dense = d.to_dense() if isinstance(d, (SparseDelta, LowRankDelta)) else d.float()
    return dense != 0


def _support_overlap(da, db) -> int:
    """Exact number of parameter entries written by both deltas."""
    if isinstance(da, SparseDelta) and isinstance(db, SparseDelta):
        ia, ib = set(da.indices.tolist()), set(db.indices.tolist())
        if da.kind == db.kind:
            shared = sorted(ia & ib)
            if not shared:
                return 0
            pa = {j: k for k, j in enumerate(da.indices.tolist())}
            pb = {j: k for k, j in enumerate(db.indices.tolist())}
            if da.kind == "rows":
                va = da.values[[pa[j] for j in shared]] != 0
                vb = db.values[[pb[j] for j in shared]] != 0
            else:
                va = da.values[:, [pa[j] for j in shared]] != 0
                vb = db.values[:, [pb[j] for j in shared]] != 0
            return int((va & vb).sum().item())
    return int((_mask(da) & _mask(db)).sum().item())


def _touched_neurons(name: str, d) -> Optional[Tuple[str, Set[int]]]:
    """MLP neuron ids a tensor delta touches: gate/up rows, down cols. None for non-MLP tensors."""
    m_row, m_col = _MLP_ROW.match(_canon(name)), _MLP_COL.match(_canon(name))
    if not (m_row or m_col):
        return None
    axis = "rows" if m_row else "cols"
    prefix = (m_row or m_col).group(1)
    if isinstance(d, SparseDelta) and d.kind == axis:
        return prefix, set(d.indices.tolist())
    nz = _mask(d)
    if nz.ndim != 2:
        return None
    lines = nz.any(dim=1) if axis == "rows" else nz.any(dim=0)
    return prefix, set(lines.nonzero().flatten().tolist())


def _neuron_sets(wp: WeightPatch) -> Dict[str, Set[int]]:
    out: Dict[str, Set[int]] = {}
    for name, d in wp.items():
        t = _touched_neurons(name, d)
        if t is not None:
            out.setdefault(t[0], set()).update(t[1])
    return out


def inspect_conflicts(patch_a: PatchLike, patch_b: PatchLike, energy_threshold: float = 0.99) -> Dict[str, Any]:
    """
    Measure interference between two patches:
      - shared tensors (prefix-insensitive names)
      - support_overlap: exact number of parameter entries both patches write (0 => parameter-disjoint)
      - sparse_index_overlap: shared row/col indices when both deltas are sparse along the same axis
      - output_subspace_overlap: ||P_A ΔB||/||ΔB||, P_A the projector on ΔA's principal output subspace
        (functional overlap: how much B writes along what A writes)
      - neuron_overlap: per MLP block, which neurons each patch touches (gate/up rows, down cols) and the shared ones
    severity: "none" when parameter-disjoint, else high/medium/low by output-subspace overlap.
    """
    pa, pb = load_patch(patch_a), load_patch(patch_b)
    ca = {_canon(n): n for n in pa.all_tensor_names()}
    cb = {_canon(n): n for n in pb.all_tensor_names()}
    shared = sorted(set(ca) & set(cb))
    details: List[Dict[str, Any]] = []
    max_overlap = 0.0
    for c in shared:
        da, db = pa.get(ca[c]), pb.get(cb[c])
        A, B = pa.get_dense_delta(ca[c]), pb.get_dense_delta(cb[c])
        na, nb = float(A.norm()), float(B.norm())
        flat_cos = float((A.flatten() @ B.flatten()).item() / max(na * nb, 1e-12))
        sub = abs(flat_cos)
        if A.ndim == 2 and na > 1e-12 and nb > 1e-12:
            ua, _ = _subspace_basis(A, energy_threshold)
            if ua.shape[1] > 0:
                sub = float((ua @ (ua.T @ B)).norm().item() / nb)
        sup = _support_overlap(da, db)
        row: Dict[str, Any] = {"name": ca[c], "storage_a": pa.storage_of(ca[c]), "storage_b": pb.storage_of(cb[c]),
                               "norm_a": round(na, 6), "norm_b": round(nb, 6), "flat_cosine": round(flat_cos, 4),
                               "output_subspace_overlap": round(sub, 4), "support_overlap": sup}
        if isinstance(da, SparseDelta) and isinstance(db, SparseDelta):
            ia, ib = set(da.indices.tolist()), set(db.indices.tolist())
            row["sparse_kinds"] = [da.kind, db.kind]
            row["sparse_index_overlap"] = sorted(ia & ib) if da.kind == db.kind else None
        if sup == 0:
            row["severity"] = "none"
        else:
            max_overlap = max(max_overlap, sub)
            row["severity"] = "high" if sub > 0.5 else ("medium" if sub > 0.15 else "low")
        details.append(row)

    na_, nb_ = _neuron_sets(pa), _neuron_sets(pb)
    neuron_overlap = {}
    for blk in sorted(set(na_) | set(nb_)):
        a, b = na_.get(blk, set()), nb_.get(blk, set())
        neuron_overlap[blk] = {"a": sorted(a)[:64], "b": sorted(b)[:64], "shared": sorted(a & b)[:64],
                               "num_a": len(a), "num_b": len(b), "num_shared": len(a & b)}
    return {
        "num_tensors_a": len(ca),
        "num_tensors_b": len(cb),
        "shared_tensors": len(shared),
        "parameter_disjoint": all(d["support_overlap"] == 0 for d in details),
        "max_subspace_overlap": round(max_overlap, 4),
        "neuron_overlap": neuron_overlap,
        "conflicts": details,
    }


def _scaled(d, alpha: float):
    if isinstance(d, (SparseDelta, LowRankDelta)):
        return d.scaled(alpha)
    return d.detach().float() * float(alpha)


def _sparse_union(da: SparseDelta, db: SparseDelta) -> SparseDelta:
    """Exact sum of two same-axis sparse deltas as a sparse delta on the union of indices."""
    idx = sorted(set(da.indices.tolist()) | set(db.indices.tolist()))
    pos = {j: k for k, j in enumerate(idx)}
    if da.kind == "rows":
        vals = torch.zeros(len(idx), da.shape[1])
        for d in (da, db):
            vals[[pos[j] for j in d.indices.tolist()]] += d.values
    else:
        vals = torch.zeros(da.shape[0], len(idx))
        for d in (da, db):
            vals[:, [pos[j] for j in d.indices.tolist()]] += d.values
    return SparseDelta(da.kind, torch.tensor(idx, dtype=torch.long), vals, da.shape)


def merge_patches(
    patch_a: PatchLike,
    patch_b: PatchLike,
    mode: str = "orthogonal",
    alpha_a: float = 1.0,
    alpha_b: float = 1.0,
    energy_threshold: float = 0.99,
    *,
    sparse_fast_path: bool = True,
) -> WeightPatch:
    """
    Compose two patches into one.

    - "sum":        ΔW = a·ΔA + b·ΔB
    - "orthogonal": on shared tensors, ΔB is projected off ΔA's principal output subspace
                    (ΔB⊥ = (I − U_A U_Aᵀ) ΔB) so B cannot overwrite what A writes.
    Sparse fast path (default): when both deltas are sparse along the same axis, a parameter-disjoint pair
    (no shared rows/cols — e.g. two different neurons of one MLP) is merged as an exact sparse union with zero
    conflict (no parameter is written twice; each neuron's write vector is kept intact); in "sum" mode any
    same-axis sparse pair is summed sparsely. Tensors present in only one patch keep their storage kind.
    Set `sparse_fast_path=False` to force the dense projection (also between disjoint neurons).
    """
    if mode not in ("sum", "orthogonal"):
        raise ValueError(f"Unsupported merge mode: {mode}. Use 'sum' or 'orthogonal'.")
    pa, pb = load_patch(patch_a), load_patch(patch_b)
    ca = {_canon(n): n for n in pa.all_tensor_names()}
    cb = {_canon(n): n for n in pb.all_tensor_names()}
    out = WeightPatch(deltas={}, model_id=pa.model_id or pb.model_id,
                      description=f"Merged ({mode}): [{pa.description or 'patch_a'}] + [{pb.description or 'patch_b'}]")
    fast, projected = [], []
    for c in sorted(set(ca) | set(cb)):
        if c in ca and c not in cb:
            out.set(ca[c], _scaled(pa.get(ca[c]), alpha_a))
            continue
        if c in cb and c not in ca:
            out.set(cb[c], _scaled(pb.get(cb[c]), alpha_b))
            continue
        name = ca[c]
        da, db = _scaled(pa.get(name), alpha_a), _scaled(pb.get(cb[c]), alpha_b)
        if (sparse_fast_path and isinstance(da, SparseDelta) and isinstance(db, SparseDelta) and da.kind == db.kind
                and (mode == "sum" or not (set(da.indices.tolist()) & set(db.indices.tolist())))):
            out.set(name, _sparse_union(da, db))
            fast.append(name)
            continue
        A = da.to_dense() if isinstance(da, (SparseDelta, LowRankDelta)) else da
        B = db.to_dense() if isinstance(db, (SparseDelta, LowRankDelta)) else db
        if mode == "sum":
            out.set(name, (A + B).contiguous())
        elif A.ndim == 2:
            ua, _ = _subspace_basis(A, energy_threshold=energy_threshold)
            B_orth = B - ua @ (ua.T @ B) if ua.shape[1] > 0 else B
            out.set(name, (A + B_orth).contiguous())
            projected.append(name)
        else:
            na2 = float((A.flatten() @ A.flatten()).item())
            B_orth = B - ((B.flatten() @ A.flatten()) / na2) * A if na2 > 1e-12 else B
            out.set(name, (A + B_orth).contiguous())
            projected.append(name)
    out.metadata = {"merge_mode": mode, "alpha_a": str(alpha_a), "alpha_b": str(alpha_b),
                    "merge_sparse_fast_path": json.dumps(fast), "merge_projected": json.dumps(projected)}
    return out


def stack_patches(
    patches: Sequence[PatchLike],
    mode: str = "orthogonal",
    alphas: Optional[Sequence[float]] = None,
    energy_threshold: float = 0.99,
    *,
    sparse_fast_path: bool = True,
) -> WeightPatch:
    """Merge N >= 2 patches left to right: ((p0 ⊕ p1) ⊕ p2) ⊕ ... In orthogonal mode each later patch is
    projected off everything merged before it, so list order is priority order."""
    if len(patches) < 2:
        raise ValueError("stack_patches needs at least 2 patches")
    al = list(alphas) if alphas is not None else [1.0] * len(patches)
    if len(al) != len(patches):
        raise ValueError("alphas must match the number of patches")
    loaded = [load_patch(p) for p in patches]
    acc = merge_patches(loaded[0], loaded[1], mode=mode, alpha_a=al[0], alpha_b=al[1],
                        energy_threshold=energy_threshold, sparse_fast_path=sparse_fast_path)
    for p, a in zip(loaded[2:], al[2:]):
        acc = merge_patches(acc, p, mode=mode, alpha_a=1.0, alpha_b=a,
                            energy_threshold=energy_threshold, sparse_fast_path=sparse_fast_path)
    acc.description = f"Stack ({mode}) of {len(loaded)} patches: " + " | ".join(p.description or f"patch_{i}" for i, p in enumerate(loaded))
    acc.metadata.update({"stack_mode": mode, "stack_alphas": json.dumps(al), "stack_size": str(len(loaded))})
    return acc


def bisect_patches(
    model: torch.nn.Module,
    patches: Sequence[PatchLike],
    eval_fn: Callable[[torch.nn.Module], float],
    min_score: float,
) -> Dict[str, Any]:
    """
    `git bisect` over a patch stack: find the first patch k such that applying patches[0..k] (in order) makes
    `eval_fn(model) < min_score`, assuming once the stack is bad it stays bad. Uses O(log n) evaluations; every
    probe applies a prefix and rolls it back in reverse order (weights are bit-exactly restored afterwards).

    Returns {"status": "found" | "no_regression" | "baseline_fails", "first_bad_index", "first_bad_description",
             "scores": {prefix_len: score}, "n_evals"}.
    """
    wps = [load_patch(p) for p in patches]
    n = len(wps)
    scores: Dict[int, float] = {}

    def score(k: int) -> float:
        if k not in scores:
            handles = []
            try:
                for wp in wps[:k]:
                    handles.append(apply_patch(model, wp))
                with torch.no_grad():
                    scores[k] = float(eval_fn(model))
            finally:
                for h in reversed(handles):
                    h.rollback()
        return scores[k]

    def result(status, idx=None):
        return {"status": status, "first_bad_index": idx,
                "first_bad_description": wps[idx].description if idx is not None else None,
                "scores": dict(sorted(scores.items())), "n_evals": len(scores), "min_score": min_score}

    if score(0) < min_score:
        return result("baseline_fails")
    if n == 0 or score(n) >= min_score:
        return result("no_regression")
    lo, hi = 0, n  # prefix lo is good, prefix hi is bad
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if score(mid) >= min_score:
            lo = mid
        else:
            hi = mid
    return result("found", hi - 1)
