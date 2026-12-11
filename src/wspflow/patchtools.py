"""
Patch-file tools that never touch model weights: `inspect_patch` (what a patch writes and how compactly) and
`diff_patches` (do two patches write any common weight entry).

Kinds: `sparse_rows`, `sparse_cols`, `low_rank`, `replace` (raw bits), `dense`.

Write support ("slots") per tensor, used for collisions:
  sparse_rows  stored rows x all columns          sparse_cols  all rows x stored columns
  low_rank     rows where U != 0 x cols where Vt != 0
  replace      the listed flat entries             dense        every entry
Two patches collide when some (row, col) entry of one tensor is in both supports. This matches SkillBank `install`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch

from .patch import LowRankDelta, ReplaceDelta, SparseDelta, WeightPatch, _dense_of, load_patch, resolve_patch_path

KIND = {"sparse_rows": "sparse_rows", "sparse_cols": "sparse_cols", "lowrank": "low_rank", "replace": "replace", "dense": "dense"}
PathOrPatch = Union[str, Path, WeightPatch]


def canonical_name(name: str) -> str:
    """Prefix-insensitive tensor name (model.language_model.layers.N == language_model.model.layers.N == model.layers.N)."""
    for p in ("model.language_model.", "language_model.model."):
        if name.startswith(p):
            return "model." + name[len(p):]
    return name


def layer_index(name: str) -> Optional[int]:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------------------------------------- inspect
def _tensor_row(name: str, d, storage: str) -> Dict[str, Any]:
    shape = tuple(int(s) for s in d.shape)
    numel = int(math.prod(shape)) if shape else 1
    row: Dict[str, Any] = {"tensor": name, "kind": KIND[storage], "shape": list(shape), "layer": layer_index(name)}
    if isinstance(d, ReplaceDelta):
        row.update({"dtype": d.dtype, "edited_scalars": d.num_entries, "stored_bytes": d.nbytes, "all_entries": d.indices is None,
                    "dense_fp32_bytes": numel * 4})
        return row
    if isinstance(d, SparseDelta):
        k = int(d.indices.numel())
        row.update({"num_indices": k, "indices": d.indices.tolist()[:16], "edited_scalars": int(d.values.numel()),
                    "stored_bytes": d.nbytes})
        vals = d.values
    elif isinstance(d, LowRankDelta):
        ur = int((d.U != 0).any(dim=1).sum())
        vc = int((d.Vt != 0).any(dim=0).sum())
        row.update({"rank": d.rank, "lowrank_rel_error": d.rel_error, "edited_scalars": ur * vc, "stored_bytes": d.nbytes})
        vals = d.to_dense() if numel <= 50_000_000 else None
    else:
        vals = _dense_of(d)
        row.update({"edited_scalars": numel, "stored_bytes": numel * 4})
    if vals is not None:
        row.update({"nonzero": int((vals != 0).sum()), "delta_l2": float(vals.double().norm()),
                    "delta_linf": float(vals.abs().max()) if vals.numel() else 0.0})
    row["dense_fp32_bytes"] = numel * 4
    return row


def inspect_patch(patch: PathOrPatch, base: Optional[Union[str, Path]] = None, token=None, endpoint: Optional[str] = None) -> Dict[str, Any]:
    """Keys, kinds, edited scalar counts, stored size vs. dense size (and vs. the base tensors when `base` is given:
    header-only, through `wspflow.extract.open_source`), and the full metadata."""
    file_bytes = None
    if not isinstance(patch, WeightPatch):
        p = Path(resolve_patch_path(patch))
        file_bytes = p.stat().st_size
    wp = load_patch(patch)
    rows = [_tensor_row(n, d, wp.storage_of(n)) for n, d in wp.items()]
    rep: Dict[str, Any] = {"model_id": wp.model_id, "description": wp.description, "format": wp.metadata.get("format", ""),
                           "file_bytes": file_bytes, "num_tensors": len(rows),
                           "edited_scalars": sum(r["edited_scalars"] for r in rows),
                           "stored_bytes": sum(r["stored_bytes"] for r in rows),
                           "dense_fp32_bytes": sum(r["dense_fp32_bytes"] for r in rows),
                           "kinds": sorted({r["kind"] for r in rows}), "tensors": rows}
    rep["compression_vs_dense_fp32"] = rep["dense_fp32_bytes"] / max(rep["stored_bytes"], 1)
    if base is not None:
        from .extract import open_source

        from ._shards import resolve_param_key

        src = open_source(base, token, endpoint)
        ts = src.tensors()
        tot_base = 0
        for r in rows:
            k = resolve_param_key(r["tensor"], ts)
            if k is None:
                r["base_tensor"] = None
                continue
            t = ts[k]
            r.update({"base_tensor": k, "base_dtype": t.dtype, "base_tensor_bytes": t.nbytes,
                      "compression_vs_base_tensor": t.nbytes / max(r["stored_bytes"], 1)})
            tot_base += t.nbytes
        rep.update({"base": src.ref, "base_params": sum(t.numel for t in ts.values()),
                    "base_checkpoint_bytes": sum(t.nbytes for t in ts.values()),
                    "touched_base_tensor_bytes": tot_base, "header_bytes_fetched": src.bytes_fetched})
        rep["pct_model_scalars_edited"] = 100.0 * rep["edited_scalars"] / max(rep["base_params"], 1)
        if file_bytes:
            rep["checkpoint_over_patch_file"] = rep["base_checkpoint_bytes"] / file_bytes
    rep["metadata"] = dict(wp.metadata)
    return rep


def format_inspect_table(rep: Dict[str, Any]) -> str:
    lines = [f"model_id: {rep['model_id']}", f"format:   {rep['format']}   file: {rep['file_bytes']} bytes   tensors: {rep['num_tensors']}",
             f"edited scalars: {rep['edited_scalars']:,}   stored: {rep['stored_bytes']:,} B   "
             f"dense fp32 equivalent: {rep['dense_fp32_bytes']:,} B   ({rep['compression_vs_dense_fp32']:.1f}x)"]
    if "base_params" in rep:
        lines.append(f"base: {rep['base']}   params: {rep['base_params']:,}   edited: {rep['pct_model_scalars_edited']:.6f}%   "
                     f"checkpoint/patch file: {rep.get('checkpoint_over_patch_file', float('nan')):.0f}x")
    lines.append("")
    w = max([len(r["tensor"]) for r in rep["tensors"]] + [6])
    lines.append(f"{'tensor':<{w}}  {'kind':<11}  {'shape':<16}  {'detail':<18}  {'edited':>12}  {'stored B':>10}")
    for r in rep["tensors"]:
        det = (f"k={r['num_indices']}" if "num_indices" in r else f"r={r['rank']}" if "rank" in r
               else r.get("dtype", ""))
        lines.append(f"{r['tensor']:<{w}}  {r['kind']:<11}  {str(tuple(r['shape'])):<16}  {det:<18}  "
                     f"{r['edited_scalars']:>12,}  {r['stored_bytes']:>10,}")
    if rep.get("metadata"):
        lines.append("")
        lines.append("metadata:")
        for k in sorted(rep["metadata"]):
            v = str(rep["metadata"][k])
            lines.append(f"  {k}: {v if len(v) <= 160 else v[:157] + '...'}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- collisions
ALL = None  # "every index" marker in a product support


def _support(d, storage: str) -> Tuple[str, Any, Any, Tuple[int, ...]]:
    shape = tuple(int(s) for s in d.shape)
    if isinstance(d, ReplaceDelta):
        return "flat", set(d.flat_indices.tolist()), None, shape
    if isinstance(d, SparseDelta):
        idx = set(d.indices.tolist())
        return ("prod", idx, ALL, shape) if d.kind == "rows" else ("prod", ALL, idx, shape)
    if isinstance(d, LowRankDelta):
        r = (d.U != 0).any(dim=1)
        c = (d.Vt != 0).any(dim=0)
        rs = ALL if bool(r.all()) else set(torch.nonzero(r).flatten().tolist())
        cs = ALL if bool(c.all()) else set(torch.nonzero(c).flatten().tolist())
        return "prod", rs, cs, shape
    return "prod", ALL, ALL, shape


def _inter(a, b, n: int):
    if a is ALL:
        return b
    if b is ALL:
        return a
    return a & b


def _size(s, n: int) -> int:
    return n if s is ALL else len(s)


def _overlap(sa, sb) -> Dict[str, Any]:
    ka, ra, ca, shape = sa
    kb, rb, cb, _ = sb
    nrow = shape[0] if shape else 1
    ncol = shape[1] if len(shape) >= 2 else 1
    if len(shape) > 2:
        ncol = int(math.prod(shape[1:]))
    if ka == "prod" and kb == "prod":
        rr, cc = _inter(ra, rb, nrow), _inter(ca, cb, ncol)
        n = _size(rr, nrow) * _size(cc, ncol)
        return {"overlap_entries": n,
                "overlap_rows": "all" if rr is ALL else sorted(rr)[:32], "overlap_cols": "all" if cc is ALL else sorted(cc)[:32]}
    if ka == "flat" and kb == "flat":
        f = ra & rb
        return {"overlap_entries": len(f), "overlap_flat": sorted(f)[:32]}
    flat, (r, c) = (ra, (rb, cb)) if ka == "flat" else (rb, (ra, ca))
    hit = [f for f in flat if (r is ALL or f // ncol in r) and (c is ALL or f % ncol in c)]
    return {"overlap_entries": len(hit), "overlap_flat": sorted(hit)[:32]}


def diff_patches(patch_a: PathOrPatch, patch_b: PathOrPatch) -> Dict[str, Any]:
    """Exact slot-level collision report between two patches. `clean` is True when no weight entry is written by both."""
    wa, wb = load_patch(patch_a), load_patch(patch_b)
    na = {canonical_name(n): n for n in wa.all_tensor_names()}
    nb = {canonical_name(n): n for n in wb.all_tensor_names()}
    shared = sorted(set(na) & set(nb))
    collisions: List[Dict[str, Any]] = []
    disjoint: List[str] = []
    for c in shared:
        da, db = wa.get(na[c]), wb.get(nb[c])
        if tuple(da.shape) != tuple(db.shape):
            collisions.append({"tensor": c, "error": f"shape mismatch {tuple(da.shape)} vs {tuple(db.shape)}",
                               "overlap_entries": None})
            continue
        sa, sb = _support(da, wa.storage_of(na[c])), _support(db, wb.storage_of(nb[c]))
        ov = _overlap(sa, sb)
        if ov["overlap_entries"]:
            collisions.append({"tensor": c, "a_kind": KIND[wa.storage_of(na[c])], "b_kind": KIND[wb.storage_of(nb[c])], **ov})
        else:
            disjoint.append(c)
    return {"a": str(patch_a) if not isinstance(patch_a, WeightPatch) else wa.model_id,
            "b": str(patch_b) if not isinstance(patch_b, WeightPatch) else wb.model_id,
            "a_model_id": wa.model_id, "b_model_id": wb.model_id,
            "same_model_id": bool(wa.model_id) and wa.model_id == wb.model_id,
            "clean": not collisions, "tensors_a": len(na), "tensors_b": len(nb),
            "shared_tensors": shared, "shared_disjoint": disjoint, "collisions": collisions,
            "colliding_entries": sum(c["overlap_entries"] or 0 for c in collisions)}


def format_diff_table(rep: Dict[str, Any]) -> str:
    lines = [f"A: {rep['a']}  ({rep['tensors_a']} tensors)", f"B: {rep['b']}  ({rep['tensors_b']} tensors)",
             f"shared tensors: {len(rep['shared_tensors'])}   disjoint on shared: {len(rep['shared_disjoint'])}   "
             f"collisions: {len(rep['collisions'])}"]
    for c in rep["collisions"]:
        if c.get("error"):
            lines.append(f"  COLLISION {c['tensor']}: {c['error']}")
            continue
        where = ", ".join(f"{k.split('_', 1)[1]}={v}" for k, v in c.items() if k.startswith("overlap_") and k != "overlap_entries")
        lines.append(f"  COLLISION {c['tensor']} [{c['a_kind']} x {c['b_kind']}]: {c['overlap_entries']:,} entries ({where})")
    lines.append("RESULT: clean (patches compose without shared entries)" if rep["clean"] else "RESULT: CONFLICT")
    return "\n".join(lines)
