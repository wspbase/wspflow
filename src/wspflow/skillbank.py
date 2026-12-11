"""
SkillBank management for patched Hugging Face model directories (CPU only, shard level).

A SkillBank model dir is a normal HF checkpoint plus:
  skillbank_manifest.json      {"format": "wsp-skillbank-v1", "base_model", "skills": [...], "weights_sha256": {...}}
  skills/<name>.safetensors    the skill's wspflow delta patch (as installed)
  skills/<name>.backup.safetensors   exact original entries the skill overwrote (native dtype; written by `install`)

Operations
  list_skills(model_dir)                         -> manifest summary (layers, indices, param counts, SHA-256, licence)
  install_skill(model_dir, patch, name=None)     -> collision check, bit-exact backup, in-place apply, manifest update
  remove_skill(model_dir, name, base=None)       -> restore exactly that skill's entries (from its backup, or, for
                                                    checkpoints built without backups, from the base model), manifest update

Exactness: `install` uses the same float32 op order as `apply_patch` / `apply_to_hf_model` (base + delta, cast back to the
stored dtype), so install == apply bitwise; `remove` writes back the saved native-dtype entries, so install -> remove
restores every tensor bit-for-bit and leaves other skills untouched (slots are disjoint by construction).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from ._shards import Checkpoint, resolve_model_dir
from .patch import _INT_VIEW, ReplaceDelta, SparseDelta, _add, _dense_of, load_patch

MANIFEST = "skillbank_manifest.json"
FORMAT = "wsp-skillbank-v1"
PathLike = Union[str, Path]


class SkillBankError(RuntimeError):
    """Raised for collisions, unknown skills, missing backups, or manifest problems (model dir left unchanged)."""


# --------------------------------------------------------------------------------------------- manifest helpers
def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(model_dir: PathLike) -> Dict[str, Any]:
    p = Path(model_dir) / MANIFEST
    if not p.exists():
        cfg = Path(model_dir) / "config.json"
        base = json.loads(cfg.read_text(encoding="utf-8")).get("_name_or_path", "") if cfg.exists() else ""
        return {"format": FORMAT, "base_model": base, "skills": [], "weights_sha256": {}}
    man = json.loads(p.read_text(encoding="utf-8"))
    if man.get("format") != FORMAT:
        raise SkillBankError(f"{p}: unsupported manifest format {man.get('format')!r} (expected {FORMAT!r})")
    return man


def _write_manifest(model_dir: Path, man: Dict[str, Any]) -> None:
    man["weights_sha256"] = {f.name: _sha_file(f) for f in sorted(model_dir.glob("*.safetensors")) if not f.name.startswith("._")}
    tmp = model_dir / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmp, model_dir / MANIFEST)


def _layers_of(names: List[str]) -> List[int]:
    out = set()
    for n in names:
        m = re.search(r"layers\.(\d+)\.", n)
        if m:
            out.add(int(m.group(1)))
    return sorted(out)


def _skill_record(name: str, wp, patch_file: str, patch_sha: str, backup_file: Optional[str]) -> Dict[str, Any]:
    rec = {"name": name, "description": wp.description, "patch_file": patch_file, "patch_sha256": patch_sha,
           "license": wp.metadata.get("license", ""), "attribution": wp.metadata.get("attribution", ""),
           "tensors": [], "param_count": 0}
    if backup_file:
        rec["backup_file"] = backup_file
    for tname, d in wp.items():
        if isinstance(d, ReplaceDelta):
            n = d.num_entries
            rec["tensors"].append({"tensor": tname, "storage": "replace", "dtype": d.dtype,
                                   "indices": "all" if d.indices is None else [int(i) for i in d.indices], "entries": n})
        elif isinstance(d, SparseDelta):
            n = int(d.values.numel())
            rec["tensors"].append({"tensor": tname, "storage": "sparse_" + d.kind, "indices": [int(i) for i in d.indices], "entries": n})
        else:
            n = int(_dense_of(d).numel())
            rec["tensors"].append({"tensor": tname, "storage": "dense", "indices": "all", "entries": n})
        rec["param_count"] += n
    return rec


# --------------------------------------------------------------------------------------------- slots / collisions
def _slots(rec_tensors: List[dict], ck: Checkpoint) -> Dict[str, Tuple[str, set]]:
    """tensor key -> list of (kind, index set); kind in rows / cols / flat (single entries) / dense."""
    out: Dict[str, List[Tuple[str, set]]] = {}
    for t in rec_tensors:
        key = ck.resolve(t["tensor"])
        if key is None:
            raise SkillBankError(f"tensor {t['tensor']!r} not found in the model checkpoint")
        if t["storage"] == "dense" or t["indices"] == "all":
            kind = "dense"
        elif t["storage"] == "replace":
            kind = "flat"
        else:
            kind = t["storage"].split("_", 1)[1]
        out.setdefault(key, []).append((kind, set() if kind == "dense" else set(int(i) for i in t["indices"])))
    return out


def _entry_overlap(k1: str, i1: set, k2: str, i2: set, shape) -> list:
    """Overlapping slots of two non-dense slot sets on one tensor (rows/cols/flat entries)."""
    if k1 == k2:
        return sorted(i1 & i2)
    ncol = int(shape[-1]) if len(shape) >= 2 else 1
    if {k1, k2} == {"rows", "cols"}:
        return ["row/col cross"] if i1 and i2 else []
    flat, (k, other) = (i1, (k2, i2)) if k1 == "flat" else (i2, (k1, i1))
    if k == "rows":
        return sorted(f for f in flat if f // ncol in other)
    return sorted(f for f in flat if f % ncol in other)


def find_collisions(man: Dict[str, Any], new_tensors: List[dict], ck: Checkpoint) -> List[Dict[str, Any]]:
    """Slot overlaps between a candidate skill and every installed skill. Same tensor + overlapping rows (or cols) is a
    collision; a dense skill collides with anything on that tensor; rows vs cols of the same 2-D tensor always
    intersect (row i and col j share entry (i, j)), so they collide too."""
    new = _slots(new_tensors, ck)
    hits = []
    for s in man["skills"]:
        old = _slots(s["tensors"], ck)
        for key, nlist in new.items():
            for nk, nidx in nlist:
                for ok, oidx in old.get(key, []):
                    if nk == "dense" or ok == "dense":
                        overlap = "all"
                    else:
                        overlap = _entry_overlap(nk, nidx, ok, oidx, ck.shape(key))
                        if not overlap:
                            continue
                    hits.append({"installed_skill": s["name"], "tensor": key, "new": nk, "installed": ok, "overlap": overlap})
    return hits


# --------------------------------------------------------------------------------------------- shard I/O
def _rewrite_shards(model_dir: Path, ck: Checkpoint, updates: Dict[str, callable]) -> None:
    """Apply `updates[key](tensor) -> new tensor` shard by shard; each shard is rewritten atomically with its metadata."""
    by_file: Dict[Path, List[str]] = {}
    for key in updates:
        by_file.setdefault(ck.file_of(key), []).append(key)
    for f, keys in by_file.items():
        with safe_open(str(f), framework="pt", device="cpu") as h:
            meta = dict(h.metadata() or {})
            tensors = {k: h.get_tensor(k).clone() for k in h.keys()}
        for k in keys:
            new = updates[k](tensors[k])
            if new.dtype != tensors[k].dtype or tuple(new.shape) != tuple(tensors[k].shape):
                raise SkillBankError(f"internal: dtype/shape change on {k}")
            tensors[k] = new.contiguous()
        tmp = f.with_name(f.name + ".wsptmp")
        st_save_file(tensors, str(tmp), metadata=meta or None)
        del tensors
        gc.collect()
        os.replace(tmp, f)


# --------------------------------------------------------------------------------------------- public API
def list_skills(model_dir: PathLike, verify: bool = False) -> Dict[str, Any]:
    model_dir = Path(model_dir)
    man = read_manifest(model_dir)
    skills = []
    for s in man["skills"]:
        row = {"name": s["name"], "layers": _layers_of([t["tensor"] for t in s["tensors"]]),
               "tensors": [{"tensor": t["tensor"], "storage": t["storage"],
                            "indices": t["indices"] if t["indices"] == "all" or len(t["indices"]) <= 16 else t["indices"][:16] + ["..."]}
                           for t in s["tensors"]],
               "param_count": s.get("param_count"), "patch_sha256": s.get("patch_sha256"),
               "license": s.get("license", ""), "attribution": s.get("attribution", ""),
               "backup": "yes" if s.get("backup_file") else "no (remove restores from the base model)"}
        if verify:
            pf = model_dir / s["patch_file"]
            row["patch_file_ok"] = pf.exists() and _sha_file(pf) == s.get("patch_sha256")
        skills.append(row)
    out = {"model_dir": str(model_dir), "format": man.get("format"), "base_model": man.get("base_model"), "n_skills": len(skills), "skills": skills}
    if verify:
        cur = {f.name: _sha_file(f) for f in sorted(model_dir.glob("*.safetensors")) if not f.name.startswith("._")}
        out["weights_sha256_ok"] = (cur == man.get("weights_sha256")) if man.get("weights_sha256") else None
    return out


def install_skill(model_dir: PathLike, patch: PathLike, name: Optional[str] = None, alpha: float = 1.0) -> Dict[str, Any]:
    model_dir = Path(model_dir)
    patch = Path(patch)
    wp = load_patch(patch)
    wp.validate()
    name = name or wp.metadata.get("skill") or patch.stem
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
        raise SkillBankError(f"invalid skill name {name!r} (use letters, digits, _ . -)")
    man = read_manifest(model_dir)
    if any(s["name"] == name for s in man["skills"]):
        raise SkillBankError(f"a skill named {name!r} is already installed")
    ck = Checkpoint(model_dir)
    rec = _skill_record(name, wp, f"skills/{name}.safetensors", _sha_file(patch), f"skills/{name}.backup.safetensors")
    hits = find_collisions(man, rec["tensors"], ck)
    if hits:
        raise SkillBankError(f"slot collision installing {name!r}: {json.dumps(hits[:5])}")
    # exact backup of every entry the skill overwrites (native dtype), keyed by checkpoint tensor name
    backup: Dict[str, torch.Tensor] = {}
    updates = {}
    for tname, d in wp.items():
        key = ck.resolve(tname)
        if isinstance(d, ReplaceDelta):
            try:
                d.check_target(ck.get(key), key)
            except ValueError as e:
                raise SkillBankError(str(e)) from None
            if d.indices is None:
                backup[f"{key}::dense"] = ck.get(key).contiguous().clone()
            else:
                backup[f"{key}::flat"] = ck.get(key).contiguous().reshape(-1)[d.indices].clone()
            updates[key] = lambda t, d=d: d.replace_into(t)
            continue
        if isinstance(d, SparseDelta):
            orig_part = ck.get_rows(key, d.indices.tolist()) if d.kind == "rows" else ck.get_cols(key, d.indices.tolist())
            backup[f"{key}::{d.kind}"] = orig_part.contiguous().clone()

            def upd(t, d=d):
                new = t.clone()
                if d.kind == "rows":
                    new[d.indices] = _add(t[d.indices], d.values, alpha).to(t.dtype)
                else:
                    new[:, d.indices] = _add(t[:, d.indices], d.values, alpha).to(t.dtype)
                return new
        else:
            backup[f"{key}::dense"] = ck.get(key).contiguous().clone()

            def upd(t, d=d):
                return _add(t, _dense_of(d), alpha).to(t.dtype)
        updates[key] = upd
    (model_dir / "skills").mkdir(exist_ok=True)
    bfile = model_dir / rec["backup_file"]
    def _bk(d):
        if isinstance(d, SparseDelta):
            return d.kind, d.indices.tolist()
        if isinstance(d, ReplaceDelta) and d.indices is not None:
            return "flat", d.indices.tolist()
        return "dense", "all"
    idx_meta = {f"{tn}::{_bk(d)[0]}": _bk(d)[1] for tn, d in ((ck.resolve(t), dd) for t, dd in wp.items())}
    st_save_file(backup, str(bfile), metadata={"format": "wsp-skillbank-backup-v1", "skill": name, "indices": json.dumps(idx_meta)})
    try:
        _rewrite_shards(model_dir, ck, updates)
    except Exception:
        bfile.unlink(missing_ok=True)
        raise
    shutil.copy2(patch, model_dir / rec["patch_file"])
    rec["backup_sha256"] = _sha_file(bfile)
    if alpha != 1.0:
        rec["alpha"] = alpha
    man["skills"].append(rec)
    _write_manifest(model_dir, man)
    return {"installed": name, "tensors": len(rec["tensors"]), "param_count": rec["param_count"], "backup": rec["backup_file"]}


def remove_skill(model_dir: PathLike, name: str, base: Optional[str] = None) -> Dict[str, Any]:
    model_dir = Path(model_dir)
    man = read_manifest(model_dir)
    rec = next((s for s in man["skills"] if s["name"] == name), None)
    if rec is None:
        raise SkillBankError(f"no installed skill named {name!r}; installed: {[s['name'] for s in man['skills']]}")
    ck = Checkpoint(model_dir)
    restore: Dict[str, Tuple[str, Optional[List[int]], torch.Tensor]] = {}
    source = "backup"
    bpath = model_dir / rec["backup_file"] if rec.get("backup_file") else None
    if bpath is not None and bpath.exists():
        if rec.get("backup_sha256") and _sha_file(bpath) != rec["backup_sha256"]:
            raise SkillBankError(f"backup file {bpath} does not match its recorded SHA-256")
        with safe_open(str(bpath), framework="pt", device="cpu") as h:
            idx_meta = json.loads((h.metadata() or {}).get("indices", "{}"))
        saved = st_load_file(str(bpath))
        for k, v in saved.items():
            key, kind = k.rsplit("::", 1)
            restore[key] = (kind, None if kind == "dense" else idx_meta[k], v)
    else:
        base_id = base or man.get("base_model")
        if not base_id:
            raise SkillBankError(f"skill {name!r} has no backup and no base model is known (pass base=...)")
        source = f"base model {base_id}"
        cb = Checkpoint(resolve_model_dir(base_id, allow_patterns=["*.safetensors", "*.json"]))
        for t in rec["tensors"]:
            key = ck.resolve(t["tensor"]); bkey = cb.resolve(t["tensor"])
            if bkey is None:
                raise SkillBankError(f"base model has no tensor for {t['tensor']!r}")
            if t["storage"] == "dense" or t["indices"] == "all":
                restore[key] = ("dense", None, cb.get(bkey))
            elif t["storage"] == "replace":
                idx = [int(i) for i in t["indices"]]
                restore[key] = ("flat", idx, cb.get(bkey).contiguous().reshape(-1)[torch.tensor(idx)])
            else:
                kind = t["storage"].split("_", 1)[1]
                idx = [int(i) for i in t["indices"]]
                restore[key] = (kind, idx, cb.get_rows(bkey, idx) if kind == "rows" else cb.get_cols(bkey, idx))

    def make(kind, idx, v):
        def upd(t):
            new = t.clone()
            if kind == "dense":
                return v.to(t.dtype).clone()
            if kind == "flat":  # raw bits back, exactly (-0.0, NaN payloads)
                iv = _INT_VIEW[t.dtype]
                new.view(-1).view(iv)[torch.tensor(idx)] = v.to(t.dtype).contiguous().view(iv)
                return new
            if kind == "rows":
                new[torch.tensor(idx)] = v.to(t.dtype)
            else:
                new[:, torch.tensor(idx)] = v.to(t.dtype)
            return new
        return upd
    _rewrite_shards(model_dir, ck, {k: make(*v) for k, v in restore.items()})
    for f in (rec.get("patch_file"), rec.get("backup_file")):
        if f and (model_dir / f).exists():
            (model_dir / f).unlink()
    man["skills"] = [s for s in man["skills"] if s["name"] != name]
    _write_manifest(model_dir, man)
    return {"removed": name, "restored_tensors": sorted(restore), "restored_from": source, "remaining": [s["name"] for s in man["skills"]]}
