"""SkillBank management (wspflow skills / install / remove): bit-exact reversibility, collision detection, and
compatibility with the Qwen3.5-0.8B-Dynamic-SkillBank layout (manifest written by the build script, no backups,
patch tensor names `model.layers.N` vs checkpoint keys `model.language_model.layers.N`)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from wspflow.cli import main as cli
from wspflow.patch import SparseDelta, WeightPatch, apply_to_hf_model, save_patch
from wspflow.skillbank import MANIFEST, SkillBankError, install_skill, list_skills, remove_skill

D, DFF, NL = 16, 40, 3
PFX = "model.language_model.layers"  # checkpoint keys (Qwen3.5 multimodal layout)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tensors(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    return out


def _bits_equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k].view(torch.int16), b[k].view(torch.int16)) for k in a)


@pytest.fixture()
def base_dir(tmp_path):
    g = torch.Generator().manual_seed(0)
    t = {}
    for i in range(NL):
        t[f"{PFX}.{i}.mlp.gate_proj.weight"] = torch.randn(DFF, D, generator=g).to(torch.bfloat16)
        t[f"{PFX}.{i}.mlp.up_proj.weight"] = torch.randn(DFF, D, generator=g).to(torch.bfloat16)
        t[f"{PFX}.{i}.mlp.down_proj.weight"] = torch.randn(D, DFF, generator=g).to(torch.bfloat16)
        t[f"{PFX}.{i}.self_attn.o_proj.weight"] = torch.randn(D, D, generator=g).to(torch.bfloat16)
    t["model.language_model.norm.weight"] = torch.randn(D, generator=g).to(torch.bfloat16)
    d = tmp_path / "base"
    d.mkdir()
    # two shards, as in sharded HF checkpoints
    keys = sorted(t)
    save_file({k: t[k] for k in keys[: len(keys) // 2]}, str(d / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file({k: t[k] for k in keys[len(keys) // 2:]}, str(d / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps({"_name_or_path": str(d), "model_type": "toy"}), encoding="utf-8")
    return d


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def neuron_patch(path: Path, layer: int, neurons, seed: int, meta=None) -> Path:
    """Gate/up rows + down cols of `neurons` in `layer` (named model.layers.N like every SkillBank patch)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor(neurons, dtype=torch.int64)
    n = len(neurons)
    deltas = {
        f"model.layers.{layer}.mlp.gate_proj.weight": SparseDelta("rows", idx.clone(), torch.randn(n, D, generator=g), (DFF, D)),
        f"model.layers.{layer}.mlp.up_proj.weight": SparseDelta("rows", idx.clone(), torch.randn(n, D, generator=g), (DFF, D)),
        f"model.layers.{layer}.mlp.down_proj.weight": SparseDelta("cols", idx.clone(), torch.randn(D, n, generator=g), (D, DFF)),
    }
    wp = WeightPatch.from_deltas(deltas, description=f"toy skill L{layer} {neurons}", metadata=meta or {"license": "Apache-2.0"})
    return save_patch(path, wp)


def dense_patch(path: Path, tensor: str, shape, seed: int) -> Path:
    g = torch.Generator().manual_seed(seed)
    wp = WeightPatch.from_deltas({tensor: torch.randn(*shape, generator=g) * 0.1}, description="toy dense skill")
    return save_patch(path, wp, compression="dense")


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli([str(a) for a in args])
    return code, json.loads(buf.getvalue())


# ------------------------------------------------------------------------------------------------ round trips
def test_install_skills_remove_roundtrip_is_bit_exact(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    before_t, before_sha = _tensors(m), {f.name: _sha(f) for f in m.glob("*.safetensors")}
    pa = neuron_patch(tmp_path / "A.safetensors", 2, [3, 17], seed=1)
    rep = install_skill(m, pa, name="A")
    assert rep["installed"] == "A" and rep["param_count"] == 2 * D * 3
    after = _tensors(m)
    changed = [k for k in after if not torch.equal(after[k].view(torch.int16), before_t[k].view(torch.int16))]
    assert sorted(changed) == sorted(f"{PFX}.2.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj"))
    gate = f"{PFX}.2.mlp.gate_proj.weight"
    diff_rows = torch.nonzero((after[gate].view(torch.int16) != before_t[gate].view(torch.int16)).any(1))[:, 0].tolist()
    assert set(diff_rows) <= {3, 17}
    ls = list_skills(m, verify=True)
    assert ls["n_skills"] == 1 and ls["skills"][0]["name"] == "A" and ls["skills"][0]["layers"] == [2]
    assert ls["skills"][0]["patch_file_ok"] and ls["weights_sha256_ok"] and ls["skills"][0]["backup"] == "yes"
    assert ls["skills"][0]["license"] == "Apache-2.0"
    rem = remove_skill(m, "A")
    assert rem["restored_from"] == "backup" and rem["remaining"] == []
    assert _bits_equal(_tensors(m), before_t)
    assert {f.name: _sha(f) for f in m.glob("*.safetensors")} == before_sha  # shard files byte-identical
    assert list((m / "skills").iterdir()) == []
    assert json.loads((m / MANIFEST).read_text())["skills"] == []


def test_install_equals_apply_to_hf_model_bitwise(tmp_path, base_dir):
    pa = neuron_patch(tmp_path / "A.safetensors", 1, [0, 5, 39], seed=2)
    m = _copy(base_dir, tmp_path / "m")
    install_skill(m, pa, name="A")
    out = tmp_path / "applied"
    apply_to_hf_model(pa, out, base_model=str(base_dir))
    assert _bits_equal(_tensors(m), _tensors(out))


def test_remove_one_skill_leaves_others_untouched(tmp_path, base_dir):
    pa = neuron_patch(tmp_path / "A.safetensors", 2, [3, 17], seed=1)
    pb = neuron_patch(tmp_path / "B.safetensors", 2, [4, 30], seed=3)
    pc = dense_patch(tmp_path / "C.safetensors", "model.layers.0.self_attn.o_proj.weight", (D, D), seed=4)
    m = _copy(base_dir, tmp_path / "m")
    for n, p in (("A", pa), ("B", pb), ("C", pc)):
        install_skill(m, p, name=n)
    only_bc = _copy(base_dir, tmp_path / "bc")
    install_skill(only_bc, pb, name="B"); install_skill(only_bc, pc, name="C")
    remove_skill(m, "A")
    assert _bits_equal(_tensors(m), _tensors(only_bc))
    assert [s["name"] for s in list_skills(m)["skills"]] == ["B", "C"]
    remove_skill(m, "C"); remove_skill(m, "B")
    assert _bits_equal(_tensors(m), _tensors(base_dir))


def test_dense_skill_roundtrip(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    pc = dense_patch(tmp_path / "C.safetensors", "model.layers.1.self_attn.o_proj.weight", (D, D), seed=5)
    install_skill(m, pc, name="C")
    assert not _bits_equal(_tensors(m), _tensors(base_dir))
    remove_skill(m, "C")
    assert _bits_equal(_tensors(m), _tensors(base_dir))


# ------------------------------------------------------------------------------------------------ collisions
@pytest.mark.parametrize("second", ["same_rows", "dense_over_sparse", "rows_vs_cols_same_tensor", "same_name"])
def test_collision_is_rejected_and_model_unchanged(tmp_path, base_dir, second):
    m = _copy(base_dir, tmp_path / "m")
    install_skill(m, neuron_patch(tmp_path / "A.safetensors", 2, [3, 17], seed=1), name="A")
    snap = {f.name: _sha(f) for f in m.glob("*.safetensors")}
    man_before = (m / MANIFEST).read_text()
    name = "B"
    if second == "same_rows":
        p = neuron_patch(tmp_path / "B.safetensors", 2, [17, 20], seed=6)
    elif second == "dense_over_sparse":
        p = dense_patch(tmp_path / "B.safetensors", "model.layers.2.mlp.down_proj.weight", (D, DFF), seed=7)
    elif second == "rows_vs_cols_same_tensor":  # rows of down_proj vs the installed cols of down_proj
        g = torch.Generator().manual_seed(8)
        wp = WeightPatch.from_deltas({"model.layers.2.mlp.down_proj.weight": SparseDelta("rows", torch.tensor([1]), torch.randn(1, DFF, generator=g), (D, DFF))})
        p = save_patch(tmp_path / "B.safetensors", wp)
    else:
        p = neuron_patch(tmp_path / "B.safetensors", 0, [1], seed=9); name = "A"
    with pytest.raises(SkillBankError):
        install_skill(m, p, name=name)
    assert {f.name: _sha(f) for f in m.glob("*.safetensors")} == snap
    assert (m / MANIFEST).read_text() == man_before
    assert sorted(x.name for x in (m / "skills").iterdir()) == ["A.backup.safetensors", "A.safetensors"]


def test_disjoint_neurons_same_layer_do_not_collide(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    install_skill(m, neuron_patch(tmp_path / "A.safetensors", 2, [3, 17], seed=1), name="A")
    install_skill(m, neuron_patch(tmp_path / "B.safetensors", 2, [4, 18], seed=2), name="B")
    assert list_skills(m)["n_skills"] == 2


# ------------------------------------------------------------------------------------------------ SkillBank format
def _skillbank_build(tmp_path, base_dir, patches: dict) -> Path:
    """Emulate the Qwen3.5-0.8B-Dynamic-SkillBank build: merged patch -> apply_to_hf_model, per-skill patches in
    skills/, manifest records WITHOUT backups (exact layout of scripts/sb_06_bank.py)."""
    from wspflow.patch import load_patch
    merged, skills = {}, []
    out = tmp_path / "skillbank"
    (out / "skills").mkdir(parents=True)
    for name, p in patches.items():
        wp = load_patch(p)
        rec = {"name": name, "description": wp.description, "patch_file": f"skills/{name}.safetensors", "patch_sha256": _sha(p),
               "license": "Apache-2.0", "attribution": "test", "source_patch": p.name, "tensors": [], "param_count": 0}
        for t, d in wp.items():
            if t in merged:
                c = merged[t]
                merged[t] = SparseDelta(d.kind, torch.cat([c.indices, d.indices]), torch.cat([c.values, d.values], 0 if d.kind == "rows" else 1), tuple(d.shape))
            else:
                merged[t] = d
            rec["tensors"].append({"tensor": t, "storage": "sparse_" + d.kind, "indices": d.indices.tolist(), "entries": d.values.numel()})
            rec["param_count"] += d.values.numel()
        shutil.copy2(p, out / rec["patch_file"])
        skills.append(rec)
    bank = save_patch(tmp_path / "_bank.safetensors", WeightPatch.from_deltas(merged, description="bank"))
    apply_to_hf_model(bank, out, base_model=str(base_dir))
    man = {"format": "wsp-skillbank-v1", "base_model": str(base_dir), "base_revision": "", "skills": skills,
           "weights_sha256": {f.name: _sha(f) for f in sorted(out.glob("*.safetensors"))}}
    (out / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")
    return out


def test_skillbank_format_list_and_remove_without_backup(tmp_path, base_dir):
    pa = neuron_patch(tmp_path / "K2.safetensors", 2, [5], seed=11)
    pb = neuron_patch(tmp_path / "K8.safetensors", 2, [9], seed=12)
    sb = _skillbank_build(tmp_path, base_dir, {"K2": pa, "K8": pb})
    ls = list_skills(sb, verify=True)
    assert [s["name"] for s in ls["skills"]] == ["K2", "K8"] and ls["weights_sha256_ok"]
    assert all(s["backup"].startswith("no") for s in ls["skills"])
    rem = remove_skill(sb, "K8")  # falls back to the manifest's base model
    assert rem["restored_from"].startswith("base model")
    only_k2 = _copy(base_dir, tmp_path / "k2")
    install_skill(only_k2, pa, name="K2")
    assert _bits_equal(_tensors(sb), _tensors(only_k2))
    # re-install K8 with the new API (now with a backup) -> bit-identical to the original bank weights
    install_skill(sb, pb, name="K8")
    (tmp_path / "again").mkdir()
    ref = _skillbank_build(tmp_path / "again", base_dir, {"K2": pa, "K8": pb})
    assert _bits_equal(_tensors(sb), _tensors(ref))
    remove_skill(sb, "K8"); remove_skill(sb, "K2")
    assert _bits_equal(_tensors(sb), _tensors(base_dir))


# ------------------------------------------------------------------------------------------------ CLI
def test_cli_skills_install_remove(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    pa = neuron_patch(tmp_path / "A.safetensors", 2, [3], seed=1, meta={"skill": "from_meta", "license": "Apache-2.0"})
    code, out = run_cli("install", pa, "--into", m)
    assert code == 0 and out["installed"] == "from_meta"  # name from patch metadata
    code, out = run_cli("skills", m, "--verify")
    assert code == 0 and out["skills"][0]["name"] == "from_meta" and out["weights_sha256_ok"]
    code, out = run_cli("install", neuron_patch(tmp_path / "B.safetensors", 2, [3], seed=2), "--into", m, "--name", "B")
    assert code == 2 and "collision" in out["error"]
    code, out = run_cli("remove", "nope", "--from", m)
    assert code == 2 and "no installed skill" in out["error"]
    code, out = run_cli("remove", "from_meta", "--from", m)
    assert code == 0 and out["remaining"] == []
    assert _bits_equal(_tensors(m), _tensors(base_dir))


def test_skills_verify_detects_tampering(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    install_skill(m, neuron_patch(tmp_path / "A.safetensors", 2, [3], seed=1), name="A")
    pf = m / "skills" / "A.safetensors"
    pf.write_bytes(pf.read_bytes()[:-1] + b"\x00")
    code, out = run_cli("skills", m, "--verify")
    assert code == 2 and out["skills"][0]["patch_file_ok"] is False


def test_tampered_backup_is_refused(tmp_path, base_dir):
    m = _copy(base_dir, tmp_path / "m")
    install_skill(m, neuron_patch(tmp_path / "A.safetensors", 2, [3], seed=1), name="A")
    b = m / "skills" / "A.backup.safetensors"
    b.write_bytes(b.read_bytes()[:-2] + b"\x01\x02")
    with pytest.raises(SkillBankError):
        remove_skill(m, "A")


# ------------------------------------------------------------------------------------------------ real checkpoint (opt-in)
@pytest.mark.skipif(not os.environ.get("WSPFLOW_SKILLBANK_DIR"), reason="set WSPFLOW_SKILLBANK_DIR to a real SkillBank dir")
def test_real_skillbank_listing_is_consistent():
    rep = list_skills(os.environ["WSPFLOW_SKILLBANK_DIR"], verify=True)
    assert rep["n_skills"] >= 1 and rep["weights_sha256_ok"] is True
    assert all(s["patch_file_ok"] for s in rep["skills"])
