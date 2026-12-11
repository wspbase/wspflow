"""Raw-bit replace storage (format v4) and wsplab import: byte-exact replay, including the cases additive float32
deltas cannot express (-0.0, a tiny value replacing a large one, NaN payloads)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import wspflow as wsp
from wspflow.cli import main as cli
from wspflow.patch import ReplaceDelta, tensor_bytes_sha256

SEAQUEST = Path(os.environ.get("WSPFLOW_SEAQUEST_DIR", Path.home() / "Documents" / "Projects" / "wspbase_release" / "ahmed_seaquest_test"))


def bits16(x: float) -> int:
    return int(torch.tensor([x], dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF


def bf16_from_bits(b) -> torch.Tensor:
    return torch.tensor([v - 65536 if v >= 32768 else v for v in b], dtype=torch.int16).view(torch.bfloat16)


def file_tensors(p: Path) -> dict:
    out = {}
    for f in sorted(Path(p).glob("*.safetensors")) if Path(p).is_dir() else [Path(p)]:
        with safe_open(str(f), "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    return out


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli([str(a) for a in args])
    return code, json.loads(buf.getvalue())


@pytest.fixture()
def edge_pair(tmp_path):
    """bf16 base/edited model dirs whose differences include -0.0, 1 ULP, a tiny-for-large swap and a NaN payload."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4, 8, generator=g).to(torch.bfloat16)
    w[0, 0], w[0, 1], w[0, 2], w[0, 3] = 0.0, 1.0, 1.0, float("nan")
    e = w.clone()
    eb = e.view(torch.int16)
    eb[0, 0] = torch.tensor(bits16(-0.0) - 65536, dtype=torch.int16)     # +0.0 -> -0.0
    eb[0, 1] = eb[0, 1] + 1                                               # 1 ULP
    e[0, 2] = 1e-30                                                       # tiny replaces large
    eb[0, 3] = torch.tensor(0x7FC1 - 0, dtype=torch.int16)                # different NaN payload
    e[1, 5] = 3.25                                                        # ordinary edit
    other = torch.randn(8, generator=g).to(torch.bfloat16)
    base_d, ed_d = tmp_path / "edge_base", tmp_path / "edge_edited"
    base_d.mkdir(); ed_d.mkdir()
    save_file({"layer.weight": w, "layer.bias": other}, str(base_d / "model.safetensors"))
    save_file({"layer.weight": e, "layer.bias": other}, str(ed_d / "model.safetensors"))
    return base_d, ed_d


def test_additive_delta_misses_edge_cases_replace_is_byte_exact(tmp_path, edge_pair):
    base_d, ed_d = edge_pair
    want = file_tensors(ed_d)
    # additive: NaN-free copies (with a NaN anywhere in the base tensor, nan - nan makes the additive delta unstorable)
    b_add, e_no_nan = file_tensors(base_d), file_tensors(ed_d)
    b_add["layer.weight"][0, 3] = 2.0
    e_no_nan["layer.weight"][0, 3] = 2.0
    bd2 = tmp_path / "base_nonan"
    bd2.mkdir()
    save_file(b_add, str(bd2 / "model.safetensors"))
    wsp.diff_checkpoints(bd2, e_no_nan, tmp_path / "add.safetensors", compression="sparse")
    wsp.apply_to_hf_model(tmp_path / "add.safetensors", tmp_path / "add_out", base_model=str(bd2))
    got_add = file_tensors(tmp_path / "add_out")["layer.weight"].view(torch.int16)
    ref = e_no_nan["layer.weight"].view(torch.int16)
    bad = {(int(i), int(j)) for i, j in torch.nonzero(got_add != ref)}
    assert bad == {(0, 0), (0, 2)}  # -0.0 is dropped (diff == 0); 1e-30 - 1.0 rounds to -1.0 in float32
    assert torch.equal(got_add[0, 1], ref[0, 1]) and torch.equal(got_add[1, 5], ref[1, 5])  # 1 ULP / ordinary: fine
    # replace
    rep = wsp.diff_checkpoints(base_d, ed_d, tmp_path / "rep.safetensors", compression="replace")
    assert rep.storage_of("layer.weight") == "replace" and "layer.bias" not in rep.all_tensor_names()
    assert rep.get("layer.weight").num_entries == 5
    wsp.apply_to_hf_model(tmp_path / "rep.safetensors", tmp_path / "rep_out", base_model=str(base_d))
    got = file_tensors(tmp_path / "rep_out")
    for k in want:
        assert tensor_bytes_sha256(got[k]) == tensor_bytes_sha256(want[k]), k
    v = wsp.verify_patch(tmp_path / "rep.safetensors", base_d)
    assert v["ok"], v["errors"]
    assert v["tensors"][0]["edited_sha256_ok"] and v["tensors"][0]["base_sha256_ok"]
    assert v["tensors"][0]["changed_effective"] == 5


def test_replace_file_format_roundtrip(tmp_path):
    d16 = ReplaceDelta(torch.tensor([3, 0]), torch.tensor([bits16(-0.0) - 65536, 5], dtype=torch.int16), (2, 3), "bfloat16")
    d32 = ReplaceDelta(None, torch.arange(4, dtype=torch.int32), (4,), "float32")
    wp = wsp.WeightPatch.from_deltas({"a.weight": d16, "b": d32}, description="r")
    p = wsp.save_patch(tmp_path / "r.safetensors", wp)
    with safe_open(str(p), "pt") as h:
        meta = h.metadata()
        assert h.get_tensor("a.weight.__wsp_rep_bits").dtype == torch.uint16
        assert h.get_tensor("b.__wsp_rep_bits").dtype == torch.uint32
        assert "b.__wsp_rep_idx" not in set(h.keys())
    assert meta["format"] == "wspflow-delta-safetensors-v4"
    back = wsp.load_patch(p)
    a, b = back.get("a.weight"), back.get("b")
    assert torch.equal(a.indices, d16.indices) and torch.equal(a.bits, d16.bits) and a.dtype == "bfloat16"
    assert b.indices is None and torch.equal(b.bits, d32.bits)
    s = back.summary()
    assert s["total_changed_fp32"] == 6 and {t["storage"] for t in s["tensors"]} == {"replace"}
    with pytest.raises(TypeError):
        back.get_dense_delta("b")
    with pytest.raises(ValueError):
        back.scaled(0.5)
    with pytest.raises(ValueError):  # wrong bit width for the dtype
        ReplaceDelta(None, torch.zeros(4, dtype=torch.int16), (4,), "float32")


def test_apply_patch_in_memory_and_rollback_bit_exact(tmp_path, edge_pair):
    base_d, ed_d = edge_pair
    rep = wsp.diff_checkpoints(base_d, ed_d, compression="replace")
    m = nn.Module()
    m.layer = nn.Linear(8, 4)
    m.layer.weight = nn.Parameter(file_tensors(base_d)["layer.weight"].clone(), requires_grad=False)
    m.layer.bias = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)
    before = m.layer.weight.detach().clone()
    h = wsp.apply_patch(m, rep)
    assert tensor_bytes_sha256(m.layer.weight) == tensor_bytes_sha256(file_tensors(ed_d)["layer.weight"])
    assert h.changed_elements() == {"layer.weight": 5}
    h.rollback()
    assert torch.equal(m.layer.weight.view(torch.int16), before.view(torch.int16))
    with pytest.raises(ValueError):
        wsp.apply_patch(m, rep, alpha=0.5)
    m.layer.weight = nn.Parameter(before.float(), requires_grad=False)
    with pytest.raises(ValueError):  # raw bf16 bits into a float32 parameter
        wsp.apply_patch(m, rep)


def test_verify_flags_wrong_base(tmp_path, edge_pair):
    base_d, ed_d = edge_pair
    p = tmp_path / "rep.safetensors"
    wsp.diff_checkpoints(base_d, ed_d, p, compression="replace")
    other = tmp_path / "other"
    other.mkdir()
    t = file_tensors(base_d)
    t["layer.weight"][2, 2] = 7.0
    save_file(t, str(other / "model.safetensors"))
    v = wsp.verify_patch(p, other)
    assert not v["ok"] and any("SHA-256" in e for e in v["errors"])


# ------------------------------------------------------------------------------------------------ wsplab
def write_wsplab(d: Path, base: dict, edits: dict, forms: dict) -> None:
    """Minimal wsplab writer (format_version 2) for tests: edits = name -> edited tensor."""
    d.mkdir(parents=True, exist_ok=True)
    arrays, tensors = {}, []
    for i, name in enumerate(sorted(edits)):
        b, e = base[name], edits[name]
        iv = torch.int32 if b.dtype == torch.float32 else torch.int16
        nv = np.uint32 if b.dtype == torch.float32 else np.uint16
        bb, eb = b.reshape(-1).view(iv), e.reshape(-1).view(iv)
        if forms[name] == "dense":
            arrays[f"t{i}_bits"] = eb.numpy().view(nv)
        else:
            idx = torch.nonzero(bb != eb).flatten()
            arrays[f"t{i}_idx"] = idx.numpy().astype(np.int32)
            arrays[f"t{i}_val"] = eb[idx].numpy().view(nv)
        tensors.append({"name": name, "shape": list(b.shape), "dtype": str(b.dtype).replace("torch.", ""),
                        "base_sha256": tensor_bytes_sha256(b), "edited_sha256": tensor_bytes_sha256(e), "form": forms[name]})
    np.savez(d / "edit.npz", **arrays)
    (d / "manifest.json").write_text(json.dumps({"format_version": 2, "tensors": tensors}), encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (d / "patch.json").write_text(json.dumps({"format": "wsplab-patch", "name": "toy", "license": "CC-BY-4.0",
                                              "attribution": "test", "description": "toy edit",
                                              "digests": {"manifest_sha256": sha(d / "manifest.json"), "edit_sha256": sha(d / "edit.npz")}}),
                                  encoding="utf-8")


@pytest.fixture()
def wsplab_case(tmp_path):
    g = torch.Generator().manual_seed(1)
    base = {"W1": torch.randn(6, 5, generator=g), "b1": torch.randn(5, generator=g),
            "E": torch.randn(4, 4, generator=g).to(torch.bfloat16), "keep": torch.randn(3, generator=g)}
    ed = {k: v.clone() for k, v in base.items()}
    ed["W1"][2, 3] = -0.0 if base["W1"][2, 3] == 0 else -base["W1"][2, 3]
    ed["W1"][0, 0] = -0.0
    ed["b1"] += 0.5
    ed["E"][1, 1] = -0.0
    bd = tmp_path / "base"
    bd.mkdir()
    save_file(base, str(bd / "model.safetensors"))
    src = tmp_path / "wsplab"
    write_wsplab(src, base, {k: ed[k] for k in ("W1", "b1", "E")}, {"W1": "sparse", "b1": "dense", "E": "sparse"})
    return src, bd, base, ed


def test_import_wsplab_replays_byte_exact(tmp_path, wsplab_case):
    src, bd, base, ed = wsplab_case
    rep = wsp.import_wsplab(src, tmp_path / "p.safetensors", base=bd)
    assert rep["byte_exact_replay"] and rep["verify"]["ok"], rep
    wp = wsp.load_patch(tmp_path / "p.safetensors")
    assert wp.get("b1").indices is None and wp.get("E").dtype == "bfloat16"
    assert wp.metadata["license"] == "CC-BY-4.0" and wp.metadata["source_format"] == "wsplab"
    wsp.apply_to_hf_model(tmp_path / "p.safetensors", tmp_path / "out", base_model=str(bd))
    got = file_tensors(tmp_path / "out")
    for k in base:
        assert tensor_bytes_sha256(got[k]) == tensor_bytes_sha256(ed[k]), k


def test_import_wsplab_rejects_tampered_edit(tmp_path, wsplab_case):
    src = wsplab_case[0]
    z = dict(np.load(src / "edit.npz"))
    z["t2_bits"] = z["t2_bits"].copy()  # t2 = b1 (dense); tensors are numbered in sorted-name order
    z["t2_bits"][0] ^= 1
    np.savez(src / "edit.npz", **z)
    with pytest.raises(ValueError, match="digests"):
        wsp.read_wsplab(src)
    wp = wsp.read_wsplab(src, check_digests=False)  # bits load, but the replay no longer matches edited_sha256
    v = wsp.verify_patch(wp, wsplab_case[1])
    assert not v["ok"] and any("edited_sha256" in e for e in v["errors"])


def test_cli_import_wsplab_and_diff_replace(tmp_path, wsplab_case, edge_pair):
    src, bd = wsplab_case[0], wsplab_case[1]
    code, out = run_cli("import-wsplab", src, "-o", tmp_path / "p.safetensors", "--base", bd)
    assert code == 0 and out["byte_exact_replay"]
    base_d, ed_d = edge_pair
    code, out = run_cli("diff", base_d, ed_d, "-o", tmp_path / "d.safetensors", "--compression", "replace")
    assert code == 0
    code, out = run_cli("verify", tmp_path / "d.safetensors", "--base", base_d)
    assert code == 0 and out["ok"]


def test_skillbank_install_remove_replace_patch(tmp_path, edge_pair):
    base_d, ed_d = edge_pair
    p = tmp_path / "rep.safetensors"
    wsp.diff_checkpoints(base_d, ed_d, p, compression="replace")
    m = tmp_path / "m"
    shutil.copytree(base_d, m)
    before = file_tensors(m)
    wsp.install_skill(m, p, name="R")
    assert tensor_bytes_sha256(file_tensors(m)["layer.weight"]) == tensor_bytes_sha256(file_tensors(ed_d)["layer.weight"])
    rec = wsp.list_skills(m, verify=True)
    assert rec["weights_sha256_ok"] and rec["skills"][0]["tensors"][0]["storage"] == "replace"
    # a row patch touching row 0 collides with the replaced entries in row 0; row 3 does not
    for row, collides in ((0, True), (3, False)):
        sp = wsp.save_patch(tmp_path / f"row{row}.safetensors", wsp.WeightPatch.from_deltas(
            {"layer.weight": wsp.SparseDelta("rows", torch.tensor([row]), torch.full((1, 8), 0.25), (4, 8))}))
        if collides:
            with pytest.raises(wsp.SkillBankError, match="collision"):
                wsp.install_skill(m, sp, name=f"row{row}")
        else:
            wsp.install_skill(m, sp, name=f"row{row}")
            wsp.remove_skill(m, f"row{row}")
    wsp.remove_skill(m, "R")
    after = file_tensors(m)
    assert all(torch.equal(after[k].view(torch.int16), before[k].view(torch.int16)) for k in before)


# ------------------------------------------------------------------------------------------------ real wsplab patch
@pytest.mark.skipif(not (SEAQUEST / "manifest.json").exists(), reason="Seaquest wsplab test folder not available")
def test_seaquest_wsplab_import_is_byte_exact(tmp_path):
    rep = wsp.import_wsplab(SEAQUEST, tmp_path / "seaquest.safetensors", base=SEAQUEST / "base_model.safetensors")
    assert rep["base_file_sha256_ok"] and rep["byte_exact_replay"], rep
    assert rep["replaced_entries"] == 16 + 1 + 32 + 1  # W2 sparse, W3 sparse, b2 dense (all 32 entries), b3 sparse
    bd = tmp_path / "base"
    bd.mkdir()
    shutil.copy2(SEAQUEST / "base_model.safetensors", bd / "model.safetensors")
    wsp.apply_to_hf_model(tmp_path / "seaquest.safetensors", tmp_path / "out", base_model=str(bd))
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    ref = load_file(str(SEAQUEST / "edited_wsplab.safetensors"))
    man = json.loads((SEAQUEST / "manifest.json").read_text(encoding="utf-8"))
    assert got.keys() == ref.keys()
    for k in ref:
        assert tensor_bytes_sha256(got[k]) == tensor_bytes_sha256(ref[k]), k
    for t in man["tensors"]:
        assert tensor_bytes_sha256(got[t["name"]]) == t["edited_sha256"], t["name"]
