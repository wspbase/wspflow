"""save_patch keeps LowRankDelta factors; `inspect_patch` / `diff_patches` and their CLI forms."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import wspflow as wsp
from wspflow.cli import main as cli_main
from wspflow.patchtools import diff_patches, format_diff_table, format_inspect_table, inspect_patch

DOWN = "model.layers.3.mlp.down_proj.weight"
UP = "model.layers.3.mlp.up_proj.weight"


def _lr(m=48, n=32, r=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, r, generator=g))
    V, _ = torch.linalg.qr(torch.randn(n, r, generator=g))
    return wsp.LowRankDelta(U, torch.tensor([3.0, 2.0, 0.5])[:r], V.T, rel_error=0.0125)


# ------------------------------------------------------------------------------------------------ save_patch fix
def test_save_patch_keeps_lowrank_by_default(tmp_path):
    lr = _lr()
    out = wsp.save_patch(tmp_path / "lr.safetensors", wsp.WeightPatch.from_deltas({"w": lr}))
    with safe_open(str(out), framework="pt") as f:
        keys = set(f.keys())
        meta = f.metadata()
    assert keys == {"w.__wsp_lr_U", "w.__wsp_lr_S", "w.__wsp_lr_Vt"}
    assert meta["format"] == "wspflow-delta-safetensors-v3"
    back = wsp.load_patch(out).get("w")
    assert isinstance(back, wsp.LowRankDelta) and back.rank == 3
    assert torch.equal(back.U, lr.U) and torch.equal(back.S, lr.S) and torch.equal(back.Vt, lr.Vt)
    assert back.rel_error == pytest.approx(0.0125)
    rec = back.to_dense()
    err = float((rec.double() - lr.to_dense().double()).norm() / lr.to_dense().double().norm())
    assert err == 0.0


def test_save_patch_lowrank_from_dict_and_modes(tmp_path):
    lr = _lr(seed=1)
    for comp, want in ((None, "lowrank"), ("auto", "lowrank"), ("lowrank", "lowrank"), ("sparse", "dense"), ("dense", "dense")):
        p = wsp.save_patch(tmp_path / f"{comp}.safetensors", {"w": lr}, compression=comp)
        wp = wsp.load_patch(p)
        assert wp.storage_of("w") == want, comp
        assert torch.allclose(wp.get_dense_delta("w"), lr.to_dense(), atol=1e-6)
    p = wsp.save_patch(tmp_path / "r1.safetensors", {"w": lr}, compression="lowrank", rank=1)
    t = wsp.load_patch(p).get("w")
    assert t.rank == 1 and t.rel_error > 0.1  # deliberate truncation is still recorded


def test_lowrank_mixed_patch_roundtrip_and_apply(tmp_path):
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 48, bias=False)
    lr = _lr()
    sp = wsp.SparseDelta("rows", torch.tensor([2, 9]), torch.randn(2, 32), (48, 32))
    wp = wsp.WeightPatch.from_deltas({"weight": lr})
    p = wsp.save_patch(tmp_path / "m.safetensors", wp)
    before = lin.weight.detach().clone()
    h = wsp.apply_patch(lin, p)
    assert torch.allclose(lin.weight - before, lr.to_dense(), atol=1e-6)
    h.rollback()
    assert torch.equal(lin.weight, before)
    p2 = wsp.save_patch(tmp_path / "m2.safetensors", {"a": lr, "b": sp})
    w2 = wsp.load_patch(p2)
    assert (w2.storage_of("a"), w2.storage_of("b")) == ("lowrank", "sparse_rows")


# ------------------------------------------------------------------------------------------------ inspect
def _patches(tmp_path):
    a = wsp.save_patch(tmp_path / "a.safetensors", {
        DOWN: wsp.SparseDelta("cols", torch.tensor([5, 9]), torch.randn(16, 2), (16, 40)),
        UP: wsp.SparseDelta("rows", torch.tensor([5, 9]), torch.randn(2, 16), (40, 16)),
    }, model_id="toy/base")
    b = wsp.save_patch(tmp_path / "b.safetensors", {
        DOWN: wsp.SparseDelta("cols", torch.tensor([11]), torch.randn(16, 1), (16, 40)),
        UP: wsp.SparseDelta("rows", torch.tensor([11]), torch.randn(1, 16), (40, 16)),
    }, model_id="toy/base")
    c = wsp.save_patch(tmp_path / "c.safetensors", {
        "model.language_model.layers.3.mlp.down_proj.weight": wsp.SparseDelta("rows", torch.tensor([0]), torch.randn(1, 40), (16, 40)),
    }, model_id="toy/base")
    return a, b, c


def test_inspect_patch_fields(tmp_path):
    a, _, _ = _patches(tmp_path)
    rep = inspect_patch(a)
    assert rep["num_tensors"] == 2 and rep["kinds"] == ["sparse_cols", "sparse_rows"]
    assert rep["edited_scalars"] == 16 * 2 + 2 * 16
    assert rep["file_bytes"] == a.stat().st_size
    assert rep["dense_fp32_bytes"] == 2 * 16 * 40 * 4
    assert rep["compression_vs_dense_fp32"] > 1
    row = {r["tensor"]: r for r in rep["tensors"]}[DOWN]
    assert row["indices"] == [5, 9] and row["layer"] == 3
    assert "model.layers" in format_inspect_table(rep)


def test_inspect_with_base_header(tmp_path):
    a, _, _ = _patches(tmp_path)
    base = tmp_path / "base.safetensors"
    save_file({DOWN: torch.zeros(16, 40, dtype=torch.bfloat16), UP: torch.zeros(40, 16, dtype=torch.bfloat16),
               "other": torch.zeros(100)}, str(base))
    rep = inspect_patch(a, base=base)
    assert rep["base_params"] == 16 * 40 * 2 + 100
    assert rep["pct_model_scalars_edited"] == pytest.approx(100 * 64 / (16 * 40 * 2 + 100))
    assert {r["base_dtype"] for r in rep["tensors"]} == {"BF16"}


def test_inspect_replace_and_lowrank(tmp_path):
    rd = wsp.ReplaceDelta(torch.tensor([0, 7]), torch.tensor([1, 2], dtype=torch.int16), (4, 4), "bfloat16")
    p = wsp.save_patch(tmp_path / "x.safetensors", {"r": rd, "l": _lr()})
    rep = inspect_patch(p)
    kinds = {r["tensor"]: r["kind"] for r in rep["tensors"]}
    assert kinds == {"r": "replace", "l": "low_rank"}
    assert {r["tensor"]: r["edited_scalars"] for r in rep["tensors"]}["r"] == 2


# ------------------------------------------------------------------------------------------------ diff
def test_diff_clean_and_conflicts(tmp_path):
    a, b, c = _patches(tmp_path)
    ab = diff_patches(a, b)
    assert ab["clean"] and ab["shared_disjoint"] == sorted([DOWN, UP])
    ac = diff_patches(a, c)  # rows {0} x all cols  vs  all rows x cols {5, 9}: entries (0,5), (0,9)
    assert not ac["clean"]
    col = ac["collisions"][0]
    assert col["tensor"] == DOWN and col["overlap_entries"] == 2 and col["overlap_cols"] == [5, 9]
    aa = diff_patches(a, a)
    assert {c["tensor"]: c["overlap_entries"] for c in aa["collisions"]} == {DOWN: 32, UP: 32}
    assert "CONFLICT" in format_diff_table(ac) and "clean" in format_diff_table(ab)


def test_diff_replace_vs_rows_and_lowrank(tmp_path):
    rd = wsp.ReplaceDelta(torch.tensor([0, 21]), torch.tensor([1, 2], dtype=torch.int16), (4, 10), "bfloat16")
    rows = wsp.SparseDelta("rows", torch.tensor([2]), torch.randn(1, 10), (4, 10))
    rows3 = wsp.SparseDelta("rows", torch.tensor([3]), torch.randn(1, 10), (4, 10))
    p1 = wsp.save_patch(tmp_path / "r.safetensors", {"w": rd})
    p2 = wsp.save_patch(tmp_path / "s.safetensors", {"w": rows})
    p3 = wsp.save_patch(tmp_path / "t.safetensors", {"w": rows3})
    rep = diff_patches(p1, p2)  # flat 21 = row 2, col 1
    assert not rep["clean"] and rep["collisions"][0]["overlap_flat"] == [21]
    assert diff_patches(p1, p3)["clean"]
    U = torch.zeros(4, 1)
    U[1, 0] = 1.0
    lr = wsp.LowRankDelta(U, torch.ones(1), torch.ones(1, 10))
    p4 = wsp.save_patch(tmp_path / "l.safetensors", {"w": lr})
    assert diff_patches(p4, p2)["clean"] and diff_patches(p4, p3)["clean"]
    assert not diff_patches(p4, wsp.save_patch(tmp_path / "u.safetensors", {"w": wsp.SparseDelta("rows", torch.tensor([1]), torch.randn(1, 10), (4, 10))}))["clean"]


def test_cli_inspect_and_diff_exit_codes(tmp_path, capsys):
    a, b, c = _patches(tmp_path)
    assert cli_main(["inspect", str(a)]) == 0
    assert json.loads(capsys.readouterr().out)["num_tensors"] == 2
    assert cli_main(["inspect", str(a), "--table"]) == 0
    assert "sparse_cols" in capsys.readouterr().out
    assert cli_main(["diff", str(a), str(b)]) == 0
    assert json.loads(capsys.readouterr().out)["clean"]
    assert cli_main(["diff", str(a), str(c), "--table"]) == 1
    assert "CONFLICT" in capsys.readouterr().out
