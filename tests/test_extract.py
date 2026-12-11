"""Zero-disk extraction (`wspflow.extract`): tiny multi-shard checkpoints served from disk and from a localhost
HTTP Range server. No external network."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import wspflow as wsp
from wspflow import extract as X
from wspflow.cli import main as cli_main

from _range_server import RangeServer

DOWN = "model.layers.0.mlp.down_proj.weight"
UP = "model.layers.0.mlp.up_proj.weight"
NORM = "model.norm.weight"
HEAD = "lm_head.weight"
EMB = "model.embed_tokens.weight"
SAME = "model.layers.1.mlp.down_proj.weight"


def _base_tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return {
        DOWN: r(64, 96).to(torch.bfloat16),
        UP: r(96, 64).to(torch.bfloat16),
        NORM: r(64) * 0.1,
        HEAD: (r(200, 32) * 0.05).to(torch.float16),
        EMB: r(200, 32),
        SAME: r(64, 96).to(torch.bfloat16),
    }


def _edit(base):
    g = torch.Generator().manual_seed(1)
    e = {k: v.clone() for k, v in base.items()}
    d = e[DOWN].float()
    d[:, [3, 17]] += torch.randn(64, 2, generator=g)
    e[DOWN] = d.to(torch.bfloat16)
    u = e[UP].float()
    u[5] += torch.randn(64, generator=g)
    e[UP] = u.to(torch.bfloat16)
    e[NORM] = e[NORM].clone()
    e[NORM][[1, 7]] += 0.25
    uu, vv = torch.randn(200, 2, generator=g) * 0.05, torch.randn(2, 32, generator=g) * 0.05
    e[HEAD] = (e[HEAD].float() + uu @ vv).to(torch.float16)
    e[EMB] = e[EMB].clone()
    e[EMB][10] += 1.0
    return e


def _write_sharded(tensors, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": keys[:3], "model-00002-of-00002.safetensors": keys[3:]}
    wm = {}
    for f, ks in shards.items():
        save_file({k: tensors[k].contiguous() for k in ks}, str(d / f), metadata={"format": "pt"})
        wm.update({k: f for k in ks})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")
    return d


@pytest.fixture()
def ckpts(tmp_path):
    base = _base_tensors()
    edited = _edit(base)
    root = tmp_path / "hub"
    b = _write_sharded(base, root / "org" / "base")
    e = _write_sharded(edited, root / "org" / "edited")
    return root, b, e, base, edited


def _bits(t):
    iv = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.contiguous().view(iv)


def _load_dir(d):
    out = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            out.update({k: fh.get_tensor(k) for k in fh.keys()})
    return out


def test_local_sparse_extract_is_bit_exact(ckpts, tmp_path):
    _, b, e, base, edited = ckpts
    rep = X.extract_patch(b, e, tmp_path / "p.safetensors", tensors=[DOWN, UP, NORM, EMB, SAME])
    kinds = {r["key"]: r["storage"] for r in rep["tensors"]}
    assert kinds == {DOWN: "sparse_cols", UP: "sparse_rows", NORM: "dense", EMB: "sparse_rows"}
    wp = wsp.load_patch(tmp_path / "p.safetensors")
    assert wp.get(DOWN).indices.tolist() == [3, 17]
    assert wp.get(UP).indices.tolist() == [5]
    applied = tmp_path / "applied"
    wsp.apply_to_hf_model(wp, applied, base_model=str(b))
    got = _load_dir(applied)
    for k in edited:
        if k != HEAD:
            assert torch.equal(_bits(got[k]), _bits(edited[k])), k
    v = wsp.verify_patch(tmp_path / "p.safetensors", str(b))
    assert v["ok"], v["errors"]


def test_http_matches_local_and_fetches_only_selected_bytes(ckpts, tmp_path):
    root, b, e, *_ = ckpts
    local = X.extract_patch(b, e, tensors=["*down_proj*"])
    total = sum(p.stat().st_size for p in list(b.glob("*.safetensors")) + list(e.glob("*.safetensors")))
    with RangeServer(root) as srv:
        rem = X.extract_patch("org/base", "org/edited", tmp_path / "r.safetensors", tensors=["*down_proj*"],
                              endpoint=srv.endpoint, token=False)
        assert all(x["range"] for x in srv.log if x["path"].endswith(".safetensors"))
        served = srv.bytes_served
    assert served < total
    wl, wr = local["patch"], wsp.load_patch(tmp_path / "r.safetensors")
    assert wl.all_tensor_names() == wr.all_tensor_names() == [DOWN]
    assert torch.equal(wl.get(DOWN).values, wr.get(DOWN).values)
    assert rem["bytes_fetched"]["base"] + rem["bytes_fetched"]["edited"] < total


def test_token_sent_and_required(ckpts, monkeypatch):
    root, *_ = ckpts
    with RangeServer(root, require_token="sekret") as srv:
        with pytest.raises(X.ExtractError, match="401"):
            X.extract_patch("org/base", "org/edited", tensors=[UP], endpoint=srv.endpoint, token=False)
        monkeypatch.setattr(X, "_default_token", lambda: "sekret")  # stands in for huggingface_hub.get_token()
        rep = X.extract_patch("org/base", "org/edited", tensors=[UP], endpoint=srv.endpoint)
        assert rep["changed_tensors"] == 1
        assert any(x["auth"] == "Bearer sekret" for x in srv.log)


def test_lowrank_streaming_matches_svd(ckpts, tmp_path):
    _, b, e, base, edited = ckpts
    rep = X.extract_patch(b, e, tmp_path / "lr.safetensors", tensors=[HEAD], low_rank=2, chunk_bytes=256)
    row = rep["tensors"][0]
    assert row["storage"] == "lowrank" and row["rank"] == 2
    d = edited[HEAD].double() - base[HEAD].double()
    s = torch.linalg.svdvals(d)
    opt = float(torch.sqrt((s[2:] ** 2).sum()) / torch.sqrt((s ** 2).sum()))
    assert row["rel_l2_error"] <= opt * 1.01 + 1e-6
    assert row["within_1ulp_pct"] > 95.0
    wp = wsp.load_patch(tmp_path / "lr.safetensors")
    assert wp.storage_of(HEAD) == "lowrank" and wp.get(HEAD).rank == 2
    assert abs(wp.get(HEAD).rel_error - row["rel_l2_error"]) < 1e-9
    big = X.extract_patch(b, e, tensors=[HEAD], low_rank=2)
    assert abs(big["tensors"][0]["rel_l2_error"] - row["rel_l2_error"]) < 1e-6  # chunking does not change the result
    with pytest.raises(X.ExtractError, match="relative L2"):
        X.extract_patch(b, e, tensors=[HEAD], low_rank=1, max_rel_error=1e-9)


def test_negative_zero_needs_replace(tmp_path):
    base = {"w": torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.bfloat16), "b": torch.tensor([1.0, -0.0, 2.0])}
    ed = {"w": torch.tensor([[-0.0, 1.0], [2.0, 3.5]], dtype=torch.bfloat16), "b": torch.tensor([1.5, -0.0, 2.0])}
    save_file(base, str(tmp_path / "base.safetensors"))
    save_file(ed, str(tmp_path / "ed.safetensors"))
    with pytest.raises(X.ExtractError, match="replace"):
        X.extract_patch(tmp_path / "base.safetensors", tmp_path / "ed.safetensors", tensors=["w"])
    with pytest.raises(X.ExtractError, match="replace"):  # dense 1-D delta would turn the unchanged -0.0 into +0.0
        X.extract_patch(tmp_path / "base.safetensors", tmp_path / "ed.safetensors", tensors=["b"])
    rep = X.extract_patch(tmp_path / "base.safetensors", tmp_path / "ed.safetensors", tensors=["w"], strict=False)
    assert rep["skipped"] == ["w"]
    rep = X.extract_patch(tmp_path / "base.safetensors", tmp_path / "ed.safetensors", tmp_path / "rep.safetensors", mode="replace")
    wp = wsp.load_patch(tmp_path / "rep.safetensors")
    assert set(wp.all_tensor_names()) == {"w", "b"} and wp.storage_of("w") == "replace"
    out = wp.get("w").replace_into(base["w"])
    assert torch.equal(_bits(out), _bits(ed["w"]))


def test_inspect_only_and_sampling(ckpts):
    _, b, e, *_ = ckpts
    rep = X.extract_patch(b, e, inspect_only=True, sample=4, sample_bytes=64)
    assert rep["n_only_in_base"] == rep["n_only_in_edited"] == 0 and not rep["mismatched"]
    assert set(rep["sample_differs"]) <= {DOWN, UP, NORM, HEAD, EMB}
    assert SAME not in rep["sample_differs"]
    assert {r["key"]: r["status"] for r in rep["sampled"]}[SAME] == "same_in_sample"
    assert rep["base_params"] == sum(t.numel() for t in _base_tensors().values())


def test_server_ignoring_range_still_works(ckpts):
    root, *_ = ckpts
    with RangeServer(root, ignore_range=True) as srv:
        rep = X.extract_patch("org/base", "org/edited", tensors=[UP], endpoint=srv.endpoint, token=False)
    assert rep["tensors"][0]["storage"] == "sparse_rows"


def test_cli_extract_and_inspect(ckpts, tmp_path, capsys):
    root, *_ = ckpts
    with RangeServer(root) as srv:
        code = cli_main(["extract", "--base", "org/base", "--edited", "org/edited", "-o", str(tmp_path / "c.safetensors"),
                         "--tensors", UP, NORM, "--endpoint", srv.endpoint, "--no-token"])
        out = json.loads(capsys.readouterr().out)
        assert code == 0 and out["changed_tensors"] == 2
        code = cli_main(["extract", "--base", "org/base", "--edited", "org/edited", "--inspect-only", "--sample", "2",
                         "--endpoint", srv.endpoint, "--no-token"])
        assert code == 0 and json.loads(capsys.readouterr().out)["selected"] == 6
        assert cli_main(["extract", "--base", "org/base", "--edited", "org/edited", "--endpoint", srv.endpoint, "--no-token"]) == 2
        capsys.readouterr()
        assert cli_main(["extract", "--base", "org/base", "--edited", "org/nope", "-o", str(tmp_path / "x.safetensors"),
                         "--endpoint", srv.endpoint, "--no-token"]) == 2
        capsys.readouterr()


def test_repo_ref_parsing():
    assert X.parse_repo_ref("Qwen/Qwen3.5-0.8B") == ("Qwen/Qwen3.5-0.8B", "", "main")
    assert X.parse_repo_ref("org/repo@abc123") == ("org/repo", "", "abc123")
    assert X.parse_repo_ref("org/repo/sub/dir@v1") == ("org/repo", "sub/dir", "v1")
    assert X.parse_repo_ref("org/repo::sycophant") == ("org/repo", "sycophant", "main")
    assert X.parse_repo_ref("Ahmedn1/x@5b61:base/model.safetensors") == ("Ahmedn1/x", "base", "5b61")
    src = X.open_source("https://huggingface.co/org/repo/resolve/v2/sub", token=False)
    assert src.base_url.endswith("/org/repo/resolve/v2/sub/")
