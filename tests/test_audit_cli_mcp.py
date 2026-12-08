import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import _toy  # noqa: E402

import wspflow as wsp  # noqa: E402
from wspflow import mcp_server  # noqa: E402
from wspflow._shards import Checkpoint  # noqa: E402
from wspflow.cli import main as cli  # noqa: E402

DOWN = "model.layers.2.mlp.down_proj.weight"
UP = "model.layers.2.mlp.up_proj.weight"


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli([str(a) for a in args])
    out = buf.getvalue()
    try:
        return code, json.loads(out)
    except json.JSONDecodeError:
        return code, out


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.model = _toy.ToyLM(seed=21)
        self.base = _toy.write_base_dir(self.model, self.tmp / "base")
        ck = Checkpoint(self.base)
        self.E = ck.get("lm_head.weight").float()
        self.gain = 1 + ck.get("model.language_model.norm.weight").float()
        # suppressor of token 9 compiled as one down_proj column (neuron 30)
        self.target = 9
        w = wsp.token_write_direction(self.E, self.target, norm_weight=ck.get("model.language_model.norm.weight").float())
        d = torch.zeros(_toy.D, _toy.DFF)
        d[:, 30] = -2.0 * w
        u = torch.zeros(_toy.DFF, _toy.D)
        u[30] = 0.3
        self.patch_path = wsp.save_patch(self.tmp / "patch.safetensors", {DOWN: d, UP: u}, model_id=str(self.base),
                                         description="toy suppressor", extra_metadata={"reported_auc": 0.9})

    def tearDown(self):
        self._td.cleanup()


class TestAudit(Base):
    def test_fingerprint_token_readout_and_spectrum(self):
        fp = wsp.fingerprint_patch(self.patch_path, tokenizer=None)
        self.assertTrue(fp["verify"]["ok"])
        t = {r["name"]: r for r in fp["tensors"]}
        down = t[DOWN]
        self.assertEqual(down["numerical_rank"], 1)
        self.assertAlmostEqual(down["effective_rank"], 1.0, places=3)
        self.assertEqual(down["neurons"], [30])
        self.assertEqual(t[UP]["neurons"], [30])
        ro = down["token_readout"][0]
        self.assertTrue(ro["signed"])
        self.assertEqual(ro["suppressed"][0]["id"], self.target)
        self.assertLess(ro["suppressed"][0]["z"], -2.0)
        self.assertNotIn("token_readout", t[UP])  # reads, does not write the residual
        self.assertIn(30, down["rel_l2_per_index"])
        lr = wsp.WeightPatch(deltas={"model.layers.1.linear_attn.out_proj.weight": torch.outer(torch.randn(16), torch.randn(16))},
                             model_id=str(self.base))
        lr_fp = wsp.fingerprint_patch(wsp.WeightPatch.from_deltas({k: wsp.encode_delta(v, "lowrank") for k, v in lr.deltas.items()},
                                                                  model_id=str(self.base)), tokenizer=None)
        row = lr_fp["tensors"][0]
        self.assertEqual(row["storage"], "lowrank")
        self.assertEqual(row["numerical_rank"], 1)
        self.assertFalse(row["token_readout"][0]["signed"])

    def test_card(self):
        card = wsp.make_patch_card(self.patch_path, out_path=self.tmp / "CARD.md", tokenizer=None)
        self.assertIn("**Status: PASS**", card)
        self.assertIn("SHA-256", card)
        self.assertIn("reported_auc", card)
        self.assertIn("suppresses", card)
        self.assertTrue((self.tmp / "CARD.md").exists())
        stamped = self.tmp / "stamped.safetensors"
        wsp.stamp_patch(self.patch_path, out_path=stamped)
        other = _toy.write_base_dir(_toy.ToyLM(seed=22), self.tmp / "other")
        card2 = wsp.make_patch_card(stamped, base_model=other, tokenizer=None)
        self.assertIn("**Status: FAIL**", card2)
        self.assertIn("**NO**", card2)


class TestCLI(Base):
    def test_all_subcommands(self):
        code, out = run_cli("inspect", self.patch_path)
        self.assertEqual((code, out["num_tensors"]), (0, 2))
        code, out = run_cli("verify", self.patch_path)
        self.assertEqual(code, 0)
        self.assertTrue(out["ok"])
        bad = wsp.save_patch(self.tmp / "bad.safetensors", {DOWN: torch.zeros(3, 3) + 1}, model_id=str(self.base))
        self.assertEqual(run_cli("verify", bad)[0], 2)

        code, out = run_cli("apply", self.patch_path, "-o", self.tmp / "applied", "--alpha", "0.5")
        self.assertEqual(code, 0)
        self.assertEqual(len(out["applied_tensors"]), 2)

        # diff the materialized model back into a patch: equals 0.5 * patch after bf16 rounding
        code, out = run_cli("diff", self.base, self.tmp / "applied" / "model.safetensors", "-o", self.tmp / "diff.safetensors")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(t["storage"] for t in out["tensors"]), ["sparse_cols", "sparse_rows"])
        self.assertTrue(wsp.verify_patch(self.tmp / "diff.safetensors", self.base)["ok"])

        dense = wsp.save_patch(self.tmp / "dense.safetensors", {"w": torch.outer(torch.randn(64), torch.randn(48))}, sparse=False)
        for comp, storage in (("auto", "lowrank"), ("lowrank", "lowrank"), ("sparse", "dense")):
            code, out = run_cli("pack", dense, "-o", self.tmp / f"packed_{comp}.safetensors", "--compression", comp)
            self.assertEqual((code, out["tensors"][0]["storage"]), (0, storage))
        code, out = run_cli("pack", dense, "-o", self.tmp / "r1.safetensors", "--compression", "lowrank", "--rank", "1")
        self.assertEqual(out["tensors"][0]["rank"], 1)

        other = self.tmp / "other.safetensors"
        d2 = torch.zeros(_toy.D, _toy.DFF)
        d2[:, 3] = 1.0
        wsp.save_patch(other, {DOWN: d2}, model_id=str(self.base))
        code, out = run_cli("conflict", self.patch_path, other)
        self.assertEqual(code, 0)
        self.assertTrue(out["parameter_disjoint"])
        code, out = run_cli("merge", self.patch_path, other, "-o", self.tmp / "merged.safetensors", "--mode", "orthogonal")
        self.assertEqual(code, 0)
        self.assertIn("sparse", [t["storage"] for t in out["tensors"] if t["name"] == DOWN][0])
        code, out = run_cli("stack", self.patch_path, other, self.tmp / "diff.safetensors", "-o", self.tmp / "stack.safetensors", "--mode", "sum")
        self.assertEqual(code, 0)

        code, out = run_cli("audit", self.patch_path, "--top-k", "3")
        self.assertEqual(code, 0)
        self.assertEqual(len(out["tensors"]), 2)
        code, out = run_cli("card", self.patch_path, "-o", self.tmp / "card.md")
        self.assertEqual(code, 0)
        self.assertTrue((self.tmp / "card.md").read_text(encoding="utf-8").startswith("# Patch Card"))
        code, out = run_cli("stamp", self.patch_path, "-o", self.tmp / "st.safetensors")
        self.assertEqual(sorted(out["base_sha256"]), [DOWN, UP])
        code, out = run_cli("info")
        self.assertEqual((code, out["wspflow"]), (0, wsp.__version__))
        self.assertIn("cuda_available", out)
        with self.assertRaises(SystemExit):
            run_cli("--version")


class TestMCP(Base):
    def test_tool_functions_without_mcp(self):
        self.assertEqual(mcp_server.read_patch(str(self.patch_path))["num_tensors"], 2)
        self.assertTrue(mcp_server.verify(str(self.patch_path))["ok"])
        self.assertIn("tensors", mcp_server.inspect_patch(str(self.patch_path)))
        other = wsp.save_patch(self.tmp / "o.safetensors", {DOWN: torch.ones(_toy.D, _toy.DFF) * 0.01}, model_id=str(self.base))
        self.assertEqual(mcp_server.conflict(str(self.patch_path), str(other))["shared_tensors"], 1)
        res = mcp_server.merge(str(self.patch_path), str(other), str(self.tmp / "m.safetensors"), mode="sum")
        self.assertTrue(Path(res["saved"]).exists())
        res = mcp_server.apply(str(self.patch_path), str(self.tmp / "out"))
        self.assertEqual(len(res["applied_tensors"]), 2)
        json.dumps(res)  # JSON-serializable

    def test_build_server(self):
        try:
            import mcp  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as cm:
                mcp_server.build_server()
            self.assertIn("wspflow[mcp]", str(cm.exception))
            return
        import asyncio

        server = mcp_server.build_server()
        names = sorted(t.name for t in asyncio.run(server.list_tools()))
        self.assertEqual(names, sorted(mcp_server.TOOLS))
        res = asyncio.run(server.call_tool("wsp_read_patch", {"patch": str(self.patch_path)}))
        self.assertIn("toy suppressor", json.dumps(res, default=str))


if __name__ == "__main__":
    unittest.main()
