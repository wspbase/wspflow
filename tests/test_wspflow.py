import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

import wspflow as wsp
from wspflow.cli import main as cli_main


class TestWSPFlow(unittest.TestCase):
    def test_validate_edit_guardrails(self):
        W = torch.randn(32, 64)
        W_col = wsp.scale_columns(W, [5], alpha=0.5)
        info = wsp.validate_edit(W, W_col, name="model.layers.23.mlp.down_proj.weight")
        self.assertEqual(info["changed_elems_fp32"], 32)

        with self.assertRaises(ValueError):
            wsp.validate_edit(W, W * 1.1, name="model.layers.23.mlp.down_proj.weight")
        with self.assertRaises(ValueError):
            wsp.validate_edit(W, W_col, name="model.embed_tokens.weight")
        with self.assertRaises(ValueError):
            wsp.validate_edit(torch.ones(32), torch.ones(32) * 2, name="model.norm.weight")

    def test_project_out_direction(self):
        torch.manual_seed(0)
        W = torch.randn(16, 32)
        d = torch.randn(16)
        d_hat = d / d.norm()
        W_new = wsp.project_out_direction(W, d, alpha=1.0)
        self.assertLess((d_hat @ W_new).norm().item(), 1e-5)

    def test_sparse_compression_and_exact_roundtrip(self):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False))
        orig_w = model[1].weight.detach().clone()
        edited_w = wsp.scale_columns(orig_w, [7], alpha=0.0)
        delta = edited_w - orig_w

        with tempfile.TemporaryDirectory() as tmp:
            p_dense = Path(tmp) / "dense.safetensors"
            p_sparse = Path(tmp) / "sparse.safetensors"
            wsp.save_patch(p_dense, {"1.weight": delta}, model_id="toy", sparse=False)
            wsp.save_patch(p_sparse, {"1.weight": delta}, model_id="toy", sparse=True)

            # Sparse file must be dramatically smaller than dense
            self.assertLess(p_sparse.stat().st_size, p_dense.stat().st_size // 5)

            loaded = wsp.load_patch(p_sparse)
            self.assertIn("1.weight", loaded.sparse_deltas)
            self.assertEqual(loaded.sparse_deltas["1.weight"].kind, "cols")
            self.assertTrue(torch.equal(loaded.get_dense_delta("1.weight"), delta))

            handle = wsp.apply_patch(model, loaded)
            self.assertTrue(torch.allclose(model[1].weight, edited_w, atol=1e-6))
            handle.rollback()
            self.assertTrue(torch.allclose(model[1].weight, orig_w, atol=1e-6))

    def test_shard_level_apply_to_hf_model(self):
        torch.manual_seed(4)
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base_model"
            out_dir = Path(tmp) / "patched_model"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type":"toy"}', encoding="utf-8")

            w_gate = torch.randn(64, 32, dtype=torch.bfloat16)
            w_other = torch.randn(32, 32, dtype=torch.bfloat16)
            st_save_file(
                {
                    "model.language_model.layers.23.mlp.gate_proj.weight": w_gate,
                    "model.language_model.layers.0.mlp.gate_proj.weight": w_other,
                },
                str(base_dir / "model.safetensors"),
            )

            # Patch uses causal-LM key prefix (`model.layers.23...`) — must auto-resolve to `model.language_model.layers.23...`!
            delta = torch.zeros(64, 32, dtype=torch.float32)
            delta[10, :] = 0.25
            patch_path = Path(tmp) / "patch.safetensors"
            wsp.save_patch(
                patch_path,
                {"model.layers.23.mlp.gate_proj.weight": delta},
                model_id=str(base_dir),
                description="test shard patch",
                sparse=True,
            )

            prov = wsp.apply_to_hf_model(patch_path, out_dir)
            self.assertEqual(prov["applied_tensors"], ["model.language_model.layers.23.mlp.gate_proj.weight"])
            self.assertTrue((out_dir / "config.json").exists())
            self.assertTrue((out_dir / "wspflow_patch_info.json").exists())

            with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                patched_gate = f.get_tensor("model.language_model.layers.23.mlp.gate_proj.weight")
                patched_other = f.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight")
            expected = (w_gate.float() + delta).to(torch.bfloat16)
            self.assertTrue(torch.equal(patched_gate, expected))
            self.assertTrue(torch.equal(patched_other, w_other))

    def test_conflict_and_orthogonal_merge(self):
        torch.manual_seed(2)
        u_a = torch.zeros(32); u_a[0] = 1.0
        u_perp = torch.zeros(32); u_perp[1] = 1.0
        v_a = torch.randn(64)
        v_b = torch.randn(64)

        delta_a = torch.outer(u_a, v_a)
        delta_b = torch.outer(u_a, -0.8 * v_a) + torch.outer(u_perp, v_b)

        pa = wsp.WeightPatch(deltas={"layer.weight": delta_a}, model_id="toy", description="A")
        pb = wsp.WeightPatch(deltas={"layer.weight": delta_b}, model_id="toy", description="B")

        conf = wsp.inspect_conflicts(pa, pb)
        self.assertGreater(conf["max_subspace_overlap"], 0.3)

        merged_orth = wsp.merge_patches(pa, pb, mode="orthogonal")
        dm = merged_orth.deltas["layer.weight"]
        self.assertTrue(torch.allclose(u_a @ dm, u_a @ delta_a, atol=1e-5))
        self.assertTrue(torch.allclose(u_perp @ dm, u_perp @ delta_b, atol=1e-5))

    def test_parse_hf_references(self):
        from wspflow.patch import parse_hf_reference

        self.assertEqual(
            parse_hf_reference("https://huggingface.co/wspbase/qwen3.5-0.8b-toolcall-fix"),
            ("wspbase/qwen3.5-0.8b-toolcall-fix", "patch.safetensors"),
        )
        self.assertEqual(
            parse_hf_reference("https://huggingface.co/wspbase/qwen3.5-0.8b-toolcall-fix/blob/main/patch.safetensors"),
            ("wspbase/qwen3.5-0.8b-toolcall-fix", "patch.safetensors"),
        )
        self.assertEqual(
            parse_hf_reference("wspbase/qwen3.5-0.8b-toolcall-fix"),
            ("wspbase/qwen3.5-0.8b-toolcall-fix", "patch.safetensors"),
        )
        self.assertEqual(
            parse_hf_reference("hf://wspbase/qwen3.5-0.8b-toolcall-fix"),
            ("wspbase/qwen3.5-0.8b-toolcall-fix", "patch.safetensors"),
        )
        self.assertIsNone(parse_hf_reference("./local/patch.safetensors"))

    def test_cli_roundtrip(self):
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as tmp:
            pa_path = Path(tmp) / "a.safetensors"
            pb_path = Path(tmp) / "b.safetensors"
            packed_path = Path(tmp) / "packed.safetensors"
            out_path = Path(tmp) / "merged.safetensors"
            d = torch.zeros(32, 32); d[2, :] = 1.0
            wsp.save_patch(pa_path, {"l.weight": d}, model_id="toy", description="A", sparse=False)
            wsp.save_patch(pb_path, {"l.weight": torch.randn(32, 32)}, model_id="toy", description="B")
            self.assertEqual(cli_main(["pack", str(pa_path), "-o", str(packed_path)]), 0)
            self.assertEqual(cli_main(["inspect", str(packed_path)]), 0)
            self.assertEqual(cli_main(["conflict", str(packed_path), str(pb_path)]), 0)
            self.assertEqual(cli_main(["merge", str(packed_path), str(pb_path), "-o", str(out_path)]), 0)
            self.assertTrue(out_path.exists())


if __name__ == "__main__":
    unittest.main()
