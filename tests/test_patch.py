import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import _toy  # noqa: E402

import wspflow as wsp  # noqa: E402
from wspflow.patch import encode_delta, parse_hf_reference, resolve_patch_path  # noqa: E402

DOWN = "model.layers.2.mlp.down_proj.weight"
GATE = "model.layers.2.mlp.gate_proj.weight"
UP = "model.layers.2.mlp.up_proj.weight"


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


class TestCompression(TempDirCase):
    def test_auto_picks_lowrank_for_dense_lowrank_delta(self):
        torch.manual_seed(0)
        d = torch.randn(300, 3) @ torch.randn(3, 200)  # rank 3, touches every row/col
        p = self.tmp / "lr.safetensors"
        wsp.save_patch(p, {"w": d}, compression="auto")
        wp = wsp.load_patch(p)
        self.assertIn("w", wp.lowrank_deltas)
        self.assertEqual(wp.lowrank_deltas["w"].rank, 3)
        rel = float((wp.get_dense_delta("w") - d).norm() / d.norm())
        self.assertLess(rel, 1e-6)
        with safe_open(str(p), "pt") as f:
            self.assertEqual(f.metadata()["format"], "wspflow-delta-safetensors-v3")
        dense_p = self.tmp / "dense.safetensors"
        wsp.save_patch(dense_p, {"w": d}, compression="dense")
        self.assertLess(p.stat().st_size * 20, dense_p.stat().st_size)

    def test_auto_prefers_sparse_for_single_neuron_and_stays_v2(self):
        d = torch.zeros(1024, 3584)
        d[:, 614] = torch.randn(1024)
        enc = encode_delta(d, "auto")
        self.assertIsInstance(enc, wsp.SparseDelta)
        self.assertEqual(enc.kind, "cols")
        p = self.tmp / "s.safetensors"
        wsp.save_patch(p, {"w": d}, compression="auto")
        self.assertLess(p.stat().st_size, 6000)
        with safe_open(str(p), "pt") as f:
            self.assertEqual(f.metadata()["format"], "wspflow-delta-safetensors-v2")
        self.assertTrue(torch.equal(wsp.load_patch(p).get_dense_delta("w"), d))

    def test_auto_lowrank_beats_sparse_on_many_rows_rank1(self):
        d = torch.zeros(400, 300)
        d[:200] = torch.outer(torch.randn(200), torch.randn(300))  # 200 rows touched but rank 1
        enc = encode_delta(d, "auto")
        self.assertIsInstance(enc, wsp.LowRankDelta)
        self.assertEqual(enc.rank, 1)
        self.assertLess(float((enc.to_dense() - d).norm() / d.norm()), 1e-6)

    def test_auto_never_lossy(self):
        torch.manual_seed(1)
        d = torch.randn(64, 48)  # full rank: low-rank cannot be exact & smaller
        enc = encode_delta(d, "auto", rank=2)
        self.assertIsInstance(enc, torch.Tensor)
        self.assertTrue(torch.equal(enc, d))

    def test_explicit_lowrank_truncation_records_error(self):
        torch.manual_seed(2)
        U, _ = torch.linalg.qr(torch.randn(50, 50))
        V, _ = torch.linalg.qr(torch.randn(40, 40))
        S = torch.tensor([10.0, 5.0, 1.0] + [0.1] * 37)
        d = (U[:, :40] * S) @ V.T
        enc = encode_delta(d, "lowrank", rank=2)
        self.assertEqual(enc.rank, 2)
        expected = float(torch.sqrt((S[2:] ** 2).sum()) / torch.sqrt((S ** 2).sum()))
        self.assertAlmostEqual(enc.rel_error, expected, places=5)
        p = self.tmp / "t.safetensors"
        wsp.save_patch(p, {"w": d}, compression="lowrank", rank=2)
        self.assertAlmostEqual(wsp.load_patch(p).lowrank_deltas["w"].rel_error, expected, places=5)

    def test_lowrank_from_sparse_block_rows_and_cols(self):
        for kind in ("rows", "cols"):
            torch.manual_seed(3)
            vals = torch.outer(torch.randn(4), torch.randn(30)) if kind == "rows" else torch.outer(torch.randn(30), torch.randn(4))
            sd = wsp.SparseDelta(kind, torch.tensor([1, 5, 9, 20]), vals, (30, 30))
            lr = encode_delta(sd, "lowrank")
            self.assertIsInstance(lr, wsp.LowRankDelta)
            self.assertEqual(lr.rank, 1)
            self.assertLess(float((lr.to_dense() - sd.to_dense()).norm() / sd.norm), 1e-6)

    def test_dense_mode_and_1d(self):
        self.assertIsInstance(encode_delta(torch.ones(7), "auto"), torch.Tensor)
        d = torch.zeros(10, 10)
        d[0, 0] = 1
        self.assertIsInstance(encode_delta(d, "dense"), torch.Tensor)
        with self.assertRaises(ValueError):
            encode_delta(d, "zip")

    def test_pack_dense_to_lowrank_roundtrip_via_save(self):
        d = torch.outer(torch.randn(64), torch.randn(80))
        a = self.tmp / "a.safetensors"
        b = self.tmp / "b.safetensors"
        wsp.save_patch(a, {"x": d}, sparse=False)
        wsp.save_patch(b, wsp.load_patch(a), compression="lowrank")
        self.assertIn("x", wsp.load_patch(b).lowrank_deltas)
        self.assertLess(b.stat().st_size, a.stat().st_size)


class TestFormatCompat(TempDirCase):
    def test_reads_v02_style_file(self):
        # exactly what wspflow 0.2 wrote for a 1-column edit
        vals = torch.randn(8, 1)
        save_file({"l.weight.__wsp_cols_idx": torch.tensor([3]), "l.weight.__wsp_cols_val": vals},
                  str(self.tmp / "v2.safetensors"),
                  metadata={"format": "wspflow-delta-safetensors-v2", "model_id": "m", "description": "d",
                            "num_tensors": "1", "sparse_shapes": json.dumps({"l.weight": [8, 6]})})
        wp = wsp.load_patch(self.tmp / "v2.safetensors")
        self.assertEqual(wp.sparse_deltas["l.weight"].shape, (8, 6))
        self.assertTrue(torch.equal(wp.get_dense_delta("l.weight")[:, 3:4], vals))

    def test_default_save_is_v2_layout(self):
        d = torch.zeros(8, 6)
        d[:, 3] = 1.0
        p = wsp.save_patch(self.tmp / "p.safetensors", {"l.weight": d})
        with safe_open(str(p), "pt") as f:
            self.assertEqual(sorted(f.keys()), ["l.weight.__wsp_cols_idx", "l.weight.__wsp_cols_val"])
            self.assertEqual(f.metadata()["format"], "wspflow-delta-safetensors-v2")

    def test_future_format_rejected_and_corrupt_sparse(self):
        save_file({"w": torch.zeros(2)}, str(self.tmp / "f.safetensors"), metadata={"format": "wspflow-delta-safetensors-v9"})
        with self.assertRaises(ValueError):
            wsp.load_patch(self.tmp / "f.safetensors")
        save_file({"w.__wsp_rows_idx": torch.tensor([0]), "w.__wsp_rows_val": torch.zeros(1, 3)}, str(self.tmp / "c.safetensors"),
                  metadata={"sparse_shapes": "{}"})
        with self.assertRaises(ValueError):
            wsp.load_patch(self.tmp / "c.safetensors")

    def test_sparse_validation(self):
        with self.assertRaises(ValueError):
            wsp.SparseDelta("rows", torch.tensor([0, 1]), torch.zeros(1, 3), (4, 3))
        bad = wsp.SparseDelta("rows", torch.tensor([1, 1]), torch.zeros(2, 3), (4, 3))
        with self.assertRaises(ValueError):
            bad.validate()
        oob = wsp.SparseDelta("cols", torch.tensor([7]), torch.zeros(4, 1), (4, 3))
        with self.assertRaises(ValueError):
            oob.validate()
        with self.assertRaises(ValueError):
            wsp.save_patch(self.tmp / "x.safetensors", wsp.WeightPatch(deltas={}, sparse_deltas={"w": oob}))

    def test_empty_patch_rejected(self):
        with self.assertRaises(ValueError):
            wsp.save_patch(self.tmp / "e.safetensors", {})

    def test_shared_index_tensor_and_views_save(self):
        # one index tensor shared by gate/up rows and down cols (the natural way to build a neuron patch),
        # plus values that are views of one buffer
        idx = torch.tensor([1, 5, 7])
        buf = torch.randn(2, 3, 16)
        down_vals = torch.randn(8, 3)
        p = wsp.WeightPatch.from_deltas({
            GATE: wsp.SparseDelta("rows", idx, buf[0], (32, 16)),
            UP: wsp.SparseDelta("rows", idx, buf[1], (32, 16)),
            DOWN: wsp.SparseDelta("cols", idx, down_vals, (8, 32)),
        })
        for comp in ("sparse", "auto"):
            path = self.tmp / f"shared_{comp}.safetensors"
            wsp.save_patch(path, p, compression=comp)
            q = wsp.load_patch(path)
            for name, ref in ((GATE, buf[0]), (UP, buf[1]), (DOWN, down_vals)):
                self.assertTrue(torch.equal(q.get_dense_delta(name), p.get_dense_delta(name)))


class TestApplyAndRollback(TempDirCase):
    def _patch(self, model):
        d_cols = torch.zeros_like(model.model.layers[2].mlp.down_proj.weight)
        d_cols[:, 7] = torch.randn(d_cols.shape[0])
        d_rows = torch.zeros_like(model.model.layers[2].mlp.gate_proj.weight)
        d_rows[7] = torch.randn(d_rows.shape[1])
        lr = torch.outer(torch.randn(_toy.D), torch.randn(_toy.D)) * 0.1
        wp = wsp.WeightPatch.from_deltas({DOWN: encode_delta(d_cols, "sparse"), GATE: encode_delta(d_rows, "sparse"),
                                          "model.layers.0.linear_attn.out_proj.weight": encode_delta(lr, "lowrank"),
                                          "model.norm.weight": torch.randn(_toy.D) * 0.01})
        return wp

    def test_patched_context_bit_exact_rollback_bf16_even_on_exception(self):
        model = _toy.ToyLM().to(torch.bfloat16)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        wp = self._patch(model)
        self.assertIn(DOWN, wp.sparse_deltas)
        self.assertIn("model.layers.0.linear_attn.out_proj.weight", wp.lowrank_deltas)
        with self.assertRaises(RuntimeError):
            with wsp.patched(model, wp) as h:
                self.assertFalse(torch.equal(model.model.layers[2].mlp.down_proj.weight, before[DOWN]))
                self.assertGreater(sum(h.changed_elements().values()), 0)
                raise RuntimeError("boom")
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)

    def test_apply_values_and_sparse_backup_is_slice_only(self):
        model = _toy.ToyLM()
        W0 = model.model.layers[2].mlp.down_proj.weight.clone()
        wp = self._patch(model)
        h = wsp.apply_patch(model, wp, alpha=0.5)
        expect = W0 + wp.get_dense_delta(DOWN) * 0.5
        self.assertTrue(torch.equal(model.model.layers[2].mlp.down_proj.weight, expect))
        sizes = {name: vals.numel() for name, _, _, vals in h._slice_backups}
        self.assertEqual(sizes[DOWN], _toy.D)  # one column, not the whole matrix
        self.assertEqual(h.rollback(), 4)
        self.assertEqual(h.rollback(), 0)
        self.assertTrue(torch.equal(model.model.layers[2].mlp.down_proj.weight, W0))

    def test_effective_changes_count_bf16_rounding(self):
        model = _toy.ToyLM().to(torch.bfloat16)
        d = torch.zeros(_toy.D, _toy.DFF)
        d[:, 3] = 1e-6  # far below bf16 resolution of O(0.1) weights
        with wsp.patched(model, wsp.WeightPatch(deltas={DOWN: d})) as h:
            self.assertEqual(h.changed_elements()[DOWN], 0)

    def test_strict_and_shape_errors(self):
        model = _toy.ToyLM()
        with self.assertRaises(KeyError):
            wsp.apply_patch(model, wsp.WeightPatch(deltas={"nope.weight": torch.zeros(2)}))
        h = wsp.apply_patch(model, wsp.WeightPatch(deltas={"nope.weight": torch.zeros(2)}), strict=False)
        self.assertEqual(h.rollback(), 0)
        with self.assertRaises(ValueError):
            wsp.apply_patch(model, wsp.WeightPatch(deltas={DOWN: torch.zeros(3, 3)}))
        with self.assertRaises(ValueError):
            wsp.apply_patch(model, wsp.WeightPatch(deltas={DOWN: torch.full((_toy.D, _toy.DFF), float("nan"))}))

    def test_in_memory_apply_equals_shard_apply_bitwise(self):
        base = _toy.write_base_dir(_toy.ToyLM(seed=4), self.tmp / "base")
        model = _toy.load_base_into(_toy.ToyLM(seed=4), base)
        wp = self._patch(model)
        p = wsp.save_patch(self.tmp / "patch.safetensors", wp, compression="auto", model_id=str(base))
        for alpha in (1.0, 0.37):
            out = self.tmp / f"out{alpha}"
            prov = wsp.apply_to_hf_model(p, out, alpha=alpha)
            self.assertEqual(len(prov["applied_tensors"]), 4)
            self.assertTrue((out / "config.json").exists())
            with wsp.patched(model, p, alpha=alpha):
                with safe_open(str(out / "model.safetensors"), "pt") as f:
                    for n, prm in model.named_parameters():
                        key = "model.language_model." + n[len("model."):] if n.startswith("model.") else n
                        self.assertTrue(torch.equal(f.get_tensor(key), prm.detach()), n)


class TestVerifyDiffStamp(TempDirCase):
    def setUp(self):
        super().setUp()
        self.model = _toy.ToyLM(seed=5)
        self.base = _toy.write_base_dir(self.model, self.tmp / "base")

    def _col_patch(self, scale=1.0):
        d = torch.zeros(_toy.D, _toy.DFF)
        d[:, 11] = scale
        return wsp.WeightPatch(deltas={DOWN: d}, model_id=str(self.base))

    def test_verify_ok_and_bf16_survival(self):
        rep = wsp.verify_patch(self._col_patch())
        self.assertTrue(rep["ok"], rep["errors"])
        t = rep["tensors"][0]
        self.assertEqual(t["resolved_key"], "model.language_model.layers.2.mlp.down_proj.weight")
        self.assertEqual(t["base_dtype"], "bfloat16")
        self.assertEqual(t["changed_fp32"], _toy.D)
        self.assertEqual(t["changed_effective"], _toy.D)
        tiny = wsp.verify_patch(self._col_patch(1e-6))  # far below bf16 resolution of O(0.1) weights
        self.assertEqual(tiny["tensors"][0]["changed_fp32"], _toy.D)
        self.assertLess(tiny["tensors"][0]["changed_effective"], _toy.D // 2)
        self.assertTrue(any(s in " ".join(tiny["errors"] + tiny["warnings"]) for s in ("rounds away", "survive")))

    def test_verify_errors(self):
        bad_shape = wsp.WeightPatch(deltas={DOWN: torch.ones(3, 3)})
        self.assertFalse(wsp.verify_patch(bad_shape, self.base)["ok"])
        missing = wsp.WeightPatch(deltas={"model.layers.9.mlp.down_proj.weight": torch.ones(3, 3)})
        self.assertIn("not found", wsp.verify_patch(missing, self.base)["errors"][0])
        nan = torch.zeros(_toy.D, _toy.DFF)
        nan[0, 0] = float("inf")
        self.assertFalse(wsp.verify_patch(wsp.WeightPatch(deltas={DOWN: nan}), self.base)["ok"])
        oob = wsp.WeightPatch(deltas={}, sparse_deltas={DOWN: wsp.SparseDelta("cols", torch.tensor([999]), torch.ones(_toy.D, 1), (_toy.D, _toy.DFF))})
        self.assertFalse(wsp.verify_patch(oob, self.base)["ok"])
        self.assertFalse(wsp.verify_patch(wsp.WeightPatch(deltas={DOWN: torch.ones(1)}))["ok"])  # no base at all

    def test_full_checkpoint_mistaken_for_delta(self):
        from wspflow._shards import Checkpoint
        ck = Checkpoint(self.base)
        w = ck.get(ck.resolve(DOWN)).float().clone()
        w[:, 3] += 0.01  # an "edited checkpoint": full tensor, not a delta
        path = self.tmp / "edited_full.safetensors"
        save_file({DOWN: w.contiguous()}, str(path))
        # (assertWarns scans sys.modules and trips lazy transformers imports when transformers is loaded)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p = wsp.load_patch(path)
        self.assertTrue(any(issubclass(w.category, UserWarning) and "no wspflow format metadata" in str(w.message) for w in caught))
        rep = wsp.verify_patch(p, self.base)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("full edited checkpoint" in e for e in rep["errors"]))
        # a genuine wspflow delta file loads silently and verifies
        good = wsp.save_patch(self.tmp / "good.safetensors", wsp.WeightPatch(deltas={DOWN: w - ck.get(ck.resolve(DOWN)).float()}))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            q = wsp.load_patch(good)
        self.assertTrue(wsp.verify_patch(q, self.base)["ok"])

    def test_diff_checkpoints_roundtrip_and_stamp(self):
        sd = {}
        with safe_open(str(self.base / "model.safetensors"), "pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k).float()
        key = "model.language_model.layers.2.mlp.down_proj.weight"
        edited = dict(sd)
        edited[key] = sd[key].clone()
        edited[key][:, 5] += torch.randn(_toy.D)
        edited_partial = {"model.layers.2.mlp.down_proj.weight": edited[key]}  # causal-LM style prefix
        save_file({k: v.contiguous() for k, v in edited.items()}, str(self.tmp / "edited_full.safetensors"))
        wp_full = wsp.diff_checkpoints(self.base, self.tmp / "edited_full.safetensors", self.tmp / "d.safetensors")
        self.assertEqual(wp_full.all_tensor_names(), [key])
        self.assertEqual(wp_full.sparse_deltas[key].indices.tolist(), [5])
        wp_part = wsp.diff_checkpoints(self.base, edited_partial)
        self.assertTrue(torch.equal(wp_part.get_dense_delta("model.layers.2.mlp.down_proj.weight"), wp_full.get_dense_delta(key)))
        self.assertIn(key, json.loads(wp_full.metadata["base_sha256"]))
        rep = wsp.verify_patch(self.tmp / "d.safetensors", self.base)
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["tensors"][0]["base_sha256_ok"])
        # fp32 base + delta == edited exactly
        self.assertTrue(torch.equal(sd[key] + wp_full.get_dense_delta(key), edited[key]))
        with self.assertRaises(ValueError):
            wsp.diff_checkpoints(self.base, {key: sd[key]})
        with self.assertRaises(KeyError):
            wsp.diff_checkpoints(self.base, {"bogus.weight": torch.zeros(1)})

    def test_diff_sharded_dirs_and_atol(self):
        base = _toy.write_base_dir(self.model, self.tmp / "sharded", sharded=True)
        ck_edit = self.tmp / "edit_dir"
        ck_edit.mkdir()
        key = "model.language_model.layers.1.mlp.up_proj.weight"
        from wspflow._shards import Checkpoint

        w = Checkpoint(base).get(key).float()
        w2 = w.clone()
        w2[3] += 1.0
        w2[4] += 1e-9
        save_file({key: w2}, str(ck_edit / "part.safetensors"))
        wp = wsp.diff_checkpoints(base, ck_edit, atol=1e-6)
        self.assertEqual(wp.sparse_deltas[key].indices.tolist(), [3])

    def test_stamp_detects_different_base_revision(self):
        p = wsp.save_patch(self.tmp / "p.safetensors", self._col_patch())
        wsp.stamp_patch(p, self.base, out_path=self.tmp / "stamped.safetensors")
        self.assertTrue(wsp.verify_patch(self.tmp / "stamped.safetensors", self.base)["ok"])
        other = _toy.write_base_dir(_toy.ToyLM(seed=99), self.tmp / "other")  # same shapes, other weights
        rep = wsp.verify_patch(self.tmp / "stamped.safetensors", other)
        self.assertFalse(rep["ok"])
        self.assertIn("SHA-256 mismatch", " ".join(rep["errors"]))
        self.assertTrue(wsp.verify_patch(p, other)["ok"])  # unstamped patch cannot tell


class TestHFReferences(TempDirCase):
    def test_parse(self):
        R = "wspbase/qwen3.5-0.8b-toolcall-fix"
        cases = {
            f"https://huggingface.co/{R}": (R, "patch.safetensors"),
            f"https://huggingface.co/{R}/": (R, "patch.safetensors"),
            f"https://huggingface.co/{R}/blob/main/patch.safetensors": (R, "patch.safetensors"),
            f"https://huggingface.co/{R}/resolve/v1.0/sub/p.safetensors?download=true": (R, "sub/p.safetensors"),
            f"http://huggingface.co/{R}/tree/main": (R, "patch.safetensors"),
            f"hf://{R}": (R, "patch.safetensors"),
            f"hf://{R}/other.safetensors": (R, "other.safetensors"),
            R: (R, "patch.safetensors"),
            f"{R}/x/y.safetensors": (R, "x/y.safetensors"),
        }
        for ref, want in cases.items():
            self.assertEqual(parse_hf_reference(ref), want, ref)
        self.assertIsNone(parse_hf_reference("./local/patch.safetensors"))
        self.assertIsNone(parse_hf_reference("C:\\x\\patch.safetensors"))
        self.assertIsNone(parse_hf_reference("just_a_name.safetensors"))
        with self.assertRaises(ValueError):
            parse_hf_reference("https://huggingface.co/onlyorg")
        with self.assertRaises(ValueError):
            parse_hf_reference("hf://onlyorg")

    def test_local_existing_path_and_dir(self):
        d = self.tmp / "org"
        (d / "repo").mkdir(parents=True)
        p = wsp.save_patch(d / "repo" / "patch.safetensors", {"w": torch.ones(2)})
        cwd = os.getcwd()
        try:
            os.chdir(self.tmp)
            self.assertIsNone(parse_hf_reference("org/repo"))  # exists locally -> local path wins
        finally:
            os.chdir(cwd)
        self.assertEqual(resolve_patch_path(d / "repo"), str(p))
        self.assertIn("w", wsp.load_patch(d / "repo").deltas)


if __name__ == "__main__":
    unittest.main()
