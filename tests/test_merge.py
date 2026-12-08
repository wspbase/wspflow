import json
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(__file__))
import _toy  # noqa: E402

import wspflow as wsp  # noqa: E402

DOWN = "model.layers.2.mlp.down_proj.weight"
GATE = "model.layers.2.mlp.gate_proj.weight"


def col_patch(j, shape=(16, 40), seed=0, name=DOWN, desc=""):
    torch.manual_seed(seed)
    d = torch.zeros(shape)
    d[:, j] = torch.randn(shape[0])
    return wsp.WeightPatch(deltas={}, sparse_deltas={name: wsp.encode_delta(d, "sparse")}, description=desc)


class TestConflictsAndMerge(unittest.TestCase):
    def test_disjoint_sparse_fast_path(self):
        a, b = col_patch(614 % 40, seed=1), col_patch(769 % 40, seed=2)
        # write directions overlap functionally but no parameter is shared
        conf = wsp.inspect_conflicts(a, b)
        row = conf["conflicts"][0]
        self.assertTrue(conf["parameter_disjoint"])
        self.assertEqual(row["support_overlap"], 0)
        self.assertEqual(row["severity"], "none")
        self.assertEqual(row["sparse_index_overlap"], [])
        blk = conf["neuron_overlap"]["model.layers.2.mlp"]
        self.assertEqual((blk["a"], blk["b"], blk["shared"]), ([614 % 40], [769 % 40], []))
        for mode in ("orthogonal", "sum"):
            m = wsp.merge_patches(a, b, mode=mode, alpha_b=0.5)
            self.assertIn(DOWN, m.sparse_deltas)
            self.assertEqual(json.loads(m.metadata["merge_sparse_fast_path"]), [DOWN])
            self.assertTrue(torch.equal(m.get_dense_delta(DOWN), a.get_dense_delta(DOWN) + 0.5 * b.get_dense_delta(DOWN)))
        forced = wsp.merge_patches(a, b, sparse_fast_path=False)
        self.assertIn(DOWN, forced.deltas)  # dense projection path when the fast path is disabled

    def test_overlapping_orthogonal_protects_a(self):
        u_a = torch.zeros(32)
        u_a[0] = 1.0
        u_p = torch.zeros(32)
        u_p[1] = 1.0
        va, vb = torch.randn(64), torch.randn(64)
        da = torch.outer(u_a, va)
        db = torch.outer(u_a, -0.8 * va) + torch.outer(u_p, vb)
        pa, pb = wsp.WeightPatch(deltas={"w": da}), wsp.WeightPatch(deltas={"w": db})
        conf = wsp.inspect_conflicts(pa, pb)
        self.assertGreater(conf["max_subspace_overlap"], 0.3)
        self.assertIn(conf["conflicts"][0]["severity"], ("high", "medium"))
        m = wsp.merge_patches(pa, pb).get_dense_delta("w")
        self.assertTrue(torch.allclose(u_a @ m, u_a @ da, atol=1e-5))
        self.assertTrue(torch.allclose(u_p @ m, u_p @ db, atol=1e-5))
        self.assertTrue(torch.allclose(wsp.merge_patches(pa, pb, mode="sum").get_dense_delta("w"), da + db))
        with self.assertRaises(ValueError):
            wsp.merge_patches(pa, pb, mode="avg")

    def test_rows_vs_cols_overlap_and_sum_sparse(self):
        r = torch.zeros(16, 40)
        r[3] = 1.0
        c = torch.zeros(16, 40)
        c[:, 5] = 1.0
        pr = wsp.WeightPatch.from_deltas({DOWN: wsp.encode_delta(r, "sparse")})
        pc = wsp.WeightPatch.from_deltas({DOWN: wsp.encode_delta(c, "sparse")})
        row = wsp.inspect_conflicts(pr, pc)["conflicts"][0]
        self.assertEqual(row["support_overlap"], 1)  # only cell (3, 5)
        self.assertIsNone(row["sparse_index_overlap"])
        a, b = col_patch(4, seed=3), col_patch(4, seed=4)
        conf = wsp.inspect_conflicts(a, b)["conflicts"][0]
        self.assertEqual(conf["sparse_index_overlap"], [4])
        self.assertEqual(conf["support_overlap"], 16)
        s = wsp.merge_patches(a, b, mode="sum")
        self.assertIn(DOWN, s.sparse_deltas)
        self.assertTrue(torch.allclose(s.get_dense_delta(DOWN), a.get_dense_delta(DOWN) + b.get_dense_delta(DOWN)))

    def test_prefix_insensitive_and_neuron_sets(self):
        a = col_patch(1, name="model.language_model.layers.2.mlp.down_proj.weight")
        g = torch.zeros(40, 16)
        g[1] = 1.0
        b = wsp.WeightPatch(deltas={GATE: g})
        b.set(DOWN, col_patch(1, seed=9).get(DOWN))
        conf = wsp.inspect_conflicts(a, b)
        self.assertEqual(conf["shared_tensors"], 1)
        self.assertEqual(conf["neuron_overlap"]["model.layers.2.mlp"]["shared"], [1])
        m = wsp.merge_patches(a, b)
        self.assertEqual(len(m.all_tensor_names()), 2)
        self.assertIn(GATE, m.deltas)  # one-sided tensor keeps its storage kind (dense)

    def test_stack_patches(self):
        ps = [col_patch(j, seed=j) for j in (1, 2, 3)]
        s = wsp.stack_patches(ps, alphas=[1.0, 2.0, -1.0])
        expect = ps[0].get_dense_delta(DOWN) + 2 * ps[1].get_dense_delta(DOWN) - ps[2].get_dense_delta(DOWN)
        self.assertTrue(torch.allclose(s.get_dense_delta(DOWN), expect))
        self.assertIn(DOWN, s.sparse_deltas)
        self.assertEqual(s.metadata["stack_size"], "3")
        with self.assertRaises(ValueError):
            wsp.stack_patches(ps[:1])
        with self.assertRaises(ValueError):
            wsp.stack_patches(ps, alphas=[1.0])
        # orthogonal priority: later overlapping patch cannot overwrite earlier one's output direction
        u = torch.zeros(16)
        u[0] = 1
        p1 = wsp.WeightPatch(deltas={"w": torch.outer(u, torch.ones(8))})
        p2 = wsp.WeightPatch(deltas={"w": torch.outer(u, -torch.ones(8))})
        self.assertTrue(torch.allclose(wsp.stack_patches([p1, p2, p2]).get_dense_delta("w"), p1.get_dense_delta("w")))


class TestBisect(unittest.TestCase):
    def test_finds_first_bad_patch_and_restores(self):
        model = _toy.ToyLM(seed=11).to(torch.bfloat16)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        patches = [col_patch(j, seed=j, desc=f"p{j}") for j in range(7)]
        bad = torch.zeros(16, 40)
        bad[:, 20] = 100.0
        patches[4] = wsp.WeightPatch(deltas={DOWN: bad}, description="breaker")
        score = lambda m: -float(m.model.layers[2].mlp.down_proj.weight.float().abs().max())
        res = wsp.bisect_patches(model, patches, score, min_score=-50.0)
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["first_bad_index"], 4)
        self.assertEqual(res["first_bad_description"], "breaker")
        self.assertLessEqual(res["n_evals"], 2 + 3)  # endpoints + ceil(log2 7)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)
        self.assertEqual(wsp.bisect_patches(model, patches[:4], score, -50.0)["status"], "no_regression")
        self.assertEqual(wsp.bisect_patches(model, patches, score, 0.0)["status"], "baseline_fails")


if __name__ == "__main__":
    unittest.main()
