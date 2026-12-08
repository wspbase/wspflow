import math
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import _toy  # noqa: E402

import wspflow as wsp  # noqa: E402

DOWN = "model.layers.1.mlp.down_proj.weight"


def last_logits(model, tok, prompts):
    return torch.stack([model(torch.tensor([tok.encode(p)])).logits[0, -1] for p in prompts])


class TestHooks(unittest.TestCase):
    def setUp(self):
        self.model = _toy.ToyLM(seed=7).eval()
        self.tok = _toy.ToyTokenizer()
        self.prompts = ["abc def", "zzz top", "q"]

    def test_hook_ablate_equals_weight_edit_and_restores(self):
        base = last_logits(self.model, self.tok, self.prompts)
        W = self.model.model.layers[1].mlp.down_proj.weight.detach().clone()
        with wsp.hook_ablate_neurons(self.model, 1, [3, 17], alpha=0.25):
            hooked = last_logits(self.model, self.tok, self.prompts)
        edited = wsp.WeightPatch(deltas={DOWN: wsp.scale_columns(W, [3, 17], 0.25) - W})
        with wsp.patched(self.model, edited):
            weight_edit = last_logits(self.model, self.tok, self.prompts)
        self.assertTrue(torch.allclose(hooked, weight_edit, atol=1e-5))
        self.assertFalse(torch.allclose(hooked, base, atol=1e-5))
        self.assertTrue(torch.equal(last_logits(self.model, self.tok, self.prompts), base))
        self.assertTrue(torch.equal(self.model.model.layers[1].mlp.down_proj.weight, W))

    def test_hook_ablate_single_position(self):
        ids = torch.tensor([self.tok.encode("abcdef")])
        base = self.model(ids).logits[0]
        with wsp.hook_ablate_neurons(self.model, 2, list(range(_toy.DFF)), alpha=0.0, token_pos=-1):
            out = self.model(ids).logits[0]
        self.assertTrue(torch.equal(out[:-1], base[:-1]))  # last layer MLP: earlier positions untouched
        self.assertFalse(torch.allclose(out[-1], base[-1]))

    def test_hook_mean_ablate(self):
        mixer = "model.layers.1.self_attn"
        ids = torch.tensor([self.tok.encode("hello there")])
        seen = {}
        mean_vec = torch.randn(_toy.D)
        with wsp.hook_mean_ablate(self.model, mixer, mean_vec, token_pos=-1):
            # registered after the ablation hook -> observes the replaced output
            h = self.model.get_submodule(mixer).register_forward_hook(lambda m, i, o: seen.__setitem__("o", o[0].clone()))
            self.model(ids)
            h.remove()
        self.assertTrue(torch.allclose(seen["o"][0, -1], mean_vec))
        base = self.model(ids).logits
        with wsp.hook_mean_ablate(self.model, self.model.model.layers[0].linear_attn, torch.zeros(_toy.D), token_pos=None):
            self.assertFalse(torch.allclose(self.model(ids).logits, base))
        self.assertTrue(torch.equal(self.model(ids).logits, base))


class TestGuardPPL(unittest.TestCase):
    def test_matches_full_logits_and_chunk_invariant(self):
        model, tok = _toy.ToyLM(seed=8).eval(), _toy.ToyTokenizer()
        items = [{"id": "a", "prompt": "Solve 1+1.", "reference": "It is two."},
                 {"id": "b", "prompt": "Say hi", "completion": "hi there friend"},
                 ("tuple prompt", "tuple ref")]
        res = wsp.evaluate_guard_ppl(model, tok, items, chunk=3)
        res2 = wsp.evaluate_guard_ppl(model, tok, items, chunk=1000)
        self.assertAlmostEqual(res["token_nll"], res2["token_nll"], places=5)
        tot_nll, tot_tok = 0.0, 0
        for it in items:
            p, r = (it["prompt"], it.get("reference", it.get("completion"))) if isinstance(it, dict) else it
            pi, ci = tok.encode(p), tok.encode(r + tok.eos_token)
            ids = torch.tensor([pi + ci])
            lp = torch.log_softmax(model(ids).logits[0].float(), -1)
            tot_nll += float(-lp[len(pi) - 1:-1].gather(-1, torch.tensor(ci)[:, None]).sum())
            tot_tok += len(ci)
        self.assertEqual(res["total_tokens"], tot_tok)
        self.assertAlmostEqual(res["token_nll"], tot_nll / tot_tok, places=4)
        self.assertAlmostEqual(res["ppl"], math.exp(tot_nll / tot_tok), places=3)

    def test_plain_text_items(self):
        model, tok = _toy.ToyLM(seed=8).eval(), _toy.ToyTokenizer()
        res = wsp.evaluate_guard_ppl(model, tok, [{"text": "abcdef"}])
        self.assertEqual(res["total_tokens"], 5)
        with self.assertRaises(ValueError):
            wsp.evaluate_guard_ppl(model, tok, [{"foo": 1}])


class TestBootstrap(unittest.TestCase):
    def test_identical_and_shift(self):
        rng = np.random.default_rng(0)
        o = rng.normal(size=200)
        g = np.repeat(np.arange(50), 4)
        same = wsp.paired_group_bootstrap(o, o, g, n_boot=300)
        self.assertEqual(same["mean_diff"], 0.0)
        self.assertEqual(same["se"], 0.0)
        shifted = wsp.paired_group_bootstrap(o, o + 0.5, g, n_boot=500)
        self.assertAlmostEqual(shifted["mean_diff"], 0.5, places=9)
        self.assertEqual(shifted["n_groups"], 50)
        noisy = wsp.paired_group_bootstrap(o, o + 0.3 + rng.normal(scale=0.5, size=200), g, n_boot=1000)
        lo, hi = noisy["ci95"]
        self.assertTrue(lo < noisy["mean_diff"] < hi)
        self.assertGreater(noisy["z_score"], 2)
        self.assertLess(noisy["p_value"], 0.05)

    def test_group_clustering_widens_se(self):
        rng = np.random.default_rng(1)
        gdiff = rng.normal(size=20)
        g = np.repeat(np.arange(20), 10)
        o = np.zeros(200)
        e = np.repeat(gdiff, 10) + rng.normal(scale=0.01, size=200)  # perfectly correlated within group
        clustered = wsp.paired_group_bootstrap(o, e, g, n_boot=1000)
        naive = wsp.paired_group_bootstrap(o, e, np.arange(200), n_boot=1000)
        self.assertGreater(clustered["se"], 2.5 * naive["se"])

    def test_metric_with_indices_and_skips(self):
        y = np.array([0, 1] * 10)
        o = y + np.random.default_rng(2).normal(scale=2, size=20)
        e = y + np.random.default_rng(3).normal(scale=0.1, size=20)

        def acc(s, idx):
            if len(set(y[idx])) < 2:
                raise ValueError("one class")
            return float(((s > 0.5) == y[idx]).mean())

        res = wsp.paired_group_bootstrap(o, e, np.arange(20) // 10, acc, n_boot=200)  # 2 groups -> some one-group draws
        self.assertGreater(res["mean_diff"], 0)
        self.assertEqual(res["n_boot"] + res["n_skipped"], 200)
        with self.assertRaises(ValueError):
            wsp.paired_group_bootstrap([1, 2], [1], [0, 1])


class TestSweep(unittest.TestCase):
    def test_pareto(self):
        rows = [{"a": 1, "b": 1}, {"a": 2, "b": 2}, {"a": 3, "b": 1}, {"a": 0, "b": 5}]
        self.assertEqual(wsp.pareto_front(rows, {"a": "max", "b": "min"}), [2])  # (3,1) dominates all
        self.assertEqual(wsp.pareto_front(rows, {"a": "max", "b": "max"}), [1, 2, 3])
        with self.assertRaises(ValueError):
            wsp.pareto_front(rows, {"a": "up"})

    def test_sweep_alpha_restores_and_selects(self):
        model, tok = _toy.ToyLM(seed=9).to(torch.bfloat16).eval(), _toy.ToyTokenizer()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        d = torch.zeros(_toy.D, _toy.DFF)
        d[:, 2] = 0.5
        wp = wsp.WeightPatch(deltas={DOWN: d})
        target = lambda m: float(m.model.layers[1].mlp.down_proj.weight[:, 2].float().sum())
        cost = lambda m: abs(target(m) - float(before[DOWN][:, 2].float().sum())) ** 2
        res = wsp.sweep_alpha(model, wp, {"target": target, "cost": cost}, alphas=[1e-6, 0.5, 1.0, 2.0],
                              objectives={"target": "max", "cost": "min"}, constraints={"cost": ("<=", 70.0)}, select="target")
        self.assertEqual([r["alpha"] for r in res["rows"]], [0.0, 1e-6, 0.5, 1.0, 2.0])
        self.assertEqual(res["rows"][1]["effective_changed"], 0)  # rounds away in bf16
        self.assertEqual(res["rows"][3]["effective_changed"], _toy.D)
        self.assertEqual(res["best"]["alpha"], 1.0)  # alpha=2 violates the cost constraint (4*16^... > 70)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)


if __name__ == "__main__":
    unittest.main()
