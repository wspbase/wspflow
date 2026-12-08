import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import _toy  # noqa: E402

import wspflow as wsp  # noqa: E402

try:
    import transformers  # noqa: F401
    HAS_TF = True
except Exception:  # pragma: no cover
    HAS_TF = False


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class TestLocateAndCapture(unittest.TestCase):
    def setUp(self):
        self.model = _toy.ToyLM(seed=1).eval()
        self.tok = _toy.ToyTokenizer()
        self.prompts = ["hello world", "tool please?", "x" * 30]

    def test_locate(self):
        self.assertIs(wsp.locate_backbone(self.model), self.model.model)
        L = wsp.locate_layers(self.model)
        self.assertEqual([l.kind for l in L], ["linear_attention", "full_attention", "linear_attention"])
        params = dict(self.model.named_parameters())
        for l in L:
            self.assertIn(l.param_name("mlp.down_proj.weight"), params)
            self.assertIs(l.mlp_norm, l.module.post_attention_layernorm)
        with self.assertRaises(RuntimeError):
            wsp.locate_backbone(torch.nn.Linear(2, 2))

    def test_capture_consistency_and_no_vocab_head(self):
        head = self.model.lm_head
        self.model.lm_head = None  # backbone-only: any head call would crash
        try:
            cap = wsp.capture_decision_activations(self.model, self.tok, self.prompts, capture_mlp_out=True, capture_attn_out=True,
                                                   capture_resid_mid=True, capture_mlp_x=True)
        finally:
            self.model.lm_head = head
        N, L = len(self.prompts), _toy.LAYERS
        self.assertEqual(tuple(cap["mlp_in"].shape), (N, L, _toy.DFF))
        self.assertEqual(tuple(cap["resid"].shape), (N, L, _toy.D))
        for l, layer in enumerate(self.model.model.layers):
            # resid = resid_mid + mlp_out; mlp_out = down(mlp_in); mlp_in = silu(gate x) * up x; mlp_x = norm(resid_mid)
            self.assertTrue(torch.allclose(cap["resid"][:, l], cap["resid_mid"][:, l] + cap["mlp_out"][:, l], atol=1e-5))
            self.assertTrue(torch.allclose(cap["mlp_out"][:, l], cap["mlp_in"][:, l] @ layer.mlp.down_proj.weight.T, atol=1e-5))
            x = cap["mlp_x"][:, l]
            self.assertTrue(torch.allclose(cap["mlp_in"][:, l], F.silu(x @ layer.mlp.gate_proj.weight.T) * (x @ layer.mlp.up_proj.weight.T), atol=1e-5))
            self.assertTrue(torch.allclose(x, layer.post_attention_layernorm(cap["resid_mid"][:, l]), atol=1e-5))
        for i, p in enumerate(self.prompts):
            ids = torch.tensor([self.tok.encode(p)])
            self.assertTrue(torch.allclose(self.model(ids).logits[0, -1], self.model.lm_head(cap["final"][i]), atol=1e-5))

    def test_truncation_and_layer_selection(self):
        cap = wsp.capture_decision_activations(self.model, self.tok, ["abcdefghij", [1, 2, 3]], layers=[-1], max_tokens=4)
        self.assertEqual(cap["layers"], [2])
        self.assertEqual(cap["truncated"], [True, False])
        self.assertEqual(cap["n_tokens"], [4, 3])
        ref = wsp.capture_decision_activations(self.model, self.tok, ["ghij"], layers=[2])
        self.assertTrue(torch.allclose(cap["mlp_in"][0], ref["mlp_in"][0]))
        # hooks are removed afterwards
        for m in self.model.modules():
            self.assertFalse(m._forward_hooks or m._forward_pre_hooks)

    @unittest.skipUnless(HAS_TF, "transformers not installed")
    def test_real_hf_architectures(self):
        import transformers as T

        specs = {
            "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
            "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {}),
            "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 8}),
            "mistral": ("MistralConfig", "MistralForCausalLM", {}),
            "gemma": ("GemmaConfig", "GemmaForCausalLM", {"head_dim": 8}),
            "gemma2": ("Gemma2Config", "Gemma2ForCausalLM", {"head_dim": 8, "final_logit_softcapping": None}),
            "qwen3_5": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM",
                        {"head_dim": 8, "layer_types": ["linear_attention", "full_attention"], "linear_num_value_heads": 2,
                         "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 8}),
        }
        for name, (c, m, extra) in specs.items():
            if not hasattr(T, c):
                continue
            with self.subTest(arch=name):
                torch.manual_seed(0)
                cfg = getattr(T, c)(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                    num_attention_heads=4, num_key_value_heads=2, **extra)
                model = getattr(T, m)(cfg).eval()
                L = wsp.locate_layers(model)
                if name == "qwen3_5":
                    self.assertEqual([l.kind for l in L], ["linear_attention", "full_attention"])
                ids = [3, 9, 4, 17, 22, 5]
                cap = wsp.capture_decision_activations(model, None, [ids], capture_mlp_out=True, capture_mlp_x=True, capture_resid_mid=True)
                for l, info in enumerate(L):
                    self.assertTrue(torch.allclose(cap["mlp_out"][0, l], info.down_proj(cap["mlp_in"][0, l]), atol=1e-4))
                    self.assertTrue(torch.allclose(cap["mlp_x"][0, l], info.mlp_norm(cap["resid_mid"][0, l][None])[0], atol=1e-4))
                with torch.no_grad():
                    logits = model(torch.tensor([ids])).logits[0, -1]
                self.assertTrue(torch.allclose(model.get_output_embeddings()(cap["final"][0]), logits, atol=1e-4))


class TestIdleAndDirections(unittest.TestCase):
    def test_find_idle_neurons(self):
        torch.manual_seed(0)
        A = torch.randn(100, 30)
        A[:, 7] *= 1e-3          # idle
        A[:, 12] = 0.0           # dead
        A[:, 20] *= 1e-3
        A[5, 20] = 4.0           # rare-but-strong feature neuron: NOT idle under rank_by="max"
        res = wsp.find_idle_neurons(A, top_k=3)
        self.assertEqual([r["neuron"] for r in res[:2]], [12, 7])
        self.assertNotIn(20, [r["neuron"] for r in res])
        self.assertIn(20, [r["neuron"] for r in wsp.find_idle_neurons(A, top_k=3, rank_by="rms")])
        Wd = torch.ones(8, 30)
        Wd[:, 3] = 0.0  # neuron 3 fires but writes nothing
        self.assertIn(3, [r["neuron"] for r in wsp.find_idle_neurons(A, top_k=3, w_down=Wd)])
        multi = wsp.find_idle_neurons(torch.stack([A, A], 1), top_k=2, layers=[5, 9])
        self.assertEqual(sorted(multi), [5, 9])
        self.assertAlmostEqual(res[0]["active_frac"], 0.0)

    def test_lda_limits_and_diff_of_means(self):
        torch.manual_seed(0)
        d, n = 6, 20000
        L = torch.randn(d, d) * 0.5 + torch.eye(d)
        Sigma = L @ L.T
        mu = torch.randn(d)
        Xp = torch.randn(n, d) @ L.T + mu
        Xn = torch.randn(n, d) @ L.T
        dm = wsp.diff_of_means_direction(Xp, Xn)
        self.assertAlmostEqual(float(dm.norm()), 1.0, places=5)
        big = wsp.shrinkage_lda_direction(Xp, Xn, lam=1e8)
        self.assertGreater(float(big @ dm), 0.9999)
        fisher = torch.linalg.solve(Sigma, mu)
        fisher = fisher / fisher.norm()
        small = wsp.shrinkage_lda_direction(Xp, Xn, lam=1e-6)
        self.assertGreater(float(small @ fisher), 0.995)
        self.assertGreater(float(wsp.shrinkage_lda_direction(Xp, Xn, lam=0.0) @ fisher), 0.995)

    def test_token_write_direction_protects(self):
        torch.manual_seed(0)
        E = torch.randn(50, 16)
        w = torch.randn(16) * 0.1
        v = wsp.token_write_direction(E, 7, norm_weight=w, protect_ids=[8, 9])
        g = 1 + w
        self.assertGreater(float(E[7] @ (g * v)), 0)
        self.assertLess(float((E[[8, 9]] @ (g * v)).abs().max()), 1e-5)


class TestDLAAndSimulator(unittest.TestCase):
    def setUp(self):
        self.model = _toy.ToyLM(seed=3).eval()
        self.tok = _toy.ToyTokenizer()
        self.prompts = ["first prompt", "second one!", "a third, longer prompt here"]

    def _components(self, ids):
        bb = self.model.model
        x = bb.embed_tokens(torch.tensor([ids]))
        comps = {"embed": x[0, -1].clone()}
        for i, layer in enumerate(bb.layers):
            mixer = getattr(layer, "linear_attn", None) or layer.self_attn
            a = mixer(layer.input_layernorm(x))
            a = a[0] if isinstance(a, tuple) else a
            x = x + a
            m = layer.mlp(layer.post_attention_layernorm(x))
            x = x + m
            comps[f"attn{i}"], comps[f"mlp{i}"] = a[0, -1], m[0, -1]
        return comps

    def test_dla_sum_identity_and_neuron_level(self):
        u_ids = (5, 9)
        lm = self.model.lm_head.weight
        u = lm[u_ids[0]] - lm[u_ids[1]]
        g = 1 + self.model.model.norm.weight
        for p in self.prompts:
            ids = self.tok.encode(p)
            comps = self._components(ids)
            res = wsp.direct_logit_attribution(comps, u, g)
            logits = self.model(torch.tensor([ids])).logits[0, -1]
            self.assertAlmostEqual(float(res["total"]), float(logits[u_ids[0]] - logits[u_ids[1]]), places=4)
            self.assertAlmostEqual(float(sum(res["contributions"].values())), float(res["total"]), places=5)
            cap = wsp.capture_decision_activations(self.model, self.tok, [p], layers=[2])
            nl = wsp.neuron_logit_attribution(cap["mlp_in"][:, 0], self.model.model.layers[2].mlp.down_proj.weight, u, g,
                                              final_rms=res["rms"])
            self.assertAlmostEqual(float(nl.sum()), float(res["contributions"]["mlp2"]), places=4)
        multi = wsp.direct_logit_attribution({k: v[None] for k, v in comps.items()}, torch.stack([u, -u]), g)
        self.assertEqual(tuple(multi["total"].shape), (1, 2))

    def test_simulator_matches_real_forward(self):
        last = self.model.model.layers[-1]
        Wg, Wu, Wd = (getattr(last.mlp, n).weight.detach().clone() for n in ("gate_proj", "up_proj", "down_proj"))
        cap = wsp.capture_decision_activations(self.model, self.tok, self.prompts, layers=[-1], capture_resid_mid=True, capture_mlp_x=True)
        X = cap["mlp_x"][:, 0]
        j = 11
        anchor = X.mean(0)
        read = torch.randn(_toy.D)
        write = -wsp.token_write_direction(self.model.lm_head.weight, 5, norm_weight=self.model.model.norm.weight, protect_ids=[6])
        Wg2, Wu2, Wd2 = wsp.compile_onesided_swiglu_neuron(Wg, Wu, Wd, j, read, write, anchor=anchor, gamma=4.0, scale=3.0, calib_inputs=X)
        E = self.model.lm_head.weight
        sim = wsp.simulate_last_layer_mlp(cap["resid_mid"][:, 0], cap["mlp_in"][:, 0], Wg2, Wu2, Wd2, Wd,
                                          self.model.model.norm.weight, E, mlp_x=X, token_ids=[5, 6])
        self.assertEqual(sim["changed_neurons"], [j])
        logits_o = torch.stack([self.model(torch.tensor([self.tok.encode(p)])).logits[0, -1] for p in self.prompts])
        with wsp.patched(self.model, wsp.WeightPatch(deltas={"model.layers.2.mlp.gate_proj.weight": Wg2 - Wg,
                                                             "model.layers.2.mlp.up_proj.weight": Wu2 - Wu,
                                                             "model.layers.2.mlp.down_proj.weight": Wd2 - Wd})):
            logits_n = torch.stack([self.model(torch.tensor([self.tok.encode(p)])).logits[0, -1] for p in self.prompts])
        lp_o, lp_n = torch.log_softmax(logits_o, -1)[:, [5, 6]], torch.log_softmax(logits_n, -1)[:, [5, 6]]
        self.assertTrue(torch.allclose(sim["logprobs_orig"], lp_o, atol=1e-4))
        self.assertTrue(torch.allclose(sim["logprobs_new"], lp_n, atol=1e-4))
        self.assertTrue(torch.allclose(sim["logits_new"], logits_n[:, [5, 6]], atol=1e-4))
        # chunked log-sum-exp is chunk-size invariant
        sim2 = wsp.simulate_last_layer_mlp(cap["resid_mid"][:, 0], cap["mlp_in"][:, 0], Wg2, Wu2, Wd2, Wd,
                                           self.model.model.norm.weight, E, mlp_x=X, token_ids=[5, 6], vocab_chunk=7)
        self.assertTrue(torch.allclose(sim["logprobs_new"], sim2["logprobs_new"], atol=1e-5))
        # mlp_x derived from resid_in + mlp_norm_weight; rows-only output path
        sim3 = wsp.simulate_last_layer_mlp(cap["resid_mid"][:, 0], cap["mlp_in"][:, 0], Wg2, Wu2, Wd2, Wd,
                                           self.model.model.norm.weight, E[[5, 6]],
                                           mlp_norm_weight=last.post_attention_layernorm.weight)
        self.assertTrue(torch.allclose(sim3["logits_new"], logits_n[:, [5, 6]], atol=1e-4))

    def test_simulator_gate_only_edit_detection(self):
        last = self.model.model.layers[-1]
        Wg, Wu, Wd = (getattr(last.mlp, n).weight.detach().clone() for n in ("gate_proj", "up_proj", "down_proj"))
        cap = wsp.capture_decision_activations(self.model, self.tok, self.prompts, layers=[-1], capture_resid_mid=True, capture_mlp_x=True)
        Wg2 = Wg.clone()
        Wg2[4] *= -3.0
        args = (cap["resid_mid"][:, 0], cap["mlp_in"][:, 0], Wg2, Wu, Wd, Wd, self.model.model.norm.weight, self.model.lm_head.weight)
        self.assertEqual(wsp.simulate_last_layer_mlp(*args, mlp_x=cap["mlp_x"][:, 0])["changed_neurons"], [])
        a = wsp.simulate_last_layer_mlp(*args, mlp_x=cap["mlp_x"][:, 0], W_gate_orig=Wg)
        b = wsp.simulate_last_layer_mlp(*args, mlp_x=cap["mlp_x"][:, 0], neurons=[4])
        self.assertEqual(a["changed_neurons"], [4])
        self.assertTrue(torch.allclose(a["logits_new"], b["logits_new"]))
        with self.assertRaises(ValueError):
            wsp.simulate_last_layer_mlp(*args)


if __name__ == "__main__":
    unittest.main()
