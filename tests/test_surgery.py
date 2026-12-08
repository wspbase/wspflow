import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))

import wspflow as wsp  # noqa: E402


def mlp_out(Wg, Wu, Wd, x, act=F.silu):
    return (act(x @ Wg.T) * (x @ Wu.T)) @ Wd.T


class TestPrimitives(unittest.TestCase):
    def test_scale_rows_cols_rank1_project(self):
        torch.manual_seed(0)
        W = torch.randn(6, 9)
        self.assertTrue(torch.equal(wsp.scale_columns(W, [2, 4], 0.0)[:, [2, 4]], torch.zeros(6, 2)))
        self.assertTrue(torch.equal(wsp.scale_rows(W, [1], 2.0)[1], 2 * W[1]))
        u, v = torch.randn(6), torch.randn(9)
        self.assertTrue(torch.allclose(wsp.rank1_update(W, u, v, 0.5) - W, 0.5 * torch.outer(u, v), atol=1e-6))
        d = torch.randn(6)
        self.assertLess(float(((d / d.norm()) @ wsp.project_out_direction(W, d)).norm()), 1e-5)
        for bad in (lambda: wsp.scale_columns(torch.ones(3), [0], 1.0), lambda: wsp.rank1_update(W, v, u),
                    lambda: wsp.project_out_direction(W, torch.zeros(6)), lambda: wsp.project_out_direction(W, torch.ones(9))):
            with self.assertRaises(ValueError):
                bad()

    def test_validate_edit_guardrails(self):
        W = torch.randn(8, 8)
        info = wsp.validate_edit(W, wsp.scale_columns(W, [1], 0.5), name="model.layers.1.mlp.down_proj.weight")
        self.assertEqual(info["changed_elems_fp32"], 8)
        for bad in (("model.layers.1.mlp.down_proj.weight", W * 0.9), ("model.embed_tokens.weight", W + 1),
                    ("lm_head.weight", W + 1), ("model.language_model.norm.weight", W + 1),
                    ("x", torch.full((8, 8), float("nan"))), ("x", torch.ones(2, 2))):
            with self.assertRaises(ValueError):
                wsp.validate_edit(W, bad[1], name=bad[0])
        wsp.validate_edit(W, W * 0.9, name="x", allow_global_scale=True)


class TestOrthogonalize(unittest.TestCase):
    def test_removes_protected_span_only(self):
        torch.manual_seed(1)
        v = torch.randn(32)
        P = torch.randn(3, 32)
        P = torch.cat([P, P[:1] * 2 + P[1:2], torch.zeros(1, 32)])  # dependent + zero rows
        out = wsp.orthogonalize_direction(v, P)
        self.assertLess(float((P @ out).abs().max()), 1e-5)
        # v - out lies in span(P): least-squares residual ~ 0
        coef = torch.linalg.lstsq(P[:3].T.double(), (v - out).double()[:, None]).solution
        self.assertLess(float((P[:3].T.double() @ coef - (v - out).double()[:, None]).norm()), 1e-5)
        # idempotent and accepts [d, k] layout and a single vector
        self.assertTrue(torch.allclose(wsp.orthogonalize_direction(out, P), out, atol=1e-6))
        self.assertTrue(torch.allclose(wsp.orthogonalize_direction(v, P[:3].T), out, atol=1e-5))
        e0 = torch.zeros(32)
        e0[0] = 1
        self.assertAlmostEqual(float(wsp.orthogonalize_direction(v, e0)[0]), 0.0, places=6)
        self.assertEqual(wsp.orthonormal_basis(P).shape[1], 3)


class TestNeuronCompilers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.d, self.dff = 24, 50
        self.Wg, self.Wu = torch.randn(self.dff, self.d) * 0.1, torch.randn(self.dff, self.d) * 0.1
        self.Wd = torch.randn(self.d, self.dff) * 0.1
        self.anchor = torch.randn(self.d) + 2.0
        self.read = torch.randn(self.d)
        self.write = torch.randn(self.d)
        self.j = 13

    def _inputs_on_anchor(self, n=200):
        """Inputs with c(x) = <x, a>/||a||^2 == 1 exactly."""
        X = torch.randn(n, self.d).double() * 2
        a = self.anchor.double()
        X = X - (X @ a)[:, None] / (a @ a) * a + a
        return X.float()

    def test_onesided_formula_and_onesidedness(self):
        gamma, offset, scale = 6.0, -0.3, 2.5
        P = torch.randn(2, self.d)
        Wg, Wu, Wd = wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.j, self.read, self.write,
                                                        anchor=self.anchor, gamma=gamma, offset=offset, scale=scale, protect_dirs=P)
        others = [k for k in range(self.dff) if k != self.j]
        self.assertTrue(torch.equal(Wg[others], self.Wg[others]) and torch.equal(Wu[others], self.Wu[others]))
        self.assertTrue(torch.equal(Wd[:, others], self.Wd[:, others]))
        X = self._inputs_on_anchor()
        a = self.anchor.double()
        r = self.read.double() - (self.read.double() @ a) / (a @ a) * a
        z = X.double() @ r
        w = wsp.orthogonalize_direction(self.write, P).double()
        old_j = (F.silu(X @ self.Wg[self.j]) * (X @ self.Wu[self.j]))[:, None].double() * self.Wd[:, self.j].double()
        expect = (scale / gamma) * F.silu(gamma * (z + offset))[:, None] * w - old_j
        got = (mlp_out(Wg, Wu, Wd, X) - mlp_out(self.Wg, self.Wu, self.Wd, X)).double()
        self.assertLess(float((got - expect).abs().max()), 1e-4)
        self.assertLess(float((P.double() @ Wd[:, self.j].double()).abs().max()), 1e-6)
        coeff = ((got + old_j) @ w) / (w @ w)  # signed amount the new neuron writes along w
        self.assertGreaterEqual(float(coeff.min()), -0.2785 * scale / gamma - 1e-4)  # one-sided
        self.assertGreater(float(coeff.max()), 0.5)
        # large gamma -> ReLU
        Wg2, Wu2, Wd2 = wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.j, self.read, self.write,
                                                           anchor=self.anchor, gamma=200.0, offset=offset)
        c2 = (((mlp_out(Wg2, Wu2, Wd2, X) - mlp_out(self.Wg, self.Wu, self.Wd, X)).double() + old_j) @ self.write.double()) / (self.write.double() @ self.write.double())
        self.assertLess(float((c2 - torch.relu(z + offset)).abs().max()), 1e-2)

    def test_twosided_is_exactly_linear_on_anchor(self):
        gamma, offset, scale = 4.0, 0.7, -1.5
        Wg, Wu, Wd = wsp.compile_twosided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.j, self.read, self.write,
                                                        anchor=self.anchor, gamma=gamma, offset=offset, scale=scale)
        X = self._inputs_on_anchor()
        a = self.anchor.double()
        r = self.read.double() - (self.read.double() @ a) / (a @ a) * a
        expect = scale * ((X.double() @ r) + offset)[:, None] * self.write.double()
        old = lambda act: (act(X @ self.Wg[self.j]) * (X @ self.Wu[self.j]))[:, None].double() * self.Wd[:, self.j].double()
        got = (mlp_out(Wg, Wu, Wd, X) - mlp_out(self.Wg, self.Wu, self.Wd, X)).double() + old(F.silu)
        self.assertLess(float((got - expect).abs().max()), 1e-4)
        # gelu-tanh gated MLP (Gemma style)
        act = lambda t: F.gelu(t, approximate="tanh")
        Wg, Wu, Wd = wsp.compile_twosided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.j, self.read, self.write,
                                                        anchor=self.anchor, gamma=gamma, offset=offset, scale=scale, act_fn=act)
        got = (mlp_out(Wg, Wu, Wd, X, act) - mlp_out(self.Wg, self.Wu, self.Wd, X, act)).double() + old(act)
        self.assertLess(float((got - expect).abs().max()), 1e-4)

    def test_calibration_and_centering(self):
        Xc = torch.randn(300, self.d) * 3
        Wg, _, _ = wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.j, self.read, self.write,
                                                      anchor=self.anchor, gamma=1.0, calib_inputs=Xc)
        r = Wg[self.j].double()
        self.assertAlmostEqual(float((Xc.double() @ r).std()), 1.0, places=4)
        self.assertAlmostEqual(float(r @ self.anchor.double()), 0.0, places=4)

    def test_validation(self):
        kw = dict(anchor=self.anchor)
        with self.assertRaises(ValueError):
            wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, self.dff, self.read, self.write, **kw)
        with self.assertRaises(ValueError):
            wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd.T, 0, self.read, self.write, **kw)
        with self.assertRaises(ValueError):
            wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, 0, torch.ones(3), self.write, **kw)
        with self.assertRaises(ValueError):
            wsp.compile_twosided_swiglu_neuron(self.Wg, self.Wu, self.Wd, 0, self.read, self.write, anchor=torch.zeros(self.d))
        with self.assertRaises(ValueError):
            wsp.compile_onesided_swiglu_neuron(self.Wg, self.Wu, self.Wd, 0, self.read, self.write, gamma=0.0, **kw)


if __name__ == "__main__":
    unittest.main()
