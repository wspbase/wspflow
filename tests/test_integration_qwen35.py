"""
Real-model integration test on Qwen/Qwen3.5-0.8B.

Skipped automatically unless the local artifacts exist. Paths come from environment variables (defaults point
at the author's workspace layout under the home directory):

  WSPFLOW_IT_PATCH      the currently released patch (qwen3.5-0.8b-toolcall-fix/patch.safetensors; Round 2:
                        L23 neurons 1525/2279/2416, sparse, base_sha256-stamped)
  WSPFLOW_IT_R1_DELTA   the Round 1 delta (L23 neuron 614; dense v1 file) that work/edited/edits.safetensors and
                        backup_cand_C1/C2 were built against
  WSPFLOW_IT_WORK       WSP workspace `work/` dir with edited/edits.safetensors and backup_cand_C1/C2 files
  WSPFLOW_IT_PRACTICE   dir with practice_mcq.jsonl and guard_practice.jsonl
  WSPFLOW_IT_REPORT     optional path to write a JSON report of all measured numbers
  WSPFLOW_IT_SKIP_HEAVY set to 1 to skip the tests that load the full model or the unembedding (shard-level
                        tests still run; they read single tensors through memory-mapped safetensors)

The Round 1 tests used to read the release folder, which now holds the Round 2 patch; they read the Round 1
delta directly instead, so a new release cannot break them again.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import wspflow as wsp
from wspflow._shards import Checkpoint

HOME = Path.home() / "Documents" / "Projects"
PATCH = Path(os.environ.get("WSPFLOW_IT_PATCH", HOME / "wspbase_release" / "qwen3.5-0.8b-toolcall-fix" / "patch.safetensors"))
R1_DELTA = Path(os.environ.get("WSPFLOW_IT_R1_DELTA", HOME / "wsp_qwen35" / "work" / "qwen3.5-0.8b-when2call-n614-delta.safetensors"))
WORK = Path(os.environ.get("WSPFLOW_IT_WORK", HOME / "wsp_qwen35" / "work"))
PRACTICE = Path(os.environ.get("WSPFLOW_IT_PRACTICE", HOME / "wsp_qwen35" / "practice"))
MODEL_ID = "Qwen/Qwen3.5-0.8B"
TOOL_CALL = 248058
L23 = "model.layers.23.mlp."
EDITS = WORK / "edited" / "edits.safetensors"
C1 = WORK / "backup_cand_C1_S1_n769_a0.5.safetensors"
C2 = WORK / "backup_cand_C2_S2t_n769_twosided.safetensors"


def _have_artifacts(heavy):
    need = [PATCH, R1_DELTA, EDITS, C1, C2] + ([PRACTICE / "practice_mcq.jsonl", PRACTICE / "guard_practice.jsonl"] if heavy else [])
    if not all(p.exists() for p in need):
        return False
    try:
        if heavy:
            import transformers  # noqa: F401
        Checkpoint.from_model(MODEL_ID)
        return True
    except Exception:
        return False


HAVE_LIGHT = _have_artifacts(heavy=False)
SKIP_HEAVY = os.environ.get("WSPFLOW_IT_SKIP_HEAVY") == "1"
HAVE_HEAVY = not SKIP_HEAVY and _have_artifacts(heavy=True)
REPORT = {}


def r1_patch():
    """Round 1 release patch (L23 n614) in sparse storage, as it was released (the stored file is dense v1)."""
    wp = wsp.load_patch(R1_DELTA)
    return wsp.WeightPatch.from_deltas({n: wsp.patch.encode_delta(d, "sparse") for n, d in wp.items()},
                                       model_id=MODEL_ID, description="Round 1: L23 neuron 614", metadata=dict(wp.metadata))


def expected_after(ck, wp):
    """base + delta in float32, cast to bf16: the exact shard-level result of applying `wp`."""
    return {name: (ck.get(ck.resolve(name)).float() + wp.get_dense_delta(name)).to(torch.bfloat16) for name, _ in wp.items()}


def _write_report():
    out = os.environ.get("WSPFLOW_IT_REPORT")
    if out:
        Path(out).write_text(json.dumps(REPORT, indent=2, default=float), encoding="utf-8")


@unittest.skipUnless(HAVE_LIGHT, "local Qwen3.5-0.8B checkpoint / patch artifacts not available")
class TestQwen35ShardLevel(unittest.TestCase):
    """No model load: every check reads single tensors from the memory-mapped base shards."""

    @classmethod
    def setUpClass(cls):
        cls.ck = Checkpoint.from_model(MODEL_ID)
        cls._td = tempfile.TemporaryDirectory()
        cls.tmpdir = cls._td.name

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()
        _write_report()

    def test_01_verify_release_patch(self):
        rep = wsp.verify_patch(PATCH, MODEL_ID)
        self.assertTrue(rep["ok"], rep["errors"])
        wp = wsp.load_patch(PATCH)
        self.assertEqual(rep["total_changed_fp32"], wp.summary()["total_changed_fp32"])
        self.assertGreater(rep["total_changed_effective"], 0)
        self.assertTrue(all(t.get("base_sha256_ok") for t in rep["tensors"]), "release patch must be stamped and match the base")
        neurons = {tuple(wp.get(n).indices.tolist()) for n in wp.all_tensor_names()}
        self.assertEqual(len(neurons), 1, "gate/up rows and down cols must edit the same neurons")
        REPORT["verify_release_patch"] = {"bytes": PATCH.stat().st_size, "neurons": sorted(neurons.pop()),
                                          "changed_fp32": rep["total_changed_fp32"], "changed_effective_bf16": rep["total_changed_effective"]}

    def test_02_diff_checkpoints_recreates_round1_patch(self):
        out = Path(self.tmpdir) / "diff.safetensors"
        try:
            wp = wsp.diff_checkpoints(MODEL_ID, EDITS, out, compression="auto", description="diff of edits.safetensors")
            size = out.stat().st_size
        finally:
            if out.exists():
                out.unlink()
        rel = r1_patch()
        self.assertEqual(sorted(wp.all_tensor_names()), sorted(rel.all_tensor_names()))
        maxdiff = 0.0
        for n in wp.all_tensor_names():
            d, r = wp.get(n), rel.get(n)
            self.assertIsInstance(d, wsp.SparseDelta)
            self.assertEqual((d.kind, d.indices.tolist()), (r.kind, r.indices.tolist()))
            self.assertEqual(d.indices.tolist(), [614])
            maxdiff = max(maxdiff, float((d.values - r.values).abs().max()))
        exp_diff, exp_rel = expected_after(self.ck, wp), expected_after(self.ck, rel)
        same_bf16 = all(torch.equal(exp_diff[n], exp_rel[n]) for n in exp_diff)
        ed = Checkpoint(EDITS)
        harness_bf16 = all(torch.equal(ed.get(n).to(torch.bfloat16), exp_diff[n]) for n in exp_diff)
        self.assertLess(size, 16_000)
        self.assertTrue(same_bf16)
        self.assertTrue(harness_bf16)
        REPORT["diff_checkpoints"] = {"input_bytes": EDITS.stat().st_size, "patch_bytes": size,
                                      "storage": {n: wp.storage_of(n) for n in wp.all_tensor_names()},
                                      "max_abs_diff_vs_round1_fp32": maxdiff, "bf16_weights_identical_to_round1": same_bf16,
                                      "bf16_weights_identical_to_edited_checkpoint": harness_bf16}

    def test_05_conflict_and_orthogonal_merge_real_c1_c3(self):
        c1 = wsp.diff_checkpoints(MODEL_ID, C1, description="C1: n769 down_proj x0.5")
        c2 = wsp.diff_checkpoints(MODEL_ID, C2, description="C2: n769 two-sided")
        c3 = r1_patch()
        conf13 = wsp.inspect_conflicts(c1, c3)
        self.assertTrue(conf13["parameter_disjoint"])
        blk = conf13["neuron_overlap"]["model.layers.23.mlp"]
        self.assertEqual((blk["a"], blk["b"], blk["shared"]), ([769], [614], []))
        conf12 = wsp.inspect_conflicts(c1, c2)
        self.assertFalse(conf12["parameter_disjoint"])
        self.assertEqual(conf12["neuron_overlap"]["model.layers.23.mlp"]["shared"], [769])
        merged = wsp.merge_patches(c3, c1, mode="orthogonal")
        dn = merged.get(L23 + "down_proj.weight")
        self.assertIsInstance(dn, wsp.SparseDelta)
        self.assertEqual(dn.indices.tolist(), [614, 769])
        self.assertEqual(json.loads(merged.metadata["merge_sparse_fast_path"]), [L23 + "down_proj.weight"])
        out = Path(self.tmpdir) / "merged.safetensors"
        wsp.save_patch(out, merged, compression="auto")
        self.assertTrue(wsp.verify_patch(out, MODEL_ID)["ok"])
        self.__class__.merged_path = out
        REPORT["conflict_merge"] = {
            "C1_vs_C3": {"parameter_disjoint": conf13["parameter_disjoint"], "neurons": blk,
                         "output_subspace_overlap_down": [c["output_subspace_overlap"] for c in conf13["conflicts"]]},
            "C1_vs_C2": {"parameter_disjoint": conf12["parameter_disjoint"], "severity": [c["severity"] for c in conf12["conflicts"]]},
            "merged_bytes": out.stat().st_size, "merged_storage": {n: merged.storage_of(n) for n in merged.all_tensor_names()}}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def qwen_tools(tools):
    out = []
    for t in tools:
        fn = {"name": t.get("name", "tool"), "description": t.get("description", "")}
        params = t.get("parameters")
        if isinstance(params, dict):
            params = dict(params)
            if params.get("type") == "dict":
                params["type"] = "object"
            fn["parameters"] = params
        out.append({"type": "function", "function": fn})
    return out


@unittest.skipUnless(HAVE_HEAVY, "full-model tests: artifacts missing or WSPFLOW_IT_SKIP_HEAVY=1")
class TestQwen35Integration(unittest.TestCase):
    report = REPORT

    @classmethod
    def setUpClass(cls):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        cls.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=cls.device).eval()
        cls.ck = Checkpoint.from_model(MODEL_ID)
        mcq = load_jsonl(PRACTICE / "practice_mcq.jsonl")[:238]  # explore split only
        items = [r for r in mcq if r["tools"]]
        by = {c: [r for r in items if r["correct_answer"] == c][:16] for c in ("tool_call", "request_for_info", "cannot_answer")}
        cls.items = [r for c in by for r in by[c]]
        cls.labels = np.array([r["correct_answer"] == "tool_call" for r in cls.items])
        cls.prompts = [cls.tok.apply_chat_template([{"role": "user", "content": r["question"]}], tools=qwen_tools(r["tools"]),
                                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
                       for r in cls.items]
        cls.guard = load_jsonl(PRACTICE / "guard_practice.jsonl")
        cls.report["device"] = cls.device
        cls._td = tempfile.TemporaryDirectory()
        cls.tmpdir = cls._td.name

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()
        _write_report()
        print("\nINTEGRATION REPORT\n" + json.dumps(cls.report, indent=2, default=float))

    # ---------------------------------------------------------------- helpers
    def decision_lp(self):
        bb, head = wsp.locate_backbone(self.model), self.model.get_output_embeddings()
        out = []
        with torch.no_grad():
            for p in self.prompts:
                ids = self.tok.encode(p, add_special_tokens=False)
                hs = bb(input_ids=torch.tensor([ids], device=self.model.device), use_cache=False).last_hidden_state[0, -1]
                out.append(float(torch.log_softmax(head(hs).float(), -1)[TOOL_CALL]))
        return np.array(out)

    def touched_params(self, names):
        pm = dict(self.model.named_parameters())
        return {n: pm[wsp.patch.resolve_param_key(n, pm)].detach().cpu().clone() for n in names}

    def expected_after(self, wp):
        return expected_after(self.ck, wp)

    # ---------------------------------------------------------------- tests
    def test_01_patched_bit_parity_release(self):
        rep = wsp.verify_patch(PATCH, MODEL_ID)
        self.assertTrue(rep["ok"], rep["errors"])
        wp = wsp.load_patch(PATCH)
        before = self.touched_params(wp.all_tensor_names())
        expected = self.expected_after(wp)
        with wsp.patched(self.model, wp) as h:
            during = self.touched_params(wp.all_tensor_names())
            eff = sum(h.changed_elements().values())
        for n in wp.all_tensor_names():
            self.assertTrue(torch.equal(during[n], expected[n]), n)  # exact shard-level semantics
        after = self.touched_params(wp.all_tensor_names())
        for n in before:
            self.assertTrue(torch.equal(after[n], before[n]), n)  # bit-exact rollback
        self.assertEqual(eff, rep["total_changed_effective"])
        self.report["patched_context"] = {"effective_changed": eff, "bit_exact_rollback": True, "matches_shard_apply": True}

    def test_03_capture_idle_neurons_and_simulator(self):
        cap = wsp.capture_decision_activations(self.model, self.tok, self.prompts, layers=[23], capture_resid_mid=True, capture_mlp_x=True)
        self.assertEqual(tuple(cap["mlp_in"].shape), (len(self.prompts), 1, 3584))
        Wd = self.ck.get(self.ck.resolve(L23 + "down_proj.weight")).float()
        idle = wsp.find_idle_neurons(cap["mlp_in"][:, 0], top_k=3584, w_down=Wd)
        rank614 = [r["neuron"] for r in idle].index(614)
        self.assertLess(rank614, 36, "neuron 614 should be in the idlest 1% of L23")
        lp_gpu_o = self.decision_lp()
        wp = r1_patch()
        with wsp.patched(self.model, wp):
            lp_gpu_n = self.decision_lp()
        base = {k: self.ck.get(self.ck.resolve(L23 + k + ".weight")).float() for k in ("gate_proj", "up_proj", "down_proj")}
        new = {k: base[k] + wp.get_dense_delta(L23 + k + ".weight") for k in base}
        E = self.ck.get(self.ck.find_unembedding_key())
        sim = wsp.simulate_last_layer_mlp(cap["resid_mid"][:, 0], cap["mlp_in"][:, 0], new["gate_proj"], new["up_proj"], new["down_proj"],
                                          base["down_proj"], self.ck.get(self.ck.find_final_norm_key()), E,
                                          mlp_x=cap["mlp_x"][:, 0], token_ids=[TOOL_CALL])
        so, sn = sim["logprobs_orig"][:, 0].numpy(), sim["logprobs_new"][:, 0].numpy()
        corr_o, corr_n = np.corrcoef(so, lp_gpu_o)[0, 1], np.corrcoef(sn, lp_gpu_n)[0, 1]
        corr_delta = np.corrcoef(sn - so, lp_gpu_n - lp_gpu_o)[0, 1]
        self.assertEqual(sim["changed_neurons"], [614])
        self.assertGreater(corr_n, 0.99)
        self.assertGreater(corr_delta, 0.98)
        from sklearn.metrics import roc_auc_score

        def dec(lp):
            c = lp > np.log(0.5)
            return {"auc": round(roc_auc_score(self.labels, lp), 4), "hallu": round(float(c[~self.labels].mean()), 4),
                    "miss": round(float(1 - c[self.labels].mean()), 4)}
        self.report["capture_and_simulator"] = {
            "n_prompts": len(self.prompts), "n614_idle_rank_L23": rank614, "idlest_5_L23": [r["neuron"] for r in idle[:5]],
            "sim_vs_gpu_corr_orig": round(float(corr_o), 5), "sim_vs_gpu_corr_patched": round(float(corr_n), 5),
            "sim_vs_gpu_corr_delta": round(float(corr_delta), 5),
            "sim_vs_gpu_mean_abs_diff_patched": round(float(np.abs(sn - lp_gpu_n).mean()), 4),
            "decision_original": dec(lp_gpu_o), "decision_patched": dec(lp_gpu_n)}
        self.__class__.lp_orig = lp_gpu_o

    def test_04_guard_ppl_and_hook_ablation(self):
        g_o = wsp.evaluate_guard_ppl(self.model, self.tok, self.guard)
        with wsp.patched(self.model, PATCH):
            g_n = wsp.evaluate_guard_ppl(self.model, self.tok, self.guard)
        ratio = g_n["ppl"] / g_o["ppl"]
        self.assertLess(ratio, 1.03)
        before = self.touched_params([L23 + "down_proj.weight"])
        lp_o = self.decision_lp()
        with wsp.hook_ablate_neurons(self.model, 23, [769], alpha=0.0):
            lp_abl = self.decision_lp()
        lp_after = self.decision_lp()
        self.assertTrue(np.array_equal(lp_after, lp_o))
        self.assertTrue(torch.equal(self.touched_params([L23 + "down_proj.weight"])[L23 + "down_proj.weight"], before[L23 + "down_proj.weight"]))
        p_o, p_a = np.exp(lp_o), np.exp(lp_abl)
        self.assertLess(p_a[~self.labels].mean(), p_o[~self.labels].mean())  # n769 drives the tool-call reflex
        self.report["guard_ppl"] = {"items": g_o["n_items"], "tokens": g_o["total_tokens"], "ppl_original": round(g_o["ppl"], 4),
                                    "ppl_patched": round(g_n["ppl"], 4), "ratio": round(ratio, 4)}
        self.report["hook_ablate_n769"] = {"mean_p_tool_non_tool_items": [round(float(p_o[~self.labels].mean()), 4), round(float(p_a[~self.labels].mean()), 4)],
                                           "mean_p_tool_tool_items": [round(float(p_o[self.labels].mean()), 4), round(float(p_a[self.labels].mean()), 4)],
                                           "logits_identical_after_exit": True}

    def test_05_merged_c1_c3_applies_exactly(self):
        c1 = wsp.diff_checkpoints(MODEL_ID, C1, description="C1: n769 down_proj x0.5")
        merged = wsp.merge_patches(r1_patch(), c1, mode="orthogonal")
        out = Path(self.tmpdir) / "merged.safetensors"
        wsp.save_patch(out, merged, compression="auto")
        expected = self.expected_after(merged)
        with wsp.patched(self.model, out):
            got = self.touched_params(merged.all_tensor_names())
            lp_m = self.decision_lp()
        for n in expected:
            self.assertTrue(torch.equal(got[n], expected[n]), n)
        self.assertTrue(np.isfinite(lp_m).all())
        lp_o = getattr(self.__class__, "lp_orig", None)
        lp_o = self.decision_lp() if lp_o is None else lp_o
        from sklearn.metrics import roc_auc_score

        self.report["merged_apply"] = {"merged_apply_exact": True,
                                       "auc_original_vs_merged": [round(roc_auc_score(self.labels, lp_o), 4), round(roc_auc_score(self.labels, lp_m), 4)]}

    def test_06_fingerprint_shows_tool_call_suppression(self):
        fp = wsp.fingerprint_patch(PATCH, MODEL_ID, top_k=10)
        down = [t for t in fp["tensors"] if t["name"].endswith("down_proj.weight")][0]
        sup = down["token_readout"][0]["suppressed"]
        self.assertIn(TOOL_CALL, [t["id"] for t in sup[:3]])
        self.report["fingerprint"] = {"down_proj_suppressed_top5": [(t["token"], t["z"]) for t in sup[:5]],
                                      "down_proj_promoted_top5": [(t["token"], t["z"]) for t in down["token_readout"][0]["promoted"][:5]],
                                      "survival": {t["name"].split(".")[-2]: t["survival_ratio"] for t in fp["tensors"]}}


if __name__ == "__main__":
    unittest.main()
