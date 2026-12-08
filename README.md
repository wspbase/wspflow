# wspflow

**Zero-gradient Weight-Space Programming (WSP) toolkit** for PyTorch & Hugging Face models.

Edit a model by writing weights directly — closed-form, no gradient descent, no fine-tuning — and ship the edit as a
**~13 KB `.safetensors` patch** that anyone can verify, audit, merge and apply in seconds on CPU.

```bash
pip install wspflow                    # core: torch, safetensors, huggingface-hub, numpy
pip install "wspflow[transformers]"    # + one-line HF loaders
pip install "wspflow[mcp]"             # + MCP server (wspflow-mcp)
```

`import wspflow` never imports `transformers` or `mcp`; optional extras are loaded lazily.

## Quick start

```bash
# Pull a 13.8 KB patch from Hugging Face and build the full patched model (shard level, CPU only)
wspflow apply wspbase/qwen3.5-0.8b-toolcall-fix -o ./qwen3.5-0.8b-patched
wspflow apply https://huggingface.co/wspbase/qwen3.5-0.8b-toolcall-fix -o ./qwen3.5-0.8b-patched

# Before applying: verify against the base headers and see what the patch actually does
wspflow verify wspbase/qwen3.5-0.8b-toolcall-fix
wspflow audit  wspbase/qwen3.5-0.8b-toolcall-fix --top-k 5
```

```python
import wspflow as wsp

model, tok, handle = wsp.from_pretrained_patched("wspbase/qwen3.5-0.8b-toolcall-fix", dtype="bfloat16")
handle.rollback()                                    # bit-exact original weights

with wsp.patched(model, "patch.safetensors", alpha=0.5):   # temporary, always rolled back
    ...
```

## Modules

### `wspflow.patch` — patches
| Function | What it does |
|---|---|
| `save_patch(path, patch, compression="auto"\|"sparse"\|"lowrank"\|"dense", rank=None)` | Per-tensor storage: dense, lossless row/column-sparse, or SVD factors `U,S,Vt`. `"auto"` picks the smallest **exact** encoding (low-rank only if the float32 factors reconstruct within `lowrank_tol`, default 1e-6 relative). `"lowrank"` + `rank=r` truncates on purpose and records the error. Default (`sparse=True`) keeps the 0.2 `v2` format. |
| `load_patch(ref)` | Local file/dir, `org/repo`, `org/repo/file.safetensors`, `hf://org/repo[/file]`, `https://huggingface.co/org/repo[/blob\|resolve/<rev>/file]`. |
| `apply_patch(model, patch, alpha)` → `RollbackHandle` | `W ← W + α·ΔW` in float32, cast to the parameter dtype. Sparse deltas touch and back up only their rows/cols. `handle.changed_elements()` = edits that survived dtype rounding. |
| `patched(model, patch, alpha)` | Context manager: apply + guaranteed bit-exact rollback (also on exceptions). |
| `verify_patch(patch, base)` | No weights modified, no GPU: key resolution (`model.layers.N` ↔ `model.language_model.layers.N`), shapes, finiteness, sparse index validity, **effective changes in the base dtype** (bf16 survival), and SHA-256 base-revision check if stamped. Reads only touched rows/cols. |
| `diff_checkpoints(base, edited, out)` | Edited full/partial checkpoint (file, shard dir or dict) → compact patch, tensor by tensor on CPU; stamps base tensor SHA-256. |
| `stamp_patch(patch, base, out)` | Record SHA-256 of every touched base tensor, so `verify_patch` catches a different base revision with identical shapes. |
| `apply_to_hf_model(patch, out_dir, base)` | Materialize a full patched HF model dir at the shard level; bitwise identical to `apply_patch`. |

### `wspflow.surgery` — closed-form primitives
`validate_edit`, `scale_columns`, `scale_rows`, `project_out_direction`, `rank1_update`, plus:

- `orthogonalize_direction(v, protect)` — removes span(protect) from `v` (rank-revealing QR/SVD basis, tolerance
  `eps(dtype)·max(shape)`, re-orthogonalized twice).
- `compile_onesided_swiglu_neuron(W_gate, W_up, W_down, j, read_dir, write_dir, *, anchor, gamma, offset, scale, protect_dirs)` —
  turns neuron `j` into a detector that writes along `w` **only when** `z = ⟨r, x⟩` exceeds `−offset`:
  `gate_j = γ(r + o·a/‖a‖²)`, `up_j = a/‖a‖²`, `down_j = (s/γ)·w`, so
  `Δy = s·c(x)·silu(γ(z + o·c))/γ·w ≈ s·ReLU(z + o)·w` with `c(x) = ⟨x,a⟩/‖a‖² ≈ 1` near the anchor (e.g. the mean MLP input).
  Below threshold it writes at most `0.2785·s/γ·|w|`.
- `compile_twosided_swiglu_neuron(...)` — exact linear readout `Δy = s·(z + o)·w` on the anchor manifold
  (`gate_j = γa/‖a‖²`, `up_j = (r + o·a/‖a‖²)/act(γ)`), for SiLU or GELU-gated MLPs.

### `wspflow.probe` — localization & exact simulation
- `locate_backbone`, `locate_layers` — layer kind (`full_attention` vs `linear_attention`/Gated DeltaNet), mixer, MLP
  projections, MLP input norm, parameter prefix. Tested on Qwen3.5, Qwen2, Qwen3, Llama, Mistral, Gemma, Gemma2.
- `capture_decision_activations(model, tok, prompts, layers=..., capture_mlp_in=..., capture_resid_mid=..., capture_mlp_x=...)` —
  backbone only (no `[T, vocab]` logits), one prompt at a time, decision-token rows on CPU.
- `find_idle_neurons(acts, top_k, w_down=None, rank_by="max")` — free surgical slots; by default ranked by *peak*
  write magnitude so rare-but-strong feature neurons are not reported as idle.
- `diff_of_means_direction`, `shrinkage_lda_direction(X_pos, X_neg, lam)` = `(S_w + λ·tr(S_w)/d·I)⁻¹(μ₊ − μ₋)`.
- `token_write_direction(W_U, token, norm_weight, protect_ids)` — residual direction moving one token's logit with
  protected tokens' logits held fixed.
- `direct_logit_attribution` / `neuron_logit_attribution` — exact through a frozen final RMSNorm (components sum to the logit difference).
- `simulate_last_layer_mlp(resid_in, mlp_in_orig, W_gate_new, W_up_new, W_down_new, W_down_orig, norm_weight, W_U, ..., mlp_x=...)` —
  exact fp32 edited logits/log-probs for last-layer MLP edits; unchanged neurons keep their captured activations,
  so a hyper-parameter sweep runs on CPU in milliseconds.

### `wspflow.causal` — verification & statistics
- `hook_ablate_neurons(model, layer, neurons, alpha)`, `hook_mean_ablate(model, module, mean_vec, token_pos)` — non-destructive.
- `evaluate_guard_ppl(model, tok, items)` — token-weighted NLL/PPL; the vocab projection is applied only to positions predicting reference tokens.
- `paired_group_bootstrap(orig, edit, groups, metric_fn)` — cluster bootstrap of `metric(edit) − metric(orig)`
  (`metric_fn(scores)` or `metric_fn(scores, idx)` for label-aware metrics such as AUC): `mean_diff`, `se`, `ci95`, `z_score`, `p_value`.
- `sweep_alpha(model, patch, metrics, alphas, objectives, constraints, select)` — dose-response with bit-exact rollback,
  `effective_changed` per α, Pareto front and constrained selection.

### `wspflow.merge` — composition
- `inspect_conflicts(a, b)` — exact parameter-support overlap, sparse index overlap, per-MLP **neuron overlap**, and functional output-subspace overlap.
- `merge_patches(a, b, mode="orthogonal"|"sum")` — sparse-disjoint fast path (different neurons of one matrix → exact sparse union, zero conflict); otherwise B is projected off A's principal output subspace.
- `stack_patches([p0, p1, ...])` — priority-ordered N-way merge.
- `bisect_patches(model, patches, eval_fn, min_score)` — `git bisect` for patch stacks, O(log n) evaluations, weights restored bitwise.

### `wspflow.audit` — know what you ship
- `fingerprint_patch(patch, base)` — spectrum (numerical/effective/stable rank), touched neurons, relative size vs. base rows/cols, bf16 survival, and a **token readout**: each residual write direction pushed through the final-norm gain and the unembedding, reported as promoted/suppressed tokens with z-scores.
- `make_patch_card(patch, base, out)` — Markdown receipt with file SHA-256, base-tensor SHA-256 fingerprints, verification, diff stats, token readout, author metadata (marked unverified) and reproduction commands.

## CLI
```text
wspflow apply    <patch> -o <out_dir> [--base MODEL] [--alpha 1.0]
wspflow inspect  <patch>
wspflow verify   <patch> [--base MODEL] [--alpha 1.0]          # exit code 2 on failure
wspflow diff     <base_model> <edited.safetensors|dir> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R] [--atol X]
wspflow pack     <patch> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R]
wspflow conflict <patch_a> <patch_b>
wspflow merge    <patch_a> <patch_b> -o <out_patch> [--mode orthogonal|sum]
wspflow stack    <p1> <p2> [...] -o <out_patch> [--mode orthogonal|sum]
wspflow audit    <patch> [--base MODEL] [--top-k 8]
wspflow card     <patch> [--base MODEL] [-o PATCH_CARD.md]
wspflow stamp    <patch> [--base MODEL] -o <out_patch>
wspflow info
```

## MCP server
`pip install "wspflow[mcp]"` then run `wspflow-mcp` (stdio). Tools: `wsp_read_patch`, `wsp_inspect_patch`,
`wsp_verify_patch`, `wsp_conflict`, `wsp_merge`, `wsp_apply`. Works with mcp 1.x (`FastMCP`) and 2.x (`MCPServer`).

## Worked example: Qwen3.5-0.8B tool-call suppressor (measured by the integration test)
| Check | Result |
|---|---|
| `diff_checkpoints` on a 44 MB fp32 edited checkpoint | 13,928-byte sparse patch, bit-identical to the released patch |
| `verify_patch` | 3,072 changed values, 3,070 survive bf16 |
| `patched()` | weights during = shard-level result exactly; after = original bitwise |
| `audit` token readout of the `down_proj` column | `<tool_call>` suppressed at −20σ; next tokens ≈ −5σ |
| `simulate_last_layer_mlp` vs GPU forward | correlation 0.99999 for log p(`<tool_call>`) |
| `evaluate_guard_ppl` (24 items, 644 tokens) | 4.636 → 4.670 (ratio 1.0073) |
| `merge_patches` of two single-neuron patches (n769, n614) | parameter-disjoint, sparse fast path, exact apply |

## Development
```bash
python -m unittest discover -s tests        # CPU unit tests (transformers optional)
python -m unittest tests.test_integration_qwen35   # real-model test; skips unless local artifacts exist
```

## License
MIT
