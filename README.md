# wspflow

**Zero-gradient Weight-Space Programming (WSP) toolkit** for PyTorch & Hugging Face models.

Edit a model by writing weights directly - closed-form, no gradient descent, no fine-tuning - and ship the edit as a
**~13 KB `.safetensors` patch** that anyone can verify, audit, merge and apply in seconds on CPU.

```bash
pip install wspflow                    # core: torch, safetensors, huggingface-hub, numpy
pip install "wspflow[transformers]"    # + one-line HF loaders
pip install "wspflow[mcp]"             # + MCP server (wspflow-mcp)
```

`import wspflow` never imports `transformers` or `mcp`; optional extras are loaded lazily.

## Quick start

```bash
# Pull a patch from Hugging Face and build the full patched model (shard level, CPU only)
wspflow apply wspbase/qwen3.5-0.8b-toolcall-fix -o ./qwen3.5-0.8b-patched
wspflow apply https://huggingface.co/wspbase/qwen3.5-0.8b-toolcall-fix -o ./qwen3.5-0.8b-patched

# Before applying: verify against the base headers and see what the patch actually does
wspflow verify  wspbase/qwen3.5-0.8b-toolcall-fix
wspflow inspect wspbase/qwen3.5-0.8b-toolcall-fix --table
wspflow audit   wspbase/qwen3.5-0.8b-toolcall-fix --top-k 5

# Do two patches write the same weights? (exit 0 clean, 1 conflict)
wspflow diff skill_a.safetensors skill_b.safetensors --table

# Turn a published fine-tune into a patch without downloading either checkpoint
wspflow extract --base Qwen/Qwen3.5-0.8B --edited someone/Qwen3.5-0.8B-edit \
    --tensors "*layers.23.mlp*" -o patch.safetensors
```

```python
import wspflow as wsp

model, tok, handle = wsp.from_pretrained_patched("wspbase/qwen3.5-0.8b-toolcall-fix", dtype="bfloat16")
handle.rollback()                                    # bit-exact original weights

with wsp.patched(model, "patch.safetensors", alpha=0.5):   # temporary, always rolled back
    ...
```

## Modules

### `wspflow.patch` - patches
| Function | What it does |
|---|---|
| `save_patch(path, patch, compression=None\|"auto"\|"sparse"\|"lowrank"\|"dense", rank=None)` | Per-tensor storage: dense, lossless row/column-sparse, or SVD factors `U,S,Vt`. Default (`compression=None`): `LowRankDelta`, `ReplaceDelta` and `SparseDelta` keep their storage; plain tensors are packed sparse (0.2 `v2` format). `"auto"` picks the smallest **exact** encoding (low-rank only if the float32 factors reconstruct within `lowrank_tol`, default 1e-6 relative). `"lowrank"` + `rank=r` truncates on purpose and records the error. `"sparse"`/`"dense"` expand low-rank factors. |
| `load_patch(ref)` | Local file/dir, `org/repo`, `org/repo/file.safetensors`, `hf://org/repo[/file]`, `https://huggingface.co/org/repo[/blob\|resolve/<rev>/file]`. |
| `apply_patch(model, patch, alpha)` → `RollbackHandle` | `W ← W + α·ΔW` in float32, cast to the parameter dtype. Sparse deltas touch and back up only their rows/cols. `handle.changed_elements()` = edits that survived dtype rounding. |
| `patched(model, patch, alpha)` | Context manager: apply + guaranteed bit-exact rollback (also on exceptions). |
| `verify_patch(patch, base)` | No weights modified, no GPU: key resolution (`model.layers.N` ↔ `model.language_model.layers.N`), shapes, finiteness, sparse index validity, **effective changes in the base dtype** (bf16 survival), and SHA-256 base-revision check if stamped. Reads only touched rows/cols. |
| `diff_checkpoints(base, edited, out, compression=...)` | Edited full/partial checkpoint (file, shard dir or dict) → compact patch, tensor by tensor on CPU; stamps base tensor SHA-256. `compression="replace"` stores raw bits instead of deltas and also stamps the edited tensors' SHA-256. |
| `stamp_patch(patch, base, out)` | Record SHA-256 of every touched base tensor, so `verify_patch` catches a different base revision with identical shapes. |
| `apply_to_hf_model(patch, out_dir, base)` | Materialize a full patched HF model dir at the shard level; bitwise identical to `apply_patch`. |

#### Additive deltas vs. raw-bit replacement
Additive patches store `ΔW` in float32 and apply `W + α·ΔW`, then cast to the parameter dtype. That cannot express
every edit exactly:
- `0.0 → -0.0` has `ΔW = 0`, so the change is dropped.
- A tiny value replacing a large one (e.g. `1.0 → 1e-30`) gives `1e-30 − 1.0 = −1.0` in float32, which applies as `0.0`.
- A NaN anywhere in the base tensor makes `ΔW` non-finite, so the patch cannot be stored.

Ordinary edits, including 1-ULP changes, replay exactly. For a guaranteed byte-for-byte replay, use **replace
storage** (format `v4`):
- `ReplaceDelta` holds flat entry indices and the new IEEE bit patterns: `uint16` for bfloat16/float16, `uint32` for float32.
- Applying writes those bits. Only `alpha = 1` is allowed, and the target dtype must match.
- `diff_checkpoints(..., compression="replace")` records `base_sha256` and `edited_sha256` for every touched tensor. `verify_patch` then replays each tensor and checks both hashes.
- Analysis tools that need an additive `ΔW` (`merge`, `audit`, `conflict`) raise a `TypeError` for replace tensors. Use `ReplaceDelta.delta_against(base)` to get one for analysis.

### `wspflow.extract` - zero-disk extraction
`extract_patch(base, edited, out, tensors=None, mode="sparse", low_rank=None, ...)` diffs two checkpoints through
byte-range reads. Each side can be a local file or directory, a Hugging Face repo (`org/repo[/subfolder][@revision]`),
or an `http(s)://` prefix. Only the safetensors headers and the selected tensors are read, in row chunks
(`chunk_bytes`, default 8 MB per side), so nothing is written to disk and memory stays near one chunk plus the patch.

- `sparse` (default): changed rows or columns as float32 deltas. Every written slot is checked bit-exact in the stored
  dtype before the patch is written; entries a float32 delta cannot reproduce (`-0.0`, NaN payloads) raise and point
  to `mode="replace"`.
- `replace`: raw bits of every changed entry (byte-exact by construction).
- `low_rank=r` (+ `low_rank_tensors`): rank-r `LowRankDelta` from a streamed float64 Gram matrix (two passes). The report
  gives the relative L2 error, the share of entries reproduced exactly and within 1 ULP in the stored dtype, and the
  maximum ULP error; `max_rel_error` refuses a worse fit.
- `inspect_only=True`: header comparison (missing keys, shape/dtype changes) and, with `sample=N`, a byte-window screen
  of every selected tensor. `read_header_info(ref)` returns parameter and byte counts from headers alone.
- Auth: `huggingface_hub.get_token()` is used for gated repos (`token=False` disables it). The token is not forwarded
  when a redirect changes host.
- Stamps: `base_sha256` and `edited_sha256` of every touched tensor are recorded, so `verify_patch` works on the result.

### `wspflow.patchtools` - inspect and collision diff
- `inspect_patch(patch, base=None)`: tensor keys, kind (`sparse_rows`, `sparse_cols`, `low_rank`, `replace`, `dense`),
  layer, edited scalar count (the entries the patch writes), stored bytes vs. the dense float32 delta, and the metadata.
  With `base` (header only, local or remote): base dtype, bytes per touched tensor, model parameter count, % of scalars
  edited, and checkpoint size over patch size.
- `diff_patches(a, b)`: exact write-support overlap per tensor (prefix-insensitive names). Rows vs. columns of one
  matrix, low-rank supports (rows where `U != 0` times columns where `Vt != 0`) and replace entries are all compared
  entry by entry. `clean` is true when no entry is written by both.

### `wspflow.router` - switch skills on a live model
```python
from wspflow import DynamicSkillRouter, SkillSlot

router = DynamicSkillRouter(model)
router.register(SkillSlot("json", "json_skill.safetensors", keywords=["json"]))
router.register(SkillSlot("code", "code_skill.safetensors", matcher=lambda p: "def " in p))
router.route("Return the answer as JSON")   # -> ["json"]; only matching skills are active
with router.using(["code"]):
    ...                                     # previous active set restored afterwards
router.set_active([])                       # every touched entry back to its original bits
```
At registration the router stores, per parameter, the original and patched bits of the entries a skill writes (16-bit
views for bf16/fp16, 32-bit for fp32; patched values use the same float32 op order as `apply_patch`). Switching writes
those vectors in place, so any sequence such as `[A] -> [B] -> []` is bit-exact. Skills that write a common entry are
refused together unless you pass `on_conflict="priority"` (higher `SkillSlot.priority` wins) or call
`allow_pair(a, b)`. Register skills while none is active. On a 1536 x 512 bf16 MLP a 3-neuron switch takes a median
0.08 ms on CPU (`tests/test_router.py`).

### `wspflow.wsplab` - import wsplab patches
`read_wsplab(dir)` / `import_wsplab(dir, out, base=...)` convert a wsplab patch (`manifest.json` + `edit.npz`, optional
`patch.json`) into a replace patch, losslessly:
- The `t{i}_idx`/`t{i}_val` (sparse) and `t{i}_bits` (dense) arrays become `ReplaceDelta`s unchanged.
- The manifest's per-tensor `base_sha256`/`edited_sha256` become the patch's verification stamps.
- `patch.json` `digests` are checked against the files.
- With `base`, the whole base file is checked against `patch.json` `base.sha256`, and every tensor is replayed.

On the MinAtar Seaquest wsplab patch (4 tensors, 50 replaced entries), the replay matches all edited-tensor SHA-256s and
the reference edited checkpoint byte for byte.

### `wspflow.skillbank` - skills inside a model directory
A SkillBank model dir is a normal HF checkpoint plus:
- `skillbank_manifest.json` (format `wsp-skillbank-v1`): per skill, its tensors, indices, parameter count, patch SHA-256, licence and attribution, plus the SHA-256 of every weight file;
- `skills/<name>.safetensors`: the installed patch;
- `skills/<name>.backup.safetensors`: the exact original entries that patch overwrote.

| Function | What it does |
|---|---|
| `list_skills(dir, verify=False)` | Manifest summary (layers, indices, parameter counts, SHA-256, licence). `verify=True` re-hashes the patch files and weight shards. |
| `install_skill(dir, patch, name=None)` | Collision check against installed skills, then in place: back up the overwritten entries in the native dtype, apply the patch to the shards (same float32 op order as `apply_patch`), update the manifest. Slot rules: equal rows or columns collide, rows vs. columns of one matrix collide, a dense tensor collides with anything on it, single replaced entries collide with the rows/columns/entries containing them. |
| `remove_skill(dir, name, base=None)` | Write back that skill's backed-up entries only, so other skills are untouched and `install → remove` restores every byte. Skills written without a backup (e.g. by a build script) are restored from the base model. |

### `wspflow.surgery` - closed-form primitives
`validate_edit`, `scale_columns`, `scale_rows`, `project_out_direction`, `rank1_update`, plus:

- `orthogonalize_direction(v, protect)` - removes span(protect) from `v` (rank-revealing QR/SVD basis, tolerance
  `eps(dtype)·max(shape)`, re-orthogonalized twice).
- `compile_onesided_swiglu_neuron(W_gate, W_up, W_down, j, read_dir, write_dir, *, anchor, gamma, offset, scale, protect_dirs)` -
  turns neuron `j` into a detector that writes along `w` **only when** `z = ⟨r, x⟩` exceeds `−offset`:
  `gate_j = γ(r + o·a/‖a‖²)`, `up_j = a/‖a‖²`, `down_j = (s/γ)·w`, so
  `Δy = s·c(x)·silu(γ(z + o·c))/γ·w ≈ s·ReLU(z + o)·w` with `c(x) = ⟨x,a⟩/‖a‖² ≈ 1` near the anchor (e.g. the mean MLP input).
  Below threshold it writes at most `0.2785·s/γ·|w|`.
- `compile_twosided_swiglu_neuron(...)` - exact linear readout `Δy = s·(z + o)·w` on the anchor manifold
  (`gate_j = γa/‖a‖²`, `up_j = (r + o·a/‖a‖²)/act(γ)`), for SiLU or GELU-gated MLPs.

### `wspflow.probe` - localization & exact simulation
- `locate_backbone`, `locate_layers` - layer kind (`full_attention` vs `linear_attention`/Gated DeltaNet), mixer, MLP
  projections, MLP input norm, parameter prefix. Tested on Qwen3.5, Qwen2, Qwen3, Llama, Mistral, Gemma, Gemma2.
- `capture_decision_activations(model, tok, prompts, layers=..., capture_mlp_in=..., capture_resid_mid=..., capture_mlp_x=...)` -
  backbone only (no `[T, vocab]` logits), one prompt at a time, decision-token rows on CPU.
- `find_idle_neurons(acts, top_k, w_down=None, rank_by="max")` - free surgical slots; by default ranked by *peak*
  write magnitude so rare-but-strong feature neurons are not reported as idle.
- `diff_of_means_direction`, `shrinkage_lda_direction(X_pos, X_neg, lam)` = `(S_w + λ·tr(S_w)/d·I)⁻¹(μ₊ − μ₋)`.
- `token_write_direction(W_U, token, norm_weight, protect_ids)` - residual direction moving one token's logit with
  protected tokens' logits held fixed.
- `direct_logit_attribution` / `neuron_logit_attribution` - exact through a frozen final RMSNorm (components sum to the logit difference).
- `simulate_last_layer_mlp(resid_in, mlp_in_orig, W_gate_new, W_up_new, W_down_new, W_down_orig, norm_weight, W_U, ..., mlp_x=...)` -
  exact fp32 edited logits/log-probs for last-layer MLP edits; unchanged neurons keep their captured activations,
  so a hyper-parameter sweep runs on CPU in milliseconds.

### `wspflow.causal` - verification & statistics
- `hook_ablate_neurons(model, layer, neurons, alpha)`, `hook_mean_ablate(model, module, mean_vec, token_pos)` - non-destructive.
- `evaluate_guard_ppl(model, tok, items)` - token-weighted NLL/PPL; the vocab projection is applied only to positions predicting reference tokens.
- `paired_group_bootstrap(orig, edit, groups, metric_fn)` - cluster bootstrap of `metric(edit) − metric(orig)`
  (`metric_fn(scores)` or `metric_fn(scores, idx)` for label-aware metrics such as AUC): `mean_diff`, `se`, `ci95`, `z_score`, `p_value`.
- `sweep_alpha(model, patch, metrics, alphas, objectives, constraints, select)` - dose-response with bit-exact rollback,
  `effective_changed` per α, Pareto front and constrained selection.

### `wspflow.merge` - composition
- `inspect_conflicts(a, b)` - exact parameter-support overlap, sparse index overlap, per-MLP **neuron overlap**, and functional output-subspace overlap.
- `merge_patches(a, b, mode="orthogonal"|"sum")` - sparse-disjoint fast path (different neurons of one matrix → exact sparse union, zero conflict); otherwise B is projected off A's principal output subspace.
- `stack_patches([p0, p1, ...])` - priority-ordered N-way merge.
- `bisect_patches(model, patches, eval_fn, min_score)` - `git bisect` for patch stacks, O(log n) evaluations, weights restored bitwise.

### `wspflow.audit` - know what you ship
- `fingerprint_patch(patch, base)` - spectrum (numerical/effective/stable rank), touched neurons, relative size vs. base rows/cols, bf16 survival, and a **token readout**: each residual write direction pushed through the final-norm gain and the unembedding, reported as promoted/suppressed tokens with z-scores.
- `make_patch_card(patch, base, out)` - Markdown receipt with file SHA-256, base-tensor SHA-256 fingerprints, verification, diff stats, token readout, author metadata (marked unverified) and reproduction commands.

## CLI
```text
wspflow apply    <patch> -o <out_dir> [--base MODEL] [--alpha 1.0]
wspflow inspect  <patch> [--base MODEL] [--table]
wspflow verify   <patch> [--base MODEL] [--alpha 1.0]          # exit code 2 on failure
wspflow diff     <patch_a> <patch_b> [--table]                # collision check: exit 0 clean, 1 conflict
wspflow diff     <base_model> <edited.safetensors|dir> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R] [--atol X]
wspflow extract  --base REF --edited REF -o <out_patch> [--tensors PAT ...] [--replace]
                 [--low-rank R --low-rank-tensors PAT ...] [--max-rel-error X]   # exit code 2 on error
wspflow extract  --base REF --edited REF --inspect-only [--sample N]
wspflow pack     <patch> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R]
wspflow conflict <patch_a> <patch_b>
wspflow merge    <patch_a> <patch_b> -o <out_patch> [--mode orthogonal|sum]
wspflow stack    <p1> <p2> [...] -o <out_patch> [--mode orthogonal|sum]
wspflow audit    <patch> [--base MODEL] [--top-k 8]
wspflow card     <patch> [--base MODEL] [-o PATCH_CARD.md]
wspflow stamp    <patch> [--base MODEL] -o <out_patch>
wspflow info
wspflow diff     <base_model> <edited> -o <out_patch> --compression replace   # raw-bit, byte-exact replay
wspflow import-wsplab <wsplab_dir> -o <out_patch> [--base BASE]              # exit code 2 if the replay is not byte-exact
wspflow skills   <model_dir> [--verify]                                      # exit code 2 if a hash does not match
wspflow install  <patch.safetensors> --into <model_dir> [--name NAME]        # exit code 2 on collision
wspflow remove   <skill_name> --from <model_dir> [--base MODEL]
```

## MCP server
`pip install "wspflow[mcp]"` then run `wspflow-mcp` (stdio). Tools: `wsp_read_patch`, `wsp_inspect_patch`,
`wsp_verify_patch`, `wsp_conflict`, `wsp_merge`, `wsp_apply`. Works with mcp 1.x (`FastMCP`) and 2.x (`MCPServer`).

## Worked example: Qwen3.5-0.8B tool-call suppressor, Round 1 patch (L23 neuron 614; measured by the integration test)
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
python -m pytest                                       # CPU unit tests against src/ (transformers optional)
python -m pytest tests/test_integration_qwen35.py      # real-model tests; skip unless local artifacts exist
WSPFLOW_IT_SKIP_HEAVY=1 python -m pytest tests         # skip the tests that load the full model / unembedding
```
The integration tests read their artifacts from environment variables (`WSPFLOW_IT_PATCH`, `WSPFLOW_IT_R1_DELTA`,
`WSPFLOW_IT_WORK`, `WSPFLOW_IT_PRACTICE`; see the module docstring). Two more opt-in tests check real data:
- `WSPFLOW_SKILLBANK_DIR`: an existing SkillBank folder;
- `WSPFLOW_SEAQUEST_DIR`: the wsplab Seaquest test folder;
- `WSPBASE_RELEASE_DIR`: the WSPBase release folder (`tests/test_wspbase_release.py` checks every `patch.safetensors`).

The extraction tests serve tiny sharded checkpoints from a localhost HTTP server with Range support; they need no
external network.

## License
MIT
