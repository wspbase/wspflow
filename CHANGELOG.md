# Changelog

## 0.5.0

### Added
- `wspflow.extract` and `wspflow extract`: zero-disk patch extraction between two checkpoints (local, Hugging Face
  repo, or `http(s)://` prefix) through byte-range reads of the safetensors headers and the selected tensors only.
  Sparse rows/cols with a bit-exact check of every written slot, raw-bit `replace` mode, streamed rank-r low-rank
  extraction (relative L2 error and ULP statistics measured before writing, `--max-rel-error`), `--inspect-only`
  header comparison with optional byte-window sampling, Hugging Face token from `huggingface_hub.get_token()`
  (dropped on cross-host redirects), `base_sha256`/`edited_sha256` stamps. `read_header_info` sizes a checkpoint from
  its headers.
- `wspflow.patchtools`: `inspect_patch` (kinds, layers, edited scalar counts, stored vs. dense size, optional
  header-only sizing against a base model) and `diff_patches` (exact entry-level collision check, including rows vs.
  columns, low-rank supports and replace entries).
- CLI: `wspflow inspect --base MODEL --table`, and `wspflow diff <patch_a> <patch_b>` (collision report; exit 0 clean,
  1 conflict). `wspflow diff ... -o OUT` keeps extracting a patch from an edited checkpoint as before.
- `wspflow.router`: `DynamicSkillRouter` / `SkillSlot` switch registered patches on a live `nn.Module` in place from
  precomputed raw-bit vectors (keyword or callable triggers, conflict refusal with `on_conflict="priority"` or
  `allow_pair`, `using()` context manager, `check_restored()`).
- `tests/test_wspbase_release.py`: loads every live WSPBase `patch.safetensors` and checks metadata, finiteness,
  `inspect_patch` and pairwise collisions (skipped when the release folder is absent).
- `tests/conftest.py`: `python -m pytest` tests `src/` even when an older wspflow is installed.

### Fixed
- `save_patch` re-encoded a `LowRankDelta` as sparse/dense under the default compression. With `compression=None`
  (the default) low-rank factors, replace bits and sparse deltas now keep their storage and recorded `rel_error`;
  `"auto"` keeps given low-rank factors when they are the smallest exact encoding; `"lowrank"` keeps them unless a
  smaller `rank` is requested.

### Changed
- Docs, comments and generated Patch Cards no longer use em-dashes.

## 0.4.0

### Added
- **Raw-bit replace storage** (`ReplaceDelta`, patch format `v4`): flat entry indices + the exact IEEE bit patterns
  (`uint16` for bfloat16/float16, `uint32` for float32). Applying writes those bits, so a patch replays an edited
  checkpoint byte for byte, including `0.0 → -0.0`, NaN payloads and tiny-for-large swaps that additive float32 deltas
  drop or round. Supported by `save_patch`/`load_patch`, `apply_patch` (bit-exact rollback), `patched`,
  `apply_to_hf_model`, `verify_patch` and the SkillBank commands. Only `alpha = 1`; the target dtype must match.
  `ReplaceDelta.delta_against(base)` gives an additive view for analysis.
- `diff_checkpoints(..., compression="replace")` / `wspflow diff --compression replace`: bit-level diff that also
  stamps `edited_sha256`; `verify_patch` replays each replace tensor and checks it against the stamp.
- `wspflow.wsplab` (`read_wsplab`, `import_wsplab`) and `wspflow import-wsplab`: lossless import of wsplab patches
  (`manifest.json` + `edit.npz`, optional `patch.json`), with file-digest, base-file and per-tensor SHA-256 checks.
- `wspflow.skillbank` (`list_skills`, `install_skill`, `remove_skill`) and the `skills`, `install`, `remove` commands:
  manage several patches inside one HF model directory (`skillbank_manifest.json`, format `wsp-skillbank-v1`) with
  slot-collision checks, exact per-skill backups and byte-exact removal.
- `tensor_bytes_sha256(t)`: SHA-256 of a tensor's raw bytes (matches `Checkpoint.tensor_sha256`).

### Changed
- `tests/test_integration_qwen35.py`:
  - The Round 1 tests (diff recreation, idle-neuron rank, n769/n614 conflict) now read the Round 1 delta (`WSPFLOW_IT_R1_DELTA`) instead of the release folder. That folder now holds the Round 2 patch, which broke 4 tests.
  - The release-patch test checks structure and SHA-256 stamps instead of a fixed entry count.
  - Shard-level tests run without loading the model; `WSPFLOW_IT_SKIP_HEAVY=1` skips the rest.

### Fixed
- `save_patch` failed (safetensors "tensors share memory") when several `SparseDelta`s shared one index tensor or
  values were views of one buffer, the natural way to write a multi-neuron patch. Stored tensors are now copied
  when they share storage.

### Added
- Safety net for a full edited checkpoint mistaken for a delta (applying it doubles the weights):
  `load_patch` warns when a file has no wspflow format metadata, and `verify_patch(patch, base)` reports an error
  when a tensor's "delta" is within 5 % of the base tensor itself.

## 0.3.0

### Added
- **Low-rank patch storage** (`compression="auto"|"sparse"|"lowrank"|"dense"`, `rank=`, `lowrank_tol=`): `"auto"` picks the
  smallest *exact* encoding per tensor (dense / row-col sparse / SVD factors within tolerance); explicit `rank` with
  `"lowrank"` truncates deliberately and records the relative error. Files with low-rank tensors use format `v3`.
- `patched(model, patch, alpha)` context manager with guaranteed bit-exact rollback.
- `verify_patch(patch, base)`: header-only check of key resolution, shapes, finiteness, sparse indices, and effective
  change count in the base dtype (bf16 survival); verifies `base_sha256` stamps when present.
- `diff_checkpoints(base, edited, out)`: extract a compact patch from a full or partial edited checkpoint on CPU;
  `stamp_patch(...)` records SHA-256 fingerprints of the touched base tensors.
- `wspflow.surgery`: `orthogonalize_direction`, `orthonormal_basis`, `compile_onesided_swiglu_neuron`,
  `compile_twosided_swiglu_neuron`.
- `wspflow.probe`: `locate_backbone`, `locate_layers` (Qwen3.5 GDN/attention, Qwen2/3, Llama, Gemma/Gemma2, Mistral),
  `capture_decision_activations`, `find_idle_neurons`, `diff_of_means_direction`, `shrinkage_lda_direction`,
  `token_write_direction`, `direct_logit_attribution`, `neuron_logit_attribution`, `simulate_last_layer_mlp`.
- `wspflow.causal`: `hook_ablate_neurons`, `hook_mean_ablate`, `evaluate_guard_ppl`, `paired_group_bootstrap`,
  `sweep_alpha` (dose-response with Pareto selection), `pareto_front`.
- `wspflow.merge`: sparse-neuron overlap reporting, sparse-disjoint fast path, `stack_patches`, `bisect_patches`.
- `wspflow.audit`: `fingerprint_patch` (spectrum, touched neurons, bf16 survival, token readout of write directions),
  `make_patch_card`.
- CLI: `verify`, `diff`, `stack`, `audit`, `card`, `stamp`, `info`; `pack --compression`.
- Optional MCP server (`pip install "wspflow[mcp]"`, `wspflow-mcp`), compatible with mcp 1.x and 2.x.

### Changed
- `import wspflow` no longer calls `torch.set_grad_enabled(False)` globally (0.2 silently disabled autograd for the
  whole process on import). All wspflow computations use local `torch.no_grad()` scopes instead.
- Sparse deltas are applied and backed up per row/column (no full-tensor CPU copies for 1-neuron patches).
- Sparse packing now uses an exact byte-size criterion (was a fixed 25% row/col ratio); still lossless.
- `inspect_conflicts` reports exact parameter-support overlap; parameter-disjoint pairs get severity `"none"`.
- `merge_patches` keeps the storage kind of tensors present in only one patch.
- `apply_to_hf_model` and `apply_patch` share one float32 update rule, so they are bitwise identical.

### Compatibility
- Reads every 0.2 patch. Default `save_patch` output (`sparse=True`) is still format `v2`, readable by 0.2.
- Public 0.2 API kept: `validate_edit`, `scale_columns`, `scale_rows`, `project_out_direction`, `rank1_update`,
  `SparseDelta`, `WeightPatch`, `save_patch`, `load_patch`, `apply_patch`, `apply_to_hf_model`,
  `from_pretrained_patched`, `diff_state_dicts`, `RollbackHandle`, `inspect_conflicts`, `merge_patches`,
  `parse_hf_reference` (HF repo ids, `https://huggingface.co/...` incl. `/blob/` `/resolve/`, `hf://`, local paths).
