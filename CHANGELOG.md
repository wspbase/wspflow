# Changelog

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
