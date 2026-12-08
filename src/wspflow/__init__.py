"""
wspflow — zero-gradient Weight-Space Programming (WSP) toolkit.

Compact sparse / low-rank `.safetensors` patches, shard-level HF apply, header-only verification,
closed-form neuron compilers, mechanistic probes with an exact last-layer simulator, hook-based causal tests,
conflict-aware merging, and patch audits. No autograd, no optimizers.

Optional extras are imported lazily: `transformers` (loaders), `mcp` (MCP server).
"""

__version__ = "0.3.0"

from .surgery import (
    validate_edit,
    scale_columns,
    scale_rows,
    project_out_direction,
    rank1_update,
    orthonormal_basis,
    orthogonalize_direction,
    compile_onesided_swiglu_neuron,
    compile_twosided_swiglu_neuron,
)
from .patch import (
    SparseDelta,
    LowRankDelta,
    WeightPatch,
    RollbackHandle,
    encode_delta,
    save_patch,
    load_patch,
    apply_patch,
    patched,
    verify_patch,
    diff_checkpoints,
    stamp_patch,
    apply_to_hf_model,
    from_pretrained_patched,
    diff_state_dicts,
    parse_hf_reference,
)
from .merge import (
    inspect_conflicts,
    merge_patches,
    stack_patches,
    bisect_patches,
)
from .probe import (
    LayerInfo,
    locate_backbone,
    locate_layers,
    capture_decision_activations,
    find_idle_neurons,
    diff_of_means_direction,
    shrinkage_lda_direction,
    token_write_direction,
    direct_logit_attribution,
    neuron_logit_attribution,
    simulate_last_layer_mlp,
)
from .causal import (
    hook_ablate_neurons,
    hook_mean_ablate,
    evaluate_guard_ppl,
    paired_group_bootstrap,
    pareto_front,
    sweep_alpha,
)
from .audit import (
    fingerprint_patch,
    token_readout,
    make_patch_card,
)

__all__ = [
    "__version__",
    # surgery
    "validate_edit", "scale_columns", "scale_rows", "project_out_direction", "rank1_update",
    "orthonormal_basis", "orthogonalize_direction", "compile_onesided_swiglu_neuron", "compile_twosided_swiglu_neuron",
    # patch
    "SparseDelta", "LowRankDelta", "WeightPatch", "RollbackHandle", "encode_delta", "save_patch", "load_patch",
    "apply_patch", "patched", "verify_patch", "diff_checkpoints", "stamp_patch", "apply_to_hf_model",
    "from_pretrained_patched", "diff_state_dicts", "parse_hf_reference",
    # merge
    "inspect_conflicts", "merge_patches", "stack_patches", "bisect_patches",
    # probe
    "LayerInfo", "locate_backbone", "locate_layers", "capture_decision_activations", "find_idle_neurons",
    "diff_of_means_direction", "shrinkage_lda_direction", "token_write_direction", "direct_logit_attribution",
    "neuron_logit_attribution", "simulate_last_layer_mlp",
    # causal
    "hook_ablate_neurons", "hook_mean_ablate", "evaluate_guard_ppl", "paired_group_bootstrap", "pareto_front", "sweep_alpha",
    # audit
    "fingerprint_patch", "token_readout", "make_patch_card",
]
