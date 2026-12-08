"""
Zero-gradient surgery primitives & edit guardrails.

Everything here is closed-form linear algebra on weight tensors (no autograd, no optimizers):
  validate_edit, scale_columns, scale_rows, project_out_direction, rank1_update,
  orthogonalize_direction, compile_onesided_swiglu_neuron, compile_twosided_swiglu_neuron
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

DEFAULT_BLOCKED_SUBSTRINGS = ("embed_tokens", "lm_head", "vision", "visual")
DEFAULT_BLOCKED_SUFFIXES = ("language_model.norm.weight", "model.norm.weight")


def validate_edit(
    orig: torch.Tensor,
    edited: torch.Tensor,
    name: str = "",
    allow_global_scale: bool = False,
    enforce_scope: bool = True,
) -> Dict[str, Any]:
    """Validate a proposed weight edit under WSP guardrails (scope, shape, finiteness, no global rescaling)."""
    if enforce_scope and name:
        nl = name.lower()
        for sub in DEFAULT_BLOCKED_SUBSTRINGS:
            if sub in nl:
                raise ValueError(f"Edit refused for '{name}': '{sub}' parameters are out of scope.")
        for suf in DEFAULT_BLOCKED_SUFFIXES:
            if nl.endswith(suf) or nl == suf:
                raise ValueError(f"Edit refused for '{name}': final norm '{suf}' is out of scope.")

    orig_f = orig.detach().float().cpu()
    new_f = edited.detach().float().cpu()
    if tuple(new_f.shape) != tuple(orig_f.shape):
        raise ValueError(f"Shape mismatch for '{name}': expected {tuple(orig_f.shape)}, got {tuple(new_f.shape)}")
    if not torch.isfinite(new_f).all():
        raise ValueError(f"Non-finite values (NaN/Inf) detected in '{name}'.")

    diff = new_f - orig_f
    diff_norm = float(diff.norm().item())
    orig_norm = float(orig_f.norm().item())

    if not allow_global_scale and diff_norm > 1e-8 and orig_norm > 1e-8:
        of = orig_f.flatten().double()
        nf = new_f.flatten().double()
        scale = float((nf @ of).item() / max((of @ of).item(), 1e-24))
        residual = float((nf - scale * of).norm().item())
        if abs(scale - 1.0) > 1e-6 and (residual / diff_norm) < 1e-3:
            raise ValueError(
                f"Edit refused for '{name}': uniform scalar multiplication (c={scale:.6f}) is out of scope."
            )

    return {
        "name": name,
        "shape": list(orig_f.shape),
        "numel": int(orig_f.numel()),
        "changed_elems_fp32": int((diff.abs() > 1e-7).sum().item()),
        "changed_elems_bf16": int((new_f.to(torch.bfloat16) != orig_f.to(torch.bfloat16)).sum().item()),
        "diff_l2": round(diff_norm, 6),
        "rel_l2": round(diff_norm / max(orig_norm, 1e-12), 6),
    }


def _check_2d(W: torch.Tensor, fn: str) -> torch.Tensor:
    out = W.detach().float().clone()
    if out.ndim != 2:
        raise ValueError(f"{fn} expects a 2D matrix, got shape {tuple(out.shape)}")
    return out


def scale_columns(W: torch.Tensor, col_indices: Sequence[int], alpha: float) -> torch.Tensor:
    """Scale specific input columns (e.g. MLP `down_proj[:, neuron]`) by `alpha`."""
    out = _check_2d(W, "scale_columns")
    idx = torch.as_tensor(list(col_indices), dtype=torch.long)
    out[:, idx] *= float(alpha)
    return out


def scale_rows(W: torch.Tensor, row_indices: Sequence[int], alpha: float) -> torch.Tensor:
    """Scale specific output rows of a 2D weight matrix by `alpha`."""
    out = _check_2d(W, "scale_rows")
    idx = torch.as_tensor(list(row_indices), dtype=torch.long)
    out[idx, :] *= float(alpha)
    return out


def project_out_direction(W: torch.Tensor, direction: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Rank-1 directional ablation in the output space of W [out, in]: `W - alpha * d̂ (d̂ᵀ W)`."""
    out = _check_2d(W, "project_out_direction")
    d = direction.detach().float().flatten()
    if d.shape[0] != out.shape[0]:
        raise ValueError(f"Direction length {d.shape[0]} != W.shape[0] ({out.shape[0]})")
    norm = d.norm()
    if norm < 1e-12:
        raise ValueError("Direction vector has near-zero norm.")
    d_hat = d / norm
    return out - float(alpha) * torch.outer(d_hat, d_hat @ out)


def rank1_update(W: torch.Tensor, u: torch.Tensor, v: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Surgical rank-1 update `W + alpha * u vᵀ`."""
    out = _check_2d(W, "rank1_update")
    uf = u.detach().float().flatten()
    vf = v.detach().float().flatten()
    if (uf.shape[0], vf.shape[0]) != tuple(out.shape):
        raise ValueError(f"outer(u, v) shape {(uf.shape[0], vf.shape[0])} != W shape {tuple(out.shape)}")
    return out + float(alpha) * torch.outer(uf, vf)


# ----------------------------------------------------------------------------------------------
# Orthogonalization
# ----------------------------------------------------------------------------------------------
def orthonormal_basis(vectors: torch.Tensor, dim: Optional[int] = None, rtol: Optional[float] = None) -> torch.Tensor:
    """Rank-revealing orthonormal basis Q [dim, r] (float64) of the span of `vectors`
    (rows of a [k, dim] matrix, or a single [dim] vector). Linearly dependent / zero vectors are dropped.
    `rtol` defaults to the standard matrix-rank tolerance eps(input dtype) * max(shape), so vectors that are
    dependent up to the input's rounding error (e.g. float32) are not mistaken for new directions."""
    if rtol is None:
        fdt = vectors.dtype if vectors.is_floating_point() else torch.float64
        rtol = torch.finfo(fdt).eps
    P = vectors.detach().double().cpu()
    if P.ndim == 1:
        P = P[None]
    if dim is not None and P.shape[1] != dim:
        if P.shape[0] == dim:
            P = P.T
        else:
            raise ValueError(f"protect matrix shape {tuple(P.shape)} incompatible with dimension {dim}")
    if P.numel() == 0:
        return torch.zeros(P.shape[1], 0, dtype=torch.float64)
    # Householder QR on the (k <= dim) column set, then rank detection through the SVD of R (exact & stable).
    Q, R = torch.linalg.qr(P.T, mode="reduced")
    if R.numel() == 0:
        return torch.zeros(P.shape[1], 0, dtype=torch.float64)
    Ur, S, _ = torch.linalg.svd(R)
    if S.numel() == 0 or float(S.max()) == 0.0:
        return torch.zeros(P.shape[1], 0, dtype=torch.float64)
    keep = S > float(rtol) * float(S.max()) * max(P.shape)
    return Q @ Ur[:, keep]


def orthogonalize_direction(
    vec: torch.Tensor,
    protect_matrix: torch.Tensor,
    *,
    rtol: Optional[float] = None,
) -> torch.Tensor:
    """Remove every component of `vec` lying in the span of `protect_matrix` ([k, d] rows or one [d] vector):
    returns `v - Q Qᵀ v` with Q a rank-revealing orthonormal basis (computed in float64 and applied twice —
    "twice is enough" re-orthogonalization), so `<result, p> ≈ 0` for every protected direction p.

    Typical use: keep a write direction from moving protected tokens, e.g. remove the `</tool_call>` and
    `<tool_response>` unembedding directions from a `<tool_call>` suppression direction."""
    v = vec.detach().double().cpu().flatten()
    Q = orthonormal_basis(protect_matrix, dim=v.shape[0], rtol=rtol)
    for _ in range(2):
        v = v - Q @ (Q.T @ v)
    return v.float()


# ----------------------------------------------------------------------------------------------
# SwiGLU neuron compilers
# ----------------------------------------------------------------------------------------------
def _check_swiglu(W_gate, W_up, W_down, neuron_idx, read_dir, write_dir, anchor):
    Wg, Wu, Wd = (W.detach().float().cpu().clone() for W in (W_gate, W_up, W_down))
    if Wg.ndim != 2 or Wg.shape != Wu.shape:
        raise ValueError(f"W_gate {tuple(Wg.shape)} and W_up {tuple(Wu.shape)} must both be [d_ff, d_model]")
    d_ff, d_model = Wg.shape
    if tuple(Wd.shape) != (d_model, d_ff):
        raise ValueError(f"W_down must be [d_model, d_ff] = {(d_model, d_ff)}, got {tuple(Wd.shape)}")
    if not 0 <= int(neuron_idx) < d_ff:
        raise ValueError(f"neuron_idx {neuron_idx} out of range [0, {d_ff})")
    r = read_dir.detach().double().cpu().flatten()
    w = write_dir.detach().double().cpu().flatten()
    a = anchor.detach().double().cpu().flatten()
    for nm, t in (("read_dir", r), ("write_dir", w), ("anchor", a)):
        if t.shape[0] != d_model:
            raise ValueError(f"{nm} must have length d_model={d_model}, got {t.shape[0]}")
        if not torch.isfinite(t).all():
            raise ValueError(f"{nm} contains non-finite values")
    aa = float(a @ a)
    if aa <= 0:
        raise ValueError("anchor must be non-zero")
    return Wg, Wu, Wd, int(neuron_idx), r, w, a, aa


def _prepare_read(r, a, aa, center_read, calib_inputs):
    if center_read:
        r = r - (r @ a) / aa * a
    if calib_inputs is not None:
        X = calib_inputs.detach().double().cpu()
        z = X @ r
        sd = float(z.std())
        if sd <= 0:
            raise ValueError("read_dir has zero variance on calib_inputs")
        r = r / sd
    return r


def compile_onesided_swiglu_neuron(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    neuron_idx: int,
    read_dir: torch.Tensor,
    write_dir: torch.Tensor,
    *,
    anchor: torch.Tensor,
    gamma: float = 4.0,
    offset: float = 0.0,
    scale: float = 1.0,
    protect_dirs: Optional[torch.Tensor] = None,
    center_read: bool = True,
    calib_inputs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compile a ONE-SIDED detector/suppressor into SwiGLU neuron `neuron_idx` (y = W_down (silu(W_gate x) ⊙ W_up x)).
    The neuron's previous function is overwritten — pick an idle neuron (`probe.find_idle_neurons`).

    With r = read_dir (centred so <r, anchor> = 0 when `center_read`, unit-variance on `calib_inputs` if given),
    c(x) = <x, anchor>/||anchor||² (≈ 1 for inputs near the anchor, e.g. the mean MLP input), z(x) = <r, x>:

        gate row  = gamma · (r + offset · anchor/||anchor||²)        ->  gate·x = gamma·(z + offset·c)
        up row    = anchor/||anchor||²                               ->  up·x   = c
        down col  = (scale/gamma) · w,  w = write_dir ⟂ protect_dirs

        Δy(x) = scale · c(x) · silu(gamma·(z + offset·c)) / gamma · w   ≈  scale · ReLU(z + offset) · w   (c≈1)

    i.e. the neuron writes `w` only when the detector score exceeds `-offset`; below threshold it writes at
    most 0.2785·scale/gamma·|w| (SiLU's minimum), so it can push in one direction only.
    Returns float32 copies `(W_gate_new, W_up_new, W_down_new)`.
    """
    Wg, Wu, Wd, j, r, w, a, aa = _check_swiglu(W_gate, W_up, W_down, neuron_idx, read_dir, write_dir, anchor)
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    r = _prepare_read(r, a, aa, center_read, calib_inputs)
    if protect_dirs is not None:
        w = orthogonalize_direction(w, protect_dirs).double()
    Wg[j] = (gamma * (r + offset * a / aa)).float()
    Wu[j] = (a / aa).float()
    Wd[:, j] = (scale / gamma * w).float()
    return Wg, Wu, Wd


def compile_twosided_swiglu_neuron(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    neuron_idx: int,
    read_dir: torch.Tensor,
    write_dir: torch.Tensor,
    *,
    anchor: torch.Tensor,
    gamma: float = 4.0,
    offset: float = 0.0,
    scale: float = 1.0,
    protect_dirs: Optional[torch.Tensor] = None,
    center_read: bool = True,
    calib_inputs: Optional[torch.Tensor] = None,
    act_fn: Callable[[torch.Tensor], torch.Tensor] = F.silu,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compile a TWO-SIDED (linear) residual-stream readout into SwiGLU neuron `neuron_idx`:

        gate row  = gamma · anchor/||anchor||²                  ->  gate·x = gamma·c   (act(gamma) is ~linear regime)
        up row    = (r + offset · anchor/||anchor||²) / act(gamma)
        down col  = scale · w,  w = write_dir ⟂ protect_dirs

        Δy(x) = scale · act(gamma·c)/act(gamma) · (z + offset·c) · w   =  scale · (z + offset) · w   exactly when c(x)=1

    so the neuron adds a signed, linear `scale·(z+offset)` along `w` (pushes both ways).
    `act_fn` must match the MLP's gate activation (SiLU for Llama/Qwen/Mistral; GELU-tanh for Gemma).
    Returns float32 copies `(W_gate_new, W_up_new, W_down_new)`.
    """
    Wg, Wu, Wd, j, r, w, a, aa = _check_swiglu(W_gate, W_up, W_down, neuron_idx, read_dir, write_dir, anchor)
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    act_g = float(act_fn(torch.tensor(float(gamma), dtype=torch.float64)))
    if abs(act_g) < 1e-6:
        raise ValueError("act_fn(gamma) is ~0; choose a larger gamma")
    r = _prepare_read(r, a, aa, center_read, calib_inputs)
    if protect_dirs is not None:
        w = orthogonalize_direction(w, protect_dirs).double()
    Wg[j] = (gamma * a / aa).float()
    Wu[j] = ((r + offset * a / aa) / act_g).float()
    Wd[:, j] = (scale * w).float()
    return Wg, Wu, Wd
