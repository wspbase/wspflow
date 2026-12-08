"""
Mechanistic localization helpers and an exact CPU simulator for last-layer MLP edits (all zero-gradient).

  locate_backbone / locate_layers        architecture-agnostic access (Qwen3.5 GDN+attention, Qwen2/3, Llama, Gemma, Mistral)
  capture_decision_activations           VRAM-safe per-layer captures at the decision token (backbone only, no vocab logits)
  find_idle_neurons                      least-used MLP neurons ("free surgical slots")
  diff_of_means_direction / shrinkage_lda_direction       closed-form readout directions
  token_write_direction                  pre-norm residual direction that moves one token's logit (protected tokens projected out)
  direct_logit_attribution / neuron_logit_attribution    exact component- and neuron-level DLA
  simulate_last_layer_mlp                exact fp32 simulation of edits to the final layer's SwiGLU MLP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .surgery import orthogonalize_direction

_BACKBONE_PATHS = (
    ("model", "language_model"),
    ("language_model", "model"),
    ("model", "text_model"),
    ("model",),
    ("language_model",),
    ("transformer",),
    ("gpt_neox",),
    (),
)
_LAYER_ATTRS = ("layers", "h", "blocks")


def _get_path(obj, path):
    for a in path:
        obj = getattr(obj, a, None)
        if obj is None:
            return None
    return obj


def _layers_of(mod) -> Optional[nn.ModuleList]:
    for a in _LAYER_ATTRS:
        v = getattr(mod, a, None)
        if isinstance(v, nn.ModuleList) and len(v) > 0:
            return v
    return None


def locate_backbone(model: nn.Module) -> nn.Module:
    """Return the decoder stack module (the one owning `.layers` and producing `last_hidden_state`)."""
    for path in _BACKBONE_PATHS:
        m = _get_path(model, path)
        if isinstance(m, nn.Module) and _layers_of(m) is not None:
            return m
    raise RuntimeError("Could not locate the transformer backbone (no module with a non-empty `.layers` ModuleList).")


@dataclass
class LayerInfo:
    index: int
    prefix: str                 # parameter-name prefix, e.g. "model.layers.23"
    module: nn.Module
    kind: str                   # "full_attention" | "linear_attention" | "other"
    mixer_name: Optional[str]   # "self_attn" | "linear_attn" | ...
    mixer: Optional[nn.Module]
    mlp: Optional[nn.Module]
    mlp_norm: Optional[nn.Module]
    gate_proj: Optional[nn.Module]
    up_proj: Optional[nn.Module]
    down_proj: Optional[nn.Module]

    def param_name(self, suffix: str) -> str:
        return f"{self.prefix}.{suffix}" if self.prefix else suffix


def locate_layers(model: nn.Module) -> List[LayerInfo]:
    """Describe every decoder layer: token mixer (full attention vs. linear attention / Gated DeltaNet),
    MLP and its projections, and the MLP input norm. Works for Qwen3.5, Qwen2/3, Llama, Gemma, Mistral."""
    backbone = locate_backbone(model)
    layers = _layers_of(backbone)
    names = {id(m): n for n, m in model.named_modules()}
    out = []
    for i, layer in enumerate(layers):
        mixer_name, mixer, kind = None, None, "other"
        for nm, k in (("self_attn", "full_attention"), ("linear_attn", "linear_attention"), ("attention", "full_attention"),
                      ("attn", "full_attention"), ("mixer", "linear_attention"), ("mamba", "linear_attention")):
            if isinstance(getattr(layer, nm, None), nn.Module):
                mixer_name, mixer, kind = nm, getattr(layer, nm), k
                break
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        mlp_norm = None
        for nm in ("pre_feedforward_layernorm", "post_attention_layernorm", "ffn_norm", "ln_2"):
            if isinstance(getattr(layer, nm, None), nn.Module):
                mlp_norm = getattr(layer, nm)
                break
        proj = {nm: getattr(mlp, nm, None) if mlp is not None else None for nm in ("gate_proj", "up_proj", "down_proj")}
        out.append(LayerInfo(i, names.get(id(layer), ""), layer, kind, mixer_name, mixer, mlp, mlp_norm,
                             proj["gate_proj"], proj["up_proj"], proj["down_proj"]))
    return out


def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def _encode(tokenizer, p) -> List[int]:
    if isinstance(p, (list, tuple)) and (not p or isinstance(p[0], int)):
        return list(p)
    if torch.is_tensor(p):
        return p.flatten().tolist()
    if tokenizer is None:
        raise ValueError("A tokenizer is required for string prompts")
    return list(tokenizer.encode(p, add_special_tokens=False))


@torch.no_grad()
def capture_decision_activations(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[Union[str, Sequence[int]]],
    *,
    layers: Optional[Sequence[int]] = None,
    capture_mlp_in: bool = True,
    capture_mlp_out: bool = False,
    capture_attn_out: bool = False,
    capture_resid: bool = True,
    capture_resid_mid: bool = False,
    capture_mlp_x: bool = False,
    max_tokens: int = 2800,
    position: int = -1,
) -> Dict[str, Any]:
    """
    Run the backbone (never the full-vocab head) one prompt at a time under `torch.no_grad()` and record, at the
    decision token (`position`, default last), per selected layer:

      resid      [N, L, d]     layer output residual stream                       (capture_resid)
      resid_mid  [N, L, d]     residual entering the MLP sub-block                  (capture_resid_mid)
      mlp_x      [N, L, d]     normalized MLP input (what gate/up read)             (capture_mlp_x)
      mlp_in     [N, L, d_ff]  neuron activations = input of down_proj              (capture_mlp_in)
      mlp_out    [N, L, d]     MLP output                                           (capture_mlp_out)
      attn_out   [N, L, d]     token-mixer (attention / GDN) output                 (capture_attn_out)
      final      [N, d]        final-normed hidden state (logits = lm_head(final))

    Prompts longer than `max_tokens` are left-truncated (the decision token is kept) and flagged.
    Strings are tokenized with `add_special_tokens=False` (pass chat-templated text).
    """
    infos = locate_layers(model)
    backbone = locate_backbone(model)
    sel = list(range(len(infos))) if layers is None else [int(i) % len(infos) for i in layers]
    device = next(model.parameters()).device
    want = {"resid": capture_resid, "resid_mid": capture_resid_mid, "mlp_x": capture_mlp_x,
            "mlp_in": capture_mlp_in, "mlp_out": capture_mlp_out, "attn_out": capture_attn_out}
    store: Dict[str, Dict[int, torch.Tensor]] = {k: {} for k, v in want.items() if v}
    pos_ref = {"p": position}

    def grab(t: torch.Tensor) -> torch.Tensor:
        return t[0, pos_ref["p"]].detach().float().cpu()

    hooks = []
    try:
        for li in sel:
            info = infos[li]

            def mk_out(key, l=li):
                def fn(_m, _i, out):
                    store[key][l] = grab(_first(out))
                return fn

            def mk_pre(key, l=li):
                def fn(_m, inp):
                    store[key][l] = grab(_first(inp))
                return fn

            if want["resid"]:
                hooks.append(info.module.register_forward_hook(mk_out("resid")))
            if want["resid_mid"]:
                if info.mlp_norm is None:
                    raise RuntimeError(f"layer {li}: no MLP input norm found for resid_mid capture")
                hooks.append(info.mlp_norm.register_forward_pre_hook(mk_pre("resid_mid")))
            if want["mlp_x"]:
                hooks.append(info.mlp.register_forward_pre_hook(mk_pre("mlp_x")))
            if want["mlp_in"]:
                if info.down_proj is None:
                    raise RuntimeError(f"layer {li}: MLP has no down_proj")
                hooks.append(info.down_proj.register_forward_pre_hook(mk_pre("mlp_in")))
            if want["mlp_out"]:
                hooks.append(info.mlp.register_forward_hook(mk_out("mlp_out")))
            if want["attn_out"]:
                if info.mixer is None:
                    raise RuntimeError(f"layer {li}: no token mixer found")
                hooks.append(info.mixer.register_forward_hook(mk_out("attn_out")))

        rows: Dict[str, List[torch.Tensor]] = {k: [] for k in store}
        finals, n_tokens, truncated = [], [], []
        for p in prompts:
            ids = _encode(tokenizer, p)
            trunc = len(ids) > max_tokens
            if trunc:
                ids = ids[-max_tokens:]
            for k in store:
                store[k].clear()
            out = backbone(input_ids=torch.tensor([ids], device=device), use_cache=False)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else _first(out)
            finals.append(hs[0, position].detach().float().cpu())
            for k in store:
                rows[k].append(torch.stack([store[k][l] for l in sel]))
            n_tokens.append(len(ids))
            truncated.append(trunc)
    finally:
        for h in hooks:
            h.remove()

    res: Dict[str, Any] = {k: torch.stack(v) for k, v in rows.items()}
    res.update({"final": torch.stack(finals), "layers": sel, "n_tokens": n_tokens, "truncated": truncated})
    return res


def find_idle_neurons(
    mlp_in_acts: torch.Tensor,
    top_k: int = 10,
    *,
    w_down: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
    rank_by: str = "max",
    active_threshold: float = 0.1,
    layers: Optional[Sequence[int]] = None,
) -> Union[List[Dict[str, float]], Dict[int, List[Dict[str, float]]]]:
    """
    Rank the least-used MLP neurons from neuron activations [N, d_ff] (one layer) or [N, L, d_ff] (many layers).

    usage[n, j] = |a[n, j]|, or |a[n, j]|·||W_down[:, j]|| when `w_down` is given (actual write magnitude).
    Per neuron: max_abs, rms, mean_abs, active_frac = P(usage > active_threshold · layer RMS usage).
    `rank_by="max"` (default, conservative: a slot is idle only if it never fires strongly — protects rare
    feature neurons) or "rms". Returns the `top_k` idlest neurons (per layer for 3D input).
    """
    A = mlp_in_acts.detach().float().cpu()
    if A.ndim == 3:
        L = A.shape[1]
        wds = w_down if isinstance(w_down, (list, tuple)) else [w_down] * L
        ids = list(layers) if layers is not None else list(range(L))
        return {ids[l]: find_idle_neurons(A[:, l], top_k, w_down=wds[l], rank_by=rank_by,
                                          active_threshold=active_threshold) for l in range(L)}
    if A.ndim != 2:
        raise ValueError(f"mlp_in_acts must be [N, d_ff] or [N, L, d_ff], got {tuple(A.shape)}")
    U = A.abs()
    if w_down is not None:
        cn = w_down.detach().float().cpu().norm(dim=0)
        if cn.shape[0] != U.shape[1]:
            raise ValueError("w_down must be [d_model, d_ff] matching the activation width")
        U = U * cn
    layer_rms = float(U.pow(2).mean().sqrt())
    stats = {
        "max_abs": U.max(dim=0).values,
        "rms": U.pow(2).mean(dim=0).sqrt(),
        "mean_abs": U.mean(dim=0),
        "active_frac": (U > active_threshold * layer_rms).float().mean(dim=0),
    }
    if rank_by not in ("max", "rms"):
        raise ValueError("rank_by must be 'max' or 'rms'")
    primary = stats["max_abs"] if rank_by == "max" else stats["rms"]
    secondary = stats["rms"] if rank_by == "max" else stats["max_abs"]
    order = sorted(range(U.shape[1]), key=lambda j: (float(primary[j]), float(secondary[j])))[: int(top_k)]
    return [{"neuron": j, **{k: float(v[j]) for k, v in stats.items()}} for j in order]


def diff_of_means_direction(X_pos: torch.Tensor, X_neg: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """μ_pos − μ_neg (unit-norm if `normalize`). Closed form."""
    d = X_pos.detach().double().mean(0) - X_neg.detach().double().mean(0)
    if normalize:
        n = float(d.norm())
        if n == 0:
            raise ValueError("class means are identical")
        d = d / n
    return d.float()


def shrinkage_lda_direction(X_pos: torch.Tensor, X_neg: torch.Tensor, lam: float = 10.0, normalize: bool = True) -> torch.Tensor:
    """Closed-form shrinkage LDA: (S_w + lam·tr(S_w)/d·I)⁻¹ (μ_pos − μ_neg), S_w the pooled within-class covariance.
    lam → ∞ recovers the diff-of-means direction; lam → 0 the Fisher direction. No iterative fitting."""
    Xp, Xn = X_pos.detach().double().cpu(), X_neg.detach().double().cpu()
    mp, mn = Xp.mean(0), Xn.mean(0)
    Xc = torch.cat([Xp - mp, Xn - mn])
    d = Xc.shape[1]
    S = Xc.T @ Xc / max(Xc.shape[0], 1)
    diff = mp - mn
    if lam > 0:
        tr = float(torch.trace(S)) / d
        w = torch.linalg.solve(S + lam * (tr if tr > 0 else 1.0) * torch.eye(d, dtype=torch.float64), diff)
    else:
        w = torch.linalg.pinv(S) @ diff
    if normalize:
        n = float(w.norm())
        if n == 0:
            raise ValueError("degenerate LDA direction")
        w = w / n
    return w.float()


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x.pow(2).mean(-1, keepdim=True).add(eps).sqrt()


def _gain(norm_weight: Optional[torch.Tensor], qwen35_norm: bool, d: int) -> torch.Tensor:
    if norm_weight is None:
        return torch.ones(d, dtype=torch.float64)
    w = norm_weight.detach().double().cpu()
    return 1.0 + w if qwen35_norm else w


def token_write_direction(
    W_unembed: torch.Tensor,
    target_id: int,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    qwen35_norm: bool = True,
    protect_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Unit pre-final-norm residual direction that raises `target_id`'s logit (g ⊙ E[target], g the final-norm gain),
    with the logit directions of `protect_ids` projected out so writing along it leaves those tokens' logits
    unchanged (to first order). Negate it to suppress the token."""
    E = W_unembed
    g = _gain(norm_weight, qwen35_norm, E.shape[1])
    v = g * E[int(target_id)].detach().double().cpu()
    if protect_ids:
        P = torch.stack([g * E[int(i)].detach().double().cpu() for i in protect_ids])
        v = orthogonalize_direction(v, P).double()
    n = float(v.norm())
    if n == 0:
        raise ValueError("token direction vanished after protection")
    return (v / n).float()


def direct_logit_attribution(
    component_acts: Union[Mapping[str, torch.Tensor], torch.Tensor],
    unembed_diff: torch.Tensor,
    norm_gain: Optional[torch.Tensor] = None,
    *,
    final_rms: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Exact direct logit attribution through a frozen final RMSNorm.

    component_acts: {name: [N, d] or [d]} (or a [C, N, d] tensor) whose sum is the final pre-norm residual
                    (embedding + every attention/mixer output + every MLP output).
    unembed_diff:   [d] (e.g. E[a] − E[b]) or [K, d] directions.
    norm_gain:      effective final-norm gain (Qwen3.5/Gemma: 1 + w; Llama/Qwen2: w). Default 1.
    contribution_c = <comp_c ⊙ g / rms(r), u>, with rms of the total residual r (or `final_rms`), so
    Σ_c contribution_c == <RMSNorm(r), u> exactly (the identity is returned as `total`).
    """
    if torch.is_tensor(component_acts):
        comps = {str(i): component_acts[i] for i in range(component_acts.shape[0])}
    else:
        comps = dict(component_acts)
    if not comps:
        raise ValueError("no components given")
    C = {k: v.detach().double().cpu() for k, v in comps.items()}
    squeeze = next(iter(C.values())).ndim == 1
    if squeeze:
        C = {k: v[None] for k, v in C.items()}
    r = sum(C.values())
    d = r.shape[-1]
    g = torch.ones(d, dtype=torch.float64) if norm_gain is None else norm_gain.detach().double().cpu()
    rms = final_rms.detach().double().cpu().reshape(-1, 1) if final_rms is not None else _rms(r, eps)
    u = unembed_diff.detach().double().cpu()
    U = u.T if u.ndim == 2 else u
    contrib = {k: ((v * g / rms) @ U) for k, v in C.items()}
    total = sum(contrib.values())
    if squeeze:
        contrib = {k: v[0] for k, v in contrib.items()}
        total = total[0]
    ranking = sorted(contrib, key=lambda k: -float(contrib[k].abs().mean()))
    return {"contributions": {k: v.float() for k, v in contrib.items()}, "total": total.float(),
            "rms": rms.flatten().float(), "ranking": ranking}


def neuron_logit_attribution(
    neuron_acts: torch.Tensor,
    W_down: torch.Tensor,
    unembed_diff: torch.Tensor,
    norm_gain: Optional[torch.Tensor] = None,
    *,
    final_rms: torch.Tensor,
) -> torch.Tensor:
    """Neuron-level DLA [N, d_ff]: a[n, j] · <W_down[:, j] ⊙ g, u> / rms[n]. Sums over j to the MLP's
    contribution in `direct_logit_attribution` (bias-free MLPs)."""
    A = neuron_acts.detach().double().cpu()
    Wd = W_down.detach().double().cpu()
    g = torch.ones(Wd.shape[0], dtype=torch.float64) if norm_gain is None else norm_gain.detach().double().cpu()
    per_neuron = (Wd * g[:, None]).T @ unembed_diff.detach().double().cpu()  # [d_ff]
    return (A * per_neuron / final_rms.detach().double().cpu().reshape(-1, 1)).float()


@torch.no_grad()
def simulate_last_layer_mlp(
    resid_in: torch.Tensor,
    mlp_in_orig: torch.Tensor,
    W_gate_new: torch.Tensor,
    W_up_new: torch.Tensor,
    W_down_new: torch.Tensor,
    W_down_orig: torch.Tensor,
    norm_weight: torch.Tensor,
    W_unembed_rows: torch.Tensor,
    rms_eps: float = 1e-6,
    qwen35_norm: bool = True,
    *,
    mlp_x: Optional[torch.Tensor] = None,
    mlp_norm_weight: Optional[torch.Tensor] = None,
    neurons: Optional[Sequence[int]] = None,
    W_gate_orig: Optional[torch.Tensor] = None,
    W_up_orig: Optional[torch.Tensor] = None,
    act_fn: Callable[[torch.Tensor], torch.Tensor] = F.silu,
    token_ids: Optional[Sequence[int]] = None,
    vocab_chunk: int = 16384,
) -> Dict[str, Any]:
    """
    Exact fp32 CPU simulation of an edit to the LAST layer's SwiGLU MLP at captured positions. Because the last MLP
    is position-wise and nothing but the final norm and the unembedding follows it, the edited logits are exact.

    resid_in     [N, d]      residual entering the last MLP sub-block (`capture_decision_activations(..., capture_resid_mid=True)`)
    mlp_in_orig  [N, d_ff]   original neuron activations (captured `mlp_in`) — unchanged neurons keep these exact values
    mlp_x        [N, d]      normalized MLP input (captured `mlp_x`); or pass `mlp_norm_weight` to compute it from resid_in
    norm_weight  [d]         FINAL norm weight (`qwen35_norm=True` => gain 1+w, else w)
    W_unembed_rows [K, d]    unembedding rows to score; with `token_ids`, pass the FULL unembedding to also get exact
                             log-probs of those tokens (vocab log-sum-exp computed in chunks)
    Changed neurons = columns where W_down_new != W_down_orig, ∪ `neurons`, ∪ rows where gate/up differ from
    `W_gate_orig`/`W_up_orig` (give these or `neurons` for gate/up-only edits).
    Δresid = Σ_{j changed} (a_new_j · W_down_new[:, j] − a_orig_j · W_down_orig[:, j]).
    """
    r = resid_in.detach().float().cpu()
    a0 = mlp_in_orig.detach().float().cpu()
    Wdn, Wdo = W_down_new.detach().float().cpu(), W_down_orig.detach().float().cpu()
    if mlp_x is None:
        if mlp_norm_weight is None:
            raise ValueError("pass mlp_x (captured normalized MLP input) or mlp_norm_weight")
        x = (r.double() / _rms(r.double(), rms_eps) * _gain(mlp_norm_weight, qwen35_norm, r.shape[1])).float()
    else:
        x = mlp_x.detach().float().cpu()
    changed = set((Wdn != Wdo).any(dim=0).nonzero().flatten().tolist())
    if neurons is not None:
        changed |= {int(j) for j in neurons}
    Wgn, Wun = W_gate_new.detach().float().cpu(), W_up_new.detach().float().cpu()
    if W_gate_orig is not None:
        changed |= set((Wgn != W_gate_orig.detach().float().cpu()).any(dim=1).nonzero().flatten().tolist())
    if W_up_orig is not None:
        changed |= set((Wun != W_up_orig.detach().float().cpu()).any(dim=1).nonzero().flatten().tolist())
    J = torch.tensor(sorted(changed), dtype=torch.long)

    h_orig = r + a0 @ Wdo.T
    if J.numel():
        a_new_J = act_fn(x @ Wgn[J].T) * (x @ Wun[J].T)
        h_new = h_orig + a_new_J @ Wdn[:, J].T - a0[:, J] @ Wdo[:, J].T
    else:
        a_new_J = torch.zeros(r.shape[0], 0)
        h_new = h_orig.clone()

    g = _gain(norm_weight, qwen35_norm, r.shape[1]).float()
    E = W_unembed_rows.detach()

    def normed(h):
        return (h.double() / _rms(h.double(), rms_eps)).float() * g

    hn_o, hn_n = normed(h_orig), normed(h_new)
    out: Dict[str, Any] = {"changed_neurons": J.tolist(), "neuron_acts_new": a_new_J, "resid_orig": h_orig, "resid_new": h_new}
    if token_ids is None:
        lo, ln = hn_o @ E.float().T, hn_n @ E.float().T
        out.update({"logits_orig": lo, "logits_new": ln, "delta_logits": ln - lo})
        return out
    ids = torch.as_tensor(list(token_ids), dtype=torch.long)
    lse_o = torch.full((r.shape[0],), float("-inf"))
    lse_n = lse_o.clone()
    for s in range(0, E.shape[0], vocab_chunk):
        Ec = E[s: s + vocab_chunk].float()
        lse_o = torch.logaddexp(lse_o, torch.logsumexp(hn_o @ Ec.T, dim=-1))
        lse_n = torch.logaddexp(lse_n, torch.logsumexp(hn_n @ Ec.T, dim=-1))
    Et = E[ids].float()
    lo, ln = hn_o @ Et.T, hn_n @ Et.T
    out.update({"logits_orig": lo, "logits_new": ln, "delta_logits": ln - lo,
                "logprobs_orig": lo - lse_o[:, None], "logprobs_new": ln - lse_n[:, None]})
    out["delta_logprobs"] = out["logprobs_new"] - out["logprobs_orig"]
    return out
