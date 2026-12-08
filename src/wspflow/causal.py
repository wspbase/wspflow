"""
Hook-only causal verification, guard perplexity, paired group bootstrap and dose-response sweeps.

Nothing here modifies weights permanently: hooks are removed on context exit and `sweep_alpha` applies each
strength inside `patched(...)` (bit-exact rollback).
"""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .probe import locate_backbone, locate_layers


def _replace_first(out, new):
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    if isinstance(out, list):
        return [new] + list(out[1:])
    return new


@contextmanager
def hook_ablate_neurons(
    model: nn.Module,
    layer_idx: int,
    neuron_indices: Sequence[int],
    alpha: float = 0.0,
    *,
    token_pos: Optional[int] = None,
):
    """Scale MLP neuron activations (the input of `down_proj`) of one layer by `alpha` (0 = zero-ablation) via a
    forward pre-hook — equivalent to `scale_columns(down_proj, neurons, alpha)` but non-destructive.
    `token_pos=None` ablates every position; an int only that position."""
    info = locate_layers(model)[layer_idx]
    if info.down_proj is None:
        raise RuntimeError(f"layer {layer_idx} has no MLP down_proj")
    idx = torch.as_tensor(list(neuron_indices), dtype=torch.long)

    def pre(_m, args):
        x = args[0].clone()
        ii = idx.to(x.device)
        if token_pos is None:
            x[..., ii] = x[..., ii] * alpha
        else:
            x[..., token_pos, ii] = x[..., token_pos, ii] * alpha
        return (x,) + tuple(args[1:])

    h = info.down_proj.register_forward_pre_hook(pre)
    try:
        yield h
    finally:
        h.remove()


@contextmanager
def hook_mean_ablate(
    model: nn.Module,
    module: Union[nn.Module, str],
    mean_vec: torch.Tensor,
    token_pos: Optional[int] = -1,
):
    """Replace a module's output (first element if it returns a tuple) with `mean_vec` at `token_pos`
    (None = all positions). `module` may be a submodule or its dotted name."""
    mod = model.get_submodule(module) if isinstance(module, str) else module

    def fwd(_m, _i, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        t = t.clone()
        mv = mean_vec.to(device=t.device, dtype=t.dtype)
        if token_pos is None:
            t[...] = mv
        else:
            t[..., token_pos, :] = mv
        return _replace_first(out, t)

    h = mod.register_forward_hook(fwd)
    try:
        yield h
    finally:
        h.remove()


def _guard_pair(item: Any) -> Tuple[str, str, str]:
    if isinstance(item, (tuple, list)):
        return str(len(item)), item[0], item[1]
    if "prompt" in item and ("reference" in item or "completion" in item):
        return item.get("id", ""), item["prompt"], item.get("reference", item.get("completion"))
    if "text" in item:
        return item.get("id", ""), "", item["text"]
    raise ValueError("guard items need 'prompt' + 'reference'/'completion', or 'text', or (prompt, reference) tuples")


@torch.no_grad()
def evaluate_guard_ppl(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Any],
    *,
    chat: bool = True,
    enable_thinking: bool = False,
    end_token: Optional[str] = "auto",
    max_tokens: int = 4096,
    chunk: int = 128,
) -> Dict[str, Any]:
    """
    Token-weighted NLL / perplexity of reference completions given prompts (general-capability guard).

    Each item: {"prompt", "reference"} (or "completion"), {"text"} (score all tokens after the first), or a tuple.
    With `chat=True` and a chat template, the prompt is rendered as a user turn with the generation prompt
    (`enable_thinking` forwarded when supported) and the reference is followed by `end_token`
    ("auto": the tokenizer's eos token). Token ids are prompt_ids + completion_ids.

    VRAM-safe: the backbone runs once per item and the vocabulary projection is applied ONLY to positions that
    predict reference tokens, `chunk` positions at a time (never a [T, vocab] tensor for the whole sequence).
    """
    backbone = locate_backbone(model)
    head = model.get_output_embeddings()
    if head is None:
        raise RuntimeError("model has no output embeddings (lm_head)")
    device = next(model.parameters()).device
    eos = (tokenizer.eos_token or "") if end_token == "auto" else (end_token or "")
    total_nll, total_tok, per_item = 0.0, 0, []
    for it in items:
        iid, prompt, ref = _guard_pair(it)
        if prompt and chat and getattr(tokenizer, "chat_template", None):
            msgs = [{"role": "user", "content": prompt}]
            try:
                ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
            except TypeError:
                ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            ptxt = prompt
        p_ids = list(tokenizer.encode(ptxt, add_special_tokens=False)) if ptxt else []
        c_ids = list(tokenizer.encode(ref + (eos if prompt else ""), add_special_tokens=False))
        if not p_ids:  # plain text: first token is context only
            p_ids, c_ids = c_ids[:1], c_ids[1:]
        ids = (p_ids + c_ids)[-max_tokens:]
        n_c = min(len(c_ids), len(ids) - 1)
        if n_c <= 0:
            continue
        out = backbone(input_ids=torch.tensor([ids], device=device), use_cache=False)
        hs = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[0]
        T = len(ids)
        pos = torch.arange(T - 1 - n_c, T - 1, device=device)
        tgt = torch.tensor(ids[T - n_c:], device=device)
        nll = 0.0
        for s in range(0, n_c, chunk):
            lg = head(hs[pos[s: s + chunk]]).float()
            nll += float(-(torch.log_softmax(lg, -1).gather(-1, tgt[s: s + chunk, None])).sum())
        total_nll += nll
        total_tok += n_c
        per_item.append({"id": iid, "tokens": n_c, "nll": nll / n_c})
    tok_nll = total_nll / max(total_tok, 1)
    return {"n_items": len(per_item), "total_tokens": total_tok, "token_nll": tok_nll,
            "ppl": math.exp(min(tok_nll, 50.0)), "per_item": per_item}


def _call_metric(fn: Callable, scores: np.ndarray, idx: np.ndarray) -> float:
    return float(fn(scores, idx) if _n_args(fn) >= 2 else fn(scores))


def _n_args(fn: Callable) -> int:
    try:
        ps = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 1
    if any(p.kind == p.VAR_POSITIONAL for p in ps):
        return 2
    return sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty for p in ps)


def paired_group_bootstrap(
    orig_scores: Sequence[float],
    edit_scores: Sequence[float],
    group_keys: Sequence[Any],
    metric_fn: Callable = np.mean,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired cluster bootstrap of `metric(edit) − metric(orig)`, resampling whole groups (e.g. all variants of one
    source question) with replacement, so correlated items do not inflate significance.

    metric_fn(scores) or metric_fn(scores, idx) — `idx` are the resampled item indices (use them to index labels,
    e.g. `lambda s, i: roc_auc_score(y[i], s)`). Resamples where the metric raises ValueError (e.g. one class only)
    are skipped and counted. Returns mean_diff (observed), se, ci95 (percentile), z_score, p_value (normal approx.).
    """
    o = np.asarray(orig_scores, dtype=float)
    e = np.asarray(edit_scores, dtype=float)
    g = np.asarray(group_keys)
    if not (len(o) == len(e) == len(g)):
        raise ValueError("orig_scores, edit_scores and group_keys must have equal length")
    all_idx = np.arange(len(o))
    observed = _call_metric(metric_fn, e, all_idx) - _call_metric(metric_fn, o, all_idx)
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    diffs, skipped = [], 0
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        try:
            diffs.append(_call_metric(metric_fn, e[idx], idx) - _call_metric(metric_fn, o[idx], idx))
        except ValueError:
            skipped += 1
    if len(diffs) < 2:
        raise ValueError("too few valid bootstrap resamples")
    d = np.asarray(diffs)
    se = float(d.std(ddof=1))
    z = observed / se if se > 0 else (math.inf if observed else 0.0)
    p = math.erfc(abs(z) / math.sqrt(2)) if math.isfinite(z) else 0.0
    return {"mean_diff": float(observed), "boot_mean": float(d.mean()), "se": se,
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "z_score": float(z), "p_value": float(p), "n_groups": int(len(uniq)),
            "n_boot": int(len(d)), "n_skipped": skipped}


# ----------------------------------------------------------------------------------------------
# Dose-response sweep with Pareto selection
# ----------------------------------------------------------------------------------------------
def pareto_front(rows: Sequence[Mapping[str, float]], objectives: Mapping[str, str]) -> List[int]:
    """Indices of non-dominated rows. `objectives`: {metric: "max" | "min"}."""
    sign = {k: (1.0 if v == "max" else -1.0) for k, v in objectives.items()}
    for k, v in objectives.items():
        if v not in ("max", "min"):
            raise ValueError(f"objective for {k} must be 'max' or 'min'")
    vals = [[sign[k] * float(r[k]) for k in objectives] for r in rows]
    front = []
    for i, a in enumerate(vals):
        dominated = any(all(b[t] >= a[t] for t in range(len(a))) and any(b[t] > a[t] for t in range(len(a)))
                        for j, b in enumerate(vals) if j != i)
        if not dominated:
            front.append(i)
    return front


def sweep_alpha(
    model: nn.Module,
    patch: Any,
    metrics: Mapping[str, Callable[[nn.Module], float]],
    alphas: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25),
    *,
    objectives: Optional[Mapping[str, str]] = None,
    constraints: Optional[Mapping[str, Tuple[str, float]]] = None,
    select: Optional[str] = None,
    include_baseline: bool = True,
) -> Dict[str, Any]:
    """
    Dose-response sweep: for each alpha, apply `alpha·ΔW` inside `patched(...)` (bit-exact rollback), evaluate
    every metric (`fn(model) -> float`), and record how many weights effectively changed in the model's dtype
    (`effective_changed`: small alphas can round away entirely in bf16).

    objectives  {metric: "max"|"min"} -> Pareto front over alphas.
    constraints {metric: ("<=" | ">=", value)} -> feasibility (e.g. {"guard_ratio": ("<=", 1.03)}).
    select      metric to optimise among feasible Pareto rows (direction from `objectives`).
    """
    from .patch import load_patch, patched  # local import avoids a cycle

    wp = load_patch(patch)
    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        rows.extend(_sweep_rows(model, wp, metrics, alphas, include_baseline, patched))
    cons = dict(constraints or {})
    return _finish_sweep(rows, cons, objectives, select)


def _sweep_rows(model, wp, metrics, alphas, include_baseline, patched):
    rows: List[Dict[str, Any]] = []
    if include_baseline:
        rows.append({"alpha": 0.0, "effective_changed": 0, **{k: float(fn(model)) for k, fn in metrics.items()}})
    for a in alphas:
        with patched(model, wp, alpha=float(a)) as h:
            eff = sum(h.changed_elements().values())
            rows.append({"alpha": float(a), "effective_changed": eff, **{k: float(fn(model)) for k, fn in metrics.items()}})
    return rows


def _finish_sweep(rows, cons, objectives, select) -> Dict[str, Any]:
    def feasible(r):
        for k, (op, v) in cons.items():
            if op == "<=" and not r[k] <= v:
                return False
            if op == ">=" and not r[k] >= v:
                return False
            if op not in ("<=", ">="):
                raise ValueError(f"constraint op must be '<=' or '>=', got {op}")
        return True

    for r in rows:
        r["feasible"] = feasible(r)
    res: Dict[str, Any] = {"rows": rows}
    if objectives:
        front = pareto_front(rows, objectives)
        res["pareto_alphas"] = [rows[i]["alpha"] for i in front]
        if select:
            if select not in objectives:
                raise ValueError("`select` must be one of the objectives")
            cand = [rows[i] for i in front if rows[i]["feasible"] and rows[i]["alpha"] != 0.0]
            sgn = 1.0 if objectives[select] == "max" else -1.0
            res["best"] = max(cand, key=lambda r: sgn * r[select]) if cand else None
    return res
