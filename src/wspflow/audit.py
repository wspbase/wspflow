"""
Patch fingerprinting / blast-radius audit and reproducible Patch Cards.

  fingerprint_patch(patch, base_model)  spectrum & effective rank per tensor, touched MLP neurons, relative size
                                        vs. the base rows/cols, bf16 survival, and — for tensors that write into
                                        the residual stream — which output tokens each write direction pushes up
                                        or down (through the final-norm gain and the unembedding), as z-scores.
  make_patch_card(patch, base_model)    self-contained Markdown receipt: file SHA-256, base-tensor SHA-256
                                        fingerprints, verification result, diff stats, token readout, metadata.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from ._shards import Checkpoint, file_sha256, model_type_of, norm_gain
from .patch import LowRankDelta, SparseDelta, WeightPatch, load_patch, resolve_patch_path, verify_patch
from .merge import _touched_neurons

_WRITE_RE = re.compile(r"\.(down_proj|o_proj|out_proj|dense_4h_to_h|c_proj|w2|wo|dense)\.weight$")


def _spectrum(d) -> Dict[str, Any]:
    if isinstance(d, LowRankDelta):
        # orthonormalize factors so the singular values are exact even after alpha scaling
        qu, ru = torch.linalg.qr(d.U.double())
        qv, rv = torch.linalg.qr(d.Vt.double().T)
        s = torch.linalg.svdvals(ru @ torch.diag(d.S.double()) @ rv.T)
    elif isinstance(d, SparseDelta):
        s = torch.linalg.svdvals(d.values.double())
    else:
        t = d.double()
        if t.ndim != 2:
            return {}
        s = torch.linalg.svdvals(t)
    s = s[s > 0]
    if s.numel() == 0:
        return {"rank": 0}
    e = s ** 2 / float((s ** 2).sum())
    eff_rank = float(torch.exp(-(e * torch.log(e)).sum()))
    return {
        "numerical_rank": int((s > s[0] * 1e-6 * max(1, s.numel())).sum()),
        "effective_rank": round(eff_rank, 3),
        "stable_rank": round(float((s ** 2).sum() / s[0] ** 2), 3),
        "top1_energy": round(float(e[0]), 4),
        "singular_values": [round(float(v), 6) for v in s[:8]],
    }


def _write_components(d, max_components: int = 3) -> List[Dict[str, Any]]:
    """Signed residual-space write directions of a delta whose rows index the residual stream.
    Column-sparse (per-neuron) deltas keep each column with its true sign (what the neuron writes for a positive
    activation); otherwise top left singular vectors (sign arbitrary, labelled as such)."""
    if isinstance(d, SparseDelta) and d.kind == "cols" and d.indices.numel() <= max_components:
        return [{"label": f"neuron {int(j)} column (sign: positive activation)", "vec": d.values[:, k].double(),
                 "signed": True} for k, j in enumerate(d.indices.tolist())]
    dense = d.to_dense() if isinstance(d, (SparseDelta, LowRankDelta)) else d.float()
    if dense.ndim != 2:
        return []
    U, S, _ = torch.linalg.svd(dense.double(), full_matrices=False)
    k = min(max_components, int((S > S[0] * 1e-6).sum()) if S.numel() else 0)
    return [{"label": f"singular component {i + 1} (σ={float(S[i]):.4g}, sign arbitrary)", "vec": U[:, i] * S[i],
             "signed": False} for i in range(k)]


def _decode(tokenizer, ids: Sequence[int]) -> List[str]:
    if tokenizer is None:
        return [str(i) for i in ids]
    try:
        return [str(t) for t in tokenizer.convert_ids_to_tokens(list(ids))]
    except Exception:
        try:
            return [tokenizer.decode([i]) for i in ids]
        except Exception:
            return [str(i) for i in ids]


def _load_tokenizer(ck: Checkpoint):
    root = ck.root if ck.root.is_dir() else ck.root.parent
    if not any((root / f).exists() for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")):
        return None
    try:
        from transformers import AutoTokenizer  # optional

        return AutoTokenizer.from_pretrained(str(root))
    except Exception:
        pass
    tj = root / "tokenizer.json"
    if tj.exists():
        try:
            from tokenizers import Tokenizer  # optional

            tk = Tokenizer.from_file(str(tj))

            class _T:
                def convert_ids_to_tokens(self, ids):
                    return [tk.id_to_token(i) for i in ids]

            return _T()
        except Exception:
            pass
    return None


def token_readout(
    write_vec: torch.Tensor,
    unembed: torch.Tensor,
    gain: Optional[torch.Tensor] = None,
    top_k: int = 8,
    chunk: int = 32768,
) -> Dict[str, Any]:
    """Logit effect of adding `write_vec` to the pre-final-norm residual (first order, at unit rms):
    scores = E · (g ⊙ v), reported for the top promoted/suppressed tokens with z-scores over the vocabulary."""
    v = write_vec.double().flatten()
    if gain is not None:
        v = v * gain.double()
    scores = torch.cat([unembed[s: s + chunk].double() @ v for s in range(0, unembed.shape[0], chunk)])
    mu, sd = float(scores.mean()), float(scores.std())
    top = torch.topk(scores, top_k)
    bot = torch.topk(-scores, top_k)
    z = lambda x: round((float(x) - mu) / sd, 2) if sd > 0 else 0.0
    return {
        "promoted": [{"id": int(i), "score": round(float(scores[i]), 4), "z": z(scores[i])} for i in top.indices],
        "suppressed": [{"id": int(i), "score": round(float(scores[i]), 4), "z": z(scores[i])} for i in bot.indices],
        "vocab_score_std": round(sd, 6),
    }


def fingerprint_patch(
    patch: Union[WeightPatch, str, Path],
    base_model: Optional[Union[str, Path]] = None,
    *,
    tokenizer: Any = "auto",
    top_k: int = 8,
    max_components: int = 3,
    norm_convention: str = "auto",
    token_readout_enabled: bool = True,
) -> Dict[str, Any]:
    """
    Blast-radius audit of a patch (CPU only; base tensors read lazily from safetensors shards).

    Per tensor: storage, shape, spectrum (numerical/effective/stable rank, top-1 energy), touched MLP neurons,
    and with a base model: relative L2 of the touched rows/cols vs. the base, plus bf16 survival (`verify_patch`).
    For residual-writing tensors (down_proj / o_proj / out_proj ...): the tokens each write direction promotes and
    suppresses through the final norm gain and the unembedding (tied embeddings are handled).
    """
    wp = load_patch(patch)
    base_id = str(base_model) if base_model is not None else (wp.model_id or None)
    ck = Checkpoint.from_model(base_id) if base_id else None
    report: Dict[str, Any] = {"model_id": wp.model_id, "description": wp.description, "base_model": base_id, "tensors": []}
    if ck is not None:
        report["verify"] = verify_patch(wp, base_id)
        eff = {t["name"]: t for t in report["verify"]["tensors"]}
    else:
        eff = {}

    E = gain = None
    tok = None
    if ck is not None and token_readout_enabled:
        ek, nk = ck.find_unembedding_key(), ck.find_final_norm_key()
        if ek is not None:
            E = ck.get(ek)
            gain = norm_gain(ck.get(nk), norm_convention, model_type_of(ck.config())) if nk else None
            report["unembedding_key"], report["final_norm_key"] = ek, nk
            tok = _load_tokenizer(ck) if tokenizer == "auto" else tokenizer

    for name, d in wp.items():
        row: Dict[str, Any] = {"name": name, "storage": wp.storage_of(name), "shape": list(d.shape)}
        row.update(_spectrum(d))
        tn = _touched_neurons(name, d)
        if tn is not None:
            row["mlp_block"], row["neurons"] = tn[0], sorted(tn[1])[:64]
            row["num_neurons"] = len(tn[1])
        if name in eff:
            row["changed_fp32"] = eff[name].get("changed_fp32")
            row["changed_effective"] = eff[name].get("changed_effective")
            row["survival_ratio"] = eff[name].get("survival_ratio")
            key = eff[name].get("resolved_key")
            if key is not None and isinstance(d, SparseDelta):
                base = ck.get_rows(key, d.indices.tolist()) if d.kind == "rows" else ck.get_cols(key, d.indices.tolist())
                axis = 1 if d.kind == "rows" else 0
                bn = base.float().norm(dim=axis)
                dn = d.values.norm(dim=axis)
                row["rel_l2_per_index"] = {int(j): round(float(dn[k] / bn[k]) if bn[k] > 0 else math.inf, 4)
                                           for k, j in enumerate(d.indices.tolist()[:16])}
            elif key is not None:
                bt = ck.get(key).float()
                row["rel_l2"] = round(float(wp.get_dense_delta(name).norm() / bt.norm()), 6) if bt.norm() > 0 else None
        if E is not None and _WRITE_RE.search(name) and d.shape[0] == E.shape[1]:
            comps = []
            for c in _write_components(d, max_components):
                ro = token_readout(c["vec"], E, gain, top_k=top_k)
                for side in ("promoted", "suppressed"):
                    for t, s in zip(ro[side], _decode(tok, [t["id"] for t in ro[side]])):
                        t["token"] = s
                comps.append({"component": c["label"], "signed": c["signed"], **ro})
            row["token_readout"] = comps
        report["tensors"].append(row)
    return report


def _fmt_tokens(lst: List[Dict[str, Any]], n: int = 5) -> str:
    return ", ".join(f"`{t.get('token', t['id'])!s}` ({t['z']:+.1f}σ)".replace("\n", "\\n") for t in lst[:n])


def make_patch_card(
    patch: Union[str, Path],
    base_model: Optional[Union[str, Path]] = None,
    out_path: Optional[Union[str, Path]] = None,
    *,
    title: Optional[str] = None,
    tokenizer: Any = "auto",
) -> str:
    """Generate a self-contained, verifiable Markdown Patch Card for a patch file (and write it to `out_path`)."""
    local = resolve_patch_path(patch)
    wp = load_patch(local)
    fp = fingerprint_patch(wp, base_model, tokenizer=tokenizer)
    base_id = fp["base_model"]
    ck = Checkpoint.from_model(base_id) if base_id else None
    base_hashes = {}
    if ck is not None:
        for name in wp.all_tensor_names():
            key = ck.resolve(name)
            if key is not None:
                base_hashes[name] = ck.tensor_sha256(key)
    stamped = json.loads(wp.metadata.get("base_sha256", "{}") or "{}")
    ver = fp.get("verify", {})
    size = Path(local).stat().st_size
    lines = [
        f"# Patch Card — {title or wp.description or Path(local).name}",
        "",
        f"*Generated by wspflow on {time.strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "## Identity",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| File | `{Path(local).name}` ({size:,} bytes) |",
        f"| SHA-256 | `{file_sha256(local)}` |",
        f"| Format | `{wp.metadata.get('format', 'unknown')}` |",
        f"| Base model | `{base_id or 'unspecified'}` |",
        f"| Description | {wp.description or '—'} |",
        f"| Tensors | {len(wp.all_tensor_names())} |",
        f"| Changed values (fp32 / effective in base dtype) | {ver.get('total_changed_fp32', '—')} / {ver.get('total_changed_effective', '—')} |",
        "",
        "## Verification",
        "",
        f"**Status: {'PASS' if ver.get('ok') else ('FAIL' if ver else 'not run (no base model)')}**",
        "",
    ]
    for e in ver.get("errors", []):
        lines.append(f"- ❌ {e}")
    for w in ver.get("warnings", []):
        lines.append(f"- ⚠️ {w}")
    lines += ["", "## Tensors", "", "| Tensor | Storage | Shape | Neurons | Eff. rank | Changed (eff.) | Survival |", "|---|---|---|---|---|---|---|"]
    for t in fp["tensors"]:
        neur = ", ".join(map(str, t.get("neurons", [])[:8])) or "—"
        lines.append(f"| `{t['name']}` | {t['storage']} | {t['shape']} | {neur} | {t.get('effective_rank', '—')} | "
                     f"{t.get('changed_effective', '—')} | {t.get('survival_ratio', '—')} |")
    readouts = [t for t in fp["tensors"] if t.get("token_readout")]
    if readouts:
        lines += ["", "## What the patch writes (token readout through final norm + unembedding)", ""]
        for t in readouts:
            for c in t["token_readout"]:
                lines.append(f"- `{t['name']}` — {c['component']}")
                lines.append(f"  - promotes: {_fmt_tokens(c['promoted'])}")
                lines.append(f"  - suppresses: {_fmt_tokens(c['suppressed'])}")
    if base_hashes:
        lines += ["", "## Base tensor fingerprints (SHA-256 of raw stored bytes)", "", "| Tensor | SHA-256 | Matches patch stamp |", "|---|---|---|"]
        for n, h in base_hashes.items():
            m = "—" if n not in stamped else ("yes" if stamped[n] == h else "**NO**")
            lines.append(f"| `{n}` | `{h}` | {m} |")
    skip = {"format", "sparse_shapes", "storage", "base_sha256", "model_id", "description", "lowrank_rel_error"}
    extra = {k: v for k, v in wp.metadata.items() if k not in skip}
    if extra:
        lines += ["", "## Metadata reported by the patch author (not verified by wspflow)", "", "| Key | Value |", "|---|---|"]
        for k in sorted(extra):
            lines.append(f"| `{k}` | {str(extra[k])[:200]} |")
    lines += ["", "## Reproduce", "", "```bash",
              f"wspflow verify {Path(local).name}" + (f" --base {base_id}" if base_id else ""),
              f"wspflow apply {Path(local).name} -o ./patched-model" + (f" --base {base_id}" if base_id else ""),
              "```", "",
              "<details><summary>Machine-readable summary</summary>", "", "```json",
              json.dumps({"file_sha256": file_sha256(local), "bytes": size, "base_model": base_id,
                          "base_sha256": base_hashes, "verify_ok": ver.get("ok"),
                          "total_changed_effective": ver.get("total_changed_effective")}, indent=2),
              "```", "", "</details>", ""]
    card = "\n".join(lines)
    if out_path is not None:
        Path(out_path).write_text(card, encoding="utf-8")
    return card
