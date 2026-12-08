"""
Command-line interface for wspflow.

  wspflow apply    <patch> -o <out_dir> [--base MODEL] [--alpha 1.0]
  wspflow inspect  <patch>
  wspflow verify   <patch> [--base MODEL] [--alpha 1.0]
  wspflow diff     <base_model> <edited.safetensors|dir> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R]
  wspflow pack     <input_patch> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R]
  wspflow conflict <patch_a> <patch_b>
  wspflow merge    <patch_a> <patch_b> -o <out_patch> [--mode orthogonal|sum]
  wspflow stack    <patch> <patch> [<patch> ...] -o <out_patch> [--mode orthogonal|sum]
  wspflow audit    <patch> [--base MODEL] [--top-k 8]
  wspflow card     <patch> [--base MODEL] [-o PATCH_CARD.md]
  wspflow stamp    <patch> [--base MODEL] -o <out_patch>
  wspflow info
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from typing import Any, List, Optional

from . import __version__


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _saved(out, wp) -> dict:
    return {"saved": str(out), "bytes": out.stat().st_size, **wp.summary()}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wspflow", description="Zero-gradient Weight-Space Programming patch toolkit.")
    p.add_argument("--version", action="version", version=f"wspflow {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("apply", help="Materialize a full patched HF model dir at the shard level (CPU only)")
    a.add_argument("patch", help="Local path, HF repo id (org/repo), hf://org/repo, or https://huggingface.co/... URL")
    a.add_argument("-o", "--output", required=True, help="Output directory")
    a.add_argument("--base", default=None, help="Base HF model id or local dir (default: patch metadata model_id)")
    a.add_argument("--alpha", type=float, default=1.0, help="Patch strength (default 1.0)")

    a = sub.add_parser("inspect", help="Summarize a patch (tensors, storage, changed counts, metadata)")
    a.add_argument("patch")

    a = sub.add_parser("verify", help="Check a patch against base shard headers (keys, shapes, finiteness, bf16 survival, SHA-256 stamps)")
    a.add_argument("patch")
    a.add_argument("--base", default=None)
    a.add_argument("--alpha", type=float, default=1.0)

    def comp(x):
        x.add_argument("--compression", choices=["auto", "sparse", "lowrank", "dense"], default="auto")
        x.add_argument("--rank", type=int, default=None, help="Low-rank rank (lowrank: truncate, lossy; auto: cap)")
        x.add_argument("--lowrank-tol", type=float, default=1e-6, help="Relative Frobenius tolerance for 'exact' low-rank")

    a = sub.add_parser("diff", help="Extract a compact patch from an edited checkpoint vs. a base model")
    a.add_argument("base_model")
    a.add_argument("edited", help="Edited .safetensors file or directory of shards (full or partial)")
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--atol", type=float, default=0.0, help="Zero |delta| <= atol (default 0: exact)")
    a.add_argument("--description", default="")
    a.add_argument("--no-stamp", action="store_true", help="Do not record base tensor SHA-256 fingerprints")
    comp(a)

    a = sub.add_parser("pack", help="Re-encode a patch (dense -> sparse / low-rank / auto)")
    a.add_argument("patch")
    a.add_argument("-o", "--output", required=True)
    comp(a)

    a = sub.add_parser("conflict", help="Parameter, neuron and output-subspace overlap between two patches")
    a.add_argument("patch_a")
    a.add_argument("patch_b")

    a = sub.add_parser("merge", help="Merge two patches (orthogonal or sum; sparse-disjoint fast path)")
    a.add_argument("patch_a", help="Primary patch (protected subspace)")
    a.add_argument("patch_b", help="Secondary patch")
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--mode", choices=["orthogonal", "sum"], default="orthogonal")
    a.add_argument("--alpha-a", type=float, default=1.0)
    a.add_argument("--alpha-b", type=float, default=1.0)

    a = sub.add_parser("stack", help="Merge N patches in priority order")
    a.add_argument("patches", nargs="+")
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--mode", choices=["orthogonal", "sum"], default="orthogonal")

    a = sub.add_parser("audit", help="Blast-radius fingerprint: spectrum, neurons, bf16 survival, token readout")
    a.add_argument("patch")
    a.add_argument("--base", default=None)
    a.add_argument("--top-k", type=int, default=8)

    a = sub.add_parser("card", help="Write a verifiable Markdown Patch Card")
    a.add_argument("patch")
    a.add_argument("--base", default=None)
    a.add_argument("-o", "--output", default=None, help="Output .md path (default: print)")
    a.add_argument("--title", default=None)

    a = sub.add_parser("stamp", help="Record base tensor SHA-256 fingerprints in a patch's metadata")
    a.add_argument("patch")
    a.add_argument("--base", default=None)
    a.add_argument("-o", "--output", required=True)

    sub.add_parser("info", help="Version, Python, PyTorch, CUDA/GPU and optional-extra status")
    return p


def _info() -> dict:
    import torch

    d = {"wspflow": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
         "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda}
    if torch.cuda.is_available():
        d["gpus"] = [{"name": torch.cuda.get_device_name(i),
                      "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 2)}
                     for i in range(torch.cuda.device_count())]
    for mod in ("safetensors", "huggingface_hub", "numpy", "transformers", "mcp"):
        try:
            m = __import__(mod)
            d[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            d[mod] = None
    return d


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    from . import patch as P
    from . import merge as M

    if args.cmd == "apply":
        _print(P.apply_to_hf_model(args.patch, args.output, base_model=args.base, alpha=args.alpha))
        return 0
    if args.cmd == "inspect":
        _print(P.load_patch(args.patch).summary())
        return 0
    if args.cmd == "verify":
        rep = P.verify_patch(args.patch, args.base, alpha=args.alpha)
        _print(rep)
        return 0 if rep["ok"] else 2
    if args.cmd == "diff":
        wp = P.diff_checkpoints(args.base_model, args.edited, args.output, compression=args.compression, rank=args.rank,
                                lowrank_tol=args.lowrank_tol, atol=args.atol, description=args.description,
                                stamp_base=not args.no_stamp)
        from pathlib import Path

        _print(_saved(Path(args.output), wp))
        return 0
    if args.cmd == "pack":
        wp = P.load_patch(args.patch)
        out = P.save_patch(args.output, wp, compression=args.compression, rank=args.rank, lowrank_tol=args.lowrank_tol)
        _print(_saved(out, P.load_patch(out)))
        return 0
    if args.cmd == "conflict":
        _print(M.inspect_conflicts(P.load_patch(args.patch_a), P.load_patch(args.patch_b)))
        return 0
    if args.cmd == "merge":
        merged = M.merge_patches(P.load_patch(args.patch_a), P.load_patch(args.patch_b), mode=args.mode,
                                 alpha_a=args.alpha_a, alpha_b=args.alpha_b)
        out = P.save_patch(args.output, merged, compression="auto")
        _print(_saved(out, merged))
        return 0
    if args.cmd == "stack":
        merged = M.stack_patches([P.load_patch(x) for x in args.patches], mode=args.mode)
        out = P.save_patch(args.output, merged, compression="auto")
        _print(_saved(out, merged))
        return 0
    if args.cmd == "audit":
        from .audit import fingerprint_patch

        _print(fingerprint_patch(args.patch, args.base, top_k=args.top_k))
        return 0
    if args.cmd == "card":
        from .audit import make_patch_card

        card = make_patch_card(args.patch, args.base, args.output, title=args.title)
        if args.output:
            _print({"saved": args.output, "chars": len(card)})
        else:
            print(card)
        return 0
    if args.cmd == "stamp":
        wp = P.stamp_patch(args.patch, args.base, out_path=args.output)
        _print({"saved": args.output, "base_sha256": json.loads(wp.metadata["base_sha256"])})
        return 0
    if args.cmd == "info":
        _print(_info())
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
