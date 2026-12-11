"""
Command-line interface for wspflow.

  wspflow apply    <patch> -o <out_dir> [--base MODEL] [--alpha 1.0]
  wspflow inspect  <patch> [--base MODEL] [--table]
  wspflow verify   <patch> [--base MODEL] [--alpha 1.0]
  wspflow diff     <patch_a> <patch_b> [--table]          (collision check; exit 0 clean, 1 conflict)
  wspflow diff     <base_model> <edited.safetensors|dir> -o <out_patch> [--compression auto|sparse|lowrank|dense|replace] [--rank R]
  wspflow extract  --base REF --edited REF -o <out_patch> [--tensors PAT ...] [--replace] [--low-rank R] [--inspect-only]
  wspflow pack     <input_patch> -o <out_patch> [--compression auto|sparse|lowrank|dense] [--rank R]
  wspflow conflict <patch_a> <patch_b>
  wspflow merge    <patch_a> <patch_b> -o <out_patch> [--mode orthogonal|sum]
  wspflow stack    <patch> <patch> [<patch> ...] -o <out_patch> [--mode orthogonal|sum]
  wspflow audit    <patch> [--base MODEL] [--top-k 8]
  wspflow card     <patch> [--base MODEL] [-o PATCH_CARD.md]
  wspflow stamp    <patch> [--base MODEL] -o <out_patch>
  wspflow info
  wspflow skills   <model_dir> [--verify]
  wspflow install  <patch.safetensors> --into <model_dir> [--name NAME]
  wspflow remove   <skill_name> --from <model_dir> [--base MODEL]
  wspflow import-wsplab <wsplab_dir> -o <out_patch> [--base BASE] [--model-id ID]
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

    a = sub.add_parser("inspect", help="Summarize a patch: keys, kinds, edited scalars, compression, metadata")
    a.add_argument("patch")
    a.add_argument("--base", default=None, help="Base model (local or HF, header-only) to size the patch against")
    a.add_argument("--table", action="store_true", help="Human-readable table instead of JSON")
    a.add_argument("--no-token", action="store_true", help="Do not send the Hugging Face token")

    a = sub.add_parser("verify", help="Check a patch against base shard headers (keys, shapes, finiteness, bf16 survival, SHA-256 stamps)")
    a.add_argument("patch")
    a.add_argument("--base", default=None)
    a.add_argument("--alpha", type=float, default=1.0)

    def comp(x, extra=()):
        x.add_argument("--compression", choices=["auto", "sparse", "lowrank", "dense", *extra], default="auto",
                       help="replace (diff only): store raw bits, byte-exact replay incl. -0.0 / NaN payloads")
        x.add_argument("--rank", type=int, default=None, help="Low-rank rank (lowrank: truncate, lossy; auto: cap)")
        x.add_argument("--lowrank-tol", type=float, default=1e-6, help="Relative Frobenius tolerance for 'exact' low-rank")

    a = sub.add_parser("diff", help="Two patches: collision check (exit 1 on conflict). With -o: extract a patch "
                                    "from an edited checkpoint vs. a base model")
    a.add_argument("base_model", help="Patch A, or the base model when -o is given")
    a.add_argument("edited", help="Patch B, or the edited .safetensors file / shard dir when -o is given")
    a.add_argument("-o", "--output", default=None, help="Output patch (checkpoint-diff mode)")
    a.add_argument("--table", action="store_true", help="Collision mode: human-readable table instead of JSON")
    a.add_argument("--atol", type=float, default=0.0, help="Zero |delta| <= atol (default 0: exact)")
    a.add_argument("--description", default="")
    a.add_argument("--no-stamp", action="store_true", help="Do not record base tensor SHA-256 fingerprints")
    comp(a, extra=("replace",))

    a = sub.add_parser("extract", help="Zero-disk extraction: diff two checkpoints (local or HF) through HTTP Range reads")
    a.add_argument("--base", required=True, help="Base: local file/dir, org/repo[/sub][@rev], or http(s):// prefix")
    a.add_argument("--edited", required=True, help="Edited checkpoint, same forms as --base")
    a.add_argument("-o", "--output", default=None, help="Output patch.safetensors (required unless --inspect-only)")
    a.add_argument("--tensors", nargs="+", default=None, help="fnmatch patterns or keys to compare (default: all common tensors)")
    a.add_argument("--replace", action="store_true", help="Store raw bits (byte-exact replay) instead of float32 deltas")
    a.add_argument("--low-rank", type=int, default=None, metavar="R", help="Rank-R LowRankDelta for the --low-rank-tensors")
    a.add_argument("--low-rank-tensors", nargs="+", default=None, help="Patterns for low-rank tensors (default: all selected 2-D)")
    a.add_argument("--max-rel-error", type=float, default=None, help="Refuse a low-rank tensor above this relative L2 error")
    a.add_argument("--inspect-only", action="store_true", help="Compare headers (and --sample windows) only, write nothing")
    a.add_argument("--sample", type=int, default=0, help="--inspect-only: byte windows compared per tensor")
    a.add_argument("--sample-bytes", type=int, default=4096)
    a.add_argument("--chunk-mb", type=float, default=8.0, help="Streaming chunk size per side (MB)")
    a.add_argument("--endpoint", default=None, help="HF endpoint (default: huggingface_hub setting)")
    a.add_argument("--no-token", action="store_true", help="Do not send the Hugging Face token")
    a.add_argument("--model-id", default=None)
    a.add_argument("--description", default="")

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

    a = sub.add_parser("skills", help="List the skills installed in a SkillBank model dir (from skillbank_manifest.json)")
    a.add_argument("model_dir")
    a.add_argument("--verify", action="store_true", help="Also check patch-file and weight SHA-256 against the manifest")

    a = sub.add_parser("install", help="Install a skill patch into a model dir in place (collision check + exact backup)")
    a.add_argument("patch")
    a.add_argument("--into", required=True, dest="model_dir")
    a.add_argument("--name", default=None, help="Skill name (default: patch metadata 'skill' or file stem)")

    a = sub.add_parser("remove", help="Remove one installed skill, restoring its exact base entries (others untouched)")
    a.add_argument("name")
    a.add_argument("--from", required=True, dest="model_dir")
    a.add_argument("--base", default=None, help="Base model for skills installed without a backup (default: manifest base_model)")

    a = sub.add_parser("import-wsplab", help="Convert a wsplab patch (manifest.json + edit.npz) to a raw-bit replace patch")
    a.add_argument("src", help="wsplab patch directory")
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--base", default=None, help="Base .safetensors file or model dir: check base SHA-256 and replay every tensor")
    a.add_argument("--model-id", default="", help="model_id to record (default: --base)")
    a.add_argument("--no-digest-check", action="store_true", help="Skip the patch.json file-digest check")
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
        from .patchtools import format_inspect_table, inspect_patch

        rep = inspect_patch(args.patch, base=args.base, token=False if args.no_token else None)
        print(format_inspect_table(rep)) if args.table else _print(rep)
        return 0
    if args.cmd == "verify":
        rep = P.verify_patch(args.patch, args.base, alpha=args.alpha)
        _print(rep)
        return 0 if rep["ok"] else 2
    if args.cmd == "diff" and args.output is None:
        from .patchtools import diff_patches, format_diff_table

        rep = diff_patches(args.base_model, args.edited)
        print(format_diff_table(rep)) if args.table else _print(rep)
        return 0 if rep["clean"] else 1
    if args.cmd == "extract":
        from .extract import ExtractError, extract_patch

        if not args.inspect_only and not args.output:
            _print({"error": "-o/--output is required unless --inspect-only"})
            return 2
        try:
            rep = extract_patch(args.base, args.edited, args.output, tensors=args.tensors,
                                mode="replace" if args.replace else "sparse", low_rank=args.low_rank,
                                low_rank_tensors=args.low_rank_tensors, max_rel_error=args.max_rel_error,
                                inspect_only=args.inspect_only, sample=args.sample, sample_bytes=args.sample_bytes,
                                token=False if args.no_token else None, endpoint=args.endpoint,
                                chunk_bytes=int(args.chunk_mb * (1 << 20)), model_id=args.model_id,
                                description=args.description)
        except ExtractError as e:
            _print({"error": str(e)})
            return 2
        rep.pop("patch", None)
        _print(rep)
        return 0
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
    if args.cmd == "import-wsplab":
        from .wsplab import import_wsplab

        rep = import_wsplab(args.src, args.output, model_id=args.model_id, base=args.base, check_digests=not args.no_digest_check)
        _print(rep)
        return 0 if rep.get("byte_exact_replay", True) and rep.get("base_file_sha256_ok", True) else 2
    if args.cmd in ("skills", "install", "remove"):
        from . import skillbank as SB

        try:
            if args.cmd == "skills":
                rep = SB.list_skills(args.model_dir, verify=args.verify)
                _print(rep)
                return 0 if not args.verify or (rep.get("weights_sha256_ok") is not False and all(s.get("patch_file_ok", True) for s in rep["skills"])) else 2
            if args.cmd == "install":
                _print(SB.install_skill(args.model_dir, args.patch, name=args.name))
                return 0
            _print(SB.remove_skill(args.model_dir, args.name, base=args.base))
            return 0
        except SB.SkillBankError as e:
            _print({"error": str(e)})
            return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
