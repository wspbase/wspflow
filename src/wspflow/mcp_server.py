"""
Optional MCP server exposing wspflow patch tools to MCP clients (install with `pip install "wspflow[mcp]"`).

Run:  wspflow-mcp            (stdio transport)
      python -m wspflow.mcp_server

The tool implementations below are plain functions returning JSON-serializable dicts, so they are usable and
testable without the `mcp` package; `mcp` is imported only by `build_server()` / `main()`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from . import __version__


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def read_patch(patch: str) -> Dict[str, Any]:
    """Read a patch (local path, HF repo id, hf:// or HF URL): tensors, storage kinds, changed counts, metadata."""
    from .patch import load_patch

    return _jsonable(load_patch(patch).summary())


def inspect_patch(patch: str, base_model: Optional[str] = None, top_k: int = 8) -> Dict[str, Any]:
    """Blast-radius fingerprint of a patch (spectrum, neurons, bf16 survival, promoted/suppressed tokens)."""
    from .audit import fingerprint_patch

    return _jsonable(fingerprint_patch(patch, base_model, top_k=top_k))


def verify(patch: str, base_model: Optional[str] = None, alpha: float = 1.0) -> Dict[str, Any]:
    """Verify a patch against base checkpoint headers without modifying or loading the model."""
    from .patch import verify_patch

    return _jsonable(verify_patch(patch, base_model, alpha=alpha))


def conflict(patch_a: str, patch_b: str) -> Dict[str, Any]:
    """Parameter-support, MLP-neuron and output-subspace overlap between two patches."""
    from .merge import inspect_conflicts
    from .patch import load_patch

    return _jsonable(inspect_conflicts(load_patch(patch_a), load_patch(patch_b)))


def merge(patch_a: str, patch_b: str, output_path: str, mode: str = "orthogonal") -> Dict[str, Any]:
    """Merge two patches ('orthogonal' or 'sum') and save the result to `output_path`."""
    from .merge import merge_patches
    from .patch import load_patch, save_patch

    merged = merge_patches(load_patch(patch_a), load_patch(patch_b), mode=mode)
    out = save_patch(output_path, merged, compression="auto")
    return _jsonable({"saved": str(out), "bytes": out.stat().st_size, **merged.summary()})


def apply(patch: str, output_dir: str, base_model: Optional[str] = None, alpha: float = 1.0) -> Dict[str, Any]:
    """Materialize a full patched HF model directory at the shard level (CPU only)."""
    from .patch import apply_to_hf_model

    return _jsonable(apply_to_hf_model(patch, output_dir, base_model=base_model, alpha=alpha))


TOOLS = {
    "wsp_read_patch": read_patch,
    "wsp_inspect_patch": inspect_patch,
    "wsp_verify_patch": verify,
    "wsp_conflict": conflict,
    "wsp_merge": merge,
    "wsp_apply": apply,
}


def build_server(name: str = "wspflow"):
    """Create an MCP server with all wspflow tools registered. Requires the optional `mcp` package
    (supports mcp 2.x `MCPServer` and mcp 1.x `FastMCP`)."""
    try:
        from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x
        except ImportError as e:
            raise ImportError("The wspflow MCP server needs the optional 'mcp' extra: pip install \"wspflow[mcp]\"") from e
    server = _Server(name, instructions=f"wspflow {__version__}: zero-gradient weight-space patch tools "
                                        "(read, inspect, verify, conflict, merge, apply).")
    for tool_name, fn in TOOLS.items():
        server.add_tool(fn, name=tool_name, description=(fn.__doc__ or "").strip())
    return server


def main() -> None:  # pragma: no cover - blocking stdio loop
    build_server().run()


if __name__ == "__main__":  # pragma: no cover
    main()
