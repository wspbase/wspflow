"""Validate the 7 live WSPBase patches on disk (patch files only, no model weights).

Directory: $WSPBASE_RELEASE_DIR or C:/Users/cabba/Documents/Projects/wspbase_release (skipped when absent)."""

import json
import os
from pathlib import Path

import pytest
import torch

import wspflow as wsp
from wspflow.patchtools import diff_patches, inspect_patch

ROOT = Path(os.environ.get("WSPBASE_RELEASE_DIR", r"C:/Users/cabba/Documents/Projects/wspbase_release"))
RELEASES = [
    "qwen3.5-0.8b-toolcall-fix",
    "gemma-3-270m-sycophancy-fix",
    "minatar-seaquest-policy",
    "lfm3-1.7b-thinkoff-fix",
    "qwen4-35b-a3b-thai-fp8-fix",
    "qwen3.8-27b-quickthinker",
    "llama-3.2-3b-numcompare-fix",
]
pytestmark = pytest.mark.skipif(not ROOT.is_dir(), reason=f"{ROOT} not present")


def _finite(d) -> bool:
    if isinstance(d, wsp.ReplaceDelta):
        return bool(torch.isfinite(d.values().float()).all())
    if isinstance(d, wsp.SparseDelta):
        return bool(torch.isfinite(d.values).all())
    if isinstance(d, wsp.LowRankDelta):
        return all(bool(torch.isfinite(t).all()) for t in (d.U, d.S, d.Vt))
    return bool(torch.isfinite(d).all())


@pytest.mark.parametrize("name", RELEASES)
def test_release_patch(name):
    path = ROOT / name / "patch.safetensors"
    assert path.is_file(), path
    wp = wsp.load_patch(path)
    wp.validate()
    meta = wp.metadata
    assert meta["format"].startswith("wspflow-delta-safetensors-v")
    assert wp.model_id and wp.description
    assert int(meta["num_tensors"]) == len(wp.all_tensor_names())
    storage = json.loads(meta["storage"])
    assert set(storage) == set(wp.all_tensor_names())
    for n, d in wp.items():
        assert storage[n] == wp.storage_of(n), n
        assert _finite(d), f"{name}:{n} has NaN/Inf"
    for key in ("base_sha256", "edited_sha256", "lowrank_rel_error", "sparse_shapes"):
        if key in meta:
            json.loads(meta[key])
    rep = inspect_patch(path)
    assert rep["num_tensors"] == len(wp.all_tensor_names())
    assert rep["edited_scalars"] > 0 and rep["file_bytes"] == path.stat().st_size
    assert diff_patches(path, path)["clean"] is False  # a patch always collides with itself


def test_release_patches_pairwise_collisions():
    """Patches for the same base must not write shared entries; different bases are trivially disjoint by name."""
    paths = [ROOT / n / "patch.safetensors" for n in RELEASES]
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            rep = diff_patches(paths[i], paths[j])
            if rep["shared_tensors"]:
                assert not rep["same_model_id"] or rep["clean"], (paths[i], paths[j], rep["collisions"])
