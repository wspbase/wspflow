"""DynamicSkillRouter on tiny synthetic modules: toggling, swapping, conflicts, raw-bit exact restoration, latency."""

import copy
import statistics
import time

import pytest
import torch
import torch.nn as nn

import wspflow as wsp
from wspflow.router import DynamicSkillRouter, RouterConflict, RouterError, SkillSlot

D, F = 32, 96
UP, GATE, DOWN = "layers.0.mlp.up_proj.weight", "layers.0.mlp.gate_proj.weight", "layers.0.mlp.down_proj.weight"


class Tiny(nn.Module):
    def __init__(self, dtype, seed=0, d=D, f=F):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList([nn.Module()])
        mlp = nn.Module()
        mlp.gate_proj = nn.Linear(d, f, bias=False)
        mlp.up_proj = nn.Linear(d, f, bias=False)
        mlp.down_proj = nn.Linear(f, d, bias=False)
        self.layers[0].mlp = mlp
        self.norm = nn.Parameter(torch.randn(d) * 0.1)
        with torch.no_grad():
            self.norm[0] = -0.0
        self.to(dtype)


def neuron_patch(j, seed, d=D, f=F, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return wsp.WeightPatch.from_deltas({
        UP: wsp.SparseDelta("rows", torch.tensor([j]), torch.randn(1, d, generator=g) * scale, (f, d)),
        GATE: wsp.SparseDelta("rows", torch.tensor([j]), torch.randn(1, d, generator=g) * scale, (f, d)),
        DOWN: wsp.SparseDelta("cols", torch.tensor([j]), torch.randn(d, 1, generator=g) * scale, (d, f)),
    })


def bits(model):
    out = {}
    for n, p in model.named_parameters():
        iv = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[p.dtype]
        out[n] = p.detach().contiguous().view(iv).clone()
    return out


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def reference(model0, patches):
    m = copy.deepcopy(model0)
    for p in patches:
        wsp.apply_patch(m, p)
    return bits(m)


DTYPES = [torch.bfloat16, torch.float16, torch.float32]


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_skill_toggle_matches_apply_patch(dtype):
    m = Tiny(dtype)
    m0 = copy.deepcopy(m)
    base = bits(m)
    r = DynamicSkillRouter(m)
    A = neuron_patch(3, 1)
    assert r.register(SkillSlot("A", A))["entries"] == 3 * D
    r.activate("A")
    assert same(bits(m), reference(m0, [A]))
    r.deactivate("A")
    assert same(bits(m), base) and r.check_restored() and r.active == []


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_sequences_are_bit_exact(dtype):
    m = Tiny(dtype)
    m0 = copy.deepcopy(m)
    base = bits(m)
    A, B, C = neuron_patch(3, 1), neuron_patch(7, 2), neuron_patch(50, 3)
    r = DynamicSkillRouter(m)
    for n, p in (("A", A), ("B", B), ("C", C)):
        r.register(SkillSlot(n, p))
    for state, ref in ((["A"], [A]), (["B"], [B]), (["A", "B"], [A, B]), (["C", "A"], [C, A]), ([], []),
                       (["A", "B", "C"], [A, B, C]), (["B"], [B]), ([], [])):
        r.set_active(state)
        assert same(bits(m), reference(m0, ref)), state
    assert same(bits(m), base)


@pytest.mark.parametrize("dtype", DTYPES)
def test_conflicts_refused_then_resolved_by_priority(dtype):
    m = Tiny(dtype)
    m0 = copy.deepcopy(m)
    base = bits(m)
    A, A2 = neuron_patch(3, 1), neuron_patch(3, 9)  # same neuron: writes the same entries
    r = DynamicSkillRouter(m)
    r.register(SkillSlot("A", A, priority=0))
    r.register(SkillSlot("A2", A2, priority=5))
    assert r.conflicts("A", "A2") == {UP: D, GATE: D, DOWN: D}
    with pytest.raises(RouterConflict):
        r.set_active(["A", "A2"])
    assert same(bits(m), base)  # refused switch changed nothing
    r.set_active(["A", "A2"], on_conflict="priority")  # A2 (priority 5) wins on every shared entry
    assert same(bits(m), reference(m0, [A2]))
    r.set_active(["A"], on_conflict="priority")
    assert same(bits(m), reference(m0, [A]))
    r.set_active([])
    assert same(bits(m), base)
    r.allow_pair("A", "A2")
    r.set_active(["A2", "A"])
    assert same(bits(m), reference(m0, [A2]))
    r.deactivate_all()
    assert same(bits(m), base)


def test_replace_lowrank_and_dense_skills_restore_negative_zero():
    m = Tiny(torch.bfloat16)
    m0 = copy.deepcopy(m)
    base = bits(m)
    rep = wsp.ReplaceDelta(torch.tensor([0, 5]), torch.tensor([0x3F80, 0x0000], dtype=torch.int16), (D,), "bfloat16")
    lr = wsp.LowRankDelta(torch.randn(D, 1), torch.ones(1), torch.randn(1, F))
    P1 = wsp.WeightPatch.from_deltas({"norm": rep})
    P2 = wsp.WeightPatch.from_deltas({DOWN: lr})
    r = DynamicSkillRouter(m)
    r.register(SkillSlot("rep", P1))
    r.register(SkillSlot("lr", P2))
    r.set_active(["rep", "lr"])
    assert same(bits(m), reference(m0, [P1, P2]))
    assert float(m.norm[0]) == 1.0
    r.set_active([])
    assert same(bits(m), base)
    assert torch.signbit(m.norm[0].float())  # the original -0.0 came back with its sign bit


def test_route_keywords_matcher_and_using():
    m = Tiny(torch.float32)
    base = bits(m)
    r = DynamicSkillRouter(m)
    r.register(SkillSlot("json", neuron_patch(1, 1), keywords=["JSON"]))
    r.register(SkillSlot("code", neuron_patch(2, 2), matcher=lambda p: "def " in p))
    assert r.route("please answer in json") == ["json"]
    assert r.route("def f(x): return x") == ["code"]
    assert sorted(r.route("def to_json(): pass  # JSON")) == ["code", "json"]
    assert r.route("hello") == [] and same(bits(m), base)
    with r.using(["json"]):
        assert r.active == ["json"]
    assert r.active == [] and same(bits(m), base)


def test_guards():
    m = Tiny(torch.float32)
    r = DynamicSkillRouter(m)
    r.register(SkillSlot("A", neuron_patch(3, 1)))
    with pytest.raises(RouterError):
        r.register(SkillSlot("A", neuron_patch(4, 1)))
    r.activate("A")
    with pytest.raises(RouterError):
        r.register(SkillSlot("B", neuron_patch(4, 1)))
    with pytest.raises(RouterError):
        r.unregister("A")
    with pytest.raises(RouterError):
        r.set_active(["nope"])
    bad = wsp.WeightPatch.from_deltas({"missing.weight": torch.zeros(2, 2)})
    r.deactivate("A")
    with pytest.raises(RouterError):
        r.register(SkillSlot("bad", bad))


def test_switch_latency_is_submillisecond():
    """3-neuron skills on a 1536 x 512 bf16 MLP (4.7 MB of weights): median switch time between two skills."""
    m = Tiny(torch.bfloat16, d=512, f=1536)
    r = DynamicSkillRouter(m)
    g = torch.Generator().manual_seed(0)

    def p3(js):
        k = len(js)
        return wsp.WeightPatch.from_deltas({
            UP: wsp.SparseDelta("rows", torch.tensor(js), torch.randn(k, 512, generator=g), (1536, 512)),
            GATE: wsp.SparseDelta("rows", torch.tensor(js), torch.randn(k, 512, generator=g), (1536, 512)),
            DOWN: wsp.SparseDelta("cols", torch.tensor(js), torch.randn(512, k, generator=g), (512, 1536)),
        })

    r.register(SkillSlot("A", p3([10, 11, 12])))
    r.register(SkillSlot("B", p3([20, 21, 22])))
    base = bits(m)
    times = []
    for i in range(300):
        t0 = time.perf_counter()
        r.set_active(["A"] if i % 2 == 0 else ["B"])
        times.append((time.perf_counter() - t0) * 1e3)
    r.set_active([])
    assert same(bits(m), base)
    med = statistics.median(times)
    print(f"router switch median {med:.4f} ms, p95 {sorted(times)[int(0.95 * len(times))]:.4f} ms")
    assert med < 1.0
