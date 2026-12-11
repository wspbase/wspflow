"""
Runtime skill routing on a live PyTorch model: switch registered wspflow patches on and off in place, per request,
without reloading weights.

  router = DynamicSkillRouter(model)
  router.register(SkillSlot("json", "json_skill.safetensors", keywords=["json"]))
  router.register(SkillSlot("code", "code_skill.safetensors", matcher=lambda p: "def " in p))
  router.route("return the result as JSON")   # activates exactly the matching skills, returns their names
  router.set_active([])                          # every touched entry back to its original bits

How it works. At registration the router reads the entries a skill writes (its slots: sparse rows/cols, replace
entries, or every entry of a dense/low-rank tensor) and stores two raw-bit vectors per parameter: the original bits
and the patched bits, as 16-bit (bf16/fp16) or 32-bit (fp32) integer views of the parameter storage. Patched bits are
computed with the same float32 op order as `apply_patch`, so an active skill equals `apply_patch` bit for bit.
Activation and deactivation are single `index_copy_`-style writes of those vectors on the parameter's device, so
`[A] -> [B] -> []` restores every touched entry exactly.

Conflicts. Two skills conflict when they write a common entry of the same parameter. Activating a conflicting set
raises `RouterConflict` unless `on_conflict="priority"` is passed (higher `SkillSlot.priority` wins on shared entries,
ties broken by registration order) or the pair was explicitly allowed with `allow_pair(a, b)`.

Constraints. Register skills while no skill is active (original bits are read at registration). Do not modify the
touched parameters outside the router while it manages them; `check_restored()` verifies the inactive state.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch

from .patch import ReplaceDelta, SparseDelta, WeightPatch, _add, _dense_of, load_patch
from ._shards import resolve_param_key

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


class RouterError(RuntimeError):
    pass


class RouterConflict(RouterError):
    pass


@dataclass
class SkillSlot:
    """A routable skill: a wspflow patch plus a trigger rule (keywords, a callable matcher, or both)."""

    name: str
    patch: Union[str, Path, WeightPatch]
    keywords: Sequence[str] = ()
    matcher: Optional[Callable[[str], bool]] = None
    priority: int = 0
    alpha: float = 1.0
    case_sensitive: bool = False

    def matches(self, prompt: str) -> bool:
        if self.matcher is not None and self.matcher(prompt):
            return True
        text = prompt if self.case_sensitive else prompt.lower()
        return any((k if self.case_sensitive else k.lower()) in text for k in self.keywords)


@dataclass
class _Write:
    param: str
    idx: torch.Tensor  # flat entry indices (int64, on the parameter's device)
    orig: torch.Tensor  # original bits (int16 / int32 view)
    new: torch.Tensor  # patched bits


@dataclass
class _Skill:
    slot: SkillSlot
    order: int
    writes: List[_Write] = field(default_factory=list)

    @property
    def n_entries(self) -> int:
        return sum(int(w.idx.numel()) for w in self.writes)


def _flat_slots(d, shape: Tuple[int, ...]) -> torch.Tensor:
    ncol = int(shape[1]) if len(shape) >= 2 else 1
    if len(shape) > 2:
        ncol = int(torch.tensor(shape[1:]).prod())
    nrow = int(shape[0]) if shape else 1
    if isinstance(d, ReplaceDelta):
        return d.flat_indices.clone()
    if isinstance(d, SparseDelta):
        idx = d.indices
        if d.kind == "rows":
            return (idx.view(-1, 1) * ncol + torch.arange(ncol).view(1, -1)).reshape(-1)
        return (torch.arange(nrow).view(-1, 1) * ncol + idx.view(1, -1)).reshape(-1)
    return torch.arange(nrow * ncol)


class DynamicSkillRouter:
    def __init__(self, model: torch.nn.Module, strict: bool = True):
        self.model = model
        self.strict = strict
        self._params: Dict[str, torch.nn.Parameter] = dict(model.named_parameters())
        self._skills: Dict[str, _Skill] = {}
        self._active: List[str] = []
        self._allowed: Set[frozenset] = set()
        self.last_switch_ms: float = 0.0

    # ------------------------------------------------------------------ registration
    @property
    def skills(self) -> List[str]:
        return list(self._skills)

    @property
    def active(self) -> List[str]:
        return list(self._active)

    def register(self, slot: SkillSlot) -> Dict[str, int]:
        if self._active:
            raise RouterError("register skills while no skill is active (original bits are read at registration)")
        if slot.name in self._skills:
            raise RouterError(f"skill {slot.name!r} already registered")
        wp = load_patch(slot.patch)
        wp.validate()
        if wp.has_replace and float(slot.alpha) != 1.0:
            raise RouterError(f"{slot.name}: raw-bit replace patches only allow alpha = 1")
        sk = _Skill(slot, len(self._skills))
        missing = []
        with torch.no_grad():
            for name, d in wp.items():
                pk = resolve_param_key(name, self._params)
                if pk is None:
                    missing.append(name)
                    continue
                p = self._params[pk]
                if p.dtype not in _BITS:
                    raise RouterError(f"{slot.name}: parameter {pk} has dtype {p.dtype} (bf16/fp16/fp32 only)")
                if tuple(d.shape) != tuple(p.shape):
                    raise RouterError(f"{slot.name}: shape {tuple(d.shape)} != parameter {pk} {tuple(p.shape)}")
                if not p.data.is_contiguous():
                    raise RouterError(f"{slot.name}: parameter {pk} is not contiguous")
                iv = _BITS[p.dtype]
                flat = p.data.view(-1)
                idx = _flat_slots(d, tuple(p.shape)).to(p.device)
                cur = flat[idx]
                orig = cur.view(iv).clone()
                if isinstance(d, ReplaceDelta):
                    d.check_target(p, pk)
                    new = d.bits.view(iv).to(p.device).clone()
                else:
                    # SparseDelta values are [k, ncol] (rows) or [nrow, k] (cols): row-major order matches `idx`
                    vals = (d.values if isinstance(d, SparseDelta) else _dense_of(d)).reshape(-1)
                    upd = _add(cur.detach().float().cpu(), vals.float(), slot.alpha)
                    new = upd.to(device=p.device, dtype=p.dtype).view(iv).clone()
                sk.writes.append(_Write(pk, idx, orig, new))
        if missing and self.strict:
            raise RouterError(f"{slot.name}: tensors not found in model: {missing[:5]}")
        self._skills[slot.name] = sk
        return {"tensors": len(sk.writes), "entries": sk.n_entries}

    def unregister(self, name: str) -> None:
        if name in self._active:
            raise RouterError(f"deactivate {name!r} before unregistering it")
        self._skills.pop(name)

    def allow_pair(self, a: str, b: str) -> None:
        """Explicitly allow skills `a` and `b` to be active together (shared entries resolved by priority)."""
        self._allowed.add(frozenset((a, b)))

    # ------------------------------------------------------------------ conflicts
    def conflicts(self, a: str, b: str) -> Dict[str, int]:
        """Shared entries per parameter between two registered skills (empty dict: no conflict)."""
        out: Dict[str, int] = {}
        wa = {w.param: w for w in self._skills[a].writes}
        for w in self._skills[b].writes:
            if w.param in wa:
                n = int(torch.isin(w.idx, wa[w.param].idx).sum())
                if n:
                    out[w.param] = n
        return out

    def conflict_pairs(self, names: Iterable[str]) -> List[Tuple[str, str, Dict[str, int]]]:
        ns = list(dict.fromkeys(names))
        res = []
        for i in range(len(ns)):
            for j in range(i + 1, len(ns)):
                c = self.conflicts(ns[i], ns[j])
                if c:
                    res.append((ns[i], ns[j], c))
        return res

    # ------------------------------------------------------------------ switching
    def _write(self, w: _Write, bits: torch.Tensor) -> None:
        p = self._params[w.param]
        p.data.view(-1).view(_BITS[p.dtype])[w.idx] = bits

    def set_active(self, names: Sequence[str], on_conflict: str = "error") -> List[str]:
        """Make exactly `names` active. Returns the active list (in application order)."""
        want = list(dict.fromkeys(names))
        unknown = [n for n in want if n not in self._skills]
        if unknown:
            raise RouterError(f"unknown skills: {unknown}")
        if on_conflict not in ("error", "priority"):
            raise ValueError("on_conflict must be 'error' or 'priority'")
        pairs = self.conflict_pairs(want)
        unresolved = [(a, b, c) for a, b, c in pairs if frozenset((a, b)) not in self._allowed]
        if unresolved and on_conflict == "error":
            a, b, c = unresolved[0]
            raise RouterConflict(f"skills {a!r} and {b!r} write {sum(c.values())} common entries ({list(c)[:3]}); "
                                 "pass on_conflict='priority' or call allow_pair()")
        t0 = time.perf_counter()
        with torch.no_grad():
            overlap_before = bool(self.conflict_pairs(self._active))
            if pairs or overlap_before:
                for n in reversed(self._active):  # full rewrite: restore everything, then apply in priority order
                    for w in self._skills[n].writes:
                        self._write(w, w.orig)
                order = sorted(want, key=lambda n: (self._skills[n].slot.priority, self._skills[n].order))
                for n in order:
                    for w in self._skills[n].writes:
                        self._write(w, w.new)
                self._active = order
            else:  # disjoint fast path: touch only skills that change state
                for n in [n for n in self._active if n not in want]:
                    for w in self._skills[n].writes:
                        self._write(w, w.orig)
                for n in [n for n in want if n not in self._active]:
                    for w in self._skills[n].writes:
                        self._write(w, w.new)
                self._active = [n for n in self._active if n in want] + [n for n in want if n not in self._active]
        if torch.cuda.is_available() and any(p.is_cuda for p in self._params.values()):
            torch.cuda.synchronize()
        self.last_switch_ms = (time.perf_counter() - t0) * 1e3
        return list(self._active)

    def activate(self, names: Union[str, Sequence[str]], on_conflict: str = "error") -> List[str]:
        names = [names] if isinstance(names, str) else list(names)
        return self.set_active(self._active + [n for n in names if n not in self._active], on_conflict=on_conflict)

    def deactivate(self, names: Union[str, Sequence[str]]) -> List[str]:
        names = {names} if isinstance(names, str) else set(names)
        return self.set_active([n for n in self._active if n not in names], on_conflict="priority")

    def deactivate_all(self) -> None:
        self.set_active([], on_conflict="priority")

    def select(self, prompt: str) -> List[str]:
        return [n for n, s in self._skills.items() if s.slot.matches(prompt)]

    def route(self, prompt: str, on_conflict: str = "error") -> List[str]:
        """Activate exactly the skills whose trigger matches `prompt`."""
        return self.set_active(self.select(prompt), on_conflict=on_conflict)

    class _Using:
        def __init__(self, router: "DynamicSkillRouter", names, on_conflict):
            self.r, self.names, self.oc = router, names, on_conflict

        def __enter__(self):
            self.prev = self.r.active
            return self.r.set_active(self.names, on_conflict=self.oc)

        def __exit__(self, *exc):
            self.r.set_active(self.prev, on_conflict="priority")

    def using(self, names: Sequence[str], on_conflict: str = "error") -> "DynamicSkillRouter._Using":
        """`with router.using(["json"]): model.generate(...)` restores the previous active set afterwards."""
        return DynamicSkillRouter._Using(self, list(names), on_conflict)

    # ------------------------------------------------------------------ checks
    def check_restored(self) -> bool:
        """True when every entry touched by any registered skill holds its original bits (call with no skill active)."""
        for sk in self._skills.values():
            for w in sk.writes:
                p = self._params[w.param]
                if not torch.equal(p.data.view(-1).view(_BITS[p.dtype])[w.idx], w.orig):
                    return False
        return True

    def memory_bytes(self) -> int:
        return sum(w.idx.numel() * 8 + w.orig.numel() * w.orig.element_size() * 2
                   for sk in self._skills.values() for w in sk.writes)
