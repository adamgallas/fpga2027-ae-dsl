"""Check compact image indices and tile lifetimes without unrolling emitted code.

Layers have fixed image bounds. Interpret those loops for the proof only.
A single symbolic iteration represents every token tile, including its tail.
"""

from __future__ import annotations
from collections.abc import Iterator

from ..backend.errors import LoweringError
from ..ir.expr import Expr, Facts, Symbol, const, free_symbols, key, minimum, substitute
from .schedule import Branch, Entry, Kernel, Node, Repeat, Schedule, Step, kernels


def parameters(entry: Entry, prefill: bool) -> dict[str, Symbol]:
    """Bind semantic operands by use. Debug names and signature order are irrelevant."""
    if prefill:
        # The first position is the lower bound of a tile loop, even for a
        # layer-major graph with separate loops for every branch.
        def begins(body: tuple[Node, ...]) -> Iterator[Expr]:
            for n in body:
                if isinstance(n, Repeat):
                    if n.tokens:
                        yield n.begin
                    else:
                        yield from begins(n.body)
                elif isinstance(n, Branch):
                    yield from begins(n.yes)
                    yield from begins(n.no)

        expressions = list(begins(entry.body))
    else:
        expressions = [k.args[0] for k in kernels(entry.body) if k.step == Step.EMBED]
    roles = ("past", "count") if prefill else ("token", "past")
    ids = {p.id: p for p in entry.program.parameters}
    used = set().union(*(free_symbols(e) for e in expressions)) & ids.keys()
    if len(used) != 1 or len(ids) != 2:
        raise LoweringError(f"ambiguous {roles[0]} binding")
    first, second = next(iter(used)), next(iter(ids.keys() - used))
    return {roles[0]: ids[first], roles[1]: ids[second]}


def check_control(plan: Schedule, entry: Entry, cache_only: bool, coordinates: dict[str, Expr]) -> None:
    """Follow one complete request, proving each residual, route and cache handoff."""
    prefill = entry is plan.prefill
    roles = parameters(entry, prefill)
    g = plan.geometry
    past = roles["past"].expr
    count = roles["count"].expr if prefill else const(1)
    domains = {
        "past": (0, plan.target.context - 1),
        "count": (1, plan.target.request),
        "token": (0, g.vocab - 1),
    }
    facts = Facts()
    for role, sym in roles.items():
        lo, hi = domains[role]
        if sym.lower is None or sym.upper is None or sym.lower > lo or sym.upper < hi:
            raise LoweringError(f"host range exceeds {role} domain")
        facts.bounds[sym.id] = (lo, hi)
    facts.assume(past + count <= plan.target.context)
    env: dict[str, Expr] = {}
    layer = 0
    phase: Step | None = Step.BEGIN_ROUTES if prefill and g.experts else Step.EMBED
    position = past
    end = past + count
    tile_step = const(1)
    active = False
    tiles = 0
    fuel = 64 * (g.layers + 1)

    def same(a: Expr, b: Expr) -> bool:
        return key(a) == key(b) or facts.prove(a == b) is True

    def check(k: Kernel, *args: Expr) -> None:
        for oid in k.origins:
            if oid in coordinates and not same(substitute(coordinates[oid], env), args[0]):
                raise LoweringError("projection uses a different compact layer", k.loc)
        if len(args) != len(k.args) or any(not same(substitute(a, env), b) for a, b in zip(k.args, args)):
            raise LoweringError(f"{k.step.name} arguments violate layer or tile bounds", k.loc)

    def mixer() -> Step:
        if (layer + 1) % g.period:
            return Step.RECURRENT
        return Step.APPEND if cache_only and layer == g.layers - 1 else Step.ATTENTION

    def visit(body: tuple[Node, ...]) -> None:
        nonlocal fuel, layer, phase, position, end, active, tiles, tile_step, facts
        for n in body:
            fuel -= 1
            if fuel < 0:
                raise LoweringError("non-progressing layer schedule")
            if isinstance(n, Branch):
                cond = substitute(n.condition, env)
                take = facts.prove(cond)
                if n.cache_exit and not cache_only:
                    visit(n.no)
                elif take is not None:
                    visit(n.yes if take else n.no)
                else:
                    # A runtime guard is safe if either arm leaves the next
                    # consumer with the same residual, tile and route phase.
                    outer = facts
                    initial = (layer, phase, tiles, position, end, tile_step)
                    facts = outer.fork()
                    facts.assume(cond)
                    visit(n.yes)
                    joined = (layer, phase, tiles)
                    layer, phase, tiles, position, end, tile_step = initial
                    facts = outer.fork()
                    facts.assume(~cond)
                    visit(n.no)
                    if (layer, phase, tiles) != joined:
                        raise LoweringError("runtime branch changes the image traversal")
                    facts = outer
                continue
            if isinstance(n, Repeat):
                lo, hi, step = (substitute(a, env) for a in (n.begin, n.end, n.step))
                if n.tokens:
                    if active or not same(lo, past) or not same(hi, past + count):
                        raise LoweringError("token tiles must cover the full request exactly once")
                    if g.experts and not same(step, const(4)):
                        raise LoweringError("MoE routes assign lanes by position modulo four")
                    if not same(step, const(4)):
                        raise LoweringError("lane argmax requires one tile for every request up to four rows")
                    tile_step = step
                    active = True
                    tiles += 1
                    position = n.variable.expr
                    end = minimum(position + step, hi)
                    visit(n.body)
                    active = False
                    if phase not in (Step.DRAIN, None):
                        raise LoweringError("live residual at tile boundary")
                else:
                    if any(x.op != "const" or type(x.literal) is not int for x in (lo, hi, step)):
                        raise LoweringError("layer bounds must be known at deployment")
                    start, stop, stride = (int(x.literal or 0) for x in (lo, hi, step))
                    if stride <= 0 or len(range(start, stop, stride)) > g.layers:
                        raise LoweringError("layer loop exceeds image bounds")
                    for i in range(start, stop, stride):
                        env[n.variable.id] = const(i)
                        visit(n.body)
                    env.pop(n.variable.id, None)
                continue

            s = n.step
            if phase != s or (prefill and active != (s not in (Step.BEGIN_ROUTES, Step.DRAIN))):
                raise LoweringError(f"unexpected {s.name} at layer {layer}, expected {phase}", n.loc)
            if s == Step.BEGIN_ROUTES:
                check(n, count)
                phase = Step.EMBED if layer == 0 else Step.LOAD
            elif s in (Step.EMBED, Step.LOAD):
                if prefill:
                    check(n, position - past, minimum(position - past + tile_step, count))
                else:
                    check(n, roles["token"].expr)
                phase = mixer()
            elif s in (Step.ATTENTION, Step.APPEND, Step.RECURRENT):
                ai = layer // g.period
                if s == Step.RECURRENT:
                    check(n, const(layer - ai))
                else:
                    check(n, const(ai), position, end)
                if s == Step.APPEND:
                    phase = None
                    layer += 1
                elif g.experts:
                    phase = Step.PUBLISH if prefill else Step.DECODE_EXPERTS
                else:
                    phase = Step.DENSE
            elif s == Step.PUBLISH:
                check(n, const(layer))
                phase = Step.DRAIN
            elif s in (Step.DRAIN, Step.DENSE, Step.DECODE_EXPERTS):
                check(n, const(layer))
                layer += 1
                if layer == g.layers:
                    phase = None if prefill else Step.HEAD
                elif s == Step.DRAIN:
                    phase = Step.LOAD if cache_only and layer == g.layers - 1 else Step.BEGIN_ROUTES
                else:
                    phase = mixer()
            elif s == Step.HEAD:
                check(n)
                phase = None

    if prefill and g.experts and cache_only and g.layers == 1:
        phase = Step.EMBED
    visit(entry.body)
    if (
        phase is not None
        or layer != g.layers
        or tiles != (0 if not prefill else g.layers if g.experts else 1)
    ):
        raise LoweringError("incomplete image traversal")
