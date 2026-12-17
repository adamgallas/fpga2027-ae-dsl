"""Match semantic projections to the arrays consumed by the board layout.

Check compact layer coordinates independently of the shape of the matrices.
For head-indexed projections walk just the head index domain. This accepts
blocked, nested or affine traversals without materializing the model.
"""

from __future__ import annotations

from collections import Counter

from ..backend.errors import LoweringError
from ..ir import nodes as ir
from ..ir.expr import Expr, free_symbols, key, substitute, const
from ..ir.types import ResourceRole
from .schedule import Entry, Step, attrs_of, kernels
from .target import Geometry

type Shape = tuple[int, ...]


def _arrays(g: Geometry, step: Step) -> list[Shape]:
    """An array is addressed by its family axes followed by N,K."""
    h = g.hidden
    whole = g.layers
    full = whole // g.period
    recurrent = whole - full
    if step in (Step.ATTENTION, Step.APPEND):
        kv: list[Shape] = [(full, g.kv, g.head, h)] * 2
        if step == Step.APPEND:
            return kv
        return kv + [(full, g.queries, g.head, h)] * (1 + int(g.attn_gate)) + [(full, h, g.wo)]
    if step == Step.RECURRENT:
        return (
            [(recurrent, g.keys, g.key_dim, h)] * 2
            + [(recurrent, g.values, g.value_dim, h)] * 2
            + [(recurrent, g.values, 1, h)] * 2
            + [(recurrent, h, g.out_k)]
        )
    projection: list[Shape] = []
    if step in (Step.PUBLISH, Step.DECODE_EXPERTS):
        projection.append((whole, g.experts, h))
        if g.shared:
            projection.extend([(whole, 1, h), (whole, 2 * g.shared, h), (whole, h, g.shared)])
    if step in (Step.DRAIN, Step.DECODE_EXPERTS):
        projection.extend([(whole, g.experts, 2 * g.inter, h), (whole, g.experts, h, g.inter)])
    if step == Step.DENSE:
        projection.extend([(whole, 2 * g.inter, h), (whole, h, g.inter)])
    return projection


def _heads(index: Expr, loops: tuple[ir.For, ...], size: int) -> list[int]:
    """Evaluate only loop variables that define the bounded head coordinate."""
    needed = set(free_symbols(index))
    domain = []
    for loop in reversed(loops):
        if loop.variable.id in needed:
            domain.append(loop)
            for e in (loop.begin, loop.end, loop.step):
                needed.update(free_symbols(e))
    result = []
    env: dict[str, Expr] = {}

    def integer(e: Expr) -> int:
        value = substitute(e, env)
        if value.op != "const" or type(value.literal) is not int:
            raise LoweringError("head coordinate depends on a runtime request")
        return value.literal

    def walk(level: int) -> None:
        if level == 0:
            result.append(integer(index))
            if len(result) > size:
                raise LoweringError("projection exceeds its head domain")
            return
        loop = domain[level - 1]
        start, end, step = (integer(e) for e in (loop.begin, loop.end, loop.step))
        if step <= 0 or len(range(start, end, step)) > size:
            raise LoweringError("invalid projection traversal", loop.loc)
        for i in range(start, end, step):
            env[loop.variable.id] = const(i)
            walk(level - 1)
        env.pop(loop.variable.id, None)

    walk(len(domain))
    return result


def check_layout(entry: Entry, g: Geometry, context: int) -> dict[str, Expr]:
    """Return nontrivial index equalities for the layer interpreter."""
    obligations: dict[str, Expr] = {}
    p = entry.program
    declarations = {r.id: r for r in p.resources}
    full = g.layers // g.period
    axes = {ResourceRole.CACHE: (full, g.kv), ResourceRole.STATE: (g.layers - full, g.values)}
    widths = {ResourceRole.CACHE: g.head, ResourceRole.ROPE: g.rotation, ResourceRole.WINDOW: 128}
    for r in p.resources:
        if r.role in axes and r.family_bounds != axes[r.role]:
            raise LoweringError(f"invalid {r.role.name} family axes", r.loc)
        if r.role in widths:
            width = widths[r.role]
            if (
                not r.shape
                or len(r.shape) != 2
                or r.shape[1].literal != width
                or (r.shape[0].literal or 0) < context
            ):
                raise LoweringError(f"incompatible {r.role.name} payload", r.loc)
        if r.role == ResourceRole.STATE and tuple(x.literal for x in r.shape or ()) != (128, 128):
            raise LoweringError("invalid LA state dimensions", r.loc)
        if r.role == ResourceRole.WINDOW and (
            r.window is None
            or r.window.literal != 4
            or r.family_bounds not in ((g.layers - full, g.keys), (g.layers - full, g.values))
        ):
            raise LoweringError("invalid LA history layout", r.loc)

    accesses: dict[str, tuple[ir.Operation, tuple[ir.For, ...]]] = {}
    stores = {"dram.write_cache", "dram.write_conv_state", "dram.write_state"}

    def visit(block: ir.Block, loops: tuple[ir.For, ...]) -> None:
        for n in block.statements:
            if isinstance(n, ir.Operation) and (n.kind in stores or n.kind == "dram.read_weight"):
                accesses[n.id] = (n, loops)
            elif isinstance(n, ir.If):
                visit(n.then_body, loops)
                visit(n.else_body, loops)
            elif isinstance(n, ir.For):
                visit(n.body, (*loops, n))
            elif isinstance(n, (ir.OnArrival, ir.Call)):
                visit(n.body, loops)

    visit(p.body, ())
    for k in kernels(entry.body):
        shapes: dict[str, Shape] = {}
        heads: dict[str, list[int]] = {}
        for oid in k.origins:
            if oid not in accesses:
                continue
            op, loops = accesses[oid]
            if op.kind in ("dram.write_cache", "dram.write_conv_state"):
                address = attrs_of(op, ir.RangeAttrs).resource
            else:
                address = attrs_of(op, ir.ResourceAttrs).resource
            r = declarations[address.resource]
            if not address.indices or (op.kind in stores and len(address.indices) != 2):
                raise LoweringError("missing projection or persistent state index", op.loc)
            if key(address.indices[0]) != key(k.args[0]):
                obligations[oid] = address.indices[0]
            if not r.shape or any(type(d.literal) is not int for d in r.shape):
                raise LoweringError("weight shape required at deployment", op.loc)
            if op.kind == "dram.read_weight":
                shapes[r.id] = (*r.family_bounds, *(int(d.literal or 0) for d in r.shape))
            if k.step in (Step.ATTENTION, Step.APPEND, Step.RECURRENT) and len(address.indices) == 2:
                group = heads.setdefault(r.id, [])
                group.extend(_heads(address.indices[1], loops, r.family_bounds[1]))
        need = Counter(_arrays(g, k.step))
        actual = Counter(shapes.values())
        if actual != need:
            raise LoweringError(
                f"{k.step.name} projection mismatch, missing {need - actual}, extra {actual - need}", k.loc
            )
        for rid, group in heads.items():
            extent = declarations[rid].family_bounds[1]
            if group != list(range(extent)):
                raise LoweringError(f"{k.step.name} needs one ordered visit to each head", k.loc)
    return obligations
