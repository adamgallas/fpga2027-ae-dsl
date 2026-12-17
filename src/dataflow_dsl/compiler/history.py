"""Check logical Conv4 history and recurrent state against the grouped LA protocol."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..backend.errors import LoweringError
from ..ir import nodes as ir
from ..ir.expr import Expr, Facts, key, minimum
from .control import parameters
from .schedule import Branch, Entry, Kernel, Node, Repeat, Step, attrs_of
from .target import Geometry


def check_history(entry: Entry, g: Geometry, prefill: bool, ops: dict[str, ir.Operation]) -> None:
    """Bind history to the actual request position, independently of projection sizes."""
    if not g.keys:
        return
    declarations = {r.id: r for r in entry.program.resources}
    past = parameters(entry, prefill)["past"].expr
    facts = Facts()

    def same(a: Expr, b: Expr) -> bool:
        return key(a) == key(b) or facts.prove(a == b) is True

    def verify(k: Kernel, start: Expr, end: Expr) -> None:
        reads: dict[str, list[ir.StateReadAttrs]] = defaultdict(list)
        writes: dict[str, ir.ResourceAddress] = {}
        windows: Counter[int] = Counter()
        matrices = 0
        taps: dict[str, list[int]] = defaultdict(list)
        for oid in k.origins:
            op = ops[oid]
            if op.kind == "dram.read_state":
                read = attrs_of(op, ir.StateReadAttrs)
                reads[read.resource.resource].append(read)
            elif op.kind == "meta.select_pop":
                select = attrs_of(op, ir.MetaSelectAttrs)
                value = select.select.literal
                if type(value) is not int:
                    raise LoweringError("LA tap must be known at deployment", op.loc)
                taps[select.resource.resource].append(value)
            elif op.kind in ("dram.write_conv_state", "dram.write_state"):
                if op.kind == "dram.write_conv_state":
                    interval = attrs_of(op, ir.RangeAttrs)
                    if not same(interval.begin, start) or not same(interval.end, end):
                        raise LoweringError("LA history write misses the token tile", op.loc)
                    address = interval.resource
                    windows[declarations[address.resource].family_bounds[-1]] += 1
                else:
                    address = attrs_of(op, ir.ResourceAttrs).resource
                    matrices += 1
                if address.resource in writes:
                    raise LoweringError("repeated LA state write", op.loc)
                writes[address.resource] = address

        if matrices != 1 or windows != Counter((g.keys, g.keys, g.values)) or reads.keys() != writes.keys():
            raise LoweringError("LA requires three history streams and one recurrent state", k.loc)
        # E6 additions round after every tap, so both schedules must start
        # with the current row and visit histories in physical shift order.
        order = [2, 1, 0]
        if len(taps) != 3 or any(values != [3, *order] for values in taps.values()):
            raise LoweringError("LA convolution tap order differs from the history stream", k.loc)
        for rid, address in writes.items():
            sources = reads[rid]
            if any(
                tuple(map(key, a.resource.indices)) != tuple(map(key, address.indices))
                for a in sources
            ):
                raise LoweringError("LA reads and writes different state coordinates", k.loc)
            if declarations[rid].window is None:
                if (
                    len(sources) != 1
                    or sources[0].position is not None
                    or not same(sources[0].reset, start == 0)
                ):
                    raise LoweringError("LA recurrent reset must track the first token", k.loc)
            elif len(sources) != 3 or any(
                a.position is None or not same(a.position, start + tap - 3) or a.reset.literal is not False
                for tap, a in zip(order, sources)
            ):
                raise LoweringError("LA history read does not match its tap", k.loc)

    def visit(nodes: tuple[Node, ...], start: Expr, end: Expr) -> None:
        for n in nodes:
            if isinstance(n, Branch):
                visit(n.yes, start, end)
                visit(n.no, start, end)
            elif isinstance(n, Repeat):
                if n.tokens:
                    cursor = n.variable.expr
                    visit(n.body, cursor, minimum(cursor + n.step, n.end))
                else:
                    visit(n.body, start, end)
            elif n.step == Step.RECURRENT:
                verify(n, start, end)

    visit(entry.body, past, past + 1)
