"""Resolve L0 kernel sites to L1 invocations before lowering any engine streams."""
from __future__ import annotations

from collections.abc import Iterator

from ..backend.errors import LoweringError
from ..ir.tile import Conditional, Control, EntryPoint, Instruction, Loop, Operand, OutputScope
from .control import parameters
from .protocols import DEFAULT_PROTOCOLS, Protocols
from .schedule import Branch, Entry, Node, Repeat, Schedule, Step, kernels


def bind_control(plan: Schedule, sites: dict[int, int],
                 protocols: Protocols = DEFAULT_PROTOCOLS) -> Control:
    g = plan.geometry.physical
    steps: set[Step] = set()

    def visit(nodes: tuple[Node, ...], prefill: bool) -> Iterator[Instruction]:
        for n in nodes:
            if isinstance(n, Repeat):
                yield Loop(n.variable, n.begin, n.end, n.step, tuple(visit(n.body, prefill)), n.tokens)
            elif isinstance(n, Branch):
                yield Conditional(n.condition, tuple(visit(n.yes, prefill)),
                                  tuple(visit(n.no, prefill)), n.cache_exit)
            else:
                steps.add(n.step)
                slot = sites[id(n)]
                call = protocols.resolve(n.step).bind(n, slot, g, prefill)
                if call.tile != slot:
                    raise LoweringError("protocol changed the source tile", n.loc)
                yield call

    def entry(e: Entry, prefill: bool) -> EntryPoint:
        body = tuple(visit(e.body, prefill))
        epilogue = None
        if prefill:
            # Prefill shares the audited decode HEAD tile and its selected lane program.
            head = next(sites[id(k)] for k in kernels(plan.decode.body) if k.step == Step.HEAD)
            bind_exit = protocols.resolve(Step.HEAD).epilogue
            assert bind_exit is not None
            epilogue = bind_exit(g, head)
            scope = OutputScope.REQUEST if Step.DRAIN in steps else OutputScope.LAST_TILE
            if epilogue.scope != scope:
                raise LoweringError("prefill epilogue outside the final residual lifetime")
            if not epilogue.calls or any(call.tile != head for call in epilogue.calls):
                raise LoweringError("prefill epilogue must consume the HEAD tile")
            available = {Operand.COUNT, Operand.ALL_ROWS}
            if scope == OutputScope.REQUEST:
                available.update((Operand.RESULT_FIRST, Operand.RESULT_ROWS))
            else:
                available.update((Operand.FIRST, Operand.ROWS))
            for call in epilogue.calls:
                for arg in call.arguments:
                    if isinstance(arg, Operand) and arg not in available:
                        raise LoweringError(f"unavailable prefill operand {arg.name} in {scope.name}")
        return EntryPoint(prefill, tuple(parameters(e, prefill).items()), e.program.preconditions, body, epilogue)

    entries = (entry(plan.decode, False), entry(plan.prefill, True))
    return Control(plan.geometry, plan.target, entries, frozenset(steps))
