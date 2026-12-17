"""Derive optional logical ActBuf summaries without unrolling a program.

The verifier checks each pop independently, including paths and ownership
transfers for which one setup-time count does not exist.
"""
from dataclasses import replace

from ..ir.expr import Expr, ceil_div, const, free_symbols, maximum, same_expr
from ..ir.nodes import Block, Call, For, If, OnArrival, Operation, SemanticProgram
from ..ir.types import Space, ValueKind
from ..verification.loops import sum_effect


def summarize_activations(program: SemanticProgram) -> SemanticProgram:
    pending = {r.id for r in program.resources if r.space == Space.ACT and r.uses is None}
    if not pending:
        return program
    bindings: dict[str, set[str]] = {}
    counts: dict[str, Expr | None] = {}
    carries = []
    zero = const(0)

    def visit(block: Block, scope: set[str]) -> dict[str, Expr | None]:
        reads: dict[str, Expr | None] = {}

        def add(rid: str, delta: Expr | None) -> None:
            previous = reads.get(rid, zero)
            reads[rid] = None if previous is None or delta is None else previous + delta

        for node in block.statements:
            if isinstance(node, Operation):
                if node.kind in ('region.setup', 'buffer.pop', 'buffer.pop_at', 'buffer.pop_row'):
                    rid = node.attrs.resource.resource
                    if rid in pending:
                        if node.kind == 'region.setup':
                            bindings[rid] = scope.copy()
                        else:
                            add(rid, const(1))
                scope.update(v.id for v in node.outputs if v.type.kind == ValueKind.CONTROL)
            elif isinstance(node, (Call, OnArrival)):
                for rid, count in visit(node.body, scope).items():
                    add(rid, count)
            elif isinstance(node, If):
                visible = set(bindings)
                left = visit(node.then_body, scope.copy())
                right = visit(node.else_body, scope.copy())
                for rid in left.keys() | right.keys():
                    if rid not in visible:
                        # A branch-local activation does not exist on the
                        # other path. Its count applies to its own lifetime.
                        counts[rid] = left.get(rid, right.get(rid))
                        continue
                    a, b = left.get(rid, zero), right.get(rid, zero)
                    # Distinct counts on separate paths have no single summary.
                    add(rid, a if a is not None and b is not None and same_expr(a, b) else None)
            elif isinstance(node, For):
                visible = set(bindings)
                for carry in node.region_carries:
                    if carry.initial in pending:
                        carries.append(carry)
                        bindings[carry.parameter] = scope | {node.variable.id}
                        bindings[carry.result] = scope.copy()
                body = visit(node.body, scope | {node.variable.id})
                trips = ceil_div(maximum(node.end - node.begin, 0), node.step)
                for rid, count in body.items():
                    if rid not in visible:
                        # A region created inside the loop has a fresh lifetime
                        # at each iteration. Only an outer region accumulates.
                        counts[rid] = count
                    else:
                        add(rid, None if count is None else sum_effect(
                            count, node.variable.expr, node.begin, node.end, node.step, trips
                        ))
        return reads

    counts.update(visit(program.body, {p.id for p in program.parameters}))
    for carry in carries:
        a, b = counts.get(carry.parameter), counts.get(carry.result)
        if a is not None and b is not None and same_expr(a, b) and not free_symbols(a):
            counts[carry.initial] = counts[carry.backedge] = a
        else:
            # A carry shares one count across all ownership transfers.
            for rid in (carry.initial, carry.parameter, carry.backedge, carry.result):
                counts[rid] = None

    def materialize(resource):
        count = counts.get(resource.id)
        if count is None or free_symbols(count) - bindings.get(resource.id, set()):
            return resource
        return replace(resource, uses=count)

    return replace(program, resources=tuple(map(materialize, program.resources)))
