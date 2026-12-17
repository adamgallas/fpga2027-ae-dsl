"""Recurrent VPU interfaces; one typed adapter per operation."""
from __future__ import annotations
from ....ir.expr import as_expr
from ....ir.nodes import Value
from ...context import current_builder
from ...builder import BuildError


def gated_delta_step(state: Value, q: Value, k: Value, v: Value, *, alpha: Value,
                     beta: Value) -> tuple[Value, Value]:
    return current_builder().emit(
        'vpu.gated_delta_step', inputs=(alpha, state, q, k, v, beta)
    ).outputs


def mlu_step(
    m: Value | None = None, l: Value | None = None, u: Value | None = None,
    value: Value | None = None, score: Value | None = None, *, reset: bool
) -> tuple[Value, Value, Value]:
    from ....ir.nodes import MluAttrs
    if type(reset) is not bool:
        raise BuildError('mlu_step reset must be True/False at each call; branch explicitly')
    if value is None or score is None:
        raise BuildError('mlu_step requires value and score')
    inputs: tuple[Value, ...]
    if reset:
        if any((old is not None for old in (m, l, u))):
            raise BuildError('initializing mlu_step has no old-state ports')
        inputs = (score, value)
    else:
        if m is None or l is None or u is None:
            raise BuildError('updating mlu_step requires all three old-state ports')
        inputs = (score, value, m, l, u)
    return current_builder().emit('vpu.mlu_step', MluAttrs(as_expr(reset)), inputs).outputs
