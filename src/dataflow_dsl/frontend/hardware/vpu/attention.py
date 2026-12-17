"""Attention VPU interfaces; one typed adapter per operation."""
from __future__ import annotations
from ....ir.expr import as_expr, same_expr
from ....ir.nodes import Value, RopeAttrs, SoftcapAttrs, FlashSeedAttrs, CausalSoftmaxAttrs, TopKAttrs
from ...arguments import IndexArg, ScalarArg
from ...context import current_builder


def rope_full(flow: Value, params: Value) -> Value:
    """Pair the two halves of the full head."""
    return current_builder().emit('vpu.rope_full', inputs=(flow, params))


def rope_prefix(flow: Value, params: Value, *, rotary_dim: IndexArg) -> Value:
    """Pair the two halves of the prefix and preserve the remaining features."""
    width = as_expr(rotary_dim)
    # Full-width prefixes have identical pairing. Keep one canonical op while
    # still accepting the equivalent spelling in serialized programs.
    if isinstance(flow, Value) and len(flow.type.shape) == 1 and same_expr(width, flow.type.shape[0]):
        return rope_full(flow, params)
    return current_builder().emit('vpu.rope_prefix', RopeAttrs(width), (flow, params))


def rope_quarter(flow: Value, params: Value) -> Value:
    """Rotate the first quarter of the full head's split-half pairs."""
    return current_builder().emit('vpu.rope_quarter', inputs=(flow, params))


def softcap(flow: Value, *, cap: ScalarArg) -> Value:
    return current_builder().emit('vpu.softcap', SoftcapAttrs(as_expr(cap)), (flow,))


def flash_seed(trigger: Value, *, value_dim: IndexArg) -> tuple[Value, Value, Value]:
    return current_builder().emit(
        'vpu.flash_seed', FlashSeedAttrs(as_expr(value_dim)), (trigger,)
    ).outputs


def sink_seed(trigger: Value, sink: Value, *, value_dim: IndexArg) -> tuple[Value, Value, Value]:
    return current_builder().emit(
        'vpu.sink_seed', FlashSeedAttrs(as_expr(value_dim)), (trigger, sink)
    ).outputs


def softmax(flow: Value) -> Value:
    return current_builder().emit('vpu.softmax', inputs=(flow,))


def online_softmax(
    scores: Value, old_m: Value, old_l: Value, *, q_begin: IndexArg, q_end: IndexArg,
    key_begin: IndexArg, key_end: IndexArg, shared_query: bool = False,
    window: IndexArg | None = None, key_stride: IndexArg = 1, key_offset: IndexArg = 0,
) -> tuple[Value, Value, Value, Value]:
    op = current_builder().emit(
        'vpu.online_softmax',
        CausalSoftmaxAttrs(
            as_expr(q_begin), as_expr(q_end), as_expr(key_begin), as_expr(key_end), shared_query,
            as_expr(window) if window is not None else None,
            as_expr(key_stride), as_expr(key_offset),
        ), (scores, old_m, old_l)
    )
    return op.outputs


def row_div(numerator: Value, denominator: Value) -> Value:
    return current_builder().emit('vpu.row_div', inputs=(numerator, denominator))


def pv_update(pv: Value, old_o: Value, alpha: Value) -> Value:
    return current_builder().emit('vpu.pv_update', inputs=(pv, old_o, alpha))


def topk(flow: Value, *, k: IndexArg) -> tuple[Value, Value]:
    op = current_builder().emit('vpu.topk', TopKAttrs(as_expr(k)), (flow,))
    return op.outputs
