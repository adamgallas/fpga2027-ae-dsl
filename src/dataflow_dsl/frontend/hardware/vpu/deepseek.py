"""Deepseek VPU interfaces; one typed adapter per operation."""
from __future__ import annotations
from ....ir.expr import as_expr
from ....ir.nodes import Value, RopeAttrs
from ...arguments import IndexArg
from ...context import current_builder


def deepseek_mhc4_embed(flow: Value) -> Value:
    """Replicate a D-vector into four stream-major residual vectors."""
    return current_builder().emit('vpu.deepseek_mhc4_embed', inputs=(flow,))


def deepseek_mhc4_pre(logits: Value, residual: Value,
                      coefficients: Value) -> tuple[Value, Value, Value]:
    """Fixed V4 gates, Sinkhorn and mixing; return inner, mixed and post flows."""
    return current_builder().emit(
        'vpu.deepseek_mhc4_pre', inputs=(logits, residual, coefficients)
    ).outputs


def deepseek_mhc4_post(flow: Value, mixed: Value, post: Value) -> Value:
    """Return mixed[d,j] + post[d] * flow[j] for four local streams."""
    return current_builder().emit('vpu.deepseek_mhc4_post', inputs=(flow, mixed, post))


def deepseek_mhc4_head(logits: Value, residual: Value, coefficients: Value) -> Value:
    """Fixed V4 head gates and reduction to one D-vector per lane."""
    return current_builder().emit('vpu.deepseek_mhc4_head', inputs=(logits, residual, coefficients))


def rope_deepseek(flow: Value, params: Value, *, rotary_dim: IndexArg) -> tuple[Value, Value]:
    from ....ir.nodes import RopeAttrs
    return current_builder().emit(
        'vpu.rope_deepseek', RopeAttrs(as_expr(rotary_dim)), (flow, params)
    ).outputs


def inverse_rope_deepseek(flow: Value, params: Value, *, rotary_dim: IndexArg) -> Value:
    from ....ir.nodes import RopeAttrs
    return current_builder().emit(
        'vpu.inverse_rope_deepseek', RopeAttrs(as_expr(rotary_dim)), (flow, params)
    )
