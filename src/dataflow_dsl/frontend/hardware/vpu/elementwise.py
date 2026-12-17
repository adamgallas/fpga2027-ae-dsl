"""Elementwise VPU interfaces; one typed adapter per operation."""
from __future__ import annotations
from ....ir.expr import as_expr
from ....quantization import DynamicInt, FloatFormat
from ....ir.nodes import Value, QuantAttrs, ScaleAttrs, SignedSqrtAttrs, SwigluOaiAttrs, FillAttrs
from ...arguments import IndexArg, ScalarArg
from ...context import current_builder


def add(flow: Value, hold: Value) -> Value:
    return current_builder().emit('vpu.add', inputs=(flow, hold))


def bcast_mul(flow: Value, scalar: Value) -> Value:
    return current_builder().emit('vpu.bcast_mul', inputs=(flow, scalar))


def mul(flow: Value, hold: Value) -> Value:
    return current_builder().emit('vpu.mul', inputs=(flow, hold))


def row_dot(flow: Value, hold: Value) -> Value:
    """Reduce the feature product to one scalar on each active lane."""
    return current_builder().emit('vpu.row_dot', inputs=(flow, hold))


def signed_sqrt(flow: Value, *, min_abs: ScalarArg = 1e-6) -> Value:
    """sign(x) * sqrt(max(abs(x), min_abs)); zero stays zero."""
    return current_builder().emit('vpu.signed_sqrt', SignedSqrtAttrs(as_expr(min_abs)), (flow,))


def sigmoid(flow: Value) -> Value:
    return current_builder().emit('vpu.sigmoid', inputs=(flow,))


def gelu_erf(flow: Value) -> Value:
    return current_builder().emit('vpu.gelu_erf', inputs=(flow,))


def gelu_tanh(flow: Value) -> Value:
    return current_builder().emit('vpu.gelu_tanh', inputs=(flow,))


def silu(flow: Value) -> Value:
    return current_builder().emit('vpu.silu', inputs=(flow,))


def softplus(flow: Value) -> Value:
    return current_builder().emit('vpu.softplus', inputs=(flow,))


def exp(flow: Value) -> Value:
    return current_builder().emit('vpu.exp', inputs=(flow,))


def scale(flow: Value, scale: ScalarArg) -> Value:
    return current_builder().emit('vpu.scale', ScaleAttrs(as_expr(scale)), (flow,))


def quant(value: Value, quant_spec: DynamicInt | FloatFormat) -> Value:
    """Declare a numerical conversion without selecting storage or a consumer."""
    if type(quant_spec) not in (DynamicInt, FloatFormat):
        raise TypeError("quant requires a DynamicInt or FloatFormat rule")
    return current_builder().emit('vpu.quant', QuantAttrs(quant_spec), (value,))


def silu_mul(flow: Value) -> Value:
    return current_builder().emit('vpu.silu_mul', inputs=(flow,))


def gelu_tanh_mul(flow: Value) -> Value:
    return current_builder().emit('vpu.gelu_tanh_mul', inputs=(flow,))


def swiglu_oai(flow: Value, *, alpha: ScalarArg, limit: ScalarArg) -> Value:
    return current_builder().emit(
        'vpu.swiglu_oai', SwigluOaiAttrs(as_expr(alpha), as_expr(limit)), (flow,)
    )


def relu(flow: Value) -> Value:
    return current_builder().emit('vpu.relu', inputs=(flow,))


def sqrt(flow: Value) -> Value:
    return current_builder().emit('vpu.sqrt', inputs=(flow,))


def clamp(flow: Value, *, lower: float | None = None, upper: float | None = None) -> Value:
    from ....ir.nodes import ClampAttrs
    return current_builder().emit(
        'vpu.clamp',
        ClampAttrs(
            as_expr(lower) if lower is not None else None,
            as_expr(upper) if upper is not None else None
        ), (flow,)
    )


def div(numerator: Value, denominator: Value) -> Value:
    """Elementwise division of equal-shaped vectors."""
    return current_builder().emit('vpu.div', inputs=(numerator, denominator))


def split(flow: Value, *, sizes: tuple[IndexArg, ...]) -> tuple[Value, ...]:
    from ....ir.nodes import SplitAttrs
    return current_builder().emit(
        'vpu.split', SplitAttrs(tuple((as_expr(n) for n in sizes))), (flow,)
    ).outputs


def join(flow: Value, prefix: Value) -> Value:
    return current_builder().emit('vpu.join', inputs=(flow, prefix))


def gather(indices: Value, source: Value) -> Value:
    return current_builder().emit('vpu.gather', inputs=(indices, source))


def fill(trigger: Value, *, value: ScalarArg, dim: IndexArg) -> Value:
    return current_builder().emit('vpu.fill', FillAttrs(as_expr(value), as_expr(dim)), (trigger,))
