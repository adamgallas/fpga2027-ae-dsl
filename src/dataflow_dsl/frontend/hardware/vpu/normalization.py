"""Normalization VPU interfaces; one typed adapter per operation."""
from __future__ import annotations
from ....ir.expr import as_expr
from ....layout import NormConvention
from ....ir.nodes import Value, RmsNormAttrs
from ...arguments import ScalarArg
from ...context import current_builder


def layernorm(flow: Value, scale: Value, *, eps: ScalarArg) -> Value:
    return current_builder().emit('vpu.layernorm', RmsNormAttrs(as_expr(eps)), (flow, scale))


def rmsnorm(flow: Value, scale: Value, *, eps: ScalarArg,
            convention: NormConvention = NormConvention.STANDARD) -> Value:
    if convention is NormConvention.ONE_PLUS:
        return rmsnorm_one_plus(flow, scale, eps=eps)
    if convention is not NormConvention.STANDARD:
        raise ValueError("invalid RMSNorm convention")
    return current_builder().emit('vpu.rmsnorm', RmsNormAttrs(as_expr(eps)), (flow, scale))


def rmsnorm_one_plus(flow: Value, scale: Value, *, eps: ScalarArg) -> Value:
    return current_builder().emit('vpu.rmsnorm_one_plus', RmsNormAttrs(as_expr(eps)), (flow, scale))


def l2norm(flow: Value, *, eps: ScalarArg) -> Value:
    return current_builder().emit('vpu.l2norm', RmsNormAttrs(as_expr(eps)), (flow,))


def rmsnorm_no_scale(flow: Value, *, eps: ScalarArg) -> Value:
    return current_builder().emit('vpu.rmsnorm_no_scale', RmsNormAttrs(as_expr(eps)), (flow,))


def l1_normalize(flow: Value) -> Value:
    return current_builder().emit('vpu.l1_normalize', inputs=(flow,))
