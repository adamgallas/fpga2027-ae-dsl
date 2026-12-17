"""Recurrent contracts: ports, result types, constraints and effects."""
from ...ir.expr import ScalarType, as_expr
from ...ir.types import DType, Distribution, ValueKind, ValueType
from ...ir.nodes import EmptyAttrs, MluAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import arithmetic_reads
from .common import flow_types


def check_gated_delta_step(c, op, inputs):
    alpha, old = inputs[:2]
    local_distribution = Distribution.prefix(
        1
    ) if old.type.kind == ValueKind.FLOW else alpha.type.distribution
    if old.type.dtype != DType.F32 or alpha.type.dtype != DType.F32:
        c.error('DTYPE', 'initial state kernels use F32 state and arithmetic operands')
    if len(old.type.shape) != 2:
        c.error('STATE_SHAPE', 'recurrent state requires rank two')
        return True
    q, k, v, beta = inputs[2:]
    c.match_shape(alpha.type.shape, (as_expr(1),), 'Qwen GDN alpha')
    for operand, shape in ((q, (old.type.shape[1],)), (k, (old.type.shape[1],)),
                           (v, (old.type.shape[0],)), (beta, (as_expr(1),))):
        if operand.type.kind != ValueKind.HOLD:
            c.error('VPU_PORT', 'GDN local q/k/v/beta operands must be filled holds')
        else:
            c.read_hold(operand)
        c.match_shape(operand.type.shape, shape, 'GDN local operand')
        c.match_distribution(operand.type.distribution, local_distribution, 'GDN local operand')
        if operand.type.dtype != DType.F32:
            c.error('DTYPE', 'GDN operand must be F32')


def infer_gated_delta_step(kind, attrs, inputs, context):
    alpha, state = inputs[:2]
    t = state.type
    if t.kind == ValueKind.FLOW:
        return (
            ValueType(ValueKind.FLOW, t.dtype, t.shape, t.distribution),
            ValueType(ValueKind.FLOW, t.dtype, (t.shape[0],), Distribution.prefix(1))
        )
    return (
        ValueType(ValueKind.FLOW, t.dtype, t.shape, alpha.type.distribution),
        ValueType(ValueKind.FLOW, alpha.type.dtype, (t.shape[0],), alpha.type.distribution)
    )


def check_mlu_step(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    a = op.attrs
    x = inputs[0].type
    c.expression(a.reset, ScalarType.BOOL)
    for value in inputs[1:]:
        c.match_shape(value.type.shape, x.shape, 'MLU value/score/m/l/u')


def infer_mlu_step(kind, attrs, inputs, context):
    t = inputs[0].type
    return flow_types(t, (t.shape, t.shape, t.shape))


CONTRACTS = {
    'vpu.gated_delta_step':
    OpContract(
        EmptyAttrs, 6, 2, infer_gated_delta_step, arithmetic_reads, check_gated_delta_step,
        OperandPolicy.GDN, OpCategory.KERNEL
    ),
    'vpu.mlu_step':
    OpContract(
        MluAttrs, (2, 5), 3, infer_mlu_step, arithmetic_reads, check_mlu_step, OperandPolicy.MLU,
        OpCategory.KERNEL
    ),
}
