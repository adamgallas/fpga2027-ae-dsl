"""Normalization contracts: ports, result types, constraints and effects."""
from ...ir.expr import ScalarType
from ...ir.types import DType, DistributionKind, ValueKind
from ...ir.nodes import EmptyAttrs, RmsNormAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import arithmetic_reads
from .common import same_type


def check_rmsnorm(c, op, inputs):
    label = "LayerNorm" if op.kind == "vpu.layernorm" else "RMSNorm"
    attrs = op.attrs
    flow = inputs[0]
    held = inputs[1]
    wanted = ValueKind.META_HOLD
    if held.type.kind != wanted:
        c.error(
            'VPU_PORT',
            f'{op.kind} expects {wanted} on its second port; arbitrary flow joins are forbidden'
        )
    c.read_hold(held)
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{label} requires floating operands')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'phase-one {label} operates on one vector per lane')
    elif c.expression(attrs.eps, ScalarType.CONFIG):
        c.require(flow.type.shape[0] > 0, 'SHAPE', f'{label} dim must be positive')
        c.require(attrs.eps > 0.0, 'RMS_EPS', f'{label} eps must be positive')
    if held.type.distribution.kind != DistributionKind.SHARED:
        c.error('META_LAYOUT', f'{label} currently requires broadcast meta')
    c.match_shape(flow.type.shape, held.type.shape, f'{label} scale')
    if flow.type.dtype != held.type.dtype:
        c.error('DTYPE', f'{label} operand dtypes differ')


def infer_preserving(kind, attrs, inputs, context):
    return same_type(inputs)


def check_l2norm(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'L2 normalization requires one vector per lane')
    if c.expression(attrs.eps, ScalarType.CONFIG):
        c.require(attrs.eps > 0.0, 'L2_EPS', 'L2 eps must be positive')


def check_rmsnorm_no_scale(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    if c.expression(attrs.eps, ScalarType.CONFIG):
        c.require(attrs.eps > 0.0, 'RMS_EPS', 'RMSNorm eps must be positive')


def check_l1_normalize(c, op, inputs):
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')


CONTRACTS = {
    'vpu.layernorm':
    OpContract(
        RmsNormAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rmsnorm,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.rmsnorm':
    OpContract(
        RmsNormAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rmsnorm,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.rmsnorm_one_plus':
    OpContract(
        RmsNormAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rmsnorm,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.l2norm':
    OpContract(
        RmsNormAttrs, 1, 1, infer_preserving, arithmetic_reads, check_l2norm, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.rmsnorm_no_scale':
    OpContract(
        RmsNormAttrs, 1, 1, infer_preserving, arithmetic_reads, check_rmsnorm_no_scale,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.l1_normalize':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_l1_normalize,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
}
