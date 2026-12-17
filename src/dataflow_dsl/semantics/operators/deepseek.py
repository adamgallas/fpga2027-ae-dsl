"""Deepseek contracts: ports, result types, constraints and effects."""
from ...ir.expr import ScalarType, const
from ...ir.types import ValueKind
from ...ir.nodes import EmptyAttrs, RopeAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import arithmetic_reads
from .common import flow_types, same_type


def check_deepseek_mhc4_embed(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    if inputs[0].type.kind != ValueKind.FLOW:
        c.error('VPU_PORT', 'DeepSeek mHC kernels require a real input flow')


def infer_four_streams(kind, attrs, inputs, context):
    t = inputs[0].type
    return flow_types(t, ((t.shape[0] * 4,) if len(t.shape) == 1 else (),))


def check_mhc_projection(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    kind = op.kind
    x = inputs[0].type
    if inputs[0].type.kind != ValueKind.FLOW:
        c.error('VPU_PORT', 'DeepSeek mHC kernels require a real input flow')
    if inputs[1].type.kind != ValueKind.HOLD:
        c.error('VPU_PORT', 'DeepSeek mHC residual must be a local saved hold')
    pre = kind == 'vpu.deepseek_mhc4_pre'
    c.match_shape(x.shape, (const(24 if pre else 4),), 'mHC projection logits')
    if inputs[2].type.kind != ValueKind.META_HOLD:
        c.error('VPU_PORT', 'mHC static coefficients require packed metadata')
    c.match_shape(inputs[2].type.shape, (const(27 if pre else 5),), 'mHC packed metadata')
    residual = inputs[1].type.shape
    if len(residual) != 1:
        c.error('SHAPE', 'mHC residual must be a flat stream-major vector')
    else:
        c.require(residual[0] > 0, 'SHAPE', 'mHC residual must be nonempty')
        c.require(residual[0] % 4 == 0, 'SHAPE', 'mHC residual has exactly four streams')


def infer_deepseek_mhc4_pre(kind, attrs, inputs, context):
    t = inputs[0].type
    r = inputs[1].type.shape
    d = r[0] if len(r) == 1 else const(0)
    return flow_types(t, ((d // 4,), (d,), (const(4),)))


def check_deepseek_mhc4_post(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    x = inputs[0].type
    if inputs[0].type.kind != ValueKind.FLOW:
        c.error('VPU_PORT', 'DeepSeek mHC kernels require a real input flow')
    if inputs[1].type.kind != ValueKind.HOLD:
        c.error('VPU_PORT', 'DeepSeek mHC residual must be a local saved hold')
    if inputs[2].type.kind != ValueKind.HOLD:
        c.error('VPU_PORT', 'mHC post coefficients are a dynamic local hold')
    c.match_shape(inputs[1].type.shape, (4 * x.shape[0],), 'mHC mixed residual')
    c.match_shape(inputs[2].type.shape, (const(4),), 'mHC post coefficients')


def infer_deepseek_mhc4_head(kind, attrs, inputs, context):
    t = inputs[0].type
    r = inputs[1].type.shape
    d = r[0] if len(r) == 1 else const(0)
    return flow_types(t, ((d // 4,),))


def check_rope_deepseek(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    a = op.attrs
    x = inputs[0].type
    c.expression(a.rotary_dim, ScalarType.INDEX)
    c.require(a.rotary_dim > 0, 'ROPE', 'rotary dimension must be positive')
    c.require(a.rotary_dim % 2 == 0, 'ROPE', 'rotary dimension must be even')
    c.require(
        a.rotary_dim < x.shape[0], 'ROPE',
        'DeepSeek split requires a nonempty NoPE prefix; inverse accepts the rotary suffix'
    )
    if inputs[1].type.kind != ValueKind.META_HOLD:
        c.error('VPU_PORT', 'RoPE requires meta')
    c.match_shape(inputs[1].type.shape, (a.rotary_dim,), 'RoPE coefficients')


def infer_rope_deepseek(kind, attrs, inputs, context):
    t = inputs[0].type
    return flow_types(t, ((t.shape[0] - attrs.rotary_dim,), (attrs.rotary_dim,)))


def check_inverse_rope_deepseek(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    a = op.attrs
    x = inputs[0].type
    c.expression(a.rotary_dim, ScalarType.INDEX)
    c.require(a.rotary_dim > 0, 'ROPE', 'rotary dimension must be positive')
    c.require(a.rotary_dim % 2 == 0, 'ROPE', 'rotary dimension must be even')
    c.require(
        a.rotary_dim == x.shape[0], 'ROPE',
        'DeepSeek split requires a nonempty NoPE prefix; inverse accepts the rotary suffix'
    )
    if inputs[1].type.kind != ValueKind.META_HOLD:
        c.error('VPU_PORT', 'RoPE requires meta')
    c.match_shape(inputs[1].type.shape, (a.rotary_dim,), 'RoPE coefficients')


def infer_inverse_rope_deepseek(kind, attrs, inputs, context):
    return same_type(inputs)


CONTRACTS = {
    'vpu.deepseek_mhc4_embed':
    OpContract(
        EmptyAttrs, 1, 1, infer_four_streams, arithmetic_reads, check_deepseek_mhc4_embed,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
    'vpu.deepseek_mhc4_pre':
    OpContract(
        EmptyAttrs, 3, 3, infer_deepseek_mhc4_pre, arithmetic_reads, check_mhc_projection,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
    'vpu.deepseek_mhc4_post':
    OpContract(
        EmptyAttrs, 3, 1, infer_four_streams, arithmetic_reads, check_deepseek_mhc4_post,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
    'vpu.deepseek_mhc4_head':
    OpContract(
        EmptyAttrs, 3, 1, infer_deepseek_mhc4_head, arithmetic_reads, check_mhc_projection,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
    'vpu.rope_deepseek':
    OpContract(
        RopeAttrs, 2, 2, infer_rope_deepseek, arithmetic_reads, check_rope_deepseek,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
    'vpu.inverse_rope_deepseek':
    OpContract(
        RopeAttrs, 2, 1, infer_inverse_rope_deepseek, arithmetic_reads, check_inverse_rope_deepseek,
        OperandPolicy.LOCAL, OpCategory.KERNEL
    ),
}
