"""Elementwise contracts: ports, result types, constraints and effects."""
from ...ir.expr import ScalarType, const
from ...ir.types import DType, DistributionKind, ValueKind, ValueType
from ...ir.nodes import OnArrival, Operation, EmptyAttrs, QuantAttrs, ScaleAttrs, SignedSqrtAttrs, SwigluOaiAttrs, FillAttrs, SplitAttrs, ClampAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import arithmetic_reads
from .common import flow_types, same_type


def check_add(c, op, inputs):
    flow = inputs[0]
    held = inputs[1]
    wanted = ValueKind.HOLD
    meta_arithmetic = held.type.kind == ValueKind.META_HOLD
    if held.type.kind == ValueKind.ACT_POP and op.kind in ('vpu.add', 'vpu.mul'):
        c.consume_activation(held)
    else:
        if held.type.kind != wanted and not meta_arithmetic:
            c.error('VPU_PORT', f'{op.kind} requires a saved operand on its second port')
        c.read_hold(held)
    if meta_arithmetic and held.type.distribution.kind != DistributionKind.SHARED:
        c.match_distribution(
            flow.type.distribution, held.type.distribution, 'per-lane parameter arithmetic'
        )
    if flow.type.dtype != held.type.dtype:
        c.error('DTYPE', 'VPU operand dtypes differ')
    c.match_shape(flow.type.shape, held.type.shape, op.kind)
    if not meta_arithmetic:
        c.match_distribution(flow.type.distribution, held.type.distribution, 'add hold')


def infer_preserving(kind, attrs, inputs, context):
    return same_type(inputs)


def check_row_dot(c, op, inputs):
    check_add(c, op, inputs)
    check_sigmoid(c, op, inputs)
    if len(inputs[0].type.shape) != 1:
        c.error('SHAPE', 'row dot requires one feature vector per lane')


def infer_row_dot(kind, attrs, inputs, context):
    return flow_types(inputs[0].type, ((const(1),),))


def check_signed_sqrt(c, op, inputs):
    check_sigmoid(c, op, inputs)
    if c.expression(op.attrs.min_abs, ScalarType.CONFIG):
        c.require(op.attrs.min_abs > 0.0, 'SIGNED_SQRT', 'signed square-root floor must be positive')


def check_bcast_mul(c, op, inputs):
    flow = inputs[0]
    held = inputs[1]
    wanted = ValueKind.HOLD
    meta_arithmetic = held.type.kind == ValueKind.META_HOLD
    if held.type.kind != wanted and (not meta_arithmetic):
        c.error(
            'VPU_PORT',
            f'{op.kind} expects {wanted} on its second port; arbitrary flow joins are forbidden'
        )
    c.read_hold(held)
    if meta_arithmetic and held.type.distribution.kind != DistributionKind.SHARED:
        c.match_distribution(
            flow.type.distribution, held.type.distribution, 'per-lane parameter arithmetic'
        )
    if flow.type.dtype != held.type.dtype:
        c.error('DTYPE', 'broadcast multiplier dtype differs')
    if len(held.type.shape) != 1:
        c.error('SHAPE', 'broadcast multiplier must be a one-dimensional score')
    elif c.expression(held.type.shape[0], ScalarType.INDEX):
        c.require(
            held.type.shape[0] == 1, 'SHAPE', 'broadcast multiplier requires one scalar per lane'
        )
    if not meta_arithmetic:
        c.match_distribution(flow.type.distribution, held.type.distribution, 'broadcast multiplier')


def check_sigmoid(c, op, inputs):
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')


def check_quant(c, op, inputs):
    check_sigmoid(c, op, inputs)
    source = inputs[0]
    if len(source.type.shape) != 1:
        c.error("QUANT_SHAPE", "quant requires one feature row per active lane")
    # Validate the rule independently of the frontend. The JSON decoder
    # reconstructs it, but in-memory IR may also be supplied by another pass.
    try:
        op.attrs.spec.__post_init__()
    except (ValueError, TypeError) as error:
        c.error("QUANT_SPEC", str(error))
    producer = c.producers.get(source.id)
    seen = set()
    while isinstance(producer, OnArrival):
        if producer.id in seen:
            c.error("FLOW_CONTEXT", "cyclic arrival chain")
            return
        seen.add(producer.id)
        producer = c.producers.get(producer.source)
    if isinstance(producer, Operation) and producer.kind == 'vpu.quant':
        c.error("QUANT_DUPLICATE", "cannot quantize an already converted value")


def check_scale(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    c.expression(attrs.scale, ScalarType.CONFIG)
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'VPU scale requires floating flow')


def check_silu_mul(c, op, inputs):
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'gated activation requires floating flow')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'gated activation expects a fused gate/up vector')
    elif c.expression(flow.type.shape[0], ScalarType.INDEX):
        c.require(flow.type.shape[0] % 2 == 0, 'SHAPE', 'gated activation input dim must be even')


def infer_silu_mul(kind, attrs, inputs, context):
    t = inputs[0].type
    return flow_types(t, ((t.shape[0] // 2,),))


def check_gelu_tanh_mul(c, op, inputs):
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'gated activation requires floating flow')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'gated activation expects a fused gate/up vector')
    elif c.expression(flow.type.shape[0], ScalarType.INDEX):
        c.require(flow.type.shape[0] % 2 == 0, 'SHAPE', 'gated activation input dim must be even')


def check_swiglu_oai(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    for parameter in (attrs.alpha, attrs.limit):
        if c.expression(parameter, ScalarType.CONFIG):
            c.require(parameter > 0.0, 'SWIGLU', 'alpha and limit must be positive')
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'gated activation requires floating flow')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'gated activation expects a fused gate/up vector')
    elif c.expression(flow.type.shape[0], ScalarType.INDEX):
        c.require(flow.type.shape[0] % 2 == 0, 'SHAPE', 'gated activation input dim must be even')


def check_clamp(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    a = op.attrs
    for bound in (a.lower, a.upper):
        if bound is not None:
            c.expression(bound, ScalarType.CONFIG)
    if a.lower is not None and a.upper is not None:
        c.require(a.lower <= a.upper, 'CLAMP', 'clamp bounds are reversed')


def check_div(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    x = inputs[0].type
    c.match_shape(inputs[1].type.shape, x.shape, 'elementwise division')
    if inputs[1].type.kind != ValueKind.HOLD:
        c.error('VPU_PORT', 'elementwise division requires a saved denominator')


def check_split(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    a = op.attrs
    x = inputs[0].type
    for n in a.sizes:
        c.expression(n, ScalarType.INDEX)
        c.require(n > 0, 'SHAPE', 'split sections must be nonempty')
    c.require(sum(a.sizes, const(0)) == x.shape[0], 'SHAPE', 'split must cover its input exactly')


def infer_split(kind, attrs, inputs, context):
    return flow_types(inputs[0].type, tuple((n,) for n in attrs.sizes))


def check_join(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    if len(inputs[1].type.shape) != 1:
        c.error('SHAPE', 'join requires a vector prefix')


def infer_join(kind, attrs, inputs, context):
    return flow_types(inputs[0].type, ((inputs[1].type.shape[0] + inputs[0].type.shape[0],),))


def check_gather(c, op, inputs):
    if len(inputs[0].type.shape) != 1:
        return
    x = inputs[0].type
    if x.dtype != DType.U32 or inputs[1].type.kind != ValueKind.HOLD:
        c.error('VPU_PORT', 'gather needs U32 index flow and saved score vector')
    if len(inputs[1].type.shape) != 1:
        c.error('SHAPE', 'gather source must be a vector')


def infer_gather(kind, attrs, inputs, context):
    t = inputs[0].type
    return (ValueType(ValueKind.FLOW, inputs[1].type.dtype, t.shape, t.distribution),)


def check_fill(c, op, inputs):
    attrs = op.attrs
    if not isinstance(attrs, FillAttrs):
        c.error('FILL', 'VPU fill needs value and dim')
    else:
        c.expression(attrs.value, ScalarType.CONFIG)
        c.expression(attrs.dim, ScalarType.INDEX)
        c.require(attrs.dim >= 1, 'SHAPE', 'fill dim must be positive')


def infer_fill(kind, attrs, inputs, context):
    return flow_types(inputs[0].type, ((attrs.dim,),))


CONTRACTS = {
    'vpu.row_dot':
    OpContract(
        EmptyAttrs, 2, 1, infer_row_dot, arithmetic_reads, check_row_dot,
        OperandPolicy.PRIMARY, OpCategory.PRIMITIVE
    ),
    'vpu.signed_sqrt':
    OpContract(
        SignedSqrtAttrs, 1, 1, infer_preserving, arithmetic_reads, check_signed_sqrt,
        OperandPolicy.PRIMARY, OpCategory.PRIMITIVE
    ),
    'vpu.add':
    OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_add, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.bcast_mul':
    OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_bcast_mul,
        OperandPolicy.PRIMARY, OpCategory.PRIMITIVE
    ),
    'vpu.mul':
    OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_add, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.sigmoid':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.gelu_erf':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.gelu_tanh':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.silu':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.softplus':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.exp':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_sigmoid, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.scale':
    OpContract(
        ScaleAttrs, 1, 1, infer_preserving, arithmetic_reads, check_scale, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.quant':
    OpContract(
        QuantAttrs, 1, 1, infer_preserving, arithmetic_reads, check_quant, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.silu_mul':
    OpContract(
        EmptyAttrs, 1, 1, infer_silu_mul, arithmetic_reads, check_silu_mul, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.gelu_tanh_mul':
    OpContract(
        EmptyAttrs, 1, 1, infer_silu_mul, arithmetic_reads, check_gelu_tanh_mul,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.swiglu_oai':
    OpContract(
        SwigluOaiAttrs, 1, 1, infer_silu_mul, arithmetic_reads, check_swiglu_oai,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.relu':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, None, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.sqrt':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, None, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.clamp':
    OpContract(
        ClampAttrs, 1, 1, infer_preserving, arithmetic_reads, check_clamp, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.div':
    OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_div, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.split':
    OpContract(
        SplitAttrs, 1, -1, infer_split, arithmetic_reads, check_split, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.join':
    OpContract(
        EmptyAttrs, 2, 1, infer_join, arithmetic_reads, check_join, OperandPolicy.LOCAL,
        OpCategory.PRIMITIVE
    ),
    'vpu.gather':
    OpContract(
        EmptyAttrs, 2, 1, infer_gather, arithmetic_reads, check_gather, OperandPolicy.LOCAL_INDEXED,
        OpCategory.PRIMITIVE
    ),
    'vpu.fill':
    OpContract(
        FillAttrs, 1, 1, infer_fill, arithmetic_reads, check_fill, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
}
