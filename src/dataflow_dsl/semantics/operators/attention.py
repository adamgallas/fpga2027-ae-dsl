"""Attention contracts: ports, result types, constraints and effects."""
from ...ir.expr import ScalarType, const, same_expr
from ...ir.types import DType, DistributionKind, ValueKind, ValueType
from ...ir.nodes import EmptyAttrs, RopeAttrs, SoftcapAttrs, FlashSeedAttrs, CausalSoftmaxAttrs, TopKAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import arithmetic_reads
from .common import flow_types, same_type


def check_rope(c, op, inputs):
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
        c.error('DTYPE', 'RoPE requires floating flow')
    if held.type.distribution.kind not in (DistributionKind.SHARED, DistributionKind.PER_LANE):
        c.error('META_LAYOUT', 'RoPE parameters need shared or one-to-one layout')
    if len(flow.type.shape) != 1 or len(held.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects a vector flow and a vector parameter row')
    else:
        d = flow.type.shape[0]
        c.require(d > 0, 'SHAPE', f'{op.kind} requires a positive head dim')
        c.require(d % 2 == 0, 'SHAPE', f'{op.kind} requires an even head dim')
        if isinstance(op.attrs, RopeAttrs):
            width = op.attrs.rotary_dim
            c.expression(width, ScalarType.INDEX)
            c.require(width > 0, 'SHAPE', 'rotary dimension must be positive')
            c.require(width <= d, 'SHAPE', 'rotary dimension exceeds head dim')
            c.require(width % 2 == 0, 'SHAPE', 'rotary dimension must be even')
            c.match_shape(held.type.shape, (width,), op.kind)
        else:
            c.match_shape(flow.type.shape, held.type.shape, op.kind)
            if op.kind == 'vpu.rope_quarter':
                c.require(d % 8 == 0, 'SHAPE', 'quarter RoPE requires a head dim divisible by eight')
    if held.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'RoPE parameters require floating values')


def infer_preserving(kind, attrs, inputs, context):
    return same_type(inputs)


def check_softcap(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    if c.expression(attrs.cap, ScalarType.CONFIG):
        c.require(attrs.cap > 0.0, 'SOFTCAP', 'softcap cap must be positive')


def check_flash_seed(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    if c.expression(attrs.value_dim, ScalarType.INDEX):
        c.require(attrs.value_dim > 0, 'SHAPE', 'Flash value dimension must be positive')


def infer_flash_seed(kind, attrs, inputs, context):
    return flow_types(inputs[0].type, ((const(1),), (const(1),), (attrs.value_dim,)))


def check_sink_seed(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', f'{op.kind} requires floating input')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', f'{op.kind} expects one vector per lane')
    if c.expression(attrs.value_dim, ScalarType.INDEX):
        c.require(attrs.value_dim > 0, 'SHAPE', 'Flash value dimension must be positive')
    sink = inputs[1]
    if sink.type.kind != ValueKind.META_HOLD:
        c.error('VPU_PORT', 'sink seed requires a scalar MetaHold')
    c.read_hold(sink)
    c.match_shape(sink.type.shape, (const(1),), 'attention sink')
    if sink.type.distribution.kind != DistributionKind.SHARED:
        c.match_distribution(sink.type.distribution, flow.type.distribution, 'per-head sink')
    if sink.type.dtype != flow.type.dtype:
        c.error('DTYPE', 'sink and state dtypes differ')


def check_softmax(c, op, inputs):
    flow = inputs[0]
    if op.kind == 'vpu.softmax' and flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'softmax requires floating flow')
    if op.kind == 'vpu.softmax' and len(flow.type.shape) != 1:
        c.error('SHAPE', 'softmax operates on one score vector per lane')


def check_online_softmax(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    if not isinstance(attrs, CausalSoftmaxAttrs):
        c.error('MASK', 'online softmax requires a causal mask specification')
    else:
        for expr in (attrs.q_begin, attrs.q_end, attrs.key_begin, attrs.key_end):
            c.expression(expr, ScalarType.INDEX)
        if c.expression(attrs.key_stride, ScalarType.INDEX):
            c.require(attrs.key_stride > 0, 'MASK', 'key position stride must be positive')
        c.expression(attrs.key_offset, ScalarType.INDEX)
        if attrs.window is not None and c.expression(attrs.window, ScalarType.INDEX):
            c.require(attrs.window > 0, 'MASK', 'sliding window must be positive')
        c.require(attrs.q_end > attrs.q_begin, 'MASK', 'query tile must be nonempty')
        c.require(attrs.key_end > attrs.key_begin, 'MASK', 'key block must be nonempty')
        if attrs.shared_query:
            c.require(
                attrs.q_end - attrs.q_begin == 1, 'MASK',
                'head-parallel queries share one token position'
            )
        elif flow.type.distribution.kind == DistributionKind.PER_LANE:
            c.require(
                attrs.q_end - attrs.q_begin == flow.type.distribution.extent, 'MASK',
                'token-parallel mask needs one query position per lane'
            )
        if len(flow.type.shape) != 1:
            c.error('SHAPE', 'online softmax needs a score vector')
        else:
            c.require(
                flow.type.shape[0] == attrs.key_end - attrs.key_begin, 'SHAPE',
                'online softmax key range must match the score block'
            )
    if len(inputs) == 3:
        for state in inputs[1:]:
            if state.type.kind != ValueKind.HOLD:
                c.error('VPU_PORT', 'online softmax state must be VPU holds')
            else:
                c.read_hold(state)
                if len(state.type.shape) != 1 or not same_expr(state.type.shape[0], const(1)):
                    c.error('SHAPE', 'online softmax m/l state must be scalar rows')
                c.match_distribution(
                    flow.type.distribution, state.type.distribution, 'online softmax state'
                )


def infer_online_softmax(kind, attrs, inputs, context):
    t = inputs[0].type
    return flow_types(t, (t.shape, (const(1),), (const(1),), (const(1),)))


def check_row_div(c, op, inputs):
    flow = inputs[0]
    held = inputs[1]
    wanted = ValueKind.HOLD
    if held.type.kind != wanted:
        c.error(
            'VPU_PORT',
            f'{op.kind} expects {wanted} on its second port; arbitrary flow joins are forbidden'
        )
    c.read_hold(held)
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'row_div requires floating operands')
    if flow.type.dtype != held.type.dtype:
        c.error('DTYPE', 'row_div operand dtypes differ')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'row_div numerator must be a vector')
    c.match_distribution(flow.type.distribution, held.type.distribution, 'row_div denominator')
    if len(held.type.shape) != 1:
        c.error('SHAPE', 'row_div denominator must be scalar')
    else:
        c.require(held.type.shape[0] == 1, 'SHAPE', 'row_div denominator must be scalar')


def check_pv_update(c, op, inputs):
    flow = inputs[0]
    held = inputs[1]
    wanted = ValueKind.HOLD
    if held.type.kind != wanted:
        c.error(
            'VPU_PORT',
            f'{op.kind} expects {wanted} on its second port; arbitrary flow joins are forbidden'
        )
    c.read_hold(held)
    if len(inputs) != 3:
        c.error('VPU_PORT', 'pv_update needs PV flow, old-o hold and alpha hold')
    else:
        old_o, alpha = inputs[1:]
        if old_o.type.kind != ValueKind.HOLD or alpha.type.kind != ValueKind.HOLD:
            c.error('VPU_PORT', 'pv_update state operands must be holds')
        else:
            c.read_hold(old_o)
            c.read_hold(alpha)
            c.match_distribution(flow.type.distribution, old_o.type.distribution, 'pv_update state')
            if len(alpha.type.shape) != 1 or not same_expr(alpha.type.shape[0], const(1)):
                c.error('SHAPE', 'pv_update alpha must be scalar')


def check_topk(c, op, inputs):
    attrs = op.attrs
    flow = inputs[0]
    c.expression(attrs.k, ScalarType.INDEX)
    if flow.type.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'top-k requires floating score flow')
    if len(flow.type.shape) != 1:
        c.error('SHAPE', 'top-k operates on one score vector per lane')
    elif c.expression(attrs.k, ScalarType.INDEX):
        c.require(attrs.k >= 1, 'TOPK', 'top-k must be positive')
        c.require(attrs.k <= flow.type.shape[0], 'TOPK', 'top-k exceeds score dim')


def infer_topk(kind, attrs, inputs, context):
    t = inputs[0].type
    return (
        ValueType(ValueKind.FLOW, t.dtype, (attrs.k,),
                  t.distribution), ValueType(ValueKind.FLOW, DType.U32, (attrs.k,), t.distribution)
    )


CONTRACTS = {
    'vpu.rope_full': OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rope, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.rope_prefix': OpContract(
        RopeAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rope, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.rope_quarter': OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_rope, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.softcap':
    OpContract(
        SoftcapAttrs, 1, 1, infer_preserving, arithmetic_reads, check_softcap,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.flash_seed':
    OpContract(
        FlashSeedAttrs, 1, 3, infer_flash_seed, arithmetic_reads, check_flash_seed,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.sink_seed':
    OpContract(
        FlashSeedAttrs, 2, 3, infer_flash_seed, arithmetic_reads, check_sink_seed,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.softmax':
    OpContract(
        EmptyAttrs, 1, 1, infer_preserving, arithmetic_reads, check_softmax, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
    'vpu.online_softmax':
    OpContract(
        CausalSoftmaxAttrs, 3, 4, infer_online_softmax, arithmetic_reads, check_online_softmax,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.row_div':
    OpContract(
        EmptyAttrs, 2, 1, infer_preserving, arithmetic_reads, check_row_div, OperandPolicy.PRIMARY,
        OpCategory.PRIMITIVE
    ),
    'vpu.pv_update':
    OpContract(
        EmptyAttrs, 3, 1, infer_preserving, arithmetic_reads, check_pv_update,
        OperandPolicy.PRIMARY, OpCategory.KERNEL
    ),
    'vpu.topk':
    OpContract(
        TopKAttrs, 1, 2, infer_topk, arithmetic_reads, check_topk, OperandPolicy.PRIMARY,
        OpCategory.KERNEL
    ),
}
