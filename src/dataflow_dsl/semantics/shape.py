"""Logical types for resource transfers; arithmetic rules live with their contracts."""
from ..ir.expr import const, sub, minimum, same_expr
from ..ir.types import DType, Distribution, DistributionKind, MetaLayout, ValueKind, ValueType

STREAM_OPS = frozenset(
    {
        'topk.setup', 'topk.push', 'topk.pop', 'sparse.setup', 'sparse.push', 'sparse.pop',
        'wkv.entry_setup', 'wkv.push_append', 'wkv.entry_pop'
    }
)


def held_type(source: ValueType) -> ValueType:
    """One directed group-zero wire occupies the one-lane prefix."""
    distribution = source.distribution
    if distribution.kind == DistributionKind.AT_GROUP and same_expr(distribution.group, 0):
        distribution = Distribution.prefix(1)
    return ValueType(ValueKind.HOLD, source.dtype, source.shape, distribution)


def resource_types(
    kind, attrs, inputs, resources, shapes, rhs_type=None, ring_type=None, local_group=None
):
    """Only inference; legality and symbolic equality are verified separately."""
    if kind == 'vpu.hold':
        return (held_type(inputs[0].type),)
    if kind in STREAM_OPS:
        r = resources[attrs.resource.resource]
        if kind == 'topk.pop':
            return (
                ValueType(ValueKind.FLOW, r.dtype, r.shape, r.distribution),
                ValueType(ValueKind.FLOW, DType.U32, r.shape, r.distribution)
            )
        if kind == 'sparse.pop':
            return (ValueType(ValueKind.CONTROL, DType.U32, (), Distribution.shared()),)
        if kind == 'wkv.entry_pop':
            return (ValueType(ValueKind.RHS_POP, r.dtype, r.shape, Distribution.shared()),)
        return ()
    if kind == 'dram.read_state':
        r = resources[attrs.resource.resource]
        category = ValueKind.DRAM_READ
        shape = r.shape
        if kind == 'dram.read_state' and attrs.position is not None:
            return (ValueType(category, r.dtype, r.shape[1:], Distribution.prefix(1)),)
        return (ValueType(category, r.dtype, shape, Distribution.at_group(0)),)
    if kind == 'ring.queue_pop':
        r = resources[attrs.resource.resource]
        return (
            ValueType(
                ValueKind.RING_POP, r.dtype, (r.shape[3],),
                Distribution.prefix(attrs.end - attrs.begin)
            ),
        )
    if kind in ('ring.queue_setup', 'ring.queue_push'):
        return ()
    if kind == 'ring.pop':
        if ring_type is None:
            raise TypeError('ring reception requires matching sends')
        return (
            ValueType(
                ValueKind.RING_POP, ring_type.dtype, ring_type.shape,
                Distribution.prefix(attrs.lane)
            ),
        )
    if kind == 'ring.push':
        return ()
    if kind == 'ring.gather':
        t = inputs[0].type
        if t.distribution.extent is None:
            raise TypeError('gather requires a prefix-distributed input')
        return (
            ValueType(
                ValueKind.FLOW, t.dtype, (t.distribution.extent, *t.shape),
                Distribution.at_group(attrs.to)
            ),
        )
    if kind == 'dram.read_lookup':
        r = resources[attrs.resource.resource]
        return (ValueType(ValueKind.DRAM_READ, r.dtype, r.shape[1:], Distribution.prefix(1)),)
    if kind == 'meta.shift_pop':
        r = resources[attrs.resource.resource]
        distribution = Distribution.prefix(
            attrs.lane
        ) if local_group is None else Distribution.at_group(local_group)
        return (ValueType(ValueKind.META_HOLD, r.dtype, r.shape[1:], distribution),)
    if kind == 'dram.read_rope' and attrs.group is not None:
        r = resources[attrs.resource.resource]
        return (
            ValueType(
                ValueKind.DRAM_READ, r.dtype, r.shape[1:], Distribution.at_group(attrs.group)
            ),
        )
    if kind in ('dram.read_token', 'dram.read_rope', 'dram.read_embedding', 'dram.read_lookup_entries'):
        r = resources[attrs.resource.resource]
        return (
            ValueType(
                ValueKind.DRAM_READ, r.dtype, r.shape[1:],
                Distribution.prefix(sub(attrs.end, attrs.begin))
            ),
        )
    if kind == 'dram.read_meta_entries':
        r = resources[attrs.resource.resource]
        return (
            ValueType(ValueKind.DRAM_READ, r.dtype, (attrs.count, *r.shape), Distribution.shared()),
        )
    if kind == 'control.positions':
        return (
            ValueType(
                ValueKind.CONTROL, DType.U32, (sub(attrs.end, attrs.begin),), Distribution.shared()
            ),
        )
    if kind == 'dram.read_token_at':
        r = resources[attrs.resource.resource]
        return (
            ValueType(
                ValueKind.DRAM_READ, r.dtype, r.shape[1:],
                Distribution.at_group(attrs.group)
                if attrs.group is not None else Distribution.prefix(1)
            ),
        )
    if kind in ('dram.read_cache', 'dram.read_swa_cache'):
        r = resources[attrs.resource.resource]
        return (
            ValueType(
                ValueKind.DRAM_READ, r.dtype, (sub(attrs.end, attrs.begin), *r.shape[1:]),
                Distribution.shared()
            ),
        )
    if kind in ('dram.read_weight', 'dram.read_meta'):
        r = resources[attrs.resource.resource]
        distribution = Distribution.at_group(
            attrs.group
        ) if kind == 'dram.read_meta' and attrs.group is not None else Distribution.shared()
        return (ValueType(ValueKind.DRAM_READ, r.dtype, r.shape, distribution),)
    if kind == 'meta.select_pop':
        r = resources[attrs.resource.resource]
        distribution = Distribution.shared()
        if r.layout == MetaLayout.ONE_TO_ONE:
            width = r.distribution.extent
            distribution = Distribution.prefix(
                minimum(width, r.meta_entries - attrs.select * width)
            )
        return (ValueType(ValueKind.META_HOLD, r.dtype, r.shape, distribution),)
    if kind in ('buffer.pop', 'buffer.pop_at', 'buffer.pop_row'):
        r = resources[attrs.resource.resource]
        k = {
            'actbuf': ValueKind.ACT_POP,
            'vpubuf': ValueKind.HOLD,
            'vpu_state_reg': ValueKind.HOLD,
            'metabuf': ValueKind.META_HOLD
        }[r.space]
        shape = shapes.get(r.id, r.shape)
        if shape is None:
            raise KeyError(f'unresolved shape for {r.id}')
        if kind == 'buffer.pop_row':
            shape = shape[1:]
        distribution = r.distribution
        if kind == 'buffer.pop_at':
            distribution = Distribution.at_group(attrs.group)
        elif local_group is not None and distribution.kind == 'per_lane':
            distribution = Distribution.at_group(local_group)
        return (ValueType(k, r.dtype, shape, distribution),)
    if kind == 'wkv.pop':
        return (
            ValueType(ValueKind.RHS_POP, rhs_type.dtype, rhs_type.shape, rhs_type.distribution),
        )
    if kind == 'moe.read_batch_count':
        return (ValueType(ValueKind.CONTROL, DType.U32, (), Distribution.shared()),)
    if kind == 'moe.read_next_batch':
        r = resources[attrs.resource.resource]
        max_tokens = r.shape[1] if r.shape is not None and len(r.shape) > 1 else const(1)
        scalar = ValueType(ValueKind.CONTROL, DType.U32, (), Distribution.shared())
        ids = ValueType(ValueKind.CONTROL, DType.U32, (max_tokens,), Distribution.shared())
        return (ids, scalar, scalar)
    if kind == 'moe.score_pop':
        return (
            ValueType(ValueKind.HOLD, DType.F32, (const(1),), Distribution.prefix(attrs.count)),
        )
    return ()
