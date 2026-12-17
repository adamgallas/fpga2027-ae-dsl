"""Resource effects and reusable arithmetic operand effects."""
from ..ir.nodes import RowAttrs, MetaShiftAttrs
from ..ir.nodes import Effect, EffectKind, LookupAttrs, StateReadAttrs, GroupWriteAttrs, IndexedRangeAttrs, MoePublishAttrs, Operation, RangeAttrs, ResourceAddress, ResourceAttrs, VersionRef
from ..ir.types import ValueKind


def resource_effects(op: Operation, inputs):
    kind = op.kind
    attrs = op.attrs
    if kind == 'meta.select_pop':
        return (Effect(EffectKind.READ, attrs.resource, op.outputs[0].version),)
    if kind == 'ring.queue_setup':
        return (Effect(EffectKind.DECLARE, attrs.resource),)
    if kind == 'ring.queue_push':
        version = VersionRef(attrs.resource.resource, op.id)
        return (
            Effect(
                EffectKind.ENQUEUE, attrs.transport, VersionRef(attrs.transport.resource, op.id),
                attrs.to
            ), Effect(EffectKind.WRITE, attrs.resource, version, attrs.to)
        )
    if kind == 'ring.queue_pop':
        return (Effect(EffectKind.DEQUEUE, attrs.resource, op.outputs[0].version),)
    if kind in ('topk.setup', 'sparse.setup', 'wkv.entry_setup'):
        return (Effect(EffectKind.DECLARE, attrs.resource),)
    if kind in ('topk.push', 'sparse.push', 'wkv.push_append'):
        return (
            Effect(EffectKind.WRITE, attrs.resource, VersionRef(attrs.resource.resource, op.id)),
        )
    if kind in ('topk.pop', 'sparse.pop', 'wkv.entry_pop'):
        return (Effect(EffectKind.READ, attrs.resource, op.outputs[0].version),)
    if kind in ('dram.read_embedding', 'dram.read_lookup_entries'):
        return (Effect(EffectKind.READ, attrs.token_ids), Effect(EffectKind.READ, attrs.resource))
    if kind == 'dram.read_meta_entries':
        return (Effect(EffectKind.READ, attrs.resource),)
    if kind == 'dram.read_meta':
        return (Effect(EffectKind.READ, attrs.resource, group=attrs.group),)
    if kind == 'ring.push':
        return (
            Effect(
                EffectKind.ENQUEUE, attrs.resource, VersionRef(attrs.resource.resource, op.id),
                attrs.to
            ),
        )
    if kind == 'ring.pop':
        return tuple(
            (
                Effect(
                    EffectKind.DEQUEUE, attrs.resource,
                    VersionRef(attrs.resource.resource, link.send)
                ) for link in attrs.sends
            )
        )
    address = attrs.resource if isinstance(
        attrs, (
            RowAttrs, MetaShiftAttrs, ResourceAttrs, StateReadAttrs, RangeAttrs, LookupAttrs,
            IndexedRangeAttrs, GroupWriteAttrs, MoePublishAttrs
        )
    ) else None
    rid = address.resource if address is not None else None
    if kind == 'vpu.hold':
        return (Effect(EffectKind.DECLARE, address),
                Effect(EffectKind.WRITE, address, VersionRef(rid, op.id)))
    if kind == 'region.setup':
        return (Effect(EffectKind.DECLARE, address),)
    if kind == 'moe.setup':
        return (
            Effect(EffectKind.DECLARE, attrs.resource, VersionRef(attrs.resource.resource, op.id)),
        )
    if kind in ('moe.read_next_batch', 'moe.read_batch_count'):
        return (
            Effect(
                EffectKind.READ, attrs.resource, VersionRef(attrs.resource.resource, attrs.setup)
            ),
        )
    if kind == 'moe.score_pop':
        return (Effect(EffectKind.READ, attrs.resource, op.outputs[0].version),)
    if kind == 'moe.publish':
        return (Effect(EffectKind.WRITE, address, VersionRef(rid, attrs.setup)),) + tuple(
            (
                Effect(EffectKind.READ, ResourceAddress(v.version.resource), v.version)
                for v in inputs if v.type.kind == ValueKind.HOLD and v.version is not None
            )
        )
    if kind == 'buffer.push_at':
        return (Effect(EffectKind.WRITE, address, VersionRef(rid, op.id), attrs.group),)
    if kind == 'buffer.pop_at':
        return (Effect(EffectKind.ISSUE, address, op.outputs[0].version, attrs.group),)
    if (kind in ('dram.write_token', 'dram.write_token_at', 'dram.write_cache')
            and inputs and inputs[-1].type.kind == ValueKind.ACT_POP):
        value = inputs[-1]
        group = attrs.group if kind == 'dram.write_token_at' else None
        store = Effect(EffectKind.WRITE, address, VersionRef(rid, op.id), group)
        if value.version is None:
            return (store,)
        return (store, Effect(EffectKind.CONSUME, ResourceAddress(value.version.resource), value.version, group))
    if kind in ('dram.read_token_at', 'dram.write_token_at'):
        return (
            Effect(
                EffectKind.READ if kind == 'dram.read_token_at' else EffectKind.WRITE, address,
                None if kind == 'dram.read_token_at' else VersionRef(rid, op.id), attrs.group
            ),
        )
    if kind.startswith('dram.read_'):
        return (Effect(EffectKind.READ, address),)
    if kind in ('buffer.push_row_append', 'buffer.push_row', 'buffer.push', 'buffer.push_append',
                'dram.write_token', 'dram.write_cache', 'dram.write_swa_cache',
                'dram.write_conv_state'):
        return (Effect(EffectKind.WRITE, address, VersionRef(rid, op.id)),)
    if kind == 'dram.write_state':
        return (Effect(EffectKind.WRITE, address, VersionRef(rid, op.id)),)
    if kind in ('buffer.pop', 'buffer.pop_row', 'meta.shift_pop'):
        v = op.outputs[0]
        return (Effect(EffectKind.ISSUE, address,
                       v.version),) if v.type.kind == ValueKind.ACT_POP else ()
    if kind == 'wkv.push':
        return (Effect(EffectKind.ENQUEUE, address, VersionRef(rid, op.id)),)
    if kind == 'wkv.pop':
        return (Effect(EffectKind.DEQUEUE, address, op.outputs[0].version),)
    return ()


def arithmetic_reads(op, inputs):
    return tuple(
        Effect(EffectKind.CONSUME if v.type.kind == ValueKind.ACT_POP else EffectKind.READ,
               ResourceAddress(v.version.resource), v.version) for v in inputs
        if v.version is not None
    )


def gemm_consumes(op, inputs):
    return tuple(
        Effect(EffectKind.CONSUME, ResourceAddress(v.version.resource), v.version) for v in inputs
        if v.version is not None
    )
