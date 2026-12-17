"""Transfer and control operation contracts."""
from ..contracts import OpContract, OpCategory

from ...ir.nodes import SparsePublishAttrs, MetaSelectAttrs, RingQueueSetupAttrs, RingQueuePushAttrs, RingQueuePopAttrs, RowAttrs, FieldForwardAttrs, MetaShiftAttrs, CascadeForwardAttrs, TopKStreamAttrs, StreamPushAttrs, SparseIndexAttrs
from ...ir.nodes import ControlRangeAttrs, EmbeddingAttrs, LookupAttrs, RingSendAttrs, RingReceiveAttrs, MetaReadAttrs, MetaEntriesAttrs, StateReadAttrs, GroupWriteAttrs, RingAttrs, IndexedRangeAttrs, MoeReadAttrs, MoePublishAttrs, MoeScoreAttrs, MoeSetupAttrs, RangeAttrs, ResourceAttrs
from ..shape import resource_types
from ..effects import resource_effects


def infer(kind, attrs, inputs, context):
    return resource_types(
        kind, attrs, inputs, context.resources, context.shapes, context.rhs_type, context.ring_type,
        context.local_group
    )


CONTRACTS = {
    'ring.queue_setup':
    OpContract(RingQueueSetupAttrs, 0, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.queue_push':
    OpContract(RingQueuePushAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.queue_pop':
    OpContract(RingQueuePopAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.push_row_append':
    OpContract(RowAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.push_row':
    OpContract(RowAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.pop_row':
    OpContract(RowAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'meta.shift_pop':
    OpContract(MetaShiftAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'meta.select_pop':
    OpContract(MetaSelectAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.fields_forward':
    OpContract(FieldForwardAttrs, -1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'topk.setup':
    OpContract(TopKStreamAttrs, -1, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'topk.push':
    OpContract(StreamPushAttrs, 1, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'topk.pop':
    OpContract(ResourceAttrs, 0, 2, infer, resource_effects, category=OpCategory.CONTROL),
    'sparse.setup':
    OpContract(TopKStreamAttrs, 0, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'sparse.push':
    OpContract(SparsePublishAttrs, 1, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'sparse.pop':
    OpContract(SparseIndexAttrs, 0, 1, infer, resource_effects, category=OpCategory.CONTROL),
    'wkv.entry_setup':
    OpContract(ResourceAttrs, 0, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'wkv.push_append':
    OpContract(ResourceAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'wkv.entry_pop':
    OpContract(ResourceAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_state':
    OpContract(StateReadAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_state':
    OpContract(ResourceAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.forward':
    OpContract(CascadeForwardAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'vpu.hold':
    OpContract(ResourceAttrs, 1, 1, infer, resource_effects, category=OpCategory.CONTROL),
    'region.setup':
    OpContract(ResourceAttrs, 0, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'dram.read_token':
    OpContract(RangeAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_lookup':
    OpContract(LookupAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_embedding':
    OpContract(EmbeddingAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_lookup_entries':
    OpContract(EmbeddingAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_token_at':
    OpContract(IndexedRangeAttrs, 1, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_rope':
    OpContract(RangeAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_cache':
    OpContract(RangeAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_swa_cache':
    OpContract(RangeAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_swa_cache':
    OpContract(RangeAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_conv_state':
    OpContract(RangeAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_weight':
    OpContract(ResourceAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_meta':
    OpContract(MetaReadAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.read_meta_entries':
    OpContract(MetaEntriesAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_token':
    OpContract(RangeAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_token_at':
    OpContract(IndexedRangeAttrs, 2, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'dram.write_cache':
    OpContract(RangeAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.push':
    OpContract(ResourceAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.push_at':
    OpContract(GroupWriteAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.push_append':
    OpContract(ResourceAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.pop_at':
    OpContract(GroupWriteAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'buffer.pop':
    OpContract(ResourceAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'wkv.push':
    OpContract(ResourceAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'wkv.pop':
    OpContract(ResourceAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.push':
    OpContract(RingSendAttrs, 1, 0, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.pop':
    OpContract(RingReceiveAttrs, 0, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'ring.gather':
    OpContract(RingAttrs, 1, 1, infer, resource_effects, category=OpCategory.TRANSFER),
    'control.positions':
    OpContract(ControlRangeAttrs, 0, 1, infer, resource_effects, category=OpCategory.CONTROL),
    'moe.setup':
    OpContract(MoeSetupAttrs, 0, 0, infer, resource_effects, category=OpCategory.CONTROL),
    'moe.read_next_batch':
    OpContract(MoeReadAttrs, 0, 3, infer, resource_effects, category=OpCategory.CONTROL),
    'moe.read_batch_count':
    OpContract(MoeReadAttrs, 0, 1, infer, resource_effects, category=OpCategory.CONTROL),
    'moe.score_pop':
    OpContract(MoeScoreAttrs, 0, 1, infer, resource_effects, category=OpCategory.CONTROL),
    'moe.publish':
    OpContract(MoePublishAttrs, 3, 0, infer, resource_effects, category=OpCategory.CONTROL),
}
