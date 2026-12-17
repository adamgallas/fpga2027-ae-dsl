"""Bind direct VPU operands to real arrivals during source capture.

An arrival is internal control IR, not a new copy or storage. Neighbouring
operations on the same wire can share its fragment. A Call, branch, loop,
or transfer remains a boundary. The independent verifier checks epochs,
operand ports, arrival sources, contexts and versions on expanded IR.
"""
from contextlib import contextmanager
from dataclasses import replace

from ..ir.nodes import Block, OnArrival, Operation
from ..ir.types import Space, ValueKind
from ..semantics.ops import is_vpu_operator


_WIRES = {ValueKind.DRAM_READ, ValueKind.RING_POP, ValueKind.FLOW}
_LOCAL = {'region.setup', 'buffer.pop', 'buffer.pop_at', 'buffer.pop_row', 'meta.select_pop', 'meta.shift_pop',
          'moe.score_pop'}


def arrival_operand(builder, kind, attrs, inputs):
    """Choose the *actual* wire, including nonzero ports such as GDN state."""
    if not builder._infer_arrivals or builder._context is not None:
        return None
    if kind.startswith('buffer.push'):
        space = builder._resources[attrs.resource.resource].space
        if space not in (Space.ACT, Space.VPU, Space.VPU_STATE_REG):
            return None
        if (space == Space.ACT and kind in ('buffer.push', 'buffer.push_append', 'buffer.push_at')
                and inputs[0].type.kind == ValueKind.DRAM_READ):
            # DDR can fill an activation directly without issuing a VPU op.
            return None
    elif not (kind.startswith(('vpu.', 'dram.write')) or kind in ('ring.push', 'ring.queue_push', 'topk.push')):
        return None
    sources = [v for v in inputs if v.type.kind in _WIRES]
    if len(sources) != 1:
        # Missing inputs and unsupported joins are reported by verification.
        return None
    source = sources[0]
    if not is_vpu_operator(kind) and source.context and source.context not in builder._inferred:
        # An explicitly delimited fragment or cascade controls its own exits.
        return None
    if (source.type.kind == ValueKind.FLOW and kind.startswith(('dram.write', 'buffer.push', 'vpu.hold'))
            and _previous(builder, source) is None
            and not any(getattr(loop.input, 'id', None) == source.id for loop in builder._loop_captures)):
        # Loop inputs can alias incoming DMA. Bind the first sink and any
        # following arithmetic to a single receiver for this iteration.
        # Other sinks can bind a live wire directly. In particular a GATHER
        # bundle or cascade terminal must retain its original producer.
        return None
    return source


def _previous(builder, source):
    block = builder._blocks[-1]
    index = len(block) - 1
    while index >= 0 and isinstance(block[index], Operation) and block[index].kind in _LOCAL:
        index -= 1
    previous = block[index] if index >= 0 else None
    if (isinstance(previous, OnArrival) and previous.id in builder._inferred
            and (source.id == previous.source or source.context == previous.id)):
        return index, previous
    return None


@contextmanager
def bind_arrival(builder, source):
    """Extend a compatible fragment or create one at this consumer."""
    block = builder._blocks[-1]
    match = _previous(builder, source)
    if match is not None:
        index, previous = match
        builder._blocks.append([*previous.body.statements, *block[index + 1:]])
        builder._context = previous.id
        try:
            yield previous.parameter if source.id == previous.source else source
        finally:
            builder._context = None
            body = Block(tuple(builder._blocks.pop()))
            block[index:] = [replace(previous, body=body)]
        return

    # A previously consumed receive may feed a second consumer through a
    # helper. Reuse its flow parameter, never issue another Ring POP.
    wire = builder._received.get(source.id, source)
    with builder.on(wire) as flow:
        builder._inferred.add(flow.context)
        if source.type.kind == ValueKind.RING_POP and wire is source:
            builder._received[source.id] = flow
        yield flow
