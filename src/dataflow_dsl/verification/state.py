"""Checks for local DRAM state streams and dense-prefix state cascades.

State addresses are effects, not saved ordinary holds. Loop-local instances of a
cascade read the current slot, then publish its successor; the node records the
intra-tile recurrence separately from temporal loop ordering.
"""

from ..ir.expr import ScalarType, as_expr, minimum, same_expr, select, logical_not, free_symbols
from ..ir.nodes import (
    Effect, EffectKind, For, If, OnArrival, Operation, RingStreamCascade, StateReadAttrs,
    VersionRef,
)
from ..ir.types import (
    DType, Distribution, DistributionKind, ResourceRole, Space, ValueKind, ValueType,
)


def _state_resource(c, resource, space):
    if (
        resource is None
        or resource.space != space
        or resource.role != ResourceRole.STATE
    ):
        c.error(
            "STATE_RESOURCE",
            "state port requires a declared persistent history in the correct space",
        )
        return False
    return True


def check_state_results(c):
    for keep in c.scope.state_results.values():
        condition = keep
        if c.scope.facts.prove(keep) is not True and keep.op == "lt":
            a, b = keep.args
            if c.scope.facts.prove(a <= b) is True:
                condition = logical_not(a == b)
        c.require(
            condition,
            "STATE_TERMINAL",
            "a released terminal state must be explicitly saved before leaving its scope",
        )


def _state_dma_source(c, value_id):
    arrival = c.producers.get(value_id)
    if isinstance(arrival, OnArrival) and arrival.parameter.id == value_id:
        read = c.producers.get(arrival.source)
        if (isinstance(read, Operation) and read.kind == "dram.read_state"
                and isinstance(read.attrs, StateReadAttrs)
                and read.attrs.position is None):
            return read
    return None


def _stream_cascade_source(c, node):
    read = c.producers.get(node.source)
    if (isinstance(read, Operation) and read.kind == "dram.read_state"
            and isinstance(read.attrs, StateReadAttrs) and read.attrs.position is None):
        return read
    return None


def _check_writeback_address(c, source, target):
    if source.resource != target.resource or len(source.indices) != len(target.indices):
        c.error("STATE_RESOURCE", "streamed GDN update must write back to its source state")
    else:
        for old_index, new_index in zip(source.indices, target.indices):
            c.require(old_index == new_index, "STATE_RESOURCE", "streamed GDN state indices differ")


def check_state_op(c, op, inputs, resource):
    kind = op.kind
    if kind not in (
        "dram.read_state",
        "dram.write_state",
        "ring.forward",
        "vpu.gated_delta_step",
    ):
        return False
    env = c.scope
    if kind == "dram.read_state":
        c.expression(op.attrs.reset, ScalarType.BOOL)
    if kind == "dram.read_state" and op.attrs.position is not None:
        c.require(op.attrs.reset == False, "STATE_RESET", "conv history uses causal padding, not whole-state reset")
        if (resource.space != Space.DRAM or resource.role != ResourceRole.WINDOW
                or resource.window is None):
            c.error("STATE_RESOURCE", "position-selected state reads require DRAM conv history")
            return True
        if resource.shape is None or len(resource.shape) != 2:
            c.error("SHAPE", "conv history must have shape [max_tokens,channels]")
            return True
        if env.context is not None:
            c.error("CONTROL_IN_VPU", "history DMA is issued outside VPU arithmetic")
        if c.expression(op.attrs.position, ScalarType.INDEX):
            c.require(op.attrs.position >= 1 - resource.window, "RANGE", "history read precedes causal padding range")
            c.require(op.attrs.position < resource.shape[0], "RANGE", "history read exceeds declared token range")
        env.epoch += 1
        return True
    if kind in ("dram.read_state", "dram.write_state"):
        if not _state_resource(c, resource, Space.DRAM):
            return True
    if kind == "dram.read_state":
        if env.context is not None:
            c.error("CONTROL_IN_VPU", "state DMA is issued outside VPU arithmetic")
        env.epoch += 1
    elif kind == "dram.write_state":
        value = inputs[0]
        step = c.producers.get(value.id)
        if isinstance(step, RingStreamCascade):
            read = _stream_cascade_source(c, step)
            if read is not None:
                _check_writeback_address(c, read.attrs.resource, op.attrs.resource)
        if isinstance(step, Operation) and step.kind == "vpu.gated_delta_step":
            read = _state_dma_source(c, step.inputs[1])
            if read is not None:
                _check_writeback_address(c, read.attrs.resource, op.attrs.resource)
        c.flow(value)
        if (value.type.distribution.kind != DistributionKind.AT_GROUP
                and not (value.type.distribution.kind == DistributionKind.PER_LANE
                         and c.scope.facts.prove(value.type.distribution.extent == 1) is True)):
            c.error("STATE_OWNER", "state save must have one actual sending group")
        c.match_shape(value.type.shape, resource.shape, "state save")
        if value.type.dtype != resource.dtype:
            c.error("DTYPE", "state save dtype differs")
        env.state_results.pop(value.id, None)
    elif kind == "ring.forward":
        cascade = env.cascade
        if cascade is None or op.attrs.cascade != cascade.id:
            c.error("CASCADE_FORWARD", "forward must belong to the enclosing state cascade")
        else:
            c.flow(inputs[0])
            c.match_shape(
                inputs[0].type.shape,
                cascade.state_parameter.type.shape,
                "forward state schema",
            )
            c.match_distribution(
                inputs[0].type.distribution,
                Distribution.prefix(cascade.active),
                "forward active groups",
            )
            if inputs[0].type.dtype != cascade.state_parameter.type.dtype:
                c.error("DTYPE", "forward state dtype differs")
            if isinstance(cascade, RingStreamCascade):
                producer = c.producers.get(inputs[0].id)
                if (not isinstance(producer, Operation) or producer.kind != "vpu.gated_delta_step"
                        or producer.inputs[1] != cascade.parameter.id
                        or producer.outputs[0].id != inputs[0].id):
                    c.error("CASCADE_FORWARD", "forward the updated state from this cascade's GDN step")
            env.cascade_forwards += 1
    else:
        alpha, old = inputs[:2]
        cascade = env.cascade
        streamed = old.type.kind == ValueKind.FLOW
        if env.context is None:
            c.error("NO_ARRIVAL", "GDN requires a real state or cascade arrival")
        if streamed:
            c.flow(old)
            if cascade is not None or _state_dma_source(c, old.id) is None:
                c.error("STATE_PORT", "local GDN state must arrive directly from DRAM read_state")
            c.match_distribution(old.type.distribution, Distribution.at_group(0), "local recurrent DMA")
            local_distribution = Distribution.prefix(1)
            if alpha.type.kind != ValueKind.HOLD:
                c.error("VPU_PORT", "DMA-driven GDN alpha must be a filled local hold")
            else:
                c.read_hold(alpha)
            c.match_distribution(alpha.type.distribution, local_distribution, "local alpha")
            env.state_results[op.outputs[0].id] = as_expr(False)
        elif (
            cascade is None
            or old.type.kind != ValueKind.CASCADE_STATE
            or old.id != cascade.state_parameter.id
        ):
            c.error(
                "CASCADE_STATE_PORT",
                "state update requires the current cascade's serial state input",
            )
        elif isinstance(cascade, RingStreamCascade):
            env.cascade_reads += 1
            if alpha.type.kind != ValueKind.HOLD:
                c.error("VPU_PORT", "DMA-driven cascade alpha must be a filled local hold")
            else:
                c.read_hold(alpha)
            c.match_distribution(alpha.type.distribution, Distribution.prefix(cascade.active), "cascade alpha")
        if not streamed:
            local_distribution = alpha.type.distribution
    return True


def enter_stream_cascade(c, node, env):
    env.cascade, env.cascade_reads, env.cascade_forwards = node, 0, 0
    if env.ring_pending:
        c.error("RING_REMAINDER", "receive outstanding messages before starting a state cascade")
    c.expression(node.active, ScalarType.INDEX)
    c.require(node.active >= 1, "LANES", "state cascade must have active groups")
    c.require(node.active <= c.p.hardware.m, "LANES", "state cascade exceeds m")
    source = env.values[node.source]
    read = _stream_cascade_source(c, node)
    if read is None or source.type.kind != ValueKind.DRAM_READ:
        c.error("STATE_PORT", "stream cascade requires a direct DRAM recurrent state read")
    else:
        resource = c.address(read.attrs.resource, (Space.DRAM,))
        _state_resource(c, resource, Space.DRAM)
    c.match_distribution(source.type.distribution, Distribution.at_group(0), "stream cascade seed")
    if node.effects:
        c.error("EFFECTS", "stream cascade binds a flow; DRAM effects belong to explicit read/write operations")


def leave_stream_cascade(c, node, env):
    if env.cascade_reads != 1:
        c.error("CASCADE_STATE_USE", "consume the incoming state exactly once per group")
    if env.cascade_forwards != 1:
        c.error("CASCADE_FORWARD", "forward exactly one updated state on every cascade path")
    expected = ValueType(ValueKind.FLOW, node.parameter.type.dtype, node.parameter.type.shape,
                         Distribution.at_group(node.active - 1))
    c.match_type(node.result.type, expected, "stream cascade terminal result")
    if node.result.context is not None or node.result.version is not None:
        c.error("CASCADE_RESULT", "terminal state is an arrival wire at the last active group")
    env.values[node.result.id] = node.result
    env.flow_epochs[node.result.id] = env.epoch
    env.state_results[node.result.id] = as_expr(False)
    env.cascade = None


def _unconditional_tile_visit(block, cascade_id, token_var, guarded=False):
    """Reject induction through paths/domains that select only some tiles."""
    for node in block.statements:
        if node.id == cascade_id:
            return not guarded
        if isinstance(node, If):
            nested_guard = guarded or token_var in free_symbols(node.condition)
            for child in (node.then_body, node.else_body):
                found = _unconditional_tile_visit(
                    child, cascade_id, token_var, nested_guard
                )
                if found is not None:
                    return found
        elif isinstance(node, (For, OnArrival)):
            nested_guard = guarded
            if isinstance(node, For):
                nested_guard |= any(
                    token_var in free_symbols(e)
                    for e in (node.begin, node.end, node.step)
                )
            found = _unconditional_tile_visit(
                node.body, cascade_id, token_var, nested_guard
            )
            if found is not None:
                return found
    return None
