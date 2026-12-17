"""Independent semantic checks, separate from construction and shape inference."""
from __future__ import annotations
from ..ir.expr import ScalarType, minimum, same_expr
from ..ir.nodes import VersionRef
from ..ir.types import Distribution, ResourceRole, Space, ValueKind


def check_queue_op(c, op, inputs):
    if not op.kind.startswith('ring.queue_'):
        return False
    from .checker import RegionState
    a = op.attrs
    r = c.address(a.resource, (Space.RING_QUEUE,))
    if r is None:
        return True
    if (r.role != ResourceRole.REGION or r.shape is None or len(r.shape) != 4
            or r.uses is not None or r.layout is not None or r.append is None):
        c.error('RING_QUEUE_RESOURCE', 'queue declares (tokens, groups, heads, dim) transport storage')
        return True
    tokens, groups, heads, dim = r.shape
    columns = groups * heads
    c.match_distribution(r.distribution, Distribution.shared(), 'ring queue addressing')
    c.require(r.append == columns, 'RING_QUEUE_RESOURCE', 'one column per declared head')
    if op.kind != 'ring.queue_pop':
        transport = c.address(a.transport, (Space.RING,))
        if transport is not None and transport.role != ResourceRole.FIFO:
            c.error('RING_RESOURCE', 'queue traffic must use the global ring')
    if op.kind == 'ring.queue_setup':
        if c.scope.context is not None:
            c.error('CONTROL_IN_VPU', 'reserve ring storage before producing its inputs')
        c.shape(r.shape)
        c.require(tokens > 0, 'RING_QUEUE_SHAPE', 'token tile must be nonempty')
        c.require(tokens <= c.p.hardware.m, 'RING_QUEUE_SHAPE', 'token tile exceeds source groups')
        c.require(groups > 0, 'RING_QUEUE_SHAPE', 'projection groups must be nonempty')
        c.require(heads > 0, 'RING_QUEUE_SHAPE', 'head domain must be nonempty')
        c.require(dim > 0, 'RING_QUEUE_SHAPE', 'payload must be nonempty')
        if r.id in c.scope.regions:
            c.error('DUPLICATE_SETUP', 'queue is already live')
        c.scope.regions[r.id] = RegionState(r.shape, queue_setup_loops=tuple(loop.id for loop in c.loop_nodes))
        return True
    state = c.scope.regions.get(r.id)
    if state is None:
        c.error('RESOURCE_SCOPE', 'queue operation requires a live setup')
        return True
    if c.scope.ring_pending:
        c.error('RING_REMAINDER', 'finish unbuffered ring traffic before queue traffic')
    # Counter summaries alone cannot prove that repeated operations address
    # distinct entries. Only loops entered after this queue's setup participate
    # in its traversal; enclosing tile/layer loops create fresh queue instances.
    setup_depth = len(state.queue_setup_loops)
    if tuple(loop.id for loop in c.loop_nodes[:setup_depth]) != state.queue_setup_loops:
        c.error('RESOURCE_SCOPE', 'queue escaped the loops containing its setup')
    repeats = [loop for loop in c.loop_nodes[setup_depth:]
               if c.scope.facts.prove(loop.end - loop.begin <= loop.step) is not True]
    if op.kind == 'ring.queue_push':
        value = inputs[0]
        if c.scope.context is None or value.type.kind != ValueKind.FLOW:
            c.error('RING_QUEUE_SOURCE', 'push requires a real VPU arrival flow')
        c.flow(value)
        c.match_shape(value.type.shape, (dim,), 'queued query')
        c.match_distribution(value.type.distribution, Distribution.prefix(tokens), 'source token groups')
        if value.type.dtype != r.dtype:
            c.error('DTYPE', 'queue payload dtype differs')
        for e in (a.head, a.to): c.expression(e, ScalarType.INDEX)
        c.require(a.head >= 0, 'RING_QUEUE_HEAD', 'negative head column')
        c.require(a.head < columns, 'RING_QUEUE_HEAD', 'head column exceeds allocation')
        c.require(a.to == (a.head % heads) % c.p.hardware.m, 'RING_QUEUE_DESTINATION', 'column h belongs to group h modulo m')
        c.require(state.issued == 0, 'RING_QUEUE_SEALED', 'cannot send after reception starts')
        ordered_loop = (len(repeats) == 1 and same_expr(a.head, repeats[0].variable.expr)
            and same_expr(repeats[0].step, 1) and same_expr(state.appended, repeats[0].begin))
        if not ordered_loop:
            if repeats:
                c.error('RING_QUEUE_ORDER', 'a repeated column write must advance the head index once per iteration')
            c.require(a.head == state.appended, 'RING_QUEUE_ORDER', 'send each head column in order once')
        state.appended += 1
        c.require(state.appended <= columns, 'RING_QUEUE_OVERFLOW', 'too many head columns')
        state.version = VersionRef(r.id, op.id)
        state.writes += 1
    else:
        if c.scope.context is not None:
            c.error('CONTROL_IN_VPU', 'queue reception starts a new arrival')
        c.require(state.appended == columns, 'RING_QUEUE_UNFILLED', 'send all head columns before reception')
        if op.outputs[0].version != state.version:
            c.error('VERSION', 'queue pop must bind its completed input version')
        for e in (a.group, a.token, a.begin, a.end): c.expression(e, ScalarType.INDEX)
        c.require(a.group >= 0, 'RING_QUEUE_GROUP', 'negative projection group')
        c.require(a.group < groups, 'RING_QUEUE_GROUP', 'projection group exceeds allocation')
        c.require(a.token >= 0, 'RING_QUEUE_TOKEN', 'negative token row')
        c.require(a.token < tokens, 'RING_QUEUE_TOKEN', 'token row exceeds allocation')
        c.require(a.begin >= 0, 'RING_QUEUE_HEAD', 'negative head range')
        c.require(a.end <= heads, 'RING_QUEUE_HEAD', 'head range exceeds allocation')
        c.require(a.end > a.begin, 'RING_QUEUE_HEAD', 'empty head range')
        aligned = any(same_expr(a.begin, loop.variable.expr) and same_expr(loop.begin, 0)
                      and same_expr(loop.step, c.p.hardware.m) for loop in c.loop_nodes)
        if not aligned:
            c.require(a.begin % c.p.hardware.m == 0, 'RING_QUEUE_HEAD', 'head range starts at a physical prefix')
        c.require(a.end == minimum(a.begin + c.p.hardware.m, heads), 'RING_QUEUE_HEAD', 'receive one complete head tile')
        # An ordered rectangular loop visits (token, head-block) exactly once.
        # Scalar/unrolled uses must agree with the same running cursor.
        token_loop = next((loop for loop in c.loop_nodes if same_expr(a.token, loop.variable.expr)
            and same_expr(loop.begin, 0) and same_expr(loop.end, tokens) and same_expr(loop.step, 1)), None)
        head_loop = next((loop for loop in c.loop_nodes if same_expr(a.begin, loop.variable.expr)
            and same_expr(loop.begin, 0) and same_expr(loop.end, heads)
            and same_expr(loop.step, c.p.hardware.m)), None)
        group_loop = next((loop for loop in c.loop_nodes if same_expr(a.group, loop.variable.expr)
            and same_expr(loop.begin, 0) and same_expr(loop.end, groups) and same_expr(loop.step, 1)), None)
        ordered_groups = (same_expr(groups, 1) and same_expr(a.group, 0)) or (
            token_loop is not None and group_loop is not None
            and c.loop_nodes.index(token_loop) < c.loop_nodes.index(group_loop)
            and (head_loop is None or c.loop_nodes.index(group_loop) < c.loop_nodes.index(head_loop)))
        rectangular = ordered_groups and token_loop is not None and (
            (head_loop is not None and c.loop_nodes.index(token_loop) < c.loop_nodes.index(head_loop))
            or (same_expr(a.begin, 0) and c.scope.facts.prove(heads <= c.p.hardware.m) is True))
        matched = {loop.id for loop in (token_loop, group_loop, head_loop) if loop is not None}
        if any(loop.id not in matched for loop in repeats):
            c.error('RING_QUEUE_ORDER', 'every repeated receive must advance its token/group/head coordinate')
        if rectangular:
            c.require(state.issued == 0, 'RING_QUEUE_ORDER', 'rectangle must begin with an unread queue')
        else:
            c.require(state.issued == a.token * columns + a.group * heads + a.begin, 'RING_QUEUE_ORDER', 'receive in token-major/head-tile order')
        state.issued += a.end - a.begin
        c.require(state.issued <= tokens * columns, 'RING_QUEUE_OVERUSE', 'queue entry consumed more than once')
        c.scope.epoch += 1
    return True
