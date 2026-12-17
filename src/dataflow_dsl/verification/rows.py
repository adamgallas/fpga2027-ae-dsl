"""Local row selection does not move data or create an arrival."""
from ..ir.expr import ScalarType, const, same_expr
from ..ir.nodes import VersionRef
from ..ir.types import Distribution, Space, MetaLayout


def check_row_op(c, op, inputs, r):
    if op.kind not in ('buffer.push_row', 'buffer.push_row_append', 'buffer.pop_row', 'meta.shift_pop'):
        return False
    if r is None:
        return True
    state = c.scope.regions.get(r.id)
    if state is None:
        c.error('RESOURCE_SCOPE', 'row/shift access needs setup on this path')
        return True
    if op.kind == 'meta.shift_pop':
        if r.space != Space.META or r.layout != MetaLayout.SHIFT_BROADCAST:
            c.error('META_LAYOUT', 'shifted supply requires SHIFT_BROADCAST')
        if r.shape is None or len(r.shape) != 2:
            c.error('META_SHAPE', 'shifted metadata must store four vector rows')
            return True
        c.require(r.shape[0] == 4, 'META_SHAPE', 'shifted metadata has four rows')
        c.expression(op.attrs.phase, ScalarType.INDEX)
        c.expression(op.attrs.lane, ScalarType.INDEX)
        c.require(op.attrs.phase >= 0, 'META_PHASE', 'phase must be nonnegative')
        c.require(op.attrs.phase < 4, 'META_PHASE', 'phase must be below four')
        c.require(op.attrs.lane > 0, 'LANES', 'shift broadcast requires active groups')
        c.require(op.attrs.lane <= c.p.hardware.m, 'LANES', 'shift broadcast exceeds m')
        if c.scope.field_cascade is not None:
            c.require(
                op.attrs.lane == c.scope.field_cascade.active, 'LANES',
                'metadata must cover the cascade prefix'
            )
    else:
        if c.scope.field_cascade is not None:
            c.error('ROW_LOCATION', 'group-0 row storage cannot be read from a distributed cascade')
        if r.space not in (Space.ACT, Space.VPU) or (r.append is not None and r.space != Space.ACT):
            c.error('ROW_RESOURCE', 'row access needs an ordinary ActBuf/VpuBuf matrix')
        if r.shape is None or len(r.shape) != 2:
            c.error('ROW_SHAPE', 'row storage has shape (entries, dim)')
            return True
        c.match_distribution(r.distribution, Distribution.prefix(1), 'local row storage')
        c.expression(op.attrs.index, ScalarType.INDEX)
        c.require(op.attrs.index >= 0, 'ROW_INDEX', 'row index must be nonnegative')
        c.require(op.attrs.index < r.shape[0], 'ROW_INDEX', 'row index exceeds storage')
    if op.kind == 'buffer.push_row_append':
        value = inputs[0]
        if r.space != Space.ACT or r.append is None:
            c.error('ROW_RESOURCE', 'row append requires ActBuf.setup(append=...)')
            return True
        c.flow(value)
        c.match_distribution(value.type.distribution, r.distribution, 'local row append')
        if value.type.dtype != r.dtype or len(value.type.shape) != 1:
            c.error('DTYPE', 'row append requires a vector with the region dtype')
            return True
        c.require(value.type.shape[0] * r.append == r.shape[1], 'ROW_SHAPE',
                  'append chunks must concatenate to one complete row')
        loops = c.loop_nodes[len(state.queue_setup_loops):]
        if (len(loops) != 2 or not same_expr(loops[0].begin, 0)
                or not same_expr(loops[0].end, r.append) or not same_expr(loops[0].step, 1)
                or not same_expr(loops[1].begin, 0) or not same_expr(loops[1].end, r.shape[0])
                or not same_expr(loops[1].step, 1) or not same_expr(op.attrs.index, loops[1].variable.expr)):
            c.error('UNSUPPORTED_ROW_APPEND', 'append traverses chunks, then every token row, exactly once')
        c.require(state.appended == 0, 'ROW_REFILL', 'one complete append traversal per region')
        state.appended += 1
        state.writes += 1
        state.row_append = True
        state.version = VersionRef(r.id, op.id)
    elif op.kind == 'buffer.push_row':
        if r.append is not None:
            c.error('ROW_RESOURCE', 'append regions require row.push_append')
        value = inputs[0]
        c.flow(value)
        c.match_distribution(value.type.distribution, r.distribution, 'local row fill')
        c.match_shape(value.type.shape, r.shape[1:], 'local row fill')
        if value.type.dtype != r.dtype:
            c.error('DTYPE', 'row fill dtype differs')
        if state.filled or state.lane_fills:
            c.error('ROW_REFILL', 'row initialization cannot overwrite existing contents')
        for begin, end in state.row_fills:
            c.require(
                (op.attrs.index < begin) | (op.attrs.index >= end), 'ROW_REFILL',
                'row initialized twice'
            )
        state.row_fills.append((op.attrs.index, op.attrs.index + 1))
        state.filled = c.filled_intervals(state.row_fills, r.shape[0])
        state.version = VersionRef(r.id, op.id)
        state.writes += 1
    else:
        if state.row_append:
            c.require(state.appended == r.append * r.shape[0], 'APPEND_INCOMPLETE',
                      'complete every row before GEMM reads')
        elif not state.filled:
            c.error('UNFILLED_HOLD', 'complete the row storage before selecting an entry')
        if op.outputs[0].version != state.version:
            c.error('VERSION', 'row/shift operand must bind the current buffer version')
        if r.space == Space.ACT:
            state.issued += 1
            if r.uses is not None:
                c.require(state.issued <= r.uses, 'ACT_OVERUSE', 'row pop is one logical GEMM use')
    return True
