"""Whole-table metadata storage and statically declared selection capability."""
from ..ir.expr import ScalarType, ceil_div
from ..ir.nodes import Operation, VersionRef
from ..ir.types import Distribution, MetaLayout, Space, ValueKind


def check_selected_meta(c, op, inputs, r):
    if r is None:
        return False
    selecting = op.kind == 'meta.select_pop'
    selected = r.meta_entries is not None
    if not selecting and not (selected and op.kind.startswith('buffer.')):
        return False
    if not selected or r.space != Space.META or r.layout not in (MetaLayout.BROADCAST, MetaLayout.ONE_TO_ONE):
        c.error('META_SELECTED', 'select requires selected metadata declared at setup')
        return True
    state = c.scope.regions.get(r.id)
    if state is None:
        c.error('RESOURCE_SCOPE', 'setup metadata before filling or reading it')
        return True
    if c.scope.field_cascade is not None:
        c.error('UNSUPPORTED_META_CONTEXT', 'selected metadata currently serves ordinary VPU arrivals')
    if op.kind == 'buffer.push':
        value = inputs[0]
        producer = c.producers.get(value.id)
        if (value.type.kind != ValueKind.DRAM_READ or not isinstance(producer, Operation)
                or producer.kind != 'dram.read_meta_entries'):
            c.error('BUFFER_SOURCE', 'selected metadata needs one complete read_meta_entries table')
        if c.scope.flow_epochs.get(value.id) != c.scope.epoch:
            c.error('FLOW_LIFETIME', 'metadata DMA cannot cross another arrival before push')
        c.match_distribution(value.type.distribution, Distribution.shared(), 'metadata table source')
        if r.shape is not None:
            c.match_shape(value.type.shape, (r.meta_entries, *r.shape), 'complete metadata table')
        if value.type.dtype != r.dtype:
            c.error('DTYPE', 'metadata table dtype differs from its destination')
        state.filled = True
        state.version = VersionRef(r.id, op.id)
        state.writes += 1
    elif selecting:
        index = op.attrs.select
        if c.expression(index, ScalarType.INDEX):
            count = r.meta_entries
            if r.layout == MetaLayout.ONE_TO_ONE:
                count = ceil_div(count, r.distribution.extent)
            c.require(index >= 0, 'META_SELECT', 'negative metadata selection')
            c.require(index < count, 'META_SELECT', 'metadata selection exceeds the loaded table')
        if not state.filled:
            c.error('UNFILLED_HOLD', 'fill the complete metadata table before selecting')
        if op.outputs[0].version != state.version:
            c.error('VERSION', 'selected parameter must bind the current table version')
    else:
        c.error('META_SELECTED_PORT', 'selected metadata uses whole-table push and pop(select=...) only')
    return True


def prove_small_loop_domain(c, condition):
    """Prove a lane equality over complete bounded control domains, never samples.

    Structured loop strides exclude unreachable induction values. Bounds whose
    dependencies are absent are ignored, retaining a conservative superset.
    """
    from itertools import product
    from ..ir.expr import evaluate, free_symbols
    names = sorted(free_symbols(condition))
    domains, size = [], 1
    for name in names:
        symbol = c.scope.symbols.get(name)
        if symbol is None or symbol.type != ScalarType.INDEX:
            return None
        lo, hi = c.scope.facts.interval(symbol.expr)
        if type(lo) is not int or type(hi) is not int or hi < lo:
            return None
        size *= hi - lo + 1
        if size > 4096:
            return None
        domains.append(range(lo, hi + 1))
    found = False
    try:
        for values in product(*domains):
            bindings = dict(zip(names, values))
            reachable = True
            for loop in c.loop_nodes:
                if loop.variable.id not in bindings:
                    continue
                dependencies = free_symbols(loop.begin) | free_symbols(loop.end) | free_symbols(loop.step)
                if not dependencies.issubset(bindings):
                    continue
                begin, end, step = (evaluate(e, bindings) for e in (loop.begin, loop.end, loop.step))
                value = bindings[loop.variable.id]
                if step <= 0:
                    return None
                if not (begin <= value < end and (value - begin) % step == 0):
                    reachable = False
                    break
            if not reachable:
                continue
            found = True
            if evaluate(condition, bindings) is not True:
                return None
        return True if found else None
    except (ArithmeticError, KeyError, ValueError, TypeError):
        return None
