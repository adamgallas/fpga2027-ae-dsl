"""Independent semantic checks, separate from construction and shape inference."""
from __future__ import annotations
from dataclasses import replace, fields, is_dataclass
from ..ir.expr import Expr, ScalarType, Stage, const, minimum, same_expr, select, substitute, logical_not, free_symbols
from ..ir.nodes import Effect, EffectKind, Operation, VersionRef, ControlRangeAttrs
from ..ir.control import bind_element
from ..ir.types import Distribution, Space, ValueKind, ValueType


def check_field_operand(c, value):
    node = c.scope.field_cascade
    if node is None or value.id not in {v.id for v in node.states}:
        c.error('CASCADE_STATE_PORT', 'MLU state must belong to this cascade')
        return
    c.scope.field_reads[value.id] = c.scope.field_reads.get(value.id, 0) + 1


def check_forward(c, op, inputs):
    if op.kind != 'ring.fields_forward':
        return False
    node = c.scope.field_cascade
    if node is None or op.attrs.cascade != node.id:
        c.error('CASCADE_FORWARD', 'field forward must belong to its enclosing cascade')
        return True
    if len(op.attrs.slots) != len(node.states) or len(op.attrs.valid) != len(node.field_groups):
        c.error('CASCADE_SCHEMA', 'forward slots and validity must match the declared field groups')
        return True
    present = [i for i in op.attrs.slots if i is not None]
    if present != list(range(len(inputs))):
        c.error('CASCADE_SCHEMA', 'forward ports must occur once, in field order')
        return True
    for group, valid in zip(node.field_groups, op.attrs.valid):
        c.expression(valid, ScalarType.BOOL)
        absent = [op.attrs.slots[i] is None for i in group]
        if any(absent):
            if not all(absent):
                c.error('CASCADE_SCHEMA', 'an absent payload omits the entire field group')
            c.require(logical_not(valid), 'CASCADE_VALIDITY', 'absent payload requires an invalid group')
    for index, target in zip(op.attrs.slots, node.states):
        if index is None:
            continue
        src = inputs[index]
        c.flow(src)
        c.match_type(src.type, replace(target.type, kind=ValueKind.FLOW), 'forward field schema')
    for group in node.field_groups:
        if all(op.attrs.slots[i] is not None for i in group):
            check_state_frame(c, [inputs[op.attrs.slots[i]] for i in group])
    c.scope.field_forwards.append(op)
    return True


def substitute_record(record, bindings):
    """Instantiate local controls for proof, keeping the original IR intact."""
    if isinstance(record, Expr): return substitute(record, bindings)
    if isinstance(record, tuple): return tuple(substitute_record(x, bindings) for x in record)
    if is_dataclass(record):
        return replace(record, **{f.name: substitute_record(getattr(record, f.name), bindings)
                                  for f in fields(record)})
    return record


def check_cascade(c, node, outer):
    """Check one symbolic group, then export only explicit terminal fields."""
    from .state import _unconditional_tile_visit
    c.scope = outer
    if outer.context is not None or outer.ring_pending:
        c.error('CASCADE_CONTEXT', 'finish the preceding arrival/transport before cascading')
    if any(x is None for x in (node.group, node.active, node.keep)) or not node.cond:
        c.error('CASCADE_STRUCTURE', 'field cascade requires a group and temporal domain')
        return [outer]
    c.expression(node.active, ScalarType.INDEX)
    c.expression(node.keep, ScalarType.BOOL)
    c.require(node.active > 0, 'LANES', 'cascade needs a nonempty prefix')
    c.require(node.active <= c.p.hardware.m, 'LANES', 'cascade prefix exceeds m')
    bindings = {}
    begin = None
    for binding in node.cond:
        value = outer.values.get(binding.source)
        producer = c.producers.get(binding.source)
        if (value is None or not isinstance(producer, Operation)
                or producer.kind != 'control.positions' or not isinstance(producer.attrs, ControlRangeAttrs)):
            c.error('CASCADE_COND_SOURCE', 'cond must reference a preceding control.positions sequence')
            return [outer]
        attrs, parameter = producer.attrs, binding.parameter
        if begin is not None:
            c.require(attrs.begin == begin, 'CASCADE_COND_DOMAIN', 'cond sequences must share positions')
        begin = attrs.begin
        c.require(attrs.end - attrs.begin == node.active, 'CASCADE_COND_EXTENT',
                  'every cond sequence must have exactly active entries')
        # Prove preparation for every entry, not just the first position.
        if free_symbols(binding.element) - outer.symbols.keys():
            c.error('SYMBOL_SCOPE', 'cond preparation may only use outer control symbols')
        preparation = outer.fork()
        c.scope = preparation
        c.symbol(replace(node.group, stage=Stage.CONTROL, lane_extent=None))
        preparation.facts.assume(node.group.expr < node.active)
        prepared = bind_element(binding.element, attrs.begin + node.group.expr)
        c.expression(prepared, parameter.type)
        c.scope = outer
        if (parameter.type != binding.element.type or parameter.stage != Stage.LANE
                or parameter.lane_extent is None or not same_expr(parameter.lane_extent, node.active)
                or parameter.lower is not None or parameter.upper is not None):
            c.error('CASCADE_COND_TYPE', 'cond parameters retain their scalar type, scope and active extent')
        bindings[parameter.id] = bind_element(binding.element, attrs.begin + node.group.expr)
    c.require(begin >= 0, 'STATE_POSITION', 'cascade positions are nonnegative')
    source = outer.values.get(node.source)
    if source is None:
        c.error('VALUE_SCOPE', 'cascade start must be a live score flow')
        return [outer]
    c.flow(source)
    if source.id in outer.arrivals:
        c.error('FLOW_LIFETIME', 'cascade cannot replay its score input')
    c.match_distribution(
        source.type.distribution, Distribution.prefix(node.active), 'cascade score prefix'
    )
    if not node.states or len(node.banks) != len(node.states) or len(
            node.results) != len(node.states):
        c.error('CASCADE_SCHEMA', 'every field needs a region, input and terminal result')
        return [outer]
    if (not node.field_groups or any(not group for group in node.field_groups)
            or tuple(i for group in node.field_groups for i in group) != tuple(range(len(node.states)))):
        c.error('CASCADE_SCHEMA', 'nonempty field groups must partition the declared fields in order')
        return [outer]
    if len({a.resource for a in node.banks}) != len(node.banks):
        c.error('CASCADE_SCHEMA', 'state fields must have distinct resources')
    recurrent = False
    initial_begin = begin
    for loop in c.loop_nodes:
        if (same_expr(begin, loop.variable.expr)
                and same_expr(node.active, minimum(begin + loop.step, loop.end) - begin)
                and same_expr(node.keep, minimum(begin + loop.step, loop.end) < loop.end)
                and _unconditional_tile_visit(loop.body, node.id, loop.variable.id) is True):
            recurrent = True
            initial_begin = loop.begin
    if len(node.versions) != len(node.banks):
        c.error('CASCADE_SCHEMA', 'every incoming field requires a content version')
        return [outer]
    if (node.group.type != ScalarType.INDEX or node.group.stage != Stage.LANE
            or node.group.lower != 0 or node.group.upper != c.p.hardware.m - 1
            or node.group.lane_extent is None or not same_expr(node.group.lane_extent, node.active)):
        c.error('CASCADE_GROUP', 'group domain is exactly [0,m), restricted by active')
    expected_effects = tuple(
        e for a, version in zip(node.banks, node.versions) for e in (
            Effect(EffectKind.READ, a, version),
            Effect(EffectKind.WRITE, a, VersionRef(a.resource, node.id))
        )
    )
    if not c.same_effects(node.effects, expected_effects):
        c.error('EFFECTS', 'cascade must retain each separate state field dependency')
    for a, state, version in zip(node.banks, node.states, node.versions):
        r = c.address(a, (Space.VPU,))
        if r is None: return [outer]
        region = outer.regions.get(r.id)
        if region is None:
            c.error('RESOURCE_SCOPE', 'cascade state requires setup before the tile loop')
            return [outer]
        elif version != region.version:
            c.error('VERSION', 'cascade input must bind the current field content')
        if r.shape is None:
            c.error('CASCADE_SCHEMA', 'state fields must have an explicit shape')
            return [outer]
        c.match_distribution(r.distribution, Distribution.prefix(1), 'resident field owner')
        c.match_type(
            state.type,
            ValueType(
                ValueKind.CASCADE_STATE, r.dtype, r.shape, Distribution.at_group(node.group.expr)
            ), 'incoming field'
        )
        if state.context != node.id or state.version is not None:
            c.error(
                'CASCADE_STATE_PORT',
                'incoming field must bind the local cascade, not a saved version'
            )
    child = outer.fork()
    c.scope = child
    c.symbol(node.group)
    child.facts.assume(node.group.expr < node.active)
    child.field_cascade, child.field_forwards, child.field_reads = node, [], {}
    child.field_updates = {}
    child.context = node.id
    child.context_distribution = Distribution.at_group(node.group.expr)
    c.match_type(
        node.parameter.type, replace(source.type, distribution=child.context_distribution),
        'local cascade score'
    )
    if node.parameter.context != node.id or node.parameter.version is not None:
        c.error('FLOW_CONTEXT', 'local score must belong to the cascade')
    child.values.update((v.id, v) for v in (node.parameter, *node.states))
    child.flow_epochs[node.parameter.id] = child.epoch
    def check_reference_types(record):
        if isinstance(record, Expr):
            if record.op == 'symbol' and record.symbol in bindings and record.type != bindings[record.symbol].type:
                c.error('EXPR_TYPE', 'local condition reference disagrees with its declared type')
            for arg in record.args: check_reference_types(arg)
        elif isinstance(record, tuple):
            for item in record: check_reference_types(item)
        elif is_dataclass(record):
            for f in fields(record): check_reference_types(getattr(record, f.name))
    check_reference_types(node.body)
    paths = c.walk(substitute_record(node.body, bindings), [child])
    terminal_valid = None
    end = begin + node.active
    if node.active.op == 'min':
        end = minimum(begin + node.active.args[0], begin + node.active.args[1])

    def at_terminal(expr):
        if same_expr(expr, begin + node.group.expr + 1):
            return end
        if same_expr(expr, begin + node.group.expr):
            return end - 1
        if expr.op == 'symbol' and expr.symbol == node.group.id:
            return node.active - 1
        return substitute(replace(expr, args=tuple(at_terminal(a) for a in expr.args)), {})

    for path in paths:
        c.scope = path
        if len(path.field_forwards) != 1:
            c.error('CASCADE_FORWARD', 'each group path must forward exactly once')
            continue
        read_groups = []
        for bank, indices in enumerate(node.field_groups):
            reads = [path.field_reads.get(node.states[i].id, 0) for i in indices]
            if len(set(reads)) != 1 or any(count > 1 for count in reads):
                c.error('CASCADE_STATE_USE', 'consume a complete field group once, or initialize without reading it')
            if any(reads):
                read_groups.append(bank)
        for rid in set(path.regions) - set(outer.regions):
            c.finish_region(rid)
        for rid in set(outer.regions) - {a.resource for a in node.banks}:
            if repr(path.regions[rid]) != repr(outer.regions[rid]):
                c.error(
                    'CASCADE_EFFECT',
                    'the template may read local holds but cannot modify outside regions'
                )
        forwarded = path.field_forwards[0]
        for bank in read_groups:
            previous_valid = substitute(
                forwarded.attrs.valid[bank], {node.group.id: node.group.expr - 1}
            )
            predecessor = previous_valid if recurrent else (node.group.expr == 0) | previous_valid
            c.require(predecessor, 'CASCADE_RESET',
                      'update requires valid predecessor state; initialize explicitly otherwise')
            # Prove an update has resident history, or a valid previous tile.
            # The initial tile may initialize with no old-state operands.
            first = {node.group.id: const(0)}
            if recurrent and begin.op == 'symbol':
                first[begin.symbol] = initial_begin
            unreachable = any(outer.facts.prove(substitute(p, first)) is False
                              for p in path.facts.predicates.values())
            filled = all(outer.regions[node.banks[i].resource].filled for i in node.field_groups[bank])
            if not unreachable and not filled:
                available = begin > initial_begin if recurrent else const(False)
                c.require((node.group.expr > 0) | available, 'CASCADE_RESET',
                          'the initial group cannot update an absent bank')
        flags = tuple(at_terminal(v) for v in forwarded.attrs.valid)
        if terminal_valid is not None and any(not same_expr(a, b)
                                              for a, b in zip(flags, terminal_valid)):
            c.error(
                'CASCADE_VALIDITY',
                'all paths must declare the same symbolic bank-validity expressions'
            )
        terminal_valid = flags
    c.scope = outer
    outer.arrivals.add(source.id)
    outer.epoch += 1
    for i, (a, v) in enumerate(zip(node.banks, node.results)):
        r = c.resources[a.resource]
        c.match_type(
            v.type,
            ValueType(
                ValueKind.FLOW, r.dtype, r.shape,
                Distribution.at_group(select(node.keep, 0, node.active - 1))
            ), 'terminal field'
        )
        if v.context is not None or v.version is not None:
            c.error('CASCADE_RESULT', 'terminal fields must be fresh arrival wires')
        outer.values[v.id] = v
        outer.flow_epochs[v.id] = outer.epoch
        bank = next(g for g, indices in enumerate(node.field_groups) if i in indices)
        valid = terminal_valid[bank] if terminal_valid else const(True)
        outer.state_results[v.id] = node.keep | logical_not(valid)
        outer.field_results[v.id] = logical_not(node.keep) & valid
        outer.regions[r.id].filled = True
        outer.regions[r.id].version = VersionRef(r.id, node.id)
        outer.regions[r.id].writes += 1
    return [outer]


def check_state_frame(c, values):
    """Kernel-specific framing constraints; transport itself has no M/L/U arity."""
    resolved = []
    for value in values:
        seen = set()
        while value.id in c.scope.branch_sources and value.id not in seen:
            seen.add(value.id)
            value = c.scope.values[c.scope.branch_sources[value.id]]
        resolved.append(value)
    producers = [c.producers.get(value.id) for value in resolved]
    for producer in producers:
        if isinstance(producer, Operation) and producer.kind == 'vpu.mlu_step':
            if tuple(value.id for value in resolved) != tuple(value.id for value in producer.outputs):
                c.error('CASCADE_SCHEMA', 'an MLU state frame preserves one update output in M/L/U order')
            return
