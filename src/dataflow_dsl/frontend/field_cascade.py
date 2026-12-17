"""Compressor cascades: one local template, separate framed M/L/U fields."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from ..ir.expr import Expr, Symbol, Stage, as_expr, select
from ..ir.nodes import Block, Effect, EffectKind, FieldForwardAttrs, Operation, ResourceAddress, RingFieldCascade, Value, VersionRef, ControlBinding
from ..ir.control import ControlSequence
from ..ir.types import Distribution, Space, ValueKind, ValueType

if TYPE_CHECKING:
    from .builder import ProgramBuilder


class FieldCascadeCapture:

    def __init__(self, builder: ProgramBuilder, node: RingFieldCascade) -> None:
        self.builder, self.node = builder, node
        self.input, self.state = node.parameter, node.states
        self.cond = tuple(binding.parameter.expr for binding in node.cond)

    def forward(self, *groups: tuple[Value, ...] | None, valid: tuple[Expr | bool, ...]) -> Operation:
        from .builder import BuildError
        if len(groups) != len(self.node.field_groups) or len(valid) != len(groups):
            raise BuildError('forward needs one payload group and validity flag per declared group')
        inputs, slots = [], []
        for group, schema in zip(groups, self.node.field_groups):
            if group is None:
                slots.extend([None] * len(schema))
            else:
                if len(group) != len(schema):
                    raise BuildError('forward payload does not match the declared field group')
                slots.extend(range(len(inputs), len(inputs) + len(group)))
                inputs.extend(group)
        return self.builder.emit(
            'ring.fields_forward',
            FieldForwardAttrs(self.node.id, tuple(as_expr(v) for v in valid), tuple(slots)), tuple(inputs)
        )

    def pop(self) -> tuple[Value, ...]:
        return self.node.results


@contextmanager
def capture_fields(b, start, groups, *, active, cond, keep, loc):
    from .builder import BuildError
    if b._context is not None:
        raise BuildError('Ring.cascade requires its own arrival scope')
    fields = tuple(r for group in groups for r in group)
    indices, cursor = [], 0
    for group in groups:
        indices.append(tuple(range(cursor, cursor + len(group))))
        cursor += len(group)
    if not fields or any(r.space != Space.VPU for r in fields):
        raise BuildError('cascade fields must be separate VpuBuf regions')
    if len({r.id for r in fields}) != len(fields):
        raise BuildError('cascade state fields must be distinct regions')
    if not cond or any(not isinstance(value, ControlSequence) for value in cond):
        raise BuildError('cascade cond requires control sequences prepared before arrival')
    ident = b._id('cascade')
    active, keep = map(as_expr, (active, keep))
    group = Symbol(b._id('g'), 'group', stage=Stage.LANE, lower=0,
                   upper=b.hardware.m - 1, lane_extent=active)
    bindings = tuple(ControlBinding(value.id, value.element,
        Symbol(b._id('cond'), f'cond{i}', type=value.element.type,
               stage=Stage.LANE, lane_extent=active)) for i, value in enumerate(cond))
    local = Distribution.at_group(group.expr)
    parameter = Value(
        b._id('v'), replace(start.type, kind=ValueKind.FLOW, distribution=local), ident,
        context=ident
    )
    states = tuple(
        Value(
            b._id('v'), ValueType(ValueKind.CASCADE_STATE, r.dtype, r.shape, local), ident,
            context=ident
        ) for r in fields
    )
    results = tuple(
        Value(
            b._id('v'),
            ValueType(
                ValueKind.FLOW, r.dtype, r.shape,
                Distribution.at_group(select(keep, 0, active - 1))
            ), ident
        ) for r in fields
    )
    banks = tuple(ResourceAddress(r.id) for r in fields)
    versions = tuple(b._versions.get(a.resource) for a in banks)
    effects = tuple(
        e for a, v in zip(banks, versions) for e in
        (Effect(EffectKind.READ, a, v), Effect(EffectKind.WRITE, a, VersionRef(a.resource, ident)))
    )
    node = RingFieldCascade(
        ident, start.id, parameter, Block(), loc, banks, versions, states, group, active,
        bindings, keep, results, effects, tuple(indices)
    )
    saved_versions = b._versions.copy()
    shapes = b._shapes.copy()
    b._values.update((v.id, v) for v in (parameter, *states))
    b._context, b._field_group = ident, group.expr
    b._field_conditions = {binding.parameter.id for binding in bindings}
    b._blocks.append([])
    try:
        yield FieldCascadeCapture(b, node)
    finally:
        body = Block(tuple(b._blocks.pop()))
        b._context, b._field_group = None, None
        b._field_conditions = set()
        b._blocks[-1].append(replace(node, body=body))
        b._versions, b._shapes = saved_versions, shapes
        for address, value in zip(banks, results):
            b._versions[address.resource] = VersionRef(address.resource, ident)
            b._values[value.id] = value
