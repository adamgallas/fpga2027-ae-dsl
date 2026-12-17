"""Reusable pure output-type rules."""
from ...ir.types import ValueKind, ValueType


def flow_types(t, shapes):
    return tuple(ValueType(ValueKind.FLOW, t.dtype, shape, t.distribution) for shape in shapes)


def same_type(inputs):
    return flow_types(inputs[0].type, (inputs[0].type.shape,))
