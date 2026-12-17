"""Pure elementwise expressions over a control-side positions sequence.

The source remains an ordinary control.positions Value. Derived expressions
configure cascade-local parameters or TopK valid prefixes, never VPU tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from .expr import (
    Expr, ScalarType, as_expr, add, sub, mul, binary, compare, logical, logical_not, same_expr,
)
from .nodes import Value


def bind_element(expression: Expr, item: Expr) -> Expr:
    if expression.op == 'sequence_item':
        return item
    from .expr import substitute
    return substitute(replace(expression, args=tuple(bind_element(a, item) for a in expression.args)), {})


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ControlSequence(Value):
    begin: Expr
    end: Expr
    element: Expr

    def __bool__(self):
        raise TypeError('a control sequence needs an explicit per-lane control consumer')

    @property
    def expr(self) -> Expr:
        raise TypeError('a control sequence is not a scalar; use a per-lane control port')

    def _operand(self, other):
        if isinstance(other, ControlSequence):
            if not same_expr(self.begin, other.begin) or not same_expr(self.end, other.end):
                raise TypeError('control sequences must have the same positions domain')
            return other.element
        return as_expr(other)

    def _binary(self, op, other, reverse=False):
        a, b = self.element, self._operand(other)
        if reverse: a, b = b, a
        operation = {'add': add, 'sub': sub, 'mul': mul}.get(op)
        return replace(self, element=operation(a, b) if operation else binary(op, a, b))

    def _compare(self, op, other):
        return replace(self, element=compare(op, self.element, self._operand(other)))

    def __add__(self, other): return self._binary('add', other)
    def __radd__(self, other): return self._binary('add', other, True)
    def __sub__(self, other): return self._binary('sub', other)
    def __rsub__(self, other): return self._binary('sub', other, True)
    def __mul__(self, other): return self._binary('mul', other)
    def __rmul__(self, other): return self._binary('mul', other, True)
    def __floordiv__(self, other): return self._binary('floordiv', other)
    def __mod__(self, other): return self._binary('mod', other)
    def __eq__(self, other): return self._compare('eq', other)
    def __ne__(self, other): return ~(self == other)
    def __lt__(self, other): return self._compare('lt', other)
    def __le__(self, other): return self._compare('le', other)
    def __gt__(self, other): return self._compare('gt', other)
    def __ge__(self, other): return self._compare('ge', other)
    def __and__(self, other): return replace(self, element=logical('and', self.element, self._operand(other)))
    def __or__(self, other): return replace(self, element=logical('or', self.element, self._operand(other)))
    def __invert__(self): return replace(self, element=logical_not(self.element))
    __hash__ = None


def positions(value: Value, begin, end) -> ControlSequence:
    return ControlSequence(value.id, value.type, value.producer, begin=as_expr(begin),
                           end=as_expr(end), element=Expr('sequence_item', ScalarType.INDEX))
