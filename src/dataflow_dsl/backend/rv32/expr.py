"""Bounded, pure IR control expressions to freestanding C11.

Facts are assumptions at the use site. Bindings name immutable operands in
the generated code, including any subexpressions already materialized. Read
MMIO once into a local before binding it. Conditional evaluation is lazy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...ir.expr import Expr, Facts, ScalarType, Symbol, as_expr, format_expr, key, logical_not
from ..errors import LoweringError

_Bounds = tuple[int, int]
_COMPARISONS = {'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'eq': '=='}
_ARITHMETIC = {'add': '+', 'sub': '-', 'mul': '*'}


def _type(lo: int, hi: int) -> str:
    if lo > hi:
        raise LoweringError(f'inconsistent RV32 expression bounds [{lo}, {hi}]')
    # Unsigned nonnegative division by a power of two needs only a shift.
    for bits in (32, 64):
        if 0 <= lo and hi < 1 << bits:
            return f'uint{bits}_t'
        if -(1 << (bits - 1)) <= lo and hi < 1 << (bits - 1):
            return f'int{bits}_t'
    raise LoweringError(f'no common 64-bit integer representation for [{lo}, {hi}]')


def _literal(n: int, ctype: str) -> str:
    if n == -(1 << 31) and ctype == 'int32_t':
        return 'INT32_MIN'
    if n == -(1 << 63):
        return 'INT64_MIN'
    suffix = {'uint32_t': 'u', 'uint64_t': 'ULL', 'int32_t': '', 'int64_t': 'LL'}[ctype]
    return f'{n}{suffix}'


@dataclass(frozen=True, slots=True)
class _Term:
    text: str
    lo: int
    hi: int
    ctype: str

    def cast(self, target: str) -> str:
        if self.ctype == target:
            return self.text
        if self.lo == self.hi and _type(self.lo, self.hi) == target:
            return _literal(self.lo, target)
        return f'(({target})({self.text}))'


def _constant(n: int) -> _Term:
    ctype = _type(n, n)
    return _Term(_literal(n, ctype), n, n, ctype)


def _bounds(x: Expr, facts: Facts, fallback: _Bounds | None = None) -> _Bounds:
    if x.type == ScalarType.BOOL:
        return (0, 1)
    lo, hi = facts.interval(x)
    if fallback is not None:
        lo = fallback[0] if lo is None else max(lo, fallback[0])
        hi = fallback[1] if hi is None else min(hi, fallback[1])
    if type(lo) is not int or type(hi) is not int or lo > hi:
        raise LoweringError(f'cannot prove integer bounds for {format_expr(x)}')
    return lo, hi


def _compare(op: str, a: _Term, b: _Term) -> _Term:
    # Fold only interval-separated or singleton operands. This also avoids
    # spurious -Wtype-limits diagnostics for known nonnegative expressions.
    if a.hi < b.lo or b.hi < a.lo or a.lo == a.hi == b.lo == b.hi:
        answer = {'lt': a.lo < b.lo, 'gt': a.lo > b.lo, 'le': a.lo <= b.lo,
                  'ge': a.lo >= b.lo, 'eq': a.lo == b.lo}[op]
        return _constant(int(answer))
    lo, hi = min(a.lo, b.lo), max(a.hi, b.hi)
    if lo < 0 and hi >= 1 << 63:
        # The signed side can be negative or in the unsigned side's range.
        # Guard its sign before casting, so -1 is never compared as UINT64_MAX.
        if b.lo < 0:
            a, b = b, a
            op = {'lt': 'gt', 'gt': 'lt', 'le': 'ge', 'ge': 'le', 'eq': 'eq'}[op]
        guard = '< 0) ||' if op in ('lt', 'le') else '>= 0) &&'
        test = f'(({a.text} {guard} ({a.cast("uint64_t")} {_COMPARISONS[op]} {b.text}))'
    else:
        ctype = _type(lo, hi)
        test = f'({a.cast(ctype)} {_COMPARISONS[op]} {b.cast(ctype)})'
    return _Term(test, 0, 1, 'int32_t')


def _divide(x: Expr, facts: Facts, a: _Term, b: _Term) -> _Term:
    """Preserve Python rounding for both signs without adding d-1 blindly."""
    divisor = x.args[1]
    if b.lo <= 0 <= b.hi and facts.prove(divisor != 0) is not True:
        raise LoweringError(f'division by zero possible in {format_expr(x)}')
    if b.lo == 0:
        b = _Term(b.text, 1, b.hi, b.ctype)
    if b.hi == 0:
        b = _Term(b.text, b.lo, -1, b.ctype)
    if x.op == 'ceildiv' and b.lo <= 0:
        raise LoweringError(f'ceildiv requires a positive divisor in {format_expr(x)}')
    if b.lo == b.hi and b.lo in (1, -1) and x.op == 'mod':
        return _constant(0)
    if x.op == 'mod':
        bounds = min(0, b.lo + 1), max(0, b.hi - 1)
    else:
        # Extreme integer quotients occur at interval endpoints on each
        # side of zero. A dominating guard may have excluded zero itself.
        ends = (b.lo, -1, 1, b.hi) if b.lo < 0 < b.hi else (b.lo, b.hi)
        qs = [n // d if x.op == 'floordiv' else -(-n // d)
              for n in (a.lo, a.hi) for d in ends]
        bounds = min(qs), max(qs)
    lo, hi = _bounds(x, facts, bounds)
    result = _type(lo, hi)
    ctype = _type(min(a.lo, b.lo, lo), max(a.hi, b.hi, hi))
    if a.lo == -(1 << 31) and b.lo <= -1 <= b.hi:
        ctype = 'int64_t'  # Even INT32_MIN % -1 would be undefined in C.
    left, right = a.cast(ctype), b.cast(ctype)
    q, r = f'({left} / {right})', f'({left} % {right})'
    if x.op == 'ceildiv':
        if a.lo >= 0 and a.hi + b.hi - 1 <= (1 << 32) - 1:
            text = f'(({left} + ({right} - 1u)) / {right})'
        else:
            text = f'({q} + ({r} > 0))'
    elif (a.lo >= 0 and b.lo > 0) or (a.hi <= 0 and b.hi < 0):
        text = q if x.op == 'floordiv' else r
    else:
        if b.lo > 0:
            adjust = f'({r} < 0)'
        elif b.hi < 0:
            adjust = f'({r} > 0)'
        else:
            adjust = f'(({r} != 0) && (({r} < 0) != ({right} < 0)))'
        text = f'({q} - {adjust})' if x.op == 'floordiv' else f'({adjust} ? {r} + {right} : {r})'
    if x.op == 'mod' and a.lo == -(1 << 63) and b.lo <= -1 <= b.hi:
        # An unrepresentable mathematical quotient has already been rejected
        # above. In the remainder case, avoid forming the overflowing quotient.
        text = f'({right} == -1 ? 0 : {text})'
    return _Term(_Term(text, lo, hi, ctype).cast(result), lo, hi, result)


def _branch(facts: Facts, condition: Expr, when: bool) -> Facts:
    branch = facts.fork()
    branch.assume(condition if when else logical_not(condition))
    return branch


def emit_expr(
    expr: Expr | Symbol | int | bool, facts: Facts, bindings: Mapping[str | tuple, str], *,
    lane_count: int | None = None, binding_bits: Mapping[str | tuple, int] | None = None,
    word_bits: int | None = None,
) -> str:
    """Emit a C11 expression using <stdint.h>. Keys are symbol IDs, key(expr) or '$lane'.

    Control bounds must hold before evaluating the expression. A binding for
    a subtree is a precomputed value with those same bounds. Neither arbitrary
    IR names nor resource paths are used as C identifiers. A known unsigned
    binding width lets the command renderer omit provably redundant casts.
    Only the final result crosses into the unsigned command-word domain.
    """
    context = facts
    if lane_count is not None:
        if not 0 < lane_count <= 1 << 32:
            raise LoweringError('invalid lane count')
        context = facts.fork()
        context.refinements[key(Expr('lane_index', ScalarType.INDEX))] = (0, lane_count - 1)

    def lower(x: Expr, scope: Facts) -> _Term:
        op = x.op
        if x.type == ScalarType.CONFIG:
            raise LoweringError('floating-point configuration must be resolved before RV32 control')
        if op == 'const':
            assert isinstance(x.literal, int)
            return _constant(int(x.literal))
        identity = key(x)
        if op in ('symbol', 'lane_index') or identity in bindings:
            name = '$lane' if op == 'lane_index' else x.symbol
            binding: str | tuple = identity if identity in bindings or name is None else name
            ref = bindings.get(binding)
            if not ref:
                raise LoweringError(f'missing C binding for {format_expr(x)}')
            if op == 'lane_index' and lane_count is None:
                raise LoweringError('lane index requires a lane count')
            if x.type == ScalarType.BOOL:
                return _Term(f'(!!({ref}))', 0, 1, 'int32_t')
            lo, hi = _bounds(x, scope)
            ctype = _type(lo, hi)
            if binding_bits is not None and ctype == f'uint{binding_bits.get(binding)}_t':
                return _Term(ref, lo, hi, ctype)
            return _Term(f'(({ctype})({ref}))', lo, hi, ctype)
        if op not in {*_COMPARISONS, *_ARITHMETIC, 'min', 'max', 'select', 'not', 'and', 'or',
                      'floordiv', 'ceildiv', 'mod'}:
            raise LoweringError(f'unsupported RV32 expression {op}')
        args = x.args
        if op == 'add':
            # Linear normalization in ir.expr may put the negative operand
            # first. Recover a subtraction without negating INT_MIN or
            # losing facts attached to the original sum.
            for i, term in enumerate(args):
                if (term.op == 'mul' and term.args[0].op == 'const' and term.args[0].literal == -1
                        and key(term) not in bindings):
                    op, args = 'sub', (args[1-i], term.args[1])
                    break
        a = lower(args[0], scope)
        if op == 'not':
            return _Term(f'(!{a.text})', 1 - a.hi, 1 - a.lo, 'int32_t')
        if op in ('and', 'or', 'select'):
            cond = x.args[0]
            if a.lo == a.hi:
                if op == 'select':
                    return lower(x.args[1 if a.lo else 2], scope)
                return lower(x.args[1], scope) if bool(a.lo) == (op == 'and') else a
            if op != 'select':
                b = lower(x.args[1], _branch(scope, cond, op == 'and'))
                operator = '&&' if op == 'and' else '||'
                return _Term(f'({a.text} {operator} {b.text})', 0, 1, 'int32_t')
            yes = lower(x.args[1], _branch(scope, cond, True))
            no = lower(x.args[2], _branch(scope, cond, False))
            lo, hi = _bounds(x, scope, (min(yes.lo, no.lo), max(yes.hi, no.hi)))
            ctype = _type(lo, hi)
            return _Term(f'({a.text} ? {yes.cast(ctype)} : {no.cast(ctype)})', lo, hi, ctype)
        b = lower(args[1], scope)
        if op in _COMPARISONS:
            return _compare(op, a, b)
        if op in ('floordiv', 'ceildiv', 'mod'):
            return _divide(x, scope, a, b)
        if op in ('min', 'max'):
            fn = min if op == 'min' else max
            lo, hi = _bounds(x, scope, (fn(a.lo, b.lo), fn(a.hi, b.hi)))
            ctype = _type(lo, hi)
            cmp = _compare('lt' if op == 'min' else 'gt', a, b)
            if cmp.lo == cmp.hi:
                return a if cmp.lo else b
            return _Term(f'({cmp.text} ? {a.cast(ctype)} : {b.cast(ctype)})', lo, hi, ctype)
        if op == 'add':
            bounds = a.lo + b.lo, a.hi + b.hi
        elif op == 'sub':
            bounds = a.lo - b.hi, a.hi - b.lo
            # The quotient lies between zero and the dividend for any
            # positive divisor. Interval arithmetic alone loses this fact
            # when the same loop variable occurs on both sides.
            rhs = args[1]
            if rhs.op == 'floordiv' and key(rhs.args[0]) == key(args[0]):
                d, _ = scope.interval(rhs.args[1])
                if d is not None and d >= 1:
                    bounds = max(bounds[0], min(0, a.lo)), min(bounds[1], max(0, a.hi))
        else:
            products = [n * m for n in (a.lo, a.hi) for m in (b.lo, b.hi)]
            bounds = min(products), max(products)
        lo, hi = _bounds(x, scope, bounds)
        ctype = _type(lo, hi)
        # For a proven nonnegative result, unsigned arithmetic modulo 2^w
        # gives the same mathematical result even when an operand is negative.
        work = ctype if lo >= 0 else _type(min(a.lo, b.lo, lo), max(a.hi, b.hi, hi))
        text = f'({a.cast(work)} {_ARITHMETIC[op]} {b.cast(work)})'
        return _Term(_Term(text, lo, hi, work).cast(ctype), lo, hi, ctype)

    term = lower(as_expr(expr), context)
    if word_bits is None:
        return term.text
    if word_bits not in (32, 64):
        raise LoweringError("invalid unsigned command width")
    return term.cast(f"uint{word_bits}_t")
