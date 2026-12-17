"""Immutable, pure control expressions. Effects never occur in this tree."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
import math
from typing import Mapping


class ScalarType(StrEnum):
    INDEX = "index"
    BOOL = "bool"
    CONFIG = "config"


class Stage(StrEnum):
    STATIC = "static"
    CONTROL = "control"
    LANE = "lane"


@dataclass(frozen=True, slots=True, eq=False)
class Expr:
    op: str
    type: ScalarType
    args: tuple[Expr, ...] = ()
    literal: int | bool | float | None = None
    symbol: str | None = None

    def __bool__(self):
        raise TypeError("symbolic expressions cannot become Python bool; use if Control.when(...) or evaluate")

    def __index__(self):
        raise TypeError("symbolic expressions cannot become Python indices")

    def __add__(self, other): return add(self, other)
    def __radd__(self, other): return add(other, self)
    def __sub__(self, other): return sub(self, other)
    def __rsub__(self, other): return sub(other, self)
    def __mul__(self, other): return mul(self, other)
    def __rmul__(self, other): return mul(other, self)
    def __floordiv__(self, other): return binary("floordiv", self, other)
    def __rfloordiv__(self, other): return binary("floordiv", other, self)
    def __mod__(self, other): return binary("mod", self, other)
    def __neg__(self): return mul(-1, self)
    def __lt__(self, other): return compare("lt", self, other)
    def __le__(self, other): return compare("le", self, other)
    def __gt__(self, other): return compare("gt", self, other)
    def __ge__(self, other): return compare("ge", self, other)
    def __eq__(self, other): return compare("eq", self, other)
    def __ne__(self, other): return logical_not(compare("eq", self, other))
    def __and__(self, other): return logical("and", self, other)
    def __or__(self, other): return logical("or", self, other)
    def __invert__(self): return logical_not(self)
    __hash__ = None


@dataclass(frozen=True, slots=True)
class Symbol:
    id: str
    name: str
    type: ScalarType = ScalarType.INDEX
    stage: Stage = Stage.CONTROL
    lower: int | None = None
    upper: int | None = None
    lane_extent: Expr | None = None

    @property
    def expr(self):
        return Expr("symbol", self.type, symbol=self.id)


def const(value: int | bool | float) -> Expr:
    if type(value) is bool: t = ScalarType.BOOL
    elif type(value) is int: t = ScalarType.INDEX
    elif type(value) is float and math.isfinite(value): t = ScalarType.CONFIG
    else: raise TypeError("constants must be finite int/bool/float values")
    return Expr("const", t, literal=value)


def as_expr(value):
    if isinstance(value, Symbol): return value.expr
    value_expr = getattr(value, "expr", None)
    if isinstance(value_expr, Expr): return value_expr
    return value if isinstance(value, Expr) else const(value)


def key(x: Expr) -> tuple:
    return (x.op, x.type.value, x.literal, x.symbol, tuple(key(a) for a in x.args))


def same_expr(a, b) -> bool:
    return key(as_expr(a)) == key(as_expr(b))


def _total(x):
    """Algebraic cancellation must not erase a potentially invalid division."""
    if x.op in ("floordiv", "mod", "ceildiv"):
        divisor = x.args[1]
        if divisor.op != "const" or divisor.literal == 0:
            return False
        if x.op == "ceildiv" and divisor.literal < 0:
            return False
    return all(_total(a) for a in x.args)


def _pair(a, b, allowed):
    a, b = as_expr(a), as_expr(b)
    if a.type != b.type or a.type not in allowed:
        raise TypeError(f"incompatible expression types {a.type}, {b.type}")
    return a, b


def _linear(op, a, b):
    a, b = _pair(a, b, (ScalarType.INDEX, ScalarType.CONFIG))
    if not _total(a) or not _total(b):
        return Expr(op, a.type, (a, b))
    if a.type == ScalarType.CONFIG:
        if a.op == b.op == "const":
            return const(a.literal + b.literal if op == "add" else a.literal - b.literal)
        return Expr(op, a.type, (a, b))
    terms: dict[tuple, tuple[Expr, int]] = {}
    number = 0

    def walk(x, factor):
        nonlocal number
        if x.op == "const": number += factor * x.literal
        elif x.op in ("add", "sub"):
            walk(x.args[0], factor)
            walk(x.args[1], factor if x.op == "add" else -factor)
        elif x.op == "mul" and x.args[0].op == "const":
            walk(x.args[1], factor * x.args[0].literal)
        else:
            k = key(x)
            terms[k] = (x, terms.get(k, (x, 0))[1] + factor)
    walk(a, 1); walk(b, 1 if op == "add" else -1)
    parts = []
    for _, (x, factor) in sorted(terms.items(), key=lambda pair: repr(pair[0])):
        if factor: parts.append(x if factor == 1 else Expr("mul", a.type, (const(factor), x)))
    if number or not parts: parts.append(const(number))
    result = parts[0]
    for part in parts[1:]: result = Expr("add", a.type, (result, part))
    return result


def add(a, b): return _linear("add", a, b)


def sub(a, b):
    a, b = as_expr(a), as_expr(b)
    if a.type in (ScalarType.INDEX, ScalarType.CONFIG) and same_expr(a, b) and _total(a):
        return const(0.0 if a.type == ScalarType.CONFIG else 0)
    linear = _linear("sub", a, b)
    if linear.op == "const":
        return linear
    if a.op in ("min", "max") and a.type == ScalarType.INDEX:
        return minmax(a.op, sub(a.args[0], b), sub(a.args[1], b))
    if b.op in ("min", "max") and b.type == ScalarType.INDEX:
        opposite = "max" if b.op == "min" else "min"
        return minmax(opposite, sub(a, b.args[0]), sub(a, b.args[1]))
    # Cancel a shared array base before recognizing a tiled span:
    # (base + min(t + m, end)) - (base + t).
    if linear.op == "add" and linear.type == ScalarType.INDEX:
        pending = [linear]
        while pending:
            bounded = pending.pop()
            if bounded.op == "add":
                pending.extend(bounded.args)
            elif bounded.op in ("min", "max"):
                offset = _linear("sub", linear, bounded)
                return minmax(bounded.op, add(bounded.args[0], offset),
                              add(bounded.args[1], offset))
    return linear


def mul(a, b):
    a, b = _pair(a, b, (ScalarType.INDEX, ScalarType.CONFIG))
    if a.op == b.op == "const": return const(a.literal * b.literal)
    if b.op == "const": a, b = b, a
    if a.op == "const":
        if a.literal == 0 and _total(b): return a
        if a.literal == 1: return b
    return Expr("mul", a.type, (a, b))


def binary(op, a, b):
    a, b = _pair(a, b, (ScalarType.INDEX,))
    if op not in ("floordiv", "mod", "ceildiv"): raise ValueError(op)
    if b.op == "const" and (b.literal == 0 or (op == "ceildiv" and b.literal < 0)):
        raise ValueError("division requires a nonzero divisor; ceildiv requires a positive divisor")
    if a.op == b.op == "const":
        return const(_calculate(op, a.literal, b.literal))
    if b.op == "const" and b.literal == 1:
        return const(0) if op == "mod" else a
    if b.op == "const" and b.literal > 0 and a.op == "add" and a.args[1].op == "const":
        # Remove complete divisor-sized offsets, retaining a small signed
        # remainder. This keeps block(i-1) and block(i) tail formulas identical
        # without changing signed floor division into truncating division.
        offset = a.args[1].literal
        quotient = (abs(offset) // b.literal) * (1 if offset >= 0 else -1)
        if quotient:
            remainder = add(a.args[0], offset - quotient * b.literal)
            rounded = binary(op, remainder, b)
            return rounded if op == "mod" else add(rounded, quotient)
    return Expr(op, ScalarType.INDEX, (a, b))


def ceil_div(a, b): return binary("ceildiv", a, b)


def minmax(op, a, b):
    a, b = _pair(a, b, (ScalarType.INDEX, ScalarType.CONFIG))
    if same_expr(a, b): return a
    if a.op == b.op == "const": return const(_calculate(op, a.literal, b.literal))
    return Expr(op, a.type, (a, b))


def minimum(a, b): return minmax("min", a, b)
def maximum(a, b): return minmax("max", a, b)


def compare(op, a, b):
    a, b = _pair(a, b, tuple(ScalarType))
    if op not in ("eq", "lt", "le", "gt", "ge"): raise ValueError(op)
    if a.type == ScalarType.BOOL and op != "eq": raise TypeError("booleans only support equality")
    if a.op == b.op == "const": return const(_calculate(op, a.literal, b.literal))
    if same_expr(a, b) and _total(a): return const(op in ("eq", "le", "ge"))
    return Expr(op, ScalarType.BOOL, (a, b))


def logical(op, a, b):
    a, b = _pair(a, b, (ScalarType.BOOL,))
    if op not in ("and", "or"): raise ValueError(op)
    if a.op == "const":
        return (b if a.literal else a) if op == "and" else (a if a.literal else b)
    return Expr(op, ScalarType.BOOL, (a, b))


def logical_not(a):
    a = as_expr(a)
    if a.type != ScalarType.BOOL: raise TypeError("not requires a boolean")
    if a.op == "const": return const(not a.literal)
    return a.args[0] if a.op == "not" else Expr("not", ScalarType.BOOL, (a,))


def select(condition, yes, no):
    condition = as_expr(condition)
    yes, no = _pair(yes, no, tuple(ScalarType))
    if condition.type != ScalarType.BOOL: raise TypeError("select requires a boolean condition")
    if condition.op == "const": return yes if condition.literal else no
    if same_expr(yes, no): return yes
    return Expr("select", yes.type, (condition, yes, no))


def _calculate(op, a, b):
    match op:
        case "add": return a + b
        case "sub": return a - b
        case "mul": return a * b
        case "floordiv": return a // b
        case "mod": return a % b
        case "ceildiv":
            if b <= 0: raise ValueError("ceildiv divisor must be positive")
            return -(-a // b)
        case "min": return min(a, b)
        case "max": return max(a, b)
        case "eq": return a == b
        case "lt": return a < b
        case "le": return a <= b
        case "gt": return a > b
        case "ge": return a >= b
        case _: raise ValueError(f"unknown pure expression {op}")


def evaluate(x, bindings: Mapping[str, int | bool | float]):
    x = as_expr(x)
    if x.op == "const": return x.literal
    if x.op == "lane_index":
        value = bindings["$lane"]
        if type(value) is not int or value < 0:
            raise TypeError("lane index must be a nonnegative integer")
        return value
    if x.op == "symbol":
        value = bindings[x.symbol]
        valid = {ScalarType.INDEX: type(value) is int, ScalarType.BOOL: type(value) is bool,
                 ScalarType.CONFIG: type(value) is float and math.isfinite(value)}
        if not valid[x.type]: raise TypeError(f"wrong binding type for {x.symbol}")
        return value
    if x.op == "select": return evaluate(x.args[1] if evaluate(x.args[0], bindings) else x.args[2], bindings)
    if x.op == "and": return evaluate(x.args[0], bindings) and evaluate(x.args[1], bindings)
    if x.op == "or": return evaluate(x.args[0], bindings) or evaluate(x.args[1], bindings)
    if x.op == "not": return not evaluate(x.args[0], bindings)
    return _calculate(x.op, evaluate(x.args[0], bindings), evaluate(x.args[1], bindings))


def free_symbols(x: Expr) -> frozenset[str]:
    if x.op == "symbol": return frozenset((x.symbol,))
    return frozenset().union(*(free_symbols(a) for a in x.args))


def format_expr(x: Expr, names: Mapping[str, str] | None = None) -> str:
    if x.op == "const": return repr(x.literal)
    if x.op == "lane_index": return "Lane.index"
    if x.op == "symbol": return (names or {}).get(x.symbol, x.symbol)
    args = [format_expr(a, names) for a in x.args]
    operators = {"add": "+", "sub": "-", "mul": "*", "floordiv": "//", "mod": "%",
                 "eq": "==", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "and": "and", "or": "or"}
    if x.op in operators: return f"({args[0]} {operators[x.op]} {args[1]})"
    return f"{x.op}({', '.join(args)})"


Interval = tuple[int | float | None, int | float | None]


def _affine_form(x):
    """Affine terms; total integer division/remainders are identical opaque atoms."""
    if x.type != ScalarType.INDEX: return None
    if x.op == "const": return {}, x.literal
    if x.op == "symbol": return {x.symbol: 1}, 0
    if (x.op in ("floordiv", "ceildiv", "mod") and x.args[1].op == "const"
            and x.args[1].literal > 0 and _total(x)):
        return {key(x): 1}, 0
    if x.op in ("add", "sub"):
        a, b = (_affine_form(arg) for arg in x.args)
        if a is None or b is None: return None
        sign = 1 if x.op == "add" else -1
        terms = a[0].copy()
        for symbol, coefficient in b[0].items():
            terms[symbol] = terms.get(symbol, 0) + sign * coefficient
        return {s: c for s, c in terms.items() if c}, a[1] + sign * b[1]
    if x.op == "mul" and x.args[0].op == "const":
        form = _affine_form(x.args[1])
        if form is not None:
            factor = x.args[0].literal
            return {s: factor*c for s, c in form[0].items() if factor*c}, factor*form[1]
    return None


def _affine_atom(atom):
    if isinstance(atom, str):
        return Expr("symbol", ScalarType.INDEX, symbol=atom)
    op, scalar_type, literal, symbol, args = atom
    return Expr(op, ScalarType(scalar_type), tuple(_affine_atom(a) for a in args), literal, symbol)


def _expand_rounded_multiples(x):
    """Expose Euclidean remainders for proofs, without changing printed IR.

    In particular d * (n // d) = n - n % d for every signed integer n
    and positive d. Removing the rounded multiple before subtraction lets
    min/max tail expressions cancel their shared sequence boundary.
    """
    if not x.args or x.type != ScalarType.INDEX:
        return x
    if x.op in ('min', 'max'):
        factored = _factor_bounded_offset(x)
        if not same_expr(factored, x):
            return _expand_rounded_multiples(factored)
    # Expand the multiple before recursively distributing rounding over a
    # bounded numerator; otherwise d*min(floor(a/d),floor(b/d)) hides the
    # single Euclidean remainder of min(a,b).
    if x.op == 'mul' and x.args[0].op == 'const':
        factor, operand = x.args[0].literal, x.args[1]
        if (operand.op in ('floordiv', 'ceildiv') and operand.args[1].op == 'const'
                and operand.args[1].literal > 0 and factor % operand.args[1].literal == 0):
            numerator, divisor = operand.args
            numerator = _expand_rounded_multiples(numerator)
            if operand.op == 'ceildiv':
                numerator += divisor - 1
            return (factor // divisor.literal) * _linear('sub', numerator, numerator % divisor)
    args = tuple(_expand_rounded_multiples(arg) for arg in x.args)
    x = _rebuild(x, args)
    if x.op == 'add':
        terms = []
        pending = [x]
        while pending:
            term = pending.pop()
            if term.op == 'add':
                pending.extend(term.args)
            else:
                factor, atom = (term.args[0].literal, term.args[1]) if (
                    term.op == 'mul' and term.args[0].op == 'const') else (1, term)
                if atom.op in ('min', 'max'):
                    terms.append((factor, atom))
        for factor, a in terms:
            for other, b in terms:
                if (factor == other and a.op != b.op
                        and {key(arg) for arg in a.args} == {key(arg) for arg in b.args}):
                    # min(a,b)+max(a,b)=a+b, including shifted SWA starts.
                    return _linear('add', _linear('sub', _linear('sub', x, factor*a), factor*b),
                                   factor * (a.args[0] + a.args[1]))
        for factor, bounded in terms:
            if factor == 1:
                remainder = _linear('sub', x, bounded)
                candidate = minmax(bounded.op, *(_linear('add', arg, remainder) for arg in bounded.args))
                if _expr_size(candidate) < _expr_size(x):
                    return candidate
        pending = list(x.args)
        while pending:
            term = pending.pop()
            if term.op == 'add':
                pending.extend(term.args)
            elif (term.op == 'mul' and same_expr(term.args[0], -1)
                  and term.args[1].op in ('min', 'max')):
                bounded = term.args[1]
                remainder = _linear('add', x, bounded)
                expanded = sub(remainder, bounded)
                return _factor_bounded_offset(expanded) if expanded.op in ('min', 'max') else expanded
    if x.op in ("min", "max"):
        return _factor_bounded_offset(x)
    if x.op in ("floordiv", "ceildiv") and x.args[1].op == "const" and x.args[1].literal > 0:
        numerator, divisor = x.args
        if numerator.op in ("min", "max"):
            return _expand_rounded_multiples(minmax(numerator.op,
                binary(x.op, numerator.args[0], divisor),
                binary(x.op, numerator.args[1], divisor)))
        if x.op == "ceildiv":
            return binary("floordiv", numerator - 1, divisor) + 1
    if x.op == "mul" and x.args[0].op == "const":
        factor, operand = x.args[0].literal, x.args[1]
        if operand.op in ("add", "sub"):
            return _expand_rounded_multiples(_rebuild(operand, tuple(
                factor * arg for arg in operand.args)))
        if (operand.op in ("floordiv", "ceildiv")
                and operand.args[1].op == "const" and operand.args[1].literal > 0
                and factor % operand.args[1].literal == 0):
            numerator, divisor = operand.args
            if operand.op == "ceildiv":
                numerator = numerator + divisor - 1
            return (factor // divisor.literal) * _linear("sub", numerator, numerator % divisor)
    return x


def _expr_size(x):
    return 1 + sum(_expr_size(arg) for arg in x.args)


def _factor_bounded_offset(x):
    """min(a+c,b+c)=min(a,b)+c; used only by the bounded proof normalizer."""
    def terms(value, factor=1, result=None):
        if result is None:
            result = {}
        if value.op in ("add", "sub"):
            terms(value.args[0], factor, result)
            terms(value.args[1], factor if value.op == "add" else -factor, result)
        elif value.op == "mul" and value.args[0].op == "const":
            terms(value.args[1], factor * value.args[0].literal, result)
        else:
            atom = const(1) if value.op == "const" else value
            coefficient = factor * value.literal if value.op == "const" else factor
            identity = key(atom)
            result[identity] = (atom, result.get(identity, (atom, 0))[1] + coefficient)
        return result
    left, right = (terms(arg) for arg in x.args)
    identity = key(const(1))
    left.setdefault(identity, (const(1), 0))
    right.setdefault(identity, (const(1), 0))
    common = const(0)
    for identity, (atom, coefficient) in left.items():
        if identity not in right:
            continue
        other = right[identity][1]
        shared = min(coefficient, other) if atom.op == "const" else (coefficient if coefficient == other else 0)
        if shared:
            common += shared * atom
    if same_expr(common, 0):
        return x
    a, b = (_linear("sub", arg, common) for arg in x.args)
    return minmax(x.op, a, b) + common


def _replace_expr(x, target, replacement):
    if same_expr(x, target):
        return replacement
    args = tuple(_replace_expr(arg, target, replacement) for arg in x.args)
    return _rebuild(x, args)


def _normalize_rounding(x):
    return _normalized_rounding(key(x))


@lru_cache(maxsize=4096)
def _normalized_rounding(identity):
    # Normalization is pure: cache structural expressions, never mutable Facts.
    # A bounded cache also shares common tail arithmetic across checker paths.
    x = _affine_atom(identity)
    for _ in range(8):
        normalized = _expand_rounded_multiples(x)
        if same_expr(normalized, x):
            return x
        x = normalized
    return x


def _fold_exact_rounded_atoms(x, facts):
    """Consume a branch's exact rounded value before rewriting its operands."""
    if x.op in ("mod", "floordiv", "ceildiv"):
        low, high = facts.interval(x)
        if low is not None and low == high:
            return const(low)
    return _rebuild(x, tuple(_fold_exact_rounded_atoms(arg, facts) for arg in x.args))


def _reduce_bounded_atoms(x, facts):
    args = tuple(_reduce_bounded_atoms(arg, facts) for arg in x.args)
    x = _rebuild(x, args)
    if x.op in ("min", "max"):
        low, high = facts.interval(sub(*x.args))
        if high is not None and high <= 0:
            return x.args[0 if x.op == "min" else 1]
        if low is not None and low >= 0:
            return x.args[1 if x.op == "min" else 0]
    if x.op in ("mod", "floordiv") and x.args[1].op == "const" and x.args[1].literal > 0:
        low, high = facts.interval(x.args[0])
        divisor = x.args[1].literal
        if low is not None and high is not None and low // divisor == high // divisor:
            quotient = low // divisor
            return x.args[0] - quotient * divisor if x.op == "mod" else const(quotient)
    return x


def _lower_remainders(x, facts, sign=1):
    """A nonnegative numerator bounds its remainder from above."""
    if x.op == 'mod' and sign < 0 and x.args[1].op == 'const' and x.args[1].literal > 0:
        low, _ = facts.interval(x.args[0])
        if low is not None and low >= 0:
            return x.args[0]
    if x.op in ('add', 'min', 'max'):
        return _rebuild(x, tuple(_lower_remainders(a, facts, sign) for a in x.args))
    if x.op == 'sub':
        return _rebuild(x, (_lower_remainders(x.args[0], facts, sign),
                            _lower_remainders(x.args[1], facts, -sign)))
    if x.op == 'mul' and x.args[0].op == 'const':
        factor = x.args[0].literal
        return mul(factor, _lower_remainders(x.args[1], facts, sign * factor))
    return x


def _bounded_linear_lower(x, facts):
    """Retain cancellation against individual leaves of one bounded atom.

    For example a-min(a,b) = max(0,a-b). Each bounded term is considered
    separately, keeping sibling terms opaque instead of multiplying cases.
    """
    if x.op in ('min', 'max'):
        a, b = (_bounded_linear_lower(arg, facts) for arg in x.args)
        return _both(min, a, b) if x.op == 'min' else _one(max, a, b)
    lower = facts.interval(x)[0]
    pending = [x]
    while pending:
        term = pending.pop()
        if term.op == 'add':
            pending.extend(term.args)
            continue
        coefficient, bounded = (term.args[0].literal, term.args[1]) if (
            term.op == 'mul' and term.args[0].op == 'const') else (1, term)
        if bounded.op not in ('min', 'max'):
            continue
        remainder = _linear('sub', x, coefficient * bounded)

        def leaf_lower(atom):
            if atom.op in ('min', 'max'):
                a, b = (leaf_lower(arg) for arg in atom.args)
                is_min = (atom.op == 'min') == (coefficient > 0)
                return _both(min, a, b) if is_min else _one(max, a, b)
            return facts.interval(_linear('add', remainder, coefficient * atom))[0]

        lower = _one(max, lower, leaf_lower(bounded))
    return lower


@dataclass
class Facts:
    bounds: dict[str, Interval] = field(default_factory=dict)
    refinements: dict[tuple, Interval] = field(default_factory=dict)
    truths: set[tuple] = field(default_factory=set)
    predicates: dict[tuple, Expr] = field(default_factory=dict)
    affine_refinements: dict[tuple, tuple[dict[str | tuple, int], int, Interval]] = field(default_factory=dict)

    def fork(self) -> Facts:
        """Copy proof state while sharing immutable expression trees."""
        return Facts(self.bounds.copy(), self.refinements.copy(), self.truths.copy(),
                     self.predicates.copy(),
                     {k: (terms.copy(), offset, bound)
                      for k, (terms, offset, bound) in self.affine_refinements.items()})

    def interval(self, x: Expr) -> Interval:
        # A proof does not mutate this Facts instance; alternatives fork it.
        # Share work inside that proof only, never across mutable fact queries.
        memo = getattr(self, '_proof_interval_memo', None)
        return self._interval(x, memo if memo is not None else {})

    def _interval(self, x: Expr, memo: dict[tuple, Interval]) -> Interval:
        identity = key(x)
        if identity in memo:
            return memo[identity]
        if x.op == "const": result = (x.literal, x.literal)
        elif x.op == "symbol": result = self.bounds.get(x.symbol, (None, None))
        elif x.op == "select":
            a, b = self._interval(x.args[1], memo), self._interval(x.args[2], memo)
            result = (min(a[0], b[0]) if a[0] is not None and b[0] is not None else None,
                      max(a[1], b[1]) if a[1] is not None and b[1] is not None else None)
        elif x.op in ("add", "sub", "mul", "min", "max", "floordiv", "ceildiv", "mod"):
            a, b = (self._interval(v, memo) for v in x.args)
            if x.op == "add": result = (_sum(a[0], b[0]), _sum(a[1], b[1]))
            elif x.op == "sub": result = (_sum(a[0], -b[1] if b[1] is not None else None), _sum(a[1], -b[0] if b[0] is not None else None))
            elif x.op == "mul":
                vals = [u*v for u in a for v in b] if None not in a+b else []
                if not vals and a == (0, 0): vals = [0]
                result = (min(vals), max(vals)) if vals else (None, None)
            elif x.op == "min": result = (_both(min, a[0], b[0]), _one(min, a[1], b[1]))
            elif x.op == "max": result = (_one(max, a[0], b[0]), _both(max, a[1], b[1]))
            elif x.op == "mod" and b[0] is not None and b[0] > 0:
                result = (0, b[1]-1 if b[1] is not None else None)
                # A complete multiple contributes no residue, even when its
                # counter spans too many values for bounded enumeration.
                if b[0] == b[1]:
                    numerator, divisor = x.args[0], b[0]
                    if (numerator.op == "mul" and numerator.args[0].op == "const"
                            and numerator.args[0].literal % divisor == 0):
                        result = (0, 0)
                    else:
                        form = _affine_form(numerator)
                        if form is not None and all(c % divisor == 0 for c in form[0].values()):
                            result = (form[1] % divisor,) * 2
            elif x.op in ("floordiv", "ceildiv") and b[0] == b[1] and b[0] is not None and b[0] > 0:
                divisor = b[0]
                # A known residue can tighten the first/last admissible
                # numerator without enumerating its domain. For example,
                # n >= 1 and n % 4 == 0 imply n // 4 >= 1.
                residue = self.refinements.get(key(binary("mod", *x.args)))
                low, high = a
                if residue is not None:
                    residue_low, residue_high = residue
                    residue_low = max(0, residue_low) if residue_low is not None else 0
                    residue_high = min(divisor - 1, residue_high) if residue_high is not None else divisor - 1
                    if low is not None:
                        rem = low % divisor
                        low += (residue_low - rem if rem < residue_low else
                                divisor - rem + residue_low if rem > residue_high else 0)
                    if high is not None:
                        rem = high % divisor
                        high -= (rem - residue_high if rem > residue_high else
                                 rem + divisor - residue_high if rem < residue_low else 0)
                result = tuple(_calculate(x.op, v, divisor) if v is not None else None for v in (low, high))
            else: result = (None, None)
        else: result = (None, None)
        form = _affine_form(x)
        if form is not None and form[0]:
            terms, offset = form
            for atom, coefficient in terms.items():
                if isinstance(atom, str):
                    continue
                remainder = _affine_atom(atom)
                if remainder.op != 'mod' or remainder.args[1].op != 'const' or remainder.args[1].literal <= 0:
                    continue
                numerator, divisor = remainder.args
                constant = _linear('sub', x, coefficient * _linear('sub', remainder, numerator))
                if constant.op == 'const':
                    lo, hi = self._interval(numerator, memo)
                    factor = -coefficient * divisor.literal
                    endpoints = [factor * (bound // divisor.literal) + constant.literal
                                 for bound in (lo, hi) if bound is not None]
                    if lo is not None and hi is not None:
                        result = (_one(max, result[0], min(endpoints)),
                                  _one(min, result[1], max(endpoints)))
            for known, constant, bound in self.affine_refinements.values():
                # Extract a proven affine subset, retaining all other terms.
                # The remainder has strictly fewer symbols, preventing cycles.
                common = {s: c for s, c in known.items() if terms.get(s) == c}
                if (common and (set(known) <= set(terms) or set(common) == set(terms))
                        and all(s not in terms or terms[s] == c for s, c in known.items())):
                    remainder = const(offset - constant)
                    for symbol, coefficient in terms.items():
                        if symbol not in common:
                            remainder = remainder + coefficient * _affine_atom(symbol)
                    low, high = self._interval(remainder, memo)
                    # Eliminate extra symbols together: past + current may have
                    # a tighter proven bound than the sum of their own bounds.
                    # Match existing affine facts directly, without recursion
                    # through relational bounds (which may contain cycles).
                    extra = {}
                    extra_low = extra_high = 0
                    for symbol, coefficient in known.items():
                        if symbol in common:
                            continue
                        extra[symbol] = coefficient
                        # Atom intervals use only independent symbol bounds:
                        # recursively reusing relational facts could form cycles.
                        lo, hi = (self.bounds.get(symbol, (None, None)) if isinstance(symbol, str)
                                  else Facts(bounds=self.bounds).interval(_affine_atom(symbol)))
                        if coefficient > 0:
                            extra_low = _sum(extra_low, coefficient * lo if lo is not None else None)
                            extra_high = _sum(extra_high, coefficient * hi if hi is not None else None)
                        else:
                            extra_low = _sum(extra_low, coefficient * hi if hi is not None else None)
                            extra_high = _sum(extra_high, coefficient * lo if lo is not None else None)
                    if extra:
                        opposite = {s: -c for s, c in extra.items()}
                        for other, shift, (lo, hi) in self.affine_refinements.values():
                            if other == extra:
                                extra_low = _one(max, extra_low, lo - shift if lo is not None else None)
                                extra_high = _one(min, extra_high, hi - shift if hi is not None else None)
                            elif other == opposite:
                                extra_low = _one(max, extra_low, shift - hi if hi is not None else None)
                                extra_high = _one(min, extra_high, shift - lo if lo is not None else None)
                    low = _sum(low, -extra_high if extra_high is not None else None)
                    high = _sum(high, -extra_low if extra_low is not None else None)
                    result = (_one(max, result[0], _sum(bound[0], low)),
                              _one(min, result[1], _sum(bound[1], high)))
        override = self.refinements.get(identity, (None, None))
        result = _one(max, result[0], override[0]), _one(min, result[1], override[1])
        memo[identity] = result
        return result

    def assume(self, condition: Expr):
        if key(condition) in self.truths:
            return
        self.truths.add(key(condition))
        self.predicates[key(condition)] = condition
        if condition.op == "not" and condition.args[0].op in ("lt", "le", "gt", "ge"):
            inner = condition.args[0]
            inverse = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}[inner.op]
            self.assume(compare(inverse, *inner.args))
        if condition.op == "and":
            for c in condition.args: self.assume(c)
        if condition.op in ("ge", "gt", "le", "lt", "eq") and condition.args[0].type == ScalarType.INDEX:
            a, b = condition.args
            # Retain a direct bound on an atomic min/max expression. Expanding
            # min(a,b)-constant alone loses that useful correlated bound.
            if b.op == 'const':
                limit = b.literal
                self._refine(a, {'ge': (limit, None), 'gt': (limit + 1, None),
                                'le': (None, limit), 'lt': (None, limit - 1),
                                'eq': (limit, limit)}[condition.op])
            if a.op == b.op == 'symbol' and condition.op in ('lt', 'le'):
                # A nested iterator can be bounded by its parent iterator.
                # Carry the parent's already-known upper limits through this
                # edge; no domain enumeration or cyclic relational recursion.
                for known in tuple(self.predicates.values()):
                    if (known.op in ('lt', 'le') and same_expr(known.args[0], b)
                            and not same_expr(known.args[1], a)):
                        strict = condition.op == 'lt' or known.op == 'lt'
                        self.assume(compare('lt' if strict else 'le', a, known.args[1]))
            if condition.op in ("lt", "le"):
                if b.op == "min":
                    for bound in b.args: self.assume(compare(condition.op, a, bound))
                if a.op == "max":
                    for bound in a.args: self.assume(compare(condition.op, bound, b))
            if condition.op in ("gt", "ge"):
                if b.op == "max":
                    for bound in b.args: self.assume(compare(condition.op, a, bound))
                if a.op == "min":
                    for bound in a.args: self.assume(compare(condition.op, bound, b))
            delta = sub(a, b)
            interval = {"ge": (0,None), "gt": (1,None), "le": (None,0), "lt": (None,-1), "eq": (0,0)}[condition.op]
            self._refine(delta, interval)
            self._refine(sub(b, a), (-interval[1] if interval[1] is not None else None,
                                    -interval[0] if interval[0] is not None else None))

    def _refine(self, x, value):
        old = self.refinements.get(key(x), (None,None))
        self.refinements[key(x)] = (_one(max, old[0], value[0]), _one(min, old[1], value[1]))
        form = _affine_form(x)
        if form is not None:
            self.affine_refinements[key(x)] = (*form, self.refinements[key(x)])
        low, high = self.refinements[key(x)]
        if x.op in ("min", "max"):
            for index, child in enumerate(x.args):
                if x.op == "min" and low is not None:
                    self.assume(child >= low)
                if x.op == "max" and high is not None:
                    self.assume(child <= high)
                other_low, other_high = self.interval(x.args[1 - index])
                if x.op == "min" and high is not None and other_low is not None and other_low > high:
                    self.assume(child <= high)
                if x.op == "max" and low is not None and other_high is not None and other_high < low:
                    self.assume(child >= low)
        if x.op in ("floordiv", "ceildiv") and x.args[1].op == "const" and x.args[1].literal > 0:
            numerator, divisor = x.args[0], x.args[1].literal
            if low is not None:
                self.assume(numerator >= (low * divisor if x.op == "floordiv" else (low - 1) * divisor + 1))
            if high is not None:
                self.assume(numerator <= ((high + 1) * divisor - 1 if x.op == "floordiv" else high * divisor))

    def prove(self, condition: Expr, _piecewise_budget=3) -> bool | None:
        if hasattr(self, '_proof_interval_memo'):
            return self._prove(condition, _piecewise_budget)
        self._proof_interval_memo: dict[tuple, Interval] = {}
        try:
            return self._prove(condition, _piecewise_budget)
        finally:
            # fork() copies only facts, so branch proofs own separate caches.
            # Exceptions must not leave a cache alive for the next query.
            del self._proof_interval_memo

    def _prove(self, condition: Expr, _piecewise_budget=3) -> bool | None:
        if condition.op == "const": return condition.literal if condition.type == ScalarType.BOOL else None
        if key(condition) in self.truths: return True
        if key(logical_not(condition)) in self.truths: return False
        if condition.op == "not":
            p = self.prove(condition.args[0], _piecewise_budget); return None if p is None else not p
        if condition.op in ("and", "or"):
            a, b = (self.prove(c, _piecewise_budget) for c in condition.args)
            if condition.op == "and": return False if a is False or b is False else (True if a is True and b is True else None)
            return True if a is True or b is True else (False if a is False and b is False else None)
        if condition.op in ("eq", "lt", "le", "gt", "ge") and condition.args[0].type != ScalarType.BOOL:
            # The result of a zero-trip ownership loop is a lazy selection of
            # the initial or final generation. Prove each feasible alternative
            # under its own condition rather than merging their shape bounds.
            pending = list(condition.args)
            while pending:
                selected = pending.pop()
                if selected.op == "select":
                    guard, yes, no = selected.args
                    decided = self.prove(guard, _piecewise_budget)
                    if decided is not None:
                        return self.prove(_replace_expr(condition, selected, yes if decided else no), _piecewise_budget)
                    outcomes = []
                    for predicate, value in ((guard, yes), (logical_not(guard), no)):
                        branch = self.fork()
                        branch.assume(predicate)
                        outcomes.append(branch.prove(_replace_expr(condition, selected, value), _piecewise_budget))
                    if outcomes[0] is not None and outcomes[0] is outcomes[1]:
                        return outcomes[0]
                    return None
                pending.extend(selected.args)
            left, right = condition.args
            if (condition.op in ("ge", "le") and left.op == right.op
                    and left.op in ("floordiv", "ceildiv")
                    and same_expr(left.args[1], right.args[1])
                    and self.interval(left.args[1])[0] is not None
                    and self.interval(left.args[1])[0] > 0):
                # Rounding preserves non-strict order, not strict inequality.
                ordered = compare(condition.op, left.args[0], right.args[0])
                if self.prove(ordered, _piecewise_budget) is True:
                    return True
            low, high = self.interval(sub(*condition.args))
            settled = _compare_interval(condition.op, low, high)
            if settled is not None:
                return settled
            if condition.op == "eq":
                for shifted, rounded in ((left, right), (right, left)):
                    if (shifted.op == "add" and same_expr(shifted.args[1], 1)
                            and shifted.args[0].op == "ceildiv" and rounded.op == "ceildiv"):
                        clipped, divisor = shifted.args[0].args
                        if (clipped.op == "max" and divisor.op == "const" and divisor.literal > 0
                                and same_expr(divisor, rounded.args[1])):
                            numerator = (clipped.args[1] if same_expr(clipped.args[0], 0) else
                                         clipped.args[0] if same_expr(clipped.args[1], 0) else None)
                            if numerator is not None:
                                # ceil(max(n,0)/d)+1 = ceil((n+d)/d) whenever
                                # d>0 and n+d>0. Keep the rounded numerator
                                # intact while comparing equivalent clipped
                                # min/max forms, instead of splitting all cases.
                                target = rounded.args[0]
                                if (self.prove(target > 0, _piecewise_budget) is True
                                        and self.prove(numerator + divisor == target, _piecewise_budget) is True):
                                    return True
            normalized = []
            folded = tuple(_fold_exact_rounded_atoms(operand, self) for operand in (left, right))
            if any(not same_expr(before, after) for before, after in zip((left, right), folded)):
                result = self.prove(compare(condition.op, *folded), _piecewise_budget)
                if result is not None:
                    return result
            for operand in (left, right):
                for _ in range(3):
                    reduced = _reduce_bounded_atoms(_normalize_rounding(operand), self)
                    if same_expr(reduced, operand):
                        break
                    operand = reduced
                normalized.append(operand)
            expanded = _normalize_rounding(_linear("sub", *normalized))
            if not same_expr(expanded, sub(left, right)):
                extra_low, extra_high = self.interval(expanded)
                low, high = _one(max, low, extra_low), _one(min, high, extra_high)
            if _compare_interval(condition.op, low, high) is None:
                # Some branch bounds name the original clipped expression.
                # Keep both equivalent forms: reducing that atom first may
                # expose a cancellation that rounding-first cannot retain.
                reduced = tuple(_reduce_bounded_atoms(operand, self) for operand in (left, right))
                if any(not same_expr(before, after) for before, after in zip((left, right), reduced)):
                    alternative = _normalize_rounding(_linear('sub', *(
                        _normalize_rounding(operand) for operand in reduced)))
                    extra_low, extra_high = self.interval(alternative)
                    low, high = _one(max, low, extra_low), _one(min, high, extra_high)
            lowered = _lower_remainders(sub(left, right), self)
            lower = _normalize_rounding(lowered)
            if not same_expr(lower, sub(left, right)):
                low = _one(max, low, self.interval(lower)[0])
            if not same_expr(lowered, sub(left, right)):
                low = _one(max, low, _bounded_linear_lower(lowered, self))
            if condition.op == "eq":
                if low == high == 0: return True
                if (low is not None and low > 0) or (high is not None and high < 0): return False
            if condition.op in ("ge", "gt"):
                limit = 0
                if low is not None and (low >= limit if condition.op == "ge" else low > limit): return True
                if high is not None and (high < limit if condition.op == "ge" else high <= limit): return False
            if condition.op in ("le", "lt"):
                if high is not None and (high <= 0 if condition.op == "le" else high < 0): return True
                if low is not None and (low > 0 if condition.op == "le" else low >= 0): return False
                return self.prove(compare("ge" if condition.op == "le" else "gt", condition.args[1], condition.args[0]), _piecewise_budget)
        bounded = self.prove_bounded(condition)
        if bounded is not None or _piecewise_budget <= 0:
            return bounded
        # Bounded arithmetic has a small number of structural cases (e.g. a
        # sliding start clipped at zero). Split at most three min/max choices,
        # independent of sequence length, and require the claim in every case.
        pending = [(condition, False)]
        while pending:
            selected, visited = pending.pop()
            if not visited:
                pending.append((selected, True))
                pending.extend((arg, False) for arg in selected.args)
            elif selected.op in ('min', 'max'):
                a, b = selected.args
                guard = a <= b
                outcomes = []
                for positive in (True, False):
                    predicate = guard if positive else logical_not(guard)
                    known = self.prove(predicate, 0)
                    if known is False:
                        continue
                    branch = self.fork()
                    branch.assume(predicate)
                    chosen = a if positive == (selected.op == 'min') else b
                    outcome = branch.prove(_replace_expr(condition, selected, chosen), _piecewise_budget - 1)
                    if outcome is None:
                        return None
                    outcomes.append(outcome)
                return outcomes[0] if outcomes and all(v is outcomes[0] for v in outcomes) else None
        return None

    def prove_bounded(self, condition: Expr) -> bool | None:
        """Check a small scalar domain without expanding any IR loop body.

        Independent predicates may narrow the domain. Predicates involving
        additional unknown symbols are ignored, so the result is conservative.
        """
        symbols = free_symbols(condition)
        if len(symbols) != 1:
            return None
        symbol, = symbols
        low, high = self.interval(Expr("symbol", ScalarType.INDEX, symbol=symbol))
        if type(low) is not int or type(high) is not int or not 0 <= high - low < 256:
            return None
        predicates = [p for p in self.predicates.values() if free_symbols(p) <= symbols]
        outcomes = set()
        try:
            for value in range(low, high + 1):
                binding = {symbol: value}
                if all(evaluate(p, binding) for p in predicates):
                    result = evaluate(condition, binding)
                    if type(result) is not bool:
                        return None
                    outcomes.add(result)
                    if len(outcomes) > 1:
                        return None
        except (ArithmeticError, KeyError, ValueError, TypeError):
            return None
        return next(iter(outcomes)) if len(outcomes) == 1 else None



def substitute(x: Expr, bindings: Mapping[str, Expr]) -> Expr:
    """Substitute control symbols and rebuild through the normal simplifiers."""
    if x.op == "symbol": return bindings.get(x.symbol, x)
    if x.op in ("const", "lane_index", "sequence_item"): return x
    args = tuple(substitute(arg, bindings) for arg in x.args)
    return _rebuild(x, args)


def _rebuild(x, args):
    if not args: return x
    if x.op == "add": return add(*args)
    if x.op == "sub": return sub(*args)
    if x.op == "mul": return mul(*args)
    if x.op in ("min", "max"): return minmax(x.op, *args)
    if x.op in ("floordiv", "ceildiv", "mod"): return binary(x.op, *args)
    if x.op in ("eq", "lt", "le", "gt", "ge"): return compare(x.op, *args)
    if x.op in ("and", "or"): return logical(x.op, *args)
    if x.op == "not": return logical_not(*args)
    if x.op == "select": return select(*args)
    raise ValueError(f"unknown expression {x.op}")


def _sum(a,b): return a+b if a is not None and b is not None else None


def _compare_interval(op, low, high):
    if op == 'eq':
        if low == high == 0: return True
        if (low is not None and low > 0) or (high is not None and high < 0): return False
    if op in ('ge', 'gt'):
        if low is not None and (low >= 0 if op == 'ge' else low > 0): return True
        if high is not None and (high < 0 if op == 'ge' else high <= 0): return False
    if op in ('le', 'lt'):
        if high is not None and (high <= 0 if op == 'le' else high < 0): return True
        if low is not None and (low > 0 if op == 'le' else low >= 0): return False
    return None
def _both(fn,a,b): return fn(a,b) if a is not None and b is not None else None
def _one(fn,a,b):
    if a is None: return b
    if b is None: return a
    return fn(a,b)
