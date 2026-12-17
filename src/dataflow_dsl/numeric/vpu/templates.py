"""The sixteen VEC datapaths, before routing their independent output taps."""
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntFlag, auto

from ...ir.vpu import Template, Vec
from ..e6 import Sfu, add_checked, mul_checked, neg, rr_checked, sfu_checked
from ..e6.acc import AccMode, acc_row_checked
from .maximum import group_amax


type Row = tuple[int, ...]


class Fault(IntFlag):
    NONE = 0
    ADD = auto()
    MUL = auto()
    SFU = auto()
    ACC = auto()
    RR = auto()


@dataclass(frozen=True, slots=True)
class VecResult:
    """Raw E6M11 outputs. Factor is the RR result, not a multiplier on data."""

    data: Row
    terms: Row = ()
    total: int | None = None
    factor: int | None = None
    amax: Row = ()
    faults: Fault = Fault.NONE


def vec(
    template: Template, p: Sequence[int] | None = None, *,
    q: Sequence[int] | None = None, c: Sequence[int] | int | None = None,
    mode: AccMode = AccMode.SUM, amax: bool = False,
    bubbles: Sequence[int] | None = None,
) -> VecResult:
    """Execute one VEC on widened lane words. Scalar C broadcasts explicitly.

    A bubble count is measured before each term at the accumulator entrance.
    Each MUL is rounded independently, including both products of a RoPE pair.
    """
    if not isinstance(template, Template):
        raise TypeError("expected a VEC template")
    for name, operand, needed in (
        ("P", p, template.needs_p), ("Q", q, template.needs_q), ("C", c, template.needs_c),
    ):
        if (operand is not None) != needed:
            raise ValueError(f"{template.name}: incorrect {name} port binding")
    if bubbles is not None and not template.accumulates:
        raise ValueError("only an ACC row accepts a bubble pattern")
    n = len(p) if p is not None else (1 if isinstance(c, int) else len(c) if c is not None else 0)
    Vec(template, n, mode=mode, amax=amax)
    x = () if p is None else p
    y = () if q is None else q
    coeff = (c,) * n if isinstance(c, int) else (() if c is None else c)
    if (template.needs_q and len(y) != n) or (template.needs_c and len(coeff) != n):
        raise ValueError(f"{template.name}: unequal operand lengths")

    faults = Fault.NONE

    def add(a: int, b: int) -> int:
        nonlocal faults
        word, error = add_checked(a, b)
        if error:
            faults |= Fault.ADD
        return word

    def mul(a: int, b: int) -> int:
        nonlocal faults
        word, error = mul_checked(a, b)
        if error:
            faults |= Fault.MUL
        return word

    def sfu(a: int, fn: Sfu) -> int:
        nonlocal faults
        word, error = sfu_checked(a, fn)
        if error:
            faults |= Fault.SFU
        return word

    def silu(a: int) -> int:
        return mul(sfu(a, Sfu.SIGMOID), a)

    terms: Row = ()
    match template:
        case Template.ADD_Q:
            data = tuple(add(a, b) for a, b in zip(x, y, strict=True))
        case Template.ADD_C:
            data = tuple(add(a, b) for a, b in zip(x, coeff, strict=True))
        case Template.SUB_C:
            data = tuple(add(a, neg(b)) for a, b in zip(x, coeff, strict=True))
        case Template.PASS:
            data = tuple(add(a, 0) for a in x)
        case Template.MUL_C | Template.NORM:
            data = tuple(mul(a, b) for a, b in zip(x, coeff, strict=True))
            if template == Template.NORM:
                terms = tuple(mul(a, a) for a in x)
        case Template.MUL_Q:
            data = tuple(mul(a, b) for a, b in zip(x, y, strict=True))
        case Template.MUL_ADD:
            data = tuple(add(mul(a, k), b) for a, b, k in zip(x, y, coeff, strict=True))
        case Template.ROPE:
            rotated = []
            for i in range(0, n, 2):
                a, b = x[i], x[i + 1]
                cosine, sine = coeff[i], coeff[i + 1]
                rotated.append(add(mul(a, cosine), neg(mul(b, sine))))
                rotated.append(add(mul(b, cosine), mul(a, sine)))
            data = tuple(rotated)
        case Template.SFU_SIG:
            data = tuple(sfu(a, Sfu.SIGMOID) for a in x)
        case Template.SFU_DECAY:
            data = terms = tuple(sfu(a, Sfu.DECAY) for a in x)
        case Template.SILU | Template.SILU_L2:
            data = tuple(silu(a) for a in x)
            if template == Template.SILU_L2:
                terms = tuple(mul(a, a) for a in data)
        case Template.SOFTPLUS_MUL:
            data = tuple(mul(sfu(a, Sfu.SOFTPLUS), k) for a, k in zip(x, coeff, strict=True))
        case Template.UG:
            data = tuple(mul(x[i + 1], silu(x[i])) for i in range(0, n, 2))
        case Template.COPY_C:
            data = tuple(add(0, k) for k in coeff)

    total = factor = None
    if terms:
        total, error = acc_row_checked(terms, mode, bubbles=bubbles)
        if error:
            faults |= Fault.ACC
        factor, error = rr_checked(total, inverse_sqrt=mode != AccMode.SUM)
        if error:
            faults |= Fault.RR
    # PASS taps X at issue, before ADD(X, 0) normalizes the write-back word.
    maxima = group_amax(x if template == Template.PASS else data) if amax else ()
    return VecResult(data, terms, total, factor, maxima, faults)
