"""DOT's group feedback path. Inputs are raw E6M9 scales and a signed array sum.

The activation and weight products each discard low bits into a sticky bit.
The feedback register and output port round *the same* normalized sum in
different ways. In particular, the feedback is not a VPU E6M11 add.
"""
from operator import index
from typing import NamedTuple

from ..e6 import require_word


class Term(NamedTuple):
    sign: int
    exponent: int
    significand: int
    zero: bool


class Result(NamedTuple):
    accumulator: int  # E6M11 with sticky low bit
    word: int         # E6M9 round-to-nearest-even


def _jam(n: int, shift: int) -> int:
    if shift <= 0:
        return n << -shift
    return (n >> shift) | int(bool(n & ((1 << shift) - 1)))


def term(fixed: int, weight_scale: int, activation_scale: int) -> Term:
    """One K64 product after the array. The scale ports ignore their sign."""
    fixed = index(fixed)
    ws = require_word(weight_scale, 9)
    xs = require_word(activation_scale, 9)
    if not -(1 << 31) <= fixed < 1 << 31:
        raise ValueError("DOT array sum must fit in 32 signed bits")
    # RTL complements the negative word (|v| - 1), so -1 yields a zero term.
    magnitude = ~fixed if fixed < 0 else fixed
    lead = max(0, magnitude.bit_length() - 1)
    sig = _jam(magnitude, lead - 9)
    we, xe = (ws >> 9) & 63, (xs >> 9) & 63
    first = sig * (512 | (xs & 511))
    carry = first >> 19
    second = _jam(first, 9 + carry) * (512 | (ws & 511))
    exp = lead + xe + carry + we - 31 + (second >> 19)
    return Term(int(fixed < 0), exp, _jam(second, 5 + (second >> 19)),
                not magnitude or not we or not xe)


def accumulate(t: Term, previous: int) -> Result:
    """Align at 13 bits, add/subtract and normalize once, producing both taps."""
    previous = require_word(previous)
    ae = (previous >> 11) & 63
    af = 2048 | (previous & 2047)
    a = (af << 1) if ae else 0
    b = ((t.significand >> 1) | (t.significand & 1)) if not t.zero else 0
    if not ae or (not t.zero and (t.exponent, t.significand) > (ae, af << 2)):
        big, small, exponent, sign = b, a, t.exponent, t.sign
    else:
        big, small, exponent, sign = a, b, ae, previous >> 17
    aligned = _jam(small, min(15, abs(t.exponent - ae)))
    total = big - aligned if t.sign != previous >> 17 else big + aligned
    if not 0 <= total < 1 << 14:
        raise ValueError("invalid DOT accumulator sum")
    shift = 14 - total.bit_length()
    exponent += 1 - shift
    if not total or exponent <= 0:
        return Result(0, 0)
    norm = total << shift
    acc = (sign << 17) | (min(63, exponent) << 11) | ((norm >> 2) & 2046) | int(bool(norm & 7))
    magnitude = (exponent << 9) | ((norm >> 4) & 511)
    rounded = magnitude + int(bool(norm & 8) and bool(norm & 23))
    return Result(acc, (sign << 15) | min(0x7e00, rounded))
