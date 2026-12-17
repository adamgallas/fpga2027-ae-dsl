"""Unified VPU QUANT. Keep the header and integer rounding paths separate."""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...ir.vpu import FixedPoint as FixedPoint
from ...quantization import DynamicInt, Scale
from ..e6 import mul, mul_raw, reciprocal
from ..e6.formats import require_word, shift_rne
from .maximum import group_amax


_ONE = 31 << 11
_WORD_MASK = (1 << 18) - 1


class QuantBeat(NamedTuple):
    data: int
    is_scale: bool
    last: bool

    def packed(self) -> int:
        """Port monitor encoding {is_scale, last, data[17:0]}."""
        return (self.is_scale << 19) | (self.last << 18) | self.data


@dataclass(frozen=True, slots=True)
class Quantized:
    """Raw 18-bit slots and E6M9 headers, including rows assembled from several tasks."""

    codes: tuple[int, ...]
    scales: tuple[int, ...]
    rule: DynamicInt | FixedPoint

    def __post_init__(self) -> None:
        _check_task(len(self.codes), self.rule, assembled=True)
        headers = (len(self.codes) + 63) // 64 if isinstance(self.rule, DynamicInt) else 0
        if len(self.scales) != headers:
            raise ValueError("QUANT header count differs from the task")
        if any(type(x) is not int or not 0 <= x < 63 << 9 for x in self.scales):
            raise ValueError("QUANT scale must be a nonnegative E6M9 magnitude")
        bits = self.rule.bits if isinstance(self.rule, DynamicInt) else 18
        limit = (1 << (bits - 1)) - 1
        for word in self.codes:
            if type(word) is not int or not 0 <= word <= _WORD_MASK:
                raise ValueError("QUANT data must be raw 18-bit words")
            signed = word if word < 1 << 17 else word - (1 << 18)
            if abs(signed) > limit:
                raise ValueError("QUANT data exceeds the symmetric code range")

    @classmethod
    def join(cls, rows: Sequence[Quantized]) -> Quantized:
        """Append whole groups without requantizing. Only the final row may end short."""
        if not rows:
            raise ValueError("cannot join an empty list of rows")
        rule = rows[0].rule
        if any(row.rule != rule for row in rows):
            raise ValueError("joined rows require the same quantization rule")
        if isinstance(rule, DynamicInt) and any(len(row.codes) % rule.group for row in rows[:-1]):
            raise ValueError("cannot append after a partial quantization group")
        return cls(tuple(c for row in rows for c in row.codes),
                   tuple(s for row in rows for s in row.scales), rule)

    def signed_codes(self) -> tuple[int, ...]:
        """Interpret the 18-bit port slots as signed integers, without rescaling."""
        return tuple((word ^ 0x20000) - 0x20000 for word in self.codes)

    def beats(self) -> tuple[QuantBeat, ...]:
        """Emit each header before its codes. Only the final integer has last."""
        out = []
        for i, code in enumerate(self.codes):
            if self.scales and i % 64 == 0:
                out.append(QuantBeat(self.scales[i // 64], True, False))
            out.append(QuantBeat(code, False, i == len(self.codes) - 1))
        return tuple(out)


def _check_task(length: int, rule: DynamicInt | FixedPoint, *, assembled: bool = False) -> None:
    if isinstance(rule, DynamicInt):
        if rule.bits not in (8, 14) or rule.group != 64:
            raise ValueError("dynamic QUANT supports INT8 and INT14 in groups of 64")
        # A logical matrix input can join any number of independently
        # checked QUANT frames. ActBuf residency is checked by the allocator.
        if length < 1 or (not assembled and length > 2048):
            raise ValueError("dynamic row expects 1..2048 words per task")
    elif isinstance(rule, FixedPoint):
        if not 1 <= length <= 8192:
            raise ValueError("fixed QUANT expects 1..8192 words")
    else:
        raise TypeError("unsupported QUANT rule")


def _magnitude(word: int) -> int:
    word = require_word(word)
    exponent = (word >> 11) & 63
    if exponent == 63 or (exponent and word >> 17):
        raise ValueError("QUANT factors and maxima must be nonnegative E6M11 magnitudes")
    return word & 0x1FFFF


def _scale(magnitude: int, drop: int) -> int:
    # Header rounding can carry from exponent 62 to 63 *before* the step
    # shift. Saturating as an ordinary E6M9 conversion first loses that bit.
    exponent = magnitude >> 11
    if not exponent:
        return 0
    rounded = shift_rne(magnitude, 2) - (drop << 9)
    if rounded < 1 << 9:
        return 0
    return min(rounded, (63 << 9) - 1)


def _code(word: int, gain: int, a_exp: int, k: int, limit: int) -> int:
    """MUL0's raw tap to an 18-bit port word, with exactly one RNE."""
    if (require_word(word) >> 11) & 63 == 63:
        raise ValueError("QUANT cannot encode a reserved exponent")
    raw = mul_raw(word, gain)
    if raw.zero:
        return 0
    # u*gain = product * 2^(exponent_sum - 62 - 22). Dynamic quantization
    # additionally scales by 2^(31 - a_exp); fixed quantization uses a_exp=31.
    shift = 53 + a_exp - k - raw.exponent_sum
    mag = min(limit, shift_rne(raw.product, shift))
    return (-mag if raw.sign else mag) & _WORD_MASK


def dynamic_quant(
    words: Sequence[int], rule: DynamicInt, *,
    amax: Sequence[int] | None = None, factor: int = _ONE,
) -> Quantized:
    """Replay a VRF row with the accompanying AMAX stream and optional RR factor.

    A supplied AMAX stream belongs to the producing VEC task. Recomputing its
    contents from this input would hide a misrouted group or a stale value.
    """
    if not isinstance(rule, DynamicInt):
        raise TypeError("dynamic QUANT needs a DynamicInt rule")
    _check_task(len(words), rule)
    factor = _magnitude(factor)
    maxima = group_amax(words) if amax is None else amax
    if len(maxima) != (len(words) + 63) // 64:
        raise ValueError("dynamic QUANT needs one AMAX value per group")
    k = rule.bits - 1
    drop = k if rule.scale == Scale.STEP else 0
    codes: list[int] = []
    scales: list[int] = []
    for i, peak in enumerate(maxima):
        a = _magnitude(peak)
        a_exp = a >> 11
        # RR receives a normalized significand. The exponent is restored in
        # the integer shifter. The row factor enters only the MUL1 header
        # path, except that zero forces all integer outputs to zero too.
        gain = reciprocal(_ONE | (a & 2047)) if a_exp and factor >> 11 else 0
        scales.append(_scale(mul(a, factor), drop))
        for u in words[i * 64:(i + 1) * 64]:
            codes.append(_code(u, gain, a_exp, k, (1 << k) - 1))
    return Quantized(tuple(codes), tuple(scales), rule)


def fixed_quant(words: Sequence[int], rule: FixedPoint, *, factor: int) -> Quantized:
    """Direct factor multiplication. Fixed tasks have no AMAX or header."""
    if not isinstance(rule, FixedPoint):
        raise TypeError("fixed QUANT needs a FixedPoint rule")
    _check_task(len(words), rule)
    factor = _magnitude(factor)
    codes = tuple(_code(u, factor, 31, rule.fraction, 131071) for u in words)
    return Quantized(codes, (), rule)
