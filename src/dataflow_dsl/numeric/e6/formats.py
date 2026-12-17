"""Raw E6 words and integer rounding shared by the lane's arithmetic units."""
from __future__ import annotations

import math
from operator import index


def require_word(word: int, fraction: int = 11) -> int:
    """Validate an unsigned sign/6-bit-exponent/fraction word without masking it."""
    if fraction not in (9, 11, 13):
        raise ValueError("unsupported E6 fraction width")
    if type(word) is not int:
        if isinstance(word, bool):
            raise TypeError("expected an integer E6 word")
        word = index(word)
    if not 0 <= word < 1 << (fraction + 7):
        raise ValueError(f"expected an unsigned {fraction + 7}-bit word")
    return word


def shift_rne(magnitude: int, shift: int) -> int:
    """Scale an unsigned magnitude by 2**-shift, rounding ties to even."""
    if magnitude < 0:
        raise ValueError("negative magnitude")
    if shift <= 0:
        return magnitude << -shift
    if shift > magnitude.bit_length():
        return 0
    retained = magnitude >> shift
    rest = magnitude - (retained << shift)
    half = 1 << (shift - 1)
    return retained + int(rest > half or (rest == half and retained & 1))


def shift_signed_rne(value: int, shift: int) -> int:
    return -shift_rne(-value, shift) if value < 0 else shift_rne(value, shift)


def widen(word16: int) -> int:
    """Widen a DOT or MetaBuf E6M9 word to E6M11 by appending two zeros."""
    return require_word(word16, 9) << 2


def narrow(word18: int) -> int:
    """E6M11 to E6M9 as in vpu_lane_pkg.e6m9_narrow, before slot extension."""
    word18 = require_word(word18)
    if word18 & 0x1F800 == 0:
        return 0
    # Rounding the magnitude as a whole propagates a fraction carry into e.
    rounded = shift_rne(word18 & 0x1FFFF, 2)
    return ((word18 >> 2) & 0x8000) | min(rounded, 0x7DFF)


def sign_extend18(word16: int) -> int:
    """Pack a 16-bit payload in an ActBuf slot, repeating its sign bit."""
    word16 = require_word(word16, 9)
    return word16 | (0x30000 if word16 & 0x8000 else 0)


def _pack(
    magnitude: int, unit: int, sign: int, fraction: int, *, arithmetic: bool,
) -> tuple[int, bool]:
    """Pack the exact dyadic magnitude * 2**unit and the unit's range flag.

    ADD and MUL flush before rounding, with no error on flush. The shared
    integer converter tests the rounded exponent and reports both ends.
    """
    sign_bits = sign << (fraction + 6)
    if not magnitude:
        return sign_bits, False
    lead = magnitude.bit_length() - 1
    exponent = lead + unit + 31
    if arithmetic and exponent <= 0:
        return sign_bits, False
    kept = shift_rne(magnitude, lead - fraction)
    exponent += kept >> (fraction + 1)
    if exponent <= 0:
        return sign_bits, True
    if exponent > 62:
        return sign_bits | ((63 << fraction) - 1), True
    return sign_bits | (exponent << fraction) | (kept & ((1 << fraction) - 1)), False


def convert_checked(
    magnitude: int, unit: int, sign: int = 0, fraction: int = 11,
    *, data_width: int | None = None, lead_width: int | None = None,
) -> tuple[int, bool]:
    """Return (word, output_range) for e6_convert, including optional LEAD_W."""
    if magnitude < 0 or sign not in (0, 1) or fraction not in (9, 11, 13):
        raise ValueError("invalid E6 converter input")
    if data_width is not None:
        if not fraction + 3 <= data_width <= 64 or magnitude.bit_length() > data_width:
            raise ValueError("invalid data width or oversized magnitude")
    if lead_width is not None:
        if data_width is None or not 2 <= lead_width <= data_width:
            raise ValueError("lead_width requires a valid data_width")
        if magnitude and magnitude.bit_length() <= data_width - lead_width:
            return sign << (fraction + 6), True
    return _pack(magnitude, unit, sign, fraction, arithmetic=False)


def convert(magnitude: int, unit: int, sign: int = 0, fraction: int = 11) -> int:
    """Convert a signed-magnitude integer in units of 2**unit to E6."""
    return convert_checked(magnitude, unit, sign, fraction)[0]


def encode(value: float, fraction: int = 11) -> int:
    """Fixture input only. Encode a finite host number using integer conversion."""
    if not math.isfinite(value):
        raise ValueError("E6 fixture inputs must be finite")
    numerator, denominator = value.as_integer_ratio()
    sign = int(math.copysign(1.0, value) < 0)
    return convert(abs(numerator), 1 - denominator.bit_length(), sign, fraction)


def decode(word: int, fraction: int = 11) -> float:
    """Debug only. Show the arithmetic value, including finite exponent 63."""
    word = require_word(word, fraction)
    exponent = (word >> fraction) & 63
    magnitude = (1 << fraction) | (word & ((1 << fraction) - 1))
    value = math.ldexp(magnitude, exponent - 31 - fraction) if exponent else 0.0
    return -value if word >> (fraction + 6) else value
