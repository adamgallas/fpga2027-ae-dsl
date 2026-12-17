"""MUL0 exposes both the exact significand product and the rounded E6 word."""
from dataclasses import dataclass

from .formats import _pack, require_word


@dataclass(frozen=True, slots=True)
class RawProduct:
    product: int
    exponent_sum: int
    sign: int
    zero: bool
    fraction: int = 11

    @property
    def bits(self) -> int:
        """The raw tap's {product, exponent_sum, sign, zero} wire."""
        return (self.product << 9) | (self.exponent_sum << 2) | (self.sign << 1) | self.zero


def mul_raw(a: int, b: int, fraction: int = 11) -> RawProduct:
    """Both hidden bits enter the DSP even on a zero operand."""
    if fraction not in (9, 11):
        raise ValueError("the lane multiplier supports E6M9 and E6M11")
    a, b = require_word(a, fraction), require_word(b, fraction)
    ea, eb = (a >> fraction) & 63, (b >> fraction) & 63
    hidden = 1 << fraction
    product = (hidden | (a & (hidden - 1))) * (hidden | (b & (hidden - 1)))
    return RawProduct(product, ea + eb, (a ^ b) >> (fraction + 6), not ea or not eb, fraction)


def _rounded(raw: RawProduct) -> tuple[int, bool]:
    return _pack(
        0 if raw.zero else raw.product, raw.exponent_sum - 62 - 2 * raw.fraction,
        raw.sign, raw.fraction, arithmetic=True,
    )


def round_e6(raw: RawProduct) -> int:
    return _rounded(raw)[0]


def mul_checked(a: int, b: int, fraction: int = 11) -> tuple[int, bool]:
    """Return (word, output_error). Reserved operands flag even a zero result."""
    word, saturated = _rounded(mul_raw(a, b, fraction))
    reserved = ((a >> fraction) & 63) == 63 or ((b >> fraction) & 63) == 63
    return word, bool(reserved or saturated)


def mul(a: int, b: int, fraction: int = 11) -> int:
    return round_e6(mul_raw(a, b, fraction))
