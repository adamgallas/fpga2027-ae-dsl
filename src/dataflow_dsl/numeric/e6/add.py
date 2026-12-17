"""Exact dyadic addition with e6_add's cancellation and exponent semantics."""
from .formats import _pack, require_word


def neg(a: int, fraction: int = 11) -> int:
    return require_word(a, fraction) ^ (1 << (fraction + 6))


def _aligned(word: int, fraction: int) -> int:
    """Signed units of 2**(-31-fraction), spanning all exponent fields."""
    exponent = (word >> fraction) & 63
    if not exponent:
        return 0
    magnitude = ((1 << fraction) | (word & ((1 << fraction) - 1))) << exponent
    return -magnitude if word >> (fraction + 6) else magnitude


def add_checked(a: int, b: int, fraction: int = 11) -> tuple[int, bool]:
    """Return (word, output_error). A reserved input is finite and flagged."""
    a, b = require_word(a, fraction), require_word(b, fraction)
    total = _aligned(a, fraction) + _aligned(b, fraction)
    # Exact cancellation is +0 except when both operands carry a minus.
    sign = int(total < 0) if total else (a & b) >> (fraction + 6)
    word, saturated = _pack(abs(total), -31 - fraction, sign, fraction, arithmetic=True)
    reserved = ((a >> fraction) & 63) == 63 or ((b >> fraction) & 63) == 63
    return word, reserved or saturated


def add(a: int, b: int, fraction: int = 11) -> int:
    return add_checked(a, b, fraction)[0]
