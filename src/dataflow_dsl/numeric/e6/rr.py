"""Reciprocal and inverse square root using the lane's shared 4K x 9 ROM."""
from .formats import require_word
from ..rom import load_rom


def rr_checked(word: int, *, inverse_sqrt: bool) -> tuple[int, bool]:
    """Return (E6M11 word, output_error) including zero and reserved inputs."""
    word = require_word(word)
    exponent = (word >> 11) & 63
    fraction = word & 0x7FF
    sign = word & 0x20000
    error = exponent in (0, 63) or (inverse_sqrt and bool(sign))
    if inverse_sqrt:
        # The unbiased exponent is even when the biased field is odd.
        sign = 0
        exact = fraction == 0 and bool(exponent & 1)
        field = ((92 - exponent) >> 1) + int(exact)
        bank = 2 + (exponent & 1)
    else:
        exact = fraction == 0
        field = 61 - exponent + int(exact)
        bank = 0
    if exponent == 0:
        return sign | 0x1F7FF, error
    if field <= 0:
        return sign, error

    result = sign | (field << 11)
    if not exact:
        rom = load_rom("e6_rr.mem")
        cell = fraction >> 1
        fine = rom[(bank << 10) | cell]
        coarse = rom[0x400 | (bank << 6) | (cell >> 4)]
        result |= (coarse << 4) + fine
    return result, error


def reciprocal(word: int) -> int:
    return rr_checked(word, inverse_sqrt=False)[0]


def rsqrt(word: int) -> int:
    return rr_checked(word, inverse_sqrt=True)[0]
