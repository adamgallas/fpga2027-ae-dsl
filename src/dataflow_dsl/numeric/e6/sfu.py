"""SFU table address generation, sign folding and guard-bit rounding."""
from enum import IntEnum

from .formats import require_word
from ..rom import load_rom


class Sfu(IntEnum):
    SIGMOID = 0
    SOFTPLUS = 1
    DECAY = 2


# Each region takes a different contiguous slice of the Q4.15 position.
_REGIONS = ((0x000, 5, 0x7FF), (0x800, 6, 0x3FF), (0xC00, 8, 0x1FF), (0xE00, 15, 7))


def sfu_checked(
    word: int, function: Sfu, *, input_fraction: int = 11, output_fraction: int = 11,
    gelu_erf: bool | None = None,
) -> tuple[int, bool]:
    """Return (word, output_error) using e6_sfu's input and output formats."""
    if input_fraction not in (9, 11) or output_fraction not in (9, 11):
        raise ValueError("the SFU supports E6M9 and E6M11")
    if not isinstance(function, Sfu):
        raise TypeError("expected an Sfu function")
    word = require_word(word, input_fraction)
    negative = bool(word >> (input_fraction + 6))
    exponent = (word >> input_fraction) & 63
    fraction = (word << (11 - input_fraction)) & 0x7FF
    error = exponent == 63

    # The shift range ends at e=19. Below that the fold adds the midpoint
    # of the dropped interval, 2**-13 in units of 2**-15.
    above = exponent > 34
    position = 4 if exponent < 19 else ((0x800 | fraction) << 7) >> max(0, 34 - exponent)
    prefix, shift, mask = _REGIONS[max(0, min(3, exponent - 31))]
    cell = prefix | ((position >> shift) & mask) | (7 if above else 0)
    if gelu_erf is None:
        rom = load_rom("e6_sfu.mem")
        base = int(function) << 12
        fine = rom[base + cell]
        coarse = rom[base + 0xF00 + (cell >> 4)]
    else:
        if function != Sfu.SIGMOID or type(gelu_erf) is not bool:
            raise ValueError("GELU requires sigmoid sign folding and a boolean curve selector")
        # The extra 4K bank packs two half-resolution gate curves.
        rom = load_rom("e6_sfu_gelu.mem")
        base = int(gelu_erf) << 11
        fine = rom[base + (cell >> 1)]
        coarse = rom[base + 0x780 + (cell >> 5)]
    value = (coarse << 6) + fine

    # Positive softplus above the grid bypasses the exponent computation.
    if negative:
        accumulated = value << 5
    elif function is Sfu.SOFTPLUS:
        accumulated = position + value
    elif function is Sfu.DECAY:
        accumulated = 1 << 15
    else:
        accumulated = (1 << 15) - value
    if not accumulated:
        return 0, error

    leading = accumulated.bit_length() - 1
    field = leading + 31 - (20 if negative else 15)
    if above and not negative and function is Sfu.SOFTPLUS:
        field = exponent
    # The SFU alone rounds half up, carrying directly into the exponent.
    normalized = accumulated << (19 - leading)
    drop = 19 - output_fraction
    kept = (normalized >> drop) & ((1 << output_fraction) - 1)
    guard = (normalized >> (drop - 1)) & 1
    result = ((field << output_fraction) | kept) + guard
    return result & ((1 << (6 + output_fraction)) - 1), error


def sigmoid(word: int) -> int:
    return sfu_checked(word, Sfu.SIGMOID)[0]


def softplus(word: int) -> int:
    return sfu_checked(word, Sfu.SOFTPLUS)[0]


def decay(word: int) -> int:
    """The lane approximation of exp(min(x, 0))."""
    return sfu_checked(word, Sfu.DECAY)[0]
