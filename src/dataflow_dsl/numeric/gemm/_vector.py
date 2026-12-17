"""Optional integer array implementation of the same K64 rounds as postscale.

Every operation is exact int32, including bit length and sticky alignment.
Only columns are independent. The feedback loop must remain in K order.
"""
from importlib import import_module
from typing import Any

np = import_module("numpy")

_LENGTH = np.array([i.bit_length() for i in range(65536)], dtype=np.int32)


def _jam(x: Any, shift: Any) -> Any:
    return (x >> shift) | ((x & ((1 << shift) - 1)) != 0)


def dot(codes: tuple[int, ...], scales: tuple[int, ...], weights: memoryview,
        headers: memoryview, n: int) -> tuple[int, ...]:
    rounds = len(scales)
    x = np.array(codes, dtype=np.int32).reshape(rounds, 64)
    w = np.frombuffer(weights, dtype=np.int8).reshape(n, rounds, 64)
    ws = np.frombuffer(headers, dtype="<u2").reshape(n, rounds).T
    xs = np.array(scales, dtype=np.int32)[:, None]
    ae = np.zeros(n, dtype=np.int32)
    af = np.zeros(n, dtype=np.int32)
    sign = np.zeros(n, dtype=np.int32)
    # A segment holds up to 32 K64 groups. Keep the full sticky feedback
    # between segments. Only the final round produces an E6M9 output.
    for start in range(0, rounds, 32):
        span = slice(start, start+32)
        ae, af, sign, exponent, norm = _segment(
            x[span], w[:, span], xs[span], ws[span].astype(np.int32), ae, af, sign,
        )
    zero = ae == 0
    magnitude = (exponent << 9) | ((norm >> 4) & 511)
    rounded = magnitude + (((norm & 8) != 0) & ((norm & 23) != 0))
    return tuple(np.where(zero, 0, (sign << 15) | np.minimum(0x7e00, rounded)).tolist())


def _segment(x: Any, w: Any, xs: Any, ws: Any, ae: Any, af: Any, sign: Any) -> tuple[Any, ...]:
    # A group sum is at most 64*16383*8, safely representable in 32 bits.
    fixed = np.einsum("rk,nrk->rn", x, w, dtype=np.int32, order="C")
    we, xe = (ws >> 9) & 63, (xs >> 9) & 63

    mag = fixed ^ (fixed >> 31)
    high = mag >> 16
    lead = np.where(high != 0, _LENGTH[high] + 15, _LENGTH[mag & 65535] - 1)
    sig = _jam(mag, np.maximum(lead - 9, 0)) << np.maximum(9 - lead, 0)
    first = sig * (512 | (xs & 511))
    carry = first >> 19
    second = _jam(first, 9 + carry) * (512 | (ws & 511))
    ts = _jam(second, 5 + (second >> 19))
    te = lead + xe + we + carry - 31 + (second >> 19)
    terms = np.where((we == 0) | (xe == 0) | (mag == 0), 0, (ts >> 1) | (ts & 1))
    for r in range(len(xs)):
        b = terms[r]
        a = np.where(ae == 0, 0, af << 1)
        wins = (ae == 0) | ((b != 0) & ((te[r] > ae) | ((te[r] == ae) & (ts[r] > (af << 2)))))
        small = np.where(wins, a, b)
        aligned = _jam(small, np.minimum(15, np.abs(te[r] - ae)))
        negative = fixed[r] < 0
        total = np.where(wins, b, a) + np.where(negative != sign, -aligned, aligned)
        shift = 14 - _LENGTH[total]
        exponent = np.where(wins, te[r], ae) + 1 - shift
        zero = (exponent <= 0) | (total == 0)
        sign = np.where(zero, 0, np.where(wins, negative, sign))
        norm = total << shift
        ae = np.where(zero, 0, np.minimum(63, exponent))
        af = ((norm >> 2) & 4094) | ((norm & 7) != 0)

    return ae, af, sign, exponent, norm
