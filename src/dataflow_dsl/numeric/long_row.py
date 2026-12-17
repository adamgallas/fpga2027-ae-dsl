"""Segmented RMS reference with continuous feedback across VEC boundaries."""
from dataclasses import dataclass

from ..ir.vpu import AccMode, Template
from ..quantization import QuantSpec
from .e6 import mul_checked, rr_checked, widen
from .e6.acc import Accumulator
from .vpu import Fault, Quantized, dynamic_quant, vec


@dataclass(frozen=True, slots=True)
class SegmentedNorm:
    quantized: Quantized
    total: int
    factor: int
    faults: Fault


def segmented_norm(row: tuple[int, ...], gamma: tuple[int, ...], *, width: int = 2048) -> SegmentedNorm:
    """Replay scratch after one global MEAN and RR, with no inter-segment bubbles.

    The first pass feeds the unrounded accumulator state across segment
    boundaries. The second recomputes gamma*x, draining AMAX after each
    chunk. This bounds the queue to 32 groups even for a 4096-word row.
    """
    n = len(row)
    if len(gamma) != n or not 64 <= n <= 8192 or n & (n - 1):
        raise ValueError("RMS needs matching power-of-two rows in [64, 8192]")
    if not 64 <= width <= 2048 or width % 64:
        raise ValueError("RMS segment must fit 1..32 whole groups")
    acc = Accumulator(AccMode.MEAN)
    faults = Fault.NONE
    for i, x in enumerate(row):
        term, error = mul_checked(x, x)
        if error:
            faults |= Fault.MUL
        acc.step(valid=True, data=term, last=i+1 == n)
    total = acc.finish()
    if acc.error:
        faults |= Fault.ACC
    factor, error = rr_checked(total, inverse_sqrt=True)
    if error:
        faults |= Fault.RR
    parts = []
    for i in range(0, n, width):
        coeff = tuple(map(widen, gamma[i:i+width]))
        product = vec(Template.MUL_C, row[i:i+width], c=coeff, amax=True)
        faults |= product.faults
        parts.append(dynamic_quant(product.data, QuantSpec().activation, amax=product.amax, factor=factor))
    return SegmentedNorm(Quantized.join(parts), total, factor, faults)
