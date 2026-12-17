"""Integer semantics for optional signed-ACC and GELU operations on the baseline VEC word."""
from collections import deque
from dataclasses import dataclass
import math
from collections.abc import Sequence

from ..ir.vpu import AccMode, C, Vec
from ..quantization import QuantSpec
from .e6 import add, decode, encode, mul, narrow, neg, sigmoid, widen
from .e6.acc import row_factor
from .gemm import Weight
from .vpu.quant import Quantized, dynamic_quant
from .e6 import Sfu, convert_checked, mul_checked, require_word, sfu_checked, shift_rne
from .vpu.maximum import group_amax
from .vpu.templates import Fault, Row, VecResult


def signed_sum_checked(words: Sequence[int], bubbles: Sequence[int] | None = None) -> tuple[int, bool]:
    """Guard width 6. Feedback affects the window decision three clocks later."""
    if not 1 <= len(words) <= 8192 or (bubbles is not None and len(bubbles) != len(words)):
        raise ValueError("signed accumulation requires 1..8192 beats and matching gaps")
    feedback: deque[tuple[int, int, int]] = deque()
    clock = partial = seen = 0
    anchor = visible = -16
    for i, word in enumerate(words):
        gap = 0 if bubbles is None else bubbles[i]
        if type(gap) is not int or gap < 0:
            raise ValueError("invalid input gap")
        clock += 1 + gap
        while feedback and feedback[0][0] <= clock:
            _, visible, seen = feedback.popleft()
        exponent = (require_word(word) >> 11) & 63
        if exponent == 63:
            raise ValueError("reserved signed accumulator input")
        old = anchor
        if i >= 3 and visible == old and not -(1 << 23) <= seen < 1 << 23:
            anchor += 1
        if exponent:
            anchor = max(anchor, (exponent - 31 + 3) // 4)
        # The 2-bit rebase count explicitly drops a previous window after
        # four steps. For smaller changes preserve arithmetic sign extension.
        partial = 0 if anchor - old >= 4 else partial >> (4 * (anchor - old))
        if exponent:
            aligned = shift_rne((2048 | (word & 2047)) << 11, 4 * anchor + 31 - exponent)
            partial += -aligned if word & (1 << 17) else aligned
        if not -(1 << 25) <= partial < 1 << 25:
            raise OverflowError("signed accumulator feedback overflow")
        feedback.append((clock + 3, anchor, partial))
    result, fault = convert_checked(abs(partial), 4 * anchor - 22, int(partial < 0))
    return (result if result & 0x1ffff else 0), fault


def extension(ins: Vec, p: Row, bubbles: Sequence[int] | None = None) -> VecResult:
    faults = Fault.NONE
    if not (ins.signed_sum or ins.gelu):
        raise ValueError("unbound VEC extension")
    if ins.gelu and bubbles is not None:
        raise ValueError("GELU has no accumulator")
    out = []
    for word in p:
        factor = 31 << 11
        if ins.gelu:
            factor, error = sfu_checked(word, Sfu.SIGMOID, gelu_erf=ins.c == C.EXTENSION)
            if error:
                faults |= Fault.SFU
        product, error = mul_checked(word, factor)
        if error:
            faults |= Fault.MUL
        out.append(product)
    data = tuple(out)
    if ins.signed_sum:
        total, error = signed_sum_checked(data, bubbles)
        if error:
            faults |= Fault.ACC
        # The signed result bypasses RR and writes the scalar register.
        return VecResult(data, data, total, total, faults=faults)
    return VecResult(data, amax=group_amax(data) if ins.amax else (), faults=faults)


@dataclass(frozen=True, slots=True)
class VisionWeights:
    """Packed-domain input: sqrt(H)*gamma, folded beta in bias_up, all metadata E6M9.

    The first projection has logical N columns. The second is quantized along
    the zero-padded K axis. Its extra codes multiply exact zeros.
    """
    gamma: Row
    up: Weight
    bias_up: Row
    down: Weight
    bias_down: Row

    def __post_init__(self) -> None:
        h, i = len(self.gamma), len(self.bias_up)
        if (len(self.bias_down) != h or self.up.k != h or self.up.n != i
                or self.down.k != (i+63)//64*64 or self.down.n != h):
            raise ValueError("inconsistent vision weights")
        for word in (*self.gamma, *self.bias_up, *self.bias_down):
            require_word(word, 9)

    def padded_up(self) -> Weight:
        pad = self.down.k - self.up.n
        if pad == 0:
            return self.up
        zeros = [(0,) * pad] * self.up.k
        return Weight.concat((self.up, Weight(zeros, zeros[:self.up.k // 64])))


def coefficients(h: int, extra_square: float) -> tuple[int, ...]:
    """Load a two-term reciprocal and optionally one epsilon correction in E6M9."""
    hi = encode(1/h, 9)
    lo = encode(1/h - decode(hi, 9), 9)
    adjust = encode(math.sqrt(extra_square), 9)
    return hi, lo, adjust


def polynomial() -> tuple[int, int]:
    return encode(0.044715, 9), encode(math.sqrt(8 / math.pi), 9)


def reference(
    row: Sequence[int], weights: VisionWeights, *, signed: bool, native: bool, erf: bool = False,
    eps: float | None = None,
) -> Row:
    """Equation-level raw-word reference, independent of VpuProgram, tiling and command execution."""
    h = len(row)
    if h != len(weights.gamma):
        raise ValueError("patch and gamma disagree")
    extra = 0.0 if eps is None else eps*h - 2.0**-20
    hi, lo, adjust = coefficients(h, extra)
    x = tuple(widen(v) for v in row)
    if signed:
        total, _ = signed_sum_checked(x)
    else:
        terms = x
        while len(terms) > 1:
            split = (len(terms) + 1) // 2
            pairs = tuple(add(a, b) for a, b in zip(terms[:len(terms)//2], terms[split:], strict=True))
            terms = pairs + terms[len(terms)//2:split]
        total, = terms
    mean = mul(total, add(widen(hi), widen(lo)))
    z = tuple(add(v, neg(mean)) for v in x)
    squared = z + ((widen(adjust),) if extra else ())
    scale = row_factor(tuple(mul(v, v) for v in squared), AccMode.SUM_EPS)
    q = QuantSpec().activation
    norm = dynamic_quant(tuple(mul(v, widen(g)) for v, g in zip(z, weights.gamma, strict=True)), q, factor=scale)
    c0, c1 = (widen(c) for c in polynomial())

    def gelu(v: int) -> int:
        if native:
            return mul(v, sfu_checked(v, Sfu.SIGMOID, gelu_erf=erf)[0])
        cubic = mul(mul(v, v), v)
        return mul(v, sigmoid(mul(add(v, mul(c0, cubic)), c1)))

    up = weights.up.dot(norm)
    y = [gelu(add(widen(a), widen(b))) for a, b in zip(up, weights.bias_up, strict=True)]
    y += [0] * (weights.down.k - len(y))
    groups = [dynamic_quant(y[j:j + 64], q) for j in range(0, len(y), 64)]
    mid = Quantized(tuple(v for g in groups for v in g.codes), tuple(g.scales[0] for g in groups), q)
    output = weights.down.dot(mid)
    return tuple(narrow(add(add(widen(a), widen(b)), r))
                 for a, b, r in zip(output, weights.bias_down, x, strict=True))
