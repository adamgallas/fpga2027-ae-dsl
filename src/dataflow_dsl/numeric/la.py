"""Integer model of the lane-local LA service, including StateBuf frames.

K and Q arrive as raw F17 and F20 fixed-quant words. The row service applies
beta to the residual with a wide exponent. The readout taps the wide state
before the BFP16 writeback rounding, so replay needs both results of a step.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

from ..ir.vpu import FixedPoint
from .e6 import convert, mul_checked, require_word, shift_rne, shift_signed_rne
from .rom import load_rom
from .vpu.quant import Quantized

DIM = 128
STATE_WORDS = (DIM // 4) * (DIM + 2)
PAIR_WORDS = 4 * DIM + 4
_GUARD = 12
_ONE = 31 << 11


def _signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return ((value + sign) & (2 * sign - 1)) - sign


def _fixed(word: int) -> int:
    word = require_word(word)
    if word == 1 << 17:
        raise ValueError("LA expects symmetric signed 18-bit K and Q codes")
    return _signed(word, 18)


@dataclass(frozen=True, slots=True)
class Dyadic:
    """A signed mantissa times 2**unit. Intermediate exponents can exceed E6."""

    mantissa: int
    unit: int

    @classmethod
    def from_word(cls, word: int) -> Dyadic:
        word = require_word(word)
        exponent = (word >> 11) & 63
        if exponent == 63:
            raise ValueError("invalid LA E6M11 exponent")
        if not exponent:
            return cls(0, 0)
        m = 2048 | (word & 2047)
        return cls(-m if word >> 17 else m, exponent - 42)

    def rounded(self) -> Dyadic:
        """RNE to twelve significant bits without flushing the exponent."""
        if not self.mantissa:
            return Dyadic(0, 0)
        shift = abs(self.mantissa).bit_length() - 12
        m = shift_signed_rne(self.mantissa, shift)
        if abs(m) == 4096:
            m >>= 1
            shift += 1
        return Dyadic(m, self.unit + shift)

    def minus(self, other: Dyadic) -> Dyadic:
        unit = min(self.unit, other.unit)
        diff = (self.mantissa << (self.unit - unit)) - (other.mantissa << (other.unit - unit))
        return Dyadic(diff, unit).rounded()


@dataclass(frozen=True, slots=True)
class Head:
    n: int
    fraction: int
    reciprocal: int


def head_service(fraction: int, log2_decay: int) -> Head:
    """Split UQ0.30 a + log2(decay) and return the new E6M11 reciprocal R."""
    if not 0 <= fraction < 1 << 30:
        raise ValueError("head fraction must be UQ0.30")
    c = Dyadic.from_word(log2_decay)
    if c.mantissa > 0:
        raise ValueError("log2 decay must be nonpositive")
    decay = min(shift_rne(abs(c.mantissa), -c.unit - 30), 512 << 30)
    n, fraction = divmod(fraction - decay, 1 << 30)
    # UQ1.12 values unpacked from la_head_rom.sv in increasing address order.
    r = (30 << 11) | (load_rom("la_head.mem")[fraction >> 20] & 2047) if fraction else _ONE
    return Head(n, fraction, r)


@dataclass(frozen=True, slots=True)
class Row:
    exponent: int
    delta: int
    bias: int
    prediction: Dyadic
    residual: Dyadic
    update: Dyadic
    delta_saturated: bool
    exponent_clamped: bool
    delta_floor_active: bool


def _row(prediction: int, old_e: int, maximum: int, value: Dyadic, beta: Dyadic,
         key_max: int) -> Row:
    """Choose the next exponent from old and update bounds, then align delta."""
    p = Dyadic(prediction, old_e - 35).rounded()
    d = value.minus(p)
    u = Dyadic(d.mantissa * beta.mantissa, d.unit + beta.unit).rounded()
    # The old state may shift up by at most six places. Allow one carry
    # bit if both old and update terms have nonzero magnitude.
    bounds = []
    if maximum:
        bounds.append(maximum.bit_length() - 1 + old_e - 18)
    active = bool(u.mantissa and key_max)
    top = abs(u.mantissa).bit_length() - 1 + u.unit
    if active:
        bounds.append(top + key_max.bit_length() - 1 - 16)
    selected = old_e - 6
    if bounds:
        selected = max(selected, max(bounds) + int(len(bounds) == 2))

    # A tiny key can give a small bound while delta itself is large.
    floor_active = active and top - 5 > selected
    if floor_active:
        selected = top - 5
    next_e = min(127, max(-128, selected))
    delta = shift_signed_rne(u.mantissa, next_e - u.unit - _GUARD - 1) if active else 0
    limit = (1 << (_GUARD + 7)) - 1
    clipped = min(limit, max(-limit, delta))
    bias = min(_GUARD + 26, max(0, old_e - next_e + _GUARD + 20))
    return Row(next_e, clipped, bias, p, d, u, delta != clipped, next_e != selected, floor_active)


def _align(value: int, shift: int) -> int:
    # Old sign-magnitude alignment truncates toward zero, unlike the Y tap.
    if shift >= 0:
        return value << shift
    return -(abs(value) >> -shift) if value < 0 else value >> -shift


@dataclass(frozen=True, slots=True)
class HeadState:
    """A 128 x 128 sign-magnitude BFP16 head, signed row exponents and UQ0.30 a."""

    codes: tuple[tuple[int, ...], ...]
    exponents: tuple[int, ...]
    fraction: int

    def __post_init__(self) -> None:
        if len(self.codes) != DIM or any(len(row) != DIM for row in self.codes):
            raise ValueError("LA expects a 128 x 128 state")
        if any(not 0 <= x < 1 << 16 for row in self.codes for x in row):
            raise ValueError("invalid BFP16 state code")
        if len(self.exponents) != DIM or any(not -128 <= e <= 127 for e in self.exponents):
            raise ValueError("LA requires 128 signed byte exponents")
        if not 0 <= self.fraction < 1 << 30:
            raise ValueError("head fraction must be UQ0.30")

    @classmethod
    def zero(cls) -> HeadState:
        return cls(((0,) * DIM,) * DIM, (0,) * DIM, 0)

    def words(self) -> tuple[int, ...]:
        """Pack one 4160-word frame, four adjacent rows in each column word."""
        out: list[int] = []
        for i in range(0, DIM, 4):
            header = sum((self.exponents[i + r] & 255) << (8 * r) for r in range(4))
            out.extend((header | (self.fraction << 32), 0))
            for column in zip(*self.codes[i:i + 4], strict=True):
                out.append(sum(code << (16 * r) for r, code in enumerate(column)))
        return tuple(out)

    @classmethod
    def from_words(cls, words: Sequence[int]) -> HeadState:
        words = tuple(map(index, words))
        if len(words) != STATE_WORDS or any(not 0 <= x < 1 << 64 for x in words):
            raise ValueError("LA frame must contain 4160 unsigned 64-bit words")
        fraction = words[0] >> 32
        exponents = []
        rows = []
        for i in range(0, STATE_WORDS, DIM + 2):
            header = words[i]
            if header >> 32 != fraction or header >> 62 or words[i + 1]:
                raise ValueError("inconsistent head fraction or nonzero reserved field")
            for r in range(4):
                exponents.append(_signed(header >> (8 * r), 8))
                rows.append(tuple((x >> (16 * r)) & 65535 for x in words[i + 2:i + 2 + DIM]))
        return cls(tuple(rows), tuple(exponents), fraction)

    def step(self, key: Sequence[int], query: Sequence[int], values: Sequence[int],
             beta: int, log2_decay: int) -> HeadResult:
        """Consume one token, preserving this snapshot for independent replay."""
        if not len(key) == len(query) == len(values) == DIM:
            raise ValueError("LA expects 128 elements each of K, Q and V")
        k = tuple(map(_fixed, key))
        q = tuple(map(_fixed, query))
        key_max = max(map(abs, k))
        b = Dyadic.from_word(beta)
        if b.mantissa < 0 or (b.mantissa and beta > _ONE):
            raise ValueError("LA beta must lie in [0, 1]")
        head = head_service(self.fraction, log2_decay)

        codes = []
        outputs = []
        rows = []
        readout = []
        saturated = 0
        for old, e, value in zip(self.codes, self.exponents, values, strict=True):
            decoded = [(-(x & 32767) if x & 32768 else x) << 4 for x in old]
            # la_input exports the low 41 bits of the prediction DSP.
            prediction = _signed(sum(x * ki for x, ki in zip(decoded, k, strict=True)), 41)
            scaled, error = mul_checked(value, head.reciprocal)
            if error:
                raise ValueError("invalid LA E6M11 value")
            vprime = Dyadic.from_word(scaled)
            row = _row(prediction, e + head.n, max(map(abs, decoded)), vprime, b, key_max)
            rows.append(row)
            packed = []
            y = 0
            for x, ki, qi in zip(decoded, k, q, strict=True):
                wide = _align(x, row.bias - 20) + row.delta * ki
                # la_output taps [guard+19:guard-5] on the update DSP.
                y += _signed(wide >> (_GUARD - 5), 25) * qi
                magnitude = shift_rne(abs(wide), _GUARD + 4)
                saturated += int(magnitude > 32767)
                code = min(magnitude, 32767)
                packed.append(code | (32768 if code and wide < 0 else 0))
            codes.append(tuple(packed))
            # Only the low 45 bits feed la_convert_bytes. An unnormalized
            # K/Q packet can drive this tap beyond its signed range.
            y = _signed(y, 45)
            readout.append(y)
            outputs.append(convert(abs(y), row.exponent - 43, int(y < 0)))
        state = HeadState(tuple(codes), tuple(r.exponent for r in rows), head.fraction)
        return HeadResult(state, tuple(outputs), head, tuple(rows), tuple(readout), saturated)


@dataclass(frozen=True, slots=True)
class HeadResult:
    state: HeadState
    output: tuple[int, ...]
    head: Head
    rows: tuple[Row, ...]
    readout: tuple[int, ...]
    saturated: int


def pair_step(states: tuple[HeadState, HeadState], operands: Sequence[int]) -> tuple[HeadResult, HeadResult]:
    """Execute the 516-word VpuBuf packet K, Q, V0, beta0, c0, V1, beta1, c1."""
    if len(operands) != PAIR_WORDS or len(states) != 2:
        raise ValueError("LA needs a 516-word packet and two head states")
    key, query = operands[:DIM], operands[DIM:2 * DIM]

    def run(state: HeadState, start: int) -> HeadResult:
        end = start + DIM
        return state.step(key, query, operands[start:end], operands[end], operands[end + 1])

    return run(states[0], 2 * DIM), run(states[1], 3 * DIM + 2)


@dataclass(frozen=True, slots=True)
class HeadInputs:
    """One V head's post-SiLU values, beta and log2 decay, all E6M11."""
    values: tuple[int, ...]
    beta: int
    log2_decay: int

    def words(self) -> tuple[int, ...]:
        if len(self.values) != DIM:
            raise ValueError("a V head needs 128 values")
        return tuple(map(require_word, (*self.values, self.beta, self.log2_decay)))


def pair_packet(key: Quantized, query: Quantized, first: HeadInputs, second: HeadInputs) -> tuple[int, ...]:
    """Join the two fixed QUANT tasks and two V heads in LA consumption order."""
    if key.rule != FixedPoint(17) or query.rule != FixedPoint(20):
        raise ValueError("LA needs F17 K followed by F20 Q")
    if len(key.codes) != DIM or len(query.codes) != DIM:
        raise ValueError("LA needs 128 elements each of K and Q")
    return key.codes + query.codes + first.words() + second.words()
