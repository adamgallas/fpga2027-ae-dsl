"""Integer model of the lane's dedicated Flash engine, from DOT scores to O and RR.

A score and each V amplitude are raw E6M9 words. V data are signed INT8.
The shared VEC/QUANT tail consumes the final E6M11 outputs and row factor.
The block interface exposes P for each replay and accepts external AXPY results.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

from ..quantization import QuantSpec
from .e6 import reciprocal, require_word, shift_rne
from .rom import load_rom
from .vpu.quant import Quantized

BLOCK_SIZE = 256
GROUP_SIZE = 64
NEG_INF = 0xFE00
# Integer log2(e)/sqrt(D) coefficients and their fractional widths.
_PROFILE = {128: (66856, 19), 256: (94548, 20), 512: (66856, 20)}


def _scale_entry(field: int, coefficient: int, fraction: int) -> int:
    """fa_qk_coord scale table rounds half up. The subsequent product uses RNE."""
    if field >= fraction + 22:
        return 0
    drop = 12 + fraction - max(1, field)
    if drop > 0:
        return (coefficient + (1 << (drop - 1))) >> drop
    return (coefficient << -drop) & 0x3FFFFFF


_SCALE = {
    d: tuple(_scale_entry(field, c, frac) for field in range(64))
    for d, (c, frac) in _PROFILE.items()
}


def _exp(word: int, head_dim: int) -> tuple[int, int]:
    """Scale the score to signed Q8.11 and look up the 17-bit Exp significand."""
    field = (word >> 9) & 63
    if field == 63:  # masked or invalid
        return 0, -128
    significand = (512 if field else 0) | (word & 511)
    magnitude = shift_rne(_SCALE[head_dim][field] * significand, 17)
    limit = (1 << 18) - 1
    magnitude = limit if field >= _PROFILE[head_dim][1] + 22 else min(magnitude, limit)
    coordinate = -magnitude if word & 0x8000 else magnitude
    # The low 16 bits of fa_qk_table's 17-bit Exp, in ROM address order.
    return (1 << 16) | load_rom("fa_exp2.mem")[coordinate & 2047], coordinate >> 11


def _block_sum(exps: tuple[tuple[int, int], ...], reference: int) -> int:
    """fa_sum retains five guard bits and discards them only after the block."""
    total = 0
    for mantissa, exponent in exps:
        distance = reference - exponent
        if 0 <= distance < 32:
            total += shift_rne(mantissa << 5, distance)
    return (total >> 5) & 0x1FFFFFF


@dataclass(frozen=True, slots=True)
class Group:
    """One replay of Exp with one V amplitude per key."""

    reference: int
    codes: tuple[int, ...]
    zero: bool


def _group(exps: tuple[tuple[int, int], ...], scales: Sequence[int]) -> Group:
    # k is selected from the full 27-bit products. Each weight then goes
    # through a distinct rounding to 16 significant bits before P quantization.
    reference: int | None = None
    packed: list[tuple[int, int]] = []
    for (mantissa, exponent), scale in zip(exps, scales, strict=True):
        field = (scale >> 9) & 63
        if not mantissa or field == 0:
            packed.append((0, 0))
            continue
        weight = mantissa * (512 | (scale & 511))
        unit = exponent + field - 48
        candidate = unit + (weight - 1).bit_length() - 25
        reference = candidate if reference is None else max(reference, candidate)
        high = weight >> 26
        sig = shift_rne(weight, 10 + high)
        if sig == 65536:
            sig >>= 1
            high += 1
        packed.append((unit + high, sig))

    k = reference or 0
    codes = tuple(
        min(0x1FFFF, shift_rne(sig, k - code - 2)) if 0 <= k - code < 19 else 0
        for code, sig in packed
    )
    return Group(k, codes, reference is None)


@dataclass(frozen=True, slots=True)
class QkBlock:
    head_dim: int
    reference: int
    has_value: bool
    exp: tuple[tuple[int, int], ...]
    block_sum: int
    groups: tuple[Group, ...]

    @property
    def p_stream(self) -> tuple[int, ...]:
        """VW1 output, group-major. Each group ends after len(exp) beats."""
        return tuple(p for g in self.groups for p in g.codes)


def _check_shape(scores: Sequence[int], head_dim: int, scales: Sequence[Sequence[int]],
                 visible: int | None) -> int:
    if head_dim not in _PROFILE:
        raise ValueError("FA requires head_dim 128, 256 or 512")
    if len(scores) == 0 or len(scales) != head_dim // GROUP_SIZE or any(len(g) != len(scores) for g in scales):
        raise ValueError("FA requires one V scale per token per group of 64 features")
    count = len(scores) if visible is None else visible
    if not 0 <= count <= len(scores):
        raise ValueError("visible count must be within the score stream")
    return count


def block_result(
    scores: Sequence[int], head_dim: int, v_scales: Sequence[Sequence[int]], *,
    visible: int | None = None,
) -> QkBlock:
    """Compute one block's shared sum, then replay Exp per group of 64 V features.

    The count masks a suffix. The mask word can also be supplied explicitly.
    Inputs that would set the lane error bit are rejected.
    """
    count = _check_shape(scores, head_dim, v_scales, visible)
    if len(scores) > BLOCK_SIZE:
        raise ValueError("FA block exceeds 256 scores")
    scores = tuple(require_word(word, 9) for word in scores)
    v_scales = tuple(tuple(require_word(scale, 9) for scale in group) for group in v_scales)
    for i, word in enumerate(scores):
        if i < count and (word >> 9) & 63 == 63 and word != NEG_INF:
            raise ValueError("invalid FA score exponent")
    for group in v_scales:
        for scale in group:
            if scale >= 0x7E00 and scale != 0x8000:
                raise ValueError("invalid FA V amplitude")
    exps = tuple(_exp(word if i < count else NEG_INF, head_dim) for i, word in enumerate(scores))
    # The ceiling in fa_qk_block_max is a signed eight-bit result.
    maximum = max(((e + int(m > 65536) + 128) & 255) - 128 for m, e in exps)
    has_value = maximum != -128
    reference = maximum if has_value else 0
    return QkBlock(head_dim, reference, has_value, exps, _block_sum(exps, reference),
                   tuple(_group(exps, scales) for scales in v_scales))


def axpy(block: QkBlock, values: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Two groups per pass. Return the lane's group-major, signed Z stream."""
    if len(values) != len(block.exp) or any(len(row) != block.head_dim for row in values):
        raise ValueError("V must have one complete vector per score")
    values = tuple(tuple(map(index, row)) for row in values)
    if any(not -128 <= x <= 127 for row in values for x in row):
        raise ValueError("V must be signed INT8")
    return tuple(
        sum(p * row[j] for p, row in zip(block.groups[j // GROUP_SIZE].codes, values, strict=True))
        for j in range(block.head_dim)
    )


def _jam(value: int, shift: int) -> int:
    """Right shift, OR-ing any lost bits into the bottom bit."""
    if shift <= 0:
        return value << -shift
    return (value >> shift) | int(bool(value & ((1 << shift) - 1)))


def fold(integer: int, unit: int, resident: int) -> int:
    """fa_pv_alu's fold of integer * 2**unit into an E6M11 resident.

    The converter's sticky bit participates in the 15-bit add/subtract as
    a value bit. Rounding the exact sum once would differ on cancellation.
    """
    resident = require_word(resident)
    integer, unit = index(integer), index(unit)
    if not -(1 << 30) <= integer < (1 << 30):
        raise OverflowError("AXPY result exceeds the signed 31-bit FA port")
    magnitude = abs(integer)
    top = magnitude.bit_length() - 1
    field = top + unit + 31
    if not magnitude or field <= 0:
        a_exp, a_ext = 0, 0
    elif field > 62:
        a_exp, a_ext = 62, 4095 << 3
    else:
        a_exp, a_ext = field, _jam(magnitude, top - 14)
    b_exp = (resident >> 11) & 63
    b_ext = ((2048 | (resident & 2047)) << 3) if b_exp else 0
    a_sign, b_sign = int(integer < 0), resident >> 17
    if (a_exp, a_ext) < (b_exp, b_ext):
        a_sign, b_sign = b_sign, a_sign
        a_exp, b_exp = b_exp, a_exp
        a_ext, b_ext = b_ext, a_ext
    aligned = _jam(b_ext, a_exp - b_exp)
    total = a_ext + (aligned if a_sign == b_sign else -aligned)
    if not total:
        return (a_sign & b_sign) << 17
    shift = total.bit_length() - 15
    field = a_exp + shift
    if field <= 0:
        return a_sign << 17
    sig = shift_rne(_jam(total, shift), 3)
    field += sig >> 12
    if field > 62:
        return (a_sign << 17) | (62 << 11) | 2047
    return (a_sign << 17) | (field << 11) | (sig & 2047)


def _rescale(word: int, shift: int) -> int:
    if not shift:
        return word
    return word - (shift << 11) if ((word >> 11) & 63) > shift else 0


@dataclass(frozen=True, slots=True)
class FlashState:
    outputs: tuple[int, ...]
    denominator: int = 0
    reference: int = 0
    has_value: bool = False

    @classmethod
    def zero(cls, head_dim: int) -> FlashState:
        if head_dim not in _PROFILE:
            raise ValueError("FA requires head_dim 128, 256 or 512")
        return cls((0,) * head_dim)

    def update(self, block: QkBlock, z: Sequence[int]) -> FlashState:
        """Commit a block once, with its own P references and Z coordinates."""
        if block.head_dim != len(self.outputs) or len(z) != block.head_dim:
            raise ValueError("QK, AXPY and the resident row must use the same head_dim")
        leads = block.has_value and (not self.has_value or block.reference >= self.reference)
        ref = block.reference if leads else self.reference
        shift = ref - self.reference if self.has_value else 0
        denominator = fold(block.block_sum, block.reference - ref - 16, _rescale(self.denominator, shift))
        outputs = tuple(
            fold(value, block.groups[j // GROUP_SIZE].reference - ref, _rescale(self.outputs[j], shift))
            for j, value in enumerate(z)
        )
        return FlashState(outputs, denominator, ref, self.has_value or block.has_value)

    @property
    def tail(self) -> int:
        """128 L in E6M11. The V cache publishes amplitudes rather than steps."""
        return min(self.denominator + (7 << 11), 0x1F7FF) if self.denominator else 0

    @property
    def row_factor(self) -> int:
        # A zero denominator bypasses RR in vpu_lane_scalar.
        return reciprocal(self.tail) if self.tail else 0


@dataclass(frozen=True, slots=True)
class FlashBlock:
    qk: QkBlock
    z: tuple[int, ...]
    state: FlashState


@dataclass(frozen=True, slots=True)
class FlashResult:
    blocks: tuple[FlashBlock, ...]

    @property
    def outputs(self) -> tuple[int, ...]:
        return self.blocks[-1].state.outputs

    @property
    def row_factor(self) -> int:
        return self.blocks[-1].state.row_factor


def flash_row(
    scores: Sequence[int], values: Sequence[Sequence[int]], v_scales: Sequence[Sequence[int]],
    *, visible: int | None = None, block_size: int = BLOCK_SIZE,
) -> FlashResult:
    """Execute QK → AXPY → PV over a logical row, including a short final block.

    D512 requires an RTL build with HEAD_DIM=512. Scores are E6M9 DOT
    results, values are token-major and scales group-major.
    Only real keys are included. The transport's unused odd-key slot is absent.
    """
    dim = len(v_scales) * GROUP_SIZE
    count = _check_shape(scores, dim, v_scales, visible)
    if len(values) != len(scores) or not 1 <= block_size <= BLOCK_SIZE:
        raise ValueError("expected a V vector per score and a block size in [1, 256]")
    state = FlashState.zero(dim)
    blocks = []
    for start in range(0, len(scores), block_size):
        end = min(start + block_size, len(scores))
        block = block_result(scores[start:end], dim, [group[start:end] for group in v_scales],
                             visible=max(0, min(end, count) - start))
        z = axpy(block, values[start:end])
        state = state.update(block, z)
        blocks.append(FlashBlock(block, z, state))
    return FlashResult(tuple(blocks))


def flash_from_quantized(
    scores: Sequence[int], values: Sequence[Quantized], *,
    visible: int | None = None, block_size: int = BLOCK_SIZE,
) -> FlashResult:
    """Replay token-major V tasks with their own AMP headers after QK DOT."""
    if not values or len(scores) != len(values):
        raise ValueError("expected one V task per score")
    dim = len(values[0].codes)
    for v in values:
        if v.rule != QuantSpec().value or len(v.codes) != dim:
            raise ValueError("FA needs matching INT8 AMP value rows")
    scales = tuple(zip(*(v.scales for v in values), strict=True))
    return flash_row(scores, [v.signed_codes() for v in values], scales,
                     visible=visible, block_size=block_size)
