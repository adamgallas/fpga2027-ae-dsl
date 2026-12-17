"""Bit-exact K64 DOT on W4/W8 projections and transposed I8 keys.

Only original input activations may use the full signed external QACT range.
Rows produced by the VPU carry their quantization rule and raw port slots.
Scale words are unsigned E6M9 encodings. Each output is the array's E6M9
word, still on the DOT side of the VPU entrance.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from operator import index, mul
import struct

from ...quantization import QuantSpec
from ..e6 import require_word
from ..vpu.quant import Quantized
from .postscale import Result, Term, accumulate, term

__all__ = ["Activation", "Result", "Term", "Weight", "accumulate", "qk", "term"]


def _groups(k: int) -> int:
    if type(k) is not int or k < 64 or k % 64:
        raise ValueError("DOT requires a positive multiple of 64 input elements")
    return k // 64


@dataclass(frozen=True, slots=True)
class Activation:
    """One external QACT row, with signed codes and group headers in K order."""
    codes: tuple[int, ...]
    scales: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.scales) != _groups(len(self.codes)):
            raise ValueError("expected one activation scale per K64")
        codes = tuple(map(index, self.codes))
        if any(abs(c) > 16383 for c in codes):
            raise ValueError("the packed INT4 DOT requires |activation| <= 16383")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "scales", tuple(require_word(v, 9) for v in self.scales))

    def packed(self) -> bytes:
        groups = len(self.scales)
        headers = struct.pack(f"<{groups}H", *self.scales)
        return headers.ljust((groups + 7) // 8 * 16, b"\0") + struct.pack(f"<{len(self.codes)}h", *self.codes)

    @classmethod
    def from_packed(cls, data: bytes, k: int) -> Activation:
        """Decode exactly one row. Ignore unused slots of the last scale word."""
        groups = _groups(k)
        offset = (groups + 7) // 8 * 16
        if len(data) != offset + k * 2:
            raise ValueError("incorrect QACT row size")
        return cls(struct.unpack_from(f"<{k}h", data, offset), struct.unpack_from(f"<{groups}H", data))


def _dot(codes: tuple[int, ...], scales: tuple[int, ...], column: Sequence[int],
         headers: Sequence[int]) -> int:
    state = Result(0, 0)
    for r, (ws, xs) in enumerate(zip(headers, scales, strict=True)):
        start = r * 64
        fixed = sum(map(mul, codes[start:start + 64], column[start:start + 64]))
        state = accumulate(term(fixed, ws, xs), state.accumulator)
    return state.word


def _packed_shape(k: int, n: int, pack: int) -> tuple[int, int]:
    groups = _groups(k)
    if type(n) is not int or n <= 0 or type(pack) is not int or pack not in (1, 2, 4, 8, 16):
        raise ValueError("expected positive N and 1/2/4/8/16 data beats per weight pack")
    width = (n + 3) // 4
    if groups * width % pack:
        raise ValueError("the weight beats must fill whole packs")
    return width, groups * width // pack * (pack + 1) * 128


# A byte holds two successive columns. Decode the selected nibble to signed
# INT8 in one table lookup. The two engines occupy separate 64-byte halves.
_NIBBLES = tuple(bytes((((i >> s) & 15) ^ 8) + 248 & 255 for i in range(256)) for s in (0, 4))
_MASK = int.from_bytes(b"\x0f" * 64, "little")


def _matrix(rows: Sequence[Sequence[int]], n: int, *, signed: bool, wide: bool = False) -> bytes:
    # NumPy inputs from image readers can be copied directly in column order.
    # Keep the standard-library path independent of the optional rv32 extra.
    lower, upper = ((-127, 127) if wide else (-8, 7)) if signed else (0, 65535)
    if type(rows).__module__.startswith("numpy"):
        np = import_module("numpy")

        arr = np.asarray(rows)
        if arr.shape != (len(rows), n) or arr.dtype.kind not in ("i", "u"):
            raise ValueError("expected a rectangular integer matrix")
        if int(arr.min()) < lower or int(arr.max()) > upper:
            raise ValueError(f"matrix element outside [{lower}, {upper}]")
        return arr.astype("i1" if signed else "<u2", copy=False).tobytes(order="F")
    data = bytearray()
    if any(len(row) != n for row in rows):
        raise ValueError("expected a rectangular matrix with N columns")
    for column in zip(*rows, strict=True):
        ints = tuple(map(index, column))
        if min(ints) < lower or max(ints) > upper:
            raise ValueError(f"matrix element outside [{lower}, {upper}]")
        data += struct.pack(f"<{len(rows)}{'b' if signed else 'H'}", *ints)
    return bytes(data)


class Weight:
    """A logical K×N signed INT4 or INT8 weight with K/64×N scale words.

    Store columns contiguously to let each tile (or projection) borrow just
    the columns it needs. No tiling or row padding changes the logical DOT.
    """
    __slots__ = ("_codes", "_scales", "_k", "_wide")

    def __init__(self, codes: Sequence[Sequence[int]], scales: Sequence[Sequence[int]], *,
                 wide: bool = False) -> None:
        k = len(codes)
        groups = _groups(k)
        n = len(codes[0])
        if not n or len(scales) != groups:
            raise ValueError("expected nonempty columns and one weight scale per K64 and column")
        self._k = k
        self._wide = wide
        self._codes = memoryview(_matrix(codes, n, signed=True, wide=wide))
        self._scales = memoryview(_matrix(scales, n, signed=False))
        if wide and any(v >= 63 << 9 for v, in struct.iter_unpack("<H", self._scales)):
            raise ValueError("expected nonnegative W8 scale magnitudes")

    @classmethod
    def _view(cls, k: int, codes: memoryview, scales: memoryview, wide: bool = False) -> Weight:
        obj = cls.__new__(cls)
        obj._k, obj._codes, obj._scales, obj._wide = k, codes, scales, wide
        return obj

    @property
    def k(self) -> int:
        return self._k

    @property
    def wide(self) -> bool:
        return self._wide

    @property
    def n(self) -> int:
        return len(self._codes) // self._k

    def columns(self, start: int, stop: int) -> Weight:
        if not 0 <= start < stop <= self.n:
            raise ValueError("column slice outside the weight")
        pitch = self.k // 64 * 2
        return self._view(self.k, self._codes[start*self.k:stop*self.k], self._scales[start*pitch:stop*pitch], self.wide)

    def pad_input_groups(self, group: int) -> Weight:
        """Insert a zero input head after each physical K group of the output projection."""
        groups = _groups(group)
        if self.k % group:
            raise ValueError("input heads must divide the projection K dimension")

        def padded(data: memoryview, width: int) -> memoryview:
            result = bytearray(2 * len(data))
            for i in range(0, len(data), width):
                result[2*i:2*i+width] = data[i:i+width]
            return memoryview(bytes(result))

        return self._view(self.k * 2, padded(self._codes, group), padded(self._scales, groups * 2), self.wide)

    @classmethod
    def concat(cls, weights: Sequence[Weight]) -> Weight:
        """Assemble a matrix from independently packed consecutive column tiles."""
        if not weights or any(w.k != weights[0].k or w.wide != weights[0].wide for w in weights):
            raise ValueError("concatenated weights must share the K dimension")
        return cls._view(weights[0].k, memoryview(b"".join(w._codes for w in weights)),
                         memoryview(b"".join(w._scales for w in weights)), weights[0].wide)

    def packed(self, pack: int = 16) -> bytes:
        """Encode WKV scale beat followed by pack data beats, zero-filling unused columns."""
        if self.wide:
            from .int8 import _offsets, packed_size
            data = bytearray(packed_size(self.k, self.n, pack))
            for col, group, scale, offset in _offsets(self.k, self.n, pack):
                i = col*self.k + group*64
                data[offset:offset+64] = self._codes[i:i+64]
                data[scale:scale+2] = self._scales[i//32:i//32+2]
            return bytes(data)
        width, size = _packed_shape(self.k, self.n, pack)
        pitch = self.k // 64 * 2
        result = bytearray(size)
        for j in range(self.k // 64 * width):
            r, col = divmod(j, width)
            block, beat = divmod(j, pack)
            base = block * (pack + 1) * 128
            for slot in range(0, 4, 2):
                c = 4 * col + slot
                if c >= self.n:
                    break
                packed = 0
                for i in range(c, min(c + 2, self.n)):
                    src = i * pitch + r * 2
                    target = base + beat * 8 + (i % 4) * 2
                    result[target:target+2] = self._scales[src:src+2]
                    offset = i * self.k + r * 64
                    nib = int.from_bytes(self._codes[offset:offset+64], "little") & _MASK
                    packed |= nib << ((i % 2) * 4)
                offset = base + (beat + 1) * 128 + slot * 32
                result[offset:offset+64] = packed.to_bytes(64, "little")
        return bytes(result)

    @classmethod
    def from_packed(cls, data: bytes, k: int, n: int, pack: int = 16, *, wide: bool = False) -> Weight:
        """Undo a DDR transfer, dropping N padding and unused scale slots."""
        if wide:
            from .int8 import _offsets, packed_size
            if len(data) != packed_size(k, n, pack):
                raise ValueError("incorrect W8 bytes")
            codes = bytearray(k*n)
            scales = bytearray(k*n//32)
            for col, group, scale, offset in _offsets(k, n, pack):
                i = col*k + group*64
                codes[i:i+64] = data[offset:offset+64]
                scales[i//32:i//32+2] = data[scale:scale+2]
                if struct.unpack_from("<H", data, scale)[0] >= 63 << 9:
                    raise ValueError("expected nonnegative W8 scale magnitudes")
            if 128 in codes:
                raise ValueError("weight exceeds the symmetric W8 code range")
            return cls._view(k, memoryview(bytes(codes)), memoryview(bytes(scales)), True)
        width, size = _packed_shape(k, n, pack)
        if len(data) != size:
            raise ValueError(f"expected {size} W4 bytes, got {len(data)}")
        data = bytes(data)
        pitch = k // 64 * 2
        codes = bytearray(k * n)
        scales = bytearray(pitch * n)
        for j in range(k // 64 * width):
            r, col = divmod(j, width)
            block, beat = divmod(j, pack)
            base = block * (pack + 1) * 128
            for slot in range(min(4, n - 4 * col)):
                i = 4 * col + slot
                src = base + beat * 8 + slot * 2
                target = i * pitch + r * 2
                scales[target:target+2] = data[src:src+2]
                offset = base + (beat + 1) * 128 + (slot // 2) * 64
                start = i * k + r * 64
                codes[start:start+64] = data[offset:offset+64].translate(_NIBBLES[slot % 2])
        return cls._view(k, memoryview(bytes(codes)), memoryview(bytes(scales)))

    def dot(self, x: Quantized | Activation) -> tuple[int, ...]:
        """Project one row, returning one raw E6M9 port word per column."""
        if isinstance(x, Quantized):
            if x.rule != QuantSpec().activation:
                raise ValueError("DOT requires an I14 STEP activation")
            values = x.signed_codes()
        else:
            values = x.codes
        if len(values) != self.k:
            raise ValueError("activation width differs from K")
        if self.n >= 64 and self.n * self.k >= 32768 and find_spec("numpy") is not None:
            from ._vector import dot

            return dot(values, x.scales, self._codes, self._scales, self.n)
        groups = self.k // 64
        cols = self._codes.cast("b")
        return tuple(_dot(values, x.scales, cols[i*self.k:(i+1)*self.k],
                          struct.unpack_from(f"<{groups}H", self._scales, i*groups*2))
                     for i in range(self.n))

    def dot_tiled(self, x: Quantized | Activation) -> tuple[int, ...]:
        """Bound DOT output frames while preserving the complete inner reduction."""
        if self.n <= 2048:
            return self.dot(x)
        return tuple(word for start in range(0, self.n, 2048)
                     for word in self.columns(start, min(start + 2048, self.n)).dot(x))

    def dot_signed(self, codes: Sequence[int], scales: Sequence[int]) -> tuple[int, ...]:
        return self.dot(Activation(tuple(codes), tuple(scales)))


def qk(query: Quantized, keys: Sequence[Quantized]) -> tuple[int, ...]:
    """I14 by I8 STEP, one score per key in logical token order."""
    if query.rule != QuantSpec().query:
        raise ValueError("QK DOT requires an I14 STEP query")
    if not keys:
        raise ValueError("QK DOT needs at least one key")
    x = query.signed_codes()
    _groups(len(x))
    scores = []
    for key in keys:
        if key.rule != QuantSpec().key or len(key.codes) != len(x):
            raise ValueError("QK DOT requires an I8 STEP key matching the query width")
        scores.append(_dot(x, query.scales, key.signed_codes(), key.scales))
    return tuple(scores)
