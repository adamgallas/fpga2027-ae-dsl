"""INT8 WPACK projections. Pack boundaries may cross K64 rounds."""
from collections.abc import Iterator, Sequence
import struct

from ...quantization import QuantSpec
from ..vpu.quant import Quantized
from . import _groups


def packed_size(k: int, n: int, pack: int = 16) -> int:
    """Size in bytes, including one scale beat per complete weight pack."""
    rounds = _groups(k)
    if type(n) is not int or n <= 0 or type(pack) is not int or pack not in (1, 2, 4, 8, 16):
        raise ValueError("expected positive N and 1/2/4/8/16 data beats per INT8 WPACK")
    beats = rounds * ((n + 1) // 2)
    if beats % pack:
        raise ValueError("INT8 weight beats must fill whole WPACKs")
    return beats // pack * (pack + 1) * 128


def _offsets(k: int, n: int, pack: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield column, group, scale byte offset and code byte offset."""
    width = (n + 1) // 2
    for group in range(k // 64):
        for col in range(n):
            block, beat = divmod(group * width + col // 2, pack)
            base = block * (pack + 1) * 128
            engine = col % 2
            yield col, group, base + beat * 8 + engine * 4, base + (beat + 1) * 128 + engine * 64


def pack_columns(columns: Sequence[Quantized], pack: int = 16) -> bytes:
    """Place E6M9 steps in slots 0 and 2. Unused slots and odd tails are zero."""
    if not columns:
        raise ValueError("expected nonempty INT8 weight columns")
    k, n = len(columns[0].codes), len(columns)
    rule = QuantSpec().key
    if any(c.rule != rule or len(c.codes) != k for c in columns):
        raise ValueError("expected equal-width I8 STEP columns")
    data = bytearray(packed_size(k, n, pack))
    for col, group, scale, offset in _offsets(k, n, pack):
        row = columns[col]
        struct.pack_into("<H", data, scale, row.scales[group])
        start = group * 64
        data[offset:offset+64] = bytes(x & 255 for x in row.codes[start:start+64])
    return bytes(data)


def unpack_columns(data: bytes, k: int, n: int, pack: int = 16) -> tuple[Quantized, ...]:
    """Read only active weight slots. WPACK never supplies V amplitudes."""
    size = packed_size(k, n, pack)
    if len(data) != size:
        raise ValueError(f"expected {size} INT8 WPACK bytes, got {len(data)}")
    codes: list[list[int]] = [[] for _ in range(n)]
    steps: list[list[int]] = [[] for _ in range(n)]
    signed = memoryview(data).cast("b")
    for col, _, scale, offset in _offsets(k, n, pack):
        step, = struct.unpack_from("<H", data, scale)
        steps[col].append(step)
        codes[col].extend(x & 0x3ffff for x in signed[offset:offset+64])
    rule = QuantSpec().key
    return tuple(Quantized(tuple(c), tuple(s), rule) for c, s in zip(codes, steps, strict=True))
