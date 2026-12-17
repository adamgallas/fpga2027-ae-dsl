"""Byte-addressed copy-on-write DDR and the two RAM interfaces of a VPU lane."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
import struct

from ...kernels.actbuf import Context
from ...machine import CoreSkeleton
from ...numeric.e6 import sign_extend18
from .packets import Commit, Window

type Row = tuple[int, ...]
type Rows = tuple[Row, ...]


class Mismatch(AssertionError):
    """An exact output comparison failed, possibly at an unwritten address."""

    def __init__(self, address: int, actual: int, expected: int, writer: Commit | None) -> None:
        self.address, self.actual, self.expected, self.writer = address, actual, expected, writer
        source = str(writer) if writer else "no DDR write"
        super().__init__(f"DDR {address:#x}: expected {expected:02x}, got {actual:02x} ({source})")


@dataclass(slots=True)
class _Page:
    data: bytearray = field(default_factory=lambda: bytearray(4096))
    # Runs of equal provenance keep full state frames inexpensive, while
    # retaining individual byte strobes even inside one 32-bit K/V slot.
    boundaries: list[int] = field(default_factory=lambda: [0])
    writers: list[Commit | None] = field(default_factory=lambda: [None])
    valid: int = 0

    def mark(self, start: int, end: int, cmd: Commit) -> None:
        lo = bisect_left(self.boundaries, start)
        hi = bisect_right(self.boundaries, end)
        self.boundaries[lo:hi] = [start, end]
        self.writers[lo:hi] = [cmd, self.writers[hi - 1]]


class Memory:
    """Sparse little-endian DDR over a read-only image or a host read callback.

    A cold write does not require fetching a whole page from the input. This
    matters for large state areas which need not be present in the image.
    """
    def __init__(self, read: Callable[[int, int], bytes]) -> None:
        self.source = read
        self.pages: dict[int, _Page] = {}

    def _read(self, address: int, size: int) -> bytes:
        raw = self.source(address, size)
        if len(raw) != size:
            raise ValueError(f"short DDR read at {address:#x}, expected {size}, got {len(raw)}")
        return bytes(raw)

    def read(self, address: int, size: int) -> bytes:
        if size < 0 or address < 0 or address + size > 1 << 40:
            raise ValueError(f"DDR read outside 40-bit space at {address:#x}")
        end = address + size
        if not any(p in self.pages for p in range(address >> 12, (end + 4095) >> 12)):
            return self._read(address, size)
        parts = []
        while address < end:
            p, off = divmod(address, 4096)
            n = min(4096 - off, end - address)
            page = self.pages.get(p)
            if page is None:
                parts.append(self._read(address, n))
            else:
                valid = (page.valid >> off) & ((1 << n) - 1)
                data = page.data[off:off+n]
                holes = ((1 << n) - 1) ^ valid
                while holes:
                    start = (holes & -holes).bit_length() - 1
                    last = (holes ^ (holes + (1 << start))).bit_length() - 1
                    data[start:last] = self._read(address + start, last - start)
                    holes &= ~((1 << last) - 1)
                parts.append(bytes(data))
            address += n
        return b"".join(parts)

    def write(self, address: int, data: bytes, writer: Commit) -> None:
        if address < 0 or address + len(data) > 1 << 40:
            raise ValueError(f"DDR write outside 40-bit space at {address:#x}")
        i = 0
        while i < len(data):
            p, off = divmod(address + i, 4096)
            page = self.pages.get(p)
            if page is None:
                page = self.pages[p] = _Page()
            size = min(4096 - off, len(data) - i)
            page.data[off:off+size] = data[i:i+size]
            page.valid |= ((1 << size) - 1) << off
            page.mark(off, off+size, writer)
            i += size

    def writer(self, address: int) -> Commit | None:
        p, off = divmod(address, 4096)
        page = self.pages.get(p)
        return page.writers[bisect_right(page.boundaries, off) - 1] if page else None

    def compare(self, address: int, expected: bytes) -> None:
        actual = self.read(address, len(expected))
        if actual != expected:
            i = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
            raise Mismatch(address + i, actual[i], expected[i], self.writer(address + i))


def _words16(row: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(row)}H", *(x & 65535 for x in row))


def _interleave(win: Window) -> Iterator[tuple[int, int, int]]:
    """Yield (lane, row offset, size) in the order of LD/ST data words."""
    single = win.m == 1 or (win.ctx == Context.ST and win.mode & 2)
    if win.ctx == Context.ST and not single and win.mode & 1 and not win.blk:
        raise ValueError("multi-lane E8 store requires at least two words per lane block")
    block = win.n if win.scale or single else (8 << win.blk)
    lanes = range(win.m - 1, win.m) if win.ctx == Context.ST and win.mode & 2 else range(win.m)
    for start in range(0, win.n, block):
        for lane in lanes:
            yield lane, start, min(block, win.n - start)


def _ilv(base: int, i: int) -> int:
    return base + 8 * (i // 4) + i % 4


def _fetch(data: list[int], base: int, n: int) -> Row:
    row = data[base:base+n]
    if len(row) != n or -1 in row:
        i = row.index(-1) if -1 in row else len(row)
        raise ValueError(f"unwritten RAM at element {base + i}")
    return tuple(row)


def _column(data: list[int], base: int, n: int) -> Row:
    if base % 4:
        raise ValueError("ILV base not aligned")
    row = tuple(data[_ilv(base, i)] for i in range(n))
    if -1 in row:
        raise ValueError(f"unwritten ILV element {_ilv(base, row.index(-1))}")
    return row


@dataclass(frozen=True, slots=True)
class Offload:
    """Segments with byte enables, e.g. one K scale slot in a 16-byte beat."""
    size: int
    segments: tuple[tuple[int, bytes], ...]


@dataclass(frozen=True, slots=True)
class Operand:
    """ActBuf R144 data and either DOT scales or the second AXPY column."""
    window: Window
    rows: Rows
    second: Rows


class Buffers:
    """ACT scale addresses follow the candidate's per-lane data range."""
    def __init__(self, lanes: int, core: CoreSkeleton = CoreSkeleton()) -> None:
        self.capacity = core.act_elements
        self.act = [[-1] * (self.capacity + core.scale_elements) for _ in range(lanes)]
        self.meta = [-1] * 8192

    def _span(self, base: int, n: int, *, alignment: int = 1) -> None:
        if base % alignment or base + n > self.capacity:
            raise ValueError(f"invalid ActBuf span [{base},{base + n}) for alignment {alignment}")

    def meta_push(self, win: Window, data: bytes) -> None:
        unit = 2 if win.ctx else 8
        if win.base % unit or win.n % unit or len(data) != 2 * win.n:
            raise ValueError(f"unaligned META load ({unit} elements per beat)")
        self.meta[win.base:win.base+win.n] = struct.unpack(f"<{win.n}H", data)

    def meta_pop(self, win: Window) -> Rows:
        src = _fetch(self.meta, win.base, win.n)
        if win.segment and win.n % win.m:
            raise ValueError("unequal META segments")
        return tuple(src[lane::win.m] if win.segment else src for lane in range(win.m))

    def load(self, win: Window, data: bytes) -> None:
        self._span(win.base, win.n, alignment=512 if win.scale else 8)
        if win.n % 8 or win.scale > 1:
            raise ValueError("invalid ACT LD length or scale format")
        elements = tuple(map(sign_extend18, struct.unpack(f"<{len(data)//2}H", data)))
        at = 0
        for lane, start, n in _interleave(win):
            ram = self.act[lane]
            if win.scale:
                count = (win.n + 511) // 512 * 8
                scale = self.capacity + win.base // 64
                if scale + count > len(ram):
                    raise ValueError("padded LD exceeds ActBuf scale slots")
                # LD writes *all* slots, including the last word's padding.
                ram[scale:scale+count] = elements[at:at+count]
                at += count
            base = win.base + start
            ram[base:base+n] = elements[at:at+n]
            at += n
        if at != len(elements):
            raise ValueError("ACT LD transfer length mismatch")

    def push(self, win: Window, lane: int, row: Row, scales: Row) -> None:
        base = win.base
        ram = self.act[lane]
        if win.ctx == Context.VW0 and win.n % 2:
            raise ValueError("VW0 needs complete pairs")
        if win.scale > 1 or (win.scale and (base % 64 or win.ctx != Context.VW0)):
            raise ValueError("invalid VW scale address or mode")
        # VW1 zeroes the unused odd half of its final pair.
        if len(row) % 2:
            row += (0,)
        if win.mode & 1:
            self._span(base, _ilv(0, len(row) - 1) + 1, alignment=4)
            for i, x in enumerate(row):
                ram[_ilv(base, i)] = x
        else:
            self._span(base, len(row), alignment=2)
            ram[base:base+len(row)] = row
        if win.scale:
            start = self.capacity + base // 64
            ram[start:start+len(scales)] = scales

    def _lanes(self, win: Window) -> Iterable[list[int]]:
        return self.act[:win.m]

    def vr(self, win: Window) -> Rows:
        self._span(win.base, win.n)
        return tuple(_fetch(ram, win.base, win.n) for ram in self._lanes(win))

    def gemm(self, win: Window) -> Operand:
        if win.mode:
            if win.mode != 1 or win.scale or win.base % 8:
                raise ValueError("AXPY needs both interleaved columns at an aligned base")
            self._span(win.base + 4, _ilv(0, win.n - 1) + 1)
            return Operand(win, tuple(_column(ram, win.base, win.n) for ram in self._lanes(win)),
                           tuple(_column(ram, win.base + 4, win.n) for ram in self._lanes(win)))
        if win.scale != 1 or win.base % 64 or win.n % 64:
            raise ValueError("DOT requires full aligned QACT groups")
        scales = self.capacity + win.base // 64
        return Operand(win, self.vr(win), tuple(_fetch(ram, scales, win.n // 64) for ram in self._lanes(win)))

    def offload(self, win: Window) -> Offload:
        self._span(win.base, win.n, alignment=512 if win.scale else 8)
        scale = self.capacity + win.base // 64
        if win.scale == 3:
            ram = self.act[win.m - 1]
            pair = _fetch(ram, scale + win.mode, 1) + _fetch(ram, scale + win.mode + 4, 1)
            return Offload(16, (((win.blk & 3) * 4, _words16(pair)),))
        chunks = []
        for lane, start, n in _interleave(win):
            ram = self.act[lane]
            if win.scale:
                scales = _fetch(ram, scale, (n + 63) // 64)
                chunks.append(_words16(scales))
            if win.scale != 2:
                row = _fetch(ram, win.base + start, n)
                chunks.append(bytes(x & 255 for x in row) if win.mode & 1 else _words16(row))
        # Partial scale or data tails only enable the corresponding bytes.
        segments = []
        pos = 0
        for chunk in chunks:
            segments.append((pos, chunk))
            pos += (len(chunk) + 15) & -16
        return Offload(pos, tuple(segments))
