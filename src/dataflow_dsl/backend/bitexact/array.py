"""The ordered WKV port and its GEMM consumers. No model dimensions or expert IDs."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import struct

from ...ir.cmd import Kind
from ...numeric import gemm
from ...numeric.gemm import int8
from ...numeric.vpu import Quantized
from ...quantization import QuantSpec
from .memory import Operand, Row, Rows
from .native import extension as _w4
from .packets import Commit, Multiply


def _dot(raw: bytes, op: Multiply, pack: int, a: Operand) -> Rows:
    if _w4 is not None:
        return _w4.dot(raw, op.n, pack, a.rows, a.second)
    w = gemm.Weight.from_packed(raw, op.k, op.n, pack)
    return tuple(w.dot_signed(tuple((c ^ 0x20000) - 0x20000 for c in x), s)
                 for x, s in zip(a.rows, a.second, strict=True))


@dataclass(slots=True)
class _Transfer:
    cmd: Commit
    kind: Kind
    pack: int
    data: bytes
    start: int = 0


def _kheaders(data: bytes, pack: int) -> bytes:
    """DMA extracts the V scale pair from every K data beat, even an odd tail."""
    out = bytearray()
    for start in range(0, len(data), 128 * (pack + 1)):
        count = min(pack, (len(data) - start) // 128 - 1)
        if count <= 0:
            raise ValueError("KPACK trailer without data")
        for i in range(start + 2, start + count * 8, 4):
            out.extend(data[i:i + 2])
    return bytes(out)


def _keys(data: bytes, m: Multiply, pack: int) -> tuple[Quantized, ...]:
    """Group-major KPACK vectors. Each WKV data beat is two K64 codes."""
    step: list[list[int]] = [[] for _ in range(m.n)]
    code: list[list[int]] = [[] for _ in range(m.n)]
    pos = 0
    for _ in range(m.k // 64):
        for token in range(0, m.n, 2 * pack):
            n = min(m.n - token, 2 * pack)
            for i in range(n):
                scale, = struct.unpack_from("<H", data, pos + 4 * i)
                step[token + i].append(scale)
                off = pos + 128 + i * 64
                code[token + i].extend(((x ^ 128) - 128) & 0x3ffff for x in data[off:off+64])
            pos += 128 * (1 + (n + 1) // 2)
    if pos != len(data):
        raise ValueError("KPACK length disagrees with GEMM shape")
    rule = QuantSpec().key
    return tuple(Quantized(tuple(c), tuple(s), rule) for c, s in zip(code, step, strict=True))


def _axpy(operand: Operand, data: bytes) -> Rows:
    """Consume both physical P columns, not the generated P tensors directly."""
    values = memoryview(data).cast("b")
    def compute(p: Row, q: Row) -> Row:
        return tuple(sum(map(int.__mul__, p if j < 64 else q, values[j::128])) for j in range(128))
    return tuple(compute(p, q) for p, q in zip(operand.rows, operand.second, strict=True))


class Array:
    def __init__(self) -> None:
        self.wkv: deque[_Transfer] = deque()
        self.commands: deque[Multiply] = deque()
        self.acts: deque[Operand] = deque()
        self.scores: deque[Rows] = deque()
        self.z: deque[Rows] = deque()
        self.narrow = bytearray()

    def receive(self, cmd: Commit, kind: Kind, pack: int, data: bytes) -> None:
        if len(data) % 128 or not 1 <= pack <= 16:
            raise ValueError("WKV requires whole 128-byte beats and <=16 beats per pack")
        if kind == Kind.WPACK and len(data) % ((pack + 1) * 128):
            raise ValueError("WPACK descriptor split the scale and data beats")
        if kind == Kind.KPACK:
            self.narrow.extend(_kheaders(data, pack))
        self.wkv.append(_Transfer(cmd, kind, pack, data))

    def _take(self, size: int, kind: Kind, pack: int) -> bytes | None:
        left = size
        for w in self.wkv:
            if (w.kind, w.pack) != (kind, pack):
                raise ValueError(f"expected {kind.name} pack{pack}, received {w.kind.name} pack{w.pack} at {w.cmd}")
            left -= len(w.data) - w.start
            if left <= 0:
                break
        if left > 0:
            return None
        parts = []
        while size:
            w = self.wkv[0]
            n = min(size, len(w.data) - w.start)
            parts.append(w.data[w.start:w.start+n])
            w.start += n
            size -= n
            if len(w.data) == w.start:
                self.wkv.popleft()
        return b"".join(parts)

    def progress(self) -> bool:
        if not (self.acts and self.commands and self.wkv):
            return False
        op, a = self.commands[0], self.acts[0]
        if (op.k, op.m, op.axpy) != (a.window.n, a.window.m, bool(a.window.mode)):
            raise ValueError(f"GEMM and ACT POP disagree, see {a.window.cmd}")
        pack = self.wkv[0].pack
        if op.axpy:
            raw = self._take(op.k * 128, Kind.RAW, 1)
            if raw is None:
                return False
            self.z.append(_axpy(a, raw))
        elif op.int8:
            if self.wkv[0].kind == Kind.WPACK:
                raw = self._take(int8.packed_size(op.k, op.n, pack), Kind.WPACK, pack)
                if raw is None:
                    return False
                columns = int8.unpack_columns(raw, op.k, op.n, pack)
            else:
                # KPACK can end on a partial pack in *each* K64 round.
                beats = (op.n + 1) // 2
                raw = self._take((op.k // 64) * (beats + (beats + pack - 1) // pack) * 128, Kind.KPACK, pack)
                if raw is None:
                    return False
                columns = _keys(raw, op, pack)
            rule = QuantSpec().query
            self.scores.append(tuple(gemm.qk(Quantized(x, s, rule), columns)
                                     for x, s in zip(a.rows, a.second, strict=True)))
        else:
            beats = op.k // 64 * ((op.n + 3) // 4)
            if beats % pack:
                raise ValueError("GEMM leaves an incomplete W4 pack")
            raw = self._take((beats + beats // pack) * 128, Kind.WPACK, pack)
            if raw is None:
                return False
            self.scores.append(_dot(raw, op, pack, a))
        self.commands.popleft()
        self.acts.popleft()
        return True
