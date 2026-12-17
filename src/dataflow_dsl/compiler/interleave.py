"""Single-read-port mixing and compression into bounded firmware loops."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import batched
from typing import TYPE_CHECKING

from ..backend.errors import LoweringError
from ..ir.cmd import Kind, Value, Word, minimum

if TYPE_CHECKING:
    from .micro import Streams


class Event(Enum):
    OPEN = auto()
    ADMISSION = auto()
    VISIBLE = auto()
    CORE_BARRIER = auto()
    ACT_READ = auto()
    END = auto()


@dataclass(frozen=True, slots=True)
class ReadStream:
    total_bytes: int
    atomic_unit: int
    sink_capacity: int
    drain_rate: int
    release: Event = Event.OPEN
    deadline: Event = Event.END
    startup_prefix: int = 0
    max_cmd_bytes: int = (1 << 24) - 1

    def __post_init__(self) -> None:
        if (min(self.atomic_unit, self.total_bytes, self.sink_capacity, self.drain_rate) <= 0
                or self.total_bytes % self.atomic_unit or self.max_cmd_bytes < self.atomic_unit
                or self.sink_capacity < self.atomic_unit or self.startup_prefix % self.atomic_unit
                or not 0 <= self.startup_prefix <= min(self.total_bytes, self.max_cmd_bytes)):
            raise LoweringError(f"invalid credit/atomicity for {self}")
        if self.release.value >= self.deadline.value:
            raise LoweringError("DMA release must precede its deadline")

    def slice_size(self, parts: int | None = None) -> int:
        """Largest uniform packet within half the ring, including indivisible rows."""
        size = min(self.max_cmd_bytes, max(self.sink_capacity // 2, self.atomic_unit))
        if parts is not None:
            if parts <= 0 or self.total_bytes % parts or (self.total_bytes // parts) % self.atomic_unit:
                raise LoweringError("slice count splits an atomic transfer")
            size = min(size, self.total_bytes // parts)
            if size * parts != self.total_bytes:
                raise LoweringError("insufficient sink credits for requested slice count")
        atom = self.atomic_unit
        for i in range(min(self.total_bytes, size) // atom, 0, -1):
            if not self.total_bytes % (i * atom):
                return i * atom
        raise LoweringError("no legal DMA slice")


@dataclass(frozen=True, slots=True)
class PacketLoop:
    """One startup, a repeated pair of transfers and a single-stream drain.

    Repetitions are per logical window, independent of the runtime base
    addresses. A cursor may pause at frame boundaries and resume at a new
    address, e.g. when the next projection uses a different weight tensor.
    """
    fast_prefix: int
    aux_prefix: int
    body: tuple[tuple[bool, int], ...]
    turns: int
    fast_tail: int
    aux_tail: int
    frame_bytes: int | None

    @property
    def burst(self) -> int:
        return next((length for aux, length in self.body if not aux), 0)

    @property
    def chunk(self) -> int:
        return next((length for aux, length in self.body if aux), 0)

    def issue(self, s: Streams, fast: Word, kind: Kind, auxiliary: Word,
              *, offset: Word | None = None) -> Value:
        """Issue one turn and return the actual fast length, clipping at a frame boundary."""
        if not self.body:
            raise LoweringError("cannot issue an empty DMA loop")
        amount: Value = self.burst
        if self.frame_bytes and self.frame_bytes % self.burst:
            if offset is None:
                raise LoweringError("a short DMA turn requires a frame offset")
            amount = s.let(minimum(self.frame_bytes - offset, self.burst))
        for aux, length in self.body:
            if aux:
                s.fetch(kind, auxiliary, length)
            else:
                s.fetch(Kind.WPACK, fast, amount, 4)
        return amount


@dataclass(frozen=True, slots=True)
class Mix:
    fast: ReadStream
    auxiliary: ReadStream
    chunk: int
    burst: int
    frame_bytes: int | None = None

    def _amount(self, offset: int, size: int) -> int:
        if self.frame_bytes:
            return min(size, self.frame_bytes - offset % self.frame_bytes)
        return size

    def packets(self) -> Iterator[tuple[bool, int, int]]:
        """(auxiliary, relative offset, length), finishing both streams exactly."""
        f, a = self.fast.startup_prefix, self.auxiliary.startup_prefix
        if f:
            yield False, 0, f
        if a:
            yield True, 0, a
        while a < self.auxiliary.total_bytes and f < self.fast.total_bytes:
            length = self._amount(f, self.burst)
            if f + length > self.fast.total_bytes:
                break
            # An admitted auxiliary stream has already received its primer.
            # Otherwise put its first transfer after visibility and before WPACK.
            if self.auxiliary.startup_prefix:
                yield False, f, length
                yield True, a, self.chunk
            else:
                yield True, a, self.chunk
                yield False, f, length
            a += self.chunk
            f += length
        while a < self.auxiliary.total_bytes:
            yield True, a, self.chunk
            a += self.chunk
        while f < self.fast.total_bytes:
            n = min(self.fast.max_cmd_bytes // self.fast.atomic_unit * self.fast.atomic_unit,
                    self.fast.total_bytes - f)
            n = self._amount(f, n)
            yield False, f, n
            f += n

    def loop(self, release: Event, deadline: Event) -> PacketLoop:
        """Factor the packet stream into constant firmware, checking both anchors."""
        if (release, deadline) != (self.auxiliary.release, self.auxiliary.deadline):
            raise LoweringError("DMA loop is outside its release/deadline window")
        packets = iter(self.packets())
        prefix = next(packets)[2] if self.fast.startup_prefix else 0
        primer = next(packets)[2] if self.auxiliary.startup_prefix else 0
        turns = mixed = 0
        body: tuple[tuple[bool, int], ...] = ()
        remainder = [0, 0]
        for pair in batched(packets, 2):
            if (not any(remainder) and len(pair) == 2 and pair[0][0] != pair[1][0]
                    and all(n == (self.chunk if aux else self._amount(off, self.burst))
                            for aux, off, n in pair)):
                part = tuple((aux, self.chunk if aux else self.burst) for aux, _, _ in pair)
                if body and part != body:
                    raise LoweringError("nonuniform DMA loop")
                body = part
                turns += 1
                mixed += sum(n for aux, _, n in pair if not aux)
            else:
                for aux, _, size in pair:
                    remainder[aux] += size
        if (prefix + mixed + remainder[0] != self.fast.total_bytes or
                primer + turns * self.chunk + remainder[1] != self.auxiliary.total_bytes):
            raise LoweringError("DMA loop does not cover both streams")
        return PacketLoop(prefix, primer, body, turns, remainder[0], remainder[1], self.frame_bytes)


def interleave(fast: ReadStream, aux: ReadStream, bandwidth: int, *,
               slices: int | None = None, packs: int | None = None,
               frame_bytes: int | None = None, prime: bool = False) -> Mix:
    if bandwidth <= 0:
        raise LoweringError("invalid DMA bandwidth")
    if fast.release.value > aux.release.value or fast.deadline.value < aux.deadline.value:
        raise LoweringError("auxiliary DMA window must lie inside fast window")
    chunk = aux.slice_size(slices)
    if prime:
        aux = replace(aux, startup_prefix=chunk)
    if aux.startup_prefix % chunk or aux.startup_prefix > aux.sink_capacity:
        raise LoweringError("invalid auxiliary DMA prefix")
    # Account for the auxiliary bytes transferred during their own drain.
    periods = (chunk * bandwidth + aux.drain_rate - 1) // aux.drain_rate
    unit = fast.atomic_unit
    needed = max(1, (periods - chunk + unit - 1) // unit)
    limit = min(fast.sink_capacity, fast.max_cmd_bytes) // unit
    if fast.drain_rate < bandwidth:
        # During a whole turn, both transfers share the bus while the
        # fast sink consumes data. A larger burst accumulates backpressure.
        limit = min(limit, chunk * fast.drain_rate // ((bandwidth - fast.drain_rate) * unit))
    take = min(needed, limit) if packs is None else packs
    if not 1 <= take <= limit:
        raise LoweringError("fast burst exceeds sink credit")
    # For a finite window, keep the auxiliary stream fed through the
    # remaining turns even when the fast producer offers only a short
    # safe prefix. Retain the sink-rate cap for long streams.
    if packs is None and (prime or frame_bytes is not None):
        turns = max(1, (aux.total_bytes - aux.startup_prefix) // chunk)
        available = fast.total_bytes - fast.startup_prefix
        take = min(take, max(1, available // (turns * unit)))
    if frame_bytes is not None:
        # Distribute the available auxiliary work across discontiguous
        # equal-size frames. A repeated pair may not cross a frame boundary.
        if frame_bytes <= 0 or frame_bytes % unit or fast.total_bytes % frame_bytes or fast.startup_prefix:
            raise LoweringError("invalid DMA frame")
        if packs is None:
            while frame_bytes % (take * unit):
                take -= 1
        else:
            # An explicit tuning width may leave a short, whole-pack tail.
            take = min(take, frame_bytes // unit)
    return Mix(fast, aux, chunk, take * unit, frame_bytes)


def safe_prefix(base: int, committed: int) -> int:
    if min(base, committed) < 0 or (base | committed) % 64:
        raise LoweringError("chasing requires whole scale groups")
    # A low-half scale lookup also observes its high-half partner.
    return max(0, committed - ((base + committed) & 64))
