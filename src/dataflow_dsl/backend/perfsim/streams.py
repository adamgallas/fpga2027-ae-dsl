"""Ordered, rate-carrying producer and consumer runs for the event graph."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .timeline import Clock, Interval, Overflow, Request


def divup(x: int, y: int) -> int:
    return (x + y - 1) // y


@dataclass(slots=True)
class Run:
    req: Request
    count: int
    start: int
    end: int
    ticks: int

    def offset(self, n: int) -> int:
        return self.ticks * n // self.count


class Stream:
    """Bind two ordered streams even when exposed at different command boundaries.

    Ingress and egress can be described by separate passes. Production is
    piecewise linear between events, e.g. one DOT K-round, one STATE slice.
    Return credits are reverse dependencies on consumption, never a guessed
    post-hoc penalty added to total elapsed time.
    """

    def __init__(self, clock: Clock, name: str, depth: int = 0):
        self.g = clock
        self.name = name
        self.depth = depth
        self.sent: list[Run] = []
        self.received: list[Run] = []

    def send(self, iv: Interval, n: int) -> None:
        self.sent.append(Run(iv.req, n, iv.start, iv.end, iv.active))

    def take(self, iv: Interval, n: int) -> None:
        self.received.append(Run(iv.req, n, iv.start, iv.end, iv.active))

    def bind(self, *, reserve: list[Run] | None = None) -> None:
        g = self.g
        count = 0
        j = offset = 0
        for out in self.received:
            left = out.count
            while left:
                if j == len(self.sent):
                    g.pending.append((out.req, f"waiting for {self.name} at offset {count}", out.start))
                    return
                inp = self.sent[j]
                size = min(left, inp.count - offset)
                done = out.count - left
                if done == 0:
                    g.after(out.start, inp.start, inp.offset(offset), self.name + ".empty")
                # The last datum also needs time to propagate through the remainder.
                if offset + size == inp.count:
                    g.after(out.end, inp.end, out.ticks - out.offset(done + size), self.name + ".underflow")
                else:
                    g.after(out.end, inp.start, inp.offset(offset + size), self.name + ".underflow")
                left -= size
                count += size
                offset += size
                if offset == inp.count:
                    j += 1
                    offset = 0
        if j < len(self.sent):
            extra = self.sent[j]
            g.pending.append((extra.req, f"{self.name} has no consumer for data at offset {count}", extra.end))
        if self.depth:
            self._credits(self.sent if reserve is None else reserve)

    def _credits(self, reservations: list[Run]) -> None:
        # Piece endpoints on the write side can't pass the oldest unreleased
        # item plus capacity. Both sides split long bursts before calling bind.
        head = j = 0
        for inp in reservations:
            head += inp.count
            while head > self.depth and j < len(self.received):
                consumer = self.received[j]
                release = head - self.depth
                if release > consumer.count:
                    j += 1
                    head -= consumer.count
                    continue
                if release == consumer.count:
                    self.g.after(inp.end, consumer.end, 1, self.name + ".full")
                else:
                    self.g.after(inp.end, consumer.start, consumer.offset(release) + 1, self.name + ".full")
                break

    def high_water(self, *, reserve: list[Run] | None = None) -> int:
        """Evaluate occupancy at all producer boundaries, after solving the graph."""
        t = self.g.time
        j = count = peak = 0
        for p in self.sent if reserve is None else reserve:
            count += p.count
            while j < len(self.received) and t[self.received[j].end] <= t[p.end]:
                count -= self.received[j].count
                j += 1
            taken = 0
            if j < len(self.received):
                c = self.received[j]
                if t[c.start] < t[p.end]:
                    taken = c.count * (t[p.end] - t[c.start]) // (t[c.end] - t[c.start])
            peak = max(peak, count - taken)
        return peak


@dataclass(slots=True)
class Work:
    """An accepted MMIO commit and service interval, including sticky operands."""
    req: Request
    arrival: int
    iv: Interval
    fields: int     # GEMM_KN, route, range, or lane mask
    addr: int = 0   # DMA address
    wait_on: Work | None = None
    progress: list[tuple[int, int, int | None]] = field(default_factory=list)
    remaining: int = 0

    @property
    def word(self) -> int:
        return self.req.value

    @property
    def base(self) -> int:
        return self.fields & 8191

    @property
    def length(self) -> int:
        return ((self.fields >> 13) & 8191) + 1

    @property
    def rows(self) -> int:
        return (self.fields >> 26) + 1

    def work(self, g: Clock, n: int) -> None:
        g.after(self.iv.end, self.iv.start, n)
        self.iv.active = n


@dataclass(slots=True)
class NarrowWrite:
    window: Work
    count: int
    start: int
    end: int
    granted: int
    header: int | None
    scale_granted: int | None

    def touches(self, lane: int) -> bool:
        if self.window.word & 7 == 2 and self.window.word & (2 << 17):
            return lane == self.window.rows-1
        return lane < self.window.rows


class Receiver:
    """One multicast ActBuf channel. Tickets retire after all participating lanes.

    A single PUSH may receive many streams, as for a split gate/up projection.
    A stream can also fill multiple PUSHes, e.g. a long KV row.
    """

    def __init__(self, g: Clock, name: str, windows: list[Work]):
        self.g = g
        self.name = name
        self.windows = deque(windows)
        self.writes: list[tuple[Work, int]] = []
        self.bursts: list[NarrowWrite] = []

    def send(self, req: Request, count: int, start: int, end: int, ticks: int,
             *, header: int | None = None) -> None:
        used = 0
        while used < count:
            if not self.windows:
                raise req.fail(f"{self.name} write has no PUSH window", error=Overflow)
            w = self.windows[0]
            n = min(count - used, w.remaining)
            first = start
            if w.remaining == w.length:
                first = self.g.from_point(req, self.name + " first word", start, used * ticks // count)
                self.g.after(w.iv.start, first)
                self.writes.append((w, header if header is not None and not used else first))
            used += n
            w.remaining -= n
            head = end if used == count else self.g.from_point(
                req, self.name + " prefix", start, used * ticks // count)
            # VW1 grants its pairs immediately. VW0 pairs and scales queue
            # separately. Waiting here affects retirement and CHASE only,
            # never the producer, whose outputs have no ready signal.
            granted = head if self.name == "VW1" else self.g.from_point(req, "VW0 pair", head)
            landed = None
            if header is not None:
                landed = self.g.from_point(req, "VW0 scale granted", header, 1)
                self.g.after(w.iv.end, landed)
            self.bursts.append(NarrowWrite(w, n, first, head, granted, header, landed))
            w.progress.append((w.length - w.remaining, granted, landed))
            self.g.after(w.iv.end, granted)
            if not w.remaining:
                self.windows.popleft()

    def validate(self) -> None:
        if self.windows:
            w = self.windows[0]
            self.g.pending.append((w.req, f"{self.name} PUSH short by {w.remaining} elements", w.iv.start))

    def check_window(self) -> None:
        t = self.g.time
        # actbuf.md §5: context pipes can hold additional commands
        # but only the oldest two VW0 and eight VW1 entries can receive.
        depth, release = (2, 12) if self.name == "VW0" else (8, 2)
        free = 0
        for j, (w, first) in enumerate(self.writes):
            if j >= depth:
                free = max(free, t[self.writes[j-depth][0].iv.end] + release)
            ready = max(free, t[w.arrival])
            if ready > t[first]:
                raise w.req.fail(f"{self.name} flow arrived before PUSH dispatch/window at {ready} "
                                 f"(producer #{self.g.requests[first].seq})", t[first], Overflow)
