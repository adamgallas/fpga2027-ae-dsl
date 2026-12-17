"""One ordered DMA read dispatcher and one ordered offload dispatcher."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from random import Random

from ...machine import DmaInterface
from .board import Board
from .streams import Run, Work, divup
from .timeline import Clock, DramTiming


@dataclass(frozen=True, slots=True)
class _Transfer:
    direction: str
    addr: int
    size: int
    # Number of bytes in a new burst, zero for a credit-limited continuation.
    burst: int
    ticks: int


class DramChannel:
    """Shared half-duplex bus. Grant ready segments, not DMA submission slots."""

    def __init__(self, cfg: DramTiming, mode: DmaInterface):
        self.cfg = cfg
        self.limit = min(cfg.burst_bytes, 1 << cfg.row_shift)
        if mode == DmaInterface.AXI:
            self.limit = min(self.limit, 4096)
        # A bank index can change at the least significant selected bit.
        self.stride = cfg.bank_mask & -cfg.bank_mask or self.limit
        self.runs: dict[int, _Transfer] = {}
        self.open: dict[int, int] = {}
        self.previous = ""
        self.free = 0

    def reset(self) -> None:
        # ActBuf arbitration may trigger another solve on the same graph.
        self.open.clear()
        self.previous = ""
        self.free = 0

    def segment(self, start: int, d: Work, offset: int, size: int, rate: int) -> tuple[int, int]:
        """Split for physical burst boundaries as well as sink credit quanta."""
        addr = d.addr + offset
        left = self.limit - addr % self.limit
        burst = min(left, d.word - offset) if not offset or left == self.limit else 0
        size = min(left, size)
        ticks = divup(size, rate)
        direction = d.iv.engine.removeprefix("DMA_")
        self.runs[start] = _Transfer(direction, addr, size, burst, ticks)
        return size, ticks

    def grant(self, g: Clock, start: int) -> None:
        cfg = self.cfg
        run = self.runs[start]
        direction = run.direction
        cause = "DRAM." + direction + "."
        g.wait(start, cause + "bus", self.free - g.time[start])
        if self.previous and self.previous != direction:
            gap = cfg.read_to_write_cycles if direction == "WR" else cfg.write_to_read_cycles
            g.dram[direction + ".turnaround"] += 1
            remaining = self.free + gap - g.time[start]
            if remaining > 0:
                g.dram[direction + ".turnaround_stalls"] += 1
                g.wait(start, cause + "turnaround", remaining)
        elif self.previous and run.burst:
            g.wait(start, cause + "gap", self.free + cfg.gap_cycles - g.time[start])
        if run.burst:
            g.dram[direction + ".bursts"] += 1
            if run.burst < self.limit:
                g.dram[direction + ".short"] += 1
                g.wait(start, cause + "short", cfg.short_cycles)
        self._banks(g, start, run)
        # Only data service owns the bus. A later credit return or delayed
        # consumer may extend the run's retirement without blocking its peer.
        self.free = g.time[start] + run.ticks
        self.previous = direction

    def _banks(self, g: Clock, start: int, run: _Transfer) -> None:
        # One naturally aligned burst never crosses a row boundary. Its
        # banks can open in parallel, so the last ready bank gates service.
        cfg = self.cfg
        row = run.addr >> cfg.row_shift
        first = run.addr - run.addr % self.stride
        length = run.burst or run.size
        banks = {a & cfg.bank_mask for a in range(first, run.addr + length, self.stride)}
        slowest = 0
        cause = ""
        for bank in sorted(banks):
            prev = self.open.get(bank)
            self.open[bank] = row
            if prev == row:
                # Only an intervening eviction costs another activation
                # when a credit-limited segment resumes the same burst.
                if not run.burst:
                    continue
                event, cost = "hit", cfg.hit_cycles
            elif prev is None:
                event, cost = "open", cfg.activate_cycles
            else:
                event, cost = "conflict", cfg.precharge_cycles + cfg.activate_cycles
            g.dram[run.direction + "." + event] += 1
            if cost > slowest:
                slowest, cause = cost, event
        g.wait(start, "DRAM." + run.direction + "." + cause, slowest)


class Dma:
    def __init__(self, board: Board):
        self.b = board
        self.t = board.timing
        self.rng = Random(self.t.seed)
        self.carry = 0
        if self.t.dram is not None:
            board.g.channel = DramChannel(self.t.dram, board.machine.platform.dma)

    def bus(self, n: int) -> int:
        """Native port service with / without stochastic backpressure."""
        p = self.t.stall_percent
        if not p:
            return n
        ticks, self.carry = divmod(n * 100 + self.carry, 100 - p)
        if self.t.seed is None:
            return ticks
        # Negative binomial: failures before n successful UI handshakes.
        if n > 32:
            jitter = (n * p * 100) ** .5 / (100 - p)
            return max(n, round(self.rng.gauss(ticks, jitter)))
        t = n
        for _ in range(n):
            while self.rng.randrange(100) < p:
                t += 1
        return t

    def _runs(self, d: Work, rate: int, label: str, quantum: int | None = None,
              *, bus: bool = False) -> Iterator[Run]:
        """Match the logical data flow to DDR bursts and sink credit quanta."""
        g = self.b.g
        channel = g.channel
        if channel is None and quantum is None:
            d.work(g, divup(d.word, rate))
            yield Run(d.req, d.word, d.iv.start, d.iv.end, d.iv.active)
            return
        start = d.iv.start
        offset = 0
        while offset < d.word:
            size = min(d.word - offset, quantum or d.word)
            if channel is not None:
                # A stalled consumer must not block the previous segment's
                # retirement, even with all modeled latencies set to zero.
                start = g.from_point(d.req, "DMA segment", start)
                size, ticks = channel.segment(start, d, offset, size, rate)
            else:
                ticks = divup(size, rate)
                if bus:
                    ticks = self.bus(ticks)
            end = g.from_point(d.req, label, start, ticks)
            yield Run(d.req, size, start, end, ticks)
            d.iv.active += ticks
            start = end
            offset += size
        g.after(d.iv.end, start)

    def read_wkv(self, d: Work) -> None:
        b, n = self.b, d.word
        kind = d.fields & 7
        pack = 1 << ((d.fields >> 3) & 7)
        if n % 128 or (kind == 1 and n // 128 % (pack + 1)):
            raise ValueError(f"malformed packed read at #{d.req.seq}")
        if n // 128 % (pack + 1) == 1 and kind == 2:
            raise ValueError(f"orphan K header at #{d.req.seq}")
        # Header beats occupy the read port but do not consume WKV credits.
        # Bound each run to a fraction of sink capacity to expose HOL stalls.
        capacity = min(128, max(1, b.core.wkv_beats // 2))
        width = max(1, capacity // pack) * pack if kind else capacity
        rate = min(128, b.machine.platform.read_bytes_per_cycle)
        quantum = 128 * (width + (width // pack if kind else 0))
        offset = previous = 0
        for run in self._runs(d, rate, "DMA WKV credits", quantum, bus=True):
            # A physical burst may end inside a 17-row pack or even in its
            # header. Count only completed data rows since the previous run.
            offset += run.count
            rows = offset // 128
            completed = rows - (divup(rows, pack + 1) if kind else 0)
            data, previous = completed - previous, completed
            if not data:
                continue
            run.count = data
            b.wkv.sent.append(run)
            if kind == 2:
                b.narrow.sent.append(Run(d.req, 2 * data, run.start, run.end, run.ticks))

    def state_transfer(self, d: Work, load: bool) -> None:
        b = self.b
        port = b.state if load else b.state_out
        la = b.machine.engines.la
        if not la.statebuf_bytes:
            raise ValueError("STATE requires a StateBuf")
        rate = min(32, b.machine.platform.read_bytes_per_cycle) if load else min(
            32 if la.mtp_double_rate else 16, b.machine.platform.write_bytes_per_cycle)
        # 104-word steps divide full and half 416-word stripes. Limit the
        # quantum when exploring smaller rings.
        quantum = min(832, max(8, la.statebuf_bytes // 4))
        runs = self._runs(d, rate, "STATE LD" if load else "STATE ST", quantum)
        (port.sent if load else port.received).extend(runs)

    def channels(self) -> None:
        b, g, p = self.b, self.b.g, self.b.machine.platform
        for w in b.q["DMA_RD"]:
            kind = w.fields & 7
            if kind <= 2:
                self.read_wkv(w)
            elif kind == 5:
                self.state_transfer(w, True)
            else:
                # ACT and META wide each have a 128-bit sink.
                runs = self._runs(w, min(16, p.read_bytes_per_cycle), "DMA LD")
                (b.act if kind == 3 else b.wide).sent.extend(runs)
        for w in b.q["DMA_WR"]:
            if w.fields & 1:
                self.state_transfer(w, False)
            else:
                b.st.received.extend(self._runs(w, min(16, p.write_bytes_per_cycle), "DMA ST"))
        for w in b.q["LD"]:
            n = w.length
            size = w.rows * (2*n + (16*divup(n, 512) if (w.word >> 15) & 3 == 1 else 0))
            w.work(g, divup(size, 16))
            b.act.take(w.iv, size)
        for w in b.q["WIDE"]:
            w.work(g, divup(w.length, 8))
            b.wide.take(w.iv, 2*w.length)
        for w in b.q["NARROW"]:
            w.work(g, divup(w.length, 2))
            b.narrow.take(w.iv, w.length)
        for w in b.q["ST"]:
            mode = (w.word >> 17) & 3
            scale = (w.word >> 15) & 3
            n = w.length
            rows = 1 if mode & 2 else w.rows
            if scale == 3:
                size, ticks = 16, 1
            else:
                scales = 16 * divup(n, 512) if scale else 0
                data = 0 if scale == 2 else n * (1 if mode & 1 else 2)
                size = rows * (scales + data)
                ticks = rows * (scales // 16 + (0 if scale == 2 else divup(n, 8)))
            w.work(g, ticks)
            b.st.send(w.iv, size)
        # ACT and wide META data drain only while their receiving context
        # is open. Otherwise the common ld_dispatch cannot skip the packet.
        for channel in (b.act, b.wide, b.narrow):
            j = sent = taken = 0
            for r in channel.sent:
                while j < len(channel.received) and taken <= sent:
                    dst = channel.received[j]
                    ctx = b.q[{b.act: "LD", b.wide: "WIDE", b.narrow: "NARROW"}[channel]][j]
                    g.after(r.start, ctx.arrival, 1, channel.name + ".HOL")
                    if ctx.wait_on is not None:
                        g.after(r.start, ctx.wait_on.iv.end, 1, channel.name + ".HOL")
                    taken += dst.count
                    j += 1
                sent += r.count
            channel.bind()
        b.st.bind()

    def bind_dispatch(self) -> None:
        """Native WKV consumes from the global read FIFO, AXI from wkvfifo.

        A native ACT, META or STATE row cannot pass an earlier WKV row
        waiting for GEMM. Contiguous WKV can still prefetch up to the
        global credits. Match by beat count across arbitrary DMA and
        K-round splits, including a stripe ending partway through a round.
        """
        if self.b.machine.platform.dma is DmaInterface.AXI:
            return
        g, port = self.b.g, self.b.wkv
        source = sink = pending = 0
        for packet in self.b.q["DMA_RD"]:
            if packet.fields & 7 <= 2:
                while source < len(port.sent) and port.sent[source].req is packet.req:
                    pending += port.sent[source].count
                    source += 1
                continue
            if not pending:
                continue
            while sink < len(port.received) and pending > port.received[sink].count:
                pending -= port.received[sink].count
                sink += 1
            if sink == len(port.received):
                # Stream.bind has already recorded the missing reader.
                return
            take = port.received[sink]
            if pending == take.count:
                g.after(packet.iv.start, take.end, 0, "DMA.WKV.HOL")
                sink += 1
                pending = 0
            else:
                g.after(packet.iv.start, take.start, take.offset(pending), "DMA.WKV.HOL")
