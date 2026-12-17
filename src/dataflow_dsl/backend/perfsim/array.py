"""GEMM K-round credits, DOT egress and ActBuf read arbitration."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .board import Board
from .streams import Run, Work, divup
from .timeline import Interval, Overflow
from .write_port import arbitrate_w36


@dataclass(slots=True)
class Frame:
    op: Work
    width: int
    columns: int
    start: int
    end: int
    reader: Interval | None = None


class Array:
    def __init__(self, board: Board):
        self.b = board
        self.g = board.g
        self.dot: deque[Frame] = deque()
        self.pv: deque[Frame] = deque()
        self.frames: list[Frame] = []
        self.chases: list[tuple[Work, int, int]] = []

    def add(self, cmd: Work, pop: Work, prev: Work | None, last_axpy: int | None) -> None:
        g, b = self.g, self.b
        iv = cmd.iv
        rows = (cmd.word & 255) + 1
        k, n = cmd.fields & 65535, cmd.fields >> 16
        axpy = bool(cmd.word & 256)
        wide = bool(cmd.word & 512)
        if k != pop.length or rows != pop.rows or axpy != bool((pop.word >> 17) & 3):
            raise ValueError(f"GEMM #{cmd.req.seq} does not match ACT POP #{pop.req.seq}")
        if (not axpy and k % 64) or (axpy and not wide):
            raise ValueError(f"illegal K={k} or format in GEMM #{cmd.req.seq}")
        columns = b.core.n // (1 + wide)
        if not columns:
            raise ValueError("GEMM width cannot supply one result in this weight format")
        p = divup(n, columns)
        if p > 512:
            raise ValueError("GEMM P exceeds the nine-bit command field")
        g.after(iv.start, pop.iv.start, 6)
        if prev:
            gap = ((23 if axpy else 16) if prev.word & 256 else
                   (0 if prev.word & 1023 == cmd.word & 1023 else 8))
            g.after(iv.start, prev.iv.end, gap)
        if axpy:
            if pop.wait_on and (pop.word >> 3) & 3 == 1:
                self.chases.append((pop, -1, iv.start))
            iv.active = k
            g.after(iv.end, iv.start, k)
            if last_axpy is not None:
                g.after(iv.end, last_axpy, 152, "AXPY.collector")
            b.wkv.take(iv, k)
            g.after(pop.iv.end, iv.end)
            b.r144.append((iv.start, divup(k, 4)))
            first = g.from_point(cmd.req, "AXPY Z start", iv.end, 23)
            last = g.from_point(cmd.req, "AXPY Z end", first, n)
            self.pv.append(Frame(cmd, n, 1, first, last))
            return

        t = iv.start
        first = t
        for r in range(k // 64):
            if r:
                t = g.from_point(cmd.req, f"DOT K{r} ACT", t, max(0, 6 - p))
            if pop.wait_on and (pop.word >> 3) & 3 == 1:
                self.chases.append((pop, r, t))
            b.r144.append((t, 8))
            if r == 0 or not ((pop.base // 64 + r) & 1):
                b.r36.append((t, 1))
            t = g.from_point(cmd.req, f"DOT K{r} WKV", t, 8)
            first = t
            if r == k // 64 - 1:
                g.after(pop.iv.end, first)
            remaining = p
            while remaining:
                width = min(remaining, b.core.wkv_beats, 128)
                end = g.from_point(cmd.req, "WKV taken", t, width)
                b.wkv.received.append(Run(cmd.req, width, t, end, width))
                remaining -= width
                # A split K-round may wait for STATE or ACT between
                # chunks. The last WKV credit already consumed cannot
                # itself depend on the start of the following chunk.
                t = g.from_point(cmd.req, "next DOT stripe", end) if remaining else end
        iv.active = (k // 64 - 1) * (8 + max(p, 6)) + 8 + p
        g.after(iv.end, t)
        # Final K round only. The packed Flow writes the FIFO after the
        # 11-clock array and 15-clock post-scale path.
        a = g.from_point(cmd.req, "DOT first beat", first, 26)
        z = g.from_point(cmd.req, "DOT last beat", t, 26)
        frame = Frame(cmd, n, columns, a, z)
        self.dot.append(frame)
        self.frames.append(frame)

    def build(self) -> None:
        prev = None
        last_axpy = None
        for pop, cmd in zip(self.b.q["GEMM_POP"], self.b.q["GEMM"]):
            self.add(cmd, pop, prev, last_axpy)
            if cmd.word & 256:
                last_axpy = cmd.iv.end
            prev = cmd
        for port, other in (("GEMM_POP", "GEMM"), ("GEMM", "GEMM_POP")):
            if len(self.b.q[port]) > len(self.b.q[other]):
                first = self.b.q[port][len(self.b.q[other])]
                self.g.pending.append((first.req, f"{port} waiting for {other}", first.iv.start))
        self.b.wkv.bind()

    def bind_chases(self) -> None:
        for pop, r, target in self.chases:
            source = pop.wait_on
            assert source is not None
            if r < 0:
                # ILV AXPY chases the *second* P stream of each pass.
                self.g.after(target, source.iv.start, 4 + 6, "ACT.CHASE.P")
                self.g.after(pop.iv.end, source.iv.end, 1)
            elif source.word & 7 == 0:
                self.g.after(target, source.iv.end, 6, "ACT.DONE")
            else:
                group = pop.base // 64 + r
                # R144 needs this group's data. R36 fetches both scales
                # together, so also wait for the next header when present.
                upto = (group+1)*64 - source.base
                prefix = source.iv.end
                if 0 < upto <= source.length:
                    prefix = next((head for n, head, _ in source.progress if n >= upto), source.iv.end)
                    if not group % 2 and (group+1)*64 < pop.base + pop.length:
                        scale = next((hdr for n, _, hdr in source.progress if n > upto), None)
                        self.g.after(target, source.iv.end if scale is None else scale,
                                     7 if scale is None else 6, "ACT.CHASE.scale")
                self.g.after(target, prefix, 6, "ACT.CHASE")

    def read(self, op: Interval, n: int | None, rows: int, *, axpy: bool = False) -> int:
        fifo = self.pv if axpy else self.dot
        name = "AXPY" if axpy else "DOT"
        if not fifo:
            self.g.pending.append((op.req, f"{name} FIFO empty", op.start))
            return n or 1
        frame = fifo.popleft()
        if (n and n != frame.width) or rows != (frame.op.word & 255) + 1:
            raise ValueError(f"{name} frame #{frame.op.req.seq} width or active mask disagrees with "
                             f"consumer #{op.req.seq} ({n} x {rows})")
        self.g.after(op.start, frame.start, 2, name + ".empty")
        self.g.after(op.end, frame.end, 2, name + ".underflow")
        frame.reader = op
        return frame.width

    def arbitrate(self) -> None:
        """Grant R144 to GEMM over ST and R36 pair reads over VR."""
        g, t = self.g, self.g.time
        changed = arbitrate_w36(g, self.b.vw0.bursts, self.b.vw1.bursts)
        for engine, requests in (("ST", self.b.r144), ("VR", self.b.r36)):
            blocks = [(t[i]-5, t[i]-5+n) for i, n in requests]
            j = 0
            for op in self.b.q[engine]:
                start, end = t[op.iv.start], t[op.iv.end]
                if op.iv.active < 1:
                    continue
                while j < len(blocks) and blocks[j][1] <= start:
                    j += 1
                finish = start + op.iv.active
                k = j
                while k < len(blocks) and blocks[k][0] < finish:
                    begin, stop = blocks[k]
                    finish += stop - max(start, begin)
                    k += 1
                if finish > end:
                    changed = True
                    g.after(op.iv.end, op.iv.start, finish - start, "ACT." + engine + ".port")
        if changed:
            g.solve()

    def check(self) -> None:
        """No ready returned to DOT. Each packed beat retires on its last word."""
        t = self.g.time
        high = 0
        for lane in range(self.b.core.m):
            fifo: deque[Frame] = deque()
            count = 0
            for f in self.frames:
                if lane > f.op.word & 255:
                    continue
                fifo.append(f)
                count += divup(f.width, f.columns)
                now = t[f.end]
                taken = 0
                while fifo:
                    first = fifo[0]
                    reader = first.reader
                    if not reader or t[reader.start] >= now:
                        break
                    if t[reader.end] <= now:
                        count -= divup(first.width, first.columns)
                        fifo.popleft()
                    else:
                        words = (now - t[reader.start]) * first.width // (t[reader.end] - t[reader.start])
                        taken = words // first.columns
                        break
                high = max(high, count - taken)
                if high > self.b.core.dot_beats:
                    raise f.op.req.fail(f"DOT FIFO lane {lane}: {high} beats > {self.b.core.dot_beats}",
                                        now, Overflow)
        self.g.peaks["DOT"] = high
        if self.dot or self.pv:
            f = (self.dot or self.pv)[0]
            raise f.op.req.fail("missing " + ("DOT" if self.dot else "AXPY") + " consumer", t[f.end])
