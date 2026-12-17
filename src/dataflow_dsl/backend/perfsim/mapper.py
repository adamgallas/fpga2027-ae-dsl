"""MoE input FIFOs, incremental table publication and score remapping."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ...ir.cmd import Reg
from .board import Board
from .streams import Work, divup
from .timeline import Interval, Overflow, Request


@dataclass(slots=True)
class _Batch:
    op: Work
    expert: int
    offset: int
    published: int

    @property
    def n(self) -> int:
        return self.op.fields + 1


class Mapper:
    """One mapper serves all lanes. Capture routes and consumers at issue."""

    def __init__(self, b: Board):
        self.b = b
        self.g = b.g
        self.experts = 0
        self.routes: deque[tuple[Work, int]] = deque()
        self.scorers: deque[Work] = deque()
        self.inputs: list[tuple[Work, Interval, int]] = []
        self.previous: int | None = None
        self.consumed: list[int | None] = [None] * b.core.m
        self.cap = b.machine.engines.moe
        # Even a small logical expert set pays for every physical head.
        self.heads = 1 << (self.cap.max_experts - 1).bit_length()

    def build(self) -> None:
        # Partition MMIO and both VPU sequences by workload, in one pass.
        active: Request | None = None
        reads: list[tuple[Request, int]] = []
        for req, ready in self.b.moe:
            if req.read:
                if active is not None:
                    reads.append((req, ready))
            else:
                if active is not None:
                    self._workload(active, reads, req.seq)
                active, reads = req, []
        if active is not None:
            self._workload(active, reads, len(self.b.committed))
        if self.routes or self.scorers:
            op = self.scorers[0] if self.scorers else self.routes[0][0]
            self.g.pending.append((op.req, "MOE_CFG missing", op.iv.start))

    def _workload(self, start: Request, reads: list[tuple[Request, int]], end: int) -> None:
        g = self.g
        kickoff = self.b.committed[start.seq]
        g.after(kickoff, self.previous, 1, "MOE.busy")
        cursor = kickoff
        total = 0
        tokens = start.value & 1023
        if tokens > self.cap.max_tokens:
            raise ValueError("MOE token count exceeds mapper capacity")
        while self.routes and self.routes[0][0].req.seq < end:
            op, experts = self.routes.popleft()
            k = ((op.word >> 14) & 2047) + 1
            if k not in self.cap.supported_topk or experts > self.cap.max_experts:
                raise ValueError(f"unsupported top-{k} over {experts} experts")
            # IN_TAKE, IN_WAIT and IN_WRITE, in token-major order.
            rows = op.fields + 1
            total += rows
            take = g.span(op.req, "MOE.in", f"collect {rows}x{k}", 3*k*rows, cursor)
            g.after(take.start, op.iv.start, self.b.machine.vpu.decode(op.word).wb_cycles, "MOE.in.empty")
            self.inputs.append((op, take, k))
            cursor = take.end
        if total != tokens:
            g.pending.append((start, f"MoE mapping expected {tokens} tokens, got {total}", kickoff))
        table = {op.reg-Reg.TABLE: op.value for op, _ in reads if op.reg >= Reg.TABLE}
        batches: list[_Batch] = []
        pos = extra = 0
        last = -1
        while self.scorers and self.scorers[0].req.seq < end:
            w = self.scorers.popleft()
            n = w.fields + 1
            if pos in table:
                expert = table[pos] & 0xffff
                if table[pos] >> 16 != n or not last <= expert < self.heads:
                    raise ValueError(f"MoE header mismatch at table word {pos}")
            else:
                # A write-only replay has no runtime routing values.
                expert = min(self.heads-1, last + 1)
            # Three clocks per head, three per linked record, HDR for
            # each cut, plus TAIL for the last unpaired token ID.
            extra += 3*n + 1 + n % 2
            batches.append(_Batch(w, expert, pos, 3*(expert+1) + extra))
            pos += 1 + divup(n, 2)
            last = expert
        walk = g.span(start, "MOE", f"table {self.heads} heads", 3*self.heads + extra, cursor)
        self._publish(reads, batches, walk)
        self._remap(start, batches, walk.end)

    def _publish(self, reads: list[tuple[Request, int]], batches: list[_Batch], walk: Interval) -> None:
        # ST_HDR increments COUNT immediately. The firmware may already
        # fetch completed batches while the rest of the table is built.
        g = self.g
        available = [batch.published for batch in batches
                     for _ in range(1 + divup(batch.n, 2))]
        count = 0
        complete = False
        for access, ready in reads:
            if access.reg == Reg.MOE_STATUS and access.value & 1:
                complete = True
                g.after(ready, walk.end, 1, "MOE.ready")
            elif access.reg == Reg.MOE_COUNT:
                final = complete or (access.value and not self.cap.incremental_count)
                if not count <= access.value <= len(batches) or (final and access.value != len(batches)):
                    g.pending.append((access, f"MoE count {access.value}, {len(batches)} consumers", ready))
                    continue
                count = access.value
                if count:
                    if not self.cap.incremental_count:
                        g.after(ready, walk.end, 1, "MOE.count")
                    else:
                        g.after(ready, walk.start, batches[count-1].published + 1, "MOE.count")
            elif access.reg >= Reg.TABLE:
                offset = access.reg - Reg.TABLE
                if offset >= len(available):
                    g.pending.append((access, f"MoE table word {offset} missing", ready))
                else:
                    g.after(ready, walk.start, available[offset] + 1, "MOE.table")

    def _remap(self, start: Request, batches: list[_Batch], cursor: int) -> None:
        # The second pass can proceed while the CPU reads the table.
        # A prepared score slot cannot be overwritten before it fires.
        g = self.g
        last = -1
        for batch in batches:
            w, n, expert = batch.op, batch.n, batch.expert
            send = g.span(w.req, "MOE.remap", f"expert {expert} x{n}", 3*(expert-last+n), cursor)
            for lane in range(n):
                g.after(send.end, self.consumed[lane], 1 + 3*(n-lane-1), "MOE.score.full")
                self.consumed[lane] = w.iv.start
            g.after(w.iv.start, send.end, 1, "MOE.score")
            cursor = send.end
            last = expert
        self.previous = g.from_point(start, "MOE idle", cursor, 3*(self.heads-last-1))

    def check(self) -> None:
        # The eight score beats are a Flow into each 32-deep lane FIFO.
        # Model first and last beat at their actual one/three-clock rates.
        times = self.g.time
        peak = 0
        for lane in range(self.b.core.m):
            retire: deque[int] = deque()
            for op, take, k in self.inputs:
                if lane > op.fields:
                    continue
                enter = times[op.iv.start] + self.b.machine.vpu.decode(op.word).wb_cycles
                for j in range(k):
                    while retire and retire[0] < enter+j:
                        retire.popleft()
                    retire.append(times[take.start]+3*(k*lane+j))
                    peak = max(peak, len(retire))
                    if len(retire) > 32:
                        raise op.req.fail(f"MOE input overflow on lane {lane}", enter+j, Overflow)
        if self.inputs:
            self.g.peaks["MOE.in"] = peak
