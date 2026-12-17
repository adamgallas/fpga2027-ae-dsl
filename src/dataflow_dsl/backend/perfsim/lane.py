"""VPU issue, shared streams and the asynchronous Flash and recurrence domains."""
from __future__ import annotations

from collections import deque
from math import log

from ...ir.vpu import AccMode, C, Dst, MAX_TOPK, P, Q, QuantDst, Template
from ...machine import AccModeCap, instructions
from .array import Array
from .board import Board
from .mapper import Mapper
from .streams import Run, Work, divup
from .timeline import Interval, Overflow, Request


class _Input:
    """Ordered, finite-inbox reader of MetaBuf POPs or ActBuf VR commands."""

    def __init__(self, b: Board, name: str):
        self.b = b
        self.name = name
        self.words = deque(b.q[name])
        self.meta = name == "POP"
        self.consumer: int | None = None
        for w in self.words:
            if self.meta:
                w.remaining *= 1 + ((w.word >> 14) & 0xff)
                if (w.word >> 13) & 1:
                    if w.remaining % w.rows:
                        raise ValueError("partial META segment")
                    w.remaining //= w.rows

    def take(self, reader: Interval, n: int, rows: int) -> None:
        g = self.b.g
        left = n
        while left:
            if not self.words:
                g.pending.append((reader.req, f"{self.name} short by {left} words", reader.start))
                break
            w = self.words[0]
            if w.rows != rows:
                raise ValueError(f"{self.name} lane count on #{w.req.seq} disagrees with #{reader.req.seq}")
            size = min(w.remaining, left)
            rate = rows if self.meta and (w.word >> 13) & 1 else 1
            delay = 3 if self.meta else 4
            credit = self.b.timing.meta_inbox if self.meta else 2
            a = g.from_point(w.req, self.name + " delivery", w.iv.start)
            g.after(a, self.consumer)
            z = g.from_point(w.req, self.name + " drained", a, rate*size)
            g.after(reader.start, a, delay + rate - 1, self.name + ".empty")
            g.after(z, reader.start, max(0, size-credit), self.name + ".credit")
            g.after(reader.end, z, delay, self.name + ".underflow")
            g.after(w.iv.end, z)
            w.iv.active += size*rate
            w.remaining -= size
            left -= size
            self.consumer = z
            if not w.remaining:
                self.words.popleft()

    def close(self) -> None:
        if self.words:
            w = self.words[0]
            self.b.g.pending.append((w.req, f"{self.name} has {w.remaining} unconsumed inputs", w.iv.start))


class Lane:
    def __init__(self, b: Board, gemm: Array, *, preloaded: bool = False):
        self.preloaded = preloaded
        self.b = b
        self.g = b.g
        self.gemm = gemm
        self.meta = _Input(b, "POP")
        self.vr = _Input(b, "VR")
        self.wb: int | None = None
        self.last_wb = 0
        self.last_end: int | None = None
        self.last_input: int | None = None
        self.last_issue: int | None = None
        self.last_quant: int | None = None
        self.scalar: int | None = None
        self.last_max: int | None = None
        self.maxima: deque[int] = deque()
        self.max_check: list[tuple[int, int | None, Request]] = []
        self.dist = 0
        self.gather = 0
        self.mapper = Mapper(b)
        self.argmax: list[Work] = []
        self.cfg = deque(b.q["STATE_CFG"])
        self.available = 0
        self.loads = 0
        self.pair = 0
        self.scanned: int | None = None
        self.la_load: int | None = None
        # Multiple admitted pairs may precede their post stages. Keep
        # per-bank completions in FIFO order across the software pipeline.
        self.core: tuple[deque[int], deque[int]] = deque(), deque()
        self.qk: int | None = None
        self.den: int | None = None
        self.scale_end: int | None = None
        self.replay: int | None = None
        self.pv: int | None = None
        self.fa_out: int | None = None
        self.fa_consumed: int | None = None
        self.fa_pending = False
        self.core_clears: tuple[list[tuple[int, int]], list[tuple[int, int]]] = [], []

    def _publish(self, w: Work, n: int, start: int, end: int, ticks: int) -> None:
        if self.dist:
            self.dist -= 1
            if self.dist:
                return
            end = self.g.from_point(w.req, "ring DISTRIBUTE", end, 2 * (self.b.core.m - 1))
        if self.gather:
            n *= self.gather
            self.gather = 0
        if not self.preloaded:
            self.b.vw0.send(w.req, n, start, end, ticks)

    def vec(self, w: Work, n: int) -> None:
        g, iv = self.g, w.iv
        rows = w.fields + 1
        record, ins = self.b.machine.vpu.decode_vec(w.word)
        kind, p, q, c, dst = ins.template, ins.p, ins.q, ins.c, ins.dst
        iv.name = f"{record.name} {n}"
        g.after(iv.start, self.last_end, 2 + max(0, self.last_wb - record.wb_cycles))
        if ins.wait:
            g.after(iv.start, self.wb, 6, "VRF.wait_wb")
        if (kind.needs_p and p == P.DOT) or (kind.needs_c and c == C.META):
            self.last_input = iv.end
        if kind.needs_p and p == P.DOT and not self.preloaded:
            self.gemm.read(iv, n, rows)
        if (kind.needs_p and p == P.ACT) or (kind.needs_q and q in (Q.ACT, Q.ACT_E9)):
            if not self.preloaded:
                self.vr.take(iv, n, rows)
        if kind.needs_q and q == Q.FA:
            if self.fa_out is None:
                g.pending.append((w.req, "FA output missing", iv.start))
            g.after(iv.start, self.fa_out, 1, "FA.O")
            self.fa_consumed = iv.end
            self.fa_pending = False
            self.fa_out = None
        if kind.needs_c and not ins.signed_sum:
            if c == C.META and not self.preloaded:
                self.meta.take(iv, n, rows)
            elif c == C.MOE:
                self.mapper.scorers.append(w)
            elif c == C.SCALAR:
                if self.scalar is None:
                    g.pending.append((w.req, "scalar not produced", iv.start))
                g.after(iv.start, self.scalar, 1, "scalar.wait")
        w.work(g, n + (2 if kind == Template.ROPE else int(kind == Template.UG)))
        self.last_wb = record.wb_cycles
        self.wb = g.from_point(w.req, "VRF w0", iv.end, self.last_wb)
        if ins.release:
            self.scalar = None
        if dst == Dst.SCALAR:
            self.scalar = self.wb
        if record.acc_cycles is not None:
            eta = (record.acc_cycles + 6 + int(ins.mode != AccMode.SUM)
                   + 2*int(AccModeCap.SIGNED_SUM in self.b.machine.vpu.acc_modes))
            self.scalar = g.from_point(w.req, "ACC to RR", iv.end, eta)
        if dst == Dst.MOE:
            self.mapper.routes.append((w, self.mapper.experts))
        if dst in (Dst.ACT, Dst.VRF_ACT, Dst.ACT_E9):
            start = g.from_point(w.req, "VW0 data", iv.start, record.wb_cycles)
            self._publish(w, n, start, self.wb, iv.active)
        if dst == Dst.VRF_CONV and not self.preloaded:
            self.b.vw1.send(w.req, n, iv.start, iv.end, n)
        if ins.amax:
            output = n // 2 if kind == Template.UG else n
            for offset in range(0, output, 64):
                at = g.from_point(w.req, "MAX enqueue", iv.start,
                                  min(output, offset+64)*(n//output) + (record.max_cycles or 0))
                self.maxima.append(at)
                self.last_max = at

    def quant(self, w: Work, n: int) -> None:
        g, iv, v = self.g, w.iv, w.word
        dynamic = ((v >> 27) & 3) < 2
        factor = (v >> 26) & 1
        dest = (v >> 12) & 3
        groups = divup(n, 64) if dynamic else 0
        iv.name = f"QUANT {n}"
        g.after(iv.start, self.last_end, 18, "VPU.quiet")
        if factor:
            if self.scalar is None:
                g.pending.append((w.req, "QUANT scalar missing", iv.start))
            g.after(iv.start, self.scalar, 0, "scalar.wait")
        if v & (1 << 25):
            self.scalar = None
        if dest == QuantDst.LA:
            g.after(iv.start, self.scanned, 1, "LA.scan")
        prefix = factor + (4 if dynamic else 0) + 5
        width = prefix + n + max(0, groups-1)
        copies = self.gather or 1
        w.work(g, copies * width + 2 * (copies - 1))
        self.last_quant = self.wb = iv.end
        for j in range(groups):
            if not self.maxima:
                g.pending.append((w.req, "QUANT waiting for MAX", iv.start))
                break
            enqueue = self.maxima.popleft()
            take = g.from_point(w.req, "MAX dequeue", iv.start, j * 65)
            g.after(take, enqueue)
            g.after(iv.end, take, width - j*65)
            self.max_check.append((enqueue, take, g.requests[enqueue]))
        if dest == QuantDst.ACT and not self.preloaded:
            if self.gather or self.dist or not dynamic:
                self._publish(w, n, iv.start, iv.end, iv.active)
            else:
                # A single VW0 append can have a consumer chasing each
                # consecutive quantized group while the tail is still running.
                for j in range(groups):
                    size = min(n-64*j, 64)
                    header = g.from_point(w.req, "VW0 scale", iv.start, prefix-1+65*j)
                    a = g.from_point(w.req, "VW0 group", header, 1)
                    z = g.from_point(w.req, "codes committed", a, size)
                    self.b.vw0.send(w.req, size, a, z, size, header=header)

    def maximum(self, w: Work) -> None:
        v, iv = w.word, w.iv
        n = ((v >> 12) & 2047) + 1
        if (v >> 24) & 3 == 0 and not self.preloaded:
            self.gemm.read(iv, n, w.fields + 1)
        if (v >> 27) & 3 == 1:
            self.mapper.experts = n
            # Expected replacements among n random scores = k * (1+ln(n/k)).
            # The data-independent upper bound admits every incoming score.
            k = min(MAX_TOPK, n)
            ncmp = round(k * (1 + log(n/k)))
            w.work(self.g, (10*n if self.b.timing.topk_worst_case else 2*n + 5*ncmp) + k)
            iv.name = f"TOPK {n}"
            self.scalar = self.wb = iv.end
        else:
            w.work(self.g, n+1)
            iv.name = f"ARGMAX {n}"
            if v & (1 << 26):
                self.argmax.append(w)

    def flash(self, w: Work) -> None:
        g, iv, v = self.g, w.iv, w.word
        repeat = 1 if v & (1 << 27) else ((v >> 9) & 255) + 1
        dim = (256, 512, 128, 0)[(v >> 7) & 3]
        if not dim or not self.b.machine.engines.fa.enabled or dim > self.b.machine.engines.fa.max_dim:
            raise ValueError(f"FA D={dim} unavailable")
        rows = w.fields + 1
        iv.name = f"FA D{dim} x{repeat}"
        self.fa_pending = True
        w.work(g, 1)
        a = None
        for _ in range(repeat):
            qk = g.span(w.req, "FA.QK", "scores", ready=iv.end)
            g.after(qk.start, self.qk)
            g.after(qk.start, self.last_input)
            a = qk.start
            n = self.gemm.read(qk, None, rows)
            if n > 256:
                raise ValueError("FA block exceeds 256 tokens")
            qk.active = n
            g.after(qk.end, qk.start, n)
            self.qk = qk.end
            self._replay_groups(w.req, qk.end, n, rows, dim // 64)
            # The Exp slot is released on the final read. The packed
            # weight FIFO owns the remaining output delay independently.
            assert self.scale_end is not None
            g.queue("FA.store", 2, qk.start, self.scale_end)
            for i in range(dim // 128):
                pv = g.span(w.req, "FA.PV", f"fold {i}", 128, qk.end)
                g.after(pv.start, self.pv)
                self.gemm.read(pv, 128, rows, axpy=True)
                self.pv = pv.end
            if v & (1 << 28):
                # fa_pv's row_tail_trigger requires both updated L and O.
                self.den = self.scalar = g.from_point(w.req, "FA denominator", pv.end, 7)
                self.fa_out = g.from_point(w.req, "FA O", self.den, 2)
        assert a is not None
        g.queue("FA", self.b.core.fa_queue_depth, iv.start, a, "FA.full")

    def _replay_groups(self, req: Request, qk_end: int, n: int, rows: int, groups: int) -> None:
        """FA consumes V scales, waits for the group max, then streams P."""
        g = self.g
        # Measured at fa_qk pins. The first packed weight needs 11 clocks
        # from the first scale. The descriptor needs 8 after the final scale
        # interval. qk_end is one clock past the last accepted score.
        first_weight = 11
        startup = max(0, self.b.timing.fa_replay_latency - first_weight - 1)
        for i in range(groups):
            scale = g.span(req, "FA.Vscale", f"group {i}", n)
            g.after(scale.start, qk_end, startup)
            # fa_qk_store clears pop_busy on the last read. pop_start
            # consumes the next clock before another round can read.
            g.after(scale.start, self.scale_end, 1)
            if not self.preloaded:
                self.meta.take(scale, n, rows)
            self.scale_end = scale.end
            replay = g.span(req, "FA.P", f"replay {i}", n, self.replay)
            g.after(replay.start, scale.start, first_weight)
            g.after(replay.start, scale.end, 8)
            # BLOCK_SIZE=256 permits two reserved groups. A third must
            # wait for descriptor_pop even if all scales are ready.
            g.queue("FA.groups", 2, scale.start, replay.end)
            self.replay = replay.end
            self.b.vw1.send(req, n, replay.start, replay.end, n)

    def recurrence(self, w: Work) -> None:
        v, g, iv = w.word, self.g, w.iv
        if (v >> 27) & 3:
            iv.name = "LA_HEAD_PAIR"
            self.loads = 0
            self.pair = 2
            w.work(g, 1)
            return
        n = ((v >> 15) & 2047) + 1
        iv.name = f"LA_LOAD {n}"
        if v & (1 << 26):
            g.after(iv.start, self.wb, 5, "VRF.wait_wb")
        w.work(g, n)
        self.la_load = iv.end
        self.loads += n
        if self.loads == 130 and self.pair:
            self.frame(w, 2-self.pair)
            self.pair -= 1
            self.loads = 0

    def frame(self, w: Work, index: int) -> None:
        g, b = self.g, self.b
        if not self.cfg:
            g.pending.append((w.req, "LA waiting for GDN_STATE", w.iv.end))
            return
        conf = self.cfg[0]
        if not self.available:
            self.available = ((conf.word >> 8) & 255) + 1
        self.available -= 1
        rows = w.fields + 1
        engine = g.span(w.req, "LA", f"head {index}", 4160, w.iv.end)
        g.after(engine.start, conf.iv.start)
        g.after(engine.start, self.scanned)
        now = engine.start
        for _ in range(40):
            # State words are 64 bits, one per clock, for 32 groups of
            # 130 words. Width 104 words divides full and half DMA pieces.
            tail = g.from_point(w.req, "LA state scan", now, 104)
            b.state.received.append(Run(w.req, 832, now, tail, 104))
            delay = rows * b.timing.la_lane_delay + (b.core.m - rows)
            a = g.from_point(w.req, "state update", now, delay)
            z = g.from_point(w.req, "state update end", tail, delay)
            b.state_out.sent.append(Run(w.req, 832, a, z, 104))
            now = tail
        g.after(engine.end, now)
        self.scanned = engine.end
        done = g.from_point(w.req, "LA core done", engine.end, rows*b.timing.la_lane_delay + 9)
        self.core[index].append(done)
        if not self.available:
            g.after(conf.iv.end, engine.end)
            self.cfg.popleft()

    def barrier(self, w: Work) -> None:
        iv = w.iv
        iv.name = f"BARRIER {w.word & 1023:#x}"
        w.work(self.g, 1)
        c0, c1 = (bank[0] if bank else None for bank in self.core)
        events = (self.wb, self.last_quant, self.scalar, self.den, self.fa_consumed, self.fa_consumed,
                  self.la_load, c0, c1, self.scanned)
        if w.word & 32 and self.fa_pending:
            self.g.pending.append((w.req, "FA_IDLE waits for O consumption", iv.start))
        for bit, producer in enumerate(events):
            if w.word & (1 << bit):
                if producer is None and bit in (2, 3, 4, 7, 8):
                    self.g.pending.append((w.req, f"missing barrier event {bit}", iv.start))
                self.g.after(iv.start, producer, 1, "VPU.barrier." + str(bit))
                if bit == 3:
                    self.den = None
                if bit == 4:
                    self.fa_consumed = None
                if bit in (7, 8) and producer is not None:
                    self.core[bit-7].popleft()
                    self.core_clears[bit-7].append((producer, iv.start))

    def build(self) -> None:
        for w in self.b.vpu:
            iv, v = w.iv, w.word
            cls = instructions.command_class(self.b.machine.vpu, w.req.reg, v)
            # FA instructions split into a separate four-entry command
            # queue as soon as the preceding instruction leaves IQ. In
            # particular QK can run while the previous QUANT is in flight.
            self.g.after(iv.start, self.last_issue, 1)
            self.last_issue = iv.start
            if cls == 3:
                self.flash(w)
                continue
            self.g.after(iv.start, self.last_end, 1)
            n = ((v >> 14) & 2047) + 1
            if cls == 0:
                self.vec(w, n)
            elif cls == 1:
                self.quant(w, n)
            elif cls == 2:
                self.maximum(w)
            elif cls == 4:
                self.recurrence(w)
            elif cls == 5:
                self.barrier(w)
            elif cls == 6:
                m = 1 + ((v >> 25) & 3)
                if (v >> 27) & 3 == 1:
                    self.dist = m
                    iv.name = "DIST"
                else:
                    self.gather = m
                    iv.name = "GATHER"
                w.work(self.g, 1)
            else:
                raise ValueError(f"unrecognized lane instruction {v:#x}")
            self.last_end = iv.end
            if cls:
                self.last_wb = 0
        for req, cpu in self.b.arg_waits:
            match = next((w for w in reversed(self.argmax) if w.req.seq < req.seq), None)
            if match:
                self.g.after(cpu, match.iv.end, 2, "ARGMAX.wait")
        if self.b.vpu:
            final = self.b.vpu[-1]
            if self.fa_pending:
                self.g.pending.append((final.req, "undrained FA output", final.iv.end))
            if self.pair:
                self.g.pending.append((final.req, "incomplete LA head pair", final.iv.end))
        if self.cfg:
            w = self.cfg[0]
            self.g.pending.append((w.req, "unconsumed GDN_STATE", w.iv.start))
        if not self.preloaded:
            self.mapper.build()
        self.meta.close()
        self.vr.close()
        self.b.vw0.validate()
        self.b.vw1.validate()
        self.b.state.bind()
        # The state scan reserves output slots before consuming input.
        # A late STATE store blocks the scan itself, never a VPU write.
        self.b.state_out.bind(reserve=self.b.state.received)

    def check(self) -> None:
        g = self.g
        self.mapper.check()
        self.b.vw0.check_window()
        self.b.vw1.check_window()
        # CORE_DONE is a sticky bit. Two reservations may be live but
        # the first pulse must be consumed before the following pulse.
        for bank, clears in enumerate(self.core_clears):
            for (_, clear), (done, _) in zip(clears, clears[1:]):
                if g.time[done] < g.time[clear]:
                    raise g.requests[done].fail(f"unconsumed LA_CORE{bank}_DONE", g.time[done], Overflow)
        changes = [(g.time[p], +1, req) for p, _, req in self.max_check]
        changes += [(g.time[q], -1, req) for _, q, req in self.max_check if q is not None]
        changes += [(g.time[p], +1, g.requests[p]) for p in self.maxima]
        count = peak = 0
        for t, delta, req in sorted(changes, key=lambda x: (x[0], x[1])):
            count += delta
            peak = max(count, peak)
            if count > self.b.core.max_queue_depth:
                raise req.fail(f"MAX queue exceeds {self.b.core.max_queue_depth}", t, Overflow)
        g.peaks["MAX"] = peak
