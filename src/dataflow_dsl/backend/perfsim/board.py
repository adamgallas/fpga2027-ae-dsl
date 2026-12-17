"""MMIO snapshots, blocking writes, physical ingress queues and wrapping tickets."""
from __future__ import annotations

from collections import defaultdict

from ...ir.cmd import Reg
from ...machine import MachineInstance, instructions
from .streams import Receiver, Stream, Work
from .timeline import Clock, Interval, Request, Timing

ACT = ("LD", "VW0", "VW1", "GEMM_POP", "ST", "VR")
META = ("WIDE", "NARROW", "POP")
READS = ("WKV", "WPACK", "KPACK", "ACT", "META", "STATE")


class Board:
    def __init__(self, machine: MachineInstance, timing: Timing):
        self.g = Clock()
        self.machine = machine
        self.timing = timing
        self.core = machine.core
        self.wkv = Stream(self.g, "WKV", self.core.wkv_beats)
        state = machine.engines.la.statebuf_bytes
        self.state = Stream(self.g, "StateBuf", state)
        self.state_out = Stream(self.g, "StateBuf.ST", state)
        self.act = Stream(self.g, "ACT.LD")
        self.wide = Stream(self.g, "META.WIDE")
        self.narrow = Stream(self.g, "META.NARROW")
        self.st = Stream(self.g, "ACT.ST")
        self.q: dict[str, list[Work]] = defaultdict(list)
        self.vpu: list[Work] = []
        self.vw0: Receiver
        self.vw1: Receiver
        self.arg_waits: list[tuple[Request, int]] = []
        self.moe: list[tuple[Request, int]] = []
        self.committed: dict[int, int] = {}
        self.r144: list[tuple[int, int]] = []
        self.r36: list[tuple[int, int]] = []
        self.reg: dict[int, int] = defaultdict(int)
        self.retired: dict[str, int] = defaultdict(int)
        self.waits: list[tuple[Work, int, str, int, int]] = []
        self.last_cpu: int | None = None

    def accept(self, ops: list[Request]) -> None:
        g, timing, reg = self.g, self.timing, self.reg
        for op in ops:
            r, v = op.reg, op.value
            cycles = op.clocks or (timing.read_cycles if op.read else timing.mmio_cycles)
            iv = g.span(op, "CPU", f"{'read' if op.read else 'write'} {r:#x}", cycles, self.last_cpu)
            self.last_cpu = iv.end
            self.committed[op.seq] = iv.end
            if op.read:
                if r == Reg.ARGMAX and v & 0xf0000:
                    self.arg_waits.append((op, iv.end))
                elif r in (Reg.MOE_STATUS, Reg.MOE_COUNT) or r >= Reg.TABLE:
                    self.moe.append((op, iv.end))
                continue
            reg[r] = v
            if r in (Reg.RD_LEN, Reg.WR_LEN):
                load = r == Reg.RD_LEN
                route = reg[r - 3]
                kind = route & 7
                if not v or (load and kind >= len(READS)) or (not load and kind > 1):
                    raise ValueError(f"invalid DMA length or route at #{op.seq}")
                if ((kind == 5 and load) or (kind == 1 and not load)) and not self.machine.engines.la.enabled:
                    raise ValueError("STATE DMA needs LA")
                port = "DMA_RD" if load else "DMA_WR"
                name = READS[kind] if load else ("ACT", "STATE")[kind]
                addr = reg[r - 2] | (reg[r - 1] << 32)
                if addr + v > 1 << self.core.mem_addr_bits:
                    raise ValueError(f"{name} DMA outside address bus at #{op.seq}")
                dma = g.span(op, port, f"{name} {addr:#x}+{v}")
                g.after(dma.start, iv.end, timing.read_latency if load else 1)
                if self.q[port]:
                    g.after(dma.start, self.q[port][-1].iv.end)
                g.queue(port, timing.read_queue if load else timing.write_queue, iv.end, dma.start)
                self.q[port].append(Work(op, iv.end, dma, route, addr))
                g.traffic[port + "." + name] += v
            elif r == Reg.FENCE:
                # Completion of every preceding store, including write response.
                if self.q["DMA_WR"]:
                    g.after(iv.end, self.q["DMA_WR"][-1].iv.end, timing.write_response, "DMA_FENCE")
            elif r == Reg.GEMM:
                k, n = reg[Reg.KN] & 65535, reg[Reg.KN] >> 16
                if not k or not n or (v & 255) >= self.core.m:
                    raise ValueError(f"bad GEMM dimensions K={k} N={n} lanes={(v&255)+1}")
                name = f"{'AXPY' if v & 256 else 'DOT'} K={k} N={n} M={(v & 255)+1}"
                work = g.span(op, "GEMM", name)
                g.after(work.start, iv.end, 6)
                g.queue("GEMM", timing.gemm_queue, iv.end, work.start)
                self.q["GEMM"].append(Work(op, iv.end, work, reg[Reg.KN]))
            elif r in (Reg.ACT, Reg.META):
                self._buffer(op, iv)
            elif r in (Reg.VPU, Reg.VEC_WIDE):
                if reg[Reg.MASK] >= self.core.m:
                    raise ValueError("VPU mask exceeds configured lanes")
                work = g.span(op, "VPU", f"class {instructions.command_class(self.machine.vpu, r, v)}")
                g.after(work.start, iv.end, 3)
                self.vpu.append(Work(op, iv.end, work, reg[Reg.MASK]))
                # MMIO broadcasts over an active prefix. Lane 0 sees every
                # command. Later lanes can never issue a command it skipped.
                g.queue("VPU", self.core.vpu_queue_depth, iv.end, work.start, "CPU.VPU.full")
            elif r == Reg.GDN:
                if not self.machine.engines.la.enabled:
                    raise ValueError("GDN_STATE needs LA")
                state = g.span(op, "STATE_CFG", f"admit {(v >> 8) + 1}", ready=iv.end)
                g.queue("STATE_CFG", 2, iv.end, state.end)
                self.q["STATE_CFG"].append(Work(op, iv.end, state, v & 255))
            elif r == Reg.MOE:
                if not self.machine.engines.moe.enabled:
                    raise ValueError("MOE_CFG needs mapping hardware")
                self.moe.append((op, iv.end))
            elif r not in (Reg.RD_ROUTE, Reg.RD_LO, Reg.RD_HI, Reg.WR_ROUTE, Reg.WR_LO, Reg.WR_HI,
                           Reg.KN, Reg.ACT_RANGE, Reg.META_RANGE, Reg.MASK, Reg.RW, Reg.R1, Reg.AUX, Reg.CLEAR):
                raise ValueError(f"unsupported MMIO write to {r:#x}")
        self._tickets()
        self.vw0 = Receiver(g, "VW0", self.q["VW0"])
        self.vw1 = Receiver(g, "VW1", self.q["VW1"])

    def _buffer(self, op: Request, cpu: Interval) -> None:
        g, t, v = self.g, self.timing, op.value
        act = op.reg == Reg.ACT
        ranges = self.reg[op.reg - 1]
        ctx = v & (7 if act else 3)
        fifo = "ACT" if act else "META"
        table = ACT if act else META
        if ctx >= len(table):
            raise ValueError(f"invalid {fifo} context {ctx}")
        name = table[ctx]
        slots = (2, 4, 10, 3, 33, 3)[ctx] if act else (2, 2, 3)[ctx]
        dispatch = g.from_point(op, f"{fifo} dispatch {name}", cpu.end, t.act_dispatch_latency if act else 2)
        g.queue(fifo, t.act_queue if act else t.meta_queue, cpu.end, dispatch, "CPU." + fifo + ".full")
        if self.q[fifo]:
            g.after(dispatch, self.q[fifo][-1].arrival, 1)
        work = g.span(op, fifo + "." + name, name, ready=dispatch)
        w = Work(op, dispatch, work, ranges)
        w.remaining = w.length
        work.name += f" [{w.base}:{w.base+w.length}]"
        if w.rows > self.core.m:
            raise ValueError(f"bad {fifo} lane count {w.rows}")
        g.queue(fifo + "." + name, slots, dispatch, work.end, fifo + ".HOL." + name)
        if self.q[name]:
            prev = self.q[name][-1]
            # VW windows are already ordered by the stream producer.
            if name not in ("VW0", "VW1"):
                g.after(work.start, prev.iv.end, int(not act))
        if name not in ("VW0", "VW1", "WIDE", "NARROW"):
            wait = (v >> (3 if act else 2)) & 3
            src = (v >> (5 if act else 4)) & (3 if act else 1)
            need = (v >> (7 if act else 5)) & 255
            if wait:
                if wait == 3 or src >= (3 if act else 2):
                    raise ValueError(f"invalid {fifo} ticket source/wait")
                producer = table[src]
                self.waits.append((w, wait, producer, need, len(self.q[producer])))
        self.q[name].append(w)
        self.q[fifo].append(w)

    def _tickets(self) -> None:
        # Resolve the signed modular distance from each submission. A
        # consumer can be dispatched into a different context before its
        # producer. In that case FIFO credits may expose an actual cycle.
        g = self.g
        half = 1 << (self.core.ticket_bits - 1)
        for w, wait, producer, need, posted in self.waits:
            prior = self.retired[producer]
            index = posted + (need - prior - posted + half) % (2 * half) - half
            pushes = self.q[producer]
            name = w.iv.engine
            if index < -prior or index > len(pushes):
                g.pending.append((w.req, f"{name} needs {producer} ticket {need} after "
                                  f"{len(pushes)+prior} PUSHes", w.iv.start))
            elif index > 0:
                w.wait_on = pushes[index-1]
                if wait == 1 and name == "ACT.GEMM_POP" and producer != "LD":
                    if index > 2:
                        g.after(w.iv.start, pushes[index-3].iv.end, 1, "ACT.CHASE.window")
                elif wait == 1 and name == "ACT.ST" and producer != "LD" and not (w.word >> 15 & 3):
                    # Data-only offload can follow either narrow writer.
                    g.after(w.iv.start, w.wait_on.iv.start, 9, "ACT.CHASE.ST")
                    g.after(w.iv.end, w.wait_on.iv.end, 1, "ACT.CHASE.ST")
                elif wait == 1 and name == "META.POP":
                    g.after(w.iv.start, w.wait_on.iv.start, 2, "META.CHASE")
                    g.after(w.iv.end, w.wait_on.iv.end, 1, "META.CHASE")
                else:
                    g.after(w.iv.start, w.wait_on.iv.end, 1, name.split(".")[0] + ".DONE")
        for push in (*ACT[:3], *META[:2]):
            self.retired[push] += len(self.q[push])
