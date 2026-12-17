"""Numerical command executor for the special-VPU register ABI.

Each queue advances when its inputs and PUSH dependencies are available.
A transfer is an atomic transaction at this level. Capacity stalls and
within-row CHASE timing belong to the performance model.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ...ir.cmd import Kind, Reg
from ...ir.vpu import MAX_TOPK
from ...kernels.actbuf import Context
from ...machine import CoreSkeleton, MachineInstance, VpuMicroFeatures, WeightFormat
from ...numeric.vpu import Fault
from .array import Array
from .lanes import Cluster, Observer
from .memory import Buffers, Memory, Offload, Row, Rows
from .packets import Commit, Flash, Issue, Multiply, Window


class CommandError(ValueError):
    """Rejected transaction with the source position of the responsible commit."""


class LogitMismatch(AssertionError):
    """The first different raw LM output and the instruction consuming its DOT."""

    def __init__(self, lane: int, token: int, actual: int, expected: int, writer: Commit) -> None:
        self.lane, self.token = lane, token
        self.actual, self.expected, self.writer = actual, expected, writer
        super().__init__(f"logits[{lane}][{token}]: expected {expected:#06x}, got {actual:#06x} ({writer})")


@dataclass(frozen=True, slots=True)
class _Write:
    cmd: Commit
    state: bool
    address: int
    size: int


def _reg(reg: int) -> int:
    if reg >= 0xf0000000:
        if reg & 3:
            raise ValueError("unaligned MMIO register address")
        return (reg - 0xf0008000) // 4
    return reg


def _take(source: deque[int], n: int) -> Row:
    return tuple(source.popleft() for _ in range(n))


class CmdExec:
    """Accept command-block word offsets or absolute MMIO addresses.

    The address callback reads bytes from the unmodified initial DDR image.
    Output bytes are available at memory.read and memory.compare.
    No model graph, geometry, layer boundary or golden value is required.
    """
    def __init__(self, read: Callable[[int, int], bytes], *, lanes: int | None = None, observe: Observer | None = None,
                 hw_params: int | None = None, machine: MachineInstance | None = None,
                 extensions: bool = False) -> None:
        self.machine = machine
        if machine is not None:
            if lanes is not None and machine.core.m != lanes:
                raise ValueError("lane count and machine do not agree")
            lanes, extensions = machine.core.m, bool(machine.vpu.extensions)
            if hw_params is None:
                hw_params = machine.hw_params
        if lanes is None:
            lanes = 4
        if not 1 <= lanes <= 4:
            raise ValueError("expected one to four active lanes")
        self.lanes = lanes
        self.hw_params = hw_params if hw_params is not None else lanes | 4 << 8 | 2 << 12 | 9 << 16
        self.memory = Memory(read)
        self.buffers = Buffers(lanes, machine.core if machine is not None else CoreSkeleton())
        self.array = Array()
        self.lane_abi = machine.vpu if machine else (VpuMicroFeatures.signed_gelu() if extensions else VpuMicroFeatures())
        self.vpu = Cluster(lanes, self.array, observe, extensions)
        self.regs = dict.fromkeys(Reg, 0)
        self._pc = 0
        self._at: Commit | None = None
        self._writes: deque[_Write] = deque()
        self._st: deque[Offload] = deque()
        self._act: list[deque[Window]] = [deque() for _ in range(6)]
        self._meta: list[deque[Window]] = [deque() for _ in range(3)]
        self._act_ld = bytearray()
        self._wide = bytearray()
        self.act_done = [0, 0, 0]
        self.meta_done = [0, 0]

    @property
    def logits(self) -> Rows:
        """One contiguous E6M9 row per lane of the current ARGMAX scan."""
        return tuple(tuple(row) for row in self.vpu.logits if row)

    def compare_logits(self, expected: Sequence[Sequence[int]], *, first_lane: int = 0) -> None:
        """Compare whole raw vocabulary rows and identify the first differing ARGMAX chunk."""
        if not 0 <= first_lane <= self.lanes - len(expected):
            raise ValueError("invalid logit lane selection")
        for lane, row in enumerate(expected, start=first_lane):
            actual = self.vpu.logits[lane]
            if len(actual) != len(row):
                raise AssertionError(f"logits[{lane}] needs {len(row)} words, got {len(actual)}")
            for i, (a, b) in enumerate(zip(actual, row, strict=True)):
                if a != b:
                    writer = next(cmd for end, cmd in self.vpu.logit_writers[lane] if end > i)
                    raise LogitMismatch(lane, i, a, b, writer)

    @property
    def predictions(self) -> Row:
        return tuple(w for w in self.vpu.winners if w is not None)

    @property
    def faults(self) -> Fault:
        return self.vpu.faults

    def begin(self, *, reset_tickets: bool = False) -> None:
        """Reset counters only for cold CPU+accelerator restarts."""
        self.finish()
        if reset_tickets:
            self.act_done[:] = [0, 0, 0]
            self.meta_done[:] = [0, 0]
        self.vpu.clear_max()
        self.vpu.faults = Fault.NONE

    def read(self, reg: int) -> int:
        """Offsets relative to CMD_BASE in words, including external MOE windows."""
        reg = _reg(reg)
        if reg == Reg.MOE_STATUS:
            return int(self.vpu.moe.ready)
        if reg == Reg.MOE_COUNT:
            return self.vpu.moe.count
        if reg >= Reg.TABLE:
            if reg - Reg.TABLE >= len(self.vpu.moe.words):
                raise CommandError("read of unpublished MoE table word")
            return self.vpu.moe.words[reg - Reg.TABLE]
        if reg == 9:
            return len(self._writes)
        if reg == Reg.ARGMAX:
            return sum((w is not None) << (16 + i) for i, w in enumerate(self.vpu.winners))
        if 11 <= reg <= 14:
            w = self.vpu.winners[reg - 11] if reg < self.lanes + 11 else None
            return 0 if w is None else (1 << 31) | w
        if reg == Reg.PARAMS:
            return self.hw_params
        raise CommandError(f"unsupported register read {reg:#x}")

    def write(self, reg: int, value: int, origin: object = None) -> None:
        """Submit a sticky register write or queue commit, then run available work."""
        try:
            r = Reg(_reg(reg))
        except ValueError as error:
            raise CommandError(f"unknown register {reg:#x} from {origin}") from error
        if not 0 <= value < (1 << 32):
            raise CommandError("expected an unsigned MMIO word")
        self._pc += 1
        self.regs[r] = value
        current = self._at = Commit(self._pc, r, value, origin)
        try:
            if self.machine is not None:
                engines = self.machine.engines
                if (r == Reg.GDN or (r == Reg.VPU and value >> 29 == 4) or (r == Reg.WR_ROUTE and value)
                        or (r == Reg.RD_ROUTE and value & 7 == Kind.STATE)):
                    if not engines.la.enabled:
                        raise ValueError("LA engine disabled")
                    if engines.la.heads_per_admission != 2:
                        raise ValueError("only paired LA admissions are executable")
                if r == Reg.GDN and (value & 255) >= self.lanes:
                    raise ValueError("invalid lane count for state transfer")
                if r == Reg.MOE and MAX_TOPK not in engines.moe.supported_topk:
                    raise ValueError(f"this MoE instruction sequence requires top-{MAX_TOPK}")
                if r == Reg.MOE and (not engines.moe.enabled or value > engines.moe.max_tokens):
                    raise ValueError("MoE engine unavailable for this window")
            if r == Reg.RD_LEN:
                self._receive(current)
            elif r == Reg.WR_LEN:
                a = self.regs[Reg.WR_LO] | self.regs[Reg.WR_HI] << 32
                if a % 16 or not value or value % 16 or self.regs[Reg.WR_ROUTE] > 1:
                    raise ValueError("invalid DMA write")
                if self.machine is not None and a + value > 1 << self.machine.core.mem_addr_bits:
                    raise ValueError("DMA write exceeds machine address width")
                self._writes.append(_Write(current, bool(self.regs[Reg.WR_ROUTE]), a, value))
            elif r == Reg.FENCE:
                if self._writes:
                    raise ValueError(f"DMA fence blocked by {self._writes[0].cmd}, {self._waiting()}")
            elif r == Reg.ACT:
                win = Window.decode(current, self.regs[Reg.ACT_RANGE], self.lanes)
                self._act[win.ctx].append(win)
            elif r == Reg.META:
                win = Window.decode(current, self.regs[Reg.META_RANGE], self.lanes)
                self._meta[win.ctx].append(win)
            elif r == Reg.GEMM:
                op = Multiply.decode(current, self.regs[Reg.KN], self.lanes)
                fmt = WeightFormat.INT8 if op.int8 else WeightFormat.INT4
                if self.machine is not None and fmt not in self.machine.core.supported_wfmt:
                    raise ValueError(f"unsupported weight format {fmt}")
                self.array.commands.append(op)
            elif r in (Reg.VPU, Reg.VEC_WIDE):
                issue = Issue.decode(current, self.regs, self.lanes, self.lane_abi)
                if self.machine is not None and isinstance(issue.ins, Flash):
                    fa = self.machine.engines.fa
                    if not fa.enabled or issue.ins.dim > fa.max_dim:
                        raise ValueError(f"FA engine unavailable for D{issue.ins.dim}")
                self.vpu.commands.append(issue)
            elif r == Reg.CLEAR:
                if value & 2:
                    self.vpu.clear_max()
                if value & 1:
                    self.vpu.faults = Fault.NONE
            elif r == Reg.GDN:
                self.vpu.la.admit(current)
            elif r == Reg.MOE:
                self.vpu.moe.configure(value)
            elif r in (Reg.WR_HI, Reg.RD_HI) and value >= 256:
                raise ValueError("address exceeds 40 bits")
            elif r in (Reg.ARGMAX, Reg.RESULT, Reg.PARAMS, Reg.MOE_STATUS, Reg.MOE_COUNT, Reg.TABLE):
                raise ValueError("write to read-only register")
            else:
                return
            self._pump()
        except (ValueError, OverflowError) as error:
            raise CommandError(f"{self._at}: {error}") from error

    def _receive(self, cmd: Commit) -> None:
        route = self.regs[Reg.RD_ROUTE]
        address = self.regs[Reg.RD_LO] | self.regs[Reg.RD_HI] << 32
        if address % 16 or not cmd.word or cmd.word % 16 or route >> 6:
            raise ValueError("invalid DMA read")
        kind = Kind(route & 7)
        if self.machine is not None and address + cmd.word > 1 << self.machine.core.mem_addr_bits:
            raise ValueError("DMA read exceeds machine address width")
        raw = self.memory.read(address, cmd.word)
        if kind == Kind.ACT:
            self._act_ld.extend(raw)
        elif kind == Kind.META:
            self._wide.extend(raw)
        elif kind == Kind.STATE:
            self.vpu.la.inputs.extend(raw)
        else:
            self.array.receive(cmd, kind, 1 << (route >> 3), raw)

    def _send(self, w: _Write) -> bool:
        if w.state:
            src = self.vpu.la.outputs
            if len(src) < w.size:
                return False
            self.memory.write(w.address, bytes(src[:w.size]), w.cmd)
            del src[:w.size]
        else:
            if not self._st:
                return False
            payload = self._st.popleft()
            if w.size != payload.size:
                raise ValueError(f"ST sent {payload.size} bytes, DMA expects {w.size}")
            for off, chunk in payload.segments:
                self.memory.write(w.address + off, chunk, w.cmd)
        self._writes.popleft()
        return True

    def _metadata(self, win: Window) -> bool:
        if not win.ready(self.meta_done):
            return False
        if win.ctx == 2:
            rows = self.buffers.meta_pop(win)
            self.vpu.meta.extend([rows] * win.repeat)
        else:
            src = self.array.narrow if win.ctx else self._wide
            if len(src) < win.n * 2:
                return False
            self.buffers.meta_push(win, bytes(src[:win.n*2]))
            del src[:win.n*2]
            self.meta_done[win.ctx] += 1
        self._meta[win.ctx].popleft()
        return True

    def _activation(self, win: Window) -> bool:
        if not win.ready(self.act_done):
            return False
        if win.ctx == Context.LD:
            size = win.m * (win.n * 2 + ((win.n + 511) // 512 * 16 if win.scale else 0))
            if len(self._act_ld) < size:
                return False
            self.buffers.load(win, bytes(self._act_ld[:size]))
            del self._act_ld[:size]
        elif win.ctx in (Context.VW0, Context.VW1):
            scales = (win.n + 63) // 64 if win.scale else 0
            port = self.vpu.vw1 if win.ctx == Context.VW1 else self.vpu.vw0
            first = win.m - 1 if win.ctx == Context.VW1 and win.mode & 2 else 0
            if any(len(port[i]) < win.n or len(self.vpu.vsc[i]) < scales for i in range(first, win.m)):
                return False
            for i in range(first, win.m):
                self.buffers.push(win, i, _take(port[i], win.n), _take(self.vpu.vsc[i], scales))
        elif win.ctx == Context.GEMM:
            self.array.acts.append(self.buffers.gemm(win))
        elif win.ctx == Context.ST:
            self._st.append(self.buffers.offload(win))
        elif win.ctx == Context.VR:
            self.vpu.act.append(self.buffers.vr(win))
        if win.ctx < 3:
            self.act_done[win.ctx] += 1
        self._act[win.ctx].popleft()
        return True

    def _pump(self) -> None:
        """Advance independent contexts to a fixed point after each commit."""
        while True:
            changed = False
            for q in self._act:
                if q:
                    self._at = q[0].cmd
                    changed |= self._activation(q[0])
            for q in self._meta:
                if q:
                    self._at = q[0].cmd
                    changed |= self._metadata(q[0])
            if self.array.commands:
                self._at = self.array.commands[0].cmd
                changed |= self.array.progress()
            if self.vpu.commands:
                self._at = self.vpu.commands[0].cmd
                changed |= self.vpu.progress()
            if self.vpu.flash.pending:
                self._at = self.vpu.flash.pending[0].command
                changed |= self.vpu.flash.pv(self.array.z)
            if self.vpu.la.admissions:
                self._at = self.vpu.la.admissions[0].cmd
                changed |= self.vpu.la.progress(self.vpu.lanes)
            if self._writes:
                self._at = self._writes[0].cmd
                changed |= self._send(self._writes[0])
            if not changed:
                return

    def _waiting(self) -> str:
        heads = []
        for ctx in (*self._act, *self._meta):
            if ctx:
                win = ctx[0]
                heads.append(f"{win.cmd} needs PUSH {win.src}/{win.need} and {win.n} words")
        for q in (self.array.commands, self.vpu.commands, self._writes, self.vpu.la.admissions):
            if q:
                heads.append(str(q[0].cmd))
        return " / ".join(heads)

    def finish(self) -> None:
        """Reject stranded commands and unconsumed payloads at the request boundary."""
        pending = self._waiting()
        if pending:
            raise CommandError(f"stalled queues: {pending}")
        a, v = self.array, self.vpu
        ports = dict(ST=self._st, LD=self._act_ld, wide=self._wide, narrow=a.narrow,
                     WKV=a.wkv, GEMM=a.acts, DOT=a.scores, AXPY=a.z, VPU_ACT=v.act,
                     META=v.meta, MoE=v.moe.scores, CONV=v.conv, FA=v.fa, QK=v.flash.pending,
                     tail=v.flash.results, blocks=v.flash.state, LA=v.la.operands,
                     STATE_IN=v.la.inputs, STATE_OUT=v.la.outputs)
        left = [name for name, queue in ports.items() if queue]
        for i, lane in enumerate(v.lanes):
            if v.max_open[i] is not None:
                left.append(f"lane {i} missing final ARGMAX after {v.max_open[i]}")
            if v.vw0[i] or v.vsc[i] or v.vw1[i] or lane.maxima or lane.ids:
                left.append(f"lane {i} VW0/VW1/scale/MAX")
        if v.ring or v.la.events or v.la.heads or (v.moe.total and not v.moe.ready):
            left.append("unfinished ring/LA/MoE operation")
        if left:
            raise CommandError("unconsumed streams: " + ", ".join(left))
