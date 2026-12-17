"""Event-driven timing and liveness analysis of scheduled accelerator accesses."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from ...ir.vpu import VpuProgram
from ...machine import MachineInstance
from ..interpreter import Transaction
from .array import Array
from .board import Board
from .dma import Dma
from .lane import Lane
from .rv32 import FirmwareRun, Issue, RV32
from .timeline import Deadlock, DramTiming, Event, Overflow, Report, Request, SimulationError, Timing

__all__ = [
    "PerfSim", "RV32", "FirmwareRun", "Timing", "DramTiming", "Deadlock", "Overflow", "SimulationError", "Event", "Report",
]


class PerfSim:
    """Build an event graph from one request, then solve it on finish().

    Addresses are word indices relative to CMD_BASE. MOE_STATUS, MOE_COUNT
    and MOE_TABLE are -8192, -8191, and 8192+i respectively. A read records
    the value returned by the command interpreter, not a fabricated status.
    """

    def __init__(self, machine: MachineInstance | None = None, timing: Timing = Timing(), *,
                 trace: bool = True):
        self.machine = machine or MachineInstance()
        self.timing = timing
        self.trace = trace
        self.ops: list[Request] = []
        self._tail = 0
        self._regs: dict[int, int] = {}
        self._tickets: dict[str, int] = {}
        self._next: tuple[dict[int, int], dict[str, int]] | None = None

    def begin(self) -> None:
        """After finish(), start another request on the same idle device.

        Preserve ticket epochs and sticky MMIO state. Release the previous
        command list. For requests that overlap, instead submit one stream
        and only call finish() when all engines should be idle.
        """
        if self._next is not None:
            self._regs, self._tickets = self._next
            self._next = None
            self.ops.clear()
            self._tail = 0
        elif self.ops:
            raise RuntimeError("finish the previous request before begin()")

    def write(self, reg: int, value: int, origin: object = None) -> None:
        if not 0 <= value < 1 << 32:
            raise ValueError("MMIO word outside uint32")
        self._next = None
        self.ops.append(Request(len(self.ops), reg, value, origin))

    def read(self, reg: int, value: int = 0, origin: object = None) -> None:
        self._next = None
        self.ops.append(Request(len(self.ops), reg, value, origin, True))

    def observe(self, event: Transaction) -> None:
        """Pass directly as Interpreter(..., observe=sim.observe)."""
        if isinstance(event, Issue):
            self._next = None
            self.ops.append(Request(len(self.ops), event.reg, event.value, event.origin, event.read,
                                    event.clocks, event.pc))
        else:
            issue = self.read if event.read else self.write
            issue(event.reg, event.value, event.origin)

    def run(self, transactions: FirmwareRun | Iterable[Transaction | Sequence[object]]) -> Report:
        if isinstance(transactions, FirmwareRun):
            self._tail = transactions.tail
            transactions = transactions.issued
        for args in transactions:
            if isinstance(args, Transaction):
                self.observe(args)
                continue
            if len(args) not in (2, 3) or not isinstance(args[0], int) or not isinstance(args[1], int):
                raise TypeError("expected (word index, value[, origin])")
            self.write(args[0], args[1], args[2] if len(args) == 3 else None)
        return self.finish()

    def lane_cycles(self, *programs: VpuProgram) -> int:
        """Single-lane probe. External sources and sinks are always ready.

        Configuration takes one cycle per MMIO word, as in the standalone
        lane testbench. Uses the same issue, WB, ACC, MAX and QUANT logic
        as full-system simulation. No DDR, GEMM, CPU or buffer commands.
        """
        from ...compiler.micro import encode

        b = Board(self.machine, replace(self.timing, mmio_cycles=1))
        words: list[Request] = []
        for program in programs:
            for reg, value in encode(program, vpu=self.machine.vpu):
                if not isinstance(value, int):
                    raise ValueError("a lane probe requires concrete VPU fields")
                words.append(Request(len(words), reg, value, program.origins))
        b.accept(words)
        lane = Lane(b, Array(b), preloaded=True)
        lane.build()
        b.g.solve()
        lane.check()
        return max(b.g.time, default=0)

    def finish(self) -> Report:
        b = Board(self.machine, self.timing)
        b.reg.update(self._regs)
        b.retired.update(self._tickets)
        b.accept(self.ops)
        if self._tail:
            done = self.ops[-1] if self.ops else Request(-1, 0, 0)
            b.g.span(done, "CPU", "host done", self._tail, b.last_cpu)
        dma = Dma(b)
        dma.channels()
        gemm = Array(b)
        gemm.build()
        dma.bind_dispatch()
        lane = Lane(b, gemm)
        lane.build()
        gemm.bind_chases()
        b.g.solve()
        gemm.arbitrate()
        gemm.check()
        lane.check()
        for port in (b.wkv, b.state, b.state_out):
            b.g.peaks[port.name] = port.high_water()
        b.g.peaks["StateBuf.reserved"] = b.state_out.high_water(reserve=b.state.received)
        self._next = (dict(b.reg), dict(b.retired))
        return b.g.report(self.trace)
