"""Execute lane instructions against their sampled stickies and framed ports."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ...ir.vpu import C, Maximum, MaxMode, P, Q, Quant, QuantDst, Vec, VpuProgram
from ...numeric.vpu.executor import Execution, Fault, LaneState, execute
from .array import Array
from .engines import FlashEngine, Mapping, Recurrence, check_rows
from .memory import Row, Rows
from .native import vpu
from .packets import Barrier, Commit, Flash, Heads, Issue, Load, Ring


@dataclass(frozen=True, slots=True)
class Observation:
    command: Commit
    lane: int
    # Port samples are taken before DIST/GATHER.
    act: Row
    scales: Row
    conv: Row
    la: Row
    routes: tuple[tuple[int, int], ...]
    faults: Fault


type Observer = Callable[[Observation], None]


class Cluster:
    def __init__(self, m: int, array: Array, observer: Observer | None, extensions: bool) -> None:
        self.lanes = [LaneState() for _ in range(m)]
        self.observer = observer
        self.extensions = extensions
        self.commands: deque[Issue] = deque()
        self.meta: deque[Rows] = deque()
        self.act: deque[Rows] = deque()
        self.array = array
        self.la = Recurrence()
        self.flash = FlashEngine()
        self.moe = Mapping(m)
        self.vw0: list[deque[int]] = [deque() for _ in self.lanes]
        self.vsc: list[deque[int]] = [deque() for _ in self.lanes]
        self.vw1: list[deque[int]] = [deque() for _ in self.lanes]
        self.fa: deque[Rows] = deque()
        self.fa_output_done = False
        self.conv: Rows = ()
        self.ring: Ring | None = None
        self.segment = 0
        self.faults = Fault.NONE
        self.clear_max()

    def clear_max(self) -> None:
        self.logits: list[list[int]] = [[] for _ in self.lanes]
        self.logit_writers: list[list[tuple[int, Commit]]] = [[] for _ in self.lanes]
        self.max_open: list[Commit | None] = [None for _ in self.lanes]
        self.winners: list[int | None] = [None for _ in self.lanes]
        for lane in self.lanes:
            lane.argmax.clear()

    def _barrier(self, ins: Barrier, m: int) -> bool:
        mask = ins.mask
        if mask & 0x200 and self.la.heads:
            return False
        if mask & 0x180 & ~self.la.events:
            return False
        if mask & 4 and any(lane.scalar is None for lane in self.lanes[:m]):
            return False
        if mask & 16 and not self.fa_output_done:
            return False
        if mask & 32 and (self.flash.pending or self.flash.state):
            return False
        if mask & 8:
            if not self.flash.results:
                return False
            rows, factors = self.flash.results.popleft()
            if len(factors) != m:
                raise ValueError("FA and DEN barrier masks differ")
            self.fa.append(rows)
            for i, f in enumerate(factors):
                if self.lanes[i].scalar is not None:
                    raise ValueError("FA would overwrite a live scalar")
                self.lanes[i].scalar = f
        if mask & 16:
            self.fa_output_done = False
        self.la.events &= ~mask
        return True

    def _publish(self, results: tuple[Execution, ...]) -> None:
        def copy(lane: int, r: Execution) -> None:
            self.vw0[lane].extend(r.act)
            self.vsc[lane].extend(r.scales)
        if self.ring is None:
            for i, result in enumerate(results):
                copy(i, result)
            return
        if self.ring.mode == 1:
            if len(results) != 1:
                raise ValueError("RING_DIST expects only lane zero")
            copy(self.segment, results[0])
            self.segment += 1
            if self.segment == self.ring.lanes:
                self.ring, self.segment = None, 0
        else:
            if len(results) != self.ring.lanes:
                raise ValueError("RING_GATHER mask mismatch")
            for row in (*results[1:], results[0]):
                copy(0, row)
            self.ring = None

    def _math(self, cmd: Issue, ins: Vec | Maximum | Quant) -> bool:
        # QUANT targeting LA waits for BAR_LA_SCAN_IDLE, not the clearing
        # of the previous CORE_DONE events by the postprocessing barriers.
        if isinstance(ins, Quant) and ins.dst == QuantDst.LA and self.la.heads:
            return False
        t = ins.template if isinstance(ins, Vec) else None
        n = ins.n
        assert isinstance(n, int)
        m = cmd.m
        ports: dict[str, deque[Rows]] = {}
        if isinstance(ins, Vec | Maximum) and (t is None or t.needs_p):
            if ins.p == P.DOT:
                ports["DOT"] = self.array.scores
            elif ins.p == P.ACT:
                ports["ACT"] = self.act
        if isinstance(ins, Vec):
            if ins.template.needs_q:
                if ins.q == Q.FA:
                    ports["FA"] = self.fa
                elif ins.q in (Q.ACT, Q.ACT_E9):
                    ports["ACT"] = self.act
            if ins.template.needs_c and not ins.signed_sum:
                if ins.c == C.META:
                    ports["META"] = self.meta
                elif ins.c == C.MOE:
                    ports["MOE"] = self.moe.scores
        if any(not port for port in ports.values()):
            return False
        frame = {name: port.popleft() for name, port in ports.items()}
        if "FA" in frame:
            self.fa_output_done = True
        for name, rows in frame.items():
            check_rows(rows, m, n, name)
        empty: Rows = ((),) * m
        conv: Rows = empty
        if isinstance(ins, Vec) and ins.p == P.CONV:
            check_rows(self.conv, m, n, "CONV")
            conv, self.conv = ((), *self.conv[:-1]), ()
        program = VpuProgram((cmd.rw, cmd.r1, ins))
        results = tuple(execute(
            program, lane=i, state=self.lanes[i], extensions=self.extensions,
            _kernels=vpu,
            dot=frame.get("DOT", empty)[i],
            act=frame.get("ACT", empty)[i], fa=frame.get("FA", empty)[i],
            conv=conv[i], moe=frame.get("MOE", empty)[i], meta=frame.get("META", empty)[i],
        ) for i in range(m))
        for i, result in enumerate(results):
            self.faults |= result.faults
            if self.observer is not None:
                self.observer(Observation(cmd.cmd, i, result.act, result.scales, result.conv,
                                          result.la, result.routes, result.faults))
            if isinstance(ins, Maximum) and ins.mode == MaxMode.ARGMAX:
                if "DOT" in frame:
                    if ins.base != len(self.logits[i]):
                        raise ValueError(f"noncontiguous logit chunk at {ins.base}")
                    self.logits[i].extend(frame["DOT"][i])
                    self.logit_writers[i].append((len(self.logits[i]), cmd.cmd))
                self.max_open[i] = None if ins.last else cmd.cmd
                self.winners[i] = result.argmax
        if results[0].la:
            self.la.add(tuple(r.la for r in results))
        if results[0].routes:
            self.moe.push(tuple(r.routes for r in results))
        if results[0].conv:
            self.conv = tuple(r.conv for r in results)
            self.vw1[m - 1].extend(results[-1].conv)
        if results[0].act:
            self._publish(results)
        return True

    def progress(self) -> bool:
        if not self.commands:
            return False
        op = self.commands[0]
        m, ins = op.m, op.ins
        if isinstance(ins, Ring):
            if self.ring or ins.mode not in (1, 2) or ins.lanes > len(self.lanes):
                raise ValueError("invalid or overlapping ring operation")
            self.ring = ins
        elif isinstance(ins, Flash):
            if not self.flash.qk(op, ins, self.array.scores, self.meta, self.vw1):
                return False
            if self.flash.repeats:
                return True
        elif isinstance(ins, Heads):
            self.la.book(ins)
        elif isinstance(ins, Load):
            try:
                self.la.add(tuple(tuple(lane.vrf[ins.base + j] for j in range(ins.n))
                                  for lane in self.lanes[:m]))
            except KeyError as exc:
                raise ValueError(f"LA load from unwritten VRF address {exc.args[0]}") from None
        elif isinstance(ins, Barrier):
            if not self._barrier(ins, m):
                return False
        elif not self._math(op, ins):
            return False
        self.commands.popleft()
        return True
