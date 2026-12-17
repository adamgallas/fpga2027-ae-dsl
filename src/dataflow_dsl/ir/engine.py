"""L2. Per-queue order and cross-domain dependencies of issue bundles.

An issue bundle is indivisible, e.g. a range and its command. Loops and
host-dependent branches delimit basic blocks; no instruction may be moved
across one of those boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from .cmd import Block, Call, Func, HwCmd, Reg, WindowRef, Word, walk


class Queue(Enum):
    READ = auto()
    WRITE = auto()
    ACT = auto()
    META = auto()
    GEMM = auto()
    VPU = auto()
    MOE = auto()
    CPU = auto()


def queue(reg: Reg) -> Queue:
    if reg <= Reg.RD_LEN:
        return Queue.READ
    if reg <= Reg.WR_LEN:
        return Queue.WRITE
    if reg in (Reg.ACT_RANGE, Reg.ACT):
        return Queue.ACT
    if reg in (Reg.META_RANGE, Reg.META):
        return Queue.META
    if reg in (Reg.KN, Reg.GEMM):
        return Queue.GEMM
    if reg == Reg.MOE:
        return Queue.MOE
    if Reg.MASK <= reg <= Reg.CLEAR or reg == Reg.VEC_WIDE:
        return Queue.VPU
    return Queue.CPU


@dataclass(frozen=True, slots=True)
class Bundle:
    commands: Block
    queues: frozenset[Queue]
    after: tuple[int, ...] = ()
    produces_dot: int = 0
    takes_dot: int = 0
    can_block: bool = False


@dataclass(frozen=True, slots=True)
class Window:
    """Acyclic linearization region. Foreign memory hazards are explicit edges."""
    bundles: tuple[Bundle, ...]

    def dependencies(self) -> tuple[frozenset[int], ...]:
        """Explicit edges plus in-order FIFO and producer-before-stall edges."""
        tail: dict[Queue, int] = {}
        edges = []
        producers = {i for i, x in enumerate(self.bundles)
                     if not x.can_block and Queue.READ in x.queues}
        for i, bundle in enumerate(self.bundles):
            before = set(bundle.after)
            for q in bundle.queues:
                if q in tail:
                    before.add(tail[q])
                tail[q] = i
            if bundle.can_block:
                before.update(producers)
            edges.append(frozenset(before))
        return tuple(edges)


@dataclass(frozen=True, slots=True)
class EngineIR:
    functions: tuple[Func, ...]
    slots: tuple[Word, ...]
    windows: tuple[Window, ...]


def effects(body: Block, known: dict[str, frozenset[Queue]], windows: list[Window]) -> frozenset[Queue]:
    """Summarize nested control, including the transitive effects of outlined procedures."""
    queues: set[Queue] = set()
    for n in walk(body):
        if isinstance(n, HwCmd):
            queues.add(queue(n.reg))
        elif isinstance(n, Call):
            queues.update(known[n.name])
        elif isinstance(n, WindowRef):
            for b in windows[n.index].bundles:
                queues.update(b.queues)
    return frozenset(queues)
