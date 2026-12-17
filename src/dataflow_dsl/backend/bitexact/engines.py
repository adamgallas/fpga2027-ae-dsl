"""Asynchronous FA, LA and sparse routing at numerical transaction boundaries."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import struct

from ...numeric import fa, la
from ...numeric.vpu.executor import LaneState
from .memory import Row, Rows
from .packets import Commit, Flash, Heads, Issue


def check_rows(rows: Rows, m: int, n: int, stream: str) -> None:
    if len(rows) != m or any(len(r) != n for r in rows):
        got = tuple(len(row) for row in rows)
        raise ValueError(f"{stream} expected {m} lanes of {n} words, got lengths {got}")


class Mapping:
    """Publish a descriptor only when all its lanes and scores are available."""
    def __init__(self, lanes: int) -> None:
        self.lanes = lanes
        self.total = 0
        self.rows: list[tuple[tuple[int, int], ...]] = []
        self.words: list[int] = []
        self.count = 0
        self.scores: deque[Rows] = deque()

    def configure(self, total: int) -> None:
        if self.scores or self.total != len(self.rows):
            raise ValueError("unconsumed MoE workload")
        if not 1 <= total <= 512:
            raise ValueError("invalid MoE token count")
        self.total = total
        self.count = 0
        self.words.clear()
        self.rows.clear()

    @property
    def ready(self) -> bool:
        return bool(self.total and len(self.rows) == self.total)

    def push(self, rows: tuple[tuple[tuple[int, int], ...], ...]) -> None:
        self.rows.extend(rows)
        if len(self.rows) > self.total:
            raise ValueError("excess MoE route rows")
        if not self.ready:
            return
        # Hardware keeps a LIFO token list per expert, walked in ascending
        # expert order. Each batch feeds exactly one scalar per active lane.
        table: dict[int, list[tuple[int, int]]] = {}
        for token, row in enumerate(self.rows):
            for expert, score in row:
                table.setdefault(expert, []).append((token, score))
        for expert, entries in sorted(table.items()):
            entries.reverse()
            for off in range(0, len(entries), self.lanes):
                batch = entries[off:off+self.lanes]
                self.words.append(expert | len(batch) << 16)
                for pos in range(0, len(batch), 2):
                    upper = batch[pos + 1][0] if pos + 1 < len(batch) else 0
                    self.words.append(batch[pos][0] | upper << 16)
                self.scores.append(tuple((s,) for _, s in batch))
                self.count += 1


@dataclass(slots=True)
class _Pv:
    command: Commit
    blocks: tuple[fa.QkBlock, ...]
    last: bool


class FlashEngine:
    """QK produces the P stream. Only physical AXPY results can update O and L."""
    def __init__(self) -> None:
        self.pending: deque[_Pv] = deque()
        self.state: tuple[fa.FlashState, ...] = ()
        self.results: deque[tuple[Rows, Row]] = deque()
        self.repeats = 0

    def qk(self, op: Issue, ins: Flash, scores: deque[Rows], meta: deque[Rows],
           vw1: list[deque[int]]) -> bool:
        groups = ins.dim // 64
        if not scores or len(meta) < groups:
            return False
        rows = scores.popleft()
        n = len(rows[0])
        check_rows(rows, op.m, n, "QK DOT")
        scales = [meta.popleft() for _ in range(groups)]
        for s in scales:
            check_rows(s, op.m, n, "V scales")
        blocks = tuple(fa.block_result(r, ins.dim, [s[i] for s in scales], visible=ins.visible(i, n))
                       for i, r in enumerate(rows))
        for i, block in enumerate(blocks):
            vw1[i].extend(block.p_stream)
        self.repeats += 1
        self.pending.append(_Pv(op.cmd, blocks, ins.last and self.repeats == ins.repeat))
        if self.repeats == ins.repeat:
            self.repeats = 0
        return True

    def pv(self, z: deque[Rows]) -> bool:
        if not self.pending:
            return False
        x = self.pending[0]
        m, dim = len(x.blocks), x.blocks[0].head_dim
        if len(z) < dim // 128:
            return False
        partials = [z.popleft() for _ in range(dim // 128)]
        for p in partials:
            check_rows(p, m, 128, "PV")
        if not self.state:
            self.state = (fa.FlashState.zero(dim),) * m
        if len(self.state) != m:
            raise ValueError("active lanes changed within the FA row")
        self.state = tuple(self.state[i].update(b, tuple(c for part in partials for c in part[i]))
                           for i, b in enumerate(x.blocks))
        if x.last:
            self.results.append((tuple(s.outputs for s in self.state), tuple(s.row_factor for s in self.state)))
            self.state = ()
        self.pending.popleft()
        return True


_FRAME = struct.Struct(f"<{la.STATE_WORDS}Q")


@dataclass(slots=True)
class Admission:
    cmd: Commit
    heads: int
    m: int


class Recurrence:
    """State enters lane zero, visits each active lane, and exits at the tail."""
    def __init__(self) -> None:
        self.admissions: deque[Admission] = deque()
        self.inputs = bytearray()
        self.outputs = bytearray()
        self.operands: list[list[int]] = []
        self.heads: Heads | None = None
        self.events = 0

    def admit(self, command: Commit) -> None:
        if command.word >> 16:
            raise ValueError("this device executes the tail-write LA ABI, not snapshots")
        heads = (command.word >> 8 & 255) + 1
        if heads % 2:
            raise ValueError("expected complete LA head pairs")
        self.admissions.append(Admission(command, heads, (command.word & 255) + 1))

    def add(self, operands: Rows) -> None:
        if not self.operands:
            self.operands = [[] for _ in operands]
        for row, incoming in zip(self.operands, operands, strict=True):
            row.extend(incoming)
            if len(row) > la.PAIR_WORDS:
                raise ValueError("LA packet exceeds 516 operands")

    def book(self, heads: Heads) -> None:
        # The W1 destination fifo becomes available when the pair writes back.
        # DONE bits remain latched until BAR, and may still belong to the
        # preceding pair while the next set of destinations is admitted.
        if self.heads is not None:
            raise ValueError("overlapping LA reservations")
        first, second = heads.cores
        if any(x + la.DIM > 4096 for x in heads.cores) or abs(first - second) < la.DIM:
            raise ValueError("overlapping or out of range LA core slots")
        self.heads = heads

    def progress(self, lanes: list[LaneState]) -> bool:
        size = 2 * _FRAME.size
        if not (self.admissions and self.heads and len(self.inputs) >= size and self.operands
                and all(len(row) == la.PAIR_WORDS for row in self.operands)):
            return False
        if self.events:
            raise ValueError("LA writeback would overwrite an unconsumed core event")
        admission = self.admissions[0]
        if admission.m != len(self.operands):
            raise ValueError("LA lane count differs from the frame admission")
        states = (la.HeadState.from_words(_FRAME.unpack_from(self.inputs)),
                  la.HeadState.from_words(_FRAME.unpack_from(self.inputs, _FRAME.size)))
        del self.inputs[:size]
        for i, operands in enumerate(self.operands):
            result = la.pair_step(states, operands)
            states = result[0].state, result[1].state
            for base, head in zip(self.heads.cores, result, strict=True):
                lanes[i].vrf.update(enumerate(head.output, base))
        for state in states:
            self.outputs.extend(_FRAME.pack(*state.words()))
        self.events = 0x180
        self.heads = None
        self.operands.clear()
        admission.heads -= 2
        if admission.heads == 0:
            self.admissions.popleft()
        return True
