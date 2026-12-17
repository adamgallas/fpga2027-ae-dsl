"""Match the QK/PV producer-consumer pipeline and allocate its physical rows."""

from __future__ import annotations

from dataclasses import dataclass

from ..backend.errors import LoweringError
from ..ir import nodes as ir
from ..ir.expr import Expr, const, key, minimum
from ..machine.core import CoreSkeleton
from .alloc_sync import Bank, Region, allocate
from .schedule import Entry, Step, attrs_of, kernels
from .target import Geometry


@dataclass(frozen=True, slots=True)
class FlashLayout:
    """ActBuf bases in elements, MetaBuf slots in rows of 4*D entries."""

    q: int
    p: int
    p_stride: int
    output: int
    gamma: int
    norm: int
    slots: int
    ahead: int
    groups: int

    @classmethod
    def allocate(cls, g: Geometry, core: CoreSkeleton = CoreSkeleton()) -> FlashLayout:
        # The score and replay streams have different access counts. A new
        # K can be admitted before the previous V only with spare P and VS.
        groups = g.head // 64
        # K/V scratch aliases the final head row. Q can be two independent
        # rows or one Q plus a distributed gate. P reserves full 256-token
        # ILV columns even if only a partial block is live at runtime.
        column = Region("p", Bank.ACT, 256, 1, 2, alignment=8, ilv_columns=groups)
        stride = max(area.stop for area in column.footprint(0))
        regs = allocate((
            Region("heads", Bank.ACT, g.wo, 0, 3, qact=True),
            Region("x", Bank.ACT, g.hidden, 0, 3, qact=True),
            Region("q", Bank.ACT, 2 * g.head, 1, 2, qact=True),
            column,
        ), {Bank.ACT: core.addressable_act}, scale_elements=core.scale_elements)
        q, p = regs["q"], regs["p"]
        gamma = 8192 - g.hidden
        slots = 2 if g.head == 512 else 3
        span = (2 if g.attn_gate else 3) * g.head + 4 * g.rotation + slots * stride
        if span > gamma:
            raise LoweringError("FA workspace cannot hold one complete block")
        norm = g.hidden if g.hidden + span <= gamma else 0
        ahead = int(slots >= 3 and p + 2 * stride <= core.addressable_act)
        output = 2048 + (2 if g.head == 512 else 4) * g.head
        if not g.attn_gate:
            # At D512 the Q row is dead by the FA drain, while unity is live.
            output = 2048 if g.head == 512 else 2048 + 3 * g.head
        return cls(q, p, stride, output, gamma, norm, slots, ahead, groups)


def check_flash(entry: Entry, ops: dict[str, ir.Operation], roles: dict[str, str]) -> None:
    """Prove the carry, warmup and final drain cover the same causal keys."""
    loops: dict[str, ir.For] = {}

    def visit(b: ir.Block) -> None:
        for n in b.statements:
            if isinstance(n, ir.For):
                loops[n.variable.id] = n
                visit(n.body)
            elif isinstance(n, (ir.Call, ir.OnArrival)):
                visit(n.body)
            elif isinstance(n, ir.If):
                visit(n.then_body)
                visit(n.else_body)

    visit(entry.program.body)

    def same(a: tuple[Expr, ...], b: tuple[Expr, ...], op: ir.Operation) -> None:
        if tuple(map(key, a)) != tuple(map(key, b)):
            raise LoweringError(f"{op.kind} violates the causal QK/PV schedule", op.loc)

    for k in kernels(entry.body):
        if k.step not in (Step.APPEND, Step.ATTENTION):
            continue
        _, pos, end = k.args
        body = [ops[oid] for oid in k.origins]
        cache = [op for op in body if op.kind == "dram.write_cache"]
        first = attrs_of(cache[0], ir.RangeAttrs)
        addresses = first.resource.indices
        for op in body:
            if op.kind in ("dram.read_rope", "dram.write_cache"):
                interval = attrs_of(op, ir.RangeAttrs)
                same((interval.begin, interval.end), (pos, end), op)
        if k.step == Step.APPEND:
            continue

        masks = [op for op in body if op.kind == "vpu.online_softmax"]
        reads = [op for op in body if op.kind == "dram.read_cache"]
        if len(masks) != 2 or len(reads) != 4:
            raise LoweringError("unmatched QK/PV warmup or drain", k.loc)
        # The second score range is the pipelined loop, identified by the
        # producer of its start coordinate, independent of loop labels.
        block = entry.program.hardware.bk
        start = attrs_of(reads[1], ir.RangeAttrs).begin
        loop = loops.get(start.symbol or "")
        if loop is None:
            raise LoweringError("missing QK/PV carry loop", k.loc)
        same((loop.begin, loop.end, loop.step), (const(block), end, const(block)), reads[1])
        ranges = (
            (const(0), minimum(block, end)),
            (start, minimum(start + block, end)),
            (start - block, start),
            (end - ((end - 1) % block + 1), end),
        )
        for i, (read, (begin, stop)) in enumerate(zip(reads, ranges, strict=True)):
            a = attrs_of(read, ir.RangeAttrs)
            same(a.resource.indices, addresses, read)
            if roles.get(a.resource.resource) != ("key" if i < 2 else "value"):
                raise LoweringError("QK/PV order lacks a matching physical schedule", read.loc)
            same((a.begin, a.end), (begin, stop), read)
            if i < 2:
                m = attrs_of(masks[i], ir.CausalSoftmaxAttrs)
                same((m.q_begin, m.q_end, m.key_begin, m.key_end), (pos, end, begin, stop), masks[i])
