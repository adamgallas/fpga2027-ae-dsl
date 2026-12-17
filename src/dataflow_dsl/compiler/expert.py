"""L1 expert site to engine streams, standalone or outlined inside a model."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
import struct

from ..backend.errors import LoweringError
from ..ir.cmd import CmdIR, Kind, Origin, Reg, Slot, Word
from ..ir.engine import EngineIR
from ..ir.nodes import SemanticProgram
from ..ir.tile import Tile, TileIR
from ..kernels import ExpertPlan, find_experts, vpu
from ..kernels.actbuf import Context as C
from ..machine import MachineInstance, Requirements, WeightFormat
from ..numeric.gemm import Activation
from ..numeric.ffn import ExpertWeights
from .alloc_sync import Bank, Region, allocate, lifetime
from .image import ImageLayoutPlan, align
from .issue import schedule
from .dataflow import Dataflow
from .lower_tile import mlp_tasks
from .micro import Streams, Wait
from .pipeline import pipeline
from .policy import Opt, SchedulePolicy
from .transforms import split_expert


def boot(s: Streams) -> None:
    with s.function("init"):
        s.put(Reg.RD_HI, 0)
        s.put(Reg.WR_HI, 0)
        s.put(Reg.WR_ROUTE, 0)


def guard(s: Streams, req: Requirements) -> None:
    mask, exact, depth = req.hw_params_guard
    value = s.read(Reg.PARAMS)
    mismatch = (value & mask).ne(exact)
    if depth:
        mismatch = mismatch | (((value >> 16) & 15) < depth)
    with s.when(mismatch):
        s.ret(8)


def up(s: Streams, plan: ExpertPlan, name: str, policy: SchedulePolicy, tile: Tile) -> None:
    """One producer ticket spans all N tiles, including a final short tile."""
    h, i = plan.h, plan.i
    with s.function(name, "x mid rows wait src need @ug", result=32) as args:
        x, mid, rows, wait, src, need, ug = args
        s.put(Reg.MASK, rows-1)
        ready = s.push(mid, i, rows)
        first = plan.tiles[0]
        ops = {}
        for t in tile.tasks:
            if t.lane is not None and t.output is not None:
                producer, = (tile.tasks[j] for j in t.inputs if tile.tasks[j].name == "dot")
                if producer.output is None or producer.output.width != 2*t.output.width:
                    raise LoweringError("inconsistent UG slice and activation")
                ops[t.output.width] = producer.output.width, t.lane
        def part(addr: Word, width: int) -> None:
            columns, lane = ops[width]
            beats = (columns + 3) // 4
            with s.window() as win:
                with s.bundle(win), s.at("weights"):
                    s.weights(addr, h, columns)
                with s.bundle(win, takes=beats), s.at("swiglu"):
                    s.lane(lane)
                with s.bundle(win, produces=beats), s.at("project"):
                    s.dot(x, h, columns, rows, need, wait, src)
        full, tail = divmod(i, first.width)
        # Issue the first WPACK before invariant consumer setup. Sticky
        # elimination can reuse that setup in the remaining counted loop.
        peel = policy.peel_first_ug and full > 1
        if peel:
            part(ug, first.width)
        with s.loop(full, int(peel), name="part") as part_index:
            part(ug + part_index * first.size, first.width)
        if tail:
            part(ug + full*first.size, tail)
        s.ret(ready)


def down(s: Streams, plan: ExpertPlan, policy: SchedulePolicy, mid: Word, rows: Word,
         ticket: Word, address: Word) -> None:
    with s.at("down"):
        s.weights(address, plan.i, plan.h)
        s.dot(mid, plan.i, plan.h, rows, ticket, Wait.CHASE if policy.chase else Wait.DONE)


@dataclass(frozen=True, slots=True)
class ExpertArtifact:
    tiles: TileIR
    engines: EngineIR
    commands: CmdIR
    policy: SchedulePolicy

    @property
    def plan(self) -> ExpertPlan:
        return self.tiles.experts[0]

    def image(self, rows: Sequence[Activation], weights: ExpertWeights) -> bytearray:
        a, e = self.commands.layout, self.plan
        if (not 1 <= len(rows) <= 4 or any(len(x.codes) != e.h for x in rows)
                or weights.down.k != e.i or weights.down.n != e.h):
            raise ValueError("expert inputs disagree with the lowered site")
        data = bytearray(a["DDR_END"] - a["DDR_BASE"])
        for field, payload in (
            ("ACT", b"".join(x.packed() for x in rows)),
            ("UG", e.repack(weights.gate_up.packed())),
            ("DOWN", weights.down.packed()),
        ):
            off = a[field]-a["DDR_BASE"]
            data[off:off+len(payload)] = payload
        return data

    def run_bitexact(self, rows: Sequence[Activation], weights: ExpertWeights) -> tuple[tuple[int, ...], ...]:
        """system/mlp test outlet: the low 16 bits of the widened E6M11 T_PASS."""
        from ..backend.bitexact import CmdExec
        from ..backend.interpreter import Interpreter
        image = self.image(rows, weights)
        a = self.commands.layout
        base = a["DDR_BASE"]
        dev = CmdExec(lambda addr, n: bytes(image[addr-base:addr-base+n]), machine=self.commands.machine)
        result = Interpreter(self.commands, dev).run([0]*len(rows))
        if result.status:
            raise LoweringError("MLP command request rejected")
        dev.finish()
        if dev.faults:
            raise LoweringError(f"MLP VPU faults {dev.faults}")
        return tuple(struct.iter_unpack(f"<{self.plan.h}H", dev.memory.read(a["OUT"], len(rows)*self.plan.h*2)))


def compile_expert(program: SemanticProgram, *, parts: int | None = None, opt: Opt | int = Opt.O2,
                   machine: MachineInstance | None = None, base: int = 0x10000) -> ExpertArtifact:
    sites = find_experts(program)
    if len(sites) != 1:
        raise LoweringError("expected one fused MLP region")
    site = sites[0]
    p = SchedulePolicy.for_opt(opt)
    if parts is None and p.opt == Opt.O3:
        from .autotune import tune_expert
        return tune_expert(program, machine or MachineInstance(), site.i, base)
    if parts is None:
        minimum = 1 if p.opt == Opt.O0 or site.i < 128 else 2
        parts = next((d for d in range(minimum, site.i//64+1)
                      if site.i % (d*64) == 0 and site.i//d <= 1024), None)
        if parts is None:
            raise LoweringError("intermediate cannot be tiled on whole quantization groups", site.activation.loc)
    machine = machine or MachineInstance()
    e = split_expert(site, parts, vrf=0, act_elements=machine.core.addressable_act)
    h, i = e.h, e.i
    if base % 128 or base < 0 or base >= 1 << 40 or h % 512:
        raise ValueError("expected 128-byte aligned image and complete QACT transfer groups")
    req = Requirements(table_hash=machine.vpu.table_hash, weight_formats=frozenset({WeightFormat.INT4}),
                       vrf_elements=e.tile,
                       act_elements=h+i, scale_elements=(h+i)//64, dot_beats=max(h, e.tile*2)//4)
    machine.require(req)
    tasks = mlp_tasks(e, Dataflow(program), machine)
    tile = Tile(Origin("expert", tuple(o.id for o in site.operations), site.activation.loc), tasks,
                pipeline(tasks, i, e.tile, p))
    # The final down result cannot reach VW0 before its DOT, which follows
    # all gate/up DOTs on the same FIFO. X is dead by then. Keep the entire
    # intermediate reserved from the first projection through the down read.
    inputs = lifetime(tile, (j for j, t in enumerate(tasks) if t.name == "gate_up"))
    middle = lifetime(tile, (j for j, t in enumerate(tasks) if t.name in ("dot", "swiglu")))
    result = lifetime(tile, (j for j, t in enumerate(tasks) if t.name == "down"))
    coords = allocate((
        Region("x", Bank.ACT, h, *inputs, qact=True, dma=True),
        Region("mid", Bank.ACT, i, *middle, qact=True),
        Region("out", Bank.ACT, h, *result, alignment=8),
    ), {Bank.ACT: machine.core.addressable_act}, scale_elements=machine.core.scale_elements)
    qrow = 2*h + h//32
    ug = align(base + 4*qrow)
    output = ug + e.up_bytes + e.down_bytes
    layout = ImageLayoutPlan(tuple(dict(DDR_BASE=base, ACT=base, UG=ug, DOWN=ug+e.up_bytes,
                                        OUT=output, DDR_END=output+8*h).items()), e.tile, 0)
    s = Streams(layout, machine.vpu)
    boot(s)
    up(s, e, "expert_up", p, tile)
    with s.function("request", result=32), s.at("expert", tile.origin):
        guard(s, req)
        rows = s.read(3, host=True)
        with s.when(rows.eq(0) | (rows > machine.core.m)):
            s.ret(2)
        s.act(C.LD, coords["x"], h, rows, scale=1)
        ld = s.bump(Slot.LD)
        s.fetch(Kind.ACT, base, rows*qrow)
        mid = s.call("expert_up", coords["x"], coords["mid"], rows, Wait.DONE, C.LD, ld, ug)
        down(s, e, p, s.addr(coords["mid"]).cast(32), rows, mid, s.base("DOWN"))
        ticket = s.push(coords["out"], h, rows, 0)
        s.lane(vpu.logits(h))
        s.act(C.ST, coords["out"], h, rows, need=ticket, src=C.VW0, wait=Wait.DONE, blk=(h//8-1).bit_length())
        s.dma(output, rows*2*h, write=True)
        s.put(Reg.FENCE, 0)
        s.ret()
    graph = s.graph()
    return ExpertArtifact(TileIR((tile,), (e,)), graph, schedule(graph, layout, machine, req, p), p)
