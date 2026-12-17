"""Specialize the dynamic gather → expert → scatter loop without unrolling routes."""
from __future__ import annotations
from dataclasses import dataclass

from ..backend.errors import LoweringError
from ..ir.cmd import Kind, Reg, Slot, Value, Word, choose, val
from ..ir.tile import TileIR
from ..kernels import vpu
from ..kernels.actbuf import Context as C
from ..machine import MachineInstance
from .alloc_sync import Bank, Region, allocate, lifetime
from .expert import down, up
from .image import wbytes
from .interleave import Event, ReadStream, interleave
from .micro import Streams, Wait
from .policy import SchedulePolicy
from .target import Geometry


@dataclass(frozen=True, slots=True)
class Batch:
    header: Word
    lo: Word
    hi: Word

    @property
    def count(self) -> Word:
        return self.header >> 16

    def lane(self, i: Word) -> Word:
        return (choose(i<2, self.lo, self.hi) >> ((i%2)*16)) & 65535

    def same_lanes(self, other: Batch) -> Word:
        return self.count.eq(other.count) & self.lo.eq(other.lo) & self.hi.eq(other.hi)


def _next(s: Streams, pos: Word) -> Batch:
    header = s.read(Reg.TABLE, pos)
    count = s.let(header >> 16)
    with s.when(count.eq(0) | (count>4)):
        s.ret(1)
    lo = s.read(Reg.TABLE, pos+1)
    hi = s.let(0)
    with s.when(count > 2):
        s.set(hi, s.read(Reg.TABLE, pos+2))
    s.set(pos, pos+1+(count+1)//2)
    # Ignore the unspecified high half of the last word for odd-sized batches.
    return Batch(header, s.let(choose(count.eq(1), lo & 65535, lo)),
                 s.let(choose(count.eq(3), hi & 65535, hi)))


def _ready(s: Streams) -> Word:
    status = s.let(0)
    with s.until(status & 1):
        s.set(status, s.read(Reg.MOE_STATUS))
        with s.when(status & 2):
            s.ret(1)
    return s.read(Reg.MOE_COUNT)


def experts(s: Streams, g: Geometry, tiles: TileIR, machine: MachineInstance, p: SchedulePolicy) -> None:
    plans = {e.i: e for e in tiles.experts}
    h, a = g.hidden, s.layout
    e = plans[g.inter]
    up(s, e, "expert", p, tiles.tile(f"ug{e.i}"))
    if g.shared and g.shared != g.inter:
        up(s, plans[g.shared], "shared", p, tiles.tile(f"ug{g.shared}"))
    if not g.experts:
        with s.function("dense", "@base x ticket rows") as (base, x, ticket, rows):
            ug = s.let(base+a["MOE_OFF_EXPERTS"])
            # The two mixer exits are the only sources of X. Resolve both
            # placements now, keeping a runtime branch only if they differ.
            ax = g.activation(g.wo, machine.core)
            lx = g.activation(g.out_k, machine.core) if g.keys else ax
            am = g.mid(ax, g.inter, machine.core)
            lm = g.mid(lx, g.inter, machine.core)
            mid = val(am) if am == lm else s.let(choose(x.eq(ax), am, lm))
            need = s.call("expert", x, mid, rows, Wait.DONE, C.VW0, ticket, ug)
            down(s, e, p, mid, rows, need, ug+e.up_bytes)
            s.lane(vpu.residual(h))
        return

    blk = (h//8-1).bit_length()
    chase = Wait.CHASE if p.chase else Wait.DONE
    stream = p.stream_indices and machine.engines.moe.incremental_count
    with s.function("router", "@base x ticket rows") as (base, x, ticket, rows), s.at("route"):
        s.weights(base+a["MOE_OFF_ROUTER"], h, g.experts, wide=a.profile.wide_router)
        s.put(Reg.MASK, rows-1)
        s.dot(x, h, g.experts, rows, ticket, chase, wide=a.profile.wide_router)
        s.lane(tiles.shared_lane("topk", "DECODE_EXPERTS", "PUBLISH"))
        if g.shared:
            s.fetch(Kind.WPACK, base+a["MOE_OFF_GATE"], h//512*1152, 3)
            s.dot(x, h, 1, rows, 0, Wait.NONE, C.LD)
            s.lane(vpu.shared_gate())

    def address(base: Word, header: Word) -> Word:
        return base+a["MOE_OFF_EXPERTS"]+(header & 65535)*a["MOE_EXPERT_STRIDE"]

    def project(x: Word, ug: Word, rows: Value, *, shared: bool) -> None:
        plan = plans[g.shared] if shared else e
        name = "shared" if plan.i != e.i else "expert"
        need = s.call(name, x, x+h, rows, Wait.NONE, 0, 0, ug)
        down(s, plan, p, x+h, val(rows), need, ug+plan.up_bytes)

    with s.function("decode", "@base x ticket", result=32) as (base, x, ticket):
        s.put(Reg.MOE, 1)
        s.call("router", base, x, ticket, 1)
        if g.shared:
            project(x, base+a["MOE_OFF_SHARED"], 1, shared=True)
            s.lane(vpu.expert_accumulate(h, shared=True))
        pos = s.let(0, "cursor")
        issued = s.let(0)
        ready = s.let(0)
        with s.until(ready), s.at("poll"):
            if stream:
                status = s.read(Reg.MOE_STATUS)
                with s.when(status & 2):
                    s.ret(1)
                # READY must be sampled before COUNT, including the last poll.
                s.set(ready, status & 1)
                count = s.read(Reg.MOE_COUNT)
            else:
                count = _ready(s)
                s.set(ready, 1)
            with s.loop(count, issued):
                header = s.read(Reg.TABLE, pos)
                s.set(pos, pos+1+((header>>16)+1)//2)
                project(x, address(base, header), 1, shared=False)
                s.lane(vpu.expert_accumulate(h))
            s.set(issued, count)
        s.ret((s.read(Reg.MOE_STATUS) >> 1) & 1)

    hid, xpool = s.base("DDR_HID_BASE"), s.base("DDR_XROWS_BASE")
    drain = tiles.tile("DRAIN")
    depth = drain.pipeline.depth
    # The last publish's accumulator may survive the first gather + up.
    # Subsequent gathers rotate without overwriting an input still on GEMM.
    gathers = [i for i, t in enumerate(drain.tasks) if t.opcode == "dram.read_token_at"]
    dots = [i for i, t in enumerate(drain.tasks) if t.opcode == "gemm.dot"]
    scatters = [i for i, t in enumerate(drain.tasks) if t.opcode == "dram.write_token_at"]
    x_start, x_end = lifetime(drain, gathers)
    mid_life = lifetime(drain, dots)
    _, acc_end = lifetime(drain, scatters)
    # All rotating X copies have a common reservation across the pipeline.
    # The accumulator can already hold an unpublished row on entry.
    span = drain.pipeline.ii * (depth - 1)
    coords = allocate((
        Region("acc", Bank.ACT, drain.output("partial_e9").width, 0, acc_end+span, alignment=8),
        *(Region(f"x{i}", Bank.ACT, h, x_start, x_end+span, qact=True, dma=True) for i in range(depth)),
        Region("mid", Bank.ACT, g.inter, *mid_life, qact=True),
    ), {Bank.ACT: machine.core.addressable_act}, scale_elements=machine.core.scale_elements)
    acc_base, mid_base = coords["acc"], coords["mid"]
    defer = p.defer_store and depth == 2

    def accumulate(rows: Word, src: Value, need: Word, shared: bool) -> Word:
        s.act(C.VR, acc_base, h, rows, wait=Wait.DONE, src=src, need=need)
        sums = s.push(acc_base, h, rows, 0)
        # Even on the no-store path every expert is rounded to the pool format.
        s.lane(vpu.expert_accumulate(h, shared=True, prefill=True) if shared else drain.lane("partial_e9"))
        return sums

    def store(rows: Word, dest: Word, sums: Word) -> None:
        s.act(C.ST, acc_base, h, rows, wait=Wait.DONE, src=C.VW0, need=sums, blk=blk)
        s.dma(dest, rows*2*h, write=True)

    with s.function("publish", "@base x ticket first rows total") as args:
        base, x, ticket, first, rows, total = args
        s.put(Reg.MASK, rows-1)
        sums = s.push(acc_base, h, rows, 0)
        s.lane(vpu.publish(h))
        # The router also pops ACT. A blocked scatter must never prevent
        # it from issuing the projection that makes forward progress.
        with s.window() as route:
            with s.bundle(route):
                s.call("router", base, x, ticket, rows)
            with s.bundle(route, blocking=True), s.loop(rows, name="lane") as i, s.at("store.x"):
                s.act(C.ST, x, h, i+1, wait=Wait.DONE, src=C.VW0, need=ticket, scale=1, mode=2)
                s.dma(xpool+(first+i)*a["MOE_XROW"], a["MOE_QROW"], write=True)
        if g.shared:
            project(x, base+a["MOE_OFF_SHARED"], rows, shared=True)
            sums = accumulate(rows, C.VW0, sums, True)
        if defer:
            with s.when((first+rows).eq(total)):
                s.set(s.slot(Slot.PENDING), sums)
                s.set(s.slot(Slot.LAST_BASE), hid+first*2*h)
                s.set(s.slot(Slot.LAST_ROWS), rows)
            with s.otherwise():
                store(rows, hid+first*2*h, sums)
        else:
            store(rows, hid+first*2*h, sums)
        s.put(Reg.FENCE, 0)

    def gather(batch: Batch, base: Word, is_x: bool) -> Word:
        s.act(C.LD, base, h, batch.count, scale=int(is_x), blk=0 if is_x else blk)
        s.put(Reg.RD_ROUTE, Kind.ACT)
        with s.loop(batch.count) as lane:
            token = batch.lane(lane)
            s.dma(xpool+token*a["MOE_XROW"] if is_x else hid+token*2*h, a["MOE_QROW"] if is_x else 2*h)
        return s.bump(Slot.LD, snapshot=True)

    # Each integer K round exactly covers one E6M9 accumulator row scaled
    # by the ratio of WPACK beats to ACT rows. Keep one such round for startup.
    first_round = wbytes(64, h)
    beat = p.psum_beats*128
    mix = interleave(ReadStream(e.down_bytes, 2176, machine.core.wkv_beats*128, 128,
                                startup_prefix=first_round),
                     ReadStream(h*2, 128, 2*beat, 8, Event.VISIBLE, Event.ACT_READ),
                     machine.platform.read_bytes_per_cycle, packs=p.psum_beats)
    row_mix = mix.loop(Event.VISIBLE, Event.ACT_READ)
    if row_mix.aux_tail or row_mix.turns * row_mix.burst != row_mix.fast_prefix:
        raise LoweringError("partial sum and weight streams disagree on K round")
    # The same transfer pattern repeats once per dynamically selected lane.
    # A whole unstriped K round must remain available at startup.
    max_lanes = 1 + row_mix.fast_tail // (row_mix.turns * row_mix.burst)
    with s.function("drain", "@base", result=32) as (base,):
        batches = _ready(s)
        with s.when(batches.eq(0)):
            s.ret(1)
        pos = s.let(0)
        batch = _next(s, pos)
        xg = s.let(coords["x0"])
        loaded = gather(batch, xg, True)
        mid = s.call("expert", xg, mid_base, batch.count, Wait.DONE, C.LD, loaded, address(base, batch.header))
        if defer:
            store(s.slot(Slot.LAST_ROWS), s.slot(Slot.LAST_BASE), s.slot(Slot.PENDING))
        src, need = s.let(C.LD), s.let(0)
        with s.loop(batches, name="batch") as j:
            n = s.let(batch.count)
            down_addr = s.let(address(base, batch.header)+e.up_bytes)
            striped = s.let(src.eq(C.LD) & (n <= max_lanes)) if p.interleave else val(0)
            prefix = s.let(choose(striped, row_mix.fast_prefix, e.down_bytes))
            s.fetch(Kind.WPACK, down_addr, prefix, 4)
            s.dot(mid_base, g.inter, h, n, mid, chase)
            with s.when(src.eq(C.LD)), s.at("psum"):
                s.put(Reg.FENCE, 0)
                with s.when(striped):
                    s.act(C.LD, acc_base, h, n, blk=blk)
                    cursor = s.let(prefix)
                    with s.loop(n) as lane:
                        row = s.let(hid+batch.lane(lane)*2*h)
                        with s.loop(row_mix.turns * row_mix.chunk, step=row_mix.chunk) as off:
                            row_mix.issue(s, down_addr+cursor, Kind.ACT, row+off)
                            s.set(cursor, cursor+row_mix.burst)
                    with s.when(cursor < e.down_bytes):
                        s.fetch(Kind.WPACK, down_addr+cursor, e.down_bytes-cursor, 4)
                    s.set(need, s.bump(Slot.LD))
                with s.otherwise():
                    s.set(need, gather(batch, val(acc_base), False))
            with s.at("partial_e9"):
                sums = accumulate(n, src, need, False)
            old = Batch(s.let(batch.header), s.let(batch.lo), s.let(batch.hi))
            s.set(src, C.LD)

            def scatter() -> None:
                with s.loop(n, name="lane") as lane, s.at("scatter"):
                    s.act(C.ST, acc_base, h, lane+1, need=sums, wait=Wait.DONE, src=C.VW0, mode=2)
                    s.dma(hid+old.lane(lane)*2*h, 2*h, write=True)

            if depth == 1:
                scatter()
                s.put(Reg.FENCE, 0)
            with s.when(j+1 < batches):
                following = _next(s, pos)
                same = s.let(old.same_lanes(following) if p.reuse_lanes and depth > 1 else 0, "same")
                s.set(batch.header, following.header)
                s.set(batch.lo, following.lo)
                s.set(batch.hi, following.hi)
                ld = s.let(0)
                with s.when(same):
                    s.set(src, C.VW0)
                    s.set(need, sums)
                with s.otherwise():
                    if depth > 1:
                        s.set(xg, coords["x0"] + coords["x1"] - xg)
                    s.set(ld, gather(batch, xg, True))
                s.set(mid, s.call("expert", xg, mid_base, batch.count, choose(same, 0, Wait.DONE),
                                  C.LD, ld, address(base, batch.header)))
            if depth > 1:
                with s.when(src.eq(C.LD)):
                    scatter()
        s.put(Reg.FENCE, 0)
        s.ret((s.read(Reg.MOE_STATUS)>>1) & 1)
