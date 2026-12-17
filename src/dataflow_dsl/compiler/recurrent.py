"""Pair-pipelined projection, recurrence and output stream lowering."""
from __future__ import annotations

from dataclasses import replace

from ..ir.cmd import Kind, Reg, Slot, Word, choose
from ..ir.expr import Symbol
from ..ir.tile import Tile
from ..ir.vpu import Event as Barrier, P
from ..kernels import vpu
from ..kernels.actbuf import Context as C
from ..machine import MachineInstance, instructions
from .alloc_sync import Bank, Region, allocate, check_ticket, lifetime
from .image import wbytes, narrow
from .interleave import Event, ReadStream, interleave, safe_prefix
from .micro import Streams, Wait
from .policy import SchedulePolicy
from .residual import ResidualRead, initial_norm
from .target import Geometry


def _sym(name: str) -> Symbol:
    return Symbol(name, name)


def recurrent(s: Streams, g: Geometry, tile: Tile, machine: MachineInstance, p: SchedulePolicy) -> None:
    h, d, k = g.hidden, 128, g.out_k
    a = s.layout
    piped = bool(tile.pipeline.ahead)
    beta, alpha = tile.output("beta"), tile.output("alpha")
    conv_width = tile.output("conv4").width
    bank_width = tile.output("qkvz").width
    heads_per_pair = bank_width // d
    history = a["GDN_HIST_BYTES"] // 2
    convolutions = conv_width // d
    taps_width = history + d
    # VRF_H is the cross-layer residual half of the shared register ABI.
    # Pair scratch is live across asynchronous LA completion. Both norms
    # can reuse that address space on opposite sides of the pair loop.
    norm_life = lifetime(tile, (i for i, t in enumerate(tile.tasks)
                                if t.opcode.startswith("vpu.rmsnorm") and t.name != "norm_gate"))
    body = {"conv4", "qkvz", "beta", "alpha", "recurrence", "norm_gate"}
    pair = lifetime(tile, (i for i, t in enumerate(tile.tasks) if t.name in body or t.opcode == "gemm.dot"))
    begin, end = 0, pair[1] + 1
    regs = allocate((
        Region("h", Bank.VRF, 2048, begin, end),
        Region("n1", Bank.VRF, h, *norm_life),
        Region("hist", Bank.VRF, history, *pair),
        Region("y", Bank.VRF, conv_width, *pair),
        Region("z", Bank.VRF, bank_width * tile.pipeline.depth, *pair),
        Region("core", Bank.VRF, tile.output("recurrence").width, *pair),
        Region("tmp", Bank.VRF, tile.output("norm_gate").width, *pair),
        Region("bc", Bank.VRF, beta.width * 2, *pair),
        Region("xa", Bank.VRF, alpha.width, *pair),
        Region("n2", Bank.VRF, h, end, end),
        Region("heads", Bank.ACT, k, pair[0], end, qact=True),
        Region("x", Bank.ACT, h, begin, end, qact=True),
        Region("hist_store", Bank.ACT, convolutions * history, *pair, alignment=8),
        Region("gamma", Bank.META, h, begin, end, alignment=8),
        Region("table", Bank.META, d + 64, begin, pair[1], alignment=8),
        Region("taps", Bank.META, convolutions * (history + taps_width), *pair, alignment=8),
    ), {Bank.VRF: machine.core.vrf_elements, Bank.ACT: machine.core.addressable_act,
        Bank.META: machine.core.meta_elements}, scale_elements=machine.core.scale_elements)
    y, z, core, tmp, bc, xa = (regs[n] for n in ("y", "z", "core", "tmp", "bc", "xa"))
    x_base, head_base = regs["x"], regs["heads"]
    # Bias reads only occur every other pair, before the pair's eight wide pushes.
    check_ticket(max(0, (g.keys - 2)*8), 0)
    packet = wbytes(h, d)
    state_bytes = a["GDN_STATE_BYTES"]
    fast = ReadStream(packet * (convolutions + heads_per_pair), 2176, 128 * machine.core.wkv_beats, 128)
    aux = ReadStream(heads_per_pair * state_bytes, 128, machine.engines.la.statebuf_bytes, 8,
                     Event.ADMISSION, Event.CORE_BARRIER)
    slices = None if p.state_slices is None else heads_per_pair * p.state_slices
    bw = machine.platform.read_bytes_per_cycle
    project = interleave(fast, aux, bw, slices=slices, packs=p.weight_packs, frame_bytes=packet,
                         prime=True).loop(Event.ADMISSION, Event.CORE_BARRIER)
    chunk = project.aux_prefix
    overlap = piped and p.interleave
    chase = Wait.CHASE if p.chase else Wait.DONE
    cursor, left = s.slot(Slot.STATE_ADDR), s.slot(Slot.STATE_LEFT)
    # Sharing the cursor across outlined functions keeps the CPU register
    # pressure bounded even for 40-bit addresses. The call tree is nonrecursive.
    def advance() -> None:
        s.set(cursor, cursor + chunk)
        s.set(left, left - 1)

    with s.function("piece"), s.at("state.read"):
        s.fetch(Kind.STATE, cursor, chunk)
        advance()

    def drain() -> None:
        with s.until(left.eq(0)):
            s.call("piece")

    with s.function("project128", "rows @weight") as (rows, weight), s.at("dot128"):
        s.put(Reg.KN, h | d << 16)
        s.put(Reg.GEMM, rows-1)
        if overlap and project.turns:
            # A new frame may find any number of chunks pending, including
            # zero on the first pair. Coalesce its unstriped suffix.
            off = s.let(0, "issued")
            with s.until(left.eq(0) | off.eq(packet)):
                size = project.issue(s, weight+off, Kind.STATE, cursor, offset=off)
                s.set(off, off+size)
                advance()
            with s.when(off < packet):
                s.fetch(Kind.WPACK, weight+off, packet-off, 4)
        else:
            s.fetch(Kind.WPACK, weight, packet, 4)

    with s.function("conv", "rows x slot @taps @old @writeback @w") as args, s.at("conv4"):
        rows, x, slot, taps, old, writeback, w = args
        meta = s.let(regs["taps"] + slot*(history+taps_width))
        buf = s.let(regs["hist_store"] + slot*history)
        hist_ticket = s.meta(meta, history, old)
        tap_ticket = s.meta(meta+history, taps_width, taps)
        s.gamma(meta, history, 1, hist_ticket)
        with s.loop(taps_width // d) as j:
            s.gamma(meta+history+j*d, d, rows, tap_ticket)
        s.act(C.VW1, buf, history, rows, mode=2)
        hist = s.bump(Slot.VW1)
        # Keep all GEMM pops before a potentially blocking history store
        # on ACT. The independent VPU/DOT issue order is selected by pass 6.
        beats = (d + machine.core.n - 1) // machine.core.n
        with s.window() as window:
            with s.bundle(window, takes=beats):
                s.lane(vpu.conv4(d, hist=regs["hist"], y=_sym("y").expr, lane_last=_sym("last").expr),
                       y=y+slot*d, last=rows-1)
            with s.bundle(window, produces=beats):
                s.act(C.GEMM, x_base, h, rows, wait=Wait.DONE, src=C.VW0, need=x, scale=1)
                s.call("project128", rows, w)
            with s.bundle(window, after=(1,)), s.when(slot.eq(convolutions-1)):
                s.act(C.GEMM, x_base, h, rows, wait=Wait.DONE, src=C.VW0, need=x, scale=1)
            with s.bundle(window, after=(0, 2), blocking=True):
                s.act(C.ST, buf, history, rows, wait=Wait.DONE, src=C.VW1, need=hist, mode=2)
                s.dma(writeback, 2*history, write=True)

    with s.function("pair_post", "rows bank") as (rows, bank), s.at("la.post"):
        for core_index, event in enumerate((Barrier.LA_CORE0_DONE, Barrier.LA_CORE1_DONE)):
            s.gamma(regs["table"], d, rows, s.slot(Slot.WIDE))
            s.lane(vpu.gdn_post(d, core=core+core_index*d, silu_z=_sym("z").expr, scratch=tmp,
                                out=tmp, done=event), z=z+bank+core_index*d)

    with s.function("gdn", "gi rows fresh", result=32) as (gi, rows, fresh):
        base = s.let(s.base("DDR_GDN_W_BASE") + s.addr(gi)*a["GDN_LAYER_STRIDE"], "weights")
        state = s.let(s.base("DDR_GDN_ST_BASE") + s.addr(gi)*a["GDN_STATE_STRIDE"], "state")
        zero = s.base("DDR_ZERO_BASE")
        s.set(left, 0)
        s.put(Reg.MASK, rows-1)
        norm = s.meta(regs["gamma"], h, base + a["GDN_OFF_GAMMA_N1"])
        table = s.meta(regs["table"], d+64, base + a["GDN_OFF_TABLE"])
        s.gamma(regs["gamma"], h, rows, norm)
        initial_norm(s, h, scratch=regs["n1"])
        x = s.push(x_base, h, rows)
        s.put(Reg.GDN, ((g.values-1)<<8) | (rows-1))
        with s.at("beta"):
            s.fetch(Kind.WPACK, base+a["GDN_OFF_WB"], *narrow(h, beta.width))
            s.dot(x_base, h, beta.width, rows, x, chase)
            s.lane(vpu.beta(beta.width, out=bc, interleaved=True))
        heads = s.push(head_base, k, rows)
        with s.loop(g.keys, name="pair") as hk:
            first = s.let(hk*heads_per_pair)
            bank = s.let((hk % tile.pipeline.depth)*bank_width, "bank")
            with s.when((first % alpha.width).eq(0)), s.at("decay"):
                n = alpha.width
                size, log = narrow(h, n)
                s.fetch(Kind.WPACK, base+a["GDN_OFF_WA"]+(first//n)*size, size, log)
                for bias in (0, 32):
                    s.gamma(regs["table"]+d+bias+first, n, rows, table)
                s.dot(x_base, h, n, rows, x, chase)
                s.lane(vpu.log2_decay(n, scratch=xa, out=_sym("out").expr, interleaved=True),
                       out=bc+first*2+1)

            def conv(kind: str, slot: int | Word, index: Word) -> None:
                out = s.let(state+a[f"GDN_ST_OFF_HIST_{kind}"]+index*(2*history))
                s.call("conv", rows, x, slot, base+a[f"GDN_OFF_TAP_{kind}"]+index*(2*taps_width),
                       choose(fresh, zero, out), out, base+a[f"GDN_OFF_W{kind}"]+index*packet)

            conv("Q", 0, hk)
            conv("K", 1, hk)
            with s.loop(heads_per_pair) as j:
                index = s.let(first+j)
                conv("V", 2+j, index)
                vec = _sym("v").expr
                s.lane(vpu.silu(d, source=vec, out=vec), v=y+(2+j)*d)
                with s.when(j.eq(0)):
                    s.lane(vpu.silu(d, p=P.DOT, out=_sym("z").expr), z=z+bank)
                    s.act(C.GEMM, x_base, h, rows, wait=Wait.DONE, src=C.VW0, need=x, scale=1)
                s.call("project128", rows, base+a["GDN_OFF_WZ"]+index*packet)
            with s.at("la.admit"):
                for query, source in ((False, y+d), (True, y)):
                    s.lane(vpu.silu_l2(d, query=query, source=source, scratch=source))
                s.put(Reg.VPU, instructions.la_heads(core, core+d))
                with s.loop(heads_per_pair) as j:
                    s.put(Reg.VPU, instructions.la_load(y+(2+j)*d, d))
                    s.put(Reg.VPU, instructions.la_load(bc+2*(first+j), 2, scalar=True))
            if piped:
                # Specify the consumer and its remaining producer. Pass 6
                # must drain the latter before issuing any blocking BAR.
                with s.window() as pending:
                    with s.bundle(pending, blocking=True), s.when(hk):
                        s.call("pair_post", rows, bank_width-bank)
                    with s.bundle(pending):
                        drain()
            with s.at("state.write"):
                frame = s.let(state+a["GDN_ST_OFF_STATE"]+first*state_bytes)
                s.put(Reg.WR_ROUTE, 1)
                with s.loop(heads_per_pair) as j:
                    s.dma(frame+j*state_bytes, state_bytes, write=True)
                s.put(Reg.WR_ROUTE, 0)
            s.set(cursor, choose(fresh, zero, frame))
            s.set(left, aux.total_bytes//chunk)
            s.call("piece")
            s.lane(vpu.silu(d, p=P.DOT, out=_sym("z").expr), z=z+bank+d)
            if not piped:
                with s.window() as pending:
                    with s.bundle(pending, blocking=True):
                        s.call("pair_post", rows, bank)
                    with s.bundle(pending):
                        drain()
        wo = s.let(base+a["GDN_OFF_WO"])
        offset = s.let(0, "issued")
        if piped:
            if p.chase:
                s.dot(head_base, k, h, rows, heads, chase)
            prefix = wbytes(safe_prefix(head_base, k-bank_width), h)
            if overlap and p.chase and prefix:
                wo_mix = interleave(replace(fast, total_bytes=prefix), aux, bw, slices=slices,
                                    packs=p.weight_packs, prime=True).loop(Event.ADMISSION, Event.CORE_BARRIER)
                if wo_mix.turns:
                    with s.loop(wo_mix.turns), s.at("state.wo"):
                        sent = wo_mix.issue(s, wo+offset, Kind.STATE, cursor)
                        s.set(offset, offset+sent)
                        advance()
            drain()
            s.call("pair_post", rows, (g.keys-1)%tile.pipeline.depth*bank_width)
        out = g.activation(k, machine.core)
        if out != k:
            s.put(Reg.FENCE, 0)
        n2 = s.meta(regs["gamma"], h, base+a["GDN_OFF_GAMMA_N2"])
        s.gamma(regs["gamma"], h, rows, n2)
        result = s.push(out, h, rows)
        if not (piped and p.chase):
            s.dot(head_base, k, h, rows, heads, chase)
        if Slot.RESIDUAL in s.slots:
            ResidualRead.plan(machine, k, h).finish(s, rows, k, h, wo, offset)
        else:
            s.fetch(Kind.WPACK, wo+offset, wbytes(k, h)-offset, 4)
            s.lane(vpu.residual_norm(h, scratch=regs["n2"]))
        s.ret(result)
