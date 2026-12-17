"""GQA head traversal, KV paging, Flash lookahead and both ring permutations."""
from __future__ import annotations

from dataflow_image.schema import CACHE_K_PACK_BYTES
from ..ir.cmd import Kind, Reg, Slot, Word, choose, minimum
from ..ir.expr import Symbol
from ..ir.tile import FlashReplay, Tile
from ..ir.vpu import RW, Template, Vec, VpuProgram
from ..kernels import vpu
from ..kernels.actbuf import Context as C
from ..quantization import QuantSpec
from ..machine import MachineInstance, instructions
from .residual import ResidualRead, initial_norm
from .flash import FlashLayout
from .image import align
from .micro import Streams, Wait
from .policy import Opt, SchedulePolicy
from .target import Geometry


def _cache(s: Streams, g: Geometry) -> None:
    d = g.head
    kb, vb = s.layout["CACHE_K_BLOCK_BYTES"], s.layout["CACHE_V_BLOCK_BYTES"]
    with s.function("append", "@kp @vp pos rows base kt vt") as args, s.at("cache.append"):
        kp, vp, pos, rows, base, kt, vt = args
        krun = s.let(minimum(32 - pos%32, rows))
        vrun = s.let(minimum(256 - pos%256, rows))

        def key(addr: Word, group: Word) -> Word:
            return kp+(addr//256)*kb+group*(8*CACHE_K_PACK_BYTES)+(addr%256//32)*CACHE_K_PACK_BYTES

        def value(addr: Word, pair: Word) -> Word:
            return vp+(addr//256)*vb+pair*32768+(addr%256)*128

        def offset(group: Word) -> Word:
            return base+(group//4)*512+(group%4)*64

        with s.loop(d//64) as group:
            s.act(C.ST, offset(group), 64, krun, need=kt, wait=Wait.DONE, src=C.VW0, mode=1, blk=3)
            s.dma(key(pos, group)+128+(pos%32)*64, krun*64, write=True)
        with s.loop(d//128) as pair:
            s.act(C.ST, offset(pair*2)+256, 128, vrun, need=vt, wait=Wait.DONE, src=C.VW0, mode=1, blk=4)
            s.dma(value(pos, pair), vrun*128, write=True)
        with s.loop(rows, name="lane") as i:
            addr = s.let(pos+i)
            with s.loop(d//64) as group:
                pack = s.let(key(addr, group))
                with s.when(i >= krun):
                    s.act(C.ST, offset(group), 64, i+1, need=kt, wait=Wait.DONE, src=C.VW0, mode=3)
                    s.dma(pack+128+(addr%32)*64, 64, write=True)
                s.act(C.ST, base+(group//4)*512, 512, i+1, scale=3, mode=group%4, blk=addr%4,
                      need=vt, wait=Wait.DONE, src=C.VW0)
                s.dma(pack+(addr%32//4)*16, 16, write=True)
            with s.when(i >= vrun), s.loop(d//128) as pair:
                s.act(C.ST, offset(pair*2)+256, 128, i+1, need=vt, wait=Wait.DONE, src=C.VW0, mode=3)
                s.dma(value(addr, pair), 128, write=True)


def _blocks(s: Streams, fa: FlashLayout, replay: FlashReplay, ahead: int, *, cs: int, single_block: bool) -> None:
    d, block, pv = replay.head_dim, replay.keys_per_block, replay.pv_width
    pair = replay.groups_per_pv
    # The V-scale slot cursor outlives a head, a layer and a request. A short
    # final block still consumes a whole slot, though its row pitch is smaller.
    with s.function("row", "@kp @vp m keys q need") as (kp, vp, m, keys, q, need):
        count = s.let(1 if single_block else (keys+(block-1))//block)
        last = s.let(keys-(count-1)*block)
        # P is a non-backpressured producer. A late VW1 command loses
        # words even when the producer and consumer counts agree.
        tickets = s.let(s.slot(Slot.VW1)+1, "p_ticket")
        with s.loop(count+ahead, name="block") as b:
            with s.when(b < count), s.at("qk"):
                n = s.let(choose((b+1).eq(count), last, block))
                recv = s.let(fa.p+(b & ahead)*fa.p_stride)
                with s.loop(replay.groups) as j, s.at("p.reserve"):
                    s.act(C.VW1, recv+(j//2)*512+(j%2)*4, n, m, mode=1)
                    s.bump(Slot.VW1)
                slot = s.slot(Slot.VS)
                table = s.let(cs+4*s.layout["ROPE_POS_BYTES"]//2+slot*fa.p_stride)
                s.set(slot, choose((slot+1).eq(fa.slots), 0, slot+1))
                pitch = s.let((n+1) & 0xfffffffe)
                s.put(Reg.META_RANGE, table | (((pitch*replay.groups)-1)<<13))
                s.put(Reg.META, 1)
                narrow = s.bump(Slot.NARROW)
                s.act(C.GEMM, q, d, m, wait=Wait.DONE, src=C.VW0, need=need, scale=1)
                with s.loop(replay.groups) as j:
                    s.gamma(table+j*pitch, n, m, narrow, narrow=True)
                s.put(Reg.KN, d | (n<<16))
                s.put(Reg.GEMM, (1<<9) | (m-1))
                addr = s.let(kp+b*s.layout["CACHE_K_BLOCK_BYTES"])
                s.put(Reg.RD_ROUTE, Kind.KPACK | 4 << 3)
                with s.when(n.eq(block)):
                    s.dma(addr, s.layout["CACHE_K_BLOCK_BYTES"])
                with s.otherwise():
                    beats = s.let((n+1)//2)
                    with s.loop(replay.groups) as j:
                        s.dma(addr+j*8*CACHE_K_PACK_BYTES, (beats+(beats+15)//16)*128)
            with s.when(b if ahead else 1), s.at("pv"):
                old = s.let(b-ahead)
                n = s.let(choose((old+1).eq(count), last, block))
                base = s.let(fa.p+(old & ahead)*fa.p_stride)
                first = s.let(tickets+old*replay.groups)
                with s.loop(replay.replays) as j:
                    s.act(C.GEMM, base+j*(pair*block), n, m, wait=Wait.CHASE, src=C.VW1,
                          need=first+pair*j+(pair-1), mode=1)
                s.put(Reg.KN, n | pv<<16)
                with s.loop(replay.replays):
                    s.put(Reg.GEMM, (3<<8) | (m-1))
                addr = s.let(vp+old*s.layout["CACHE_V_BLOCK_BYTES"])
                s.put(Reg.RD_ROUTE, Kind.RAW)
                with s.when(n.eq(block)):
                    s.dma(addr, s.layout["CACHE_V_BLOCK_BYTES"])
                with s.otherwise(), s.loop(replay.replays) as j:
                    s.dma(addr+j*(pv*block), n*pv)


def attention(s: Streams, g: Geometry, tile: Tile, context: int, policy: SchedulePolicy,
              machine: MachineInstance) -> None:
    fa = FlashLayout.allocate(g, machine.core)
    h, d, rot = g.hidden, g.head, g.rotation
    a, gqa = s.layout, g.queries//g.kv
    width = a["ATTN_WHEAD_BYTES"]
    one = fa.norm+2*d
    cs = one if g.attn_gate else one+d
    scratch = 2048
    gate_vrf = fa.output-2*d if g.attn_gate else scratch+2*d
    chase = Wait.CHASE if policy.chase else Wait.DONE
    replay = tile.replay
    if (replay is None or replay.head_dim != d or replay.groups != fa.groups
            or replay.keys_per_block != 256 or replay.pv_width != 128 or replay.groups_per_pv != 2):
        raise ValueError("Flash replay is incompatible with the packed cache ABI")
    # The request guard bounds every tile by m <= pos + m <= context,
    # with m positive. A single page has no leading all-visible blocks.
    block = replay.keys_per_block
    single_block = policy.opt != Opt.O0 and context <= block
    _cache(s, g)
    _blocks(s, fa, replay, tile.pipeline.ahead, cs=cs, single_block=single_block)
    gate_sym = Symbol("gate", "Gate").expr
    wq = a["ATTN_OFF_WQ"]

    def rope(base: int, m: Word, ticket: Word) -> None:
        s.gamma(base, d, m, ticket)
        s.gamma(cs, rot*m, m, ticket, segment=True)

    with s.function("heads", "@w @kp @vp first keys m x meta prev", result=32) as args:
        w, kp, vp, first, keys, m, x, meta, prev = args
        dist = s.let(m.eq(1), "dist")
        count, active = s.let(choose(dist, 4, 2)), s.let(choose(dist, 4, m))
        # All Q receptions are consecutive. Snapshot the first ticket and
        # derive the second rather than allocating a local array on RV32.
        first_q = s.let(s.slot(Slot.VW0)+1)
        with s.when(dist):
            s.put(Reg.VPU, instructions.ring(machine.core.m, gather=False))
            s.push(fa.q, d, 4)
        with s.otherwise():
            s.put(Reg.MASK, m-1)
        with s.loop(count, name="head") as i, s.at("query"):
            head = s.let(first+choose(dist, (i+3)%4, i))
            rope(fa.norm+d, m, meta)
            s.weights(w+wq+head*width, h, d)
            with s.when(dist.eq(0)):
                s.push(fa.q+i*d, d, m)
            pace = (i.eq(3) & int(d == 512)) | ((i+1).eq(count) & int(not g.attn_gate))
            s.dot(g.wo, h, d, m, choose(pace, prev, x))
            s.lane(vpu.qk_head(d, rot, source=scratch, rotated=scratch+d))
        if g.attn_gate:
            gate = s.let(s.slot(Slot.VW0)+1)
            with s.when(dist):
                s.put(Reg.VPU, instructions.ring(machine.core.m, gather=False))
                s.push(fa.q+d, d, active, 0)
            with s.loop(count) as i, s.at("gate"):
                head = first+choose(dist, (i+3)%4, i)
                s.weights(w+a["ATTN_OFF_WGATE"]+head*width, h, d)
                s.dot(g.wo, h, d, m, choose((i+1).eq(count), prev, x))
                with s.when(dist):
                    s.lane(vpu.gate_head(d, local=False))
                with s.otherwise():
                    s.lane(vpu.gate_head(d, gate=gate_sym), gate=gate_vrf+i*d)
        with s.when((first%gqa).eq(0)):
            s.put(Reg.FENCE, 0)
        result = s.let(0)
        with s.loop(choose(dist, 1, count)) as r, s.at("flash"):
            with s.when(dist):
                s.put(Reg.MASK, 3)
                if g.attn_gate:
                    s.act(C.VR, fa.q+d, d, 4, need=gate, src=C.VW0, wait=Wait.DONE)
            if single_block:
                s.put(Reg.VPU, instructions.flash(d, keys+1-m, causal=m > 1, last=1))
            else:
                full = s.let((keys-m)//block)
                blocks = s.let((keys+(block-1))//block)
                with s.when(full):
                    s.put(Reg.VPU, instructions.flash(d, block, repeat=full))
                with s.loop(blocks, full) as b:
                    s.put(Reg.VPU, instructions.flash(d, keys+1-m-b*block, causal=m > 1, last=(b+1).eq(blocks)))
            tail = vpu.fa_tail(d, gate=gate_sym, out=fa.output)
            if g.attn_gate:
                with s.when(dist):
                    s.lane(VpuProgram(vpu.fa_tail(d, gate=gate_vrf, out=fa.output, local=False).instructions[:3]))
                with s.otherwise():
                    s.lane(VpuProgram(tail.instructions[:3]), gate=gate_vrf+r*d)
            else:
                s.lane(VpuProgram(tail.instructions[:3]), gate=s.addr(gate_vrf).cast(32))
            with s.when(dist):
                s.put(Reg.VPU, instructions.ring(machine.core.m, gather=True))
            s.lane(VpuProgram(tail.instructions[3:]))
            with s.when(dist):
                s.put(Reg.MASK, 0)
            with s.when(r.eq(0)):
                s.set(result, s.push(first*d, count*d, m))
            s.call("row", kp, vp, active, keys, fa.q+r*d, first_q+r)
        s.ret(result)

    with s.function("attention", "ai pos m append_only", result=32) as (ai, pos, m, append_only):
        w = s.let(s.base("DDR_ATTN_W_BASE")+s.addr(ai)*a["ATTN_LAYER_STRIDE"])
        gamma = s.meta(fa.gamma, h, w+a["ATTN_OFF_GAMMA_N1"])
        s.put(Reg.MASK, m-1)
        s.gamma(fa.gamma, h, m, gamma)
        initial_norm(s, h, scratch=scratch)
        x = s.push(g.wo, h, m)
        previous = s.let(x)
        s.meta(fa.norm, d, w+a["ATTN_OFF_GAMMA_K"])
        with s.when(append_only.eq(0)):
            s.meta(fa.norm+d, d, w+a["ATTN_OFF_GAMMA_Q"])
            if not g.attn_gate:
                # Only distributed decode consumes unity across all lanes.
                # On a short prefill, the POP and COPY_C masks both follow m.
                ones = s.meta(one, d, s.base("DDR_ONES_BASE"))
                ones_lanes = s.let(choose(m.eq(1), machine.core.m, m))
                s.put(Reg.MASK, ones_lanes-1)
                s.gamma(one, d, ones_lanes, ones)
                s.lane(VpuProgram((RW(0, gate_vrf), Vec(Template.COPY_C, d))))
                s.put(Reg.MASK, m-1)
        rope_addr = s.let(s.base("DDR_ROPE_BASE")+pos*m*2*rot)
        for lanes in range(1, 4):
            with s.when(m > lanes):
                s.set(rope_addr, rope_addr+align(context*lanes*2*rot, 4096))
        meta = s.meta(cs, m*rot, rope_addr)
        with s.loop(g.kv, name="kv") as kv, s.at("key_value"):
            base = s.let(kv*gqa*d)
            kp = s.let(s.base("DDR_KV_BASE")+s.addr(ai)*a["KV_LAYER_STRIDE"]+s.addr(kv)*a["KV_HEAD_STRIDE"])
            vp = s.let(kp+a["KV_KPOOL_BYTES"])
            rope(fa.norm, m, meta)
            s.weights(w+a["ATTN_OFF_WK"]+kv*width, h, d)
            def receive(addr: Word) -> Word:
                t = s.push(addr, min(d, 256), m)
                return s.push(addr+512, 256, m) if d == 512 else t
            kt = receive(base)
            s.dot(g.wo, h, d, m, x, chase)
            s.lane(vpu.qk_head(d, rot, QuantSpec().key, source=scratch, rotated=scratch+d))
            s.weights(w+a["ATTN_OFF_WV"]+kv*width, h, d)
            vt = receive(base+256)
            s.dot(g.wo, h, d, m, previous)
            s.lane(vpu.v_head(d, scratch=scratch))
            s.call("append", kp, vp, pos, m, base, kt, vt)
            with s.when(append_only.eq(0)), s.loop(gqa, step=choose(m.eq(1), 4, 2)) as j:
                s.set(previous, s.call("heads", w, kp, vp, kv*gqa+j, pos+m, m, x, meta, previous))
        with s.when(append_only):
            s.put(Reg.FENCE, 0)
            s.ret()
        gamma = s.meta(fa.gamma, h, w+a["ATTN_OFF_GAMMA_N2"])
        s.gamma(fa.gamma, h, m, gamma)
        wo = w+a["ATTN_OFF_WO"]
        if Slot.RESIDUAL not in s.slots:
            s.weights(wo, g.wo, h)
        out = s.push(g.activation(g.wo, machine.core), h, m)
        s.dot(0, g.wo, h, m, previous, chase)
        if Slot.RESIDUAL in s.slots:
            ResidualRead.plan(machine, g.wo, h).finish(s, m, g.wo, h, wo, s.let(0))
        else:
            s.lane(vpu.residual_norm(h))
        s.ret(out)
