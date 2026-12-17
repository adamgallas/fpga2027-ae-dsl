"""Per-compilation protocol implementations for audited model regions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..backend.errors import LoweringError
from ..ir.cmd import Axis, Kind, Reg, Slot, choose, minimum, val
from ..ir.expr import const
from ..ir.tile import AddressOf, Invoke, Operand as O, OutputScope, PrefillExit, TileIR
from ..ir.vpu import MaxMode
from ..kernels.actbuf import Context as C
from ..machine import MachineInstance, instructions
from .attention import attention
from .micro import Streams, Wait
from .policy import SchedulePolicy
from .recurrent import recurrent
from .schedule import Kernel, Step
from .target import Geometry


@dataclass(frozen=True, slots=True)
class Protocol:
    """One procedure family. Bind each call site and emit shared code once."""
    steps: frozenset[Step]
    bind: Callable[[Kernel, int, Geometry, bool], Invoke]
    emit: Callable[[Streams, TileIR, MachineInstance, SchedulePolicy], None]
    epilogue: Callable[[Geometry, int], PrefillExit] | None = None


@dataclass(frozen=True, slots=True)
class Protocols:
    families: tuple[Protocol, ...]

    def __post_init__(self) -> None:
        seen: set[Step] = set()
        for family in self.families:
            if not family.steps or seen.intersection(family.steps):
                raise ValueError("empty or overlapping protocol registration")
            if (Step.HEAD in family.steps) != (family.epilogue is not None):
                raise ValueError("only the HEAD protocol must bind a prefill epilogue")
            seen.update(family.steps)

    def replace_family(self, implementation: Protocol) -> Protocols:
        """Keep helper definition order and require coverage of every shared entry."""
        if not any(p.steps == implementation.steps for p in self.families):
            raise ValueError("replacement must cover one complete protocol family")
        return Protocols(tuple(implementation if p.steps == implementation.steps else p for p in self.families))

    def resolve(self, step: Step) -> Protocol:
        for family in self.families:
            if step in family.steps:
                return family
        raise LoweringError(f"missing protocol for {step.name}")


def _io(k: Kernel, slot: int, g: Geometry, prefill: bool) -> Invoke:
    if k.step == Step.HEAD:
        return Invoke(slot, "lm", (const(1), const(0)))
    pool = O.HIDDEN_POOL if k.step == Step.LOAD else const(0)
    return Invoke(slot, "embed", (k.args[0] if prefill else const(0), O.ROWS, pool))


def _epilogue(g: Geometry, head: int) -> PrefillExit:
    if g.experts:
        return PrefillExit(OutputScope.REQUEST, (
            Invoke(head, "embed", (O.RESULT_FIRST, O.RESULT_ROWS, const(1))),
            Invoke(head, "lm", (O.RESULT_ROWS, O.ALL_ROWS)),
        ))
    return PrefillExit(OutputScope.LAST_TILE, (Invoke(head, "lm", (O.ROWS, O.ALL_ROWS)),))


def _attention(k: Kernel, slot: int, g: Geometry, prefill: bool) -> Invoke:
    # The control audit proves [begin, end) is exactly the current tile.
    layer, begin, _ = k.args
    return Invoke(slot, "attention", (layer, begin, O.ROWS, const(int(k.step == Step.APPEND))),
                  mixer_width=g.wo)


def _recurrent(k: Kernel, slot: int, g: Geometry, prefill: bool) -> Invoke:
    return Invoke(slot, "gdn", (k.args[0], O.ROWS, O.FRESH),
                  mixer_width=g.out_k, fence=prefill)


def _ffn(k: Kernel, slot: int, g: Geometry, prefill: bool) -> Invoke:
    if k.step == Step.BEGIN_ROUTES:
        return Invoke(slot, Reg.MOE, k.args)
    name, operands = {
        Step.DENSE: ("dense", (O.ACTIVATION, O.TICKET, O.ROWS)),
        Step.PUBLISH: ("publish", (O.ACTIVATION, O.TICKET, O.FIRST, O.ROWS, O.COUNT)),
        Step.DRAIN: ("drain", ()),
        Step.DECODE_EXPERTS: ("decode", (O.ACTIVATION, O.TICKET)),
    }[k.step]
    return Invoke(slot, name, (AddressOf("ffn", k.args[0]), *operands),
                  check_status=k.step in (Step.DRAIN, Step.DECODE_EXPERTS))


def _emit_attention(s: Streams, tiles: TileIR, m: MachineInstance, p: SchedulePolicy) -> None:
    plan = tiles.control
    assert plan
    attention(s, plan.geometry.physical, tiles.tile("ATTENTION"), plan.target.context, p, m)


def _emit_recurrent(s: Streams, tiles: TileIR, m: MachineInstance, p: SchedulePolicy) -> None:
    assert tiles.control
    recurrent(s, tiles.control.geometry.physical, tiles.tile("RECURRENT"), m, p)


def _emit_ffn(s: Streams, tiles: TileIR, m: MachineInstance, p: SchedulePolicy) -> None:
    from .experts import experts
    assert tiles.control
    g, a = tiles.control.geometry.physical, s.layout
    with s.function("ffn", "layer", result=s.bits, inline=True) as (layer,):
        ai = layer//g.period
        attn = s.base("DDR_ATTN_W_BASE") + s.addr(ai)*a["ATTN_LAYER_STRIDE"] + a["ATTN_OFF_MOE"]
        if g.recurrent_layers:
            la = s.base("DDR_GDN_W_BASE") + s.addr(layer-ai)*a["GDN_LAYER_STRIDE"] + a["GDN_OFF_MOE"]
            s.ret(choose((layer%g.period).eq(g.period-1), attn, la))
        else:
            s.ret(attn)
    experts(s, g, tiles, m, p)


def _emit_io(s: Streams, tiles: TileIR, m: MachineInstance, p: SchedulePolicy) -> None:
    plan = tiles.control
    assert plan
    g, a, chunk = plan.geometry.physical, s.layout, plan.target.lm_chunk
    h = g.hidden
    blk = (h//8 - 1).bit_length()
    with s.function("embed", "start rows pool") as (start, rows, pool):
        s.put(Reg.MASK, rows-1)
        s.act(C.LD, 0, h, rows, blk=blk)
        s.put(Reg.RD_ROUTE, Kind.ACT)
        with s.when(pool):
            s.dma(s.base("DDR_HID_BASE")+start*(2*h), rows*2*h)
        with s.otherwise(), s.loop(rows) as i:
            token = s.read(512, start+i, host=True)
            s.dma(s.base("DDR_EMBED_BASE")+token*(2*h), 2*h)
        ticket = s.bump(Slot.LD)
        s.act(C.VR, 0, h, rows, wait=Wait.DONE, src=C.LD, need=ticket)
        if p.reload_residual and g.experts:
            backing = s.slot(Slot.RESIDUAL)
            s.set(backing, choose(pool.eq(2), s.base("DDR_HID_BASE")+start*2*h, 0))
            with s.when(backing.eq(0)):
                s.lane(tiles.shared_lane("reload", "EMBED", "LOAD"))
        else:
            s.lane(tiles.shared_lane("reload", "EMBED", "LOAD"))

    with s.function("lm", "rows all_rows") as (rows, all_rows):
        need = s.meta(0, h, s.base("DDR_FINAL_GAMMA_BASE"))
        s.put(Reg.MASK, rows-1)
        s.gamma(0, h, rows, need)
        s.lane(tiles.shared_lane("final_norm", "HEAD"))
        ready = s.push(0, h, rows)
        s.put(Reg.CLEAR, 2)
        with s.loop(g.vocab, step=chunk, name="column", axis=Axis.VOCAB) as offset, s.at("lm.dot"):
            n = s.let(minimum(g.vocab-offset, chunk))
            s.act(C.GEMM, 0, h, rows, wait=choose(offset, 0, Wait.DONE), src=C.VW0, scale=1, need=ready)
            s.put(Reg.KN, h | (n<<16))
            s.put(Reg.AUX, offset)
            s.put(Reg.VPU, instructions.maximum(MaxMode.ARGMAX, n, last=(offset+n).eq(g.vocab)))
            s.put(Reg.GEMM, (rows-1) | (int(a.profile.wide_head) << 9))
            addr = s.base("DDR_LM_HEAD_BASE") + s.addr(offset//chunk)*a["LM_CHUNK_BYTES"]
            # Independently packed final chunk can contain fewer than 64 columns.
            s.fetch(Kind.WPACK, addr, (n*(h//64)//(32 if a.profile.wide_head else 64))*2176, 4)
        mask = s.let(((val(1)<<rows)-1)<<16)
        done = s.let(0)
        with s.until((done & mask).eq(mask)):
            s.set(done, s.read(Reg.ARGMAX))
        with s.loop(choose(all_rows, rows, 1)) as lane:
            best = s.read(Reg.RESULT, choose(all_rows, lane, rows-1))
            s.mailbox(lane, best & 0xffffff)


DEFAULT_PROTOCOLS = Protocols((
    Protocol(frozenset({Step.EMBED, Step.LOAD, Step.HEAD}), _io, _emit_io, _epilogue),
    Protocol(frozenset({Step.ATTENTION, Step.APPEND}), _attention, _emit_attention),
    Protocol(frozenset({Step.RECURRENT}), _recurrent, _emit_recurrent),
    Protocol(frozenset({Step.DENSE, Step.BEGIN_ROUTES, Step.PUBLISH, Step.DRAIN, Step.DECODE_EXPERTS}),
             _ffn, _emit_ffn),
))
