"""Construction of physical engine streams. No C or host accelerator calls."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from enum import IntEnum

from ..backend.errors import LoweringError
from ..ir.cmd import (
    Axis, Call, For, Func, HwCmd, Kind, If, Index, Let, Mailbox, Origin, Read, Reg, Return, Slot,
    Statement, Value, While, Word, val,
)
from ..ir.expr import Facts, free_symbols
from ..ir.engine import Bundle, EngineIR, Queue, Window, effects
from ..ir.vpu import Barrier, Count, Mask, Maximum, MaxMode, Quant, R1, RW, Vec, VpuProgram
from ..kernels.actbuf import Context
from ..machine import VpuMicroFeatures, instructions
from .image import ImageLayoutPlan, wbytes


class Wait(IntEnum):
    NONE = 0
    CHASE = 1
    DONE = 2


def field(v: Value, shift: int) -> Value:
    return v << shift


def span(base: Value, n: Value, rows: Value) -> Value:
    return base | ((n - 1) << 13) | ((rows - 1) << 26)


def vrf(source: Value, dest: Value, stride: int = 0) -> Value:
    return source | (dest << 12) | (stride << 24)


def encode(program: VpuProgram, bindings: Mapping[str, Word] | None = None, *,
           facts: Facts | None = None,
           vpu: VpuMicroFeatures = VpuMicroFeatures()) -> Iterator[tuple[Reg, Value]]:
    """Map the lane IR explicitly. Symbolic leaf bindings are unsigned hardware fields."""
    def resolve(x: Count) -> Value:
        if isinstance(x, int):
            return x
        if x.op == 'const':
            return int(str(x.literal))
        if x.op == 'symbol' and bindings is not None:
            return bindings[str(x.symbol)]
        # Keep signed intermediate values and lazy guards in the shared
        # expression language. Only the final hardware field is unsigned.
        names = sorted(free_symbols(x))
        bound = bindings or {}
        if any(name not in bound for name in names):
            raise ValueError(f"unbound VPU operand in {x}")
        scope = facts.fork() if facts else Facts()
        for name in names:
            scope.bounds.setdefault(name, (0, (1 << bound[name].bits) - 1))
        idx = Index(x, scope, tuple((name, name) for name in names))
        return Word("index", tuple(bound[name] for name in names), data=idx)

    for ins in program.instructions:
        if isinstance(ins, RW):
            yield Reg.RW, vrf(resolve(ins.r0), resolve(ins.w0), ins.read_stride2 | ins.write_stride2 << 1)
        elif isinstance(ins, R1):
            yield Reg.R1, resolve(ins.r1) | (ins.stride2 << 12)
        elif isinstance(ins, Mask):
            yield Reg.MASK, resolve(ins.lane_last)
        elif isinstance(ins, Vec):
            yield instructions.vec_register(vpu), vpu.encode_vec(ins, resolve(ins.n))
        elif isinstance(ins, Quant):
            yield Reg.VPU, instructions.quant(ins, resolve(ins.n))
        elif isinstance(ins, Maximum):
            if ins.mode == MaxMode.ARGMAX:
                yield Reg.AUX, resolve(ins.base)
            yield Reg.VPU, instructions.maximum(ins.mode, resolve(ins.n), p=ins.p, last=ins.last, w0=resolve(ins.w0))
        elif isinstance(ins, Barrier):
            yield Reg.VPU, instructions.barrier(ins.event)
        else:
            raise TypeError(ins)


class Streams:
    """Mutable construction scope. Only frozen nodes escape into the graph."""

    def __init__(self, layout: ImageLayoutPlan, vpu: VpuMicroFeatures = VpuMicroFeatures()) -> None:
        self.vpu = vpu
        self.layout = layout
        self.bits = layout.bits
        self.funcs: list[Func] = []
        self.body: list[Statement] = []
        self.slots: dict[Slot, Word] = {}
        self.origin = Origin("boot")
        self.windows: list[Window] = []
        self.effects: dict[str, frozenset[Queue]] = {}
        self.serial = 0
        for write, name in enumerate(("rd", "wr")):
            with self.function(name, "@addr size", inline=True) as (addr, size):
                self._transfer(addr, size, write=bool(write))

    def graph(self) -> EngineIR:
        return EngineIR(tuple(self.funcs), tuple(self.slots.values()), tuple(self.windows))

    def addr(self, x: Value) -> Word:
        return val(x).cast(self.bits)

    def base(self, field: str) -> Word:
        return self.addr(self.layout[field])

    def slot(self, s: Slot) -> Word:
        if s not in self.slots:
            width = self.bits if s in (Slot.STATE_ADDR, Slot.LAST_BASE, Slot.RESIDUAL) else 32
            self.slots[s] = Word("slot", bits=width, data=s)
        return self.slots[s]

    @contextmanager
    def _capture(self) -> Iterator[list[Statement]]:
        outer = self.body
        self.body = []
        try:
            yield self.body
        finally:
            self.body = outer

    @contextmanager
    def function(self, name: str, params: str = "", *, result: int = 0,
                 inline: bool = False) -> Iterator[tuple[Word, ...]]:
        # An @ parameter has the physical address width selected by the image.
        args = tuple(Word("var", bits=self.bits if p.startswith("@") else 32,
                          data=p.lstrip("@")) for p in params.split())
        self.origin = Origin(name)
        self.serial = 0
        with self._capture() as nodes:
            yield args
        self.effects[name] = effects(tuple(nodes), self.effects, self.windows)
        self.funcs.append(Func(name, args, tuple(nodes), result, inline))

    @contextmanager
    def at(self, task: str, origin: Origin | None = None) -> Iterator[None]:
        old = self.origin
        self.origin = replace(origin or old, task=task)
        try:
            yield
        finally:
            self.origin = old

    @contextmanager
    def loop(self, end: Value, start: Value = 0, step: Value = 1, name: str = "i",
             axis: Axis = Axis.LOCAL) -> Iterator[Word]:
        var = self.temp(name)
        with self._capture() as body:
            yield var
        self.body.append(For(var, val(start), val(end), val(step), tuple(body), axis))

    @contextmanager
    def when(self, test: Value) -> Iterator[None]:
        with self._capture() as yes:
            yield
        self.body.append(If(val(test), tuple(yes)))

    @contextmanager
    def otherwise(self) -> Iterator[None]:
        node = self.body.pop()
        if not isinstance(node, If):
            raise TypeError("expected if")
        with self._capture() as no:
            yield
        self.body.append(replace(node, no=tuple(no)))

    @contextmanager
    def until(self, done: Value) -> Iterator[None]:
        with self._capture() as body:
            yield
        self.body.append(While(val(done).eq(0), tuple(body)))

    def temp(self, label: str, bits: int = 32) -> Word:
        self.serial += 1
        return Word("var", bits=bits, data=f"{label}_{self.serial}")

    def let(self, x: Value, label: str = "u") -> Word:
        source = val(x)
        dest = self.temp(label, source.bits)
        self.body.append(Let(dest, source))
        return dest

    def set(self, dest: Word, x: Value) -> None:
        self.body.append(Let(dest, val(x), False))

    def bump(self, s: Slot, *, snapshot: bool = False) -> Word:
        counter = self.slot(s)
        self.set(counter, counter + 1)
        return self.let(counter, "ticket") if snapshot else counter

    def read(self, base: int, offset: Value = 0, *, host: bool = False) -> Word:
        dest = self.temp("read")
        self.body.append(Read(dest, int(base), val(offset), host))
        return dest

    def mailbox(self, index: Value, x: Value) -> None:
        self.body.append(Mailbox(val(index), val(x)))

    def ret(self, x: Value = 0) -> None:
        self.body.append(Return(val(x)))

    def call(self, name: str, *args: Value) -> Word:
        func = next((f for f in self.funcs if f.name == name), None)
        if func is None:
            raise LoweringError(f"missing procedure {name}", self.origin.loc)
        if len(func.args) != len(args):
            raise LoweringError(f"{name}: wrong argument count", self.origin.loc)
        out = self.temp("r", func.result_bits) if func.result_bits else None
        self.body.append(Call(name, tuple(map(val, args)), out, self.origin))
        return val(0) if out is None else out

    def put(self, reg: Reg, x: Value) -> None:
        self.body.append(HwCmd(reg, val(x).cast(32), self.origin))

    def lane(self, program: VpuProgram, **bindings: Word) -> None:
        for reg, value in encode(program, bindings, vpu=self.vpu):
            self.put(reg, value)

    def dma(self, addr: Value, size: Value, *, write: bool = False) -> None:
        self.call("wr" if write else "rd", self.addr(addr), size)

    def _transfer(self, addr: Word, size: Word, *, write: bool) -> None:
        address = self.addr(addr)
        if self.bits == 64:
            hi = self.slot(Slot.WR_HI if write else Slot.RD_HI)
            upper = (address >> 32).cast(32)
            with self.when(hi.ne(upper)):
                self.set(hi, upper)
                self.put(Reg.WR_HI if write else Reg.RD_HI, hi)
        self.put(Reg.WR_LO if write else Reg.RD_LO, address)
        self.put(Reg.WR_LEN if write else Reg.RD_LEN, size)

    def fetch(self, kind: Kind, addr: Value, size: Value, pack: int = 0) -> None:
        self.put(Reg.RD_ROUTE, kind | pack << 3)
        self.dma(addr, size)

    def weights(self, addr: Value, k: int, n: int, *, wide: bool = False) -> None:
        self.fetch(Kind.WPACK, addr, wbytes(k, n, wide=wide), 4)

    def act(self, ctx: Context, base: Value, n: Value, rows: Value, *, wait: Value = 0,
            src: Value = 0, need: Value = 0, scale: int = 0, mode: Value = 0, blk: Value = 0) -> None:
        self.put(Reg.ACT_RANGE, span(base, n, rows))
        self.put(Reg.ACT, int(ctx) | (wait << 3) | (src << 5) | ((need & 255) << 7)
                 | (scale << 15) | (mode << 17) | (blk << 25))

    def push(self, base: Value, n: Value, rows: Value, scale: int = 1) -> Word:
        self.act(Context.VW0, base, n, rows, scale=scale)
        return self.bump(Slot.VW0, snapshot=True)

    def meta(self, base: Value, n: Value, addr: Value) -> Word:
        self.put(Reg.META_RANGE, span(base, n, 1))
        self.put(Reg.META, 0)
        self.fetch(Kind.META, addr, n * 2)
        return self.bump(Slot.WIDE, snapshot=True)

    def gamma(self, base: Value, n: Value, rows: Value, need: Value, *, segment: bool = False,
              repeat: Value = 1, narrow: bool = False) -> None:
        self.put(Reg.META_RANGE, span(base, n, rows))
        wait = Wait.CHASE if narrow else Wait.DONE
        self.put(Reg.META, (2 | wait << 2 | narrow << 4 | segment << 13)
                 | ((need & 255) << 5) | ((repeat - 1) << 14))

    def dot(self, x: Value, k: int, n: Value, rows: Value, need: Value = 0,
            wait: Value = Wait.DONE, src: Value = Context.VW0, *, wide: bool = False) -> None:
        self.act(Context.GEMM, x, k, rows, wait=wait, src=src, need=need, scale=1)
        self.put(Reg.KN, k | (n << 16))
        self.put(Reg.GEMM, (rows - 1) | (int(wide) << 9))

    @contextmanager
    def window(self) -> Iterator[list[Bundle]]:
        """Independently movable bundles. Each records its own atomic register group."""
        from ..ir.cmd import WindowRef
        bundles: list[Bundle] = []
        yield bundles
        self.body.append(WindowRef(len(self.windows)))
        self.windows.append(Window(tuple(bundles)))

    @contextmanager
    def bundle(self, region: list[Bundle], *, after: tuple[int, ...] = (),
               produces: int = 0, takes: int = 0, blocking: bool = False) -> Iterator[None]:
        with self._capture() as body:
            yield
        queues = effects(tuple(body), self.effects, self.windows)
        region.append(Bundle(tuple(body), queues, after, produces, takes, blocking))
