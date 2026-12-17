"""Lower a packed SwiGLU region from verified dataflow to special-vpu RV32 C.

Follow the actual data, WKV FIFO and ActBuf version edges. The external
operands are a resident QACT row, two W4 pack16 resources and the down DOT
stream. Neither the producer of x nor the user of the output is fused here.
A caller schedules the incoming PUSH, every other reader of x, and the VPU
consumer of the down stream. Control expressions stay on the bindings.
"""
from collections import defaultdict
from dataclasses import dataclass

from dataflow_image.schema import wbytes

from ..debug.printer import format_report
from ..ir.expr import Expr, evaluate
from ..ir.vpu import Count, VpuProgram
from .vpu import swiglu
from ..ir.functions import expand_program
from ..ir.nodes import (
    Block, For, If, OnArrival, Operation, QuantAttrs, ResourceAddress, ResourceAttrs,
    SemanticProgram, Yield,
)
from ..ir.types import ValueKind
from ..quantization import DynamicInt, QuantSpec, Scale
from ..verification.checker import verify_semantics
from .actbuf import Context, DATA_CAPACITY, DotAccess, GROUP, QactSpan


@dataclass(frozen=True, slots=True)
class Projection:
    read: Operation
    enqueue: Operation
    left: Operation
    right: Operation
    dot: Operation

    @property
    def weight(self) -> ResourceAddress:
        return _address(self.read)

    @property
    def lhs(self) -> ResourceAddress:
        return _address(self.left)


@dataclass(frozen=True, slots=True)
class Expert:
    """One site, instantiated in the enclosing loops and branches."""

    h: int
    i: int
    lanes: Expr
    up: Projection
    activation: Operation
    push: Operation
    down: Projection
    conversion: Operation | None

    @property
    def operations(self) -> tuple[Operation, ...]:
        def ops(p: Projection) -> tuple[Operation, ...]:
            return p.read, p.enqueue, p.left, p.right, p.dot

        conv = (self.conversion,) if self.conversion else ()
        return *ops(self.up), self.activation, *conv, self.push, *ops(self.down)


def _address(op: Operation) -> ResourceAddress:
    if not isinstance(op.attrs, ResourceAttrs):
        raise ValueError(f"{op.id}: expected a whole resource")
    return op.attrs.resource


def _extent(expr: Expr, op: Operation) -> int:
    try:
        n = evaluate(expr, {})
    except KeyError as exc:
        raise ValueError(f"{op.id}: W4 pack geometry must specialize {exc}") from exc
    if type(n) is not int or n <= 0:
        raise ValueError(f"{op.id}: invalid weight dimension {n}")
    return n


class _Edges:
    """SSA edges plus explicit version writers, indexed once across the entry."""

    def __init__(self, body: Block):
        self.ops: dict[str, Operation] = {}
        self.producer: dict[str, Operation] = {}
        self.users: dict[str, list[Operation | Yield]] = defaultdict(list)
        self.readers: dict[str, list[Operation]] = defaultdict(list)
        self.aliases: dict[str, str] = {}
        self.scope: dict[str, tuple[str, ...]] = {}
        self.visit(body, ())

    def visit(self, block: Block, scope: tuple[str, ...]) -> None:
        for n in block.statements:
            if isinstance(n, Operation):
                self.ops[n.id] = n
                self.scope[n.id] = scope
                for arg in n.inputs:
                    self.users[self.aliases.get(arg, arg)].append(n)
                for val in n.outputs:
                    self.producer[val.id] = n
                    if val.version and val.type.kind in (ValueKind.ACT_POP, ValueKind.RHS_POP):
                        self.readers[val.version.writer].append(n)
            elif type(n) is OnArrival:
                self.aliases[n.parameter.id] = self.aliases.get(n.source, n.source)
                self.visit(n.body, scope)
            elif isinstance(n, If):
                self.visit(n.then_body, (*scope, n.id, "then"))
                self.visit(n.else_body, (*scope, n.id, "else"))
            elif isinstance(n, (For, OnArrival)):
                # Iterations and state cascades own their dynamic instances.
                self.visit(n.body, (*scope, n.id))
            elif isinstance(n, Yield):
                self.users[self.aliases.get(n.value, n.value)].append(n)

    def input(self, op: Operation, index: int, kind: str) -> Operation:
        value = op.inputs[index]
        source = self.producer.get(self.aliases.get(value, value))
        if source is None or source.kind != kind:
            raise ValueError(f"{op.id}: expected {kind} to supply {value}")
        return source

    def user(self, op: Operation, kind: str) -> Operation:
        users = self.users[op.outputs[0].id]
        if len(users) != 1 or not isinstance(users[0], Operation) or users[0].kind != kind:
            raise ValueError(f"{op.id}: expected one {kind} consumer")
        return users[0]

    def projection(self, dot: Operation) -> Projection:
        act = self.input(dot, 0, "buffer.pop")
        fifo = self.input(dot, 1, "wkv.pop")
        version = fifo.outputs[0].version
        producer = version and self.ops.get(version.writer)
        if not producer or producer.kind != "wkv.push":
            raise ValueError(f"{dot.id}: no local WKV producer")
        weight = self.input(producer, 0, "dram.read_weight")
        return Projection(weight, producer, act, fifo, dot)

    def match(self, activation: Operation) -> Expert:
        up = self.projection(self.input(activation, 0, "gemm.dot"))
        self.user(up.dot, "vpu.silu_mul")
        # Old graphs bind a policy at the kernel boundary. New graphs
        # carry an explicit conversion whose exact rule must be preserved.
        conversion = None
        if any(isinstance(op, Operation) and op.kind == "vpu.quant"
               for op in self.users[activation.outputs[0].id]):
            conversion = self.user(activation, "vpu.quant")
        push = self.user(conversion or activation, "buffer.push")
        readers = self.readers[push.id]
        if len(readers) != 1 or readers[0].kind != "buffer.pop":
            raise ValueError(f"{push.id}: expected one intermediate ActBuf reader")
        down = self.projection(self.user(readers[0], "gemm.dot"))
        n, h = (_extent(d, up.read) for d in up.read.outputs[0].type.shape)
        out, i = (_extent(d, down.read) for d in down.read.outputs[0].type.shape)
        lanes = up.dot.outputs[0].type.distribution.extent
        if n != 2 * i or h != out or lanes is None:
            raise ValueError(f"{activation.id}: incompatible packed SwiGLU shapes")
        site = Expert(h, i, lanes, up, activation, push, down, conversion)
        if any(self.scope[o.id] != self.scope[activation.id] for o in site.operations):
            raise ValueError(f"{activation.id}: cannot fuse across branches or loops")
        # Verify the region can be contracted in place. A prefetched foreign
        # WKV entry or another effect in the middle needs its own schedule.
        members = {op.id for op in site.operations}
        active = False
        for op in self.ops.values():
            if op.id in members:
                members.remove(op.id)
                if not members:
                    break
                active = True
            elif active and op.kind != "region.setup":
                raise ValueError(f"{activation.id}: cannot move {op.id} across the SwiGLU region")
        return site


def find_experts(program: SemanticProgram) -> tuple[Expert, ...]:
    """Return all fused SwiGLU sites, including both dense and routed FFNs.

    A malformed or unsupported candidate is diagnosed rather than dropped.
    Other parts of the program remain the enclosing compiler's responsibility.
    """
    report = verify_semantics(program)
    if not report.ok:
        raise ValueError(format_report(report))
    edges = _Edges(expand_program(program, validate=False).body)
    return tuple(edges.match(op) for op in edges.ops.values() if op.kind == "vpu.silu_mul")


@dataclass(frozen=True, slots=True)
class Tile:
    first: int
    width: int
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class ExpertTiling:
    """Logical split along UG columns, before requiring a resident down input."""
    expert: Expert
    quant: DynamicInt
    tile: int
    vrf: int

    def __post_init__(self) -> None:
        if self.quant != DynamicInt(14, GROUP, Scale.STEP):
            raise ValueError("the current SwiGLU path requires dynamic I14, group 64, STEP")
        conversion = self.expert.conversion
        if conversion is not None:
            attrs = conversion.attrs
            if not isinstance(attrs, QuantAttrs) or attrs.spec != self.quant:
                raise ValueError(f"{conversion.id}: explicit quantization differs from selected policy")
        if self.h <= 0 or self.i <= 0 or self.h % GROUP or self.i % GROUP:
            raise ValueError("W4 pack16 needs complete K64 and N64 groups")
        if type(self.tile) is not int or self.tile <= 0 or self.tile % GROUP:
            raise ValueError("UG tile must contain whole 64-element scale groups")
        width = min(self.i, self.tile)
        if 2 * width > 2048:
            raise ValueError("UG tile exceeds the 2048-element T_UG and W4 DOT limit")
        if type(self.vrf) is not int or self.vrf < 0 or self.vrf + width > 4096:
            raise ValueError("T_UG to QUANT scratch exceeds the 4096-element VRF")

    def vpu(self, pairs: Count) -> VpuProgram:
        origins: tuple[str, ...] = (self.expert.activation.id,)
        if self.expert.conversion is not None:
            origins += (self.expert.conversion.id,)
        return swiglu(pairs, scratch=self.vrf, rule=self.quant, origins=origins)

    @property
    def h(self) -> int:
        return self.expert.h

    @property
    def i(self) -> int:
        return self.expert.i

    @property
    def up_bytes(self) -> int:
        return wbytes(self.h, self.i * 2)

    @property
    def down_bytes(self) -> int:
        return wbytes(self.i, self.h)

    @property
    def tiles(self) -> tuple[Tile, ...]:
        return tuple(
            Tile(first, width, wbytes(self.h, first * 2), wbytes(self.h, width * 2))
            for first in range(0, self.i, self.tile)
            for width in (min(self.tile, self.i - first),)
        )


@dataclass(frozen=True, slots=True)
class ExpertPlan(ExpertTiling):
    """Deployment plan for one complete down DOT."""
    act_elements: int = DATA_CAPACITY

    def __post_init__(self) -> None:
        ExpertTiling.__post_init__(self)
        if self.h > 2048:
            raise ValueError(f"down N={self.h} needs output tiling above the W4 DOT limit 2048")
        if self.i > self.act_elements:
            raise ValueError(f"down K={self.i} exceeds ActBuf capacity {self.act_elements}")

    def check_layout(self, *, x: int, mid: int, x_last_use: bool = False) -> tuple[DotAccess, ...]:
        """Bind both data and scale spans, with one logical edge per transfer.

        x_last_use requires the caller to prove every other x consumer
        (including ST and VR) has retired. The final UG DOT must have read
        all K groups and scales before its post-scaled outputs can trigger
        the corresponding QUANT, so only that tile can reuse x addresses.
        """
        source = QactSpan(x, self.h, self.act_elements)
        target = QactSpan(mid, self.i, self.act_elements)
        if source.overlaps(target):
            prefix = self.tiles[-1].first
            if not x_last_use or (prefix and source.overlaps(QactSpan(mid, prefix, self.act_elements))):
                raise ValueError("SwiGLU write would overwrite a live ActBuf input or scale")
        e = self.expert
        return (
            DotAccess(Context.VW0, target, e.push.id),
            *(DotAccess(Context.GEMM, source, e.up.left.id) for _ in self.tiles),
            DotAccess(Context.GEMM, target, e.down.left.id),
        )

    def repack(self, whole_ug: bytes) -> bytes:
        """Move complete packs from [K64, N64] to [tile, K64, tile N64]."""
        if len(whole_ug) != self.up_bytes:
            raise ValueError("UG W4 pack16 byte length does not match the selected projection")
        stride = wbytes(GROUP, 2 * self.i)
        source = memoryview(whole_ug)
        result = bytearray()
        for t in self.tiles:
            column = wbytes(GROUP, 2 * t.first)
            length = wbytes(GROUP, 2 * t.width)
            for k in range(0, self.up_bytes, stride):
                result.extend(source[k + column:k + column + length])
        return bytes(result)


def plan_expert(
    expert: Expert, *, quant: DynamicInt = QuantSpec().activation, tile: int | None = None,
    vrf: int = 2048, act_elements: int = DATA_CAPACITY,
) -> ExpertPlan:
    """Specialize the packing and VRF scratch. Each tile drains its own amax."""
    return ExpertPlan(expert, quant, min(expert.i, 1024) if tile is None else tile, vrf, act_elements)
