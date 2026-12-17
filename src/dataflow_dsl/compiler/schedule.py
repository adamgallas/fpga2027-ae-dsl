"""Select structured kernels by dataflow and keep author control as IR.

A Call is an inlining boundary. Neither its Python name nor any operation ID
selects a kernel. Index expressions stay live until the RV32 emitter.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING
from dataclasses import dataclass
from enum import Enum, auto

from ..backend.errors import LoweringError
from ..ir.expr import Expr, Symbol, key, free_symbols
from ..ir import nodes as ir
from ..ir.nodes import Block, Call, For, If, OnArrival, Operation, SemanticProgram, SourceSpan
from ..kernels import find_experts, plan_expert, Expert, ExpertPlan
from ..machine import CoreSkeleton
from ..models.program import ModelProgram
from ..models.model_inst import ModelConfig
from .target import Geometry, Target


if TYPE_CHECKING:
    from ..numeric.forward import ForwardResult, ModelWeights, Observer, State


class Output(Enum):
    CACHE = auto()
    LAST = auto()
    ALL = auto()


class Step(Enum):
    EMBED = auto()
    LOAD = auto()
    ATTENTION = auto()
    APPEND = auto()
    RECURRENT = auto()
    DENSE = auto()
    BEGIN_ROUTES = auto()
    PUBLISH = auto()
    DRAIN = auto()
    DECODE_EXPERTS = auto()
    HEAD = auto()


@dataclass(frozen=True, slots=True)
class Kernel:
    step: Step
    args: tuple[Expr, ...]
    origins: tuple[str, ...]
    loc: SourceSpan | None


@dataclass(frozen=True, slots=True)
class Repeat:
    variable: Symbol
    begin: Expr
    end: Expr
    step: Expr
    body: tuple[Node, ...]
    tokens: bool


@dataclass(frozen=True, slots=True)
class Branch:
    condition: Expr
    yes: tuple[Node, ...]
    no: tuple[Node, ...]
    cache_exit: bool


Node = Kernel | Repeat | Branch


@dataclass(frozen=True, slots=True)
class Entry:
    program: SemanticProgram
    body: tuple[Node, ...]
    experts: tuple[Expert, ...]

    def expert(self, kernel: Kernel, *, routed: bool = False) -> Expert:
        """Resolve a site by its origin and the presence of a runtime expert index."""
        sites = [e for e in self.experts if e.activation.id in kernel.origins
                 and (len(e.up.weight.indices) > 1) == routed]
        if len(sites) != 1:
            raise LoweringError(f"expected one matching SwiGLU site, found {len(sites)}", kernel.loc)
        return sites[0]


@dataclass(frozen=True, slots=True)
class Schedule:
    geometry: Geometry
    target: Target
    decode: Entry
    prefill: Entry
    operator_issues: tuple[str, ...]

    def issues(self, core: CoreSkeleton) -> tuple[str, ...]:
        """Recompute placement when binding the captured program to a candidate."""
        return self.geometry.residency_constraints(core) + self.operator_issues

    @property
    def unsupported(self) -> tuple[str, ...]:
        """Diagnostics for the baseline machine when no variant is selected."""
        return self.issues(CoreSkeleton())

    @property
    def segmented_reference(self) -> bool:
        """Only placement limits can be relaxed for the dense numeric path."""
        g = self.geometry
        return (bool(self.unsupported) and not g.keys and not g.experts
                and 512 <= g.hidden <= 4096 and g.hidden.bit_count() == 1
                and not self.operator_issues)

    def expert_plan(self, site: Expert, core: CoreSkeleton = CoreSkeleton()) -> ExpertPlan:
        """One split policy for assembly, packed weights and numerical replay."""
        return plan_expert(site, tile=self.geometry.expert_tile(site.i), quant=self.target.quant.activation,
                           act_elements=core.addressable_act)

    def run_bitexact(
        self, weights: ModelWeights, tokens: Sequence[int], *, state: State | None = None,
        output: Output = Output.LAST, observe: Observer | None = None,
    ) -> ForwardResult:
        """Execute one request. Reuse numeric.forward.Decoder to bind once across requests."""
        from ..numeric.forward import Decoder

        return Decoder(self, weights).run(tokens, state=state, output=output, observe=observe)


def _ops(block: Block) -> Iterator[Operation]:
    for node in block.statements:
        if isinstance(node, Operation):
            yield node
        elif isinstance(node, If):
            yield from _ops(node.then_body)
            yield from _ops(node.else_body)
        elif isinstance(node, (Call, For, OnArrival)):
            yield from _ops(node.body)


def kernels(body: tuple[Node, ...]) -> Iterator[Kernel]:
    for node in body:
        if isinstance(node, Kernel):
            yield node
        elif isinstance(node, Branch):
            yield from kernels(node.yes)
            yield from kernels(node.no)
        else:
            yield from kernels(node.body)


def _steps(body: tuple[Node, ...]) -> set[Step]:
    return {n.step for n in kernels(body)}


_STORAGE = set(
    """
region.setup vpu.hold buffer.push buffer.push_append buffer.push_at buffer.pop buffer.pop_at
dram.read_meta dram.read_meta_entries meta.select_pop dram.read_weight
wkv.pop wkv.push gemm.dot vpu.rmsnorm vpu.rmsnorm_one_plus vpu.add vpu.quant
""".split()
)
_CACHE = set(
    """
dram.write_cache dram.read_rope vpu.rope_full vpu.rope_prefix
""".split()
)
_FLASH = set(
    """
vpu.flash_seed vpu.online_softmax vpu.row_div vpu.pv_update vpu.scale
dram.read_cache gemm.axpy ring.gather ring.push ring.pop vpu.sigmoid vpu.mul
""".split()
)
_LA = set(
    """
dram.read_state dram.write_state dram.write_conv_state ring.forward ring.pop ring.push
vpu.exp vpu.gated_delta_step vpu.l2norm vpu.scale vpu.sigmoid vpu.silu
vpu.softplus vpu.mul
""".split()
)
_ROUTING = set(
    """
vpu.topk vpu.softmax moe.publish control.positions dram.write_token vpu.sigmoid
vpu.bcast_mul vpu.silu_mul
""".split()
)
_DRAIN = set(
    """
moe.read_batch_count moe.read_next_batch moe.score_pop vpu.silu_mul
vpu.bcast_mul dram.read_token_at dram.write_token_at
""".split()
)


def _check(ops: tuple[Operation, ...], allowed: set[str]) -> None:
    for op in ops:
        if op.kind not in allowed:
            raise LoweringError(f"no binding for {op.kind} inside selected kernel", op.loc)


def attrs_of[T](op: Operation, cls: type[T]) -> T:
    if not isinstance(op.attrs, cls):
        raise LoweringError(f"{op.kind} requires {cls.__name__}", op.loc)
    return op.attrs


def _one_coord(ops: tuple[Operation, ...], kind: str) -> Expr:
    coords = []
    for op in ops:
        if op.kind == kind:
            index = (
                attrs_of(op, ir.RangeAttrs).resource.indices
                if kind == "dram.write_cache"
                else attrs_of(op, ir.ResourceAttrs).resource.indices
            )
            if not index:
                raise LoweringError("missing kernel coordinate", op.loc)
            coords.append(index[0])
    # Projection equalities are discharged under the actual layer-loop
    # bindings, so equivalent arithmetic need not have identical trees.
    if not coords or (kind != "dram.read_weight" and any(key(c) != key(coords[0]) for c in coords)):
        raise LoweringError(f"missing or inconsistent {kind} coordinates", ops[0].loc)
    return coords[0]


def _select(call: Call, geometry: Geometry) -> Kernel | None:
    ops = tuple(_ops(call.body))
    kinds = {op.kind for op in ops}
    args: tuple[Expr, ...] = ()
    if "dram.write_cache" in kinds and "moe.publish" not in kinds:
        complete = "vpu.online_softmax" in kinds
        step = Step.ATTENTION if complete else Step.APPEND
        permitted = _STORAGE | _CACHE | (_FLASH if complete else set())
        writes = [op for op in ops if op.kind == "dram.write_cache"]
        if len(writes) != 2 or len({attrs_of(op, ir.RangeAttrs).resource.resource for op in writes}) != 2:
            raise LoweringError("expected independent K and V cache writes", call.loc)
        a, b = (attrs_of(op, ir.RangeAttrs) for op in writes)
        if any(
            key(x) != key(y)
            for x, y in zip(
                (*a.resource.indices, a.begin, a.end), (*b.resource.indices, b.begin, b.end), strict=True
            )
        ):
            raise LoweringError("K/V coordinate mismatch", call.loc)
        if complete and (
            ("vpu.sigmoid" in kinds) != geometry.attn_gate
            or not {"gemm.axpy", "vpu.row_div", "vpu.pv_update"} <= kinds
        ):
            raise LoweringError("unmatched Flash output or gate", call.loc)
        args = (_one_coord(ops, "dram.write_cache"), a.begin, a.end)
    elif "vpu.gated_delta_step" in kinds and "dram.write_state" in kinds:
        step, permitted = Step.RECURRENT, _STORAGE | _LA
        args = (_one_coord(ops, "dram.write_state"),)
        if not {"dram.write_conv_state", "vpu.l2norm", "vpu.softplus", "vpu.exp"} <= kinds:
            raise LoweringError("incomplete recurrent update", call.loc)
    elif "moe.publish" in kinds and "dram.write_cache" not in kinds:
        decode = "moe.read_next_batch" in kinds
        step = Step.DECODE_EXPERTS if decode else Step.PUBLISH
        permitted = _STORAGE | _ROUTING | (_DRAIN | {"moe.setup"} if decode else set())
        if not {"vpu.topk", "vpu.softmax"} <= kinds or ("vpu.sigmoid" in kinds) != bool(geometry.shared):
            raise LoweringError("invalid router normalization or shared gate", call.loc)
        args = (_one_coord(ops, "dram.read_weight"),)
    elif "moe.read_batch_count" in kinds:
        step, permitted = Step.DRAIN, _STORAGE | _DRAIN
        args = (_one_coord(ops, "dram.read_weight"),)
    elif "vpu.silu_mul" in kinds and not geometry.experts:
        step, permitted = Step.DENSE, _STORAGE | {"vpu.silu_mul"}
        args = (_one_coord(ops, "dram.read_weight"),)
    else:
        return None
    _check(ops, permitted)
    return Kernel(step, args, tuple(op.id for op in ops), call.loc)


def _lower(block: Block, g: Geometry, request_ids: frozenset[str]) -> Iterator[Node]:
    for n in block.statements:
        if isinstance(n, For):
            body = tuple(_lower(n.body, g, request_ids))
            if not body:
                raise LoweringError("unbound loop", n.loc)
            # A token tile, unlike an expert/head loop, ranges over the request.
            token_loop = bool(request_ids & (free_symbols(n.begin) | free_symbols(n.end)))
            yield Repeat(n.variable, n.begin, n.end, n.step, body, token_loop)
        elif isinstance(n, If):
            yes = tuple(_lower(n.then_body, g, request_ids))
            no = tuple(_lower(n.else_body, g, request_ids))
            if yes or no:
                cache_exit = Step.APPEND in _steps(yes) and Step.ATTENTION in _steps(no)
                yield Branch(n.condition, yes, no, cache_exit)
        elif isinstance(n, OnArrival):
            yield from _lower(n.body, g, request_ids)
        elif isinstance(n, Call):
            kinds = {op.kind for op in _ops(n.body)}
            if {"dram.write_cache", "moe.publish"} <= kinds:
                # A helper may put its router epilogue in the same scope as attention.
                # Keep the producer intact and select the remaining operations separately.
                from dataclasses import replace

                rest = []
                for child in n.body.statements:
                    if isinstance(child, Call) and any(
                        o.kind == "dram.write_cache" for o in _ops(child.body)
                    ):
                        yield from _lower(Block((child,)), g, request_ids)
                    else:
                        rest.append(child)
                if len(rest) == len(n.body.statements):
                    raise LoweringError("cannot isolate cache producer from router", n.loc)
                n = replace(n, body=Block(tuple(rest)))
            binding = _select(n, g)
            if binding is None:
                yield from _lower(n.body, g, request_ids)
            else:
                yield binding
        elif isinstance(n, Operation):
            if n.kind == "dram.read_lookup":
                yield Kernel(Step.EMBED, (attrs_of(n, ir.LookupAttrs).index,), (n.id,), n.loc)
            elif n.kind in ("dram.read_embedding", "dram.read_token"):
                step = Step.EMBED if n.kind == "dram.read_embedding" else Step.LOAD
                a = attrs_of(n, ir.EmbeddingAttrs) if step == Step.EMBED else attrs_of(n, ir.RangeAttrs)
                yield Kernel(step, (a.begin, a.end), (n.id,), n.loc)
            elif n.kind == "moe.setup":
                yield Kernel(Step.BEGIN_ROUTES, (attrs_of(n, ir.MoeSetupAttrs).tokens,), (n.id,), n.loc)
            elif n.kind == "dram.write_token" and not request_ids:
                yield Kernel(Step.HEAD, (), (n.id,), n.loc)
            elif n.kind not in _STORAGE | {"dram.read_rope"}:
                raise LoweringError(f"unbound effect {n.kind}", n.loc)


def _entry(program: SemanticProgram, g: Geometry, prefill: bool) -> Entry:
    if len(program.parameters) != 2 or program.hardware.m != 4 or program.hardware.bk != 256:
        raise LoweringError("expected two control parameters, four lanes and BK=256")
    experts = find_experts(program)  # verifies the complete semantic program first
    if not experts or any(e.h != g.hidden or e.i not in (g.inter, g.shared) for e in experts):
        raise LoweringError("unmatched expert or dense geometry")
    request_ids = frozenset(p.id for p in program.parameters) if prefill else frozenset()
    body = tuple(_lower(program.body, g, request_ids))
    need = {Step.ATTENTION, Step.EMBED}
    if g.keys:
        need.add(Step.RECURRENT)
    if g.experts:
        need |= {Step.BEGIN_ROUTES, Step.DRAIN, Step.PUBLISH} if prefill else {Step.DECODE_EXPERTS}
    else:
        need.add(Step.DENSE)
    need.add(Step.APPEND if prefill else Step.HEAD)
    if need - _steps(body):
        raise LoweringError(f"incomplete entry, missing {need - _steps(body)}")
    return Entry(program, body, experts)


def lower(model: ModelProgram, config: ModelConfig, target: Target = Target()) -> Schedule:
    """Build the logical plan independently of physical fit."""
    g = Geometry.from_config(config)
    bound = target.bind(config)
    return Schedule(
        g,
        bound,
        _entry(model.entry("decode"), g, False),
        _entry(model.entry("prefill"), g, True),
        g.operator_constraints(config, bound),
    )
