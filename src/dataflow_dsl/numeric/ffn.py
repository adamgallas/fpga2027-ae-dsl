"""Execute bound dense/shared/routed FFNs from their physical inputs."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ..ir.nodes import SemanticProgram
from ..ir.vpu import MAX_TOPK
from ..kernels import ExpertPlan, find_experts, plan_expert, vpu
from ..kernels.expert import ExpertTiling
from .gemm import Activation, Weight
from .vpu import Execution, Fault, Quantized, execute

type Row = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ExpertWeights:
    """Paired [gate0, up0, ...] columns followed by a separate down matrix."""
    gate_up: Weight
    down: Weight

    def __post_init__(self) -> None:
        if self.gate_up.n != 2 * self.down.k or self.gate_up.k != self.down.n:
            raise ValueError("expected H × 2I gate/up and I × H down projections")


@dataclass(frozen=True, slots=True)
class MlpResult:
    output: Row                 # E6M9 down DOT
    intermediate: Quantized
    tiles: tuple[Execution, ...]
    faults: Fault


def run_expert(plan: ExpertTiling, x: Activation | Quantized, weights: ExpertWeights) -> MlpResult:
    """Compute every DOT and VPU step. A tile may not split an AMAX group."""
    if (weights.down.k, weights.down.n) != (plan.i, plan.h):
        raise ValueError("expert matrices do not match the selected DSL projections")
    tiles = []
    faults = Fault.NONE
    for t in plan.tiles:
        ug = weights.gate_up.columns(2 * t.first, 2 * (t.first + t.width))
        trace = execute(plan.vpu(t.width), dot=ug.dot(x))
        faults |= trace.faults
        tiles.append(trace)
    mid = Quantized.join([tile.quantized for tile in tiles])
    # Split output columns only. Every output retains the full K64 feedback chain.
    out = weights.down.dot_tiled(mid)
    return MlpResult(out, mid, tuple(tiles), faults)


def run_mlp(
    program: SemanticProgram, x: Activation | Quantized, weights: ExpertWeights, *, tile: int | None = None,
) -> MlpResult:
    """Evaluate the unique fused MLP region of a semantic program on one input row."""
    sites = find_experts(program)
    if len(sites) != 1:
        raise ValueError("expected one MLP site, use the schedule for a whole decoder")
    return run_expert(plan_expert(sites[0], tile=tile), x, weights)


@dataclass(frozen=True, slots=True)
class MoeWeights:
    router: Weight
    experts: Sequence[ExpertWeights]
    shared: ExpertWeights | None = None
    gate: Weight | None = None

    def __post_init__(self) -> None:
        if not MAX_TOPK <= self.router.n == len(self.experts) <= 256:
            raise ValueError(f"router and expert table must agree on {MAX_TOPK}..256 experts")
        if (self.shared is None) != (self.gate is None):
            raise ValueError("a shared expert needs its own gate")
        if self.gate is not None and (self.gate.k, self.gate.n) != (self.router.k, 1):
            raise ValueError("expected a single shared gate projection")


@dataclass(frozen=True, slots=True)
class Route:
    x: Quantized
    scores: tuple[tuple[int, int], ...]   # rank order, score after E6M9 mapping
    partial: Row                          # E6M11 in VRF or sign-extended E6M9 in ActBuf
    faults: Fault


@dataclass(frozen=True, slots=True)
class Batch:
    expert: int
    tokens: tuple[int, ...]


def batches(routes: Sequence[Route]) -> Iterator[Batch]:
    """The mapping table drains experts in ascending ID and each token list in reverse."""
    by_expert: dict[int, list[int]] = {}
    for token, row in enumerate(routes):
        for expert, _ in row.scores:
            by_expert.setdefault(expert, []).append(token)
    for expert in sorted(by_expert):
        tokens = by_expert[expert][::-1]
        for i in range(0, len(tokens), 4):
            yield Batch(expert, tuple(tokens[i:i + 4]))


def _accumulate(
    partial: Row, output: Row, *, prefill: bool, score: int | None = None, gate: int | None = None,
) -> Execution:
    op = vpu.expert_accumulate(len(partial), shared=gate is not None, prefill=prefill)
    return execute(op, dot=output, scalar=gate, moe=() if score is None else (score,),
                   act=partial if prefill else (), vrf=None if prefill else {0: partial})


def publish(
    x: Quantized, residual: Row, weights: MoeWeights, shared: ExpertPlan | None, *, prefill: bool,
) -> Route:
    """Compute route scores and the initial partial sum before the table is drained."""
    if (shared is None) != (weights.shared is None):
        raise ValueError("shared expert weights disagree with the DSL")
    top = execute(vpu.router(weights.router.n), dot=weights.router.dot(x))
    if len(residual) != weights.router.k:
        raise ValueError("residual and router width differ")
    acc = execute(vpu.publish(len(residual)), vrf={0: residual}).act if prefill else residual
    faults = top.faults
    if shared is not None:
        assert weights.gate is not None and weights.shared is not None
        gate = execute(vpu.shared_gate(), dot=weights.gate.dot(x))
        mlp = run_expert(shared, x, weights.shared)
        add = _accumulate(acc, mlp.output, gate=gate.scalar, prefill=prefill)
        faults |= gate.faults | mlp.faults | add.faults
        acc = add.act if prefill else add.read(0, len(acc))
    return Route(x, top.routes, acc, faults)


@dataclass(frozen=True, slots=True)
class MoeResult:
    output: tuple[Row, ...]    # subsequent VRF input, widened on prefill reload
    pool: tuple[Row, ...]      # actual E6M9 DDR words, empty for decode
    table: tuple[Batch, ...]
    faults: Fault


def drain(routes: Sequence[Route], weights: MoeWeights, plan: ExpertPlan, *, prefill: bool) -> MoeResult:
    """Gather by token ID, round once per expert, then scatter back by token ID."""
    if not routes or (not prefill and len(routes) != 1):
        raise ValueError("expected a nonempty window, or a single token for decode")
    acc = [row.partial for row in routes]
    faults = Fault.NONE
    for route in routes:
        faults |= route.faults
    table = tuple(batches(routes))
    for batch in table:
        expert = weights.experts[batch.expert]
        for i in batch.tokens:
            row = routes[i]
            mlp = run_expert(plan, row.x, expert)
            add = _accumulate(acc[i], mlp.output, score=dict(row.scores)[batch.expert], prefill=prefill)
            faults |= mlp.faults | add.faults
            acc[i] = add.act if prefill else add.read(0, plan.h)
    pool = tuple(tuple(v & 0xffff for v in row) for row in acc) if prefill else ()
    output = tuple(execute(vpu.reload(plan.h), act=row).read(0, plan.h) for row in acc) if prefill else tuple(acc)
    return MoeResult(output, pool, table, faults)
