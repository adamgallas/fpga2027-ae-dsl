"""Typed capability predicates and explicit numerical contracts for lowering choices."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .instances import Capability as Cap, MachineInstance, Requirements, check


class Operator(StrEnum):
    GELU_TANH = "gelu_tanh"
    GELU_ERF = "gelu_erf"
    LAYERNORM = "layernorm"
    RELU = "relu"
    CLAMP = "clamp"
    LONG_RMS = "long_rms"
    RECURRENCE = "recurrence"
    COMPRESS = "compress"
    SCORE_MERGE = "score_merge"
    SELECT = "select"
    ROUTE = "route"


class Strategy(StrEnum):
    NATIVE = "native"
    VEC_POLYNOMIAL = "vec_polynomial"
    SIGNED_REDUCTION = "signed_reduction"
    VRF_TREE = "vrf_tree"
    SIGMOID_MASK = "sigmoid_mask"
    PARTIAL_SUMS = "partial_sums"
    PAD_HEAD = "pad_head"
    LOG_MERGE = "log_merge"
    MERGED_DOT = "merged_dot"


class Equivalence(StrEnum):
    BIT_EXACT = "bit_exact"
    APPROX = "approx"


@dataclass(frozen=True, slots=True)
class QuantPolicy:
    """Approximation permissions have per-operator scope. Default is exact."""
    allow_approx: frozenset[Operator] = frozenset()
    merge_score_weights: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_approx, frozenset) or any(not isinstance(v, Operator) for v in self.allow_approx):
            raise TypeError("allow_approx must be a frozenset of Operator")
        if type(self.merge_score_weights) is not bool:
            raise TypeError("merge_score_weights must be a boolean")


@dataclass(frozen=True, slots=True)
class Operation:
    op: Operator
    width: int = 1
    count: int = 1
    origin: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.op, Operator):
            raise TypeError("expected an Operator")
        if any(type(i) is not int or i <= 0 for i in (self.width, self.count)):
            raise ValueError("operation width and count must be positive")
        if self.op == Operator.RECURRENCE and self.width not in (1, 2):
            raise ValueError("recurrence width counts logical heads per key")


@dataclass(frozen=True, slots=True)
class LoweringRule:
    strategy: Strategy
    requires: Requirements
    passes: int
    rounding_change: str = ""

    @property
    def equivalence(self) -> Equivalence:
        return Equivalence.APPROX if self.rounding_change else Equivalence.BIT_EXACT


@dataclass(frozen=True, slots=True)
class Selection:
    operation: Operation
    rule: LoweringRule

    @property
    def estimated_beats(self) -> int:
        """Traffic proxy for early design exploration when no command model exists."""
        return self.operation.count * self.operation.width * self.rule.passes


class CapabilityGap(ValueError):
    """A policy or hardware gap with the failing operation and its source context."""


def rules(operation: Operation, policy: QuantPolicy = QuantPolicy()) -> tuple[LoweringRule, ...]:
    op, width = operation.op, operation.width

    def option(strategy: Strategy, cap: Cap, passes: int, detail: str = "") -> LoweringRule:
        return LoweringRule(strategy, Requirements(features=cap), passes, detail)

    native = Strategy.NATIVE
    values: tuple[LoweringRule, ...]
    match op:
        case Operator.GELU_TANH | Operator.GELU_ERF:
            feature = Cap.GELU_TANH if op == Operator.GELU_TANH else Cap.GELU_ERF
            error = "cubic tanh approximation with six E6M11 roundings"
            if op == Operator.GELU_ERF:
                error += " replaces the erf curve"
            values = (option(native, feature, 1), option(Strategy.VEC_POLYNOMIAL, Cap(0), 6, error))
        case Operator.LAYERNORM:
            values = (option(native, Cap.SIGNED_SUM | Cap.FUSED_LN, 3),
                      option(Strategy.SIGNED_REDUCTION, Cap.SIGNED_SUM, 4),
                      option(Strategy.VRF_TREE, Cap(0), 6, "pairwise E6M11 additions replace signed ACC feedback"))
        case Operator.RELU | Operator.CLAMP:
            values = (option(native, Cap.RELU if op == Operator.RELU else Cap.CLAMP, 1),
                      option(Strategy.SIGMOID_MASK, Cap(0), 6, "sigmoid masks smooth the clamp boundary"))
        case Operator.LONG_RMS:
            values = (option(native, Cap.SEGMENTED, 1),
                      option(Strategy.PARTIAL_SUMS, Cap(0), 2, "partial squared sums round between reductions"))
        case Operator.RECURRENCE:
            values = (LoweringRule(native, Requirements(la_heads=width, statebuf_bytes=8192), 1),)
            if width == 1:
                values += (LoweringRule(Strategy.PAD_HEAD, Requirements(la_heads=2, statebuf_bytes=8192), 2),)
        case Operator.COMPRESS:
            values = (option(native, Cap.COMPRESSOR, 1),
                      option(Strategy.LOG_MERGE, Cap(0), 7, "log-domain merge changes exponent and accumulator rounding"))
        case Operator.SCORE_MERGE:
            values = (LoweringRule(native, Requirements(features=Cap.VRF_QK, fa_dim=width), 2),)
            if policy.merge_score_weights:
                values += (LoweringRule(Strategy.MERGED_DOT, Requirements(fa_dim=width), 1,
                                        "one postscale accumulator replaces two separately rounded DOTs"),)
        case Operator.SELECT:
            values = (LoweringRule(native, Requirements(features=Cap.KV_ITERATOR, selection=width), 1),)
        case Operator.ROUTE:
            values = (LoweringRule(native, Requirements(topk=frozenset((width,))), 1),)
    return tuple(r for r in values if r.equivalence == Equivalence.BIT_EXACT or op in policy.allow_approx)


def select(machine: MachineInstance, operation: Operation, policy: QuantPolicy = QuantPolicy()) -> Selection:
    """Select by capability, never by family name. A predicate tests capabilities only,
    with ABI fields bound to this target. Existing executable ABIs are checked separately.
    """
    from dataclasses import replace
    attempts = []
    for r in rules(operation, policy):
        bound = replace(r.requires, m=machine.core.m, n=machine.core.n, axpy_groups=machine.core.axpy_groups,
                        table_hash=machine.vpu.table_hash, ticket_bits=machine.core.ticket_bits,
                        mtp_double_rate=machine.engines.la.mtp_double_rate)
        reasons = check(machine, bound)
        if not reasons:
            return Selection(operation, replace(r, requires=bound))
        attempts.append(f"{r.strategy.value} ({', '.join(reasons)})")
    where = f"{operation.origin}: " if operation.origin else ""
    allowed = QuantPolicy(frozenset(Operator), True)
    if len(rules(operation, policy)) < len(rules(operation, allowed)):
        attempts.append("alternate arithmetic blocked by QuantPolicy")
    raise CapabilityGap(f"{where}{operation.op.value}: " + ", ".join(attempts))
