"""The lane's executable, ordered VEC / MAX / QUANT instruction subset.

Addresses and counts stay in the control expression language. Config writes
are separate instructions because the address snapshot is sticky. A VEC's
length counts entrance beats, including *both* members of an interleaved pair.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .expr import Expr, ScalarType
from ..quantization import DynamicInt


type Count = int | Expr


class AccMode(IntEnum):
    MEAN = 0       # sum / N + eps
    SUM_EPS = 1    # sum + eps
    SCALE_N = 2    # N * (sum + eps)
    SUM = 3        # sum


@dataclass(frozen=True, slots=True)
class FixedPoint:
    """The LA input variants share an 18-bit signed code with different units."""

    fraction: int

    def __post_init__(self) -> None:
        if type(self.fraction) is not int or self.fraction not in (17, 20):
            raise ValueError("fixed QUANT supports F17 and F20")


class Template(IntEnum):
    ADD_Q = 0
    ADD_C = 1
    SUB_C = 2
    PASS = 3
    MUL_C = 4
    MUL_Q = 5
    NORM = 6
    MUL_ADD = 7
    ROPE = 8
    SFU_SIG = 9
    SFU_DECAY = 10
    SILU = 11
    SILU_L2 = 12
    SOFTPLUS_MUL = 13
    UG = 14
    COPY_C = 15

    @property
    def needs_p(self) -> bool:
        return self != Template.COPY_C

    @property
    def needs_q(self) -> bool:
        return self in (Template.ADD_Q, Template.MUL_Q, Template.MUL_ADD)

    @property
    def needs_c(self) -> bool:
        return self in (
            Template.ADD_C, Template.SUB_C, Template.MUL_C, Template.NORM,
            Template.MUL_ADD, Template.ROPE, Template.SOFTPLUS_MUL, Template.COPY_C,
        )

    @property
    def accumulates(self) -> bool:
        return self in (Template.NORM, Template.SILU_L2, Template.SFU_DECAY)

    @property
    def max_tap(self) -> bool:
        return self in (
            Template.PASS, Template.MUL_C, Template.MUL_Q, Template.NORM,
            Template.ROPE, Template.UG,
        )


class P(IntEnum):
    DOT = 0
    ACT = 1
    VRF = 2
    CONV = 3


class Q(IntEnum):
    VRF = 0
    ACT = 1
    FA = 2
    ACT_E9 = 3


class C(IntEnum):
    META = 0
    SCALAR = 1
    MOE = 2
    EXTENSION = 3


class Dst(IntEnum):
    NONE = 0
    VRF = 1
    ACT = 2
    SCALAR = 3
    MOE = 4
    VRF_ACT = 5
    VRF_CONV = 6
    ACT_E9 = 7


class QuantDst(IntEnum):
    ACT = 0
    VRF = 1
    LA = 2


# The MAX opcode encodes N and a destination, but has no field for K.
MAX_TOPK = 8


class MaxMode(IntEnum):
    TOPK = 1
    ARGMAX = 2


class Event(IntEnum):
    FA_DEN_DONE = 1 << 3
    LA_CORE0_DONE = 1 << 7
    LA_CORE1_DONE = 1 << 8
    LA_SCAN_IDLE = 1 << 9


def _flags(*fields: bool) -> None:
    if any(type(x) is not bool for x in fields):
        raise TypeError("instruction flags must be bool")


def check_field(value: Count, lo: int, hi: int) -> None:
    if isinstance(value, Expr) and value.type == ScalarType.INDEX:
        return
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"expected an index in [{lo}, {hi}], got {value!r}")


@dataclass(frozen=True, slots=True)
class RW:
    r0: Count
    w0: Count
    read_stride2: bool = False
    write_stride2: bool = False

    def __post_init__(self) -> None:
        _flags(self.read_stride2, self.write_stride2)
        check_field(self.r0, 0, 4095)
        check_field(self.w0, 0, 4095)


@dataclass(frozen=True, slots=True)
class Mask:
    lane_last: Count

    def __post_init__(self) -> None:
        check_field(self.lane_last, 0, 3)


@dataclass(frozen=True, slots=True)
class R1:
    r1: Count
    stride2: bool = False

    def __post_init__(self) -> None:
        _flags(self.stride2)
        check_field(self.r1, 0, 4095)


@dataclass(frozen=True, slots=True)
class Vec:
    template: Template
    n: Count
    p: P = P.VRF
    q: Q = Q.VRF
    c: C = C.META
    dst: Dst = Dst.VRF
    mode: AccMode = AccMode.SUM
    amax: bool = False
    release: bool = False
    wait: bool = False

    def __post_init__(self) -> None:
        check_field(self.n, 1, 2048)
        _flags(self.amax, self.release, self.wait)
        if not (isinstance(self.template, Template) and isinstance(self.p, P)
                and isinstance(self.q, Q) and isinstance(self.c, C)
                and isinstance(self.dst, Dst) and isinstance(self.mode, AccMode)):
            raise TypeError("use typed VEC templates, ports and accumulator modes")
        if self.c == C.EXTENSION and not (self.signed_sum or self.gelu):
            raise ValueError("reserved VEC selector")
        if self.amax and ((not self.template.max_tap and not self.gelu) or self.signed_sum):
            raise ValueError(f"{self.template.name} has no AMAX tap")
        if isinstance(self.n, int):
            if self.template in (Template.ROPE, Template.UG) and self.n % 2:
                raise ValueError("a paired VEC needs an even entrance length")
            if self.template.accumulates and self.mode in (AccMode.MEAN, AccMode.SCALE_N):
                if self.n & (self.n - 1):
                    raise ValueError("MEAN and SCALE_N require a power-of-two row length")
            if self.dst == Dst.SCALAR and self.n != 1:
                raise ValueError("a scalar write needs a single word")

    @property
    def signed_sum(self) -> bool:
        return self.template == Template.NORM and self.c == C.EXTENSION and self.mode == AccMode.SUM

    @property
    def gelu(self) -> bool:
        return self.template == Template.SILU and self.c in (C.MOE, C.EXTENSION)


@dataclass(frozen=True, slots=True)
class Quant:
    n: Count
    rule: DynamicInt | FixedPoint
    dst: QuantDst = QuantDst.ACT
    use_factor: bool = False
    release: bool = False
    wait: bool = False

    def __post_init__(self) -> None:
        check_field(self.n, 1, 2048)
        _flags(self.use_factor, self.release, self.wait)
        if not isinstance(self.dst, QuantDst) or not isinstance(self.rule, (DynamicInt, FixedPoint)):
            raise TypeError("use a typed quantization rule and destination")
        if isinstance(self.rule, DynamicInt):
            if self.rule.bits not in (8, 14) or self.rule.group != 64:
                raise ValueError("the lane supports dynamic I8/I14 in groups of 64")
            if self.dst != QuantDst.ACT:
                raise ValueError("dynamic scale headers require the ActBuf outlet")


@dataclass(frozen=True, slots=True)
class Maximum:
    mode: MaxMode
    n: Count
    p: P = P.DOT
    w0: Count = 0
    last: bool = False
    base: Count = 0

    def __post_init__(self) -> None:
        _flags(self.last)
        if not isinstance(self.mode, MaxMode) or not isinstance(self.p, P) or self.p == P.CONV:
            raise ValueError("invalid MAX mode or entrance")
        if self.mode == MaxMode.TOPK:
            check_field(self.n, MAX_TOPK, 256)
            if self.last or isinstance(self.base, Expr) or self.base != 0:
                raise ValueError("only ARGMAX has a base ID and last chunk")
            check_field(self.w0, 0, 4096 - MAX_TOPK)
        else:
            check_field(self.n, 1, 4096)
            check_field(self.w0, 0, 0)
        check_field(self.base, 0, (1 << 24) - 1)
        if isinstance(self.n, int) and isinstance(self.base, int) and self.base + self.n > 1 << 24:
            raise ValueError("MAX IDs exceed 24 bits")


@dataclass(frozen=True, slots=True)
class Barrier:
    event: Event

    def __post_init__(self) -> None:
        if not isinstance(self.event, Event):
            raise TypeError("expected a VPU barrier event")


type Instruction = Vec | Quant | Maximum | RW | R1 | Mask | Barrier


@dataclass(frozen=True, slots=True)
class VpuProgram:
    instructions: tuple[Instruction, ...]
    origins: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.instructions, tuple) or not self.instructions or any(
            not isinstance(i, (Vec, Quant, Maximum, RW, R1, Mask, Barrier)) for i in self.instructions
        ):
            raise ValueError("a VPU program needs typed instructions")
