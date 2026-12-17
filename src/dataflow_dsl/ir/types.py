"""Logical types; shapes describe one payload, never the lane dimension."""
from dataclasses import dataclass
from enum import StrEnum
from .expr import Expr, as_expr


class DType(StrEnum):
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    I32 = "i32"
    U32 = "u32"


class ValueKind(StrEnum):
    DRAM_READ = "dram_read"
    FLOW = "flow"
    HOLD = "hold"
    META_HOLD = "meta_hold"
    ACT_POP = "act_pop"
    RHS_POP = "rhs_pop"
    RING_POP = "ring_pop"
    CASCADE_STATE = "cascade_state"
    CONTROL = "control"


class DistributionKind(StrEnum):
    SHARED = "shared"
    PER_LANE = "per_lane"
    AT_GROUP = "at_group"


@dataclass(frozen=True, slots=True)
class Distribution:
    kind: DistributionKind
    extent: Expr | None = None
    group: Expr | None = None

    @classmethod
    def shared(cls): return cls(DistributionKind.SHARED)

    @classmethod
    def prefix(cls, extent): return cls(DistributionKind.PER_LANE, as_expr(extent))

    @classmethod
    def at_group(cls, group): return cls(DistributionKind.AT_GROUP, group=as_expr(group))


@dataclass(frozen=True, slots=True)
class ValueType:
    kind: ValueKind
    dtype: DType
    shape: tuple[Expr, ...]
    distribution: Distribution


class Space(StrEnum):
    DRAM = "dram"
    ACT = "actbuf"
    VPU = "vpubuf"
    VPU_STATE_REG = "vpu_state_reg"
    META = "metabuf"
    WKV = "wkvbuf"
    RING = "ring"
    RING_QUEUE = "ring_queue"
    MOE = "moe"
    TOPK = "topk"
    SPARSE = "sparse"


class ResourceRole(StrEnum):
    TOKEN = "token_pool"
    TOKEN_IDS = "token_ids"
    LOOKUP_IDS = "lookup_ids"
    WEIGHT = "weight"
    EMBEDDING = "embedding"
    META = "meta"
    ROPE = "rope"
    CACHE = "cache"
    REGION = "region"
    HOLD = "hold"
    FIFO = "fifo"
    ROUTE = "route"
    STATE = "state"
    WINDOW = "window_history"


class MetaLayout(StrEnum):
    BROADCAST = "broadcast"
    ONE_TO_ONE = "one_to_one"
    SHIFT_BROADCAST = "shift_broadcast"
