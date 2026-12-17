"""Optional engines and the resources they reserve on the control/data planes."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..ir.vpu import MAX_TOPK
from .core import FpgaResourceCost, positive


def _switches(*values: bool) -> None:
    if any(type(v) is not bool for v in values):
        raise TypeError("engine switches must be boolean")


class Engine(StrEnum):
    LA = "la"
    FA = "fa"
    MOE = "moe"
    SELECTOR = "selector"
    COMPRESSOR = "compressor"
    REPLAYER = "replayer"
    COMM = "comm"


class LanePort(StrEnum):
    QUANT = "quant"
    VRF_R1 = "vrf_r1"
    VRF_W1 = "vrf_w1"
    VRF_R0 = "vrf_r0"
    DOT = "dot"
    META = "meta"
    Q = "q"
    C = "c"
    INDEX = "index"


@dataclass(frozen=True, slots=True)
class SyncEventSpec:
    """Waiting on a latched event consumes it. A level remains asserted while its source is idle."""
    bit: int
    consume: bool

    def __post_init__(self) -> None:
        _switches(self.consume)
        if type(self.bit) is not int or self.bit < 0:
            raise ValueError("invalid synchronization bit")


@dataclass(frozen=True, slots=True)
class DmaStreamSpec:
    route: int
    beat_bytes: int
    capacity_bytes: int

    def __post_init__(self) -> None:
        if type(self.route) is not int or self.route < 0:
            raise ValueError("invalid DMA route")
        positive(beat=self.beat_bytes, capacity=self.capacity_bytes)
        if self.capacity_bytes % self.beat_bytes:
            raise ValueError("stream capacity must contain whole beats")


@dataclass(frozen=True, slots=True)
class EnginePluginSpec:
    """The stream directions are named from DDR's viewpoint. Offsets count command words."""
    engine: Engine
    mmio_slots: tuple[int, ...] = ()
    dma_rd_sinks: tuple[DmaStreamSpec, ...] = ()
    dma_wr_srcs: tuple[DmaStreamSpec, ...] = ()
    lane_ports: tuple[LanePort, ...] = ()
    sync_events: tuple[SyncEventSpec, ...] = ()
    area_cost: FpgaResourceCost | None = None
    numeric_plugin: str | None = None
    timing_plugin: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.engine, Engine):
            raise TypeError("invalid engine name")
        for values, kind in ((self.dma_rd_sinks, DmaStreamSpec), (self.dma_wr_srcs, DmaStreamSpec),
                             (self.sync_events, SyncEventSpec), (self.lane_ports, LanePort)):
            if not isinstance(values, tuple) or any(not isinstance(value, kind) for value in values):
                raise TypeError(f"invalid {kind.__name__} ports")
        if not isinstance(self.mmio_slots, tuple) or any(type(x) is not int for x in self.mmio_slots):
            raise TypeError("invalid MMIO slots")
        if self.area_cost is not None and not isinstance(self.area_cost, FpgaResourceCost):
            raise TypeError("invalid plugin area")
        if len(set(self.lane_ports)) != len(self.lane_ports):
            raise ValueError("duplicate lane port")


def validate_plugins(plugins: tuple[EnginePluginSpec, ...]) -> None:
    """Detect command, route and barrier collisions, including the fixed skeleton."""
    used = {
        "mmio": set(range(16)) | set(range(0x40, 0x60)) | set(range(0x70, 0x85)) | {0x86},
        "rd": {0, 1, 2, 3, 4}, "wr": {0}, "barrier": {0, 1, 2},
    }
    if len({p.engine for p in plugins}) != len(plugins):
        raise ValueError("duplicate engine")
    for p in plugins:
        for port, entries, width in (
            ("mmio", p.mmio_slots, 8),
            ("rd", tuple(s.route for s in p.dma_rd_sinks), 3),
            ("wr", tuple(s.route for s in p.dma_wr_srcs), 1),
            ("barrier", tuple(e.bit for e in p.sync_events), 4),
        ):
            for value in entries:
                if not 0 <= value < 1 << width or value in used[port]:
                    raise ValueError(f"{p.engine.value}: invalid or duplicate {port} slot {value}")
                used[port].add(value)


@dataclass(frozen=True, slots=True)
class LinearAttnEngine:
    enabled: bool = True
    heads_per_admission: int = 2
    statebuf_kb: int = 8
    mtp_double_rate: bool = False

    def __post_init__(self) -> None:
        _switches(self.enabled, self.mtp_double_rate)
        positive(heads_per_admission=self.heads_per_admission, statebuf_kb=self.statebuf_kb)
        if self.heads_per_admission not in (1, 2) or self.statebuf_kb not in (8, 16):
            raise ValueError("unsupported LA admission or StateBuf capacity")
        if self.mtp_double_rate and not self.enabled:
            raise ValueError("double-rate state writes require LA")

    @property
    def statebuf_bytes(self) -> int:
        return 1024 * self.statebuf_kb if self.enabled else 0

    @property
    def state_write_bytes(self) -> int:
        return 32 if self.mtp_double_rate else 16


@dataclass(frozen=True, slots=True)
class FlashAttnEngine:
    enabled: bool = True
    max_dim: int = 256
    has_sink: bool = False
    has_swa_left_bound: bool = False
    score_from_vrf: bool = False

    def __post_init__(self) -> None:
        _switches(self.enabled, self.has_sink, self.has_swa_left_bound, self.score_from_vrf)
        if not self.enabled and (self.has_sink or self.has_swa_left_bound or self.score_from_vrf):
            raise ValueError("FA side inputs require enabled FA")
        if type(self.max_dim) is not int or self.max_dim not in (128, 256, 512):
            raise ValueError("invalid FA head capacity")


@dataclass(frozen=True, slots=True)
class MoeMappingEngine:
    enabled: bool = True
    supported_topk: frozenset[int] = frozenset((MAX_TOPK,))
    max_tokens: int = 512
    max_experts: int = 256
    unbiased_score_gather: bool = False
    incremental_count: bool = True

    def __post_init__(self) -> None:
        _switches(self.enabled, self.unbiased_score_gather, self.incremental_count)
        positive(max_tokens=self.max_tokens, max_experts=self.max_experts)
        if (not isinstance(self.supported_topk, frozenset) or not self.supported_topk
                or any(type(k) is not int or not 1 <= k <= self.max_experts for k in self.supported_topk)):
            raise ValueError("invalid MoE top-k set")


@dataclass(frozen=True, slots=True)
class SparseSelectorEngine:
    enabled: bool = False
    topk: int = 512
    index_bits: int = 18
    count_bits: int = 19
    kv_iterator: bool = False

    def __post_init__(self) -> None:
        _switches(self.enabled, self.kv_iterator)
        positive(topk=self.topk, index_bits=self.index_bits, count_bits=self.count_bits)
        if self.kv_iterator and not self.enabled:
            raise ValueError("KV iterator requires the selector")
        if not self.index_bits < self.count_bits <= 64 or self.topk > (1 << self.index_bits):
            raise ValueError("selector count must represent every supported index plus one")


@dataclass(frozen=True, slots=True)
class OptionalEngines:
    la: LinearAttnEngine = LinearAttnEngine()
    fa: FlashAttnEngine = FlashAttnEngine()
    moe: MoeMappingEngine = MoeMappingEngine()
    selector: SparseSelectorEngine = SparseSelectorEngine()
    compressor: bool = False
    replayer: bool = False
    comm: bool = False

    def __post_init__(self) -> None:
        _switches(self.compressor, self.replayer, self.comm)
        if not (isinstance(self.la, LinearAttnEngine) and isinstance(self.fa, FlashAttnEngine)
                and isinstance(self.moe, MoeMappingEngine) and isinstance(self.selector, SparseSelectorEngine)):
            raise TypeError("invalid engine descriptor")

    def plugins(self, m: int, use_uram: bool) -> tuple[EnginePluginSpec, ...]:
        """Resolve the *enabled* ports. Unmeasured proposals have no implicit area or executor."""
        result: list[EnginePluginSpec] = []
        if self.la.enabled:
            la = self.la
            cost = FpgaResourceCost(1187, 2012, 2, dsp=6) * m
            buffer = (FpgaResourceCost(234, 147, uram=6) if use_uram else FpgaResourceCost(273, 555, 4))
            result.append(EnginePluginSpec(
                Engine.LA, (0x85,), (DmaStreamSpec(5, 32, la.statebuf_bytes),),
                (DmaStreamSpec(1, la.state_write_bytes, la.statebuf_bytes),),
                (LanePort.QUANT, LanePort.VRF_R1, LanePort.VRF_W1),
                (SyncEventSpec(6, False), *(SyncEventSpec(7+j, True) for j in range(la.heads_per_admission)),
                 SyncEventSpec(9, False)),
                cost + buffer * (la.statebuf_kb // 8), "numeric.la", "la"))
        if self.fa.enabled:
            ports: tuple[LanePort, ...] = (LanePort.DOT, LanePort.META, LanePort.Q)
            if self.fa.score_from_vrf:
                ports += (LanePort.VRF_R0,)
            result.append(EnginePluginSpec(
                Engine.FA, lane_ports=ports, sync_events=(SyncEventSpec(3, True), SyncEventSpec(4, True),
                                                         SyncEventSpec(5, False)),
                area_cost=FpgaResourceCost(1238, 2067, 3) * m, numeric_plugin="numeric.fa", timing_plugin="fa"))
        if self.moe.enabled:
            cost = FpgaResourceCost(312, 226, uram=4) if use_uram else FpgaResourceCost(314, 226, 6)
            result.append(EnginePluginSpec(Engine.MOE, (0x90,), lane_ports=(LanePort.C,), area_cost=cost,
                                           numeric_plugin="numeric.ffn", timing_plugin="moe"))
        if self.selector.enabled:
            result.append(EnginePluginSpec(Engine.SELECTOR, (0xA0,), lane_ports=(LanePort.INDEX,)))
        for engine, enabled, slot in ((Engine.COMPRESSOR, self.compressor, 0xB0),
                                      (Engine.REPLAYER, self.replayer, 0xC0),
                                      (Engine.COMM, self.comm, 0xD0)):
            if enabled:
                result.append(EnginePluginSpec(engine, (slot,)))
        validate_plugins(tuple(result))
        return tuple(result)
