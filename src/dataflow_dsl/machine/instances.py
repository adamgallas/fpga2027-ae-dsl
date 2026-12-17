"""Immutable machine composition, firmware compatibility and physical register checks."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import IntFlag
from functools import lru_cache
from hashlib import sha256
import json
from typing import TYPE_CHECKING

from .core import CoreSkeleton, PlatformProfile, WeightFormat
from .plugins import EnginePluginSpec, FlashAttnEngine, OptionalEngines
from .vpu_features import AccModeCap, EdgeCap, InputModCap, RrTargetCap, SfuBank, VpuMicroFeatures

if TYPE_CHECKING:
    from ..compiler.target import Geometry


class Capability(IntFlag):
    """Positive features. This mask is separate from both legacy hardware and build records."""
    FA = 1 << 0
    LA = 1 << 1
    MOE = 1 << 2
    SELECTOR = 1 << 3
    KV_ITERATOR = 1 << 4
    COMPRESSOR = 1 << 5
    REPLAYER = 1 << 6
    COMM = 1 << 7
    SINK = 1 << 8
    SWA = 1 << 9
    VRF_QK = 1 << 10
    UNBIASED = 1 << 11
    STREAM_COUNT = 1 << 12
    GELU_TANH = 1 << 13
    GELU_ERF = 1 << 14
    SIGNED_SUM = 1 << 15
    FUSED_LN = 1 << 16
    SEGMENTED = 1 << 17
    RELU = 1 << 18
    CLAMP = 1 << 19
    RR_VECTOR = 1 << 20
    FA_VRF = 1 << 21
    INDEX = 1 << 22
    DECAY_INDEPENDENT = 1 << 23
    SQRTSOFTPLUS = 1 << 24


VPU_CAPS = {
    SfuBank.GELU_TANH: Capability.GELU_TANH, SfuBank.GELU_ERF: Capability.GELU_ERF,
    SfuBank.SQRTSOFTPLUS: Capability.SQRTSOFTPLUS, AccModeCap.SIGNED_SUM: Capability.SIGNED_SUM,
    AccModeCap.SEGMENTED_ACC: Capability.SEGMENTED, AccModeCap.DECAY_NO_ACC: Capability.DECAY_INDEPENDENT,
    InputModCap.FUSED_LN_NORM: Capability.FUSED_LN, InputModCap.P_RELU: Capability.RELU,
    InputModCap.P_CLAMP_ASYM: Capability.CLAMP, RrTargetCap.VRF_VECTOR: Capability.RR_VECTOR,
    EdgeCap.FA_O_TO_VRF: Capability.FA_VRF, EdgeCap.VRF_TO_INDEX_PORT: Capability.INDEX,
    EdgeCap.VRF_TO_FA_QK: Capability.VRF_QK,
}


@dataclass(frozen=True, slots=True)
class MachineSpec:
    core: CoreSkeleton = CoreSkeleton()
    vpu: VpuMicroFeatures = VpuMicroFeatures()
    engines: OptionalEngines = OptionalEngines()
    platform: PlatformProfile = PlatformProfile()

    def __post_init__(self) -> None:
        if not (isinstance(self.core, CoreSkeleton) and isinstance(self.vpu, VpuMicroFeatures)
                and isinstance(self.engines, OptionalEngines) and isinstance(self.platform, PlatformProfile)):
            raise TypeError("expected resolved machine descriptors")
        if self.engines.la.mtp_double_rate and self.core.m < 4:
            raise ValueError("MTP4 requires at least four lanes")
        if self.engines.fa.score_from_vrf != (EdgeCap.VRF_TO_FA_QK in self.vpu.datapath_edges):
            raise ValueError("VRF to FA.QK must be enabled at both ends")
        if EdgeCap.FA_O_TO_VRF in self.vpu.datapath_edges and not self.engines.fa.enabled:
            raise ValueError("FA.O to VRF requires FA")
        if EdgeCap.VRF_TO_INDEX_PORT in self.vpu.datapath_edges and not self.engines.selector.enabled:
            raise ValueError("VRF to index requires a selector")
        if self.core.use_uram and self.platform.budget and not self.platform.budget.uram:
            raise ValueError("requested URAM on a platform without URAM")
        self.engines.plugins(self.core.m, self.core.use_uram)

    @property
    def plugins(self) -> tuple[EnginePluginSpec, ...]:
        return self.engines.plugins(self.core.m, self.core.use_uram)

    @property
    def mask(self) -> int:
        e = self.engines
        caps = Capability(0)
        for cap, enabled in (
            (Capability.FA, e.fa.enabled), (Capability.LA, e.la.enabled), (Capability.MOE, e.moe.enabled),
            (Capability.SELECTOR, e.selector.enabled), (Capability.KV_ITERATOR, e.selector.enabled and e.selector.kv_iterator),
            (Capability.SINK, e.fa.enabled and e.fa.has_sink), (Capability.SWA, e.fa.enabled and e.fa.has_swa_left_bound),
            (Capability.UNBIASED, e.moe.enabled and e.moe.unbiased_score_gather),
            (Capability.STREAM_COUNT, e.moe.enabled and e.moe.incremental_count),
            (Capability.COMPRESSOR, e.compressor), (Capability.REPLAYER, e.replayer), (Capability.COMM, e.comm),
        ):
            if enabled:
                caps |= cap
        for extension in self.vpu.extensions:
            caps |= VPU_CAPS[extension]
        return int(caps)

    @property
    def limits(self) -> dict[str, int]:
        """Physical monotone bounds. Absent engines expose no reachable storage."""
        e, core = self.engines, self.core
        fixed = dict(fa_dim=e.fa.max_dim if e.fa.enabled else 0, statebuf_bytes=e.la.statebuf_bytes,
                     moe_tokens=e.moe.max_tokens if e.moe.enabled else 0,
                     experts=e.moe.max_experts if e.moe.enabled else 0,
                     selection=e.selector.topk if e.selector.enabled else 0,
                     index_bits=e.selector.index_bits if e.selector.enabled else 0,
                     count_bits=e.selector.count_bits if e.selector.enabled else 0,
                     ram_bytes=self.platform.ram_bytes)
        return {k: fixed[k] if k in fixed else getattr(core, k) for k in _MINIMUM}

    @property
    def fingerprint(self) -> str:
        return _digest(self)

    @property
    def hw_params(self) -> int:
        """Current mmio_router register at CMD_BASE + 0x3c. No FA or SFU bits here."""
        c, la = self.core, self.engines.la
        depth = (la.statebuf_bytes // 16).bit_length() - 1 if la.enabled else 0
        return (c.m | (c.n << 8) | (c.axpy_groups << 12) | depth << 16 | int(la.mtp_double_rate) << 20)

    def require(self, requirements: Requirements) -> None:
        errors = check(self, requirements)
        if errors:
            raise ValueError("; ".join(errors))

    @classmethod
    def baseline(cls, fa_max_dim: int = 256) -> MachineSpec:
        return cls(engines=OptionalEngines(fa=FlashAttnEngine(max_dim=fa_max_dim)))


# A specification in this package is always a resolved instance. Candidate
# generation and parameter sweeps live in compiler.explore.
MachineInstance = MachineSpec


def record(value: object) -> object:
    """Deterministic object representation, independent of set traversal and hash seed."""
    if hasattr(value, "__dataclass_fields__"):
        data = {k: record(getattr(value, k)) for k in value.__dataclass_fields__}
        # Preserve the serialized form and fingerprint of existing machines.
        if isinstance(value, PlatformProfile):
            if not value.share_rom:
                del data["share_rom"]
            if value.lane_opt == "baseline":
                del data["lane_opt"]
        return data
    if isinstance(value, frozenset):
        return sorted(value)
    return value


@lru_cache(maxsize=256)
def _digest(machine: MachineSpec) -> str:
    return sha256(json.dumps(record(machine), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Requirements:
    """Exact ABI, feature subset and monotonic minima of an executable or workload."""
    m: int = 4
    n: int = 4
    axpy_groups: int = 2
    mtp_double_rate: bool = False
    ticket_bits: int = 8
    table_hash: str = VpuMicroFeatures().table_hash
    features: Capability = Capability(0)
    weight_formats: frozenset[WeightFormat] = frozenset()
    topk: frozenset[int] = frozenset()
    fa_dim: int = 0
    la_heads: int = 0
    statebuf_bytes: int = 0
    moe_tokens: int = 0
    experts: int = 0
    selection: int = 0
    index_bits: int = 0
    count_bits: int = 0
    mem_addr_bits: int = 0
    ram_bytes: int = 0
    act_elements: int = 0
    scale_elements: int = 0
    vrf_elements: int = 0
    meta_elements: int = 0
    wkv_beats: int = 0
    dot_beats: int = 0
    vpu_queue_depth: int = 0
    max_queue_depth: int = 0
    fa_queue_depth: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.features, Capability) or int(self.features) & ~int(sum(Capability)):
            raise ValueError("unknown hardware requirement")
        if not isinstance(self.weight_formats, frozenset) or any(not isinstance(w, WeightFormat)
                                                                  for w in self.weight_formats):
            raise TypeError("invalid format requirements")
        if not isinstance(self.topk, frozenset) or any(type(k) is not int or k <= 0 for k in self.topk):
            raise ValueError("invalid top-k requirements")
        if type(self.table_hash) is not str or len(self.table_hash) != 64 or any(
                c not in "0123456789abcdef" for c in self.table_hash):
            raise ValueError("expected a SHA256 template hash")
        if type(self.mtp_double_rate) is not bool or type(self.la_heads) is not int or self.la_heads not in (0, 1, 2):
            raise ValueError("invalid LA requirements")
        if any(type(v) is not int for v in (self.m, self.n, self.axpy_groups, self.ticket_bits)) or self.ticket_bits <= 0:
            raise ValueError("invalid ABI widths")
        if self.m not in (2, 4, 6, 8) or not 1 <= self.n <= 15 or not 1 <= self.axpy_groups <= 15:
            raise ValueError("invalid machine ABI")
        if any(type(getattr(self, key)) is not int or getattr(self, key) < 0 for key in _MINIMUM):
            raise ValueError("negative or non-integer minimum")

    @property
    def mask(self) -> int:
        caps = self.features
        if self.fa_dim or caps & (Capability.SWA | Capability.SINK | Capability.VRF_QK | Capability.FA_VRF):
            caps |= Capability.FA
        if self.la_heads or self.statebuf_bytes or self.mtp_double_rate:
            caps |= Capability.LA
        if self.experts or self.topk or self.moe_tokens or caps & (Capability.UNBIASED | Capability.STREAM_COUNT):
            caps |= Capability.MOE
        if self.selection or self.index_bits or self.count_bits or caps & (Capability.KV_ITERATOR | Capability.INDEX):
            caps |= Capability.SELECTOR
        return int(caps)

    @property
    def hw_params_guard(self) -> tuple[int, int, int]:
        rows = (self.statebuf_bytes + 15) // 16
        exact = self.m | self.n << 8 | self.axpy_groups << 12 | int(self.mtp_double_rate) << 20
        return 0x10FFFF, exact, max(0, rows - 1).bit_length()

    def c_guard(self, expression: str) -> str:
        mask, value, depth = self.hw_params_guard
        condition = f"(({expression}) & 0x{mask:x}u) == 0x{value:x}u"
        if depth:
            condition += f" && ((({expression}) >> 16) & 15u) >= {depth}u"
        return f"({condition})"

    def accepts_hw_params(self, value: int) -> bool:
        mask, exact, depth = self.hw_params_guard
        return value & mask == exact and (value >> 16) & 15 >= depth

    def combine(self, other: Requirements) -> Requirements:
        """Join two sets of requirements for deployment on a single bitstream."""
        for key in (*_EXACT, "la_heads"):
            a, b = getattr(self, key), getattr(other, key)
            if a != b and (key != "la_heads" or a and b):
                raise ValueError(f"incompatible executable ABIs for {key}: {a} vs {b}")
        return replace(self, features=self.features | other.features, la_heads=self.la_heads or other.la_heads,
                       weight_formats=self.weight_formats | other.weight_formats, topk=self.topk | other.topk,
                       **{key: max(getattr(self, key), getattr(other, key)) for key in _MINIMUM})


_EXACT = ("m", "n", "axpy_groups", "mtp_double_rate", "ticket_bits", "table_hash")
_MINIMUM = tuple(f.name for f in fields(Requirements) if f.name not in
                 (*_EXACT, "features", "weight_formats", "topk", "la_heads"))


def check(machine: MachineSpec, requirements: Requirements) -> tuple[str, ...]:
    """All unsatisfied obligations in stable order, without a first-error short circuit."""
    c, e, r = machine.core, machine.engines, requirements
    errors: list[str] = []
    exact = dict(m=c.m, n=c.n, axpy_groups=c.axpy_groups, mtp_double_rate=e.la.mtp_double_rate,
                 ticket_bits=c.ticket_bits, table_hash=machine.vpu.table_hash)
    for key, actual in exact.items():
        if actual != getattr(r, key):
            errors.append(f"{key} ABI: expected {getattr(r, key)}, got {actual}")
    if r.la_heads and e.la.heads_per_admission != r.la_heads:
        errors.append(f"heads_per_admission ABI: expected {r.la_heads}, got {e.la.heads_per_admission}")
    errors.extend(f"missing {cap.name}" for cap in Capability if r.mask & ~machine.mask & cap)
    errors.extend(f"unsupported weight format {f.value}" for f in sorted(r.weight_formats - c.supported_wfmt))
    topk = e.moe.supported_topk if e.moe.enabled else frozenset()
    errors.extend(f"unsupported MoE top-{k}" for k in sorted(r.topk - topk))
    for key, actual in machine.limits.items():
        minimum = getattr(r, key)
        if actual < minimum:
            errors.append(f"{key}: need >= {minimum}, got {actual}")
    return tuple(errors)


def requirements_for(geometry: Geometry, request: int = 512, *, core: CoreSkeleton | None = None) -> Requirements:
    """Infer engines from the model and reserve the ActBuf used to specialize placement."""
    if type(request) is not int or request <= 0:
        raise ValueError("invalid route window")
    g = geometry.physical
    has_fa = g.layers >= g.period
    # Before placement, DSE needs the minimum for a single resident row.
    # Once specialized, the code may use extra room, e.g. a second P slot.
    minimum = max(n for n, _ in g.act_requirements())
    act = max(minimum, core.addressable_act) if core else minimum
    scales = max((act + 63)//64, min(core.scale_elements, (act+511)//512*8) if core else 0)
    return Requirements(
        weight_formats=frozenset((WeightFormat.INT4, WeightFormat.INT8)) if has_fa else frozenset((WeightFormat.INT4,)),
        topk=frozenset((g.topk,)) if g.experts else frozenset(),
        fa_dim=g.head if has_fa else 0, la_heads=2 if g.keys else 0,
        statebuf_bytes=8192 if g.keys else 0, moe_tokens=request if g.experts else 0, experts=g.experts,
        mem_addr_bits=40, act_elements=act, scale_elements=scales, vrf_elements=4096, meta_elements=8192,
        wkv_beats=512, dot_beats=512, vpu_queue_depth=32, max_queue_depth=32,
        fa_queue_depth=4 if has_fa else 0)
