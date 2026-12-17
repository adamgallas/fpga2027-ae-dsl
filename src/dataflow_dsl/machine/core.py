"""Physical units shared by every machine. Sizes count *per-lane* elements unless labelled."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


ACT_RANGE_ELEMENTS = 1 << 13  # ACT_RANGE.base and ACT_RANGE.length_minus_one


def positive(**fields: int) -> None:
    for name, value in fields.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


class WeightFormat(StrEnum):
    INT4 = "int4"
    INT8 = "int8"
    MXFP4 = "mxfp4"
    FP8 = "fp8"
    BF16 = "bf16"


class DmaInterface(StrEnum):
    NATIVE = "native"
    AXI = "axi"


@dataclass(frozen=True, slots=True)
class FpgaResourceCost:
    lut: int = 0
    ff: int = 0
    bram36: int = 0
    uram: int = 0
    dsp: int = 0

    @property
    def components(self) -> tuple[int, int, int, int, int]:
        return self.lut, self.ff, self.bram36, self.uram, self.dsp

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in self.components):
            raise ValueError("resource counts must be nonnegative integers")

    def __add__(self, other: FpgaResourceCost) -> FpgaResourceCost:
        return FpgaResourceCost(*(a + b for a, b in zip(self.components, other.components)))

    def __mul__(self, n: int) -> FpgaResourceCost:
        return FpgaResourceCost(*(a * n for a in self.components))

    def fits(self, limit: FpgaResourceCost) -> bool:
        return all(a <= b for a, b in zip(self.components, limit.components))


@dataclass(frozen=True, slots=True)
class PlatformProfile:
    """A scheduling budget. Peak bytes/clk are at the core interface, prior to stalls."""
    board: str = "simulation"
    part: str = ""
    clock_hz: int = 300_000_000
    dma: DmaInterface = DmaInterface.NATIVE
    read_bytes_per_cycle: int = 128
    write_bytes_per_cycle: int = 128
    ram_bytes: int = 32768
    budget: FpgaResourceCost | None = None
    clock_gating: bool = False
    monitor: bool = False
    mux: bool = False
    share_rom: bool = False
    lane_opt: str = "baseline"

    def __post_init__(self) -> None:
        positive(clock_hz=self.clock_hz, ram_bytes=self.ram_bytes, read=self.read_bytes_per_cycle,
                 write=self.write_bytes_per_cycle)
        if (not isinstance(self.board, str) or not self.board or not isinstance(self.part, str) or
                self.budget is not None and not isinstance(self.budget, FpgaResourceCost)):
            raise TypeError("invalid board or resource budget")
        if any(type(v) is not bool for v in (self.clock_gating, self.monitor, self.mux, self.share_rom)):
            raise TypeError("board switches must be boolean")
        if self.lane_opt not in ("baseline", "local", "pair"):
            raise ValueError("invalid lane optimization")
        if not isinstance(self.dma, DmaInterface):
            raise TypeError("use a DmaInterface")


# Configurable design-space ceilings. The PCIe profiles use a conservative
# accelerator allocation, leaving headroom for the shell, DDR and interconnect.
PROFILES = {
    "zu3eg": PlatformProfile("zu3eg", "xczu3eg-sfvc784-2-i", 266_533_000,
                             budget=FpgaResourceCost(70560, 141120, 216, 0, 360)),
    "zu4ev": PlatformProfile("zu4ev", "xczu4ev-sfvc784-2-i", 266_533_000,
                             budget=FpgaResourceCost(87840, 175680, 128, 48, 728)),
    "zu5ev": PlatformProfile("zu5ev", "xczu5ev-sfvc784-2-i", 266_533_000,
                             budget=FpgaResourceCost(117120, 234240, 144, 64, 1248)),
    "u200": PlatformProfile("u200", "xcu200-fsgd2104-2-e", 300_000_000, DmaInterface.AXI, 64, 64,
                            budget=FpgaResourceCost(900000, 1800000, 1800, 800, 5000)),
    "u250": PlatformProfile("u250", "xcu250-figd2104-2L-e", 300_000_000, DmaInterface.AXI, 64, 64,
                            budget=FpgaResourceCost(1300000, 2600000, 2000, 1000, 9000)),
}


# Hardware defaults come first, as in boards.tcl.
BOARD_LANES = {"zu3eg": (4,), "zu4ev": (4, 6), "zu5ev": (8, 6, 4), "u200": (4,), "u250": (4,)}


@dataclass(frozen=True, slots=True)
class CoreSkeleton:
    m: int = 4
    n: int = 4
    axpy_groups: int = 2
    mem_addr_bits: int = 40
    supported_wfmt: frozenset[WeightFormat] = frozenset((WeightFormat.INT4, WeightFormat.INT8))
    use_uram: bool = False
    act_elements: int = 8064
    scale_elements: int = 128
    vrf_elements: int = 4096
    meta_elements: int = 8192
    wkv_beats: int = 512
    dot_beats: int = 512
    vpu_queue_depth: int = 32
    max_queue_depth: int = 32
    fa_queue_depth: int = 4
    ticket_bits: int = 8

    def __post_init__(self) -> None:
        positive(m=self.m, n=self.n, axpy_groups=self.axpy_groups, mem_addr_bits=self.mem_addr_bits,
                 act=self.act_elements, scale=self.scale_elements, vrf=self.vrf_elements, meta=self.meta_elements,
                 wkv=self.wkv_beats, dot=self.dot_beats, vpu_q=self.vpu_queue_depth, max_q=self.max_queue_depth,
                 fa_q=self.fa_queue_depth, ticket_bits=self.ticket_bits)
        if self.m not in (2, 4, 6, 8) or self.n > 15 or self.axpy_groups > 15 or self.mem_addr_bits > 64:
            raise ValueError("invalid lane count, array shape or address width")
        if self.act_elements % 64 or self.act_elements > 64 * self.scale_elements:
            raise ValueError("ActBuf needs whole groups and space for every scale")
        if not isinstance(self.supported_wfmt, frozenset) or not self.supported_wfmt or any(
                not isinstance(w, WeightFormat) for w in self.supported_wfmt):
            raise TypeError("supported_wfmt must be a non-empty frozenset of WeightFormat")
        if type(self.use_uram) is not bool:
            raise TypeError("use_uram must be a boolean")

    @property
    def addressable_act(self) -> int:
        """A larger physical bank can still serve the existing ACT command ABI."""
        return min(self.act_elements, ACT_RANGE_ELEMENTS)
