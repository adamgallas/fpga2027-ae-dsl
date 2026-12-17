"""Physical ActBuf spans for the special-vpu dense DOT data path.

Lengths and bases are per-lane, measured in 18-bit elements. One QACT
group occupies a contiguous data range and a disjoint scale location.
"""
from dataclasses import dataclass
from enum import IntEnum

from ..machine.core import CoreSkeleton


DATA_CAPACITY = CoreSkeleton().act_elements
SCALE_CAPACITY = CoreSkeleton().scale_elements
GROUP = 64


class Context(IntEnum):
    LD = 0
    VW0 = 1
    VW1 = 2
    GEMM = 3
    ST = 4
    VR = 5


@dataclass(frozen=True, slots=True)
class QactSpan:
    """Complete 64-element groups, with optional DMA padding for LD and ST."""

    base: int
    length: int
    capacity: int = DATA_CAPACITY

    def __post_init__(self) -> None:
        if any(type(n) is not int or n % GROUP for n in (self.base, self.length)):
            raise ValueError("QACT base and length must preserve a 64-element scale group")
        if self.base < 0 or self.length <= 0 or self.base + self.length > self.capacity:
            raise ValueError(f"QACT span {self} exceeds ActBuf data capacity {self.capacity}")

    @property
    def data(self) -> range:
        return range(self.base, self.base + self.length)

    @property
    def scales(self) -> range:
        return range(self.capacity + self.base // GROUP, self.capacity + self.data.stop // GROUP)

    def dma_scales(self, scale_elements: int = SCALE_CAPACITY) -> range:
        """LD and ST transfer eight scales at a time, even at a short tail."""
        if self.base % 512:
            raise ValueError("QACT LD/ST requires a 512-element aligned base")
        scales = range(self.scales.start, (self.scales.stop + 7) // 8 * 8)
        if scales.stop > self.capacity + scale_elements:
            raise ValueError("padded QACT scale word exceeds the ActBuf scale area")
        return scales

    def overlaps(self, other: "QactSpan") -> bool:
        # Both are full groups, so scale overlap is exactly data overlap.
        return self.base < other.data.stop and other.base < self.data.stop


@dataclass(frozen=True, slots=True)
class DotAccess:
    """One physical PUSH or POP and the operation whose edge it realizes."""

    context: Context
    span: QactSpan
    operation: str

    def __post_init__(self) -> None:
        if self.context is not Context.GEMM and self.context is not Context.VW0:
            raise ValueError("a dense DOT region requires GEMM or VW0")
