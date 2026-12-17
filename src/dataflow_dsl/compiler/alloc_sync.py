"""Physical footprints, live intervals and wrapping producer tickets."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from math import lcm

from ..backend.errors import LoweringError
from ..ir.tile import Tile
from ..kernels.actbuf import DATA_CAPACITY, GROUP, SCALE_CAPACITY, QactSpan


class Bank(Enum):
    ACT = auto()
    VRF = auto()
    META = auto()
    SCALAR = auto()


@dataclass(frozen=True, slots=True)
class Region:
    """An inclusive lifetime. ILV size is the logical length of each column."""
    name: str
    bank: Bank
    size: int
    first: int
    last: int
    alignment: int = 1
    qact: bool = False
    dma: bool = False
    base: int | None = None
    ilv_columns: int = 0

    def footprint(self, start: int, *, capacity: int = DATA_CAPACITY,
                  scale_elements: int = SCALE_CAPACITY) -> tuple[range, ...]:
        if self.qact:
            span = QactSpan(start, self.size, capacity)
            return span.data, span.dma_scales(scale_elements) if self.dma else span.scales
        if self.ilv_columns:
            pitch = ((self.size + 3) // 4) * 8
            return tuple(row for j in range(self.ilv_columns)
                         for row in ilv_footprint(start + (j // 2) * pitch + (j % 2) * 4, self.size))
        return (range(start, start+self.size),)


def lifetime(tile: Tile, producers: Iterable[int]) -> tuple[int, int]:
    """Inclusive reservation from first producer through every matching read.

    Reserve the entire consuming task, including the next period for a
    loop-carried read. The caller may widen this interval for async engines,
    overlapping tiles or storage inherited across procedure boundaries.
    """
    ids = frozenset(producers)
    if not ids or min(ids) < 0 or max(ids) >= len(tile.tasks):
        raise LoweringError("missing or invalid producer in lifetime")
    starts = tile.pipeline.starts
    first = min(starts[j] for j in ids)
    last = first
    for i, task in enumerate(tile.tasks):
        end = starts[i] + max(1, task.duration) - 1
        if i in ids or ids.intersection(task.inputs):
            last = max(last, end)
        if ids.intersection(task.carried):
            last = max(last, end + tile.pipeline.ii)
    return first, last


def ilv_footprint(base: int, n: int) -> tuple[range, ...]:
    """Two token pairs per half-bank. VW1 clears the unused lane of an odd pair."""
    if not 1 <= n <= 256 or base < 0 or base % 4:
        raise LoweringError("invalid probability column")
    padded = n + n % 2
    return tuple(range(base+2*i, base+2*i+min(4, padded-i)) for i in range(0, n, 4))


def _mask(area: range) -> int:
    return ((1 << len(area)) - 1) << area.start


def allocate(regions: tuple[Region, ...], capacities: dict[Bank, int],
             *, scale_elements: int = SCALE_CAPACITY) -> dict[str, int]:
    """First fit in declaration order after ABI pins, over exact per-element masks.

    A single start candidate derived from the previous data end would miss
    both holes between ILV columns and the end of a padded LD scale write.
    Data and scales move at different rates as the candidate base advances.
    """
    ordered = tuple(sorted(regions, key=lambda r: r.base is None))
    try:
        return _first_fit(ordered, capacities, scale_elements=scale_elements)
    except LoweringError:
        # A short-lived small row may strand space at both ends of the
        # bank. Retry with long-lived or larger footprints placed first.
        largest = tuple(sorted(ordered, key=lambda r: (
            r.base is None, -r.size * max(r.ilv_columns, 1), r.first - r.last)))
        if largest == ordered:
            raise
        return _first_fit(largest, capacities, scale_elements=scale_elements)


def _first_fit(regions: tuple[Region, ...], capacities: dict[Bank, int],
               *, scale_elements: int) -> dict[str, int]:
    placed: dict[str, int] = {}
    used: list[tuple[Region, int]] = []
    for r in regions:
        cap = capacities.get(r.bank, 0)
        if (r.size <= 0 or r.first > r.last or r.name in placed or r.alignment <= 0
                or r.ilv_columns < 0 or (r.ilv_columns and r.qact)
                or (r.ilv_columns or r.qact) and r.bank != Bank.ACT
                or r.qact and r.size % GROUP):
            raise LoweringError(f"invalid lifetime or layout for {r.name}")
        if r.size > cap or r.size * r.ilv_columns > cap:
            raise LoweringError(f"no safe allocation for {r.name} in {r.bank.name}")
        unit = lcm(r.alignment, 512 if r.dma and r.qact else GROUP if r.qact else 4 if r.ilv_columns else 1)
        try:
            areas = r.footprint(0, capacity=cap, scale_elements=scale_elements)
        except ValueError as error:
            raise LoweringError(f"no safe allocation for {r.name}: {error}") from error
        data = _mask(areas[0])
        scales = 0
        if r.qact:
            scales = _mask(areas[1])
        else:
            for area in areas[1:]:
                data |= _mask(area)
        limit = cap - data.bit_length()
        if r.qact:
            # Shifting data by GROUP shifts the (possibly DMA-padded) scale span by one.
            remaining = cap + scale_elements - areas[1].stop
            limit = min(limit, remaining * GROUP)
        occupied = 0
        for old, bits in used:
            if old.bank == r.bank and old.last >= r.first and old.first <= r.last:
                occupied |= bits
        candidates = range(0, limit + 1, unit) if r.base is None else (r.base,)
        for start in candidates:
            if not 0 <= start <= limit or start % unit:
                continue
            bits = (data << start) | (scales << (start // GROUP))
            if occupied & bits:
                continue
            placed[r.name] = start
            used.append((r, bits))
            break
        else:
            raise LoweringError(f"no safe allocation for {r.name} in {r.bank.name}")
    return placed


def check_ticket(produced: int, need: int) -> None:
    if not 0 <= produced - need <= 127:
        raise LoweringError(f"ambiguous wrapping ticket {need}, producer at {produced}")
