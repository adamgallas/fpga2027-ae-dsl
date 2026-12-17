"""Backend row mapping and completion ledger for logical cache accesses.

No tensor or byte-address allocation. Model code uses absolute token positions;
these plans split circular transfers and protect outstanding reads. The capacity
rule matches llm_dsl.hardware.cache_storage_rows, without importing that project.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..ir.expr import evaluate
from ..ir.nodes import SemanticProgram
from ..ir.types import ResourceRole, Space


def cache_storage_rows(max_tokens: int, window: int | None, m: int) -> int:
    for name, value in (("max_tokens", max_tokens), ("m", m)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if window is None:
        return max_tokens
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")
    return min(max_tokens, window + m - 1)


@dataclass(frozen=True, slots=True)
class CacheSpan:
    logical_begin: int
    slot_begin: int
    rows: int


@dataclass(frozen=True, slots=True)
class CacheStorage:
    resource: str
    max_tokens: int
    row_dim: int
    window: int | None
    m: int

    def __post_init__(self) -> None:
        cache_storage_rows(self.max_tokens, self.window, self.m)
        if type(self.row_dim) is not int or self.row_dim <= 0:
            raise ValueError("cache row dimension must be a positive integer")

    @property
    def capacity(self) -> int:
        return cache_storage_rows(self.max_tokens, self.window, self.m)

    def spans(self, begin: int, end: int) -> tuple[CacheSpan, ...]:
        if type(begin) is not int or type(end) is not int:
            raise ValueError("cache positions must be integers")
        if not 0 <= begin < end <= self.max_tokens:
            raise ValueError("invalid logical cache range")
        count = end - begin
        if count > self.capacity:
            raise ValueError("cache transfer exceeds retained capacity")
        slot = begin % self.capacity
        first = min(count, self.capacity - slot)
        result: tuple[CacheSpan, ...] = (CacheSpan(begin, slot, first),)
        if first < count:
            result += (CacheSpan(begin + first, 0, count - first),)
        return result


def plan_cache_storage(program: SemanticProgram) -> dict[str, CacheStorage]:
    """Bind static cache declarations to guarded row storage for this hardware.

    Resource-family indices select independent instances of the same plan.
    Symbolic dimensions must be bound before this step; no guessed capacity.
    """
    plans = {}
    for resource in program.resources:
        if resource.role != ResourceRole.CACHE:
            continue
        if resource.space != Space.DRAM or resource.shape is None or len(resource.shape) != 2:
            raise ValueError("cache storage requires a rank-two DRAM declaration")
        try:
            maximum, dim = (evaluate(e, {}) for e in resource.shape)
            window = None if resource.window is None else evaluate(resource.window, {})
        except KeyError as error:
            raise ValueError("bind symbolic cache dimensions before storage planning") from error
        plans[resource.id] = CacheStorage(resource.id, maximum, dim, window, program.hardware.m)
    return plans


@dataclass(frozen=True, slots=True)
class CacheTransfer:
    begin: int
    end: int
    spans: tuple[CacheSpan, ...]


class CacheCursor:
    """Metadata-only reference protocol for one selected cache instance.

    A published prefix comes from an entry contract or completed writes. Reads
    pin their rows until completion; issuing a write never publishes its data.
    The initial subset serializes writes per instance. No DMA engine is implied.
    """
    def __init__(self, storage: CacheStorage, *, published_end: int = 0) -> None:
        if type(published_end) is not int or not 0 <= published_end <= storage.max_tokens:
            raise ValueError("invalid cache entry progress")
        self.storage = storage
        self.published_end = published_end
        self._reads: list[CacheTransfer] = []
        self._write: CacheTransfer | None = None

    def begin_write(self, begin: int, end: int) -> CacheTransfer:
        spans = self.storage.spans(begin, end)
        if self._write is not None:
            raise ValueError("complete the preceding write before another cache append")
        if begin != self.published_end:
            raise ValueError("cache writes must append at published progress")
        if end - begin > self.storage.m:
            raise ValueError("cache write exceeds the hardware token tile")
        retained_begin = max(0, end - self.storage.capacity)
        if any(read.begin < retained_begin for read in self._reads):
            raise ValueError("cache overwrite would destroy an outstanding read")
        transfer = CacheTransfer(begin, end, spans)
        self._write = transfer
        return transfer

    def complete_write(self, transfer: CacheTransfer) -> None:
        if self._write is None or transfer is not self._write:
            raise ValueError("cache write completion does not match this instance")
        self.published_end = transfer.end
        self._write = None

    def begin_read(self, begin: int, end: int) -> CacheTransfer:
        spans = self.storage.spans(begin, end)
        if end > self.published_end:
            raise ValueError("cache rows have not been published")
        overwrite_end = self._write.end if self._write is not None else self.published_end
        if begin < max(0, overwrite_end - self.storage.capacity):
            raise ValueError("cache rows were overwritten or are reserved for overwrite")
        transfer = CacheTransfer(begin, end, spans)
        self._reads.append(transfer)
        return transfer

    def complete_read(self, transfer: CacheTransfer) -> None:
        for index, pending in enumerate(self._reads):
            if transfer is pending:
                del self._reads[index]
                return
        raise ValueError("cache read completion does not match this instance")
