"""Lazy model inputs at the byte addresses exported with an RV32 firmware bundle.

A read callback gets an absolute byte address and size. Dense .bin files may
instead be memory mapped and passed to from_buffer. No C parser or cross GCC
is needed when the firmware's ddr_bytes dictionary is available.
"""
from __future__ import annotations

from collections.abc import Buffer, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import struct
from typing import overload

from dataflow_image.schema import narrow, pack_bytes

from ..compiler.image import ImageLayoutPlan
from ..compiler.schedule import Schedule
from .attention import AttentionWeights, KVCache
from .ffn import ExpertWeights, MoeWeights
from .forward import ForwardResult, LayerWeights, ModelWeights, RotaryTable, Row, Rows, State
from .gdn import GdnState, GdnWeights
from .gemm import Weight


@dataclass(frozen=True, slots=True)
class _Table[T](Sequence[T]):
    size: int
    load: Callable[[int], T]

    def __len__(self) -> int:
        return self.size

    @overload
    def __getitem__(self, i: int) -> T: ...
    @overload
    def __getitem__(self, i: slice) -> tuple[T, ...]: ...
    def __getitem__(self, i: int | slice) -> T | tuple[T, ...]:
        if isinstance(i, slice):
            return tuple(self.load(j) for j in range(*i.indices(self.size)))
        return self.load(range(self.size)[i])


class PackedImage:
    def __init__(
        self, plan: Schedule, addresses: Mapping[str, int], read: Callable[[int, int], bytes],
    ) -> None:
        self.plan = plan
        self.g = plan.geometry.physical
        # The packed order is chosen by lowering. Historical ddr_bytes dictionaries
        # predate the explicit tile fields and use the geometric default.
        self._ug_tile = self.g.ug_tile
        self._shared_tile = self.g.expert_tile(self.g.shared)
        if isinstance(addresses, ImageLayoutPlan):
            addresses.validate()
            if addresses != ImageLayoutPlan.model(
                plan.geometry, plan.target, ug_tile=addresses.ug_tile,
                shared_tile=addresses.shared_tile, machine_sha256=addresses.machine_sha256,
                abi=addresses.abi, legacy_zero=addresses.legacy_zero,
            ):
                raise ValueError("image encoding differs from the schedule")
            self._ug_tile = addresses.ug_tile
            self._shared_tile = addresses.shared_tile
        for width, tile in ((self.g.inter, self._ug_tile), (self.g.shared, self._shared_tile)):
            if (width and not 64 <= tile <= min(1024, width)) or tile % 64 or (not width and tile):
                raise ValueError("invalid intermediate tile width")
        self.addr = dict(addresses)
        self._read = read
        if self.addr["DDR_BASE"] != plan.target.base or self.addr["EMBED_ROW_BYTES"] != 2 * self.g.hidden:
            raise ValueError("image base or row layout differs from target")
        if self.addr["ROPE_POS_BYTES"] != 2 * self.g.rotation:
            raise ValueError("RoPE width differs from target")

    @classmethod
    def from_buffer(cls, plan: Schedule, addresses: Mapping[str, int], image: Buffer) -> PackedImage:
        data = memoryview(image).cast("B")
        base = addresses["DDR_BASE"]
        if len(data) != addresses["DDR_END"] - base:
            raise ValueError("binary size differs from the firmware layout")
        return cls(plan, addresses, lambda addr, size: bytes(data[addr-base:addr-base+size]))

    def read(self, addr: int, size: int) -> bytes:
        if size < 0 or not self.addr["DDR_BASE"] <= addr <= self.addr["DDR_END"] - size:
            raise ValueError(f"read outside model image at {addr:#x}")
        data = self._read(addr, size)
        if len(data) != size:
            raise ValueError(f"short read of {size} bytes at {addr:#x}")
        return data

    def words(self, addr: int, n: int) -> Row:
        return struct.unpack(f"<{n}H", self.read(addr, n * 2))

    def matrix(self, addr: int, k: int, n: int, pack: int = 16, *, wide: bool = False) -> Weight:
        size = pack_bytes(k, n, pack, wide)
        return Weight.from_packed(self.read(addr, size), k, n, pack, wide=wide)

    def _expert(self, base: int, width: int, *, shared: bool = False) -> ExpertWeights:
        h, tile = self.g.hidden, self._shared_tile if shared else self._ug_tile
        parts = []
        for first in range(0, width, tile):
            count = 2 * min(tile, width - first)
            parts.append(self.matrix(base, h, count))
            base += pack_bytes(h, count)
        return ExpertWeights(Weight.concat(parts), self.matrix(base, width, h))

    def _ffn(self, base: int) -> ExpertWeights | MoeWeights:
        g, a = self.g, self.addr
        table = base + a["MOE_OFF_EXPERTS"]
        if not g.experts:
            return self._expert(table, g.inter)
        experts = _Table(g.experts, lambda e: self._expert(table + e * a["MOE_EXPERT_STRIDE"], g.inter))
        return MoeWeights(
            self.matrix(base + a["MOE_OFF_ROUTER"], g.hidden, g.experts,
                        wide=self.plan.target.profile.wide_router), experts,
            self._expert(base + a["MOE_OFF_SHARED"], g.shared, shared=True) if g.shared else None,
            self.matrix(base + a["MOE_OFF_GATE"], g.hidden, 1, 8) if g.shared else None,
        )

    def _attention(self, base: int) -> AttentionWeights:
        g, a = self.g, self.addr

        def heads(offset: int, count: int) -> tuple[Weight, ...]:
            return tuple(self.matrix(base + offset + i * a["ATTN_WHEAD_BYTES"], g.hidden, g.head)
                         for i in range(count))

        if not g.attn_gate:
            addr = a["DDR_ONES_BASE"] if "DDR_ONES_BASE" in a else base + a["ATTN_OFF_WGATE"]
            unity = self.words(addr, g.head)
            if unity != (31 << 9,) * g.head:
                raise ValueError("ungated attention requires the packed E6M9 identity gate")
        return AttentionWeights(
            heads(a["ATTN_OFF_WQ"], g.queries), heads(a["ATTN_OFF_WK"], g.kv),
            heads(a["ATTN_OFF_WV"], g.kv), self.matrix(base + a["ATTN_OFF_WO"], g.wo, g.hidden),
            self.words(base + a["ATTN_OFF_GAMMA_Q"], g.head),
            self.words(base + a["ATTN_OFF_GAMMA_K"], g.head),
            heads(a["ATTN_OFF_WGATE"], g.queries) if g.attn_gate else None,
        )

    def _gdn(self, base: int) -> GdnWeights:
        g, a = self.g, self.addr
        h, n, dim = g.hidden, g.values, 128

        def heads(offset: int, count: int) -> tuple[Weight, ...]:
            return tuple(self.matrix(base + offset + i * pack_bytes(h, dim), h, dim) for i in range(count))

        def taps(offset: int, count: int) -> tuple[tuple[Row, ...], ...]:
            return tuple(tuple(self.words(base + offset + (i * 4 + j) * 2 * dim, dim)
                               for j in range(4)) for i in range(count))

        # B is one DOT. A is a sequence of independently packed four-column projections.
        pa, pb = 1 << narrow(h, 4)[1], 1 << narrow(h, n)[1]
        alphas = [self.matrix(base + a["GDN_OFF_WA"] + i * pack_bytes(h, 4, pa), h, 4, pa)
                  for i in range(n // 4)]
        table = base + a["GDN_OFF_TABLE"]
        return GdnWeights(
            heads(a["GDN_OFF_WQ"], g.keys), heads(a["GDN_OFF_WK"], g.keys),
            heads(a["GDN_OFF_WV"], n), heads(a["GDN_OFF_WZ"], n),
            self.matrix(base + a["GDN_OFF_WB"], h, n, pb), Weight.concat(alphas),
            self.matrix(base + a["GDN_OFF_WO"], g.out_k, h),
            taps(a["GDN_OFF_TAP_Q"], g.keys), taps(a["GDN_OFF_TAP_K"], g.keys),
            taps(a["GDN_OFF_TAP_V"], n), self.words(table, dim),
            self.words(table + 2 * dim, n), self.words(table + 2 * (dim + 32), n),
        )

    def layer(self, index: int) -> LayerWeights:
        g, a = self.g, self.addr
        if not 0 <= index < g.layers:
            raise IndexError(index)
        ai, slot = divmod(index, g.period)
        full = slot + 1 == g.period
        prefix, compact = ("ATTN", ai) if full else ("GDN", index - ai)
        base = a[f"DDR_{prefix}_W_BASE"] + compact * a[f"{prefix}_LAYER_STRIDE"]
        return LayerWeights(
            self.words(base + a[f"{prefix}_OFF_GAMMA_N1"], g.hidden),
            self._attention(base) if full else self._gdn(base),
            self.words(base + a[f"{prefix}_OFF_GAMMA_N2"], g.hidden),
            self._ffn(base + a[f"{prefix}_OFF_MOE"]),
        )

    def rotations(self, begin: int, count: int) -> Rows:
        """Read the same 1/2/3/4-lane interleaved RoPE table selected by firmware."""
        context = self.plan.target.context
        if not 1 <= count <= 4 or not 0 <= begin <= context - count:
            raise ValueError("invalid rotary tile")
        return self._physical_rotations(begin, count)

    def _physical_rotations(self, begin: int, count: int) -> Rows:
        # The last m-1 starts in each table are physically present even though
        # no legal request can use them. Preserve them for bytewise round trips.
        context = self.plan.target.context
        if not 1 <= count <= 4 or not 0 <= begin < context:
            raise ValueError("invalid physical rotary tile")
        pitch = self.addr["ROPE_POS_BYTES"]
        skip = sum((pitch * context * n + 4095) // 4096 * 4096 for n in range(1, count))
        start = self.addr["DDR_ROPE_BASE"] + skip + begin * count * pitch
        data = self.words(start, self.g.rotation * count)
        return tuple(data[i::count] for i in range(count))

    def weights(self) -> ModelWeights:
        """Read only the selected embeddings, layer, experts and LM chunks on use."""
        g, a, t = self.g, self.addr, self.plan.target

        def lm(i: int) -> Weight:
            return self.matrix(a["DDR_LM_HEAD_BASE"] + i * a["LM_CHUNK_BYTES"], g.hidden,
                               min(t.lm_chunk, g.vocab - i * t.lm_chunk), wide=t.profile.wide_head)

        return ModelWeights(
            _Table(g.vocab, lambda i: self.words(a["DDR_EMBED_BASE"] + i * a["EMBED_ROW_BYTES"], g.hidden)),
            RotaryTable(t.context, self._physical_rotations),
            _Table(g.layers, self.layer), self.words(a["DDR_FINAL_GAMMA_BASE"], g.hidden),
            _Table((g.vocab + t.lm_chunk - 1) // t.lm_chunk, lm),
        )

    def _kv(self, ai: int, head: int) -> int:
        a = self.addr
        return a["DDR_KV_BASE"] + ai * a["KV_LAYER_STRIDE"] + head * a["KV_HEAD_STRIDE"]

    def _la(self, gi: int) -> int:
        return self.addr["DDR_GDN_ST_BASE"] + gi * self.addr["GDN_STATE_STRIDE"]

    def state(self, past: int) -> State:
        """Resume from a committed image. No reads of uninitialized history on reset."""
        g, a = self.g, self.addr
        if not 0 <= past <= self.plan.target.context:
            raise ValueError("invalid committed position")
        if not past:
            return State.empty(g)
        full = g.layers // g.period
        attention = []
        for ai in range(full):
            pools = []
            for j in range(g.kv):
                base = self._kv(ai, j)
                pages = (past + 255) // 256
                pools.append((self.read(base, pages * a["CACHE_K_BLOCK_BYTES"]),
                              self.read(base + a["KV_KPOOL_BYTES"], pages * a["CACHE_V_BLOCK_BYTES"])))
            attention.append(KVCache.from_packed(pools, past, g.head))
        la = []
        for gi in range(g.layers - full):
            base = self._la(gi)
            hist = self.read(base + a["GDN_ST_OFF_HIST_Q"], (2 * g.keys + g.values) * a["GDN_HIST_BYTES"])
            state = self.read(base + a["GDN_ST_OFF_STATE"], g.values * a["GDN_STATE_BYTES"])
            la.append(GdnState.from_bytes(hist, state))
        return State(past, tuple(attention), tuple(la))

    def regions(self, result: ForwardResult) -> Iterator[tuple[int, bytes]]:
        """Export updated logical pages and frames for independent DDR comparison."""
        a = self.addr
        for gi, state in enumerate(result.state.recurrent):
            base = self._la(gi)
            yield base + a["GDN_ST_OFF_STATE"], state.state_bytes()
            yield base + a["GDN_ST_OFF_HIST_Q"], state.hist_bytes()
        for ai, cache in enumerate(result.state.attention):
            for j in range(self.g.kv):
                base = self._kv(ai, j)
                k, v = cache.packed(j)
                yield base, k
                yield base + a["KV_KPOOL_BYTES"], v
        if result.pool:
            yield a["DDR_HID_BASE"], b"".join(struct.pack(f"<{len(row)}H", *row) for row in result.pool)
