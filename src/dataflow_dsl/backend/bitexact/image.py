"""Stream typed model inputs into the same byte layout used by CmdIR.

Packing is demand driven. An expert, head, token row or LM chunk is packed
only when a DMA read touches its extent. Packed payloads are cached with a
byte bound. The writer also works on full images without a large temporary.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
import struct
from typing import BinaryIO

from ...layout import ImageLayoutPlan, Region
from ...compiler.schedule import Schedule
from ...machine import CoreSkeleton
from ...numeric.attention import AttentionWeights, KVCache
from ...numeric.ffn import ExpertWeights, MoeWeights
from ...numeric.forward import LayerWeights, ModelWeights, RotaryTable, State
from ...numeric.gdn import GdnWeights
from ...numeric.gemm import Weight
from ...numeric.image import PackedImage
from .memory import Row


@dataclass(frozen=True, slots=True)
class _Extent:
    address: int
    size: int
    count: int
    pitch: int
    load: Callable[[int], bytes]

    @property
    def end(self) -> int:
        return self.address + (self.count - 1) * self.pitch + self.size


def _constant(fn: Callable[[], bytes], _: int) -> bytes:
    return fn()


def _words(row: Row) -> bytes:
    return struct.pack(f"<{len(row)}H", *row)


class WeightImage:
    """A read-only physical image. Addresses are absolute byte addresses."""

    def __init__(self, plan: Schedule, weights: ModelWeights, *, state: State | None = None,
                 layout: ImageLayoutPlan | None = None, cache_bytes: int = 16 << 20,
                 core: CoreSkeleton = CoreSkeleton()) -> None:
        if issues := plan.issues(core):
            raise ValueError("; ".join(issues))
        self.plan = plan
        self.weights = weights
        self.g = g = plan.geometry.physical
        self.t = t = plan.target
        natural = ImageLayoutPlan.model(plan.geometry, t, abi=layout.abi if layout else None,
                                        legacy_zero=layout.legacy_zero if layout else False)
        self.layout = a = natural if layout is None else layout
        if replace(a, ug_tile=natural.ug_tile, shared_tile=natural.shared_tile, machine_sha256="") != natural:
            raise ValueError("image fields disagree with the supplied schedule")
        a.validate()
        if not (len(weights.layers) == g.layers and len(weights.embedding) == g.vocab
                and len(weights.final_norm) == g.hidden and len(weights.rope) >= t.context
                and len(weights.lm_head) == (g.vocab + t.lm_chunk - 1) // t.lm_chunk):
            raise ValueError("physical weights disagree with the supplied schedule")
        if cache_bytes < 0:
            raise ValueError("negative cache size")
        self._limit = cache_bytes
        self._cached = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._extents: list[_Extent] = []
        self._live: tuple[int, LayerWeights] | None = None
        # Keep the two potentially huge tables row-addressable. Other leaves
        # use the exact same addresses and pack widths as the checkpoint writer.
        for region in a.regions():
            role = region.leaf.role
            if role == "embed_tokens":
                self._add(region.addr, a["EMBED_ROW_BYTES"], lambda i: _words(weights.embedding[i]), g.vocab)
            elif region.leaf.transform == "rope_interleave":
                m = int(role[-1])
                self._add(region.addr, m*a["ROPE_POS_BYTES"], partial(self._rope, count=m), t.context)
            else:
                self._add(region.addr, region.size, partial(self._payload, region))
        self.past = 0 if state is None else state.past
        if state is not None:
            state.check(g)
            if state.past > t.context:
                raise ValueError("history exceeds target context")
            if state.past:
                for layer, kv in enumerate(state.attention):
                    self._cache_layer(layer, kv)
                for i, la in enumerate(state.recurrent):
                    start = a["DDR_GDN_ST_BASE"] + i * a["GDN_STATE_STRIDE"]
                    self._add(start + a["GDN_ST_OFF_STATE"], a["GDN_STATE_BYTES"] * g.values,
                              partial(_constant, la.state_bytes))
                    self._add(start + a["GDN_ST_OFF_HIST_Q"], a["GDN_HIST_BYTES"] * (2 * g.keys + g.values),
                              partial(_constant, la.hist_bytes))
        self._extents.sort(key=lambda e: e.address)
        self._starts = [e.address for e in self._extents]
        for e, end in zip(self._extents, self._starts[1:] + [a["DDR_END"]], strict=True):
            if e.end > end:
                raise ValueError(f"image allocation overlaps the next extent at {end:#x}")

    def _add(self, address: int, size: int, load: Callable[[int], bytes],
             count: int = 1, pitch: int = 0) -> None:
        if min(count, size) <= 0 or (pitch and pitch < size):
            raise ValueError("invalid image extent")
        self._extents.append(_Extent(address, size, count, pitch or size, load))

    def _rope(self, index: int, count: int) -> bytes:
        rope = self.weights.rope
        if not isinstance(rope, RotaryTable) and index + count > len(rope):
            return bytes(count * self.g.rotation * 2)
        rows = (rope.tile(index, count) if isinstance(rope, RotaryTable)
                else tuple(rope[i] for i in range(index, index + count)))
        if len(rows) != count or any(len(r) != self.g.rotation for r in rows):
            raise ValueError("invalid rotary tile")
        return _words(tuple(v for group in zip(*rows, strict=True) for v in group))

    def _cache_layer(self, i: int, cache: KVCache) -> None:
        a = self.layout
        if len(cache.keys[0][0].codes) != self.g.head:
            raise ValueError("wrong KV head width")
        start = a["DDR_KV_BASE"] + i * a["KV_LAYER_STRIDE"]
        pages = (len(cache) + 255) // 256
        def side(head: int, stream: int, _: int) -> bytes:
            return cache.packed(head)[stream]
        for j in range(self.g.kv):
            base = start + j * a["KV_HEAD_STRIDE"]
            self._add(base, pages * a["CACHE_K_BLOCK_BYTES"], partial(side, j, 0))
            self._add(base + a["KV_KPOOL_BYTES"], pages * a["CACHE_V_BLOCK_BYTES"],
                      partial(side, j, 1))

    def _payload(self, r: Region, _: int) -> bytes:
        """Typed numeric inputs already have physical heads, taps and paired columns."""
        role, index = r.leaf.role, r.index

        def matrix(w: Weight) -> bytes:
            if (w.k, w.n) != r.leaf.shape or w.wide != (r.leaf.encoding == "w8"):
                raise ValueError(f"{r.name} projection disagrees with the frozen image")
            return w.packed(r.leaf.pack)

        if role == "zero_page":
            return bytes(r.size)
        if role == "attn.ones":
            return _words((31 << 9,) * self.g.head)
        if role == "final_gamma":
            return _words(self.weights.final_norm)
        if role == "lm_head":
            return matrix(self.weights.lm_head[index])
        if self._live is None or self._live[0] != r.layer:
            self._live = r.layer, self.weights.layers[r.layer]
        layer = self._live[1]
        group, part = role.split(".")
        if part in ("gamma_n1", "gamma_n2"):
            return _words(layer.norm_in if part == "gamma_n1" else layer.norm_out)
        x, f = layer.mixer, layer.ffn
        if group == "attn":
            if not isinstance(x, AttentionWeights) or x.gated != self.g.attn_gate:
                raise ValueError(f"invalid attention layer {r.layer}")
            if part == "wgate" and x.gate is not None:
                return matrix(x.gate[index])
            if part in ("gamma_q", "gamma_k"):
                return _words(x.q_norm if part == "gamma_q" else x.k_norm)
            if part == "wo":
                return matrix(x.o)
            return matrix({"wq": x.q, "wk": x.k, "wv": x.v}[part][index])
        if group == "gdn":
            if not isinstance(x, GdnWeights) or (x.keys, x.values) != (self.g.keys, self.g.values):
                raise ValueError(f"invalid recurrent layer {r.layer}")
            if part == "table":
                return _words(x.norm) + _words(x.dt_bias).ljust(64, b"\0") + _words(x.rate).ljust(64, b"\0")
            if part.startswith("tap_"):
                taps = {"tap_q": x.q_conv, "tap_k": x.k_conv, "tap_v": x.v_conv}[part]
                return b"".join(_words(row) for head in taps for row in head)
            if part == "wa":
                return matrix(x.a.columns(4*index, 4*index+4))
            if part in ("wb", "wo"):
                return matrix(x.b if part == "wb" else x.o)
            return matrix({"wq": x.q, "wk": x.k, "wv": x.v, "wz": x.z}[part][index])

        shared = group == "moe"
        if self.g.experts:
            if not isinstance(f, MoeWeights) or len(f.experts) != self.g.experts or bool(f.shared) != bool(self.g.shared):
                raise ValueError(f"invalid MoE layer {r.layer}")
            if part == "router":
                return matrix(f.router)
            if part == "shared_gate" and f.gate is not None:
                return matrix(f.gate)
            expert = f.shared if shared else f.experts[index]
        else:
            if not isinstance(f, ExpertWeights):
                raise ValueError("expected dense FFN weights")
            expert = f
        if expert is None:
            raise ValueError(f"missing expert at {r.name}")
        if part in ("down", "shared_down"):
            return matrix(expert.down)
        tile = self.layout.shared_tile if shared else self.layout.ug_tile
        w = expert.gate_up
        if (w.k, w.n) != r.leaf.shape or w.wide:
            raise ValueError(f"invalid gate/up at {r.name}")
        return b"".join(w.columns(i, min(i+2*tile, w.n)).packed(r.leaf.pack) for i in range(0, w.n, 2*tile))

    def _get(self, e: _Extent, i: int) -> bytes:
        start = e.address + i * e.pitch
        cached = self._cache.get(start)
        if cached is not None:
            self._cache.move_to_end(start)
            return cached
        result = e.load(i)
        if len(result) != e.size:
            raise ValueError(f"expected {e.size} bytes at {start:#x}, got {len(result)}")
        if len(result) <= self._limit:
            while self._cached + len(result) > self._limit:
                self._cached -= len(self._cache.popitem(last=False)[1])
            self._cached += len(result)
            self._cache[start] = result
        return result

    def read(self, address: int, size: int) -> bytes:
        """Read a span, including unallocated/padding bytes and split DMA bursts."""
        end = address + size
        if size < 0 or address < self.layout["DDR_BASE"] or end > self.layout["DDR_END"]:
            raise ValueError(f"read outside model image at {address:#x}")
        result = bytearray(size)
        i = max(0, bisect_right(self._starts, address) - 1)
        while i < len(self._extents) and self._starts[i] < end:
            e = self._extents[i]
            first = max(0, (address - e.address) // e.pitch)
            last = min(e.count, (end - e.address + e.pitch - 1) // e.pitch)
            for slot in range(first, last):
                start = e.address + slot * e.pitch
                low, high = max(start, address), min(start + e.size, end)
                if low < high:
                    result[low-address:high-address] = self._get(e, slot)[low-start:high-start]
            i += 1
        return bytes(result)

    def chunks(self, size: int = 1 << 20) -> Iterator[bytes]:
        if size <= 0:
            raise ValueError("chunk size must be positive")
        # Packing a large expert repeatedly on every chunk boundary would
        # defeat streaming when the cache is smaller than one projection.
        pos = self.layout["DDR_BASE"]
        buf = bytearray()

        def pad(end: int) -> Iterator[bytes]:
            nonlocal pos
            while pos < end:
                n = min(end - pos, size - len(buf))
                buf.extend(bytes(n))
                pos += n
                if len(buf) == size:
                    yield bytes(buf)
                    buf.clear()

        for extent in self._extents:
            for i in range(extent.count):
                yield from pad(extent.address + i * extent.pitch)
                data = memoryview(self._get(extent, i))
                while data:
                    n = min(len(data), size - len(buf))
                    buf.extend(data[:n])
                    pos += n
                    data = data[n:]
                    if len(buf) == size:
                        yield bytes(buf)
                        buf.clear()
        yield from pad(self.layout["DDR_END"])
        if buf:
            yield bytes(buf)

    def write_to(self, out: BinaryIO) -> None:
        """Stream the firmware image to a binary file without buffering it in full."""
        for data in self.chunks():
            if out.write(data) != len(data):
                raise OSError("short DDR image write")

    def buffer(self) -> bytearray:
        """Materialize the full image, including scratch and persistent state regions."""
        result = bytearray()
        for data in self.chunks():
            result.extend(data)
        return result

    def state(self, read: Callable[[int, int], bytes], past: int) -> State:
        return PackedImage(self.plan, self.layout, read).state(past)


def pack_image(plan: Schedule, weights: ModelWeights, *, state: State | None = None,
               layout: ImageLayoutPlan | None = None, cache_bytes: int = 16 << 20,
               core: CoreSkeleton = CoreSkeleton()) -> WeightImage:
    return WeightImage(plan, weights, state=state, layout=layout, cache_bytes=cache_bytes, core=core)
