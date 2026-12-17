"""Compiler and checkpoint transport ABI. This module only needs the standard library."""
from __future__ import annotations

from typing import Iterator, Mapping
from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
from enum import Enum
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, TypeVar

_G = TypeVar("_G", bound="GeometrySpec")


BEAT_BYTES = 128
GROUP = 64
INT4_COLS_PER_BEAT = 4
INT8_COLS_PER_BEAT = 2
CACHE_BLOCK_TOKENS = 256
CACHE_K_PACK_BYTES = 17 * BEAT_BYTES
GDN_DIM = 128
GDN_TAPS = 4
GDN_STATE_BYTES = 33280
GDN_HISTORY_BYTES = 2 * GDN_DIM * (GDN_TAPS - 1)
GDN_MAX_VALUES = 32
GDN_TABLE_WORDS = GDN_DIM + 2 * GDN_MAX_VALUES


class NormConvention(str, Enum):
    STANDARD = "standard"
    ONE_PLUS = "one_plus"


class RotarySpan(str, Enum):
    FULL = "full"
    PREFIX = "prefix"


def pack_bytes(k: int, n: int, pack_beats: int = 16, wide: bool = False) -> int:
    columns = INT8_COLS_PER_BEAT if wide else INT4_COLS_PER_BEAT
    if k % GROUP or k <= 0 or n < 0 or pack_beats not in (1, 2, 4, 8, 16):
        raise ValueError("invalid weight matrix dimensions or pack width")
    total = k // GROUP * ((n + columns - 1) // columns)
    if total % pack_beats:
        raise ValueError(f"{total} beats do not fill packs of {pack_beats}")
    return total // pack_beats * (pack_beats + 1) * BEAT_BYTES


def align(n: int, unit: int = 128) -> int:
    return (n + unit - 1) // unit * unit


def wbytes(k: int, n: int, *, wide: bool = False) -> int:
    """Whole normal packs. Zero-width/inactive slots retain the v1 ABI."""
    return 0 if k == 0 else pack_bytes(k, n, wide=wide)


def narrow(k: int, n: int) -> tuple[int, int]:
    beats = (n + 3) // 4 * (k // 64)
    pack = min(16, beats)
    if pack not in (1, 2, 4, 8, 16) or beats % pack:
        raise ValueError(f"invalid narrow weight pack K={k} N={n}")
    return pack_bytes(k, n, pack), pack.bit_length() - 1


@dataclass(frozen=True)
class GeometrySpec:
    layers: int
    hidden: int
    vocab: int
    queries: int
    kv: int
    head: int
    rotation: int
    period: int
    keys: int
    values: int
    gated: bool
    experts: int
    inter: int
    shared: int
    tied: bool
    # The checkpoint gain convention is independent of the attention gate.
    norm: NormConvention
    topk: int = 8
    key_dim: int = GDN_DIM
    value_dim: int = GDN_DIM

    @property
    def attn_gate(self) -> bool:
        return self.gated

    @property
    def moe_shared(self) -> bool:
        return self.shared > 0

    @property
    def rope(self) -> RotarySpan:
        return RotarySpan.FULL if self.rotation == self.head else RotarySpan.PREFIX

    @property
    def recurrent_layers(self) -> int:
        return self.layers - self.layers // self.period

    def recurrent_layer(self, index: int) -> int:
        if not 0 <= index < self.recurrent_layers:
            raise ValueError(f"invalid GDN layer index {index}")
        return index + index // (self.period - 1)

    def legacy_geometry(self) -> dict[str, Any]:
        """ABI 2 fixed the GDN dimensions, top-k and normalization convention."""
        result = asdict(self)
        for key in ("key_dim", "value_dim", "topk", "norm"):
            del result[key]
        return result

    @property
    def legacy_semantics(self) -> bool:
        return (self.norm == (NormConvention.ONE_PLUS if self.gated else NormConvention.STANDARD)
                and self.topk == 8 and self.key_dim == self.value_dim == GDN_DIM)

    @property
    def wo(self) -> int:
        return self.queries * self.head

    @property
    def out_k(self) -> int:
        return self.values * self.value_dim

    @property
    def physical(self: _G) -> _G:
        """LA admits two physical V states per K, even for a single logical V."""
        return replace(self, values=2 * self.keys) if self.keys and self.keys == self.values else self

    @staticmethod
    def expert_tile(width: int) -> int:
        return min(1024, width // 2)

    @property
    def ug_tile(self) -> int:
        return self.expert_tile(self.inter)


@dataclass(frozen=True)
class QuantProfile:
    """Static DOT formats by role. Codes are signed, symmetric K64, scales are E6M9."""
    wide_head: bool = False
    wide_router: bool = False

    def __post_init__(self) -> None:
        if type(self.wide_head) is not bool or type(self.wide_router) is not bool:
            raise TypeError("weight format selectors must be boolean")


@dataclass(frozen=True)
class TensorRef:
    """A logical parameter or derived constant. No addresses or checkpoint key syntax."""
    role: str
    layer: int = -1
    index: int = -1
    start: int = 0
    count: int = 0


@dataclass(frozen=True)
class Leaf:
    role: str
    size: int
    shape: tuple[int, ...] = ()
    encoding: str = "e6m9"
    pack: int = 0
    transform: str = "identity"
    source: str = "weight"


@dataclass(frozen=True)
class Section:
    name: str
    offset: int
    count: int
    stride: int
    item: Leaf | str  # reference a record by name, sharing the FFN schema

    def description(self) -> dict[str, Any]:
        desc = dict(offset=self.offset, count=self.count, stride=self.stride)
        if isinstance(self.item, Leaf):
            return {**desc, **asdict(self.item), "shape": list(self.item.shape)}
        return {**desc, "record": self.item}


@dataclass(frozen=True)
class Region:
    addr: int
    leaf: Leaf
    layer: int = -1
    index: int = -1

    @property
    def size(self) -> int:
        return self.leaf.size

    @property
    def name(self) -> str:
        role = self.leaf.role
        if role == "lm_head":
            return f"lm_head.chunk{self.index}"
        if self.layer < 0:
            return "attn_ones" if role == "attn.ones" else role
        prefix = f"layer{self.layer}."
        if role.startswith("expert."):
            return f"{prefix}expert{self.index}.{role.split('.')[1]}"
        if role == "gdn.wa":
            return f"{prefix}gdn.wa.group{self.index}"
        if self.index >= 0:
            name = {"attn.wk": "attn.k_proj", "attn.wv": "attn.v_proj"}.get(role, role)
            return f"{prefix}{name}.head{self.index}"
        return prefix + role


@dataclass(frozen=True)
class Record:
    size: int
    sections: tuple[Section, ...]


def _allocate(g: GeometrySpec, context: int, request: int, lm_chunk: int,
              base: int, profile: QuantProfile, pair_qk: bool, abi: int, legacy_zero: bool) -> tuple[dict[str, int], dict[str, Record]]:
    """Allocate bottom-up. The C constants are projections of the same strided records."""
    legacy = abi == 2
    logical = g
    g = g.physical
    h, d, q, kv = g.hidden, g.head, g.queries, g.kv
    keys, values = g.keys or 2, g.values or 4
    experts = g.experts or 1
    a = dict(DDR_BASE=base, EMBED_ROW_BYTES=h*2, ROPE_POS_BYTES=g.rotation*2,
             LM_CHUNK_BYTES=wbytes(h, lm_chunk, wide=profile.wide_head),
             LM_HEAD_BYTES=wbytes(h, g.vocab, wide=profile.wide_head),
             GDN_ZERO_BYTES=2*GDN_STATE_BYTES if g.recurrent_layers or legacy_zero else 0,
             ATTN_WHEAD_BYTES=wbytes(h, d),
             CACHE_K_BLOCK_BYTES=d//GROUP*8*CACHE_K_PACK_BYTES, CACHE_V_BLOCK_BYTES=d*CACHE_BLOCK_TOKENS,
             MOE_QROW=align(h, 512)//32+2*h,
             MOE_EROW=h*2)
    a["MOE_XROW"] = align(a["MOE_QROW"])
    blocks = (context + CACHE_BLOCK_TOKENS - 1) // CACHE_BLOCK_TOKENS
    for side in ("K", "V"):
        a[f"KV_{side}POOL_BYTES"] = align(blocks * a[f"CACHE_{side}_BLOCK_BYTES"], 4096)
    records: dict[str, Record] = {}

    def record(name: str, prefix: str = "", /, *, unit: int = 128, end: int = 4096,
               **items: Leaf | str | tuple[Leaf | str, int] | None) -> int:
        cursor = 0
        sections = []
        for key, spec in items.items():
            if spec is None:
                continue
            item, count = spec if isinstance(spec, tuple) else (spec, 1)
            size = records[item].size if isinstance(item, str) else item.size
            if name == "image":
                a[f"DDR_{key}_BASE"] = base + cursor
            elif prefix:
                a[prefix + key] = cursor
            if count and size:
                sections.append(Section(key, cursor, count, size, item))
            # Only a shared unity row may follow the zero page before the next 4 KiB boundary.
            step = BEAT_BYTES if name == "image" and key == "ZERO" and items.get("ONES") is not None else unit
            cursor = align(cursor + size * count, step)
        records[name] = Record(align(cursor, end), tuple(sections))
        return records[name].size

    def dot(role: str, k: int, n: int, transform: str = "identity", *,
            pack: int = 16, wide: bool = False) -> Leaf:
        if not n:
            raise ValueError(f"{role} requires a nonempty projection")
        size = pack_bytes(k, n, pack, wide)
        return Leaf(role, size, (k, n), "w8" if wide else "w4", pack, transform)

    def words(role: str, n: int, transform: str = "identity", source: str = "weight") -> Leaf:
        return Leaf(role, n*2, (n,), transform=transform, source=source)

    def runtime(role: str, size: int) -> Leaf:
        return Leaf(role, size, encoding="bytes", source="runtime")

    def expert(name: str, width: int, prefix: str) -> int:
        return record(name, end=128, UG=dot(prefix+"ug", h, 2*width, "interleave_split_n"),
                      DOWN=dot(prefix+"down", width, h))

    a["MOE_EXPERT_STRIDE"] = expert("expert", g.inter, "expert.")
    shared_gate: Leaf | None = None
    shared: Leaf | str | None = None
    if g.moe_shared:
        expert("shared", g.shared, "moe.shared_")
        shared_gate, shared = dot("moe.shared_gate", h, 1, pack=8), "shared"
    elif legacy:
        shared_gate, shared = runtime("reserved", h//512*1152), runtime("reserved", 0)
    record("ffn", "MOE_OFF_",
           ROUTER=dot("moe.router", h, experts, wide=profile.wide_router) if g.experts else runtime("reserved", 0),
           GATE=shared_gate, SHARED=shared, EXPERTS=("expert", experts))
    pair = "pair_prefix" if pair_qk else "identity"
    gate: str | tuple[Leaf, int] | None = None
    unity: Leaf | None = None
    if g.attn_gate:
        gate = (dot("attn.wgate", h, d), q)
    elif legacy:
        # Old DSL-only ABI 2 images stored unity in the first reserved gate slot of each layer.
        record("ones", UNITY=words("attn.ones", d, source="derived"),
               UNUSED=runtime("reserved", q*a["ATTN_WHEAD_BYTES"] - 2*d), end=128)
        gate = "ones"
    else:
        unity = words("attn.ones", d, source="derived")
        a["ATTN_ONES_BYTES"] = unity.size
    a["ATTN_LAYER_STRIDE"] = record(
        "attn", "ATTN_OFF_", WK=(dot("attn.wk", h, d, pair), kv), WV=(dot("attn.wv", h, d), kv),
        WQ=(dot("attn.wq", h, d, pair), q), WGATE=gate,
        WO=dot("attn.wo", g.wo, h), GAMMA_N1=words("attn.gamma_n1", h),
        GAMMA_N2=words("attn.gamma_n2", h), GAMMA_Q=words("attn.gamma_q", d, pair),
        GAMMA_K=words("attn.gamma_k", d, pair), MOE="ffn")
    if g.recurrent_layers or legacy:
        a.update(GDN_STATE_BYTES=GDN_STATE_BYTES, GDN_HIST_BYTES=GDN_HISTORY_BYTES)
        pad = "pair_v" if logical.values != g.values else "identity"
        a["GDN_LAYER_STRIDE"] = record(
            "gdn", "GDN_OFF_", WQ=(dot("gdn.wq", h, GDN_DIM), keys), WK=(dot("gdn.wk", h, GDN_DIM), keys),
            WZ=(dot("gdn.wz", h, GDN_DIM, pad), values), WV=(dot("gdn.wv", h, GDN_DIM, pad), values),
            WB=dot("gdn.wb", h, values, pad, pack=1 << narrow(h, values)[1]),
            WA=(dot("gdn.wa", h, 4, "split_a", pack=1 << narrow(h, 4)[1]), values//4),
            WO=dot("gdn.wo", values*GDN_DIM, h, pad),
            TAP_Q=words("gdn.tap_q", keys*GDN_DIM*GDN_TAPS), TAP_K=words("gdn.tap_k", keys*GDN_DIM*GDN_TAPS),
            TAP_V=words("gdn.tap_v", values*GDN_DIM*GDN_TAPS, pad), GAMMA_N1=words("gdn.gamma_n1", h),
            GAMMA_N2=words("gdn.gamma_n2", h), TABLE=words("gdn.table", GDN_TABLE_WORDS, "table32", "derived"), MOE="ffn")
        a["GDN_STATE_STRIDE"] = record(
            "states", "GDN_ST_OFF_", STATE=(runtime("state", a["GDN_STATE_BYTES"]), values),
            HIST_Q=(runtime("hist_q", GDN_HISTORY_BYTES), keys), HIST_K=(runtime("hist_k", GDN_HISTORY_BYTES), keys),
            HIST_V=(runtime("hist_v", GDN_HISTORY_BYTES), values))
    a["KV_HEAD_STRIDE"] = record("kv_head", K=runtime("key", a["KV_KPOOL_BYTES"]),
                                  V=runtime("value", a["KV_VPOOL_BYTES"]))
    a["KV_LAYER_STRIDE"] = record("kv", HEAD=("kv_head", kv))
    def rope(m: int) -> Leaf:
        return words(f"rope_m{m}", context*m*g.rotation, "rope_interleave", "derived")

    record("rope", unit=4096, M1=rope(1), M2=rope(2), M3=rope(3), M4=rope(4))
    full, tail = divmod(g.vocab, lm_chunk)
    record("lm", FULL=(dot("lm_head", h, lm_chunk, wide=profile.wide_head), full),
           TAIL=dot("lm_head", h, tail, wide=profile.wide_head) if tail else runtime("reserved", 0))
    attn = g.layers // g.period
    la = g.layers - attn
    size = record("image", unit=4096,
                  ZERO=Leaf("zero_page", a["GDN_ZERO_BYTES"], encoding="bytes", source="derived"),
                  ONES=unity, ROPE="rope", EMBED=words("embed_tokens", g.vocab*h), FINAL_GAMMA=words("final_gamma", h),
                  LM_HEAD="lm", GDN_W=("gdn", la) if la else runtime("reserved", 0),
                  ATTN_W=("attn", attn), GDN_ST=("states", la) if la else runtime("reserved", 0),
                  KV=("kv", attn), HID=(runtime("hidden", a["MOE_EROW"]), request),
                  XROWS=(runtime("xrows", a["MOE_XROW"]), request))
    a["DDR_END"] = base + size
    if base + size > 1 << 40:
        raise ValueError("image exceeds the 40-bit DMA address width")
    return a, records


def _canonical(doc: object) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate layout property")
    return d


@dataclass(frozen=True)
class ImageLayoutPlan(Mapping[str, int]):
    """Frozen image. The small non-model kernels use only the legacy field mapping."""
    fields: tuple[tuple[str, int], ...]
    ug_tile: int
    shared_tile: int
    abi: int = 1
    macro_prefix: str = "DF_MODEL_"
    geometry: GeometrySpec | None = None
    context: int = 0
    request: int = 0
    lm_chunk: int = 0
    profile: QuantProfile = QuantProfile()
    pair_qk: bool = False
    machine_sha256: str = ""
    # Early ABI 2 bundles reserved two states even in attention-only stacks.
    legacy_zero: bool = False

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def record(self, name: str) -> Record:
        return self._records()[name]

    def __getitem__(self, name: str) -> int:
        for key, value in self.fields:
            if name == key:
                return value
        raise KeyError(name)

    @property
    def bits(self) -> int:
        return 64 if self["DDR_END"] > 1 << 32 else 32

    @property
    def rope_sizes(self) -> tuple[int, ...]:
        return tuple(align(self.context*m*self["ROPE_POS_BYTES"], 4096) for m in range(1, 5))

    @classmethod
    def create(cls, geometry: GeometrySpec, *, context: int, request: int, lm_chunk: int, base: int,
               ug_tile: int | None = None, shared_tile: int | None = None,
               profile: QuantProfile = QuantProfile(), pair_qk: bool = False,
               machine_sha256: str = "", abi: int | None = None,
               legacy_zero: bool = False) -> ImageLayoutPlan:
        g = GeometrySpec(**{f.name: getattr(geometry, f.name) for f in dataclass_fields(GeometrySpec)})
        if abi is None:
            # Keep the deployed gated hybrid layout and its SHA-256 byte-for-byte stable.
            abi = 2 if g.gated and g.shared and g.keys and g.legacy_semantics else 3
        if type(abi) is not int or abi not in (2, 3) or (abi == 2 and not g.legacy_semantics):
            raise ValueError("unsupported model layout ABI or geometry")
        if type(legacy_zero) is not bool or (legacy_zero and (abi != 2 or g.period != 1)):
            raise ValueError("invalid legacy zero page")
        for name, value in asdict(g).items():
            if name == "norm":
                if not isinstance(value, NormConvention):
                    raise ValueError("invalid normalization convention")
                continue
            if name in ("gated", "tied"):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be boolean")
            elif type(value) is not int or value < int(name not in ("keys", "values", "experts", "shared")):
                raise ValueError(f"invalid model dimension {name}")
        if type(pair_qk) is not bool or not isinstance(profile, QuantProfile):
            raise ValueError("invalid projection profile")
        if (any(type(x) is not int or x <= 0 for x in (base, context, request, lm_chunk))
                or (lm_chunk % (2 if profile.wide_head else 4))
                or (g.vocab % (2 if profile.wide_head else 4))
                or (g.experts % (2 if profile.wide_router else 4))
                or base % 4096 or g.hidden % 512 or g.head % 64 or g.rotation % 64
                or g.rotation > g.head or g.inter % 64 or g.shared % 64
                or (not g.keys and (g.values or g.period != 1))
                or (abi == 3 and g.period == 1 and g.keys)
                or g.key_dim != GDN_DIM or g.value_dim != GDN_DIM
                or (g.experts and g.topk > g.experts)
                or g.physical.values != 2*g.keys or g.physical.values > GDN_MAX_VALUES or g.physical.values % 4
                or (g.shared and not g.experts) or (profile.wide_router and not g.experts)):
            raise ValueError("invalid model geometry, packing or arena alignment")
        if not isinstance(machine_sha256, str) or (machine_sha256 and (
                len(machine_sha256) != 64 or any(c not in "0123456789abcdef" for c in machine_sha256))):
            raise ValueError("invalid machine fingerprint")
        if ug_tile is None:
            ug_tile = g.ug_tile
        if shared_tile is None:
            shared_tile = g.expert_tile(g.shared)
        for width, tile in ((g.inter, ug_tile), (g.shared, shared_tile)):
            if type(tile) is not int or tile % 64 or not min(64, width) <= tile <= min(1024, width):
                raise ValueError("invalid intermediate tile width")
        a, _ = _allocate(g, context, request, lm_chunk, base, profile, pair_qk, abi, legacy_zero)
        return cls(tuple(sorted(a.items())), ug_tile, shared_tile, abi, "QWEN_", g, context,
                   request, lm_chunk, profile, pair_qk, machine_sha256, legacy_zero)

    @classmethod
    def model(cls, g: GeometrySpec, t: Any, **selection: Any) -> ImageLayoutPlan:
        return cls.create(g, context=t.context, request=t.request, lm_chunk=t.lm_chunk, base=t.base,
                          profile=t.profile, pair_qk=t.pair_qk, **selection)

    @property
    def model_geometry(self) -> GeometrySpec:
        if self.geometry is None or self.abi not in (2, 3):
            raise ValueError("full model layout ABI 2 or 3 required")
        return self.geometry

    @lru_cache(maxsize=64)
    def _records(self) -> dict[str, Record]:
        return _allocate(self.model_geometry, self.context, self.request, self.lm_chunk,
                         self["DDR_BASE"], self.profile, self.pair_qk, self.abi, self.legacy_zero)[1]

    def layer(self, index: int) -> tuple[str, int, int]:
        g = self.model_geometry
        if not 0 <= index < g.layers:
            raise IndexError(index)
        ai, slot = divmod(index, g.period)
        name, compact = ("ATTN", ai) if slot + 1 == g.period else ("GDN", index - ai)
        return name, compact, self[f"DDR_{name}_W_BASE"] + compact * self[f"{name}_LAYER_STRIDE"]

    def lm_chunks(self) -> Iterator[tuple[int, int, int]]:
        vocab = self.model_geometry.vocab
        for i, start in enumerate(range(0, vocab, self.lm_chunk)):
            yield i, start, min(vocab-start, self.lm_chunk)

    def regions(self) -> Iterator[Region]:
        """Static payloads in ascending DMA address order, expanded on demand."""
        yield from self.record_regions("image", self["DDR_BASE"])

    def record_regions(self, record: str, base: int, layer: int = -1) -> Iterator[Region]:
        g, records = self.model_geometry, self._records()

        def walk(name: str, addr: int, layer: int, index: int) -> Iterator[Region]:
            for section in records[name].sections:
                item = section.item
                if isinstance(item, Leaf) and item.source == "runtime":
                    continue
                if item in ("states", "kv"):
                    continue
                for i in range(section.count):
                    pos = addr + section.offset + i * section.stride
                    if isinstance(item, Leaf):
                        j = index
                        if item.role == "lm_head":
                            j = i if section.name == "FULL" else g.vocab // self.lm_chunk
                        elif section.name in ("WK", "WV", "WZ", "WQ", "WGATE", "WA"):
                            j = i
                        yield Region(pos, item, layer, j)
                    elif item == "gdn":
                        yield from walk(item, pos, g.recurrent_layer(i), -1)
                    elif item == "attn":
                        yield from walk(item, pos, (i+1)*g.period-1, -1)
                    else:
                        yield from walk(item, pos, layer, i if item == "expert" else -1)

        yield from walk(record, base, layer, -1)

    def _contract(self) -> dict[str, Any]:
        records = self._records()
        g = self.model_geometry
        geometry = g.legacy_geometry() if self.abi == 2 else asdict(g)
        return dict(abi=self.abi, geometry=geometry, context=self.context,
                    request=self.request, lm_chunk=self.lm_chunk, base=self["DDR_BASE"],
                    ug_tile=self.ug_tile, shared_tile=self.shared_tile,
                    profile=asdict(self.profile), pair_qk=self.pair_qk,
                    encoding=dict(version=1, group_k=GROUP, scale="e6m9_le", beat_bytes=BEAT_BYTES,
                                  order="tile_kround_column", w4="lo_hi", w8_slots=[0, 2],
                                  taps="head_newest_first_channel", table="gamma128_bias32_rate32"),
                    records={name: dict(bytes=r.size, sections={s.name: s.description() for s in r.sections})
                             for name, r in records.items()})

    @property
    def digest(self) -> str:
        if self.geometry is None:
            return sha256(_canonical([self.abi, self.fields, self.ug_tile, self.shared_tile]).encode()).hexdigest()
        return sha256(_canonical(self._contract()).encode()).hexdigest()

    def validate(self) -> None:
        natural = type(self).create(self.model_geometry, context=self.context, request=self.request,
                                     lm_chunk=self.lm_chunk, base=self["DDR_BASE"], ug_tile=self.ug_tile,
                                     shared_tile=self.shared_tile, profile=self.profile, pair_qk=self.pair_qk,
                                     machine_sha256=self.machine_sha256, abi=self.abi, legacy_zero=self.legacy_zero)
        if self != natural:
            raise ValueError("image fields disagree with layout")

    def document(self) -> dict[str, Any]:
        self.validate()
        return dict(**self._contract(), layout_sha256=self.digest, machine_sha256=self.machine_sha256)

    def to_json(self) -> str:
        return _canonical(self.document()) + "\n"

    @classmethod
    def from_json(cls, text: str | bytes) -> ImageLayoutPlan:
        doc = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(doc, dict) or doc.get("abi") not in (2, 3):
            raise ValueError("unsupported model layout ABI")
        try:
            geometry = dict(doc["geometry"])
            if doc["abi"] == 2:
                geometry["norm"] = NormConvention.ONE_PLUS if geometry["gated"] else NormConvention.STANDARD
            else:
                geometry["norm"] = NormConvention(geometry["norm"])
            legacy_zero = (doc["abi"] == 2 and geometry["period"] == 1
                           and "ZERO" in doc["records"]["image"]["sections"])
            plan = cls.create(GeometrySpec(**geometry), abi=doc["abi"], legacy_zero=legacy_zero,
                              profile=QuantProfile(**doc["profile"]),
                              **{k: doc[k] for k in ("base", "context", "request", "lm_chunk", "ug_tile",
                                                    "shared_tile", "pair_qk", "machine_sha256")})
        except (KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"invalid layout: {e}") from e
        # Reject unknown transforms, stale pack sizes, type coercions and even
        # self-consistently rehashed layouts that violate this ABI's allocator.
        if _canonical(doc) != _canonical(plan.document()):
            raise ValueError("layout_sha256 or physical layout does not match its specification")
        return plan

    @classmethod
    def load(cls, path: str | Path) -> ImageLayoutPlan:
        return cls.from_json(Path(path).read_bytes())

    def header(self, *, legacy: bool = False) -> str:
        from .header import emit_header
        return emit_header(self, legacy=legacy)

    def write(self, directory: str | Path) -> None:
        dest = Path(directory)
        dest.mkdir(exist_ok=True, parents=True)
        (dest / "layout.json").write_text(self.to_json(), encoding="utf-8")
        (dest / "model_layout_gen.h").write_text(self.header(), encoding="ascii")
