"""Physical Qwen attention, from the normalized input row through Wo.

Each head has its own projection. Wo sees the concatenated tail tasks in
logical query order, after the decode gather. Cache snapshots are immutable
and store exactly the two quantized data rows and their independent headers.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from struct import Struct

from ..ir.vpu import Template, Vec, VpuProgram
from ..kernels import vpu
from ..quantization import QuantSpec
from . import fa, gemm
from .e6 import require_word
from .vpu import Fault, Quantized, execute


type Row = tuple[int, ...]
type CacheRows = tuple[tuple[Quantized, ...], ...]

_QUANT = QuantSpec()
_HEAD_DIMS = (128, 256, 512)
_SCALE = Struct("<HH")
_BEAT = 128
_PAGE = fa.BLOCK_SIZE
_GROUP = fa.GROUP_SIZE


@dataclass(frozen=True, slots=True)
class AttentionWeights:
    """Head-major W4 projections and shared E6M9 gamma rows in physical order.

    Q, K and optional gate projections each have H inputs and D outputs.
    V has the same geometry as K. Wo projects Q*D inputs to H channels.
    Qwen3.5 gamma has already absorbed its one-plus and rotary permutation.
    """
    q: tuple[gemm.Weight, ...]
    k: tuple[gemm.Weight, ...]
    v: tuple[gemm.Weight, ...]
    o: gemm.Weight
    q_norm: Row
    k_norm: Row
    gate: tuple[gemm.Weight, ...] | None = None

    @property
    def hidden(self) -> int:
        return self.o.n

    @property
    def head(self) -> int:
        return len(self.q_norm)

    @property
    def queries(self) -> int:
        return len(self.q)

    @property
    def kv(self) -> int:
        return len(self.k)

    @property
    def gated(self) -> bool:
        return self.gate is not None

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", tuple(self.q))
        object.__setattr__(self, "k", tuple(self.k))
        object.__setattr__(self, "v", tuple(self.v))
        if self.gate is not None:
            object.__setattr__(self, "gate", tuple(self.gate))
        if not self.kv or not self.queries or self.queries % self.kv or len(self.v) != self.kv:
            raise ValueError("expected whole query groups and matching K and V projection counts")
        if self.gate is not None and len(self.gate) != self.queries:
            raise ValueError("expected one gate per query head")
        if self.head not in _HEAD_DIMS or len(self.k_norm) != self.head:
            raise ValueError("Q and K gamma must have head dimension 128, 256 or 512")
        object.__setattr__(self, "q_norm", tuple(require_word(w, 9) for w in self.q_norm))
        object.__setattr__(self, "k_norm", tuple(require_word(w, 9) for w in self.k_norm))
        if self.o.k != self.queries * self.head:
            raise ValueError("Wo must consume all query heads")
        for projection in (*self.q, *self.k, *self.v, *(self.gate or ())):
            if projection.k != self.hidden or projection.n != self.head:
                raise ValueError("every attention projection must map H to D")


def _pool_sizes(tokens: int, head: int, pack: int) -> tuple[int, int]:
    if type(pack) is not int or pack not in (1, 2, 4, 8, 16):
        raise ValueError("KPACK needs 1/2/4/8/16 data beats")
    pages = (tokens + _PAGE - 1) // _PAGE
    packs = pages * (head // _GROUP) * (_PAGE // (2 * pack))
    return (packs * (1 + pack) * _BEAT, pages * _PAGE * head)


def _offsets(token: int, group: int, head: int, pack: int) -> tuple[int, int, int]:
    """Byte offsets of coupled K/V headers, K data, and the V half-beat."""
    page, offset = divmod(token, _PAGE)
    block, slot = divmod(offset, 2 * pack)
    base = ((page * (head // _GROUP) + group) * (_PAGE // (2 * pack)) + block) * (1 + pack) * _BEAT
    # Each V pass streams one beat per token carrying two successive groups.
    beat = (page * (head // _BEAT) + group // 2) * _PAGE + offset
    return (base + slot * _SCALE.size, base + _BEAT + slot * _GROUP,
            beat * _BEAT + (group % 2) * _GROUP)


def _read_codes(pool: bytes, offset: int) -> Row:
    """Sign extend the 64 signed cache bytes to raw 18-bit activation slots."""
    return tuple(((v ^ 128) - 128) & 0x3ffff for v in pool[offset:offset + _GROUP])


@dataclass(frozen=True, slots=True)
class KVCache:
    """K step and V amplitude rows in [KV head][token] order."""
    keys: CacheRows
    values: CacheRows

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", tuple(tuple(rows) for rows in self.keys))
        object.__setattr__(self, "values", tuple(tuple(rows) for rows in self.values))
        if not self.keys or len(self.keys) != len(self.values):
            raise ValueError("cache needs an equal positive number of K and V heads")
        head = len(self.keys[0][0].codes) if len(self) else None
        if head is not None and head not in _HEAD_DIMS:
            raise ValueError("cache head dimension must be 128, 256 or 512")
        for ks, vs in zip(self.keys, self.values, strict=True):
            if len(ks) != len(self) or len(vs) != len(self):
                raise ValueError("all KV heads must cover the same tokens")
            for k, v in zip(ks, vs, strict=True):
                if k.rule != _QUANT.key or v.rule != _QUANT.value:
                    raise ValueError("cache requires INT8 STEP K and INT8 AMP V")
                if len(k.codes) != head or len(v.codes) != head:
                    raise ValueError("cache head dimensions differ")

    def __len__(self) -> int:
        return len(self.keys[0])

    @classmethod
    def empty(cls, kv: int) -> KVCache:
        if type(kv) is not int or kv < 1:
            raise ValueError("expected a positive KV head count")
        return cls(((),) * kv, ((),) * kv)

    def append(self, keys: Sequence[Quantized], values: Sequence[Quantized]) -> KVCache:
        """Publish one token atomically, preserving earlier snapshots."""
        return KVCache(
            tuple(rows + (row,) for rows, row in zip(self.keys, keys, strict=True)),
            tuple(rows + (row,) for rows, row in zip(self.values, values, strict=True)),
        )

    def packed(self, kv_head: int, *, fill: int = 0xA5, pack: int = 16) -> tuple[bytes, bytes]:
        """Export one head's KPack and V pools. Fill every unused slot of the last page."""
        if not 0 <= kv_head < len(self.keys):
            raise ValueError("KV head index out of range")
        keys, values = self.keys[kv_head], self.values[kv_head]
        head = len(keys[0].codes) if keys else 0
        kp, vp = (bytearray([fill]) * size for size in _pool_sizes(len(self), head, pack))
        for t, (k, v) in enumerate(zip(keys, values, strict=True)):
            for group in range(head // _GROUP):
                header, ko, vo = _offsets(t, group, head, pack)
                _SCALE.pack_into(kp, header, k.scales[group], v.scales[group])
                span = slice(group * _GROUP, (group + 1) * _GROUP)
                kp[ko:ko + _GROUP] = bytes(code & 255 for code in k.codes[span])
                vp[vo:vo + _GROUP] = bytes(code & 255 for code in v.codes[span])
        return bytes(kp), bytes(vp)

    @classmethod
    def from_packed(cls, pools: Sequence[tuple[bytes, bytes]], length: int, head: int, *,
                    pack: int = 16) -> KVCache:
        """Read only the published prefix of each head's full 256-token pages."""
        if head not in _HEAD_DIMS or type(length) is not int or length < 0:
            raise ValueError("invalid physical cache geometry")
        k_size, v_size = _pool_sizes(length, head, pack)
        keys, values = [], []
        for kp, vp in pools:
            if len(kp) < k_size or len(vp) < v_size:
                raise ValueError("cache pools shorter than the declared pages")
            ks, vs = [], []
            for t in range(length):
                k: list[int] = []
                v: list[int] = []
                step, amp = [], []
                for group in range(head // _GROUP):
                    header, ko, vo = _offsets(t, group, head, pack)
                    a, b = _SCALE.unpack_from(kp, header)
                    step.append(a)
                    amp.append(b)
                    k.extend(_read_codes(kp, ko))
                    v.extend(_read_codes(vp, vo))
                ks.append(Quantized(tuple(k), tuple(step), _QUANT.key))
                vs.append(Quantized(tuple(v), tuple(amp), _QUANT.value))
            keys.append(tuple(ks))
            values.append(tuple(vs))
        return cls(tuple(keys), tuple(values))


@dataclass(frozen=True, slots=True)
class QueryHead:
    """Scores are E6M9 before the causal mask. The blocks expose masked P, Z, L and O."""
    kv_head: int
    query: Quantized
    gate: Row
    scores: Row
    flash: fa.FlashResult
    tail: Quantized


@dataclass(frozen=True, slots=True)
class AttentionResult:
    output: Row | None
    cache: KVCache
    heads: tuple[QueryHead, ...]
    joined: Quantized | None
    faults: Fault


def run_attention_tile(
    xs: Sequence[Quantized], weights: AttentionWeights, cache: KVCache, rotations: Sequence[Sequence[int]],
    *, append_only: bool = False, block_size: int = _PAGE,
    token_orders: Sequence[Sequence[int]] | None = None,
) -> tuple[AttentionResult, ...]:
    """Run up to four tokens. Project and append all K/V before any QK reads.

    By default all rows see the same K/V traffic, with a different visible
    prefix. Explicit orders select causal K/V pairs in physical issue order.
    Returned snapshots include only the writes through their own token.
    The input rotation rows contain E6M9 cos/sin pairs for the rotary prefix.
    """
    if not 1 <= len(xs) <= 4 or len(rotations) != len(xs):
        raise ValueError("attention needs one rotation per token on one to four lanes")
    if token_orders is not None:
        if append_only or len(token_orders) != len(xs):
            raise ValueError("selection needs one token order per query row")
        for lane, order in enumerate(token_orders):
            if (not order or any(type(t) is not int or not 0 <= t <= len(cache)+lane for t in order)
                    or len(set(order)) != len(order)):
                raise ValueError("expected distinct, causal token positions")
    if type(block_size) is not int or not 1 <= block_size <= _PAGE:
        raise ValueError("Flash blocks have 1..256 tokens")
    if len(cache.keys) != weights.kv or (len(cache) and len(cache.keys[0][0].codes) != weights.head):
        raise ValueError("attention projection and cache geometry differ")
    dim, rot = weights.head, len(rotations[0])
    if not 0 < rot <= dim or rot % _GROUP or any(len(r) != rot for r in rotations):
        raise ValueError("expected matching, group-aligned rotary prefixes")
    if any(len(x.codes) != weights.hidden or x.rule != _QUANT.activation for x in xs):
        raise ValueError("attention requires an H-wide INT14 STEP activation")

    k_program = vpu.qk_head(dim, rot, _QUANT.key, rotated=dim)
    v_program = vpu.v_head(dim)
    snapshots = []
    faults = [Fault.NONE] * len(xs)
    for i, x in enumerate(xs):
        keys, values = [], []
        for k, v in zip(weights.k, weights.v, strict=True):
            kr = execute(k_program, dot=k.dot(x), meta=(*weights.k_norm, *rotations[i]))
            vr = execute(v_program, dot=v.dot(x))
            faults[i] |= kr.faults | vr.faults
            keys.append(kr.quantized)
            values.append(vr.quantized)
        cache = cache.append(keys, values)
        snapshots.append(cache)
    if append_only:
        return tuple(AttentionResult(None, snapshot, (), None, f)
                     for snapshot, f in zip(snapshots, faults, strict=True))

    q_program = vpu.qk_head(dim, rot, _QUANT.query, rotated=dim)
    # Decode routes sigmoid over ACT. Prefill keeps it in VRF. The ungated
    # image loads exact E6M9 ones into VRF and uses the same FA tail.
    local = not weights.gated or len(xs) > 1
    gate_program = vpu.gate_head(dim, local=local)
    tail_program = vpu.fa_tail(dim, local=local)
    ones: Row = ()
    if not weights.gated:
        copy = VpuProgram((Vec(Template.COPY_C, dim),))
        ones = execute(copy, meta=(31 << 9,) * dim).read(0, dim)
    group_size = weights.queries // weights.kv
    results = []
    for i, (x, snapshot) in enumerate(zip(xs, snapshots, strict=True)):
        heads = []
        keys_by_head, values_by_head, visible = cache.keys, cache.values, len(snapshot)
        if token_orders is not None:
            order = token_orders[i]
            keys_by_head = tuple(tuple(row[t] for t in order) for row in cache.keys)
            values_by_head = tuple(tuple(row[t] for t in order) for row in cache.values)
            visible = len(order)
        for h, q in enumerate(weights.q):
            kv = h // group_size
            qr = execute(q_program, dot=q.dot(x), meta=(*weights.q_norm, *rotations[i]))
            faults[i] |= qr.faults
            gate = ones
            if weights.gate is not None:
                gr = execute(gate_program, dot=weights.gate[h].dot(x))
                faults[i] |= gr.faults
                gate = gr.read(0, dim) if local else gr.act
            scores = gemm.qk(qr.quantized, keys_by_head[kv])
            flash = fa.flash_from_quantized(scores, values_by_head[kv], visible=visible,
                                            block_size=block_size)
            tr = execute(tail_program, fa=flash.outputs, scalar=flash.row_factor,
                         vrf={0: gate} if local else None, act=() if local else gate)
            faults[i] |= tr.faults
            heads.append(QueryHead(kv, qr.quantized, gate, scores, flash, tr.quantized))
        joined = Quantized.join(tuple(h.tail for h in heads))
        results.append(AttentionResult(weights.o.dot_tiled(joined), snapshot, tuple(heads), joined, faults[i]))
    return tuple(results)


def run_attention(
    x: Quantized, weights: AttentionWeights, cache: KVCache, rotation: Sequence[int], *,
    append_only: bool = False, block_size: int = _PAGE,
) -> AttentionResult:
    """Append one token, then evaluate all queries and Wo unless only KV is requested."""
    return run_attention_tile((x,), weights, cache, (rotation,),
                              append_only=append_only, block_size=block_size)[0]
