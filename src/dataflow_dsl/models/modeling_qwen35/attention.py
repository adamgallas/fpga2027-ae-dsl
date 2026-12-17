"""Qwen3.5 full attention: explicit projections, normalization, RoPE and head traversal."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...ir.expr import Expr
from ...frontend.api import (
    ActBuf, Control, Dram, Lane, MetaRegion, Ring, Vpu, VpuSlot, hw, range, tiles,
)
from ...ir.nodes import Value
from ...frontend.resources import ResourceGroup
from ..common.blocks import linear, load_meta, load_rope_one_to_one
from ..common.flash import flash_attn_decode, flash_attn_prefill, flash_init, flash_state
from .config import Qwen35Config

from ..modeling_qwen35_moe.config import Qwen35MoEConfig


def qwen35_decode_attention(
    cfg: Qwen35Config | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, hidden: Value,
    residual: VpuSlot, *, position: int | Expr, rope: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    params = resources.params.full[layer // cfg.full_attention_interval]
    k_cache = resources.cache.k[layer // cfg.full_attention_interval]
    v_cache = resources.cache.v[layer // cfg.full_attention_interval]
    scale = load_meta(resources.params.layers[layer].attn_norm, shape=(cfg.hidden_size,))
    q_scale = load_meta(params.q_norm, shape=(cfg.head_dim,))
    k_scale = load_meta(params.k_norm, shape=(cfg.head_dim,))
    residual.write(hidden)
    normalized = Vpu.rmsnorm(hidden, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    x = ActBuf.setup(
        lane=Lane.first,
        shape=(cfg.hidden_size,),
    )
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)

    kv_blocks = tiles(0, position + 1, hw.bk)
    heads = ActBuf.setup(lane=Lane.first, shape=(cfg.q_proj_dim,), append=cfg.num_q_heads)
    for kv_head in range(0, cfg.num_kv_heads, 1):
        k_raw = linear(x, params.k[kv_head])
        k_normed = Vpu.rmsnorm(k_raw, k_scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
        k_rot = Vpu.rope_prefix(k_normed, rope.pop(), rotary_dim=cfg.rope_dim)
        key = Vpu.quant(k_rot, quant.key)
        keys = ActBuf.setup()
        keys.push(key)

        v_raw = linear(x, params.v[kv_head])
        value = Vpu.quant(v_raw, quant.value)
        values = ActBuf.setup()
        values.push(value)
        Dram.write_cache_entry(k_cache[kv_head], position, position + 1, keys.pop())
        Dram.write_cache_entry(v_cache[kv_head], position, position + 1, values.pop())

        for head_tile in tiles(0, cfg.kv_group_size, hw.m):
            q = ActBuf.setup(lane=head_tile.extent, shape=(cfg.head_dim,))
            state = flash_state(q.lane, value_dim=cfg.head_dim)
            for i in range(0, head_tile.extent, 1):
                q_head = kv_head * cfg.kv_group_size + head_tile.begin + i
                q_raw = linear(x, params.q[q_head])
                q_normed = Vpu.rmsnorm(q_raw, q_scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
                q_rot = Vpu.rope_prefix(q_normed, rope.pop(), rotary_dim=cfg.rope_dim)
                query = Vpu.quant(q_rot, quant.query)
                Ring.push(query, to=i)

            arrived = Ring.pop(lane=q.lane)
            q.push(arrived)
            flash_init(state, arrived, value_dim=cfg.head_dim)

            if Control.static(cfg.attn_gate):
                gate = ActBuf.setup()
                for i in range(0, head_tile.extent, 1):
                    q_head = kv_head * cfg.kv_group_size + head_tile.begin + i
                    gate_raw = linear(x, params.gate[q_head])
                    activated = Vpu.sigmoid(gate_raw)
                    Ring.push(activated, to=i)
                arrived = Ring.pop(lane=q.lane)
                gate.push(arrived)

            attended = flash_attn_decode(
                q, k_cache[kv_head], v_cache[kv_head], state=state, kv_blocks=kv_blocks,
                head_dim=cfg.head_dim, position=position,
            )
            if Control.static(cfg.attn_gate):
                attended = Vpu.mul(attended, gate.pop())
            head = Vpu.quant(attended, quant.activation)
            bundle = Ring.gather(head, to=0)
            heads.push_append(bundle)

    output = linear(heads, params.o)
    return output


def qwen35_prefill_attention(
    cfg: Qwen35Config | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, hidden: Value,
    residual: VpuSlot, *, token_begin: int | Expr, token_end: int | Expr, bk: int,
    scale: MetaRegion, q_scale: MetaRegion, k_scale: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    params = resources.params.full[layer // cfg.full_attention_interval]
    k_cache = resources.cache.k[layer // cfg.full_attention_interval]
    v_cache = resources.cache.v[layer // cfg.full_attention_interval]
    active = token_end - token_begin
    rope = load_rope_one_to_one(
        resources.params.rope, token_begin, token_end, lane=active, shape=(cfg.rope_dim,),
    )
    residual.write(hidden)
    normalized = Vpu.rmsnorm(hidden, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    x = ActBuf.setup(
        lane=active, shape=(cfg.hidden_size,),
    )
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)

    kv_blocks = tiles(0, token_end, bk)
    heads = ActBuf.setup(lane=active, shape=(cfg.q_proj_dim,), append=cfg.num_q_heads)
    for kv_head in range(0, cfg.num_kv_heads, 1):
        k_raw = linear(x, params.k[kv_head])
        k_normed = Vpu.rmsnorm(k_raw, k_scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
        k_rot = Vpu.rope_prefix(k_normed, rope.pop(), rotary_dim=cfg.rope_dim)
        key = Vpu.quant(k_rot, quant.key)
        keys = ActBuf.setup()
        keys.push(key)

        v_raw = linear(x, params.v[kv_head])
        value = Vpu.quant(v_raw, quant.value)
        values = ActBuf.setup()
        values.push(value)
        Dram.write_cache_entry(k_cache[kv_head], token_begin, token_end, keys.pop())
        Dram.write_cache_entry(v_cache[kv_head], token_begin, token_end, values.pop())

        for group_head in range(0, cfg.kv_group_size, 1):
            q_head = kv_head * cfg.kv_group_size + group_head
            q_raw = linear(x, params.q[q_head])
            q_normed = Vpu.rmsnorm(q_raw, q_scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
            q_rot = Vpu.rope_prefix(q_normed, rope.pop(), rotary_dim=cfg.rope_dim)

            q = ActBuf.setup(lane=active, shape=(cfg.head_dim,))
            state = flash_state(q.lane, value_dim=cfg.head_dim)
            query = Vpu.quant(q_rot, quant.query)
            q.push(query)
            flash_init(state, query, value_dim=cfg.head_dim)

            if Control.static(cfg.attn_gate):
                gate_raw = linear(x, params.gate[q_head])
                activated = Vpu.sigmoid(gate_raw)
                gate = Vpu.hold(activated)

            attended = flash_attn_prefill(
                q, k_cache[kv_head], v_cache[kv_head], state=state, kv_blocks=kv_blocks,
                head_dim=cfg.head_dim, token_begin=token_begin, token_end=token_end,
            )
            if Control.static(cfg.attn_gate):
                attended = Vpu.mul(attended, gate)
            head = Vpu.quant(attended, quant.activation)
            heads.push_append(head)

    output = linear(heads, params.o)
    return output


def qwen35_prefill_kv_only(
    cfg: Qwen35Config | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, hidden: Value,
    *, token_begin: int | Expr, token_end: int | Expr, scale: MetaRegion, k_scale: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> None:
    """Populate the last layer's cache, including Qwen3.5's one-plus key norm."""
    params = resources.params.full[layer // cfg.full_attention_interval]
    active = token_end - token_begin
    rope = load_rope_one_to_one(
        resources.params.rope, token_begin, token_end, lane=active, shape=(cfg.rope_dim,),
    )
    normalized = Vpu.rmsnorm(hidden, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    x = ActBuf.setup(lane=active, shape=(cfg.hidden_size,))
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)
    for kv_head in range(0, cfg.num_kv_heads, 1):
        k_raw = linear(x, params.k[kv_head])
        k_normed = Vpu.rmsnorm(k_raw, k_scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
        k_rot = Vpu.rope_prefix(k_normed, rope.pop(), rotary_dim=cfg.rope_dim)
        key = Vpu.quant(k_rot, quant.key)
        keys = ActBuf.setup()
        keys.push(key)

        v_raw = linear(x, params.v[kv_head])
        value = Vpu.quant(v_raw, quant.value)
        values = ActBuf.setup()
        values.push(value)
        Dram.write_cache_entry(
            resources.cache.k[layer // cfg.full_attention_interval][kv_head], token_begin,
            token_end, keys.pop(),
        )
        Dram.write_cache_entry(
            resources.cache.v[layer // cfg.full_attention_interval][kv_head], token_begin,
            token_end, values.pop(),
        )


__all__ = ["qwen35_decode_attention", "qwen35_prefill_attention", "qwen35_prefill_kv_only"]
