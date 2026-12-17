"""Qwen3 MoE owns its decode/prefill schedules and output path."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...frontend.api import (
    ActBuf, Control, Dram, Lane, Moe, Vpu, hw, range, semantic_program, tiles,
)
from ...ir.nodes import Hardware, SemanticProgram
from ..common.blocks import linear, load_meta, load_rope_broadcast
from ..modeling_qwen3.attention import qwen3_prefill_kv_only
from ..program import ModelProgram
from .attention import qwen3_decode_attention, qwen3_prefill_attn_router
from .config import Qwen3MoEConfig
from ..common.moe import decode_moe, prefill_moe
from .parameters import qwen3_moe_resources


def build_decode_program(
    cfg: Qwen3MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    resources = qwen3_moe_resources(cfg)

    @semantic_program(resources=resources, name=f'{cfg.name}_decode')
    def program() -> None:
        past_sequence_len = Control.param(lower=0, upper=cfg.max_seq_len - 1)
        position = past_sequence_len
        token_id = Control.param(lower=0, upper=cfg.vocab_size - 1)
        rope = load_rope_broadcast(
            resources.params.rope, position, position + 1, shape=(cfg.rope_dim,),
        )
        residual = Vpu.slot(lane=Lane.first, shape=(cfg.hidden_size,))
        embedding = Dram.read_embedding(resources.params.embed, token_id)

        for stage in tiles(cfg.num_layers, carry=embedding):
            attention_out = qwen3_decode_attention(
                cfg, resources, stage.index, stage.input, residual, position=position, rope=rope, quant=quant,
            )
            layer_out = decode_moe(cfg, resources, stage.index, attention_out, residual, quant=quant)
            stage.emit(layer_out)

        scale = load_meta(resources.params.final_norm, shape=(cfg.hidden_size,))
        normalized = Vpu.rmsnorm(stage.result, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
        x = ActBuf.setup(lane=Lane.first, shape=(cfg.hidden_size,))
        quantized = Vpu.quant(normalized, quant.activation)
        x.push(quantized)
        logits = linear(x, resources.params.lm_head)
        Dram.write_token_entry(resources.output, position, position + 1, logits)

    captured = program(m=m, bk=bk, hardware=hardware)
    return captured


def build_prefill_program(
    cfg: Qwen3MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    """Run routed full layers, then populate only the final layer's KV cache."""
    resources = qwen3_moe_resources(cfg)

    @semantic_program(resources=resources, name=f'{cfg.name}_prefill')
    def program() -> None:
        sequence_limit = min(cfg.max_seq_len, hw.route_cap)
        current_sequence_len = Control.param(lower=1, upper=sequence_limit)
        past_sequence_len = Control.param(lower=0, upper=cfg.max_seq_len - 1)
        sequence_end = past_sequence_len + current_sequence_len
        Control.require(sequence_end <= cfg.max_seq_len)
        for layer in range(0, cfg.num_layers, 1):
            params = resources.params.layers[layer]
            scale = load_meta(params.attn_norm)
            k_scale = load_meta(params.k_norm)
            if Control.when(layer == cfg.num_layers - 1):
                for tile in tiles(past_sequence_len, sequence_end, hw.m):
                    local_begin = tile.begin - past_sequence_len
                    local_end = tile.end - past_sequence_len
                    if Control.when(layer == 0):
                        rows = Dram.read_embedding(
                            resources.params.embed, resources.token_ids, local_begin, local_end
                        )
                        hidden = rows
                    else:
                        rows = Dram.read_token_entry(resources.hidden_pool, local_begin, local_end)
                        hidden = rows
                    qwen3_prefill_kv_only(
                        cfg, resources, layer, hidden, token_begin=tile.begin, token_end=tile.end, scale=scale, k_scale=k_scale, quant=quant,
                    )
            else:
                q_scale = load_meta(params.q_norm)
                norm = load_meta(params.moe_norm)
                routes = Moe.setup(
                    resources.routes, tokens=current_sequence_len, top_k=cfg.num_experts_per_token,
                    experts=cfg.num_experts
                )
                for tile in tiles(past_sequence_len, sequence_end, hw.m):
                    local_begin = tile.begin - past_sequence_len
                    local_end = tile.end - past_sequence_len
                    if Control.when(layer == 0):
                        rows = Dram.read_embedding(
                            resources.params.embed, resources.token_ids, local_begin, local_end
                        )
                        hidden = rows
                    else:
                        rows = Dram.read_token_entry(resources.hidden_pool, local_begin, local_end)
                        hidden = rows
                    qwen3_prefill_attn_router(
                        cfg, resources, layer, hidden, routes, past_sequence_len=past_sequence_len, token_begin=tile.begin,
                        token_end=tile.end, scale=scale, q_scale=q_scale, k_scale=k_scale, norm=norm, quant=quant,
                    )
                prefill_moe(cfg, resources, layer, routes, quant=quant)

    captured = program(m=m, bk=bk, hardware=hardware)
    return captured


def build_qwen3_moe(
    cfg: Qwen3MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> ModelProgram:
    """Collect this model's explicit decode and prefill entry programs."""
    decode = build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    prefill = build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    entries = {"decode": decode, "prefill": prefill}
    model = ModelProgram(cfg.name, entries)
    return model


__all__ = ["build_qwen3_moe", "build_decode_program", "build_prefill_program"]
