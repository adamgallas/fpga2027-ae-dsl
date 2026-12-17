"""Qwen3.5 MoE entries: token-wise mixer/router, then expert-wise batches."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...frontend.api import (
    ActBuf, Control, Dram, Moe, Vpu, hw, range, semantic_program, tiles,
)
from ...ir.nodes import Hardware, SemanticProgram
from ..common.blocks import linear, load_meta, load_rope_broadcast
from ..program import ModelProgram
from ..modeling_qwen35.attention import (
    qwen35_decode_attention, qwen35_prefill_attention, qwen35_prefill_kv_only,
)
from ..modeling_qwen35.linear_attention import (
    qwen35_decode_linear_attention, qwen35_prefill_linear_attention,
)
from .config import Qwen35MoEConfig
from ..common.moe import decode_moe, prefill_moe, prefill_router
from .parameters import qwen35_moe_resources


def build_decode_program(
    cfg: Qwen35MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    resources = qwen35_moe_resources(cfg)
    interval = cfg.full_attention_interval
    output_weight = resources.params.embed if cfg.tie_word_embeddings else resources.params.lm_head

    @semantic_program(resources=resources, name=f"{cfg.name}_decode")
    def program() -> None:
        past_sequence_len = Control.param(lower=0, upper=cfg.max_seq_len - 1)
        position = past_sequence_len
        token_id = Control.param(lower=0, upper=cfg.vocab_size - 1)
        rope = load_rope_broadcast(
            resources.params.rope, position, position + 1, shape=(cfg.rope_dim,),
        )
        residual = Vpu.slot(lane=1, shape=(cfg.hidden_size,))
        embedding = Dram.read_embedding(resources.params.embed, token_id)
        for group in tiles(cfg.num_full_layers, carry=embedding):
            for stage in tiles(interval - 1, carry=group.input):
                layer = group.index * interval + stage.index
                attention = qwen35_decode_linear_attention(
                    cfg, resources,
                    group.index * (interval - 1) + stage.index, stage.input, residual,
                    position=position, quant=quant,
                )
                output = decode_moe(cfg, resources, layer, attention, residual, quant=quant)
                stage.emit(output)
            layer = group.index * interval + interval - 1
            attention = qwen35_decode_attention(
                cfg, resources, layer, stage.result, residual, position=position, rope=rope, quant=quant,
            )
            output = decode_moe(cfg, resources, layer, attention, residual, quant=quant)
            group.emit(output)
        norm = load_meta(resources.params.final_norm)
        x = ActBuf.setup(lane=1, shape=(cfg.hidden_size,))
        normalized = Vpu.rmsnorm(group.result, norm.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
        quantized = Vpu.quant(normalized, quant.activation)
        x.push(quantized)
        logits = linear(x, output_weight)
        Dram.write_token_entry(resources.output, position, position + 1, logits)

    captured = program(m=m, bk=bk, hardware=hardware)
    return captured


def build_prefill_program(
    cfg: Qwen35MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    resources = qwen35_moe_resources(cfg)
    interval = cfg.full_attention_interval

    @semantic_program(resources=resources, name=f"{cfg.name}_prefill")
    def program() -> None:
        limit = min(cfg.max_seq_len, hw.route_cap)
        current_sequence_len = Control.param(lower=1, upper=limit)
        past_sequence_len = Control.param(lower=0, upper=cfg.max_seq_len - 1)
        sequence_end = past_sequence_len + current_sequence_len
        Control.require(sequence_end <= cfg.max_seq_len)
        for layer in range(0, cfg.num_layers, 1):
            params = resources.params.layers[layer]
            scale = load_meta(params.attn_norm)
            if Control.when(layer == cfg.num_layers - 1):
                full = resources.params.full[layer // interval]
                k_scale = load_meta(full.k_norm)
                for tile in tiles(past_sequence_len, sequence_end, hw.m):
                    local_begin = tile.begin - past_sequence_len
                    local_end = tile.end - past_sequence_len
                    hidden = Dram.read_token_entry(resources.hidden_pool, local_begin, local_end)
                    qwen35_prefill_kv_only(
                        cfg, resources, layer, hidden, token_begin=tile.begin, token_end=tile.end,
                        scale=scale, k_scale=k_scale, quant=quant,
                    )
            else:
                norm = load_meta(params.moe_norm)
                routes = Moe.setup(
                    resources.routes, tokens=current_sequence_len, top_k=cfg.num_experts_per_token,
                    experts=cfg.num_experts
                )
                if Control.when(layer % interval == interval - 1):
                    full = resources.params.full[layer // interval]
                    q_scale = load_meta(full.q_norm)
                    k_scale = load_meta(full.k_norm)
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
                        residual = Vpu.slot(lane=tile.extent, shape=(cfg.hidden_size,))
                        attention = qwen35_prefill_attention(
                            cfg, resources, layer, hidden, residual, token_begin=tile.begin,
                            token_end=tile.end, bk=hw.bk, scale=scale, q_scale=q_scale, k_scale=k_scale, quant=quant,
                        )
                        prefill_router(
                            cfg, resources, layer, attention, residual, routes, token_begin=local_begin,
                            token_end=local_end, norm=norm, quant=quant,
                        )
                else:
                    linear_params = resources.params.linear[layer - layer // interval]
                    gdn_norm = load_meta(linear_params.norm)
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
                        residual = Vpu.slot(lane=tile.extent, shape=(cfg.hidden_size,))
                        attention = qwen35_prefill_linear_attention(
                            cfg, resources, layer - layer // interval, hidden, residual,
                            token_begin=tile.begin, token_end=tile.end, scale=scale, norm=gdn_norm, quant=quant,
                        )
                        prefill_router(
                            cfg, resources, layer, attention, residual, routes, token_begin=local_begin,
                            token_end=local_end, norm=norm, quant=quant,
                        )
                prefill_moe(cfg, resources, layer, routes, quant=quant)

    captured = program(m=m, bk=bk, hardware=hardware)
    return captured


def build_qwen35_moe(
    cfg: Qwen35MoEConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> ModelProgram:
    decode = build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    prefill = build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    entries = {"decode": decode, "prefill": prefill}
    model = ModelProgram(cfg.name, entries)
    return model
