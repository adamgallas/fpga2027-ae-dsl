"""Hierarchical resources for Qwen3 sparse MoE."""

from __future__ import annotations

from ...frontend.resources import ResourceGroup, Resources
from ..common.parameters import attention_parameters, shared_parameters
from .config import Qwen3MoEConfig


def qwen3_moe_resources(cfg: Qwen3MoEConfig) -> ResourceGroup:
    layer = Resources.group(
        attn_norm=Resources.meta((cfg.hidden_size,)),
        **attention_parameters(cfg),
        moe_norm=Resources.meta((cfg.hidden_size,)),
        **shared_parameters(cfg.shared_expert_intermediate_size, cfg.hidden_size),
        router=Resources.weight((cfg.num_experts, cfg.hidden_size)), experts=Resources.array(
            cfg.num_experts,
            Resources.group(
                gate_up=Resources.weight((2 * cfg.moe_intermediate_size, cfg.hidden_size)),
                down=Resources.weight((cfg.hidden_size, cfg.moe_intermediate_size)),
            ),
        ),
    )
    resources = Resources.group(
        token_ids=Resources.token_ids((cfg.max_seq_len,)), hidden_pool=Resources.dram(
            (cfg.max_seq_len, cfg.hidden_size)
        ), output=Resources.dram((cfg.max_seq_len, cfg.vocab_size)), params=Resources.group(
            embed=Resources.embedding((cfg.vocab_size, cfg.hidden_size)), rope=Resources.rope(
                (cfg.max_seq_len, cfg.rope_dim)
            ), layers=Resources.array(cfg.num_layers,
                                      layer), final_norm=Resources.meta((cfg.hidden_size,)),
            lm_head=Resources.weight((cfg.vocab_size, cfg.hidden_size)),
        ), cache=Resources.group(
            k=Resources.array(
                cfg.num_layers,
                Resources.array(cfg.num_kv_heads, Resources.cache((cfg.max_seq_len, cfg.head_dim))),
            ), v=Resources.array(
                cfg.num_layers,
                Resources.array(cfg.num_kv_heads, Resources.cache((cfg.max_seq_len, cfg.head_dim))),
            ),
        ), activation_pool=Resources.dram((cfg.max_seq_len, cfg.hidden_size)),
        routes=Resources.moe((cfg.max_seq_len, cfg.max_seq_len * cfg.num_experts_per_token)),
    )
    return resources


__all__ = ["qwen3_moe_resources"]
