"""Qwen3 dense parameter and KV-cache resource tree."""

from __future__ import annotations

from ...frontend.resources import ResourceGroup, Resources
from ..common.parameters import attention_parameters
from .config import Qwen3Config


def qwen3_resources(cfg: Qwen3Config) -> ResourceGroup:
    layer = Resources.group(
        attn_norm=Resources.meta((cfg.hidden_size,)),
        **attention_parameters(cfg),
        mlp_norm=Resources.meta((cfg.hidden_size,)),
        gate_up=Resources.weight((2 * cfg.intermediate_size, cfg.hidden_size)),
        down=Resources.weight((cfg.hidden_size, cfg.intermediate_size)),
    )
    resources = Resources.group(
        token_ids=Resources.token_ids((cfg.max_seq_len,)),
        output=Resources.dram((cfg.max_seq_len, cfg.vocab_size)), params=Resources.group(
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
        ),
    )
    return resources


__all__ = ["qwen3_resources"]
