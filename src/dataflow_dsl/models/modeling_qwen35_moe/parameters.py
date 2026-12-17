"""Qwen3.5 MoE owns routed and gated shared-expert resources."""

from __future__ import annotations
from ...frontend.resources import ResourceGroup, Resources
from ..modeling_qwen35.parameters import (
    full_attention_parameters, linear_attention_parameters, full_attention_cache, history_resources,
)
from ..common.parameters import shared_parameters
from .config import Qwen35MoEConfig


def qwen35_moe_resources(cfg: Qwen35MoEConfig) -> ResourceGroup:
    resources = Resources.group(
        token_ids=Resources.token_ids((cfg.max_seq_len,)), output=Resources.dram(
            (cfg.max_seq_len, cfg.vocab_size)
        ), hidden_pool=Resources.dram((cfg.max_seq_len, cfg.hidden_size)),
        activation_pool=Resources.dram((cfg.max_seq_len, cfg.hidden_size)),
        routes=Resources.moe((cfg.max_seq_len, cfg.max_seq_len * cfg.num_experts_per_token)), params=Resources.group(
            embed=Resources.embedding((cfg.vocab_size, cfg.hidden_size)), rope=Resources.rope(
                (cfg.max_seq_len, cfg.rope_dim)
            ), full=Resources.array(cfg.num_full_layers, full_attention_parameters(cfg)),
            linear=Resources.array(cfg.num_linear_layers, linear_attention_parameters(cfg)),
            layers=Resources.array(
                cfg.num_layers,
                Resources.group(
                    attn_norm=Resources.meta((cfg.hidden_size,)), moe_norm=Resources.meta(
                        (cfg.hidden_size,)
                    ), router=Resources.weight((cfg.num_experts, cfg.hidden_size)),
                    **shared_parameters(cfg.shared_expert_intermediate_size, cfg.hidden_size),
                    experts=Resources.array(
                        cfg.num_experts,
                        Resources.group(
                            gate_up=Resources.weight(
                                (2 * cfg.moe_intermediate_size, cfg.hidden_size)
                            ), down=Resources.weight((cfg.hidden_size, cfg.moe_intermediate_size)),
                        ),
                    ),
                ),
            ), final_norm=Resources.meta((cfg.hidden_size,)),
            **(
                {} if cfg.tie_word_embeddings else
                dict(lm_head=Resources.weight((cfg.vocab_size, cfg.hidden_size)))
            ),
        ), cache=full_attention_cache(cfg), history=history_resources(cfg),
    )
    return resources
