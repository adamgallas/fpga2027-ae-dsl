"""Separate full-attention, GDN, and feed-forward parameter/state families."""

from __future__ import annotations
from ...frontend.resources import ResourceGroup, Resources
from ..common.parameters import attention_parameters
from .config import Qwen35Config
from ..modeling_qwen35_moe.config import Qwen35MoEConfig


def full_attention_parameters(cfg: Qwen35Config | Qwen35MoEConfig) -> ResourceGroup:
    return Resources.group(**attention_parameters(cfg))


def linear_attention_parameters(cfg: Qwen35Config | Qwen35MoEConfig) -> ResourceGroup:
    dk, dv, taps = (cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim,)
    key = Resources.group(
        q=Resources.weight((dk, cfg.hidden_size)), k=Resources.weight((dk, cfg.hidden_size)),
        q_conv=Resources.array(taps, Resources.meta((dk,))),
        k_conv=Resources.array(taps, Resources.meta((dk,))),
    )
    value = Resources.group(
        v=Resources.weight((dv, cfg.hidden_size)), z=Resources.weight((dv, cfg.hidden_size)),
        a=Resources.weight((1, cfg.hidden_size)), b=Resources.weight((1, cfg.hidden_size)),
        v_conv=Resources.array(taps, Resources.meta((dv,))), dt_bias=Resources.meta((1,)),
        decay_rate=Resources.meta((1,)),
    )
    # decay_rate is exp(A_log), prepared from static weights, not a runtime gate.
    resources = Resources.group(
        key=Resources.array(cfg.linear_num_key_heads, key),
        value=Resources.array(cfg.linear_num_value_heads, value), norm=Resources.meta((dv,)),
        o=Resources.weight((cfg.hidden_size, cfg.linear_num_value_heads * dv)),
    )
    return resources


def history_resources(cfg: Qwen35Config | Qwen35MoEConfig) -> ResourceGroup:
    dk, dv, c = (cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim,)
    layer = Resources.group(
        q=Resources.array(
            cfg.linear_num_key_heads, Resources.conv_state((cfg.max_seq_len, dk), window=c)
        ), k=Resources.array(
            cfg.linear_num_key_heads, Resources.conv_state((cfg.max_seq_len, dk), window=c)
        ), v=Resources.array(
            cfg.linear_num_value_heads, Resources.conv_state((cfg.max_seq_len, dv), window=c)
        ), recurrent=Resources.array(cfg.linear_num_value_heads, Resources.state((dv, dk))),
    )
    resources = Resources.group(linear=Resources.array(cfg.num_linear_layers, layer))
    return resources


def full_attention_cache(cfg: Qwen35Config | Qwen35MoEConfig) -> ResourceGroup:
    resources = Resources.group(
        k=Resources.array(
            cfg.num_full_layers,
            Resources.array(cfg.num_kv_heads, Resources.cache((cfg.max_seq_len, cfg.head_dim))),
        ), v=Resources.array(
            cfg.num_full_layers,
            Resources.array(cfg.num_kv_heads, Resources.cache((cfg.max_seq_len, cfg.head_dim))),
        ),
    )
    return resources


def qwen35_resources(cfg: Qwen35Config) -> ResourceGroup:
    resources = Resources.group(
        token_ids=Resources.token_ids((cfg.max_seq_len,)),
        output=Resources.dram((cfg.max_seq_len, cfg.vocab_size)), params=Resources.group(
            embed=Resources.embedding((cfg.vocab_size, cfg.hidden_size)), rope=Resources.rope(
                (cfg.max_seq_len, cfg.rope_dim)
            ), linear=Resources.array(cfg.num_linear_layers, linear_attention_parameters(cfg)),
            full=Resources.array(cfg.num_full_layers, full_attention_parameters(cfg)),
            layers=Resources.array(
                cfg.num_layers,
                Resources.group(
                    attn_norm=Resources.meta((cfg.hidden_size,)), mlp_norm=Resources.meta(
                        (cfg.hidden_size,)
                    ), gate_up=Resources.weight((2 * cfg.intermediate_size, cfg.hidden_size)),
                    down=Resources.weight((cfg.hidden_size, cfg.intermediate_size)),
                ),
            ), final_norm=Resources.meta((cfg.hidden_size,)),
            **(
                {} if cfg.tie_word_embeddings else
                dict(lm_head=Resources.weight((cfg.vocab_size, cfg.hidden_size)))
            ),
        ), cache=full_attention_cache(cfg), history=history_resources(cfg),
    )
    return resources
