"""Qwen3 attention and its token-wise prefill router epilogue."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...ir.expr import Expr
from ...frontend.api import MetaRegion, MoeRoutes, Vpu, hw
from ...ir.nodes import Value
from ...frontend.resources import ResourceGroup
from ..modeling_qwen3.attention import qwen3_decode_attention, qwen3_prefill_attention
from .config import Qwen3MoEConfig
from ..common.moe import prefill_router


def qwen3_prefill_attn_router(
    cfg: Qwen3MoEConfig, resources: ResourceGroup, layer: int | Expr, hidden: Value,
    routes: MoeRoutes, *, past_sequence_len: int | Expr, token_begin: int | Expr, token_end: int | Expr,
    scale: MetaRegion, q_scale: MetaRegion, k_scale: MetaRegion, norm: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> None:
    local_begin = token_begin - past_sequence_len
    local_end = token_end - past_sequence_len
    residual = Vpu.slot(lane=token_end - token_begin, shape=(cfg.hidden_size,))
    attention = qwen3_prefill_attention(
        cfg, resources, layer, hidden, residual, token_begin=token_begin, token_end=token_end,
        bk=hw.bk, scale=scale, q_scale=q_scale, k_scale=k_scale, quant=quant,
    )
    prefill_router(cfg, resources, layer, attention, residual, routes, token_begin=local_begin,
                   token_end=local_end, norm=norm, quant=quant)


__all__ = ["qwen3_decode_attention", "qwen3_prefill_attn_router"]
