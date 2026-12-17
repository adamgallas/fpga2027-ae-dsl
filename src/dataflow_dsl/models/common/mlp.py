"""SwiGLU projections and the dense decoder's residual path."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...frontend.api import ActBuf, ActRegion, Vpu, VpuSlot
from ...ir.nodes import Value
from ...frontend.resources import ResourceGroup
from ..modeling_qwen3.config import Qwen3Config
from ..modeling_qwen35.config import Qwen35Config
from .blocks import linear, load_meta


def expert_mlp(
    x: ActRegion, expert: ResourceGroup, *, intermediate_size: int,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    gate_up = linear(x, expert.gate_up)
    activated = Vpu.silu_mul(gate_up)
    quantized_mid = Vpu.quant(activated, quant.activation)
    mid = ActBuf.setup(shape=(intermediate_size,))
    mid.push(quantized_mid)
    output = linear(mid, expert.down)
    return output


def dense_mlp(
    cfg: Qwen3Config | Qwen35Config, params: ResourceGroup, attention_out: Value, residual: VpuSlot, *,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    scale = load_meta(params.mlp_norm, shape=(cfg.hidden_size,))
    updated = Vpu.add(attention_out, residual.read())
    residual.write(updated)
    normalized = Vpu.rmsnorm(updated, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    x = ActBuf.setup(lane=residual.lane, shape=(cfg.hidden_size,))
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)

    output = expert_mlp(x, params, intermediate_size=cfg.intermediate_size, quant=quant)
    updated = Vpu.add(output, residual.read())
    return updated
