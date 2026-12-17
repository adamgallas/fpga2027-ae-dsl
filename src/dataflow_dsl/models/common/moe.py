"""Routing, shared and routed experts for sparse decoders."""

from __future__ import annotations

from ...quantization import QuantSpec
from ...ir.expr import Expr
from ...frontend.api import (
    ActBuf, Control, Dram, Lane, MetaRegion, Moe, MoeRoutes, Vpu, VpuSlot, range, tiles,
)
from ...ir.nodes import Value
from ...frontend.resources import ResourceGroup
from .blocks import linear, load_meta
from ..modeling_qwen3moe.config import Qwen3MoEConfig
from ..modeling_qwen35_moe.config import Qwen35MoEConfig
from .mlp import expert_mlp
from .router import router_scores


def decode_moe(
    cfg: Qwen3MoEConfig | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, attention_out: Value,
    residual: VpuSlot, *,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    """Reuse one on-chip input across the router and all selected experts."""
    P = resources.params.layers[layer]
    scale = load_meta(P.moe_norm, shape=(cfg.hidden_size,))
    x = ActBuf.setup(lane=Lane.first, shape=(cfg.hidden_size,))
    acc = Vpu.slot(lane=Lane.first, shape=(cfg.hidden_size,))
    updated = Vpu.add(attention_out, residual.read())
    acc.write(updated)
    normalized = Vpu.rmsnorm(updated, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)

    token_ids = Control.positions(0, 1)
    routes = Moe.setup(
        resources.routes, tokens=1, top_k=cfg.num_experts_per_token, experts=cfg.num_experts,
    )
    scores, indices = router_scores(x, P.router, k=cfg.num_experts_per_token)
    routes.push(token_ids=token_ids, expert_ids=indices, scores=scores)

    if Control.static(cfg.shared_expert_intermediate_size > 0):
        gate_raw = linear(x, P.shared_gate)
        gate_value = Vpu.sigmoid(gate_raw)
        gate = Vpu.hold(gate_value)
        shared = expert_mlp(x, P.shared, intermediate_size=cfg.shared_expert_intermediate_size, quant=quant)
        weighted_shared = Vpu.bcast_mul(shared, gate)
        with_shared = Vpu.add(weighted_shared, acc.read())
        acc.write(with_shared)

    for blk in tiles(cfg.num_experts_per_token):
        batch = routes.read_next_batch()
        expert = P.experts[batch.expert_i.expr]
        output = expert_mlp(x, expert, intermediate_size=cfg.moe_intermediate_size, quant=quant)
        weighted = Vpu.bcast_mul(output, routes.score.pop())
        updated = Vpu.add(weighted, acc.read())
        if Control.when(blk.not_last):
            acc.write(updated)
        else:
            blk.emit(updated)
    return blk.result


def prefill_moe(
    cfg: Qwen3MoEConfig | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, routes: MoeRoutes, *,
    quant: QuantSpec = QuantSpec(),
) -> None:
    """Drain expert-major batches after all token-wise routes are published."""
    P = resources.params.layers[layer]
    batch_count = routes.read_batch_count()
    for entry in range(0, batch_count, 1):
        batch = routes.read_next_batch()
        expert = P.experts[batch.expert_i.expr]
        x = ActBuf.setup(lane=batch.count, shape=(cfg.hidden_size,))
        acc = ActBuf.setup(lane=batch.count, shape=(cfg.hidden_size,))
        for i in range(0, batch.count, 1):
            row = Dram.read_token_at(resources.activation_pool, batch.token_ids, i, to=i)
            x.at(i).push(row)
        for i in range(0, batch.count, 1):
            old = Dram.read_token_at(resources.hidden_pool, batch.token_ids, i, to=i)
            acc.at(i).push(old)
        result = expert_mlp(x, expert, intermediate_size=cfg.moe_intermediate_size, quant=quant)
        weighted = Vpu.bcast_mul(result, routes.score.pop())
        updated = Vpu.add(weighted, acc.pop())
        rounded = Vpu.quant(updated, quant.partial_sum)
        sums = ActBuf.setup()
        sums.push(rounded)
        for i in range(0, batch.count, 1):
            Dram.write_token_at(resources.hidden_pool, batch.token_ids, i, sums.at(i).pop())


def prefill_router(
    cfg: Qwen3MoEConfig | Qwen35MoEConfig, resources: ResourceGroup, layer: int | Expr, attention: Value,
    residual: VpuSlot, routes: MoeRoutes, *, token_begin: int | Expr, token_end: int | Expr, norm: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> None:
    """Norm, shared expert and router stay with the arriving token tile."""
    params = resources.params.layers[layer]
    x = ActBuf.setup(lane=token_end - token_begin, shape=(cfg.hidden_size,))
    updated = Vpu.add(attention, residual.read())
    normalized = Vpu.rmsnorm(updated, norm.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)
    published = Vpu.quant(updated, quant.partial_sum)
    base = ActBuf.setup()
    base.push(published)
    token_ids = Control.positions(token_begin, token_end)
    scores, indices = router_scores(x, params.router, k=cfg.num_experts_per_token)
    routes.push(token_ids=token_ids, expert_ids=indices, scores=scores)
    if Control.static(cfg.shared_expert_intermediate_size > 0):
        gate_raw = linear(x, params.shared_gate)
        activated = Vpu.sigmoid(gate_raw)
        gate = Vpu.hold(activated)
    Dram.write_token_entry(resources.activation_pool, token_begin, token_end, x.pop())
    if Control.static(cfg.shared_expert_intermediate_size > 0):
        shared = expert_mlp(x, params.shared, intermediate_size=cfg.shared_expert_intermediate_size, quant=quant)
        weighted = Vpu.bcast_mul(shared, gate)
        updated = Vpu.add(weighted, base.pop())
        rounded = Vpu.quant(updated, quant.partial_sum)
        sums = ActBuf.setup()
        sums.push(rounded)
    else:
        sums = base
    Dram.write_token_entry(resources.hidden_pool, token_begin, token_end, sums.pop())
