"""Qwen3.5 GDN: explicit projections and local arithmetic around row cascades.

Convolution histories use explicit DRAM ports. Decode streams recurrent state
from and to DRAM in group 0; prefill cascades it across the token groups.
Q/K are shared by value heads in one key group.
The recurrent kernel streams [Dv,Dk] in two passes per row;
it does not put a full recurrent matrix in every VPU's working buffer.
"""

from __future__ import annotations

from ...quantization import QuantSpec
import math
from ...ir.expr import Expr
from ...frontend.api import (
    ActBuf, ActRegion, Dram, Lane, MetaRegion, Ring, Vpu, VpuSlot, range,
)
from ...ir.nodes import Value
from ...frontend.resources import ResourceGroup, ResourceRef
from ..common.blocks import linear, load_meta, load_meta_table
from .config import Qwen35Config
from ..modeling_qwen35_moe.config import Qwen35MoEConfig


def conv4_decode(
    projected: Value, history: ResourceRef, kernel: MetaRegion, *, position: int | Expr,
) -> Value:
    """Match the four rounded MAC steps on the lane, newest to oldest."""
    product = Vpu.mul(projected, kernel.pop(select=3))
    acc = Vpu.hold(product)
    Dram.write_conv_state(history, position, position + 1, projected)

    state2 = Dram.read_state(history, position=position - 1)
    product = Vpu.mul(state2, kernel.pop(select=2))
    summed = Vpu.add(product, acc)
    acc = Vpu.hold(summed)

    state1 = Dram.read_state(history, position=position - 2)
    product = Vpu.mul(state1, kernel.pop(select=1))
    summed = Vpu.add(product, acc)
    acc = Vpu.hold(summed)

    state0 = Dram.read_state(history, position=position - 3)
    product = Vpu.mul(state0, kernel.pop(select=0))
    result = Vpu.add(product, acc)
    activated = Vpu.silu(result)
    return activated


def conv4_prefill(
    projected: Value, history: ResourceRef, kernel: MetaRegion, *, begin: int | Expr,
    end: int | Expr,
) -> Value:
    """Accumulate the current tap, then three raw-vector neighbor rounds."""
    active = end - begin
    lanes = Lane.prefix(active)
    g = Lane.index

    product = Vpu.mul(projected, kernel.pop(select=3))
    acc = Vpu.hold(product)
    Ring.push(projected, to=g + 1, when=g + 1 < active)
    Dram.write_conv_state(history, begin, end, projected)

    state0 = Dram.read_state(history, position=begin - 1)
    Ring.push(state0, to=0)
    previous = Ring.pop(lane=lanes)
    product = Vpu.mul(previous, kernel.pop(select=2))
    summed = Vpu.add(product, acc)
    acc = Vpu.hold(summed)
    Ring.push(previous, to=g + 1, when=g + 1 < active)

    state1 = Dram.read_state(history, position=begin - 2)
    Ring.push(state1, to=0)
    previous = Ring.pop(lane=lanes)
    product = Vpu.mul(previous, kernel.pop(select=1))
    summed = Vpu.add(product, acc)
    acc = Vpu.hold(summed)
    Ring.push(previous, to=g + 1, when=g + 1 < active)

    state2 = Dram.read_state(history, position=begin - 3)
    Ring.push(state2, to=0)
    previous = Ring.pop(lane=lanes)
    product = Vpu.mul(previous, kernel.pop(select=0))
    result = Vpu.add(product, acc)
    activated = Vpu.silu(result)
    return activated


def gates(x: ActRegion, params: ResourceGroup) -> tuple[Value, Value, Value]:
    dt_bias = load_meta(params.dt_bias)
    decay_rate = load_meta(params.decay_rate)
    z_raw = linear(x, params.z)
    z_value = Vpu.silu(z_raw)
    z = Vpu.hold(z_value)
    beta_raw = linear(x, params.b)
    beta_value = Vpu.sigmoid(beta_raw)
    beta = Vpu.hold(beta_value)
    a_raw = linear(x, params.a)
    shifted = Vpu.add(a_raw, dt_bias.pop())
    positive = Vpu.softplus(shifted)
    rate = Vpu.mul(positive, decay_rate.pop())
    decay = Vpu.scale(rate, -1.0)
    alpha_value = Vpu.exp(decay)
    alpha = Vpu.hold(alpha_value)
    return z, beta, alpha


def qwen35_decode_linear_attention(
    cfg: Qwen35Config | Qwen35MoEConfig, resources: ResourceGroup, linear_layer: int | Expr,
    hidden: Value, residual: VpuSlot, *, position: int | Expr,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    """Update one token in group 0 with explicit recurrent state DMA."""
    index = linear_layer
    layer = index + index // (cfg.full_attention_interval - 1)
    scale = load_meta(resources.params.layers[layer].attn_norm)
    params = resources.params.linear[index]
    history = resources.history.linear[index]
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    norm = load_meta(params.norm)
    x = ActBuf.setup(
        lane=Lane.first,
        shape=(cfg.hidden_size,),
    )
    residual.write(hidden)
    normalized = Vpu.rmsnorm(hidden, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)
    heads = ActBuf.setup(
        lane=Lane.first, shape=(cfg.linear_num_value_heads * dv,),
        append=cfg.linear_num_value_heads,
    )
    for hk in range(0, cfg.linear_num_key_heads, 1):
        kp = params.key[hk]
        q_kernel = load_meta_table(kp.q_conv, shape=(dk,))
        q_raw = linear(x, kp.q)
        q_conv = conv4_decode(q_raw, history.q[hk], q_kernel, position=position)
        q_norm = Vpu.l2norm(q_conv, eps=1e-6)
        q_scaled = Vpu.scale(q_norm, 1.0 / math.sqrt(dk))
        q = Vpu.hold(q_scaled)
        k_kernel = load_meta_table(kp.k_conv, shape=(dk,))
        k_raw = linear(x, kp.k)
        k_conv = conv4_decode(k_raw, history.k[hk], k_kernel, position=position)
        k_norm = Vpu.l2norm(k_conv, eps=1e-6)
        k = Vpu.hold(k_norm)
        for inner in range(0, cfg.linear_group_size, 1):
            hv = hk * cfg.linear_group_size + inner
            vp = params.value[hv]
            v_kernel = load_meta_table(vp.v_conv, shape=(dv,))
            v_raw = linear(x, vp.v)
            v_conv = conv4_decode(v_raw, history.v[hv], v_kernel, position=position)
            v = Vpu.hold(v_conv)
            z, beta, alpha = gates(x, vp)
            recurrent_read = Dram.read_state(history.recurrent[hv], reset=position == 0)
            next_state, core = Vpu.gated_delta_step(
                recurrent_read, q, k, v, alpha=alpha, beta=beta,
            )
            Dram.write_state(history.recurrent[hv], next_state)
            core_norm = Vpu.rmsnorm(core, norm.pop(), eps=cfg.rms_norm_eps)
            gated = Vpu.mul(core_norm, z)
            head = Vpu.quant(gated, quant.activation)
            heads.push_append(head)
    output = linear(heads, params.o)
    return output


def qwen35_prefill_linear_attention(
    cfg: Qwen35Config | Qwen35MoEConfig, resources: ResourceGroup, linear_layer: int | Expr,
    hidden: Value, residual: VpuSlot, *, token_begin: int | Expr, token_end: int | Expr,
    scale: MetaRegion, norm: MetaRegion,
    quant: QuantSpec = QuantSpec(),
) -> Value:
    """Stream DRAM state through the token groups and write back each tile."""
    index = linear_layer
    x = ActBuf.setup(
        lane=token_end - token_begin, shape=(cfg.hidden_size,),
    )
    residual.write(hidden)
    normalized = Vpu.rmsnorm(hidden, scale.pop(), eps=cfg.rms_norm_eps, convention=cfg.norm)
    quantized = Vpu.quant(normalized, quant.activation)
    x.push(quantized)
    params = resources.params.linear[index]
    history = resources.history.linear[index]
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    heads = ActBuf.setup(
        shape=(cfg.linear_num_value_heads * dv,),
        append=cfg.linear_num_value_heads,
    )
    for hk in range(0, cfg.linear_num_key_heads, 1):
        kp = params.key[hk]
        q_kernel = load_meta_table(kp.q_conv, shape=(dk,))
        q_raw = linear(x, kp.q)
        q_conv = conv4_prefill(
            q_raw, history.q[hk], q_kernel, begin=token_begin, end=token_end,
        )
        q_norm = Vpu.l2norm(q_conv, eps=1e-6)
        q_scaled = Vpu.scale(q_norm, 1.0 / math.sqrt(dk))
        q = Vpu.hold(q_scaled)
        k_kernel = load_meta_table(kp.k_conv, shape=(dk,))
        k_raw = linear(x, kp.k)
        k_conv = conv4_prefill(
            k_raw, history.k[hk], k_kernel, begin=token_begin, end=token_end,
        )
        k_norm = Vpu.l2norm(k_conv, eps=1e-6)
        k = Vpu.hold(k_norm)
        for inner in range(0, cfg.linear_group_size, 1):
            hv = hk * cfg.linear_group_size + inner
            vp = params.value[hv]
            v_kernel = load_meta_table(vp.v_conv, shape=(dv,))
            v_raw = linear(x, vp.v)
            v_conv = conv4_prefill(
                v_raw, history.v[hv], v_kernel, begin=token_begin, end=token_end,
            )
            v = Vpu.hold(v_conv)
            z, beta, alpha = gates(x, vp)
            state_read = Dram.read_state(history.recurrent[hv], reset=token_begin == 0)
            with Ring.cascade(push=state_read, active=token_end - token_begin) as cascade:
                next_state, core = Vpu.gated_delta_step(
                    cascade.state, q, k, v, alpha=alpha, beta=beta,
                )
                cascade.forward(next_state)
                core_norm = Vpu.rmsnorm(core, norm.pop(), eps=cfg.rms_norm_eps)
                gated = Vpu.mul(core_norm, z)
                head = Vpu.quant(gated, quant.activation)
                heads.push_append(head)
            Dram.write_state(history.recurrent[hv], cascade.pop())
    output = linear(heads, params.o)
    return output
