"""Public Vpu namespace; operation implementations are grouped by function."""

from .elementwise import add, bcast_mul, mul, row_dot, signed_sqrt, sigmoid, gelu_erf, gelu_tanh, silu, softplus, exp, scale, quant, silu_mul, gelu_tanh_mul, swiglu_oai, relu, sqrt, clamp, div, split, join, gather, fill
from .normalization import layernorm, rmsnorm, rmsnorm_one_plus, l2norm, rmsnorm_no_scale, l1_normalize
from .attention import (
    rope_full, rope_prefix, rope_quarter, softcap, flash_seed, sink_seed, softmax, online_softmax,
    row_div, pv_update, topk,
)
from .recurrent import gated_delta_step, mlu_step
from .deepseek import deepseek_mhc4_embed, deepseek_mhc4_pre, deepseek_mhc4_post, deepseek_mhc4_head, rope_deepseek, inverse_rope_deepseek
from .residency import hold, slot, scalar_slot

__all__ = [
    'hold', 'slot', 'scalar_slot',
    'add', 'bcast_mul', 'mul', 'row_dot', 'signed_sqrt', 'sigmoid', 'gelu_erf', 'gelu_tanh', 'silu', 'softplus', 'exp', 'scale', 'quant', 'silu_mul',
    'gelu_tanh_mul', 'swiglu_oai', 'relu', 'sqrt', 'clamp', 'div', 'split', 'join', 'gather',
    'fill', 'layernorm', 'rmsnorm', 'rmsnorm_one_plus', 'l2norm', 'rmsnorm_no_scale', 'l1_normalize',
    'rope_full', 'rope_prefix', 'rope_quarter', 'softcap', 'flash_seed', 'sink_seed', 'softmax',
    'online_softmax', 'row_div',
    'pv_update', 'topk', 'gated_delta_step', 'mlu_step', 'deepseek_mhc4_embed', 'deepseek_mhc4_pre',
    'deepseek_mhc4_post', 'deepseek_mhc4_head', 'rope_deepseek', 'inverse_rope_deepseek'
]
