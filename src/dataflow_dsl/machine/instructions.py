"""Lane command transport for both concrete and symbolic operands.

The deployed VPU port accepts a three-bit class and 29 payload bits. For
design-space simulation a separate virtual VEC port carries the full
template ID plus the 25 operand bits. Non-VEC classes keep their deployed
encoding. No software simulator treats a wide VEC as a legacy QUANT.
"""
from __future__ import annotations

from ..ir.cmd import Reg, Value
from ..ir.vpu import Event, MaxMode, P, Quant
from ..quantization import DynamicInt, Scale
from .vpu_features import VpuMicroFeatures


def vec_register(vpu: VpuMicroFeatures) -> Reg:
    return Reg.VPU if vpu.template_id_bits == 4 else Reg.VEC_WIDE


def command_class(vpu: VpuMicroFeatures, reg: int, word: int) -> int:
    if reg == Reg.VEC_WIDE:
        if vec_register(vpu) != reg:
            raise ValueError("wide VEC port is unavailable on the deployed ABI")
        return 0
    if reg != Reg.VPU:
        raise ValueError("invalid VPU command port")
    kind = word >> 29
    if kind == 0 and vec_register(vpu) != reg:
        raise ValueError("use the wide VEC port for this machine")
    return kind


def quant(ins: Quant, n: Value) -> Value:
    rule = ins.rule
    amp = isinstance(rule, DynamicInt) and rule.scale == Scale.AMP
    variant = int(rule.bits == 8) if isinstance(rule, DynamicInt) else 2 + int(rule.fraction == 20)
    flags = (1 << 29 | variant << 27 | ins.use_factor << 26 | ins.release << 25
             | ins.dst << 12 | ins.wait << 11 | amp << 10)
    return ((n-1) << 14) | flags


def maximum(mode: MaxMode, n: Value, *, p: P = P.DOT, w0: Value = 0, last: Value = 0) -> Value:
    flags = 2 << 29 | mode << 27 | last << 26 | p << 24
    return ((n-1) << 12) | flags | w0


# repeat - 1 occupies bits 16:9, so one Flash command reaches at most this many blocks; a
# longer run of history is several commands, as hw/cases/system/common/vpu_ops.h's
# vpu_fa_run issues it.  Nothing here splits yet, and a repeat past the field would carry
# into `visible` and silently mask the wrong keys, so it is refused instead.  Target.context
# keeps every compiled schedule well inside this; see Vpu.operator_constraints.
FLASH_MAX_REPEAT = 256


def flash(dim: int, visible: Value, *, repeat: Value = 1, causal: Value = 0, last: Value = 0) -> Value:
    if dim not in (128, 256, 512):
        raise ValueError("unsupported Flash head width")
    if isinstance(repeat, int) and not 1 <= repeat <= FLASH_MAX_REPEAT:
        raise ValueError(f"one Flash command covers 1..{FLASH_MAX_REPEAT} blocks, not {repeat}; "
                         "split the run the way vpu_fa_run does")
    code = {128: 2, 256: 0, 512: 1}[dim]
    return ((3 << 29) | (last << 28) | (causal << 27) | ((visible & 1023) << 17)
            | ((repeat-1) << 9) | (code << 7))


def la_heads(first: Value, second: Value) -> Value:
    return (4 << 29) | (1 << 27) | (second << 12) | first


def la_load(base: Value, n: Value, *, scalar: bool = False) -> Value:
    return (4 << 29) | (scalar << 26) | ((n-1) << 15) | base


def barrier(event: Event) -> int:
    return (5 << 29) | int(event)


def ring(lanes: int, *, gather: bool) -> int:
    if not 1 <= lanes <= 8:
        raise ValueError("ring frame must contain 1 to 8 lanes")
    # VI_RING keeps the low two bits at [26:25] and places the third at [24].
    last = lanes - 1
    return (6 << 29) | ((2 if gather else 1) << 27) | ((last & 3) << 25) | ((last >> 2) << 24)
