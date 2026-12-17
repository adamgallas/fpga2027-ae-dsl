"""Composable recipes for the unified lane. Counts are entrance words per lane."""
from ..ir.vpu import (
    MAX_TOPK, C, P, Q, R1, RW, AccMode, Barrier, Count, Dst, Event, FixedPoint, Instruction, Mask, Maximum, MaxMode,
    Quant, QuantDst, Template as T, Vec, VpuProgram,
)
from ..quantization import DynamicInt, QuantSpec


def swiglu(
    pairs: Count, *, scratch: Count = 0, rule: DynamicInt = QuantSpec().activation,
    origins: tuple[str, ...] = (),
) -> VpuProgram:
    """DOT supplies interleaved [gate, up]. RW stays live through QUANT."""
    return VpuProgram((
        RW(scratch, scratch), Vec(T.UG, 2 * pairs, P.DOT, amax=True), Quant(pairs, rule),
    ), origins)


def rmsnorm(
    n: Count, *, source: Count = 0, scratch: Count = 0, rule: DynamicInt = QuantSpec().activation,
    act_e9: bool = False,
) -> VpuProgram:
    """Keep gamma*x in scratch. RR scales only the dynamic header."""
    return VpuProgram((
        RW(source, scratch), Vec(T.NORM, n, P.ACT if act_e9 else P.VRF, Q.ACT_E9 if act_e9 else Q.VRF,
                                  mode=AccMode.MEAN, amax=True),
        RW(scratch, scratch), Quant(n, rule, use_factor=True, release=True),
    ))


def _row_segments(n: Count, h: Count) -> tuple[tuple[Count, Count], ...]:
    if isinstance(n, int) and n > 2048:
        if n > 4096 or (isinstance(h, int) and h+n > 4096):
            raise ValueError("segmented row exceeds 4096 VRF words")
        return ((h, 2048), (h+2048, n-2048))
    return ((h, n),)


def residual(n: Count, *, h: Count = 0, prefill: bool = False) -> VpuProgram:
    ops: list[Instruction] = []
    for base, count in _row_segments(n, h):
        ops.extend((RW(base, base), R1(base), Vec(T.ADD_Q, count, P.DOT, Q.ACT_E9 if prefill else Q.VRF)))
    return VpuProgram(tuple(ops))


def residual_norm(n: Count, *, h: Count = 0, scratch: Count = 2048, prefill: bool = False) -> VpuProgram:
    return VpuProgram((
        *residual(n, h=h, prefill=prefill).instructions,
        *rmsnorm(n, source=h, scratch=scratch).instructions,
    ))


def publish(n: Count, *, h: Count = 0) -> VpuProgram:
    return VpuProgram((RW(h, h), Vec(T.PASS, n, dst=Dst.ACT_E9)))


def reload(n: Count, *, h: Count = 0) -> VpuProgram:
    ops: list[Instruction] = []
    for base, count in _row_segments(n, h):
        ops.extend((RW(base, base), Vec(T.PASS, count, P.ACT, Q.ACT_E9)))
    return VpuProgram(tuple(ops))


def qk_head(
    head: int, rot: int, rule: DynamicInt = QuantSpec().query, *,
    source: Count = 0, rotated: Count | None = None, p: P = P.DOT,
) -> VpuProgram:
    """META supplies gamma[head] then interleaved cosine/sine[rot]."""
    if p not in (P.DOT, P.VRF):
        raise ValueError("QK normalization needs a DOT or a resident VRF row")
    if not 0 < rot <= head or rot % 2 or (rot < head and rot % rule.group):
        raise ValueError("RoPE needs pairs and a group-aligned prefix before PASS")
    out = source if rotated is None else rotated
    steps: list[Instruction] = [
        RW(source, source), Vec(T.NORM, head, p, mode=AccMode.MEAN),
        RW(source, out), Vec(T.ROPE, rot, amax=True),
    ]
    if rot < head:
        steps.extend((RW(source + rot, out + rot), Vec(T.PASS, head - rot, amax=True)))
    steps.extend((RW(out, out), Quant(head, rule, use_factor=True, release=True)))
    return VpuProgram(tuple(steps))


def v_head(head: Count, *, scratch: Count = 0, rule: DynamicInt = QuantSpec().value) -> VpuProgram:
    return VpuProgram((
        RW(scratch, scratch), Vec(T.PASS, head, P.DOT, amax=True),
        RW(scratch, scratch), Quant(head, rule),
    ))


def gate_head(n: Count, *, gate: Count = 0, local: bool = True) -> VpuProgram:
    op = Vec(T.SFU_SIG, n, P.DOT, dst=Dst.VRF if local else Dst.ACT)
    return VpuProgram((RW(gate, gate), op) if local else (op,))


def fa_tail(n: Count, *, gate: Count = 0, out: Count = 0, local: bool = True) -> VpuProgram:
    """FA supplies O via Q and RR(128*L) via the scalar port."""
    return VpuProgram((
        Barrier(Event.FA_DEN_DONE), RW(gate, out),
        Vec(T.MUL_Q, n, P.VRF if local else P.ACT, Q.FA, amax=True),
        RW(out, out), Quant(n, QuantSpec().activation, use_factor=True, release=True),
    ))


def conv4(n: Count, *, hist: Count = 0, y: Count = 2048, lane_last: Count = 0) -> VpuProgram:
    """Lane zero preloads three histories. All lanes consume weights newest first."""
    steps: list[Instruction] = [
        Mask(0), RW(hist, hist), Vec(T.COPY_C, 3 * n), Mask(lane_last),
        RW(y, y), Vec(T.MUL_C, n, P.DOT, dst=Dst.VRF_CONV), R1(y),
    ]
    for i in range(3):
        steps.extend((RW(hist + i * n, y),
                      Vec(T.MUL_ADD, n, P.CONV, dst=Dst.VRF if i == 2 else Dst.VRF_CONV)))
    return VpuProgram(tuple(steps))


def silu(n: Count, *, p: P = P.VRF, source: Count = 0, out: Count = 0) -> VpuProgram:
    return VpuProgram((RW(source, out), Vec(T.SILU, n, p)))


def silu_l2(
    n: Count, *, query: bool, source: Count = 0, scratch: Count = 0,
    dst: QuantDst = QuantDst.LA, out: Count = 0,
) -> VpuProgram:
    mode, rule = (AccMode.SCALE_N, FixedPoint(20)) if query else (AccMode.SUM_EPS, FixedPoint(17))
    barrier = (Barrier(Event.LA_SCAN_IDLE),) if dst == QuantDst.LA else ()
    return VpuProgram((
        RW(source, scratch), Vec(T.SILU_L2, n, mode=mode), *barrier,
        RW(scratch, out), Quant(n, rule, dst, use_factor=True, release=True),
    ))


def beta(n: Count, *, out: Count = 0, interleaved: bool = False) -> VpuProgram:
    return VpuProgram((RW(0, out, write_stride2=interleaved), Vec(T.SFU_SIG, n, P.DOT)))


def log2_decay(
    n: Count, *, scratch: Count = 0, out: Count = 0, interleaved: bool = False,
) -> VpuProgram:
    """Second META row is the packed signed rate, including the base conversion."""
    return VpuProgram((
        RW(scratch, scratch), Vec(T.ADD_C, n, P.DOT),
        RW(scratch, out, write_stride2=interleaved), Vec(T.SOFTPLUS_MUL, n, wait=True),
    ))


def gdn_post(
    n: Count, *, core: Count = 0, silu_z: Count = 2048, scratch: Count = 0, out: Count = 0,
    done: Event = Event.LA_CORE0_DONE,
) -> VpuProgram:
    if done not in (Event.LA_CORE0_DONE, Event.LA_CORE1_DONE):
        raise ValueError("expected a completed LA core")
    return VpuProgram((
        Barrier(done), RW(core, scratch), Vec(T.NORM, n, mode=AccMode.MEAN),
        RW(scratch, out), R1(silu_z), Vec(T.MUL_Q, n, amax=True),
        RW(out, out), Quant(n, QuantSpec().activation, use_factor=True, release=True),
    ))


def router(experts: Count, *, top: Count = 0, z: Count = MAX_TOPK, t: Count = 2*MAX_TOPK) -> VpuProgram:
    """MAX deposits rank zero in the scalar register. DECAY replaces it with RR(sum)."""
    return VpuProgram((
        Maximum(MaxMode.TOPK, experts, w0=top),
        RW(top, z), Vec(T.SUB_C, MAX_TOPK, c=C.SCALAR, release=True, wait=True),
        RW(z, t), Vec(T.SFU_DECAY, MAX_TOPK, wait=True),
        RW(t, t), Vec(T.MUL_C, MAX_TOPK, c=C.SCALAR, dst=Dst.MOE, release=True, wait=True),
    ))


def shared_gate() -> VpuProgram:
    return VpuProgram((Vec(T.SFU_SIG, 1, P.DOT, dst=Dst.SCALAR),))


def expert_accumulate(
    n: Count, *, acc: Count = 0, shared: bool = False, prefill: bool = False,
) -> VpuProgram:
    """Consume one routed score per row. A shared score stays E6M11 throughout."""
    load = () if shared else (Vec(T.COPY_C, 1, P.DOT, c=C.MOE, dst=Dst.SCALAR),)
    q, dst = (Q.ACT, Dst.ACT_E9) if prefill else (Q.VRF, Dst.VRF)
    return VpuProgram((
        *load, RW(acc, acc), R1(acc), Vec(T.MUL_ADD, n, P.DOT, q, C.SCALAR, dst, release=True),
    ))


def logits(n: Count) -> VpuProgram:
    return VpuProgram((Vec(T.PASS, n, P.DOT, dst=Dst.ACT),))


def argmax(n: Count, *, base: Count = 0, last: bool = True) -> VpuProgram:
    return VpuProgram((Maximum(MaxMode.ARGMAX, n, base=base, last=last),))
