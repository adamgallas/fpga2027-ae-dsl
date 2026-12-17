"""One lane at instruction boundaries. Input rows are in *port* formats.

Sticky VRF configuration is sampled at each instruction. Reads take a snapshot
of the previous version before in-place updates. The surrounding scheduler owns
inter-instruction hazards, barrier timing, DMA and the ring. The caller can
supply ACC term spacing per instruction when its feedback depends on timing.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from ...ir.expr import evaluate
from ...ir.vpu import (
    C, P, Q, R1, RW, Barrier, Count, Dst, Instruction, MAX_TOPK, Mask, Maximum, MaxMode, Quant,
    QuantDst, Vec, VpuProgram,
)
from ...quantization import DynamicInt
from ..e6 import narrow, require_word, sign_extend18, widen
from .maximum import ArgMax, topk
from .quant import Quantized, dynamic_quant, fixed_quant
from .templates import Fault, Row, VecResult, vec


@dataclass(frozen=True, slots=True)
class RowKernels:
    """Optional CmdExec arithmetic. State and queues stay in the lane executor."""

    vec: Callable[[Vec, Row | None, Row | None, Row | None], VecResult] | None = None
    quant: Callable[[Quant, Row, Row, int], Quantized] | None = None
    maximum: Callable[[Row, int], tuple[tuple[int, int], ...]] | None = None


@dataclass(frozen=True, slots=True)
class Trace:
    pc: int
    instruction: Instruction
    vector: VecResult | None = None
    quantized: Quantized | None = None
    selected: tuple[tuple[int, int], ...] = ()
    scalar_after: int | None = None


@dataclass(frozen=True, slots=True)
class Execution:
    trace: tuple[Trace, ...]
    vrf: Mapping[int, int]
    scalar: int | None
    act: Row
    scales: Row
    la: Row
    conv: Row
    routes: tuple[tuple[int, int], ...]
    argmax: int | None
    faults: Fault

    def read(self, base: int, n: int, *, stride: int = 1) -> Row:
        return _read(self.vrf, base, n, stride)

    @property
    def quantized(self) -> Quantized:
        """The single QUANT task. Use trace for programs with multiple tasks."""
        tasks = [t.quantized for t in self.trace if t.quantized is not None]
        if len(tasks) != 1:
            raise ValueError(f"expected one QUANT task, got {len(tasks)}")
        return tasks[0]


def _read(vrf: Mapping[int, int], base: int, n: int, stride: int) -> Row:
    if n <= 0 or stride not in (1, 2) or base < 0 or base + (n - 1) * stride >= 4096:
        raise ValueError("read outside VRF")
    try:
        return tuple(vrf[base + i * stride] for i in range(n))
    except KeyError as exc:
        raise ValueError(f"unwritten VRF address {exc.args[0]}") from None


def _write(vrf: dict[int, int], base: int, words: Sequence[int], stride: int = 1) -> None:
    if not 0 <= base <= base + (len(words) - 1) * stride < 4096:
        raise ValueError("write outside VRF")
    for i, word in enumerate(words):
        vrf[base + i * stride] = require_word(word)


class _Stream:
    def __init__(self, words: Sequence[int], name: str) -> None:
        self.words = deque(words)
        self.name = name

    def take(self, n: int, *, e9: bool = False) -> Row:
        if n > len(self.words):
            raise ValueError(f"{self.name}: need {n} words, have {len(self.words)}")
        if e9:
            return tuple(widen(self.words.popleft()) for _ in range(n))
        return tuple(require_word(self.words.popleft()) for _ in range(n))


@dataclass(slots=True)
class LaneState:
    """Register and queue contents that survive separately issued VPU instructions.

    Port frames belong to the caller, which must present exactly the frames
    consumed by each call. The VRF mapping in the returned Execution is live
    when using this interface. An exception invalidates the in-flight state.
    """

    vrf: dict[int, int] = field(default_factory=dict)
    scalar: int | None = None
    ids: deque[int] = field(default_factory=deque)
    maxima: deque[tuple[int, int]] = field(default_factory=deque)
    argmax: ArgMax = field(default_factory=ArgMax)


def execute(
    program: VpuProgram, *, dot: Sequence[int] = (), meta: Sequence[int] = (),
    act: Sequence[int] = (), moe: Sequence[int] = (), fa: Sequence[int] = (),
    conv: Sequence[int] = (), lane: int = 0, scalar: int | None = None,
    vrf: Mapping[int, Sequence[int]] | None = None,
    bindings: Mapping[str, int] | None = None,
    bubbles: Mapping[int, Sequence[int]] | None = None,
    state: LaneState | None = None, extensions: bool = False,
    _kernels: RowKernels = RowKernels(),
) -> Execution:
    """Run a complete fragment. DOT, META, CONV and MOE carry E6M9.

    FA, scalar and VRF carry 18-bit words. ACT carries physical 18-bit slots.
    Output routes are (expert ID, E6M9 score) at the MoE mapping boundary.
    Keys of bubbles are instruction indices including configuration writes.
    """
    if state is not None:
        if vrf is not None or scalar is not None:
            raise ValueError("initialize VRF and scalar on the persistent lane instead")
        scalar = state.scalar
    context = state if state is not None else LaneState()
    regs = context.vrf
    for base, row in (vrf or {}).items():
        _write(regs, base, row)
    dot_in, meta_in = _Stream(dot, "DOT"), _Stream(meta, "META")
    act_in, moe_in = _Stream(act, "ACT"), _Stream(moe, "MOE")
    fa_in, conv_in = _Stream(fa, "FA"), _Stream(conv, "CONV")
    if scalar is not None:
        require_word(scalar)
    if type(lane) is not int or not 0 <= lane < 4:
        raise ValueError("lane must be in [0, 3]")
    gaps = dict(bubbles or {})
    env = {**(bindings or {}), "$lane": lane}
    r0 = r1 = w0 = 0
    rs = qs = ws = 1
    active = True
    trace: list[Trace] = []
    act_out: list[int] = []
    scales: list[int] = []
    la_out: list[int] = []
    forwarded: list[int] = []
    routes: list[tuple[int, int]] = []
    ids = context.ids
    maxima = context.maxima
    argmax = context.argmax
    winner = None
    faults = Fault.NONE

    def index(value: Count) -> int:
        result = value if isinstance(value, int) else evaluate(value, env)
        if type(result) is not int:
            raise ValueError("lane control expression must resolve to an integer")
        return result

    def read_p(src: P, n: int, act_row: Row | None = None) -> Row:
        if src == P.DOT:
            return dot_in.take(n, e9=True)
        if src == P.ACT:
            return act_in.take(n) if act_row is None else act_row
        if src == P.CONV and lane:
            return conv_in.take(n, e9=True)
        return _read(regs, r0, n, rs)

    def factor() -> int:
        if scalar is None:
            raise ValueError("read of empty scalar register")
        return scalar

    for pc, ins in enumerate(program.instructions):
        result = None
        task = None
        selected: tuple[tuple[int, int], ...] = ()
        if isinstance(ins, Mask):
            ins = replace(ins, lane_last=index(ins.lane_last))
            active = lane <= index(ins.lane_last)
        elif isinstance(ins, RW):
            r0, w0 = index(ins.r0), index(ins.w0)
            ins = replace(ins, r0=r0, w0=w0)
            rs, ws = 1 + ins.read_stride2, 1 + ins.write_stride2
        elif isinstance(ins, R1):
            r1 = index(ins.r1)
            ins = replace(ins, r1=r1)
            qs = 1 + ins.stride2
        elif not active:
            continue
        elif isinstance(ins, Vec):
            n = index(ins.n)
            ins = replace(ins, n=n)
            t = ins.template
            # P and Q share a single ACT read, including the E9 conversion.
            shared = None
            if (t.needs_p and ins.p == P.ACT) or (t.needs_q and ins.q in (Q.ACT, Q.ACT_E9)):
                shared = act_in.take(n)
                if ins.q == Q.ACT_E9 or ins.dst == Dst.ACT_E9:
                    shared = tuple(widen(x & 0xffff) for x in shared)
            p = read_p(ins.p, n, shared) if t.needs_p else None
            q = None
            if t.needs_q:
                if ins.q == Q.VRF:
                    q = _read(regs, r1, n, qs)
                elif ins.q == Q.FA:
                    q = fa_in.take(n)
                else:
                    q = shared
            c = None
            if t.needs_c and not ins.signed_sum:
                if ins.c == C.SCALAR:
                    c = (factor(),) * n
                else:
                    c = (meta_in if ins.c == C.META else moe_in).take(n, e9=True)
            if ins.gelu or ins.signed_sum:
                if not extensions or p is None:
                    raise ValueError("reserved VEC selector without the target VPU extension")
                from ..vision import extension
                result = extension(ins, p, gaps.pop(pc, None))
            elif _kernels.vec is not None and pc not in gaps:
                result = _kernels.vec(ins, p, q, c)
            else:
                result = vec(t, p, q=q, c=c, mode=ins.mode, amax=ins.amax,
                             bubbles=gaps.pop(pc, None))
            faults |= result.faults
            if ins.release:
                factor()
                scalar = None
            produced = result.factor
            if ins.dst == Dst.SCALAR:
                if produced is not None:
                    raise ValueError("two scalar writers in a single instruction")
                produced = result.data[0]
            if produced is not None:
                if scalar is not None:
                    raise ValueError("scalar would overwrite a live value")
                scalar = produced
            if ins.dst in (Dst.VRF, Dst.VRF_ACT, Dst.VRF_CONV):
                _write(regs, w0, result.data, ws)
            if ins.dst in (Dst.ACT, Dst.VRF_ACT):
                act_out.extend(result.data)
            elif ins.dst == Dst.ACT_E9:
                act_out.extend(sign_extend18(narrow(x)) for x in result.data)
            elif ins.dst == Dst.MOE:
                if len(ids) != len(result.data):
                    raise ValueError("MoE score count differs from TOPK")
                routes.extend((ids.popleft(), narrow(x)) for x in result.data)
            elif ins.dst == Dst.VRF_CONV:
                if p is None:
                    raise ValueError("CONV forwards its original P input")
                forwarded.extend(x >> 2 for x in p)
            maxima.extend((v, min(64, len(result.data) - i * 64)) for i, v in enumerate(result.amax))
            if len(maxima) > 32:
                raise ValueError("AMAX queue capacity exceeded")
        elif isinstance(ins, Quant):
            n = index(ins.n)
            ins = replace(ins, n=n)
            data = _read(regs, r0, n, rs)
            f = factor() if ins.use_factor else 31 << 11
            peaks: list[int] = []
            if isinstance(ins.rule, DynamicInt):
                for start in range(0, n, 64):
                    if not maxima:
                        raise ValueError("QUANT has no matching AMAX")
                    peak, length = maxima.popleft()
                    if length != min(64, n - start):
                        raise ValueError("QUANT and AMAX group boundaries differ")
                    peaks.append(peak)
            if _kernels.quant is not None:
                task = _kernels.quant(ins, data, tuple(peaks), f)
            elif isinstance(ins.rule, DynamicInt):
                task = dynamic_quant(data, ins.rule, amax=peaks, factor=f)
            else:
                task = fixed_quant(data, ins.rule, factor=f)
            if ins.release:
                factor()
                scalar = None
            if ins.dst == QuantDst.VRF:
                _write(regs, w0, task.codes, ws)
            elif ins.dst == QuantDst.LA:
                la_out.extend(task.codes)
            else:
                act_out.extend(task.codes)
                scales.extend(task.scales)
        elif isinstance(ins, Maximum):
            n = index(ins.n)
            ins = replace(ins, n=n, w0=index(ins.w0), base=index(ins.base))
            data = read_p(ins.p, n)
            if ins.mode == MaxMode.TOPK:
                if scalar is not None or ids:
                    raise ValueError("TOPK would overwrite a live result")
                selected = _kernels.maximum(data, MAX_TOPK) if _kernels.maximum else topk(data)
                ids.extend(i for _, i in selected)
                scalar = selected[0][0]
                _write(regs, index(ins.w0), tuple(v for v, _ in selected))
            else:
                base = index(ins.base)
                if _kernels.maximum:
                    # Keep the cross-chunk comparison and first-wins rule
                    # in ArgMax even if the chunk is reduced in one call.
                    (value, offset), = _kernels.maximum(data, 1)
                    data, base = (value,), base + offset
                winner = argmax.push(data, base, last=ins.last)
        elif not isinstance(ins, Barrier):
            raise ValueError("unsupported lane instruction")
        trace.append(Trace(pc, ins, result, task, selected, scalar))
    for stream in (dot_in, meta_in, act_in, moe_in, fa_in, conv_in):
        if stream.words:
            raise ValueError(f"unconsumed {stream.name} words")
    if gaps:
        raise ValueError("bubble pattern did not identify a VEC instruction")
    if maxima and state is None:
        raise ValueError("unconsumed AMAX entries")
    context.scalar = scalar
    return Execution(tuple(trace), regs, scalar, tuple(act_out), tuple(scales),
                     tuple(la_out), tuple(forwarded), tuple(routes), winner, faults)
