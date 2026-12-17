"""One token of the paired GDN mixer, from the first norm's QACT to the Wo DOT.

The caller owns the residual and both surrounding norms. Token i + 1 takes
token i's returned state. Within a tile the raw history inlet is CONV instead
of META, and the LA pair consumes the previous lane's same two frames.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from struct import Struct

from ..ir.vpu import P, Event, Instruction, VpuProgram
from ..kernels import vpu
from ..quantization import QuantSpec
from . import la
from .e6 import require_word
from .gemm import Weight
from .vpu import Fault, Quantized, execute

type Row = tuple[int, ...]
type Rows = tuple[Row, ...]
type Windows = tuple[Rows, ...]

_D = la.DIM
_HIST = 2048
_Y = _HIST + 3 * _D
_Z = _Y + 4 * _D
_CORE = _Z + 4 * _D
_CG = _CORE + 2 * _D
_BC = _CG + _D
_ROW = Struct(f"<{_D}H")
_FRAME = Struct(f"<{la.STATE_WORDS}Q")


def _check_keys(keys: int) -> None:
    if type(keys) is not int or not (1 <= keys <= 16 and (keys == 1 or keys % 2 == 0)):
        raise ValueError("GDN requires one pair or complete groups of four V heads, at most 32")


def _paired[T](heads: Sequence[T], dummy: T) -> tuple[T, ...]:
    return tuple(value for head in heads for value in (head, dummy))


def _e9(words: Sequence[int], n: int) -> Row:
    if len(words) != n:
        raise ValueError(f"expected {n} E6M9 words")
    return tuple(require_word(x, 9) for x in words)


def _windows(rows: Windows, heads: int, depth: int) -> Windows:
    if len(rows) != heads or any(len(h) != depth for h in rows):
        raise ValueError(f"expected {heads} head windows of {depth} rows")
    return tuple(tuple(_e9(row, _D) for row in h) for h in rows)


@dataclass(frozen=True, slots=True)
class GdnWeights:
    """Physical head order. All convolution kernels are newest tap first.

    The packed rate is -exp(A_log)/ln(2), already E6M9. The per-head norm
    gamma is shared by all V heads. A and B are H x V in head order. For
    a logical 1:1 layer the physical matrix includes a zero peer per head.
    """
    q: tuple[Weight, ...]
    k: tuple[Weight, ...]
    v: tuple[Weight, ...]
    z: tuple[Weight, ...]
    b: Weight
    a: Weight
    o: Weight
    q_conv: Windows
    k_conv: Windows
    v_conv: Windows
    norm: Row
    dt_bias: Row
    rate: Row

    @classmethod
    def from_logical(
        cls, q: tuple[Weight, ...], k: tuple[Weight, ...], v: tuple[Weight, ...],
        z: tuple[Weight, ...], b: Weight, a: Weight, o: Weight, q_conv: Windows,
        k_conv: Windows, v_conv: Windows, norm: Row, dt_bias: Row, rate: Row,
    ) -> GdnWeights:
        """Expand 1:1 checkpoints into pairs. Each real head keeps two whole K64 groups."""
        n = len(q)
        _check_keys(n)
        if len(v) == 2 * n:
            return cls(q, k, v, z, b, a, o, q_conv, k_conv, v_conv, norm, dt_bias, rate)
        if len(v) != n or b.n != n or a.n != n or o.k != n * _D:
            raise ValueError("GDN expects matching logical 1:1 or paired 1:2 heads")

        def zeros(width: int) -> Weight:
            row = (0,) * width
            return Weight((row,) * b.k, (row,) * (b.k // 64))

        empty_head, empty_scalar = zeros(_D), zeros(1)

        def scalars(matrix: Weight) -> Weight:
            return Weight.concat(_paired(tuple(matrix.columns(i, i + 1) for i in range(n)), empty_scalar))

        return cls(
            q, k, _paired(v, empty_head), _paired(z, empty_head), scalars(b), scalars(a),
            o.pad_input_groups(_D), q_conv, k_conv, _paired(v_conv, ((0,) * _D,) * 4),
            norm, _paired(dt_bias, 0), _paired(rate, 0),
        )

    @property
    def hidden(self) -> int:
        return self.b.k

    @property
    def keys(self) -> int:
        return len(self.q)

    @property
    def values(self) -> int:
        return len(self.v)

    def __post_init__(self) -> None:
        _check_keys(self.keys)
        if self.values != 2 * self.keys or len(self.k) != self.keys or len(self.z) != self.values:
            raise ValueError("GDN needs one Q and K per pair of V and Z projections")
        if any(w.k != self.hidden or w.n != _D for w in (*self.q, *self.k, *self.v, *self.z)):
            raise ValueError("each GDN head projection must be hidden x 128")
        if self.a.k != self.hidden or self.a.n != self.values or self.b.n != self.values:
            raise ValueError("GDN a and b must both be hidden x V")
        if self.o.k != self.values * _D or self.o.n != self.hidden:
            raise ValueError("GDN Wo must be (V * 128) x hidden")
        object.__setattr__(self, "q_conv", _windows(self.q_conv, self.keys, 4))
        object.__setattr__(self, "k_conv", _windows(self.k_conv, self.keys, 4))
        object.__setattr__(self, "v_conv", _windows(self.v_conv, self.values, 4))
        object.__setattr__(self, "norm", _e9(self.norm, _D))
        object.__setattr__(self, "dt_bias", _e9(self.dt_bias, self.values))
        object.__setattr__(self, "rate", _e9(self.rate, self.values))
        if any(0x200 <= w < 0x8000 for w in self.rate):
            raise ValueError("GDN rate must include the negative base conversion")


@dataclass(frozen=True, slots=True)
class GdnState:
    """Per-head windows of three raw E6M9 projections and BFP16 states."""
    q: Windows
    k: Windows
    v: Windows
    heads: tuple[la.HeadState, ...]

    def __post_init__(self) -> None:
        keys = len(self.q)
        _check_keys(keys)
        if len(self.heads) != 2 * keys:
            raise ValueError("GDN requires one LA state per V head")
        object.__setattr__(self, "q", _windows(self.q, keys, 3))
        object.__setattr__(self, "k", _windows(self.k, keys, 3))
        object.__setattr__(self, "v", _windows(self.v, 2 * keys, 3))

    @classmethod
    def zero(cls, keys: int) -> GdnState:
        _check_keys(keys)
        windows = (((0,) * _D,) * 3,) * keys
        return cls(windows, windows, windows * 2, (la.HeadState.zero(),) * (2 * keys))

    @classmethod
    def from_logical(
        cls, q: Windows, k: Windows, v: Windows, heads: tuple[la.HeadState, ...],
    ) -> GdnState:
        """Match a warm 1:1 history to the same even slots as its real projections."""
        if len(v) == len(q):
            v = _paired(v, ((0,) * _D,) * 3)
            heads = _paired(heads, la.HeadState.zero())
        return cls(q, k, v, heads)

    def hist_bytes(self) -> bytes:
        """DDR order Q, K, V. Each history has latest, previous, oldest."""
        return b"".join(_ROW.pack(*row) for head in (*self.q, *self.k, *self.v) for row in head)

    def state_bytes(self) -> bytes:
        return b"".join(_FRAME.pack(*head.words()) for head in self.heads)

    @classmethod
    def from_bytes(cls, history: bytes, state: bytes) -> GdnState:
        keys, remainder = divmod(len(state), 2 * _FRAME.size)
        if remainder or len(history) != 4 * keys * 3 * _ROW.size:
            raise ValueError("incomplete or mismatched GDN history and StateBuf frames")
        _check_keys(keys)
        rows = tuple(_ROW.iter_unpack(history))
        windows = tuple(rows[i:i + 3] for i in range(0, len(rows), 3))
        heads = tuple(la.HeadState.from_words(words) for words in _FRAME.iter_unpack(state))
        return cls(windows[:keys], windows[keys:2 * keys], windows[2 * keys:], heads)


@dataclass(frozen=True, slots=True)
class GdnPair:
    """One ordered 516-word LA admission and its two core responses."""
    packet: Row
    cores: tuple[la.HeadResult, la.HeadResult]
    post: tuple[Quantized, Quantized]


@dataclass(frozen=True, slots=True)
class GdnResult:
    output: Row
    state: GdnState
    heads: Quantized
    pairs: tuple[GdnPair, ...]
    faults: Fault


def _history(data: Row, index: int) -> Rows:
    i = 3 * _D * index
    return tuple(data[j:j + _D] for j in range(i, i + 3 * _D, _D))


def run_gdn(
    x: Quantized, weights: GdnWeights, state: GdnState, *, lane: int = 0, lane_last: int = 0,
) -> GdnResult:
    """Run one physical lane, consuming each projection directly from its DOT."""
    if not 0 <= lane <= lane_last < 4:
        raise ValueError("inactive GDN lane")
    if x.rule != QuantSpec().activation or len(x.codes) != weights.hidden:
        raise ValueError("GDN input must be one hidden I14 STEP row")
    if len(state.q) != weights.keys:
        raise ValueError("GDN state and weight head counts differ")

    n = weights.values
    beta = execute(vpu.beta(n, out=_BC, interleaved=True), dot=weights.b.dot(x))
    faults = beta.faults
    q_hist: list[Rows] = []
    k_hist: list[Rows] = []
    v_hist: list[Rows] = []
    pairs: list[GdnPair] = []
    batch = min(4, n)
    decay: Row = ()
    for hk in range(weights.keys):
        first = 2 * hk
        z = _Z + (hk % 2) * 2 * _D
        if first % batch == 0:
            end = first + batch
            offset = _BC + 2 * first + 1
            alpha = execute(
                vpu.log2_decay(batch, scratch=_BC + 2 * n, out=offset, interleaved=True),
                dot=weights.a.columns(first, end).dot(x),
                meta=weights.dt_bias[first:end] + weights.rate[first:end],
            )
            decay = alpha.read(offset, batch, stride=2)
            faults |= alpha.faults

        # A single VRF snapshot connects each convolution to its consumer.
        # Projection order is Q, K, V0, Z0, V1. LA reads K before Q.
        steps: list[Instruction] = []
        dot: list[int] = []
        meta: list[int] = []
        ring: list[int] = []

        def conv(column: Weight, taps: Rows, history: Rows, address: int) -> None:
            steps.extend(vpu.conv4(_D, hist=_HIST, y=address, lane_last=lane_last).instructions)
            dot.extend(column.dot(x))
            for row in history:
                (ring if lane else meta).extend(row)
            for row in taps:
                meta.extend(row)

        conv(weights.q[hk], weights.q_conv[hk], state.q[hk], _Y)
        conv(weights.k[hk], weights.k_conv[hk], state.k[hk], _Y + _D)
        for j in range(2):
            h = first + j
            y = _Y + (2 + j) * _D
            conv(weights.v[h], weights.v_conv[h], state.v[h], y)
            steps.extend(vpu.silu(_D, source=y, out=y).instructions)
            if j == 0:
                dot.extend(weights.z[h].dot(x))
                steps.extend(vpu.silu(_D, p=P.DOT, out=z).instructions)
        for query, address in ((False, _Y + _D), (True, _Y)):
            steps.extend(vpu.silu_l2(_D, query=query, source=address, scratch=address).instructions)
        projected = execute(VpuProgram(tuple(steps)), dot=dot, meta=meta, conv=ring, lane=lane)
        faults |= projected.faults
        q_hist.append(_history(projected.conv, 0))
        k_hist.append(_history(projected.conv, 1))
        v_hist.extend((_history(projected.conv, 2), _history(projected.conv, 3)))

        def inputs(j: int) -> la.HeadInputs:
            h = first + j
            return la.HeadInputs(projected.read(_Y + (2 + j) * _D, _D),
                                 beta.read(_BC + 2 * h, 1)[0], decay[h % batch])

        key, scaled_q = (t.quantized for t in projected.trace if t.quantized is not None)
        packet = la.pair_packet(key, scaled_q, inputs(0), inputs(1))
        cores = la.pair_step((state.heads[first], state.heads[first + 1]), packet)
        # Z1 arrives while the two state frames are being processed.
        steps = list(vpu.silu(_D, p=P.DOT, out=z + _D).instructions)
        for j, event in enumerate((Event.LA_CORE0_DONE, Event.LA_CORE1_DONE)):
            steps.extend(vpu.gdn_post(
                _D, core=_CORE + j * _D, silu_z=z + j * _D, scratch=_CG, out=_CG, done=event,
            ).instructions)
        final = execute(
            VpuProgram(tuple(steps)), dot=weights.z[first + 1].dot(x), meta=weights.norm * 2,
            vrf={z: projected.read(z, _D), _CORE: cores[0].output + cores[1].output},
        )
        faults |= final.faults
        post0, post1 = (t.quantized for t in final.trace if t.quantized is not None)
        pairs.append(GdnPair(packet, cores, (post0, post1)))

    heads = Quantized.join(tuple(q for pair in pairs for q in pair.post))
    updated = GdnState(tuple(q_hist), tuple(k_hist), tuple(v_hist),
                       tuple(core.state for pair in pairs for core in pair.cores))
    return GdnResult(weights.o.dot(heads), updated, heads, tuple(pairs), faults)
