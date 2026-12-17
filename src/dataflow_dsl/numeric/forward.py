"""Follow the checked RV32 schedule on raw model inputs, including request state.

The interpreter evaluates the original IR expressions and dispatches at actual
kernel boundaries. A tile's DOT rows never leave the numeric implementation.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..backend.errors import LoweringError
from ..compiler.contracts import audit
from ..compiler.control import parameters
from ..compiler.schedule import Branch, Entry, Kernel, Node, Output as Output, Repeat, Schedule, Step, kernels
from ..compiler.target import Geometry
from ..ir.expr import Expr, evaluate
from ..ir.vpu import Instruction, VpuProgram
from ..kernels import ExpertPlan, vpu
from ..kernels.expert import ExpertTiling
from .attention import AttentionResult, AttentionWeights, KVCache, run_attention_tile
from .e6 import sign_extend18
from .ffn import ExpertWeights, MlpResult, MoeResult, MoeWeights, Route, drain, publish, run_expert
from .gdn import GdnResult, GdnState, GdnWeights, run_gdn
from .gemm import Weight
from .long_row import SegmentedNorm, segmented_norm
from .vpu import Execution, Fault, Quantized, execute

type Row = tuple[int, ...]
type Rows = tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class LayerWeights:
    """N1/N2 gammas include any one-plus adjustment, already rounded to E6M9."""
    norm_in: Row
    mixer: AttentionWeights | GdnWeights
    norm_out: Row
    ffn: ExpertWeights | MoeWeights


@dataclass(frozen=True, slots=True)
class RotaryTable:
    """A physical table may have a different address and stride for each lane count."""
    positions: int
    tile: Callable[[int, int], Rows]

    def __len__(self) -> int:
        return self.positions


@dataclass(frozen=True, slots=True)
class ModelWeights:
    """Physical inputs indexed in model order. Sequences may load rows on demand."""
    embedding: Sequence[Row]
    rope: Sequence[Row] | RotaryTable
    layers: Sequence[LayerWeights]
    final_norm: Row
    lm_head: Sequence[Weight]


@dataclass(frozen=True, slots=True)
class State:
    """History at a request boundary. The compact indices are the DSL's KV/LA indices."""
    past: int
    attention: tuple[KVCache, ...]
    recurrent: tuple[GdnState, ...]

    @classmethod
    def empty(cls, g: Geometry) -> State:
        full = g.layers // g.period
        return cls(0, tuple(KVCache.empty(g.kv) for _ in range(full)),
                   tuple(GdnState.zero(g.keys) for _ in range(g.layers - full)))

    def check(self, g: Geometry) -> None:
        full = g.layers // g.period
        if type(self.past) is not int or self.past < 0:
            raise ValueError("invalid history length")
        if len(self.attention) != full or len(self.recurrent) != g.layers - full:
            raise ValueError("history layer count differs from the schedule")
        if any(len(k) != self.past or len(k.keys) != g.kv for k in self.attention):
            raise ValueError("KV head count or committed length differs from history")
        if any(len(s.q) != g.keys for s in self.recurrent):
            raise ValueError("LA head count differs from history")


@dataclass(frozen=True, slots=True)
class Observation:
    """A scheduled invocation, including source IDs and absolute token position."""
    kernel: Kernel
    layer: int
    position: int
    result: Execution | SegmentedNorm | MlpResult | Route | MoeResult | AttentionResult | GdnResult


type Observer = Callable[[Observation], None]


@dataclass(frozen=True, slots=True)
class ForwardResult:
    state: State
    predictions: tuple[int, ...]
    logits: Rows                # raw E6M9, in vocabulary order
    hidden: Rows                # E6M11 rows selected for the LM head
    pool: Rows                  # last prefill MoE partials, raw E6M9
    faults: Fault


class Decoder:
    """Bind once and reuse for several requests. State is explicit and forkable."""

    def __init__(self, plan: Schedule, weights: ModelWeights) -> None:
        g = plan.geometry.physical
        # Dense rows fit a virtual scratch image. Only the deployment's
        # residency limits may be relaxed, never an operator or ABI check.
        if plan.unsupported and not plan.segmented_reference:
            raise LoweringError("; ".join(plan.unsupported))
        audit(plan)
        if len(weights.layers) != g.layers or len(weights.embedding) != g.vocab:
            raise ValueError("layer or vocabulary count differs from the DSL")
        if len(weights.final_norm) != g.hidden:
            raise ValueError("invalid final gamma width")
        chunk = plan.target.lm_chunk
        if len(weights.lm_head) != (g.vocab + chunk - 1) // chunk:
            raise ValueError("LM chunks disagree with target.lm_chunk")
        self.plan = plan
        self.weights = weights

    def run(
        self, tokens: Sequence[int], *, state: State | None = None, output: Output = Output.LAST,
        observe: Observer | None = None,
    ) -> ForwardResult:
        g, target = self.plan.geometry.physical, self.plan.target
        if not isinstance(output, Output):
            raise TypeError("use Output.CACHE, LAST or ALL")
        if not 1 <= len(tokens) <= target.request or (output == Output.ALL and len(tokens) > 4):
            raise ValueError("request length outside the firmware ABI")
        if any(type(t) is not int or not 0 <= t < g.vocab for t in tokens):
            raise ValueError("token ID outside vocabulary")
        history = State.empty(g) if state is None else state
        history.check(g)
        end = history.past + len(tokens)
        if end > target.context or end > len(self.weights.rope):
            raise ValueError("request exceeds the context or RoPE table")
        return _Request(self, tuple(tokens), history, output, observe).run()


class _Request:
    """Request-local storage. A failed call cannot update the input snapshot."""
    def __init__(
        self, decoder: Decoder, tokens: Row, state: State, output: Output, observe: Observer | None,
    ) -> None:
        self.plan = decoder.plan
        self.g = self.plan.geometry.physical
        self.weights = decoder.weights
        self.tokens, self.past, self.output = tokens, state.past, output
        self.observe = observe
        self.kv = list(state.attention)
        self.la = list(state.recurrent)
        self.prefill = len(tokens) != 1 or output == Output.CACHE
        self.entry: Entry = self.plan.prefill if self.prefill else self.plan.decode
        roles = parameters(self.entry, self.prefill)
        values = dict(token=tokens[0], past=self.past, count=len(tokens))
        self.env = {p.id: values[role] for role, p in roles.items()}
        self.first, self.rows = 0, 1
        self.layer = 0
        self.h: Rows = ()
        self.x: tuple[Quantized, ...] = ()
        self.pool: Rows = ()
        self.routes: list[Route] = []
        self.faults = Fault.NONE
        self.predictions: list[int] = []
        self.logits: list[Row] = []
        self.hidden: Rows = ()
        self._live: tuple[int, LayerWeights] | None = None

    def index(self, expr: Expr) -> int:
        result = evaluate(expr, self.env)
        if type(result) is not int:
            raise ValueError("expected a concrete index")
        return result

    def record(
        self, kernel: Kernel, slot: int,
        result: Execution | SegmentedNorm | MlpResult | Route | MoeResult | AttentionResult | GdnResult,
    ) -> None:
        self.faults |= result.faults
        if self.observe is not None:
            self.observe(Observation(kernel, self.layer, self.past + slot, result))

    def current(self) -> LayerWeights:
        if self._live is None or self._live[0] != self.layer:
            w = self.weights.layers[self.layer]
            g = self.g
            if len(w.norm_in) != g.hidden or len(w.norm_out) != g.hidden or w.mixer.hidden != g.hidden:
                raise ValueError(f"layer {self.layer} hidden width mismatch")
            if isinstance(w.mixer, AttentionWeights):
                a = w.mixer
                if (a.queries, a.kv, a.head, a.gated) != (g.queries, g.kv, g.head, g.attn_gate):
                    raise ValueError("attention geometry differs from the DSL")
            elif (w.mixer.keys, w.mixer.values) != (g.keys, g.values):
                raise ValueError("LA geometry differs from physical head layout")
            if isinstance(w.ffn, MoeWeights):
                if len(w.ffn.experts) != g.experts or bool(w.ffn.shared) != bool(g.shared):
                    raise ValueError("MoE layout differs from the DSL")
            elif g.experts:
                raise ValueError("expected MoE weights")
            self._live = (self.layer, w)
        return self._live[1]

    def walk(self, nodes: tuple[Node, ...]) -> None:
        for node in nodes:
            if isinstance(node, Branch):
                take = evaluate(node.condition, self.env)
                if node.cache_exit and self.output != Output.CACHE:
                    take = take and not self.g.experts and self.first + self.rows < len(self.tokens)
                self.walk(node.yes if take else node.no)
            elif isinstance(node, Repeat):
                lo, hi, step = map(self.index, (node.begin, node.end, node.step))
                for i in range(lo, hi, step):
                    self.env[node.variable.id] = i
                    if node.tokens:
                        self.first, self.rows = i - self.past, min(step, hi - i)
                    self.walk(node.body)
                self.env.pop(node.variable.id, None)
            else:
                self.kernel(node)

    def kernel(self, k: Kernel) -> None:
        args = tuple(map(self.index, k.args))
        step = k.step
        if step == Step.BEGIN_ROUTES:
            if self.routes or args != (len(self.tokens),):
                raise ValueError("overlapping routing windows or invalid window length")
        elif step in (Step.EMBED, Step.LOAD):
            if step == Step.EMBED:
                ids = self.tokens[slice(*args)] if self.prefill else args
                inputs = tuple(self.weights.embedding[t] for t in ids)
            else:
                inputs = self.pool[slice(*args)]
            if len(inputs) != self.rows or any(len(row) != self.g.hidden for row in inputs):
                raise ValueError("missing activation row")
            self.h = tuple(execute(vpu.reload(self.g.hidden), act=tuple(map(sign_extend18, row)))
                           .read(0, self.g.hidden) for row in inputs)
        elif step in (Step.ATTENTION, Step.APPEND, Step.RECURRENT):
            self.mix(k, args)
        elif step in (Step.PUBLISH, Step.DRAIN, Step.DECODE_EXPERTS, Step.DENSE):
            self.ffn(k, args[0])
        elif step == Step.HEAD:
            self.head(k)
        else:
            raise LoweringError(f"unbound numerical kernel {step.name}", k.loc)

    def norm(self, row: Row, gamma: Row) -> Execution | SegmentedNorm:
        if len(row) > 2048:
            return segmented_norm(row, gamma)
        return execute(vpu.rmsnorm(len(row), scratch=2048), vrf={0: row}, meta=gamma)

    def mix(self, k: Kernel, args: Row) -> None:
        idx = args[0]
        self.layer = (self.g.recurrent_layer(idx) if k.step == Step.RECURRENT
                      else (idx + 1) * self.g.period - 1)
        layer = self.current()
        h = self.g.hidden
        normalized = []
        for lane, row in enumerate(self.h):
            norm = self.norm(row, layer.norm_in)
            self.record(k, self.first + lane, norm)
            normalized.append(norm.quantized)
        projected: list[Row] = []
        if k.step == Step.RECURRENT:
            if not isinstance(layer.mixer, GdnWeights):
                raise ValueError("expected recurrent mixer weights")
            for lane, x in enumerate(normalized):
                core = run_gdn(x, layer.mixer, self.la[idx], lane=lane, lane_last=self.rows - 1)
                self.record(k, self.first + lane, core)
                self.la[idx] = core.state
                projected.append(core.output)
        else:
            if not isinstance(layer.mixer, AttentionWeights):
                raise ValueError("expected attention weights")
            begin, end = args[1:]
            if len(self.kv[idx]) != begin or end != begin + len(normalized):
                raise ValueError("KV append position differs from committed history")
            rope = self.weights.rope
            rotations = (rope.tile(begin, end - begin) if isinstance(rope, RotaryTable)
                         else tuple(rope[i] for i in range(begin, end)))
            if any(len(r) != self.g.rotation for r in rotations):
                raise ValueError("RoPE prefix differs from the DSL")
            attention = run_attention_tile(normalized, layer.mixer, self.kv[idx], rotations,
                                           append_only=k.step == Step.APPEND)
            for lane, result in enumerate(attention):
                self.record(k, self.first + lane, result)
                if result.output is not None:
                    projected.append(result.output)
            self.kv[idx] = attention[-1].cache
            if k.step == Step.APPEND:
                self.h, self.x = (), ()
                return
        residuals = []
        activations = []
        for lane, (prev, column) in enumerate(zip(self.h, projected, strict=True)):
            if h > 2048:
                add = execute(vpu.residual(h), dot=column, vrf={0: prev})
                self.record(k, self.first + lane, add)
                hidden = add.read(0, h)
                post: Execution | SegmentedNorm = self.norm(hidden, layer.norm_out)
            else:
                post = execute(vpu.residual_norm(h), dot=column, vrf={0: prev}, meta=layer.norm_out)
                hidden = post.read(0, h)
            self.record(k, self.first + lane, post)
            residuals.append(hidden)
            activations.append(post.quantized)
        self.h, self.x = tuple(residuals), tuple(activations)

    def expert(self, k: Kernel, *, routed: bool = False) -> ExpertPlan:
        return self.plan.expert_plan(self.entry.expert(k, routed=routed))

    def ffn(self, k: Kernel, layer: int) -> None:
        if self.layer != layer:
            raise ValueError("FFN and mixer layer differ")
        weights = self.current().ffn
        if k.step == Step.DENSE:
            if not isinstance(weights, ExpertWeights):
                raise ValueError("expected dense weights")
            plan: ExpertTiling
            if self.plan.segmented_reference:
                plan = ExpertTiling(self.entry.expert(k), self.plan.target.quant.activation, self.g.ug_tile, 0)
            else:
                plan = self.expert(k)
            residuals = []
            for lane, (x, h) in enumerate(zip(self.x, self.h, strict=True)):
                mlp = run_expert(plan, x, weights)
                self.record(k, self.first + lane, mlp)
                add = execute(vpu.residual(self.g.hidden), dot=mlp.output, vrf={0: h})
                self.record(k, self.first + lane, add)
                residuals.append(add.read(0, self.g.hidden))
            self.h = tuple(residuals)
        else:
            if not isinstance(weights, MoeWeights):
                raise ValueError("expected MoE weights")
            if k.step in (Step.PUBLISH, Step.DECODE_EXPERTS):
                if self.first != len(self.routes):
                    raise ValueError("route publication out of order")
                shared = self.expert(k) if self.g.shared else None
                for lane, (x, h) in enumerate(zip(self.x, self.h, strict=True)):
                    route = publish(x, h, weights, shared, prefill=self.prefill)
                    self.record(k, self.first + lane, route)
                    self.routes.append(route)
            if k.step in (Step.DRAIN, Step.DECODE_EXPERTS):
                if len(self.routes) != len(self.tokens):
                    raise ValueError("incomplete route window")
                routed = drain(self.routes, weights, self.expert(k, routed=True), prefill=self.prefill)
                self.record(k, 0, routed)
                self.h, self.pool = routed.output, routed.pool
                self.routes.clear()
        self.x = ()

    def head(self, k: Kernel) -> None:
        if self.output == Output.CACHE:
            return
        self.hidden = self.h if self.output == Output.ALL else self.h[-1:]
        if len(self.hidden) != (len(self.tokens) if self.output == Output.ALL else 1):
            raise ValueError("missing LM input")
        for i, row in enumerate(self.hidden, len(self.tokens) - len(self.hidden)):
            norm = self.norm(row, self.weights.final_norm)
            self.record(k, i, norm)
            words: list[int] = []
            ops: list[Instruction] = []
            for j, w in enumerate(self.weights.lm_head):
                base = j * self.plan.target.lm_chunk
                n = min(self.plan.target.lm_chunk, self.g.vocab - base)
                if (w.k, w.n) != (self.g.hidden, n):
                    raise ValueError("LM weight shape differs from target chunk")
                words.extend(w.dot(norm.quantized))
                ops.extend(vpu.argmax(n, base=base, last=base + n == self.g.vocab).instructions)
            maximum = execute(VpuProgram(tuple(ops)), dot=words)
            self.record(k, i, maximum)
            if maximum.argmax is None:
                raise ValueError("LM head did not finish")
            self.predictions.append(maximum.argmax)
            self.logits.append(tuple(words))

    def run(self) -> ForwardResult:
        self.walk(self.entry.body)
        if self.prefill:
            # The host requests the LM epilogue after the final prefill tile.
            self.head(next(k for k in kernels(self.plan.decode.body) if k.step == Step.HEAD))
        state = State(self.past + len(self.tokens), tuple(self.kv), tuple(self.la))
        state.check(self.g)
        if self.routes:
            raise ValueError("unconsumed route window")
        return ForwardResult(state, tuple(self.predictions), tuple(self.logits), self.hidden, self.pool, self.faults)
