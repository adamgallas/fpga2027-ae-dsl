"""Reject incompatible numeric and image contracts before emitting instructions."""

from __future__ import annotations

import math
from collections import defaultdict

from ..backend.errors import LoweringError
from ..ir.expr import Expr, key
from ..ir import nodes as ir
from ..ir.nodes import Block, Call, For, If, OnArrival, Operation
from ..ir.types import ResourceRole
from ..quantization import FloatFormat
from ..layout import NormConvention, RotarySpan
from .layout import check_layout
from .flash import check_flash
from .history import check_history
from .control import check_control, parameters
from .schedule import Entry, Schedule, Step, attrs_of, kernels, _ops


def _is(x: Expr, number: int | float) -> bool:
    return x.op == "const" and x.literal == number


def _audit(entry: Entry, schedule: Schedule) -> None:
    p = entry.program
    g = schedule.geometry
    quant = schedule.target.quant
    producers: dict[str, Operation] = {}
    ops: dict[str, Operation] = {}
    uses: dict[str, list[Operation]] = defaultdict(list)
    aliases: dict[str, str] = {}
    joins: dict[str, tuple[str, str]] = {}

    def visit(block: Block) -> None:
        for node in block.statements:
            if isinstance(node, Operation):
                ops[node.id] = node
                for value in node.outputs:
                    producers[value.id] = node
                for name in node.inputs:
                    uses[aliases.get(name, name)].append(node)
            elif isinstance(node, If):
                visit(node.then_body)
                visit(node.else_body)
                for merge in node.results:
                    joins[merge.value.id] = (merge.then_value, merge.else_value)
            elif isinstance(node, (Call, For, OnArrival)):
                if isinstance(node, OnArrival):
                    aliases[node.parameter.id] = aliases.get(node.source, node.source)
                visit(node.body)
                if isinstance(node, ir.RingStreamCascade):
                    forwards = [op for op in _ops(node.body) if op.kind == "ring.forward"]
                    if len(forwards) != 1 or node.result is None:
                        raise LoweringError("missing LA state forwarding", node.loc)
                    final = forwards[0].inputs[0]
                    aliases[node.result.id] = aliases.get(final, final)

    visit(p.body)
    bindings = {oid: k for k in kernels(entry.body) for oid in k.origins}
    regions = {oid: k.step for oid, k in bindings.items()}
    resources = {r.id: r for r in p.resources}
    # Shapes describe logical payloads, never physical row strides.
    for r in p.resources:
        if r.role == ResourceRole.EMBEDDING:
            if not r.shape or tuple(x.literal for x in r.shape) != (g.vocab, g.hidden):
                raise LoweringError("embedding shape differs from image", r.loc)

    def source(op: Operation, i: int = 0) -> Operation | None:
        if i >= len(op.inputs):
            raise LoweringError(f"missing operand {i} of {op.kind}", op.loc)
        name = op.inputs[i]
        return producers.get(aliases.get(name, name))

    def require(op: Operation | None, kinds: set[str], user: Operation) -> Operation:
        if op is None or op.kind not in kinds:
            raise LoweringError(f"{user.kind} requires a producer in {sorted(kinds)}", user.loc)
        return op

    # Arithmetic inside the physical leaves has a fixed data path. Reject
    # incompatible edges even if the region has the right set of opcodes.
    predecessors = {
        "vpu.topk": "gemm.dot",
        "vpu.softmax": "vpu.topk",
        "vpu.pv_update": "gemm.axpy",
        "vpu.row_div": "vpu.pv_update",
        "vpu.sigmoid": "gemm.dot",
        "vpu.softplus": "vpu.add",
        "vpu.l2norm": "vpu.silu",
        "vpu.exp": "vpu.scale",
        "vpu.bcast_mul": "gemm.dot",
        "dram.write_state": "vpu.gated_delta_step",
        "dram.write_conv_state": "gemm.dot",
    }
    for kernel in kernels(entry.body):
        if kernel.step in (Step.PUBLISH, Step.DRAIN):
            rounded = [
                o
                for i in kernel.origins
                if (o := ops[i]).kind == "vpu.quant"
                and isinstance(attrs_of(o, ir.QuantAttrs).spec, FloatFormat)
            ]
            roundings = 1 + int(kernel.step == Step.PUBLISH and bool(g.shared))
            if len(rounded) != roundings:
                raise LoweringError("missing partial sum conversion at VR/ST handoff", kernel.loc)
    for op in ops.values():
        stage = regions.get(op.id)
        if op.kind == "vpu.rope_full":
            if g.rope != RotarySpan.FULL:
                raise LoweringError("incompatible rotary layout for full-head RoPE", op.loc)
        elif op.kind == "vpu.rope_prefix":
            if not _is(attrs_of(op, ir.RopeAttrs).rotary_dim, g.rotation):
                raise LoweringError("RoPE range differs from the table", op.loc)
        elif op.kind.startswith("vpu.rope_"):
            raise LoweringError(f"unsupported rotary layout {op.kind}", op.loc)
        if op.kind in predecessors:
            require(source(op), {predecessors[op.kind]}, op)
        if stage is None and op.kind in ("vpu.add", "gemm.axpy"):
            raise LoweringError(f"unbound arithmetic {op.kind}", op.loc)
        if op.kind == "vpu.add":
            # The two mixers may join at the same residual consumer.
            value = aliases.get(op.inputs[0], op.inputs[0])
            if value in joins:
                for name in joins[value]:
                    left = require(producers.get(aliases.get(name, name)), {"gemm.dot"}, op)
            else:
                left = require(source(op), {"gemm.dot", "vpu.mul", "vpu.bcast_mul"}, op)
            if stage in (Step.APPEND, Step.ATTENTION) or (left.kind == "vpu.mul" and stage != Step.RECURRENT):
                raise LoweringError("unbound residual addition", op.loc)
        if op.kind == "moe.publish":
            require(source(op, 0), {"control.positions"}, op)
            require(source(op, 2), {"vpu.softmax"}, op)
        if op.kind == "dram.write_token" and stage == Step.HEAD:
            require(source(op), {"gemm.dot"}, op)
            out = attrs_of(op, ir.RangeAttrs)
            past = parameters(entry, False)["past"].expr
            if key(out.begin) != key(past) or key(out.end) != key(past + 1):
                raise LoweringError("unsupported output position", op.loc)
        if stage == Step.ATTENTION and op.kind == "vpu.mul":
            require(source(op), {"vpu.row_div"}, op)
            if not g.attn_gate:
                raise LoweringError("unexpected FA output multiplier", op.loc)
    role: str | None
    before: Operation | None
    cache_roles: dict[str, str] = {}
    cache_conversions = set()
    for write in ops.values():
        if write.kind != "dram.write_cache":
            continue
        producer = source(write)
        if producer and producer.kind == "buffer.pop":
            version = producer.outputs[0].version
            writer = ops.get(version.writer) if version else None
            producer = source(writer) if writer else None
        conversion = require(producer, {"vpu.quant"}, write)
        cache_conversions.add(conversion.id)
        before = require(source(conversion), {"vpu.rope_full", "vpu.rope_prefix", "gemm.dot"}, write)
        role = "value" if before.kind == "gemm.dot" else "key"
        if cache_roles.setdefault(attrs_of(write, ir.RangeAttrs).resource.resource, role) != role:
            raise LoweringError("inconsistent K/V cache roles", write.loc)
        if attrs_of(conversion, ir.QuantAttrs).spec != getattr(quant, role):
            raise LoweringError(f"cache {role} quantization is incompatible with its header", write.loc)
    for op in ops.values():
        if op.kind == "vpu.quant":
            spec = attrs_of(op, ir.QuantAttrs).spec
            before = source(op)
            if before is None or before.kind == "vpu.quant":
                raise LoweringError("unknown or repeated conversion", op.loc)
            if isinstance(spec, FloatFormat):
                if spec != quant.partial_sum or before.kind != "vpu.add":
                    raise LoweringError("unsupported partial sum conversion", op.loc)
            elif before.kind in {"vpu.rope_full", "vpu.rope_prefix"}:
                if spec != (quant.key if op.id in cache_conversions else quant.query):
                    raise LoweringError("unbound RoPE conversion", op.loc)
            elif spec != (quant.value if before.kind == "gemm.dot" else quant.activation):
                raise LoweringError("unbound activation conversion", op.loc)
        elif op.kind in ("vpu.rmsnorm", "vpu.rmsnorm_one_plus"):
            before = source(op)
            one_plus = g.norm is NormConvention.ONE_PLUS and not (before and before.kind == "vpu.gated_delta_step")
            if (op.kind == "vpu.rmsnorm_one_plus") != one_plus:
                raise LoweringError("RMSNorm gamma convention differs from packed weights", op.loc)
            if not _is(attrs_of(op, ir.RmsNormAttrs).eps, 1e-6):
                raise LoweringError("unsupported RMS epsilon", op.loc)
        elif op.kind == "vpu.l2norm":
            if not _is(attrs_of(op, ir.RmsNormAttrs).eps, 1e-6):
                raise LoweringError("unsupported LA L2 epsilon", op.loc)
        elif op.kind == "vpu.flash_seed":
            if not _is(attrs_of(op, ir.FlashSeedAttrs).value_dim, g.head):
                raise LoweringError("Flash value width differs from the image", op.loc)
        elif op.kind == "vpu.scale":
            before = source(op)
            if regions.get(op.id) == Step.RECURRENT:
                factor = 1 / math.sqrt(g.key_dim) if before and before.kind == "vpu.l2norm" else -1.0
            else:
                factor = 1 / math.sqrt(g.head)
            if not _is(attrs_of(op, ir.ScaleAttrs).scale, factor):
                raise LoweringError(f"unsupported hardware scale, expected {factor}", op.loc)
        elif op.kind == "vpu.online_softmax":
            a = attrs_of(op, ir.CausalSoftmaxAttrs)
            if (
                a.window is not None
                or not _is(a.key_offset, 0)
                or not _is(a.key_stride, 1)
                or a.shared_query != (entry is schedule.decode)
            ):
                raise LoweringError("unsupported causal mask or strided keys", op.loc)
            require(source(op), {"vpu.scale"}, op)
        elif op.kind == "vpu.topk":
            if not _is(attrs_of(op, ir.TopKAttrs).k, g.topk) or not g.experts:
                raise LoweringError("unbound router top-k", op.loc)
        elif op.kind == "moe.setup":
            setup = attrs_of(op, ir.MoeSetupAttrs)
            if (
                not _is(setup.top_k, g.topk)
                or setup.expert_count is None
                or not _is(setup.expert_count, g.experts)
            ):
                raise LoweringError("route table differs from expert layout", op.loc)
        elif op.kind == "dram.read_weight" and op.id not in regions:
            w = attrs_of(op, ir.ResourceAttrs)
            r = resources[w.resource.resource]
            if (
                entry is schedule.prefill
                or w.resource.indices
                or not r.shape
                or (tuple(x.literal for x in r.shape) != (g.vocab, g.hidden))
            ):
                raise LoweringError("unbound weight outside a physical kernel", op.loc)
            if (r.role == ResourceRole.EMBEDDING) != g.tied:
                raise LoweringError("tied LM binding differs from image", op.loc)
        elif op.kind == "vpu.silu_mul" and op.id not in regions:
            raise LoweringError("orphan SwiGLU", op.loc)
    for op in ops.values():
        if op.kind == "dram.read_cache":
            role = cache_roles.get(attrs_of(op, ir.RangeAttrs).resource.resource)
            # A cache read feeds WKV. Infer which side from actual consumption.
            enqueue = uses[op.outputs[0].id]
            if not role or not enqueue or any(user.kind != "wkv.push" for user in enqueue):
                raise LoweringError("unmatched KPACK or V payload", op.loc)
        if op.kind in ("gemm.dot", "gemm.axpy"):
            right = require(source(op, 1), {"wkv.pop"}, op)
            version = right.outputs[0].version
            writer = ops.get(version.writer) if version else None
            if writer and (read := source(writer)) and read.kind == "dram.read_cache":
                role = cache_roles.get(attrs_of(read, ir.RangeAttrs).resource.resource)
                if role != ("key" if op.kind == "gemm.dot" else "value"):
                    raise LoweringError("mismatched QK/PV cache role", op.loc)
    check_flash(entry, ops, cache_roles)
    check_history(entry, g, entry is schedule.prefill, ops)
    if set(cache_roles.values()) != {"key", "value"}:
        raise LoweringError("the cache is missing a matching K or V component")
    for e in entry.experts:
        up = attrs_of(ops[e.up.read.id], ir.ResourceAttrs).resource.indices
        down = attrs_of(ops[e.down.read.id], ir.ResourceAttrs).resource.indices
        if tuple(map(key, up)) != tuple(map(key, down)):
            raise LoweringError("gate/up and down select different experts", e.activation.loc)
        if len(up) > 1:
            selector = up[-1]
            batch = producers.get(selector.symbol or "")
            if (
                batch is None
                or batch.kind != "moe.read_next_batch"
                or len(batch.outputs) < 3
                or selector.symbol != batch.outputs[2].id
                or bindings.get(batch.id) is not bindings[e.activation.id]
            ):
                raise LoweringError("expert ID must come from the selected route batch", e.activation.loc)
        if e.conversion is None or attrs_of(e.conversion, ir.QuantAttrs).spec != quant.activation:
            raise LoweringError("missing or incompatible SwiGLU quantization", e.activation.loc)


def audit(schedule: Schedule) -> None:
    for entry in (schedule.decode, schedule.prefill):
        _audit(entry, schedule)
        coordinates = check_layout(entry, schedule.geometry, schedule.target.context)
        check_control(schedule, entry, False, coordinates)
        if entry is schedule.prefill:
            check_control(schedule, entry, True, coordinates)
