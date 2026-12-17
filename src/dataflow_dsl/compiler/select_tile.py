"""Choose executable operations and storage contracts on a semantic task DAG."""
from __future__ import annotations

from dataclasses import replace

from ..backend.errors import LoweringError
from ..ir.cmd import Origin
from ..ir.nodes import QuantAttrs, TopKAttrs
from ..ir.tile import FlashReplay, Tile, VRegion
from ..ir.vpu import MAX_TOPK
from ..kernels import vpu
from ..machine import CapabilityGap, MachineInstance, Operation, Operator, Selection, select
from ..quantization import FloatFormat, QuantSpec
from .dataflow import Dataflow
from .flash import FlashLayout
from .pipeline import pipeline
from .policy import SchedulePolicy
from .target import Geometry
from .transforms import batch_projection


def choose(machine: MachineInstance, op: Operation) -> Selection:
    try:
        return select(machine, op)
    except CapabilityGap as e:
        raise LoweringError(str(e)) from e


def select_tile(flow: Dataflow, origin: Origin, geometry: Geometry, machine: MachineInstance,
                policy: SchedulePolicy, quant: QuantSpec) -> Tile:
    """Select anchors by operand edges. A call site may contain several fused chains."""
    g = geometry.physical
    tasks = list(flow.tasks(origin.ids, machine))
    choices: list[Selection] = []
    capacity, width, wanted = 1, 1, 0
    qk: list[int] = []
    pv: list[int] = []

    def size(j: int) -> int:
        result = tasks[j].output
        if result is None:
            raise LoweringError(f"{tasks[j].opcode} requires a vector result", origin.loc)
        return result.width

    def operand(j: int, *kinds: str) -> int:
        matches = [i for i in tasks[j].inputs if tasks[i].opcode in kinds]
        if len(matches) != 1:
            raise LoweringError(f"expected one {kinds} producer of {tasks[j].opcode}", origin.loc)
        return matches[0]

    for j, t in enumerate(tasks):
        op = flow.ops[t.source]
        if op.kind in ("dram.read_embedding", "dram.read_token", "dram.read_lookup"):
            tasks[j] = replace(t, name="reload", lane=vpu.reload(size(j)))
        elif op.kind == "vpu.topk":
            assert isinstance(op.attrs, TopKAttrs)
            selection = choose(machine, Operation(Operator.ROUTE, flow.extent(op.attrs.k), origin=op.id))
            choices.append(selection)
            n = size(operand(j, "gemm.dot"))
            if n != g.experts:
                raise LoweringError("router projection disagrees with the expert table", op.loc)
            k = selection.operation.width
            if k != MAX_TOPK:
                raise LoweringError(f"MAX opcode only emits top-{MAX_TOPK}", op.loc)
            top = min(machine.core.vrf_elements, 1 << 12) - 3*k
            tasks[j] = replace(t, name="topk", lane=vpu.router(n, top=top, z=top+k, t=top+2*k))
        elif op.kind == "vpu.gated_delta_step":
            if not geometry.keys or geometry.values % geometry.keys:
                raise LoweringError("non-integral recurrence ratio", op.loc)
            choice = choose(machine, Operation(Operator.RECURRENCE, geometry.values//geometry.keys,
                                               geometry.keys, origin=op.id))
            choices.append(choice)
            heads = choice.rule.requires.la_heads
            if heads != 2:
                raise LoweringError("LA command protocol currently admits a pair of heads", op.loc)
            d = flow.size(op.outputs[1])
            width = d*heads
            # Q and K are shared. V and Z each have one row per admitted head.
            conv = operand(j, "vpu.l2norm")
            tasks[conv] = replace(tasks[conv], name="conv4", output=VRegion("y", (2+heads)*d))
            tasks[j] = replace(t, name="recurrence", output=VRegion("core", width), distance=1)
            # The two scalar projections have different fan-outs. The width
            # of each packet is selected once and drives the packed reads.
            beta, alpha = operand(j, "vpu.sigmoid"), operand(j, "vpu.exp")
            alpha_dot = alpha
            for kind in ("vpu.scale", "vpu.mul", "vpu.softplus", "vpu.add", "gemm.dot"):
                alpha_dot = operand(alpha_dot, kind)
            beta_dot = operand(beta, "gemm.dot")
            if not set(tasks[beta_dot].inputs) & set(tasks[alpha_dot].inputs):
                raise LoweringError("cannot batch recurrent projections with unrelated inputs", op.loc)
            for proj, name, limit in ((beta_dot, "beta", 32), (alpha_dot, "alpha", machine.core.n)):
                left = operand(proj, "vpu.quant")
                batch = batch_projection(size(left), g.values, limit)
                tasks[proj] = replace(tasks[proj], name=name, output=VRegion(name, batch.width),
                                      duration=(size(left)//64)*((batch.width+3)//4))
                read = operand(proj, "dram.read_weight")
                bus = machine.platform.read_bytes_per_cycle
                tasks[read] = replace(tasks[read], duration=(batch.packet_bytes+bus-1)//bus)
            history = (2+heads)*d
            reserved = 2048 + 3*d + history + width + d + 2*g.values + size(alpha_dot)
            capacity, wanted = machine.core.vrf_elements-reserved, 1
        elif op.kind == "vpu.mul" and any(tasks[i].name == "norm_gate" for i in t.inputs):
            z = operand(j, "vpu.silu")
            tasks[z] = replace(tasks[z], name="qkvz", output=VRegion("z", width))
        elif op.kind.startswith("vpu.rmsnorm") and any(tasks[i].name == "recurrence" for i in t.inputs):
            tasks[j] = replace(t, name="norm_gate")
        elif op.kind == "vpu.online_softmax":
            score = operand(operand(j, "vpu.scale"), "gemm.dot")
            qk.append(score)
            fa = FlashLayout.allocate(g, machine.core)
            capacity, width = machine.core.addressable_act-fa.p, fa.p_stride
            wanted = int(policy.fa_lookahead and fa.ahead)
            tasks[j] = replace(t, output=VRegion("p", fa.p_stride, fa.groups))
        elif op.kind == "vpu.pv_update":
            pv.append(operand(j, "gemm.axpy"))
        elif op.kind == "dram.write_token_at":
            convert = operand(j, "vpu.quant")
            attrs = flow.ops[tasks[convert].source].attrs
            if not isinstance(attrs, QuantAttrs) or not isinstance(attrs.spec, FloatFormat):
                raise LoweringError("partial sum store lacks a floating conversion", op.loc)
            width = size(convert)
            tasks[convert] = replace(tasks[convert], name="partial_e9", distance=1,
                                     lane=vpu.expert_accumulate(width, prefill=True))
            capacity, wanted = machine.core.addressable_act-width-g.inter, 1
        elif op.kind == "dram.write_token" and any(tasks[i].opcode == "gemm.dot" for i in t.inputs):
            dot = operand(j, "gemm.dot")
            norm = operand(operand(dot, "vpu.quant"), "vpu.rmsnorm", "vpu.rmsnorm_one_plus")
            tasks[norm] = replace(tasks[norm], name="final_norm", lane=vpu.rmsnorm(size(norm), scratch=2048))
            tasks[dot] = replace(tasks[dot], name="lm")
            tasks[j] = replace(t, name="argmax")
    replay = None
    if qk or pv:
        # check_flash has already proved the warmup and drain ranges.
        # Use that bound for a symbolic clipped tail whose interval alone
        # can be much wider than BK. This only applies to matched KV reads.
        if not qk or not pv:
            raise LoweringError("incomplete QK/PV dataflow", origin.loc)
        d, block = size(pv[0]), flow.block_size
        per_pv = machine.core.axpy_groups
        pv_width = quant.value.group * per_pv
        if d != g.head or d % pv_width or any(size(i) != d for i in pv):
            raise LoweringError("PV width disagrees with head or value groups", origin.loc)
        replay = FlashReplay(tuple(qk), tuple(pv), d, block, d // quant.value.group, per_pv,
                             pv_width, d // pv_width)
        for dot in (*qk, *pv):
            read = operand(dot, "dram.read_cache")
            source = flow.ops[tasks[read].source]
            if flow.extent(source.outputs[0].type.shape[-1]) != d:
                raise LoweringError("KV group shape disagrees with projection", source.loc)
            result = tasks[read].output
            assert result
            bound = min(result.width, d * block)
            bus = machine.platform.read_bytes_per_cycle
            tasks[read] = replace(tasks[read], output=replace(result, width=bound),
                                  duration=(bound+bus-1)//bus)
    selected = tuple(tasks)
    return Tile(origin, selected, pipeline(selected, capacity, width, policy, wanted=wanted), tuple(choices), replay)
