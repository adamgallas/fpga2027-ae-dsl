"""Convert audited semantic regions to scheduled tiles before assigning storage."""
from __future__ import annotations
from dataclasses import replace
from ..ir.tile import Task, Tile, TileIR, VRegion
from ..ir.cmd import Origin
from ..kernels import ExpertPlan, plan_expert
from ..machine import MachineInstance, Operation, Operator, Requirements, WeightFormat, check, requirements_for
from ..backend.errors import LoweringError
from .bind_tile import bind_control
from .dataflow import Dataflow
from .contracts import audit
from .schedule import Schedule, Step, kernels
from .pipeline import pipeline
from .protocols import DEFAULT_PROTOCOLS, Protocols
from .policy import SchedulePolicy
from .select_tile import choose, select_tile
from .transforms import rewrite_dag


def mlp_tasks(e: ExpertPlan, flow: Dataflow, machine: MachineInstance) -> tuple[Task, ...]:
    """Split a matched N chain and join the complete intermediate at down.

    Keep the original SSA edges through the two WKV versions. The activation
    recipe owns conversion, so its quantize node forwards every slice.
    """
    site = e.expert
    nodes = flow.tasks(tuple(o.id for o in site.operations), machine)
    indices = {t.source: i for i, t in enumerate(nodes)}
    read, dot, act, down = (indices[o.id] for o in
                            (site.up.read, site.up.dot, site.activation, site.down.dot))
    bus = machine.platform.read_bytes_per_cycle
    parts = e.tiles
    rewrites = {
        read: tuple(replace(nodes[read], name="gate_up", duration=(t.size+bus-1)//bus,
                            output=VRegion("weight", 2*t.width*e.h)) for t in parts),
        dot: tuple(replace(nodes[dot], name="dot", duration=t.width*e.h//128,
                           output=VRegion("pair", 2*t.width)) for t in parts),
        act: tuple(replace(nodes[act], name="swiglu", duration=2*t.width,
                           output=VRegion("mid", t.width, t.width//64), lane=e.vpu(t.width)) for t in parts),
        down: (replace(nodes[down], name="down"),),
    }
    if site.conversion:
        rewrites[indices[site.conversion.id]] = ()
    result = rewrite_dag(nodes, rewrites)
    final, = (t for t in result if t.name == "down")
    if sum(result[i].name == "swiglu" for i in final.inputs) != len(parts):
        raise LoweringError("split SwiGLU does not feed a single full-K reduction", site.activation.loc)
    return result


def lower_tile(plan: Schedule, machine: MachineInstance, policy: SchedulePolicy,
               protocols: Protocols = DEFAULT_PROTOCOLS) -> tuple[TileIR, Requirements]:
    diagnostics = list(plan.issues(machine.core))
    if diagnostics:
        if plan.geometry.hidden > 2048:
            try:
                choice = choose(machine, Operation(Operator.LONG_RMS, plan.geometry.hidden))
            except LoweringError as error:
                diagnostics.append(str(error))
            else:
                diagnostics.append(f"{choice.rule.strategy} long RMS still needs segmented scratch and residual storage")
        raise LoweringError("; ".join(diagnostics))
    audit(plan)
    g = plan.geometry.physical
    req = replace(requirements_for(g, plan.target.request, core=machine.core), table_hash=machine.vpu.table_hash)
    profile = plan.target.profile
    if profile.wide_head or profile.wide_router:
        req = replace(req, weight_formats=req.weight_formats | {WeightFormat.INT8})
    problems = check(machine, req)
    if problems:
        for fail, step in (("la", Step.RECURRENT), ("moe", Step.DECODE_EXPERTS), ("fa", Step.ATTENTION)):
            if fail in " ".join(problems).lower():
                k = next((k for k in kernels(plan.decode.body) if k.step == step), None)
                if k:
                    raise LoweringError("; ".join(problems), k.loc)
        raise LoweringError("; ".join(problems))
    entries = tuple((entry, Dataflow(entry.program)) for entry in (plan.decode, plan.prefill))
    sources = {id(site): flow for entry, flow in entries for site in entry.experts}
    experts = {}
    for site in (*plan.decode.experts, *plan.prefill.experts):
        if site.i == g.inter and policy.ug_tile is not None:
            if policy.ug_tile > site.i:
                raise LoweringError("tile exceeds the intermediate width", site.activation.loc)
            experts[site.i] = plan_expert(site, tile=policy.ug_tile, quant=plan.target.quant.activation,
                                        act_elements=machine.core.addressable_act)
        else:
            experts[site.i] = plan.expert_plan(site, machine.core)
    leaves: list[Tile] = []
    for e in experts.values():
        for width in ([g.out_k, g.wo] if g.keys else [g.wo]):
            x = g.activation(width, machine.core)
            try:
                e.check_layout(x=x, mid=g.mid(x, e.i, machine.core), x_last_use=not g.experts)
            except ValueError as error:
                raise LoweringError(str(error), e.expert.activation.loc) from error
        tasks = mlp_tasks(e, sources[id(e.expert)], machine)
        leaves.append(Tile(Origin(f"ug{e.i}", tuple(op.id for op in e.expert.operations), e.expert.activation.loc),
                           tasks, pipeline(tasks, e.i, e.tiles[0].width, policy)))
    sites: dict[int, int] = {}
    for entry, flow in entries:
        calls = tuple(kernels(entry.body))
        claimed = {i for k in calls for i in k.origins}
        for k in calls:
            # Include dependencies outside the helper (e.g. LM norm or
            # hoisted RoPE and metadata reads), up to other call sites.
            ids = flow.slice(k.origins, claimed)
            origin = Origin(k.step.name, ids, k.loc)
            tile = select_tile(flow, origin, plan.geometry, machine, policy, plan.target.quant)
            for selection in tile.selections:
                req = req.combine(selection.rule.requires)
            sites[id(k)] = len(leaves)
            leaves.append(tile)
    return TileIR(tuple(leaves), tuple(experts.values()), bind_control(plan, sites, protocols)), req
