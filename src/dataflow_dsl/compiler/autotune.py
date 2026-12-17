"""Bounded search over complete legal schedules using the event simulator.

Only the scoring copy is sampled. Preserve one complete layer period and
the final two vocabulary chunks (including the end-of-scan command). This
keeps all control handshakes, K reductions, head and batch loops intact.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields, replace

from ..backend.errors import LoweringError
from ..backend.interpreter import Interpreter, TraceDevice, Transaction
from ..backend.perfsim import PerfSim, RV32, SimulationError, Timing
from ..ir.cmd import Axis, Block, CmdIR, For, If, Statement, While, minimum, val
from ..ir.nodes import SemanticProgram
from ..machine import MachineInstance
from .compile import Compilation, emit_tiles
from .lower_tile import lower_tile
from .workload import Probe, digest, skewed
from .expert import ExpertArtifact, compile_expert
from .protocols import DEFAULT_PROTOCOLS, Protocols
from .policy import Opt, SchedulePolicy
from .schedule import Schedule


@dataclass(frozen=True, slots=True)
class Trial:
    policy: SchedulePolicy
    cycles: tuple[int, ...] = ()
    ram_bytes: int | None = None
    rejection: str = ""
    probes: tuple[tuple[int, int], ...] = ()
    linked: bool = False
    workload_sha256: str = ""
    timing: Timing = Timing()


def scoring_copy(program: CmdIR) -> CmdIR:
    d = dict(program.defines)
    # Include the first pool reload even on a homogeneous expert stack.
    layers = max(d["ATTN_PERIOD"], 2 if d["MOE_EXPERTS"] > 1 else 1)
    last = max(0, (d["VOCAB"]-1) // d["LM_CHUNK_N"] - 1) * d["LM_CHUNK_N"]

    def visit(nodes: Block) -> Iterator[Statement]:
        for n in nodes:
            if isinstance(n, For):
                if n.axis == Axis.LAYER:
                    n = replace(n, end=minimum(n.end, n.begin+layers*n.step))
                elif n.axis == Axis.VOCAB:
                    n = replace(n, begin=val(last))
                n = replace(n, body=tuple(visit(n.body)))
            elif isinstance(n, If):
                n = replace(n, yes=tuple(visit(n.yes)), no=tuple(visit(n.no)))
            elif isinstance(n, While):
                n = replace(n, body=tuple(visit(n.body)))
            yield n
    return replace(program, functions=tuple(replace(f, body=tuple(visit(f.body))) for f in program.functions))


def candidates(plan: Schedule, *, repack: bool = False) -> Iterator[SchedulePolicy]:
    g = plan.geometry.physical
    p = SchedulePolicy.for_opt(Opt.O3)
    yield p
    if repack:
        for width in sorted({64, 128, 256, 512, 1024}):
            if width <= g.inter and width != g.ug_tile:
                yield replace(p, ug_tile=width)
    if g.keys:
        yield replace(p, state_slices=20)
        yield replace(p, weight_packs=8)
    if g.experts and g.layers > 1:
        yield replace(p, reload_residual=True)
    if g.experts and g.inter > 64:
        yield replace(p, psum_beats=1)
        yield replace(p, psum_beats=4)
    if plan.target.context > 256 and g.head < 512:
        yield replace(p, fa_lookahead=False)
    if g.inter >= 2*g.ug_tile or (g.shared and g.shared >= 2*g.expert_tile(g.shared)):
        yield replace(p, peel_first_ug=True)
    yield replace(p, licm=False)
    yield replace(p, hoist=False, chase=False)


def _cost(cmd: CmdIR, probes: Sequence[tuple[int, int]], binary: bytes | None = None,
          workload: Sequence[Probe] | None = None, timing: Timing = Timing()) -> tuple[int, ...]:
    scores = []
    params = dict(cmd.defines)
    experts, vocab = params.get("MOE_EXPERTS", 0), params.get("VOCAB", 1)
    events: list[Transaction] = []
    device = TraceDevice(experts)
    for i, (past, count) in enumerate(probes):
        # Synthetic probes are independent. A recorded sequence is one
        # session: only the first request pays for init, and slots, CPU
        # state, sticky words and ticket epochs survive request boundaries.
        if i == 0 or workload is None:
            interpreter = Interpreter(cmd, device, observe=events.append)
            sim = PerfSim(cmd.machine, timing, trace=False)
            cpu = RV32(binary) if binary is not None else None
        events.clear()
        device.batch = 0
        if workload is not None:
            example = workload[i]
            tokens, flags = example.tokens, example.flags
            device.mapping = example.mapping
        else:
            tokens = tuple((past+1+17*j) % vocab for j in range(count))
            flags = 1
            device.mapping = lambda layer, n: skewed(experts, cmd.machine.core.m, cmd.layout.model_geometry.topk, layer, n)
        response = interpreter.run(tokens, past=past, flags=flags)
        if response.status:
            raise LoweringError(f"candidate returned status {response.status}")
        if workload is not None and device.batch != len(workload[i].routes):
            raise LoweringError("unused route tables in tuning workload")
        sim.begin()
        if cpu is None:
            report = sim.run(events)
        else:
            run = cpu.run(events, tokens, past=past, flags=flags)
            if run.status != response.status or run.mailboxes != response.mailboxes:
                raise LoweringError("candidate returned a different linked response")
            report = sim.run(run)
        scores.append(report.cycles)
    return tuple(scores)


def combinations(ranked: Sequence[SchedulePolicy], limit: int = 4) -> Iterator[SchedulePolicy]:
    """Second round. Join compatible deltas of the best measured single-axis trials."""
    reference = SchedulePolicy.for_opt(Opt.O3)
    if limit < 0:
        raise ValueError("negative joint trial limit")
    seen = set(ranked)
    changes = [{f.name: getattr(p, f.name) for f in fields(p)
                if getattr(p, f.name) != getattr(reference, f.name)} for p in ranked if p != reference]
    for i, right in enumerate(changes):
        for left in changes[:i]:
            if left.keys() & right.keys():
                continue
            candidate = replace(reference, **left, **right)
            if candidate in seen:
                continue
            if not limit:
                return
            yield candidate
            seen.add(candidate)
            limit -= 1


def tune(plan: Schedule, machine: MachineInstance, *,
         repack: bool = False, policies: Sequence[SchedulePolicy] | None = None,
         probes: Sequence[tuple[int, int]] | None = None, workload: Sequence[Probe] | None = None,
         joint_limit: int = 4, protocols: Protocols = DEFAULT_PROTOCOLS, timing: Timing = Timing(),
         linked_size: Callable[[Compilation], int] | None = None,
         link_probe: Callable[[CmdIR], bytes] | None = None) -> Compilation:
    """Minimize total probe latency. A failed liveness or RAM check rejects that policy."""
    results: list[Trial] = []
    valid: list[tuple[int, int, Compilation]] = []
    t = plan.target
    signature = ""
    if workload is not None:
        if probes is not None:
            raise ValueError("specify either synthetic probes or a recorded workload")
        for example in workload:
            example.validate(plan)
        probes = [(p.past, len(p.tokens)) for p in workload]
        signature = digest(workload)
    if probes is None:
        probes = [(min(256, t.context-1), 1)]
        if t.request > 1:
            probes.append((0, min(4, t.request)))
    if not probes or any(past < 0 or not 1 <= m <= t.request or past + m > t.context for past, m in probes):
        raise ValueError("invalid tuning workload")
    def search() -> Iterator[SchedulePolicy]:
        if policies is not None:
            yield from policies
            return
        yield from candidates(plan, repack=repack)
        ranked = [row[2].policy for row in sorted(valid, key=lambda r: r[:2])]
        yield from combinations(ranked, joint_limit)

    tiled = {}
    for policy in search():
        ram = None
        try:
            # Only these choices affect the L1 graph. DMA and issue changes
            # still regenerate the complete L2/L3 and linked image below.
            key = (policy.pipeline, policy.fa_lookahead, policy.ug_tile)
            if key not in tiled:
                tiled[key] = lower_tile(plan, machine, policy, protocols)
            artifact = emit_tiles(plan, machine, policy, *tiled[key], protocols=protocols)
            if linked_size is not None:
                ram = linked_size(artifact)
                if ram > machine.platform.ram_bytes:
                    raise LoweringError(f"RAM limit exceeded ({ram} bytes)")
            # A recorded table is tied to a particular layer. Never silently
            # discard layers or substitute a synthetic table for a missing one.
            sample = artifact.commands if workload is not None else scoring_copy(artifact.commands)
            binary = link_probe(sample) if link_probe is not None else None
            cycles = _cost(sample, probes, binary, workload, timing)
        except (LoweringError, SimulationError) as error:
            results.append(Trial(policy, ram_bytes=ram, rejection=str(error), workload_sha256=signature, timing=timing))
            continue
        valid.append((sum(cycles), ram or len(tuple(artifact.commands.commands())), artifact))
        results.append(Trial(policy, cycles, ram, probes=tuple(probes), linked=binary is not None,
                             workload_sha256=signature, timing=timing))
    if not valid:
        raise LoweringError("no legal schedule: " + " | ".join(r.rejection for r in results))
    chosen = min(valid, key=lambda row: row[:2])[2]
    return replace(chosen, trials=tuple(results))


def tune_expert(program: SemanticProgram, machine: MachineInstance, width: int, base: int) -> ExpertArtifact:
    """Compare the two widest legal N partitions, with one- and four-row tiles."""
    choices: list[tuple[int, ExpertArtifact]] = []
    errors = []
    for parts in range(1, width//64+1):
        if width % (64*parts) or width//parts > 1024:
            continue
        try:
            artifact = compile_expert(program, machine=machine, parts=parts, base=base, opt=Opt.O3)
            cost = sum(_cost(artifact.commands, ((0, 1), (0, 4))))
            choices.append((cost, artifact))
            if len(choices) == 2:
                break
        except (LoweringError, SimulationError) as error:
            errors.append(str(error))
    if not choices:
        raise LoweringError("no legal expert split: " + " | ".join(errors))
    return min(choices, key=lambda row: row[0])[1]
