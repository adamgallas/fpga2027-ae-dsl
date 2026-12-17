"""Single compilation boundary for the deployment, numerical and timing backends."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..backend.perfsim import Timing
from ..ir.cmd import CmdIR
from ..ir.tile import TileIR
from ..ir.engine import EngineIR
from ..machine import MachineInstance, Requirements
from .issue import schedule
from .image import ImageLayoutPlan, lower_layout, model_defines
from .lower_tile import lower_tile
from .micro import Streams
from .model import lower_engines
from .protocols import DEFAULT_PROTOCOLS, Protocols
from .policy import Opt, SchedulePolicy
from .schedule import Output, Schedule

if TYPE_CHECKING:
    from .autotune import Trial
    from ..backend.bitexact.runner import CommandResult
    from ..backend.interpreter import Transaction
    from ..backend.perfsim import Report
    from ..numeric.forward import ModelWeights, State


@dataclass(frozen=True, slots=True)
class Compilation:
    tiles: TileIR
    engines: EngineIR
    commands: CmdIR
    policy: SchedulePolicy
    requirements: Requirements
    source: Schedule
    trials: tuple[Trial, ...] = ()

    @property
    def timing(self) -> Timing:
        return self.trials[0].timing if self.trials else Timing()

    @property
    def layout(self) -> ImageLayoutPlan:
        return self.commands.layout

    def emit_c(self) -> str:
        from ..backend.rv32.commands import emit_commands
        return emit_commands(self.commands)

    def run_bitexact(self, weights: ModelWeights, tokens: Sequence[int], *, state: State | None = None,
                     output: Output = Output.LAST,
                     observe: Callable[[Transaction], None] | None = None) -> CommandResult:
        from ..backend.bitexact.runner import Runner
        return Runner.from_weights(self, weights, state=state, observe=observe).run(tokens, output=output)

    def trace(self, tokens: Sequence[int], *, past: int = 0, flags: int = 1) -> tuple[Transaction, ...]:
        from ..backend.interpreter import trace
        return trace(self.commands, tokens, past=past, flags=flags)

    def measure(self, tokens: Sequence[int], *, past: int = 0, flags: int = 1,
                timeline: bool = True, binary: bytes | None = None,
                timing: Timing | None = None) -> Report:
        from ..backend.perfsim import PerfSim, RV32
        events = self.trace(tokens, past=past, flags=flags)
        sim = PerfSim(self.commands.machine, timing or self.timing, trace=timeline)
        if binary is None:
            return sim.run(events)
        issued = RV32(binary).run(events, tokens, past=past, flags=flags)
        if issued.status:
            raise ValueError(f"linked CPU rejected request with status {issued.status}")
        return sim.run(issued)


def build(plan: Schedule, machine: MachineInstance, policy: SchedulePolicy,
          protocols: Protocols = DEFAULT_PROTOCOLS) -> Compilation:
    return emit_tiles(plan, machine, policy, *lower_tile(plan, machine, policy, protocols),
                      protocols=protocols)


def emit_tiles(plan: Schedule, machine: MachineInstance, policy: SchedulePolicy,
               tiles: TileIR, req: Requirements, *, protocols: Protocols = DEFAULT_PROTOCOLS) -> Compilation:
    # Reused across trials which vary only post-tiling choices.
    g = plan.geometry.physical
    layout = lower_layout(plan.geometry, plan.target, tiles, machine.fingerprint)
    graph = lower_engines(tiles, Streams(layout, machine.vpu), machine, req, policy, protocols)
    cmds = schedule(graph, layout, machine, req, policy, model_defines(g, plan.target))
    return Compilation(tiles, graph, cmds, policy, req, plan)


def compile_model(plan: Schedule, *, machine: MachineInstance | None = None,
                  opt: Opt | int = Opt.O2, policy: SchedulePolicy | None = None,
                  protocols: Protocols = DEFAULT_PROTOCOLS) -> Compilation:
    m = machine or MachineInstance.baseline(plan.target.fa_max_dim)
    if policy is None and Opt(opt) == Opt.O3:
        from .autotune import tune
        return tune(plan, m, protocols=protocols)
    return build(plan, m, policy or SchedulePolicy.for_opt(opt), protocols)
