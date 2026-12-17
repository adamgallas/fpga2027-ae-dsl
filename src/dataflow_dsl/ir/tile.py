"""L1 typed tiles: widths, producer indices and virtual lifetimes only."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from .cmd import Origin, Reg
from .vpu import VpuProgram

if TYPE_CHECKING:
    from ..compiler.pipeline import Pipeline
    from ..compiler.schedule import Step
    from ..machine import Selection
    from ..compiler.target import Geometry, Target
    from .expr import Expr, Symbol
    from ..kernels.expert import ExpertPlan


class Domain(Enum):
    READ = auto()
    GEMM = auto()
    VEC = auto()
    LA = auto()
    FA = auto()
    INDEX = auto()
    WRITE = auto()


@dataclass(frozen=True, slots=True)
class VRegion:
    name: str
    width: int
    groups: int = 1


@dataclass(frozen=True, slots=True)
class Task:
    domain: Domain
    name: str
    duration: int
    inputs: tuple[int, ...] = ()
    output: VRegion | None = None
    distance: int = 0
    lane: VpuProgram | None = None
    source: str = ""
    opcode: str = ""
    # A backedge refers to the previous dynamic iteration. It does not
    # contribute to the topological order within the current iteration.
    carried: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FlashReplay:
    """Each score block produces one P column per V quantization group.

    QK and PV contain task indices for the warmup, loop and drain. The
    repeated PV command consumes a fixed number of consecutive columns.
    """
    qk: tuple[int, ...]
    pv: tuple[int, ...]
    head_dim: int
    keys_per_block: int
    groups: int
    groups_per_pv: int
    pv_width: int
    replays: int

    def __post_init__(self) -> None:
        if (min(self.head_dim, self.keys_per_block, self.groups_per_pv, self.pv_width, self.replays) <= 0
                or self.groups_per_pv * self.replays != self.groups or self.pv_width * self.replays != self.head_dim):
            raise ValueError("inconsistent P/V-scale replay geometry")


@dataclass(frozen=True, slots=True)
class Tile:
    origin: Origin
    tasks: tuple[Task, ...]
    pipeline: Pipeline
    selections: tuple[Selection, ...] = ()
    replay: FlashReplay | None = None

    def task(self, name: str) -> Task:
        matches = [t for t in self.tasks if t.name == name]
        if len(matches) != 1:
            raise ValueError(f"{self.origin.kernel} needs one {name} task, found {len(matches)}")
        return matches[0]

    def output(self, name: str) -> VRegion:
        region = self.task(name).output
        if region is None:
            raise ValueError(f"no virtual region on {name}")
        return region

    def lane(self, name: str) -> VpuProgram:
        program = self.task(name).lane
        if program is None:
            raise ValueError(f"unselected lane program for {name}")
        return program

    def __post_init__(self) -> None:
        if self.replay:
            for group, opcode in ((self.replay.qk, "gemm.dot"), (self.replay.pv, "gemm.axpy")):
                if not group or any(not 0 <= i < len(self.tasks) or self.tasks[i].opcode != opcode for i in group):
                    raise ValueError(f"missing {opcode} for Flash replay")
        for i, t in enumerate(self.tasks):
            if (min(t.duration, t.distance) < 0 or any(j < 0 or j >= i for j in t.inputs)
                    or any(j < 0 or j >= len(self.tasks) for j in t.carried)):
                raise ValueError(f"invalid task edge at {t.name}")


class Operand(Enum):
    FIRST = auto()
    ROWS = auto()
    COUNT = auto()
    FRESH = auto()
    ACTIVATION = auto()
    TICKET = auto()
    HIDDEN_POOL = auto()
    ALL_ROWS = auto()
    RESULT_FIRST = auto()
    RESULT_ROWS = auto()


@dataclass(frozen=True, slots=True)
class AddressOf:
    """Call a pure address-width procedure on a semantic index."""
    function: str
    index: Expr


@dataclass(frozen=True, slots=True)
class Invoke:
    tile: int
    function: str | Reg
    arguments: tuple[Expr | Operand | AddressOf, ...]
    mixer_width: int | None = None
    check_status: bool = False
    fence: bool = False


@dataclass(frozen=True, slots=True)
class Loop:
    variable: Symbol
    begin: Expr
    end: Expr
    step: Expr
    body: tuple[Instruction, ...]
    tokens: bool


@dataclass(frozen=True, slots=True)
class Conditional:
    condition: Expr
    yes: tuple[Instruction, ...]
    no: tuple[Instruction, ...]
    cache_exit: bool


type Instruction = Invoke | Loop | Conditional


class OutputScope(Enum):
    LAST_TILE = auto()
    REQUEST = auto()


@dataclass(frozen=True, slots=True)
class PrefillExit:
    """Where the final residual is live and how to consume it for prediction."""
    scope: OutputScope
    calls: tuple[Invoke, ...]


@dataclass(frozen=True, slots=True)
class EntryPoint:
    prefill: bool
    arguments: tuple[tuple[str, Symbol], ...]
    preconditions: tuple[Expr, ...]
    body: tuple[Instruction, ...]
    epilogue: PrefillExit | None = None


@dataclass(frozen=True, slots=True)
class Control:
    geometry: Geometry
    target: Target
    entries: tuple[EntryPoint, ...]
    steps: frozenset[Step]


@dataclass(frozen=True, slots=True)
class TileIR:
    leaves: tuple[Tile, ...]
    experts: tuple[ExpertPlan, ...]
    control: Control | None = None

    def tile(self, name: str) -> Tile:
        """Only share code across sites with the same physical scratch contract."""
        sites = [t for t in self.leaves if t.origin.kernel == name]
        if not sites:
            raise ValueError(f"missing tile {name}")

        def layout(tile: Tile) -> tuple[object, ...]:
            r = tile.replay
            replay = (r.head_dim, r.keys_per_block, r.groups, r.groups_per_pv, r.pv_width, r.replays) if r else None
            return (tile.pipeline.depth, replay,
                    tuple((t.name, t.output.width, t.output.groups)
                          for t in tile.tasks if t.output and t.name != t.opcode))

        contract = layout(sites[0])
        if any(layout(t) != contract for t in sites[1:]):
            raise ValueError(f"incompatible scratch layouts for shared {name} procedure")
        return sites[0]

    def shared_lane(self, task: str, *kernels: str) -> VpuProgram:
        """A single outlined VPU routine must implement every calling site."""
        programs = [t.lane(task) for t in self.leaves if t.origin.kernel in kernels]
        if not programs or any(p.instructions != programs[0].instructions for p in programs[1:]):
            raise ValueError(f"incompatible lane programs for shared {task} procedure")
        return programs[0]
