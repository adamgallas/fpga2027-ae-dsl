"""Legal layout-affecting rewrites. A DOT is never split across K."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from ..backend.errors import LoweringError
from ..ir.tile import Task
from ..kernels import Expert, ExpertPlan, plan_expert
from ..kernels.actbuf import DATA_CAPACITY
from .image import narrow


@dataclass(frozen=True, slots=True)
class ProjectionBatch:
    width: int
    repeats: int
    packet_bytes: int
    pack_log2: int


def batch_projection(k: int, columns: int, max_consume: int) -> ProjectionBatch:
    """Choose maximal whole, equal groups for a shared-lhs projection."""
    for width in range(min(columns, max_consume), 0, -1):
        if columns % width:
            continue
        try:
            size, log = narrow(k, width)
        except LoweringError:
            continue
        return ProjectionBatch(width, columns // width, size, log)
    raise LoweringError(f"no legal pack for {columns} projections")


def split_expert(site: Expert, parts: int, *, vrf: int = 2048, act_elements: int = DATA_CAPACITY) -> ExpertPlan:
    if type(parts) is not int or parts <= 0 or site.i % parts:
        raise LoweringError("N split requires integral, equally packed partitions")
    return plan_expert(site, tile=site.i//parts, vrf=vrf, act_elements=act_elements)


def rewrite_dag(tasks: tuple[Task, ...], replacements: Mapping[int, tuple[Task, ...]]) -> tuple[Task, ...]:
    """Contract or split nodes on one shared N axis of an acyclic region.

    A replacement inherits the original task's incoming edges. An empty
    replacement forwards all incoming edges to the consumer, e.g. when
    fusing a bias into its activation. A scalar producer broadcasts to
    every slice. A scalar consumer joins every slice. Two sliced neighbors
    must use identical partitions in the same order.
    """
    if any(not 0 <= i < len(tasks) for i in replacements):
        raise LoweringError("rewrite outside task graph")
    # Preserve source partitions through chains of contracted operations.
    frontier: list[tuple[int, ...]] = []
    positions: dict[int, range] = {}
    out: list[Task] = []
    for i, task in enumerate(tasks):
        parts = replacements.get(i, (task,))
        if (task.carried or task.distance or any(p.carried or p.distance for p in parts)
                or any(not 0 <= j < i for j in task.inputs)):
            raise LoweringError(f"rewrite needs an acyclic region at {task.name}")
        parents = tuple(dict.fromkeys(p for j in task.inputs for p in frontier[j]))
        if not parts:
            frontier.append(parents)
            continue
        frontier.append((i,))
        positions[i] = range(len(out), len(out)+len(parts))
        for index, part in enumerate(parts):
            deps: list[int] = []
            for j in parents:
                source = positions[j]
                if len(parts) == 1 or len(source) == 1:
                    deps.extend(source)
                elif len(parts) == len(source):
                    deps.append(source[index])
                else:
                    raise LoweringError(f"incompatible slice counts at {tasks[j].name} -> {task.name}")
            out.append(replace(part, inputs=tuple(deps)))
    return tuple(out)
