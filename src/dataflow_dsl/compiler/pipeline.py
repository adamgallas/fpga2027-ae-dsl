"""Resource-constrained, periodic issue planning for a repeated tile."""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from .policy import SchedulePolicy
from ..ir.tile import Domain, Task
from ..backend.errors import LoweringError


@dataclass(frozen=True, slots=True)
class Pipeline:
    res_mii: int
    rec_mii: int
    ahead: int
    depth: int
    ii: int
    starts: tuple[int, ...]

    def bank(self, iteration: int) -> int:
        return iteration % self.depth


def _place(tasks: tuple[Task, ...], interval: int) -> tuple[int, ...]:
    """Assign each domain one circular reservation table with FIFO issue order.

    Place the first task after its producers. Reserve successive slots in
    program order, moving a late consumer forward by whole periods. Two
    consecutive iterations can never overlap in a reserved domain.
    """
    cursor: dict[Domain, int] = {}
    starts: list[int] = []
    for task in tasks:
        ready = max((starts[j]+tasks[j].duration for j in task.inputs), default=0)
        start = cursor.get(task.domain, ready)
        if start < ready:
            start += (ready-start+interval-1)//interval*interval
        cursor[task.domain] = start+task.duration
        starts.append(start)
    return tuple(starts)


def pipeline(tasks: tuple[Task, ...], capacity: int, width: int, policy: SchedulePolicy,
             *, wanted: int = 1) -> Pipeline:
    busy: Counter[Domain] = Counter()
    recurrence = 0
    for i, task in enumerate(tasks):
        if (min(task.duration, task.distance) < 0 or any(j < 0 or j >= i for j in task.inputs)
                or any(j < 0 or j >= len(tasks) for j in task.carried)):
            raise LoweringError(f"invalid dependency in task {task.name}")
        busy[task.domain] += task.duration
        if task.distance:
            recurrence = max(recurrence, (task.duration + task.distance - 1)//task.distance)
    if width <= 0 or capacity < width or wanted < 0:
        raise LoweringError("no buffer for a complete iteration")
    resource = max(busy.values(), default=0)
    interval = max(1, resource, recurrence)
    starts = _place(tasks, interval)
    completion = max((s+t.duration for s, t in zip(starts, tasks, strict=True)), default=0)
    # Retire before reusing a bank. Dependency tokens guard exact phase
    # differences at runtime. The initiation interval is a planning bound,
    # not a wall-clock estimate of a variable-latency DMA.
    needed = max(1, (completion+interval-1)//interval)
    depth = min(needed, wanted+1, capacity//width) if policy.pipeline else 1
    def backedge_bound(s: tuple[int, ...]) -> int:
        # A carried token from iteration k must have been produced when
        # its consumer in k+1 starts. Endpoints are assigned physical slots.
        return max((s[j]+tasks[j].duration-s[i] for i, t in enumerate(tasks) for j in t.carried),
                   default=0)

    if depth == 1 or completion > interval*depth or backedge_bound(starts) > interval:
        # Bound the fallback by a single iteration's makespan. Start each
        # domain as soon as all operands are ready, allowing idle slots.
        starts_list: list[int] = []
        finish: dict[Domain, int] = {}
        begin: dict[Domain, int] = {}
        for task in tasks:
            ready = max((starts_list[j]+tasks[j].duration for j in task.inputs), default=0)
            start = max(ready, finish.get(task.domain, 0))
            starts_list.append(start)
            begin.setdefault(task.domain, start)
            finish[task.domain] = start+task.duration
        starts = tuple(starts_list)
        # The longest occupied span including holes cannot intersect its
        # copy. Bank reuse is delayed by at least one complete lifetime.
        lifetime = max(finish.values(), default=0)
        occupied = max((last-begin[d] for d, last in finish.items()), default=0)
        interval = max(interval, occupied, (lifetime+depth-1)//depth)
    recurrence = max(recurrence, backedge_bound(starts))
    return Pipeline(resource, recurrence, depth-1, depth, max(interval, recurrence), starts)
