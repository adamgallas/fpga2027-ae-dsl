"""Integer event scheduler, credit return edges and provenance-preserving traces.

All paths are in accelerator clocks. A ready event advances immediately to its
earliest possible timestamp. No looping over idle cycles, queue polling, or
arbitrary progress timeout. A cycle in the resulting causal graph reports the
exact wait-for chain, including the submission that held up the producer.
"""
from __future__ import annotations

from array import array
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ...ir.cmd import Origin

if TYPE_CHECKING:
    from .dma import DramChannel


class SimulationError(RuntimeError):
    def __init__(self, message: str, cycle: int = 0, origin: object = None, command: int = -1):
        super().__init__(f"clk {cycle}, command {command}: {message}"
                         + (f" ({origin})" if origin is not None else ""))
        self.cycle = cycle
        self.command = command
        self.origin = origin


class Deadlock(SimulationError):
    """No producer for an awaited input, or a cycle of blocked queue heads."""


class Overflow(SimulationError):
    """A flow without backpressure exceeded its receiving capacity."""


@dataclass(frozen=True, slots=True)
class DramTiming:
    """Optional open-page sensitivity model, in logical DMA bytes and core clocks.

    Banks are selected by an arbitrary bit mask below the row bits. The
    defaults describe 16 banks of 16 KiB logical rows with 2 KiB bursts.
    These are exploration parameters, not a calibrated board profile.
    """
    bank_mask: int = 0x3c000
    row_shift: int = 18
    burst_bytes: int = 2048
    hit_cycles: int = 0
    activate_cycles: int = 5
    precharge_cycles: int = 5
    gap_cycles: int = 1
    short_cycles: int = 1
    read_to_write_cycles: int = 2
    write_to_read_cycles: int = 2

    def __post_init__(self) -> None:
        if type(self.row_shift) is not int or not 7 <= self.row_shift <= 63:
            raise ValueError("DRAM row_shift must be in [7,63]")
        if (type(self.bank_mask) is not int or self.bank_mask < 0
                or self.bank_mask >> self.row_shift or self.bank_mask & 127):
            raise ValueError("DRAM bank_mask must exclude row and 128-byte lane bits")
        if (type(self.burst_bytes) is not int or not 128 <= self.burst_bytes <= 65536
                or self.burst_bytes & (self.burst_bytes - 1)):
            raise ValueError("DRAM burst_bytes must be a power of two from 128 to 65536")
        if any(type(t) is not int or t < 0 for t in (
                self.hit_cycles, self.activate_cycles, self.precharge_cycles, self.gap_cycles, self.short_cycles,
                self.read_to_write_cycles, self.write_to_read_cycles)):
            raise ValueError("DRAM timing costs must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class Timing:
    """Board/service parameters. Defaults follow the native simulation DDR model.

    stall_percent is the share of unavailable MIG UI cycles. The default
    deterministic mode applies fractional service across the entire stream.
    Supplying a seed spreads the same nominal load stochastically.
    Omission selects 10% for the native model and 0% with explicit DRAM timing.
    """
    mmio_cycles: int = 3
    read_cycles: int = 5
    read_latency: int = 68
    write_response: int = 30
    stall_percent: int | None = None
    seed: int | None = None
    # Posted ACT write, FWFT header, context pipe and lane window.
    act_dispatch_latency: int = 8
    # Last accepted QK score to first P on short blocks, including the formatter.
    fa_replay_latency: int = 22
    read_queue: int = 32
    write_queue: int = 32
    act_queue: int = 512
    meta_queue: int = 32
    gemm_queue: int = 32
    meta_inbox: int = 32
    topk_worst_case: bool = False
    # vpu_state_in.sv, first state word to first updated word per lane.
    la_lane_delay: int = 259
    dram: DramTiming | None = None

    def __post_init__(self) -> None:
        if self.dram is not None and not isinstance(self.dram, DramTiming):
            raise TypeError("expected DramTiming or None")
        if min(self.mmio_cycles, self.read_cycles, self.read_queue, self.write_queue,
               self.act_queue, self.meta_queue, self.gemm_queue, self.meta_inbox) < 1:
            raise ValueError("issue cost and queue depths must be positive")
        if min(self.read_latency, self.write_response, self.la_lane_delay,
               self.act_dispatch_latency, self.fa_replay_latency) < 0:
            raise ValueError("negative latency")
        if self.stall_percent is None:
            object.__setattr__(self, "stall_percent", 0 if self.dram is not None else 10)
        elif not 0 <= self.stall_percent < 100:
            raise ValueError("stall_percent must be in [0,100)")
        elif self.dram is not None and self.stall_percent:
            raise ValueError("explicit DRAM timing requires stall_percent=0")

    @classmethod
    def from_dict(cls, values: dict) -> Timing:
        if not isinstance(values, dict):
            raise ValueError("timing profile must be a JSON object")
        fields = values.copy()
        if fields.get("dram") is not None:
            fields["dram"] = DramTiming(**fields["dram"])
        return cls(**fields)

    @classmethod
    def ideal(cls) -> Timing:
        return cls(stall_percent=0, read_latency=0, write_response=0)


@dataclass(frozen=True, slots=True)
class Event:
    engine: str
    name: str
    start: int
    end: int
    command: int
    origin: object = None
    active: int = 0
    pc: int = 0

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class Report:
    cycles: int
    busy: dict[str, int]
    stalls: dict[str, int]
    peaks: dict[str, int]
    events: tuple[Event, ...]
    traffic: dict[str, int]
    dram: dict[str, int] = field(default_factory=dict)

    def by_source(self) -> dict[str, dict[str, int]]:
        """Service and blocked clocks per kernel/task. Concurrent engines overlap."""
        out: dict[str, dict[str, int]] = {}
        for e in self.events:
            src = e.origin
            if isinstance(src, Origin):
                key = src.kernel + ("/" + src.task if src.task else "")
            else:
                key = str(src) if src is not None else "unattributed"
            costs = out.setdefault(key, {})
            value = e.duration if e.engine.startswith("wait.") else e.active
            costs[e.engine] = costs.get(e.engine, 0) + value
        return out

    def _rows(self, clock_mhz: float) -> Iterator[dict[str, Any]]:
        if clock_mhz <= 0:
            raise ValueError("expected positive clock frequency")
        names = sorted({e.engine for e in self.events})
        ids = {name: i + 1 for i, name in enumerate(names)}
        for name, i in ids.items():
            yield dict(name="thread_name", ph="M", pid=1, tid=i, args={"name": name})
        for e in self.events:
            args: dict[str, Any] = {"command": e.command, "start_clk": e.start,
                                    "end_clk": e.end, "active_clk": e.active}
            if isinstance(e.origin, Origin):
                o = e.origin
                args.update(kernel=o.kernel, task=o.task, command_pc=o.pc,
                            origin=f"{o.kernel}/{o.task}#{o.pc}")
                if o.loc:
                    args.update(file=o.loc.file, line=o.loc.line, column=o.loc.column)
            else:
                args["origin"] = "" if e.origin is None else str(e.origin)
            if e.pc:
                args["rv32_pc"] = hex(e.pc)
            # Perfetto rounds ts and dur separately to nanoseconds. Round both
            # endpoints first so adjacent events share the same boundary.
            start_ns = round(e.start * 1000 / clock_mhz)
            end_ns = round(e.end * 1000 / clock_mhz)
            yield dict(name=e.name, cat=e.engine, ph="X", pid=1, tid=ids[e.engine],
                       ts=start_ns / 1000, dur=(end_ns - start_ns) / 1000, args=args)

    def chrome_trace(self, clock_mhz: float = 1.0) -> dict[str, Any]:
        """Trace Event Format X events in microseconds (default one us per clock)."""
        return {"displayTimeUnit": "ns", "traceEvents": list(self._rows(clock_mhz))}

    def write_trace(self, path: Path, clock_mhz: float = 1.0) -> None:
        """Stream large traces to disk without building a second copy of all events."""
        if clock_mhz <= 0:
            raise ValueError("expected positive clock frequency")
        with path.open("w", encoding="utf-8") as f:
            f.write('{"displayTimeUnit":"ns","traceEvents":[')
            for index, row in enumerate(self._rows(clock_mhz)):
                if index:
                    f.write(",")
                f.write(json.dumps(row, separators=(",", ":")))
            f.write("]}\n")

    def utilization(self, engine: str) -> float:
        return self.busy.get(engine, 0) / self.cycles if self.cycles else 0.0


@dataclass(frozen=True, slots=True)
class Request:
    """One decoded device access. Command index identifies the original MMIO."""
    seq: int
    reg: int
    value: int
    origin: object = None
    read: bool = False
    clocks: int = 0
    pc: int = 0

    def fail(self, message: str, cycle: int = 0, error: type[SimulationError] = Deadlock) -> SimulationError:
        return error(message, cycle, self.origin, self.seq)


@dataclass(slots=True)
class Interval:
    start: int
    end: int
    engine: str
    name: str
    req: Request
    # Cycles actually using the engine, excludes holes on stallable ports.
    active: int = 0


@dataclass(slots=True)
class _Queue:
    depth: int
    push: list[int] = field(default_factory=list)
    pop: list[int] = field(default_factory=list)


def _union(intervals: list[tuple[int, int]]) -> int:
    finish = total = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, finish))
        finish = max(finish, end)
    return total


class Clock:
    def __init__(self) -> None:
        self.intervals: list[Interval] = []
        # Compact fan-out lists. At production scale a graph has millions
        # of points but only a few edges per point. Per-point Python lists
        # and a tuple per edge would dominate both GC and peak memory.
        self.requests: list[Request] = []
        self.labels: list[str] = []
        self.first: array[int] = array("i")
        self.links: array[int] = array("i")
        self.to: array[int] = array("I")
        self.delay: array[int] = array("Q")
        self.cause: array[int] = array("H")
        self.causes = {"": 0}
        self.degree: array[int] = array("I")
        self.queues: dict[str, _Queue] = {}
        self.time: array[int] = array("Q")
        self.baseline: array[int] = array("Q")
        self.why: array[int] = array("H")
        self.traffic: dict[str, int] = defaultdict(int)
        self.dram: dict[str, int] = defaultdict(int)
        self.channel: DramChannel | None = None
        self.service_waits: list[tuple[int, int, int, int]] = []
        self.peaks: dict[str, int] = {}
        self.pending: list[tuple[Request, str, int]] = []

    def point(self, req: Request, label: str) -> int:
        self.requests.append(req)
        self.labels.append(label)
        self.first.append(-1)
        self.degree.append(0)
        return len(self.first) - 1

    def after(self, target: int, source: int | None, delay: int = 0, cause: str = "") -> None:
        if source is not None:
            self.links.append(self.first[source])
            self.first[source] = len(self.to)
            self.to.append(target)
            self.delay.append(delay)
            self.cause.append(self.causes.setdefault(cause, len(self.causes)))
            self.degree[target] += 1

    def from_point(self, req: Request, label: str, source: int, delay: int = 0) -> int:
        target = self.point(req, label)
        self.after(target, source, delay)
        return target

    def span(self, req: Request, engine: str, name: str, work: int = 0,
             ready: int | None = None) -> Interval:
        start = self.point(req, engine + ": " + name)
        end = self.from_point(req, engine + ": " + name + " complete", start, work)
        event = Interval(start, end, engine, name, req, work)
        self.after(start, ready)
        self.intervals.append(event)
        return event

    def queue(self, name: str, depth: int, enqueue: int, retire: int, cause: str = "") -> None:
        q = self.queues.get(name)
        if q is None:
            q = self.queues[name] = _Queue(depth)
        elif q.depth != depth:
            raise ValueError(f"depth changed within queue {name}")
        # A credit coming back through a register is usable the next clock.
        if len(q.pop) >= depth:
            self.after(enqueue, q.pop[-depth], 1, cause or name + ".full")
        q.push.append(enqueue)
        q.pop.append(retire)

    def _blocked(self, degree: array[int]) -> None:
        # Construct one reverse link per blocked point only on error.
        pred = array("i", [-1]) * len(degree)
        for j, count in enumerate(degree):
            if count:
                edge = self.first[j]
                while edge >= 0:
                    pred[self.to[edge]] = j
                    edge = self.links[edge]
        i = next(i for i, d in enumerate(degree) if d)
        path: dict[int, int] = {}
        while i not in path:
            path[i] = len(path)
            i = pred[i]
        loop = list(path)[path[i]:]
        start = min(loop, key=lambda j: self.requests[j].seq)
        # Collapse many internal beats of the same command into one hop.
        hops = []
        last_seq = None
        for j in loop:
            req = self.requests[j]
            if req.seq != last_seq:
                hops.append(f"{self.labels[j]} #{req.seq}")
                last_seq = req.seq
        if len(hops) > 24:
            hops = hops[:12] + [f"... ({len(hops)-24} commands)"] + hops[-12:]
        label = " <- ".join(hops)
        when = max(self.time[j] for j in loop)
        raise self.requests[start].fail("blocked dependency cycle: " + label, when)

    def wait(self, point: int, reason: str, cycles: int) -> None:
        """Delay a ready point during bus arbitration, before waking its consumers."""
        if cycles <= 0:
            return
        start = self.time[point]
        # Preserve the preceding producer/credit wait at its original cost.
        if self.why[point] and self.baseline[point] < start:
            self.service_waits.append((point, self.why[point], self.baseline[point], start))
        self.why[point] = 0
        cause = self.causes.setdefault(reason, len(self.causes))
        self.service_waits.append((point, cause, start, start + cycles))
        self.time[point] += cycles

    def solve(self) -> None:
        degree = self.degree[:]
        t = self.time = array("Q", [0]) * len(degree)
        baseline = self.baseline = array("Q", [0]) * len(degree)
        why = self.why = array("H", [0]) * len(degree)
        ready = deque(i for i, n in enumerate(degree) if n == 0)
        first, links, to = self.first, self.links, self.to
        delay, causes = self.delay, self.cause
        seen = 0
        channel = self.channel
        contenders: list[int] = []
        if channel:
            self.dram.clear()
            self.service_waits.clear()
            channel.reset()
        while ready or contenders:
            if ready:
                j = ready.popleft()
                if channel and j in channel.runs:
                    contenders.append(j)
                    continue
            else:
                # Drain the dependency graph before each grant. At most one
                # head per FIFO can be ready. A stalled head in one direction
                # may itself depend on the other direction making progress.
                assert channel
                j = min(contenders, key=lambda i: (t[i], self.requests[i].seq))
                contenders.remove(j)
                channel.grant(self, j)
            seen += 1
            edge = first[j]
            while edge >= 0:
                k = to[edge]
                when = t[j] + delay[edge]
                cause = causes[edge]
                if when > t[k]:
                    t[k], why[k] = when, cause
                if not cause and when > baseline[k]:
                    baseline[k] = when
                degree[k] -= 1
                if not degree[k]:
                    ready.append(k)
                edge = links[edge]
        if seen < len(degree):
            self._blocked(degree)
        if self.pending:
            req, msg, start = min(self.pending, key=lambda x: self.time[x[2]])
            raise req.fail(msg, self.time[start])

    def report(self, trace: bool) -> Report:
        t = self.time
        events: list[Event] = []
        work: dict[str, list[tuple[int, int]]] = defaultdict(list)
        stalls: dict[str, int] = defaultdict(int)
        reasons = tuple(self.causes)

        def waiting(point: int, idx: int, start: int, end: int) -> None:
            reason = reasons[idx]
            stalls[reason] += end - start
            if trace:
                req = self.requests[point]
                events.append(Event("wait." + reason, reason, start, end, req.seq, req.origin, pc=req.pc))

        for j, idx in enumerate(self.why):
            if idx and self.baseline[j] < t[j]:
                waiting(j, idx, self.baseline[j], t[j])
        for service in self.service_waits:
            waiting(*service)
        for iv in self.intervals:
            a, b = t[iv.start], t[iv.end]
            active = min(b-a, iv.active) if iv.active else b-a
            work[iv.engine].append((a, a+active))
            if trace:
                events.append(Event(iv.engine, iv.name, a, b, iv.req.seq, iv.req.origin, active, iv.req.pc))
        for name, q in self.queues.items():
            peak = pos = 0
            for num, push in enumerate(q.push):
                while pos < num and t[q.pop[pos]] < t[push]:
                    pos += 1
                peak = max(peak, num - pos + 1)
            self.peaks[name] = peak
        return Report(max(t, default=0), {k: _union(v) for k, v in work.items()},
                      dict(stalls), self.peaks, tuple(sorted(events, key=lambda e: e.start)),
                      dict(self.traffic), dict(self.dram))
