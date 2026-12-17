"""Project structured semantic operations onto a per-site scheduling DAG.

Value producers, named buffer versions, ring links and loop-carried values
have different identities in the capture IR. Resolve them here before
contracting storage-only vertices. Neither helper names nor operation IDs
determine the operation selected for a task.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from math import prod

from ..backend.errors import LoweringError
from ..ir import nodes as ir
from ..ir.expr import Expr, Facts
from ..ir.tile import Domain, Task, VRegion
from ..machine import MachineInstance
from .schedule import _ops

type _Edge = str | ir.VersionRef


def _domain(kind: str) -> Domain | None:
    if kind.startswith("dram.read"):
        return Domain.READ
    if kind.startswith("dram.write"):
        return Domain.WRITE
    if kind.startswith("gemm."):
        return Domain.GEMM
    if kind == "vpu.gated_delta_step":
        return Domain.LA
    if kind in ("vpu.online_softmax", "vpu.pv_update", "vpu.flash_seed"):
        return Domain.FA
    if kind.startswith("vpu.") and kind != "vpu.hold":
        return Domain.VEC
    if kind.startswith("moe."):
        return Domain.INDEX
    return None


class Dataflow:
    def __init__(self, program: ir.SemanticProgram) -> None:
        self.ops: dict[str, ir.Operation] = {}
        self.values: dict[str, ir.Value] = {}
        self.edges: dict[_Edge, set[_Edge]] = defaultdict(set)
        self.feedback: dict[_Edge, set[_Edge]] = defaultdict(set)
        # Cache reads have no scalar input or version. Keep all reaching
        # writers per resource until disjoint ranges have been proved.
        self._stores: dict[str, frozenset[str]] = {}
        self._loads: list[tuple[str, str]] = []
        self.block_size = program.hardware.bk
        self.facts = Facts(bounds={s.id: (s.lower, s.upper) for s in program.parameters})
        self._visit(program.body)
        self.order = {oid: i for i, oid in enumerate(self.ops)}

    def _visit(self, block: ir.Block) -> None:
        for n in block.statements:
            if isinstance(n, ir.Operation):
                self.ops[n.id] = n
                self.edges[n.id].update(n.inputs)
                for x in n.outputs:
                    self.values[x.id] = x
                    self.edges[x.id].add(n.id)
                    if x.version and x.version.writer != n.id:
                        self.edges[n.id].add(x.version)
                for e in n.effects:
                    if e.version and e.version.writer != n.id:
                        self.edges[n.id].add(e.version)
                    if n.kind.startswith("dram."):
                        resource = e.resource.resource
                        stores = self._stores.get(resource, frozenset())
                        if e.kind == ir.EffectKind.READ and e.version is None:
                            self.edges[n.id].update(stores)
                            self._loads.append((n.id, resource))
                        elif e.kind == ir.EffectKind.WRITE:
                            self._stores[resource] = stores | {n.id}
                if isinstance(n.attrs, ir.RingReceiveAttrs):
                    self.edges[n.id].update(link.send for link in n.attrs.sends)
            elif isinstance(n, ir.OnArrival):
                self.edges[n.parameter.id].add(n.source)
                self.values[n.parameter.id] = n.parameter
                self._visit(n.body)
                if isinstance(n, ir.RingStreamCascade) and n.result:
                    self.values[n.result.id] = n.result
                    self.edges[n.result.id].update(o.id for o in _ops(n.body) if o.kind == "ring.forward")
            elif isinstance(n, ir.Call):
                self._visit(n.body)
            elif isinstance(n, ir.If):
                incoming = self._stores.copy()
                self._visit(n.then_body)
                then, self._stores = self._stores, incoming
                self._visit(n.else_body)
                for resource, writers in then.items():
                    self._stores[resource] = writers | self._stores.get(resource, frozenset())
                for result in n.results:
                    self.values[result.value.id] = result.value
                    self.edges[result.value.id].update((result.then_value, result.else_value))
                for merge in n.versions:
                    self.edges[ir.VersionRef(merge.resource, n.id)].update(
                        v for v in (merge.then_version, merge.else_version) if v)
            elif isinstance(n, ir.For):
                lo, hi = self.facts.interval(n.begin)[0], self.facts.interval(n.end)[1]
                self.facts.bounds[n.variable.id] = (lo, hi-1 if hi is not None else None)
                incoming = self._stores.copy()
                first = len(self._loads)
                self._visit(n.body)
                # A later expert batch can gather a token just scattered
                # by the previous batch. Keep every possible prior writer
                # in this loop, including writers in the opposite branch.
                for read, resource in self._loads[first:]:
                    stores = self._stores.get(resource, frozenset())
                    self.feedback[read].update(stores - incoming.get(resource, frozenset()))
                if n.parameter and n.initial:
                    self.values[n.parameter.id] = n.parameter
                    self.edges[n.parameter.id].add(n.initial)
                    self.feedback[n.parameter.id].add(n.id)
                if n.result:
                    self.values[n.result.id] = n.result
                    self.edges[n.result.id].add(n.id)
                    if n.initial:
                        self.edges[n.result.id].add(n.initial)
                # Content versions and ownership transfers both have
                # an entry, a loop-carried value and a zero-trip exit.
                for version in n.versions:
                    self._merge(ir.VersionRef(version.resource, version.header),
                                ir.VersionRef(version.resource, n.id),
                                version.entry_version, version.backedge_version)
                for carry in n.region_carries:
                    self._merge(ir.VersionRef(carry.parameter, n.id), ir.VersionRef(carry.result, n.id),
                                carry.initial_version, carry.backedge_version)
            elif isinstance(n, ir.Yield):
                self.edges[n.loop].add(n.value)

    def _merge(self, header: ir.VersionRef, result: ir.VersionRef,
               initial: ir.VersionRef | None, backedge: ir.VersionRef | None) -> None:
        if initial:
            self.edges[header].add(initial)
            self.edges[result].add(initial)
        if backedge:
            self.feedback[header].add(backedge)
            self.edges[result].add(backedge)

    def sources(self, name: str, *, carried: bool = False) -> set[str]:
        """Find nearest executable producers through value and storage aliases."""
        found: set[str] = set()
        seen: set[tuple[_Edge, bool]] = set()
        pending = [(x, False) for x in self.edges[name]]
        if carried:
            pending.extend((x, True) for x in self.feedback.get(name, ()))
        while pending:
            edge, back = pending.pop()
            if (edge, back) in seen:
                continue
            seen.add((edge, back))
            if isinstance(edge, str) and edge in self.ops and _domain(self.ops[edge].kind):
                if back == carried:
                    found.add(edge)
                continue
            # One loop can merge several independent resources. Only a
            # direct write can be resolved from the writer ID alone.
            if isinstance(edge, ir.VersionRef) and edge not in self.edges and edge not in self.feedback:
                pending.append((edge.writer, back))
                continue
            pending.extend((x, back) for x in self.edges.get(edge, ()))
            if carried and not back:
                pending.extend((x, True) for x in self.feedback.get(edge, ()))
        return found

    def slice(self, roots: Iterable[str], stop: set[str]) -> tuple[str, ...]:
        """Include unfused ancestors up to (but excluding) other call sites."""
        ids = set(roots)
        pending = list(ids)
        while pending:
            for name in self.sources(pending.pop()) - stop - ids:
                ids.add(name)
                pending.append(name)
        return tuple(sorted(ids, key=self.order.__getitem__))

    def extent(self, expr: Expr) -> int:
        hi = self.facts.interval(expr)[1]
        if hi is not None:
            return max(1, int(hi))
        if expr.op == "min":
            bounds = [int(x.literal) for x in expr.args if isinstance(x.literal, int)]
            if bounds:
                return min(bounds)
        raise LoweringError(f"unbounded tile dimension {expr}")

    def size(self, x: ir.Value) -> int:
        return prod(self.extent(d) for d in x.type.shape)

    def _task(self, op: ir.Operation, domain: Domain, machine: MachineInstance) -> Task:
        shape = op.outputs[0].type.shape if op.outputs else ()
        n = self.size(op.outputs[0]) if op.outputs else 1
        if domain == Domain.WRITE and op.inputs and op.inputs[-1] in self.values:
            n = self.size(self.values[op.inputs[-1]])
        # Resource occupancy for a single invocation. Scalar execution,
        # port contention and dynamic tails belong to the command simulator.
        duration = n
        if domain in (Domain.READ, Domain.WRITE):
            bus = (machine.platform.read_bytes_per_cycle if domain == Domain.READ
                   else machine.platform.write_bytes_per_cycle)
            payload = 2*n
            if op.kind == "dram.read_weight":
                payload = ((n+4095)//4096)*2176
            elif op.kind == "dram.read_cache":
                payload = n
            duration = (payload+bus-1)//bus
        elif domain == Domain.GEMM:
            lhs = self.values.get(op.inputs[0])
            if lhs is None:
                raise LoweringError("GEMM is missing a shaped input", op.loc)
            k = self.size(lhs)
            duration = ((k+63)//64)*((n+machine.core.n-1)//machine.core.n)
        elif domain == Domain.LA:
            duration = (2*n+7)//8
        elif domain == Domain.INDEX:
            duration = 1
        elif domain == Domain.VEC and op.kind.startswith("vpu.rmsnorm"):
            duration = 2*n
        return Task(domain, op.kind, duration, output=VRegion(op.outputs[0].id, n) if shape else None,
                    source=op.id, opcode=op.kind)

    def tasks(self, region: tuple[str, ...], machine: MachineInstance) -> tuple[Task, ...]:
        nodes = [self._task(self.ops[i], domain, machine) for i in region
                 if (domain := _domain(self.ops[i].kind)) is not None]
        ids = {t.source: j for j, t in enumerate(nodes)}
        for j, t in enumerate(nodes):
            deps = tuple(sorted(ids[i] for i in self.sources(t.source) if i in ids))
            carry = tuple(sorted(ids[i] for i in self.sources(t.source, carried=True) if i in ids))
            if any(x >= j for x in deps):
                raise LoweringError("cyclic same-iteration dataflow", self.ops[t.source].loc)
            nodes[j] = replace(t, inputs=deps, carried=carry, distance=int(bool(carry)))
        return tuple(nodes)
