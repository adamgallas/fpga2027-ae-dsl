"""Ring transfers and recurrence arrivals."""
from __future__ import annotations
from typing import overload
from contextlib import AbstractContextManager
from ...ir.expr import Expr, as_expr
from ...ir.nodes import Operation, Value
from ...ir.types import DType
from ...ir.control import ControlSequence
from ..arguments import IndexArg
from ..builder import BuildError
from ..context import current_builder
from ..cascade import CascadeCapture
from ..field_cascade import FieldCascadeCapture, capture_fields
from ..ring_queue import RingQueue
from .buffers import VpuRegion


class _Ring:

    def setup(
        self, *, tokens: IndexArg, heads: IndexArg, dim: IndexArg, groups: IndexArg = 1,
        dtype: DType = DType.F32
    ) -> RingQueue:
        return RingQueue.setup(
            tokens=as_expr(tokens), heads=as_expr(heads), groups=as_expr(groups), dim=as_expr(dim),
            dtype=dtype
        )

    @overload
    def cascade(
        self, *, push: tuple[tuple[VpuRegion, ...], ...], active: IndexArg, start: Value,
        cond: tuple[ControlSequence, ...], keep: Expr | bool
    ) -> AbstractContextManager[FieldCascadeCapture]:
        ...

    @overload
    def cascade(self, *, push: Value, active: IndexArg) -> AbstractContextManager[CascadeCapture]:
        ...

    def cascade(
        self, *, push: Value | tuple[tuple[VpuRegion, ...], ...], active: IndexArg,
        start: Value | None = None, keep: Expr | bool | None = None,
        cond: tuple[ControlSequence, ...] | None = None
    ) -> AbstractContextManager[CascadeCapture | FieldCascadeCapture]:
        """A DMA-triggered recurrence, or local-arrival-triggered field groups."""
        if isinstance(push, tuple):
            if start is None or cond is None or keep is None:
                raise BuildError("field cascade requires start, cond and keep")
            if not push or any(not isinstance(group, tuple) or not group for group in push):
                raise BuildError("cascade push requires explicit nonempty field groups")
            return capture_fields(
                current_builder(), start, tuple(tuple(r.resource for r in group) for group in push),
                active=active, cond=cond, keep=keep, loc=current_builder()._loc()
            )
        if cond is not None:
            raise BuildError("cond binds the local parameters of a field cascade")
        if isinstance(push, Value):
            if any(arg is not None for arg in (start, keep)):
                raise BuildError(
                    "DMA-driven Ring.cascade accepts only push and active; reset belongs to Dram.read_state"
                )
            return current_builder().ring_stream_cascade(push, active=active)
        raise BuildError("cascade push must be a DRAM flow or explicit groups of fields")

    def push(self, flow: Value, *, to: IndexArg, when: Expr | bool = True) -> Operation:
        """Send from the current VPU fragment; no receive wire is returned."""
        return current_builder().ring_push(flow, to=to, when=when)

    def pop(self, *, lane: IndexArg) -> Value:
        """Bind pending sends to one per-group arrival template."""
        return current_builder().ring_pop(lane=lane)

    def gather(self, flow: Value, *, to: IndexArg = 0) -> Value:
        return current_builder().ring_gather(flow, to=to)


Ring = _Ring()
