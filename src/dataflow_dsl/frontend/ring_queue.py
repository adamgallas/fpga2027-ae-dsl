"""Bounded token-to-head transport storage on the unidirectional ring.

Column h arrives from token groups 0..E-1; within each projection group,
head h is stored at physical group h % M.
Receives drain one token's consecutive head block in token-major order.
This is explicit transport storage, never a replay of a VPU hold.
"""
from __future__ import annotations

from ..ir.expr import Expr, as_expr
from ..ir.nodes import (
    Operation, ResourceAddress, ResourceDecl, RingQueueSetupAttrs, RingQueuePushAttrs,
    RingQueuePopAttrs, Value, VersionRef,
)
from ..ir.types import DType, Distribution, Space


class RingQueue:
    def __init__(self, resource: ResourceDecl, transport: ResourceAddress) -> None:
        self.resource, self.transport = resource, transport

    @classmethod
    def setup(cls, *, tokens: int | Expr, heads: int | Expr, dim: int | Expr,
              groups: int | Expr, dtype: DType) -> RingQueue:
        from .context import current_builder
        b = current_builder()
        r = b._declare('ring_queue', Space.RING_QUEUE, dtype, (tokens, groups, heads, dim),
                       Distribution.shared(), append=as_expr(groups) * heads)
        transport = ResourceAddress(b.ring.id)
        b.emit('ring.queue_setup', RingQueueSetupAttrs(ResourceAddress(r.id), transport))
        return cls(r, transport)

    def push(self, flow: Value, *, head: int | Expr) -> Operation:
        from .context import current_builder
        b = current_builder()
        head = as_expr(head)
        op = b.emit('ring.queue_push', RingQueuePushAttrs(
            ResourceAddress(self.resource.id), self.transport, head, (head % self.resource.shape[2]) % b.hardware.m), (flow,))
        b._versions[self.resource.id] = VersionRef(self.resource.id, op.id)
        return op

    def pop(self, *, token: int | Expr, begin: int | Expr, end: int | Expr, group: int | Expr = 0) -> Value:
        from .context import current_builder
        b = current_builder()
        return b.emit('ring.queue_pop', RingQueuePopAttrs(
            ResourceAddress(self.resource.id), as_expr(group), as_expr(token), as_expr(begin), as_expr(end)),
            version=b._versions.get(self.resource.id))
