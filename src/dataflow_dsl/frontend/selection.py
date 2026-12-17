"""Lane-local online selection and explicit sparse RHS assembly handles."""

from __future__ import annotations
from ..ir.expr import Expr, as_expr
from ..ir.control import ControlSequence
from ..ir.nodes import (
    ResourceAddress, ResourceAttrs, ResourceDecl, VersionRef, Value, TopKStreamAttrs,
    StreamPushAttrs, SparseIndexAttrs, SparsePublishAttrs, Operation,
)
from ..ir.types import DType, Distribution, Space, ResourceRole


def _builder():
    from .context import current_builder

    return current_builder()


class TopKRegion:
    def __init__(self, resource: ResourceDecl) -> None:
        self.resource = resource

    def push(self, scores: Value, *, offset: int | Expr) -> Operation:
        b = _builder()
        op = b.emit(
            "topk.push",
            StreamPushAttrs(ResourceAddress(self.resource.id), as_expr(offset)),
            (scores,),
        )
        b._versions[self.resource.id] = VersionRef(self.resource.id, op.id)
        return op

    def pop(self) -> tuple[Value, Value]:
        b = _builder()
        return b.emit(
            "topk.pop",
            ResourceAttrs(ResourceAddress(self.resource.id)),
            version=b._versions.get(self.resource.id),
        ).outputs


class _TopK:
    def setup(
        self, *, k: int | Expr, count: int | Expr, lane: int | Expr,
        valid_count: ControlSequence | None = None,
    ) -> TopKRegion:
        b = _builder()
        r = b._declare(
            "online_topk",
            Space.TOPK,
            DType.F32,
            (k,),
            Distribution.prefix(lane),
            append=count,
        )
        op = b.emit(
            "topk.setup",
            TopKStreamAttrs(ResourceAddress(r.id), as_expr(count), as_expr(k),
                           valid_count.element if valid_count is not None else None),
            # The sequence expression is configuration, not a tensor input.
            () if valid_count is None else (Value(valid_count.id, valid_count.type, valid_count.producer),),
        )
        b._versions[r.id] = VersionRef(r.id, op.id)
        return TopKRegion(r)


class SparseRegion:
    def __init__(self, resource: ResourceDecl, token: Expr | None = None) -> None:
        self.resource, self.token = resource, token

    def row(self, token: int | Expr) -> SparseRegion:
        if len(self.resource.shape) != 2:
            from .builder import BuildError
            raise BuildError('Sparse.row requires tokens at setup')
        return SparseRegion(self.resource, as_expr(token))

    def push(self, indices: Value) -> Operation:
        b = _builder()
        op = b.emit(
            "sparse.push", SparsePublishAttrs(ResourceAddress(self.resource.id), self.token), (indices,)
        )
        b._versions[self.resource.id] = VersionRef(self.resource.id, op.id)
        return op

    def pop(self, index: int | Expr) -> Expr:
        b = _builder()
        v = b.emit(
            "sparse.pop",
            SparseIndexAttrs(ResourceAddress(self.resource.id), as_expr(index), self.token),
            version=b._versions.get(self.resource.id),
        )
        return v.expr


class _Sparse:
    def setup(self, *, count: int | Expr, index_bound: int | Expr,
              tokens: int | Expr | None = None) -> SparseRegion:
        b = _builder()
        r = b._declare(
            "sparse_indices",
            Space.SPARSE,
            DType.U32,
            (count,) if tokens is None else (tokens, count),
            Distribution.shared(),
            append=index_bound,
        )
        b.emit(
            "sparse.setup",
            TopKStreamAttrs(
                ResourceAddress(r.id), as_expr(index_bound), as_expr(count)
            ),
        )
        return SparseRegion(r)


class WkvEntry:
    def __init__(self, resource: ResourceDecl) -> None:
        self.resource = resource

    @classmethod
    def setup(cls, *, rows: int | Expr, dim: int | Expr, dtype: DType) -> WkvEntry:
        b = _builder()
        r = b._declare(
            "rhs_entry",
            Space.WKV,
            dtype,
            (rows, dim),
            Distribution.shared(),
            ResourceRole.REGION,
            append=rows,
        )
        b.emit("wkv.entry_setup", ResourceAttrs(ResourceAddress(r.id)))
        return cls(r)

    def push_append(self, rows: Value) -> Operation:
        b = _builder()
        op = b.emit(
            "wkv.push_append", ResourceAttrs(ResourceAddress(self.resource.id)), (rows,)
        )
        b._versions[self.resource.id] = VersionRef(self.resource.id, op.id)
        return op

    def pop(self) -> Value:
        b = _builder()
        return b.emit(
            "wkv.entry_pop",
            ResourceAttrs(ResourceAddress(self.resource.id)),
            version=b._versions.get(self.resource.id),
        )


TopK = _TopK()
Sparse = _Sparse()
