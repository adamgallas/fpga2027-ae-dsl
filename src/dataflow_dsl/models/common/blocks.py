"""Hardware helpers that do not assume a model's layer or resource tree."""

from __future__ import annotations

from ...ir.expr import Expr
from ...frontend.api import ActRegion, Dram, Gemm, IndexArg, MetaBuf, MetaRegion, Shape, WkvBuf
from ...ir.nodes import Value
from ...frontend.resources import ResourceArray, ResourceRef, ResourceSpec
from ...ir.types import MetaLayout


def load_meta(resource: ResourceRef | ResourceSpec, *, shape: Shape | None = None) -> MetaRegion:
    """Load one broadcast meta resource into an explicit MetaBuf region."""
    meta = MetaBuf.setup(layout=MetaLayout.BROADCAST, shape=shape)
    value = Dram.read_meta(resource)
    meta.push(value)
    return meta


def load_rope_broadcast(
    resource: ResourceRef | ResourceSpec, begin: int | Expr, end: int | Expr, *,
    shape: Shape | None = None
) -> MetaRegion:
    meta = MetaBuf.setup(layout=MetaLayout.BROADCAST, shape=shape)
    value = Dram.read_rope(resource, begin, end)
    meta.push(value)
    return meta


def load_rope_one_to_one(
    resource: ResourceRef | ResourceSpec, begin: int | Expr, end: int | Expr, *, lane: IndexArg,
    shape: Shape | None = None
) -> MetaRegion:
    meta = MetaBuf.setup(layout=MetaLayout.ONE_TO_ONE, lane=lane, shape=shape)
    value = Dram.read_rope(resource, begin, end)
    meta.push(value)
    return meta


def linear(lhs: ActRegion, weight: ResourceRef | ResourceSpec) -> Value:
    """Read one shared weight and consume the ActBuf region at GEMM dot."""
    weight_value = Dram.read_weight(weight)
    WkvBuf.push(weight_value)
    output = Gemm.dot(lhs.pop(), WkvBuf.pop())
    return output


__all__ = ["linear", "load_meta", "load_meta_table", "load_rope_broadcast", "load_rope_one_to_one"]


def load_meta_table(
    resource: ResourceArray, *, shape: Shape, layout: MetaLayout = MetaLayout.BROADCAST,
    lane: int | Expr | None = None,
) -> MetaRegion:
    meta = MetaBuf.setup(
        layout=layout, lane=lane, selected=True, entries=resource.count, shape=shape,
    )
    value = Dram.read_meta_entries(resource, 0, resource.count)
    meta.push(value)
    return meta
