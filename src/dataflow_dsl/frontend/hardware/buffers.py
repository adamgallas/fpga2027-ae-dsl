"""Buffer setup, fill, and typed operand handles."""
from __future__ import annotations
from typing import ClassVar
from ...ir.expr import Expr, as_expr
from ...ir.nodes import Operation, ResourceDecl, Value
from ...ir.types import DType, MetaLayout, Space, DistributionKind
from ..arguments import IndexArg, Shape
from ..builder import BuildError
from ..context import current_builder
from ..selection import WkvEntry


class _ActBuf:

    def setup(
        self, *, lane: IndexArg | None = None, shape: Shape | None = None,
        append: IndexArg | None = None,
    ) -> ActRegion:
        return ActRegion(
            current_builder().setup_region(
                Space.ACT, lanes=lane, shape=shape, append=append
            )
        )


class _VpuBuf:

    def setup(
        self, *, lane: IndexArg | None = None, shape: Shape | None = None, dtype: DType = DType.F32
    ) -> VpuRegion:
        return VpuRegion(
            current_builder().setup_region(Space.VPU, lanes=lane, shape=shape, dtype=dtype)
        )


class _VpuStateReg:
    """One dedicated scalar per participating lane; reads do not consume it."""

    def setup(self, *, lane: IndexArg | None = None, dtype: DType = DType.F32) -> StateRegRegion:
        resource = current_builder().setup_region(
            Space.VPU_STATE_REG, lanes=lane, shape=(1,), dtype=dtype,
        )
        return StateRegRegion(resource)


class _MetaBuf:

    def setup(
        self, *, layout: MetaLayout = MetaLayout.BROADCAST, lane: IndexArg | None = None,
        period: int | None = None, selected: bool = False, entries: IndexArg | None = None,
        shape: Shape | None = None,
    ) -> MetaRegion:
        if type(selected) is not bool:
            raise BuildError("selected is a build-time boolean capability")
        if selected != (entries is not None):
            raise BuildError("selected metadata requires entries; ordinary metadata omits entries")
        if selected and (layout not in (MetaLayout.BROADCAST, MetaLayout.ONE_TO_ONE)
                         or shape is None):
            raise BuildError("selected metadata requires BROADCAST/ONE_TO_ONE and an entry shape")
        if layout == MetaLayout.BROADCAST and lane is not None:
            raise BuildError("BROADCAST metadata has no lane allocation")
        if layout == MetaLayout.SHIFT_BROADCAST:
            if period != 4 or shape is None:
                raise BuildError("SHIFT_BROADCAST requires period=4 and a payload shape")
            shape = (period, *shape)
        if layout != MetaLayout.SHIFT_BROADCAST and period is not None:
            raise ValueError("period is only valid for SHIFT_BROADCAST")
        if layout == MetaLayout.ONE_TO_ONE and lane is None:
            raise ValueError("ONE_TO_ONE MetaBuf requires an explicit lane prefix")
        return MetaRegion(
            current_builder().setup_region(
                Space.META, lanes=lane, shape=shape, layout=layout, meta_entries=entries,
            )
        )


class _WkvBuf:

    def setup(self, *, rows: IndexArg, dim: IndexArg, dtype: DType = DType.F32) -> WkvEntry:
        from ..selection import WkvEntry
        return WkvEntry.setup(rows=as_expr(rows), dim=as_expr(dim), dtype=dtype)

    def push(self, value: Value) -> Operation:
        return current_builder().wkv_push(value)

    def pop(self) -> Value:
        return current_builder().wkv_pop()


class _LocalStorage:
    """Common lane identity for packet regions and versioned VPU slots."""

    __slots__ = ("resource",)

    space: ClassVar[Space]

    def __init__(self, resource: ResourceDecl) -> None:
        if resource.space != self.space:
            raise BuildError(f"{type(self).__name__} requires {self.space}, got {resource.space}")
        self.resource = resource

    @property
    def lane(self) -> Expr:
        extent = current_builder()._resource(self.resource).distribution.extent
        if extent is None:
            if self.resource.space == Space.META:
                raise BuildError("shared metadata has no lane prefix")
            raise BuildError("lane prefix is unknown before a whole fill; pass lane= at setup")
        return extent


class _Slot(_LocalStorage):
    """Mutable local storage. Reads name the most recent write."""

    __slots__ = ()

    def write(self, value: Value) -> Operation:
        return current_builder().push(self.resource, value)

    def read(self) -> Value:
        return current_builder().pop(self.resource)

    def at(self, group: IndexArg) -> SlotWriter:
        return SlotWriter(self.resource, group)


class VpuSlot(_Slot):
    """A mutable vector per participating lane."""

    __slots__ = ()
    space = Space.VPU


class ScalarSlot(_Slot):
    """Mutable lane-local scalar, including a tile carry."""

    __slots__ = ()
    space = Space.VPU_STATE_REG


class SlotWriter:
    """A directed local write, without any inter-lane transfer."""

    __slots__ = ("resource", "group")

    def __init__(self, resource: ResourceDecl, group: IndexArg) -> None:
        self.resource, self.group = resource, as_expr(group)

    def write(self, value: Value) -> Operation:
        return current_builder().push_at(self.resource, self.group, value)


class _Region(_LocalStorage):
    """Buffer handles with explicit push and pop operations."""

    __slots__ = ()

    def push(self, value: Value) -> Operation:
        return current_builder().push(self.resource, value)

    def pop(self) -> Value:
        return current_builder().pop(self.resource)

    def at(self, group: IndexArg) -> RegionWriter:
        return RegionWriter(self.resource, group)


class ActRegion(_Region):
    """Activation storage for GEMM, VPU and DRAM readers."""

    __slots__ = ()
    space = Space.ACT

    def at(self, group: IndexArg) -> ActLane:
        return ActLane(self.resource, group)

    def row(self, index: IndexArg) -> ActRow:
        return ActRow(self.resource, index)

    def push_append(self, value: Value) -> Operation:
        return current_builder().push_append(self.resource, value)


class VpuRegion(_Region):
    """Local saved VPU values, readable as holds."""

    __slots__ = ()
    space = Space.VPU

    def row(self, index: IndexArg) -> VpuRow:
        return VpuRow(self.resource, index)


class StateRegRegion(_Region):
    """A versioned local scalar slot, independent of VpuBuf allocation."""

    __slots__ = ()
    space = Space.VPU_STATE_REG


class ActRow(ActRegion):
    """A group-0 row operand; further lane/row selection is not a transport."""
    __slots__ = ("index",)

    def __init__(self, resource: ResourceDecl, index: IndexArg) -> None:
        super().__init__(resource)
        self.index = index

    def pop(self) -> Value:
        return current_builder().pop_row(self.resource, self.index)

    def push(self, value: Value) -> Operation:
        return current_builder().push_row(self.resource, self.index, value)

    def at(self, group: IndexArg) -> ActLane:
        raise BuildError("row references are local operands; select a lane on the parent region")

    def row(self, index: IndexArg) -> ActRow:
        raise BuildError("row references cannot be selected again")

    def push_append(self, value: Value) -> Operation:
        return current_builder().push_row_append(self.resource, self.index, value)


class VpuRow(VpuRegion):
    """A group-0 row operand; further lane/row selection is not a transport."""
    __slots__ = ("index",)

    def __init__(self, resource: ResourceDecl, index: IndexArg) -> None:
        super().__init__(resource)
        self.index = index

    def pop(self) -> Value:
        return current_builder().pop_row(self.resource, self.index)

    def push(self, value: Value) -> Operation:
        return current_builder().push_row(self.resource, self.index, value)

    def at(self, group: IndexArg) -> RegionWriter:
        raise BuildError("row references are local operands; select a lane on the parent region")

    def row(self, index: IndexArg) -> VpuRow:
        raise BuildError("row references cannot be selected again")


class MetaRegion(_Region):
    """Loaded metadata with a declared distribution layout."""

    __slots__ = ()
    space = Space.META

    def push(self, value: Value) -> Operation:
        if (self.resource.layout == MetaLayout.ONE_TO_ONE
                and value.type.distribution.kind == DistributionKind.AT_GROUP):
            return current_builder().push_at(self.resource, value.type.distribution.group, value)
        return super().push(value)

    def pop(
        self, *, select: IndexArg | None = None, phase: IndexArg | None = None,
        lane: IndexArg | None = None
    ) -> Value:
        if self.resource.meta_entries is not None:
            if select is None or phase is not None or lane is not None:
                raise BuildError("selected metadata requires pop(select=...), without phase/lane")
            return current_builder().meta_select_pop(self.resource, select)
        if select is not None:
            raise BuildError("pop(select=...) requires selected=True at setup")
        if self.resource.layout == MetaLayout.SHIFT_BROADCAST:
            if phase is None or lane is None:
                raise BuildError("SHIFT_BROADCAST pop requires phase and lane")
            return current_builder().meta_shift_pop(self.resource, phase, lane)
        if phase is not None or lane is not None:
            raise BuildError("phase/lane are only valid for SHIFT_BROADCAST")
        return super().pop()


class RegionWriter:
    """Select one local write port; this neither moves data nor permits pop."""

    __slots__ = ("resource", "group")

    def __init__(self, resource: ResourceDecl, group: IndexArg) -> None:
        self.resource, self.group = resource, as_expr(group)

    def push(self, value: Value) -> Operation:
        return current_builder().push_at(self.resource, self.group, value)


class ActLane(RegionWriter):
    """Single-lane activation view, suitable for a directed ST."""

    __slots__ = ()

    def pop(self) -> Value:
        return current_builder().pop_at(self.resource, self.group)


ActBuf = _ActBuf()
VpuBuf = _VpuBuf()
VpuStateReg = _VpuStateReg()
MetaBuf = _MetaBuf()
WkvBuf = _WkvBuf()
