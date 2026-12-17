"""Runtime control expressions and structured temporal iteration."""
from __future__ import annotations
from collections.abc import Iterable, Iterator
from typing import Any, Generic, TypeVar, overload
from ..ir.expr import Expr, ScalarType, as_expr, ceil_div, minimum
from ..ir.nodes import Value
from ..ir.control import ControlSequence, positions
from .arguments import IndexArg
from .builder import BuildError, _LoopCapture
from .context import current_builder
from .syntax import RuntimeCondition
from .hardware.buffers import ActRegion, StateRegRegion, ScalarSlot

RegionTuple = tuple[ActRegion | StateRegRegion | ScalarSlot, ...]
LoopCarry = Value | RegionTuple
CarryT = TypeVar('CarryT', bound=LoopCarry)
RegionCarryT = TypeVar('RegionCarryT', bound=RegionTuple)


class _Hardware:

    @property
    def m(self) -> int:
        return current_builder().hardware.m

    @property
    def bk(self) -> int:
        return current_builder().hardware.bk

    @property
    def route_cap(self) -> int:
        return current_builder().hardware.route_cap

    @property
    def route_topk_max(self) -> int:
        return current_builder().hardware.route_topk_max


class _Lane:

    @property
    def index(self) -> Expr:
        """The local group number, usable in supported Ring routing ports."""
        return Expr("lane_index", ScalarType.INDEX)

    @property
    def first(self) -> Expr:
        return as_expr(1)

    @property
    def all(self) -> Expr:
        return as_expr(self._m())

    def prefix(self, extent: IndexArg) -> Expr:
        return as_expr(extent)

    @staticmethod
    def _m() -> int:
        return current_builder().hardware.m


class _Control:

    def param(
        self, *, type: ScalarType = ScalarType.INDEX, lower: int | None = None,
        upper: int | None = None,
    ) -> Expr:
        return current_builder().param(type=type, lower=lower, upper=upper)

    def static(self, predicate: bool) -> bool:
        """Select a model fragment at capture time. This never emits a runtime branch."""
        raise BuildError("Control.static is only valid as an if condition during capture")

    def when(self, predicate: Expr | bool) -> RuntimeCondition:
        return RuntimeCondition(predicate)

    def require(self, predicate: Expr | bool) -> None:
        """Declare a host precondition, checked symbolically rather than emitted."""
        value = as_expr(predicate)
        if value.type != ScalarType.BOOL:
            raise BuildError('Control.require expects a boolean control expression')
        current_builder().require(value)

    def positions(self, begin: IndexArg, end: IndexArg) -> ControlSequence:
        value = current_builder().positions(begin, end)
        return positions(value, begin, end)


class Tile(Generic[CarryT]):
    """The symbolic handle yielded by ``for blk in tiles(...)``."""

    __slots__ = ("_cursor", "_begin_expr", "_end_expr", "step", "has_bounds", "_capture")

    def __init__(
        self, index: Expr, begin: Expr, end: Expr, step: int | Expr, *, has_bounds: bool,
        capture: _LoopCapture,
    ) -> None:
        self._cursor = index
        self._begin_expr = begin
        self._end_expr = end
        self.step = step
        self.has_bounds = has_bounds
        self._capture = capture

    def emit(self, flow: CarryT) -> CarryT:
        return self._capture.emit(flow)

    @property
    def input(self) -> CarryT:
        if self._capture.input is None:
            raise BuildError("loop input requires tiles(..., carry=flow)")
        return self._capture.input

    @property
    def result(self) -> CarryT:
        if not self._capture.export:
            raise BuildError("this carry loop does not export a result")
        if self._capture.result is None:
            raise BuildError("loop result is undefined; every structured loop must emit once")
        return self._capture.result

    @property
    def index(self) -> Expr:
        return (self._cursor - self._begin_expr) // self.step

    @property
    def begin(self) -> Expr:
        if not self.has_bounds:
            raise BuildError("tiles(n) has no begin/end range; use blk.index")
        return self._cursor

    @property
    def end(self) -> Expr:
        if not self.has_bounds:
            raise BuildError("tiles(n) has no begin/end range; use blk.index")
        return minimum(self._cursor + self.step, self._end_expr)

    @property
    def extent(self) -> Expr:
        if not self.has_bounds:
            raise BuildError("tiles(n) has no per-tile extent; use walk.count")
        return self.end - self.begin

    @property
    def first(self) -> Expr:
        return (self._cursor == self._begin_expr)

    @property
    def last(self) -> Expr:
        if not self.has_bounds:
            return (self._cursor == self._end_expr - 1)
        return (self.end == self._end_expr)

    @property
    def not_first(self) -> Expr:
        return (self._cursor != self._begin_expr)

    @property
    def not_last(self) -> Expr:
        if not self.has_bounds:
            return (self._cursor != self._end_expr - 1)
        return (self.end != self._end_expr)


class TileRange(Generic[CarryT]):
    """A block-walk descriptor consumed structurally by the AST frontend."""

    __slots__ = ("begin_expr", "end_expr", "step", "count_expr", "has_bounds", "carry", "export")

    def __init__(
        self, begin: IndexArg, end: IndexArg | None = None, step: IndexArg = 1, *,
        carry: CarryT | None = None, export: bool = True,
    ) -> None:
        if not export and carry is None:
            raise BuildError("export=False requires a carry input")
        self.carry = carry
        self.export = export
        if end is None:
            self.begin_expr = as_expr(0)
            self.end_expr = as_expr(begin)
            self.step = as_expr(1)
            self.count_expr = as_expr(begin)
            self.has_bounds = False
        else:
            self.begin_expr = as_expr(begin)
            self.end_expr = as_expr(end)
            self.step = as_expr(step)
            self.count_expr = ceil_div(self.end_expr - self.begin_expr, self.step)
            self.has_bounds = True

    @property
    def count(self) -> Expr:
        return self.count_expr

    def __iter__(self) -> Iterator[Tile[CarryT]]:
        raise BuildError(
            "tiles must be consumed by the AST frontend; use the direct builder API outside a program"
        )


def range(begin: IndexArg, end: IndexArg | None = None, step: IndexArg = 1) -> Iterable[Expr]:
    """Structured temporal range; resolved by identity by the AST frontend."""
    raise BuildError(
        "DSL range must be consumed by the AST frontend; use ProgramBuilder.range for direct construction"
    )


@overload
def tiles(*args: IndexArg, carry: RegionCarryT, export: bool = True) -> TileRange[RegionCarryT]: ...


@overload
def tiles(*args: IndexArg, carry: Value | None = None, export: bool = True) -> TileRange[Value]: ...


def tiles(*args: IndexArg, carry: LoopCarry | None = None, export: bool = True) -> TileRange[Any]:
    """Return a symbolic block walk for ``for blk in tiles(...)``.

    ``tiles(begin, end, step)`` exposes ``begin/end/extent/index`` on ``blk``;
    ``tiles(n)`` exposes only ``index``.  The walk itself performs no transfer
    and allocates no storage. ``export=False`` requires ``carry`` and only
    connects nonterminal yields to the next input; no final result exists.
    """
    if len(args) == 1:
        return TileRange(args[0], carry=carry, export=export)
    if len(args) == 3:
        return TileRange(*args, carry=carry, export=export)
    raise TypeError("tiles expects (n) or (begin, end, step)")


hw = _Hardware()
Lane = _Lane()
Control = _Control()
