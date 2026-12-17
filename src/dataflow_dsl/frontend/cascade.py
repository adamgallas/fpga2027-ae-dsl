"""Capture handle for the uniform state update template on the forward ring."""

from __future__ import annotations
from typing import TYPE_CHECKING
from ..ir.nodes import Operation, CascadeForwardAttrs, Value

if TYPE_CHECKING:
    from .builder import ProgramBuilder


class CascadeCapture:
    def __init__(
        self,
        builder: ProgramBuilder,
        id: str,
        state: Value,
        result: Value,
    ) -> None:
        self.builder, self.id = builder, id
        self.state, self._result = state, result

    @property
    def input(self) -> Value:
        from .builder import BuildError
        raise BuildError("a DMA-driven cascade has only cascade.state; local operands must be holds")

    def forward(self, state: Value) -> Operation:
        return self.builder.emit("ring.forward", CascadeForwardAttrs(self.id), (state,))

    def pop(self) -> Value:
        """Bind the terminal flow; this does not replay or buffer the state."""
        return self._result
