"""Local VPU operands. Physical register assignment belongs to the target."""
from ....ir.nodes import Value
from ....ir.types import DType, Space
from ...arguments import IndexArg, Shape
from ...context import current_builder
from ..buffers import ScalarSlot, VpuSlot


def hold(value: Value) -> Value:
    """Name a live wire as a reusable, immutable local operand."""
    return current_builder().hold(value)


def slot(
    *, lane: IndexArg | None = None, shape: Shape | None = None, dtype: DType = DType.F32
) -> VpuSlot:
    """Allocate mutable local storage. A whole write can infer lane and shape."""
    return VpuSlot(current_builder().setup_region(Space.VPU, lanes=lane, shape=shape, dtype=dtype))


def scalar_slot(*, lane: IndexArg | None = None, dtype: DType = DType.F32) -> ScalarSlot:
    """Allocate one mutable scalar per participating lane."""
    return ScalarSlot(current_builder().setup_region(Space.VPU_STATE_REG, lanes=lane, shape=(1,), dtype=dtype))
