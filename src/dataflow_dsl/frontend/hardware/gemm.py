"""GEMM operand bindings."""
from ...ir.nodes import Value
from ..context import current_builder


def dot(lhs: Value, rhs: Value) -> Value:
    return current_builder().emit("gemm.dot", inputs=(lhs, rhs))


def axpy(lhs: Value, rhs: Value) -> Value:
    return current_builder().emit("gemm.axpy", inputs=(lhs, rhs))


__all__ = ["dot", "axpy"]
