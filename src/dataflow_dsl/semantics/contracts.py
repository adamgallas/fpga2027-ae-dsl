"""Operation definitions shared by construction and independent verification."""
from dataclasses import dataclass
from enum import StrEnum
from collections.abc import Callable, Mapping
from typing import Any
from ..ir.nodes import ResourceDecl
from ..ir.types import ValueType


class OpCategory(StrEnum):
    CONTROL = 'control'
    TRANSFER = 'transfer'
    PRIMITIVE = 'primitive'
    KERNEL = 'kernel'


class OperandPolicy(StrEnum):
    RESOURCE = 'resource'
    PRIMARY = 'primary'
    LOCAL = 'local'
    LOCAL_INDEXED = 'local_indexed'
    MLU = 'mlu'
    GDN = 'gdn'
    GEMM = 'gemm'


@dataclass(frozen=True)
class InferenceContext:
    resources: Mapping[str, ResourceDecl]
    shapes: Mapping[str, tuple]
    rhs_type: ValueType | None = None
    ring_type: ValueType | None = None
    local_group: Any = None


@dataclass(frozen=True)
class OpContract:
    attrs: type
    inputs: int | tuple[int, ...]
    outputs: int
    infer: Callable
    effects: Callable
    validate: Callable | None = None
    operands: OperandPolicy = OperandPolicy.RESOURCE
    category: OpCategory = OpCategory.CONTROL

    def accepts_inputs(self, count: int) -> bool:
        if isinstance(self.inputs, tuple):
            return count in self.inputs
        return self.inputs < 0 or count == self.inputs

    def output_count(self, attrs) -> int:
        return len(attrs.sizes) if self.outputs == -1 else self.outputs
