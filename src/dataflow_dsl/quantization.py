"""Numerical intent at a dataflow boundary, independent of the next reader."""
from dataclasses import dataclass
from enum import Enum, auto


class Scale(Enum):
    STEP = auto()
    AMP = auto()


@dataclass(frozen=True, slots=True)
class DynamicInt:
    bits: int
    group: int
    scale: Scale

    def __post_init__(self) -> None:
        if type(self.bits) is not int or not 2 <= self.bits <= 32:
            raise ValueError("signed code width must be in [2,32]")
        if type(self.group) is not int or self.group <= 0:
            raise ValueError("quantization group must be positive")
        if not isinstance(self.scale, Scale):
            raise TypeError("scale must be a Scale member")


@dataclass(frozen=True, slots=True)
class FloatFormat:
    exponent: int
    fraction: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.exponent, self.fraction)):
            raise ValueError("expected positive exponent and fraction widths")


@dataclass(frozen=True, slots=True)
class QuantSpec:
    activation: DynamicInt = DynamicInt(14, 64, Scale.STEP)
    query: DynamicInt = DynamicInt(14, 64, Scale.STEP)
    key: DynamicInt = DynamicInt(8, 64, Scale.STEP)
    value: DynamicInt = DynamicInt(8, 64, Scale.AMP)
    partial_sum: FloatFormat = FloatFormat(6, 9)

    def __post_init__(self) -> None:
        for rule in (self.activation, self.query, self.key, self.value):
            if not isinstance(rule, DynamicInt):
                raise TypeError("expected a DynamicInt activation rule")
        if not isinstance(self.partial_sum, FloatFormat):
            raise TypeError("expected a FloatFormat for partial sums")
