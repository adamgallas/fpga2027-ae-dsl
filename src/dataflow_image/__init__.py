"""Lightweight compiler image ABI. NumPy is loaded only by the image builder."""
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .builder import ImageBuilder

from .schema import (
    GeometrySpec, ImageLayoutPlan, NormConvention, RotarySpan, Leaf, QuantProfile, Record, Region, Section, TensorRef,
    align, narrow, wbytes,
)
from .mtp import MtpLayout

__all__ = [
    "GeometrySpec", "ImageLayoutPlan", "NormConvention", "RotarySpan", "Leaf", "QuantProfile", "Record", "Region",
    "Section", "TensorRef", "align", "narrow", "wbytes", "MtpLayout", "ImageBuilder",
]


def __getattr__(name: str) -> Any:
    if name == "ImageBuilder":
        from .builder import ImageBuilder
        return ImageBuilder
    raise AttributeError(name)
