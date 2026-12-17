"""Boundary from resolved TileIR to the portable image ABI."""
from __future__ import annotations

from ..layout import ImageLayoutPlan, align, narrow as _narrow, wbytes
from ..backend.errors import LoweringError
from ..ir.tile import TileIR
from .target import Geometry, Target

__all__ = ["ImageLayoutPlan", "align", "narrow", "wbytes", "lower_layout", "model_defines"]


def narrow(k: int, n: int) -> tuple[int, int]:
    try:
        return _narrow(k, n)
    except ValueError as e:
        raise LoweringError(str(e)) from e


def lower_layout(g: Geometry, t: Target, tiles: TileIR, machine_sha256: str) -> ImageLayoutPlan:
    widths = {e.i: e.tile for e in tiles.experts}
    try:
        return ImageLayoutPlan.model(g, t, ug_tile=widths[g.inter],
                                     shared_tile=widths.get(g.shared, 0), machine_sha256=machine_sha256)
    except ValueError as e:
        raise LoweringError(str(e)) from e


def model_defines(g: Geometry, t: Target) -> tuple[tuple[str, int], ...]:
    from dataflow_image.header import defines
    return defines(g.physical, t.context, t.request, t.lm_chunk, t.base)
