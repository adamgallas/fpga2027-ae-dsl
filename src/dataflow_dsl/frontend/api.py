"""Public frontend exports; hardware implementations live in hardware/."""

from ..ir.types import MetaLayout
from .arguments import IndexArg, ScalarArg, Shape, DramResource, ResourceTree
from .builder import BuildError
from .context import capture, current_builder
from .control import Control, Lane, hw, Tile, TileRange, range, tiles
from .program import ProgramFactory, semantic_program
from .hardware import gemm as Gemm, vpu as Vpu
from .hardware.dram import Dram
from .hardware.buffers import ActBuf, VpuBuf, VpuStateReg, MetaBuf, WkvBuf, ActRegion, VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter, MetaRegion, RegionWriter, ActLane
from .hardware.moe import Moe, MoeBatch, MoeRoutes
from .hardware.ring import Ring
from .ring_queue import RingQueue
from .selection import TopK, Sparse, WkvEntry

__all__ = [
    "ActBuf", "Control", "Dram", "Gemm", "Lane", "MetaBuf", "Moe", "Ring", "Vpu", "VpuBuf", "VpuStateReg",
    "WkvBuf", "capture", "current_builder", "hw", "range", "semantic_program", "tiles", "ActRegion",
    "VpuRegion", "StateRegRegion", "VpuSlot", "ScalarSlot", "SlotWriter", "MetaRegion", "RegionWriter", "ActLane", "MoeRoutes", "MoeBatch", "Tile", "TileRange",
    "ProgramFactory", "IndexArg", "ScalarArg", "Shape", "DramResource", "ResourceTree",
    "BuildError", "RingQueue", "TopK", "Sparse", "WkvEntry",
]
