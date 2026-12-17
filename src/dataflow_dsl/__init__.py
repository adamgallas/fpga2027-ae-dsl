"""Public DSL interfaces, semantic checking and debugging utilities."""
from .frontend.builder import BuildError, ProgramBuilder
from .ir.nodes import Hardware, SemanticProgram, VerificationReport
from .debug.printer import format_program, format_report
from .ir.validation import DecodeError
from .ir.functions import expand_program
from .debug.serialization import from_json, to_json
from .verification.checker import verify_semantics
from .frontend.resources import (
    ResourceArray, ResourceGroup, ResourceRef, ResourceSpec, Resources, actbuf,
    cache, dram, meta, metabuf, moe, rope, vpubuf, weight,
)
from .frontend.api import (
    ActBuf, Control, Dram, Gemm, Lane, MetaBuf, Moe, Ring, Vpu, VpuBuf, VpuStateReg, WkvBuf, hw, range,
    semantic_program, tiles,
)
from .frontend.api import (
    ActRegion, MetaRegion, MoeBatch, MoeRoutes, RegionWriter, ActLane, Tile, TileRange, VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter,
)
from .quantization import DynamicInt, FloatFormat, QuantSpec, Scale
from .ir.expr import Expr
from .ir.nodes import Value
from .frontend.selection import TopK, Sparse, TopKRegion, SparseRegion, WkvEntry
from .storage.cache import plan_cache_storage
from .frontend.syntax import semantic_helper

__all__ = [
    'DynamicInt', 'FloatFormat', 'QuantSpec', 'Scale',
    'ActBuf', 'Control', 'Dram', 'Gemm', 'Lane', 'MetaBuf', 'Moe', 'Ring', 'Vpu',
    'VpuBuf', 'VpuStateReg', 'WkvBuf', 'TopK', 'Sparse', 'hw', 'range', 'tiles',
    'semantic_program', 'semantic_helper',
    'ActRegion', 'VpuRegion', 'StateRegRegion', 'VpuSlot', 'ScalarSlot', 'SlotWriter', 'MetaRegion', 'RegionWriter', 'ActLane', 'MoeRoutes', 'MoeBatch',
    'TopKRegion', 'SparseRegion', 'WkvEntry', 'Tile', 'TileRange',
    'ResourceArray', 'ResourceGroup', 'ResourceRef', 'ResourceSpec',
    'Resources', 'actbuf', 'cache', 'dram', 'meta', 'metabuf', 'moe', 'rope', 'vpubuf', 'weight',
    'Hardware', 'BuildError', 'ProgramBuilder', 'SemanticProgram', 'VerificationReport',
    'Expr', 'Value', 'verify_semantics', 'plan_cache_storage', 'expand_program',
    'format_program', 'format_report', 'DecodeError', 'from_json', 'to_json',
]
