"""Executable and exploratory accelerator configurations."""
from .core import CoreSkeleton, DmaInterface, FpgaResourceCost, PlatformProfile, PROFILES, WeightFormat
from .instances import Capability, MachineInstance, MachineSpec, Requirements, check, requirements_for
from .plugins import (
    DmaStreamSpec, Engine, EnginePluginSpec, FlashAttnEngine, LanePort, LinearAttnEngine, MoeMappingEngine,
    OptionalEngines, SparseSelectorEngine, SyncEventSpec, validate_plugins,
)
from .vpu_features import (
    AccModeCap, EdgeCap, InputModCap, RrTargetCap, SfuBank, TemplateRecord, VpuMicroFeatures,
)
from .rules import (
    CapabilityGap, Equivalence, LoweringRule, Operation, Operator, QuantPolicy, Selection, Strategy, select,
)
from .codegen import emit_glue
from .variant import parse_variant, read_variant, variant_json, write_variant

__all__ = [
    "AccModeCap", "Capability", "CapabilityGap", "CoreSkeleton", "DmaInterface", "DmaStreamSpec", "EdgeCap",
    "Engine", "EnginePluginSpec", "Equivalence", "FlashAttnEngine", "FpgaResourceCost", "InputModCap",
    "LanePort", "LinearAttnEngine", "LoweringRule", "MachineInstance", "MachineSpec", "MoeMappingEngine",
    "Operation", "Operator", "OptionalEngines", "PROFILES", "PlatformProfile", "QuantPolicy", "Requirements",
    "RrTargetCap", "Selection", "SfuBank", "SparseSelectorEngine", "Strategy", "SyncEventSpec", "TemplateRecord",
    "VpuMicroFeatures", "WeightFormat", "check", "emit_glue", "parse_variant", "read_variant", "requirements_for",
    "select", "validate_plugins", "variant_json", "write_variant",
]
