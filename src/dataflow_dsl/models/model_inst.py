"""Named model configurations and builders."""

from __future__ import annotations

from ..ir.nodes import Hardware, SemanticProgram
from ..quantization import QuantSpec
from .modeling_qwen3 import functions as qwen3
from .modeling_qwen3.config import Qwen3Config
from .modeling_qwen3moe import functions as qwen3_moe
from .modeling_qwen3moe.config import Qwen3MoEConfig
from .modeling_qwen35 import functions as qwen35
from .modeling_qwen35.config import Qwen35Config
from .modeling_qwen35_moe import functions as qwen35_moe
from .modeling_qwen35_moe.config import Qwen35MoEConfig
from .program import ModelProgram


ModelConfig = Qwen3Config | Qwen3MoEConfig | Qwen35Config | Qwen35MoEConfig

CONFIGS: dict[str, ModelConfig] = {
    "qwen3.5-2b": Qwen35Config.qwen35_2b(),
    "qwen3.5-4b": Qwen35Config.qwen35_4b(),
    "qwen3.5-9b": Qwen35Config.qwen35_9b(),
    "qwen3.5-35b-a3b": Qwen35MoEConfig.qwen35_35b_a3b(),
    "qwen3-4b": Qwen3Config.qwen3_4b(),
    "qwen3-8b": Qwen3Config.qwen3_8b(),
    "qwen3-30b-a3b": Qwen3MoEConfig.qwen3_30b_a3b(),
}


def list_models() -> list[str]:
    return sorted(CONFIGS)


def config(name: str) -> ModelConfig:
    try:
        return CONFIGS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(list_models())}") from None


def build(
    model: str | ModelConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> ModelProgram:
    """Build a model program containing named decode and prefill entries."""
    cfg = config(model) if isinstance(model, str) else model
    if isinstance(cfg, Qwen35Config):
        return qwen35.build_qwen35(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen35MoEConfig):
        return qwen35_moe.build_qwen35_moe(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3Config):
        return qwen3.build_qwen3(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3MoEConfig):
        return qwen3_moe.build_qwen3_moe(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    raise KeyError(f"no builder for {type(cfg).__name__}")


def build_decode(
    model: str | ModelConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    """Build and select the model's explicit ``decode`` entry."""
    cfg = config(model) if isinstance(model, str) else model
    if isinstance(cfg, Qwen35Config):
        return qwen35.build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen35MoEConfig):
        return qwen35_moe.build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3Config):
        return qwen3.build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3MoEConfig):
        return qwen3_moe.build_decode_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    raise KeyError(f"no decode builder for {type(cfg).__name__}")


def build_prefill(
    model: str | ModelConfig, *, m: int = 8, bk: int = 64, hardware: Hardware | None = None,
    quant: QuantSpec = QuantSpec(),
) -> SemanticProgram:
    """Build and select the model's explicit ``prefill`` entry."""
    cfg = config(model) if isinstance(model, str) else model
    if isinstance(cfg, Qwen35Config):
        return qwen35.build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen35MoEConfig):
        return qwen35_moe.build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3Config):
        return qwen3.build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    if isinstance(cfg, Qwen3MoEConfig):
        return qwen3_moe.build_prefill_program(cfg, m=m, bk=bk, hardware=hardware, quant=quant)
    raise KeyError(f"no prefill builder for {type(cfg).__name__}")


__all__ = [
    "CONFIGS", "ModelConfig", "ModelProgram", "build", "build_decode", "build_prefill", "config", "list_models",
]
