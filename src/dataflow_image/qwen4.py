"""Qwen4 calibration and storage roles. No inference about board placement."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import re
from typing import Iterable

TEXT = "model.language_model."
QSA = ".self_attn.indexer.index_qk_proj.weight"
GROUP = 64
MTP_PROFILES = ("backbone", "legacy-mixed")
MTP_INT8 = frozenset({
    "mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.layers.0.mlp.gate.weight",
})


class Qwen4Role(Enum):
    """The exported qwen4_g64 artifact stores FP16 group scales."""

    INT4_GPTQ = ("int4_gptq", "W4G64")
    INT8_RTN = ("int8_rtn", "W8G64")
    INT8_GPTQ = ("int8_gptq", "W8G64")
    ORIGINAL = ("original", "original")
    PLE_DDR = ("ple_ddr", "ple_ddr")

    @property
    def mode(self) -> str:
        return self.value[0]

    @property
    def storage(self) -> str:
        return self.value[1]


@dataclass(frozen=True)
class Qwen4QuantProfile:
    mtp_profile: str = "backbone"

    def __post_init__(self) -> None:
        if self.mtp_profile not in MTP_PROFILES:
            raise ValueError(f"Unknown Qwen4 MTP profile {self.mtp_profile!r}")

    def role(self, key: str) -> Qwen4Role:
        if ".ple_embedding.ngram_embedding.shard_" in key:
            return Qwen4Role.PLE_DDR
        if self.mtp_profile == "legacy-mixed" and key in MTP_INT8:
            return Qwen4Role.INT8_GPTQ
        if key == "lm_head.weight" or key.endswith((".mlp.gate.weight", QSA)):
            return Qwen4Role.INT8_RTN
        if key.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            return Qwen4Role.INT4_GPTQ
        if key == "model.visual.patch_embed.proj.weight":
            return Qwen4Role.INT4_GPTQ
        if not key.endswith(".weight") or re.search(r"embed_tokens|pos_embed|norm|conv1d", key):
            return Qwen4Role.ORIGINAL
        if key.startswith((TEXT, "model.visual.", "mtp.")):
            return Qwen4Role.INT4_GPTQ
        raise ValueError(f"Unclassified tensor {key}")

    def classify(self, key: str) -> str:
        return self.role(key).mode

    def digest(self, keys: Iterable[str]) -> str:
        """Bind an export to the decisions for this checkpoint, even if mode counts coincide."""
        roles = {k: self.role(k).value for k in keys}
        doc = dict(mtp_profile=self.mtp_profile, group_size=GROUP, roles=roles)
        return sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
