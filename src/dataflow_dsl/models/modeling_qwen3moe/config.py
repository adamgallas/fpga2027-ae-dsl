"""Qwen3 MoE configuration, independent of dense Qwen3."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from ...layout import NormConvention


@dataclass(frozen=True, slots=True)
class Qwen3MoEConfig:
    name: str
    hidden_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    max_seq_len: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_token: int
    shared_expert_intermediate_size: int = 0
    attn_gate: bool = False
    norm: NormConvention = NormConvention.STANDARD
    rotary_dim: int | None = None
    family: ClassVar[str] = "qwen3-moe"

    def __post_init__(self) -> None:
        if type(self.attn_gate) is not bool or not isinstance(self.norm, NormConvention):
            raise ValueError("invalid attention gate or normalization convention")
        width = self.shared_expert_intermediate_size
        if type(width) is not int or width < 0:
            raise ValueError("shared_expert_intermediate_size must be a nonnegative integer")
        for field_name in ('hidden_size', 'num_layers', 'num_q_heads', 'num_kv_heads', 'head_dim',
                           'vocab_size', 'max_seq_len', 'moe_intermediate_size', 'num_experts',
                           'num_experts_per_token',
                           ):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{self.name}: {field_name} must be a positive integer")
        if self.num_q_heads % self.num_kv_heads:
            raise ValueError(f"{self.name}: q heads must divide evenly into KV heads")
        if self.head_dim % 2:
            raise ValueError(f"{self.name}: head_dim must be even for RoPE")
        if self.rotary_dim is not None and (type(self.rotary_dim) is not int or
                                            not 0 < self.rotary_dim <= self.head_dim or self.rotary_dim % 2):
            raise ValueError("rotary_dim must be even, positive and no larger than head_dim")
        if not isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError(f"{self.name}: rms_norm_eps must be positive and finite")
        if self.num_experts_per_token > self.num_experts:
            raise ValueError(f"{self.name}: top-k cannot exceed the expert count")

    @property
    def rope_dim(self) -> int:
        return self.rotary_dim or self.head_dim

    @property
    def q_proj_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @classmethod
    def qwen3_30b_a3b(cls) -> Qwen3MoEConfig:
        cfg = cls(
            name="qwen3-30b-a3b", vocab_size=151936, hidden_size=2048, num_layers=48,
            num_q_heads=32, num_kv_heads=4, head_dim=128, moe_intermediate_size=768,
            num_experts=128, num_experts_per_token=8, rms_norm_eps=1e-6, max_seq_len=40960,
        )
        return cfg


__all__ = ["Qwen3MoEConfig"]
