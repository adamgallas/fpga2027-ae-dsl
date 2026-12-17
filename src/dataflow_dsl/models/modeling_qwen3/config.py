"""Qwen3 dense configuration, independent of other models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from ...layout import NormConvention


@dataclass(frozen=True, slots=True)
class Qwen3Config:
    name: str
    hidden_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    max_seq_len: int
    intermediate_size: int
    attn_gate: bool = False
    norm: NormConvention = NormConvention.STANDARD
    rotary_dim: int | None = None
    family: ClassVar[str] = "qwen3"

    def __post_init__(self) -> None:
        if type(self.attn_gate) is not bool or not isinstance(self.norm, NormConvention):
            raise ValueError("invalid attention gate or normalization convention")
        for field_name in ('hidden_size', 'num_layers', 'num_q_heads', 'num_kv_heads', 'head_dim',
                           'vocab_size', 'max_seq_len', 'intermediate_size',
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
    def qwen3_4b(cls) -> Qwen3Config:
        cfg = cls(
            name="qwen3-4b", vocab_size=151936, hidden_size=2560, num_layers=36, num_q_heads=32,
            num_kv_heads=8, head_dim=128, intermediate_size=9728, rms_norm_eps=1e-6,
            max_seq_len=40960,
        )
        return cfg

    @classmethod
    def qwen3_8b(cls) -> Qwen3Config:
        cfg = cls(
            name="qwen3-8b", vocab_size=151936, hidden_size=4096, num_layers=36, num_q_heads=32,
            num_kv_heads=8, head_dim=128, intermediate_size=12288, rms_norm_eps=1e-6,
            max_seq_len=40960,
        )
        return cfg


__all__ = ["Qwen3Config"]
