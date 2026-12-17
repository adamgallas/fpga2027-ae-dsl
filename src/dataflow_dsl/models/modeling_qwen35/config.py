"""Qwen3.5 dense configuration; no shared model-config hierarchy."""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from ...layout import NormConvention


@dataclass(frozen=True, slots=True)
class Qwen35Config:
    name: str
    hidden_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int
    rms_norm_eps: float
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rotary_dim: int
    intermediate_size: int
    full_attention_interval: int = 4
    tie_word_embeddings: bool = False
    attn_gate: bool = True
    norm: NormConvention = NormConvention.ONE_PLUS
    family: ClassVar[str] = "qwen35"

    def __post_init__(self) -> None:
        if type(self.attn_gate) is not bool or not isinstance(self.norm, NormConvention):
            raise ValueError("invalid attention gate or normalization convention")
        for name in ("hidden_size", "num_layers", "num_q_heads", "num_kv_heads", "head_dim",
                     "vocab_size", "max_seq_len", "linear_num_key_heads", "linear_num_value_heads",
                     "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
                     "rotary_dim", "full_attention_interval", "intermediate_size",
                     ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{self.name}: {name} must be a positive integer")
        if (self.num_layers % self.full_attention_interval or self.full_attention_interval < 2):
            raise ValueError("Qwen3.5 requires complete groups ending with full attention")
        if self.linear_conv_kernel_dim != 4:
            raise ValueError("Qwen3.5 modeling requires a four-tap convolution")
        if self.num_q_heads % self.num_kv_heads:
            raise ValueError("Q heads must divide into KV groups")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("value heads must divide into key-head groups")
        if self.rotary_dim > self.head_dim or self.rotary_dim % 2:
            raise ValueError("rotary_dim must be even and no larger than head_dim")
        if not isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")

    @property
    def rope_dim(self) -> int:
        return self.rotary_dim

    @property
    def kv_group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def q_proj_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def num_full_layers(self) -> int:
        return self.num_layers // self.full_attention_interval

    @property
    def num_linear_layers(self) -> int:
        return self.num_layers - self.num_full_layers

    @property
    def linear_group_size(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @classmethod
    def qwen35_2b(cls) -> Qwen35Config:
        cfg = cls(
            name="qwen3.5-2b", hidden_size=2048, num_layers=24, num_q_heads=8, num_kv_heads=2,
            head_dim=256, vocab_size=248320, max_seq_len=262144, rms_norm_eps=1e-06, rotary_dim=64,
            tie_word_embeddings=True, linear_num_key_heads=16, linear_num_value_heads=16,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            intermediate_size=6144,
        )
        return cfg

    @classmethod
    def qwen35_4b(cls) -> Qwen35Config:
        cfg = cls(
            name="qwen3.5-4b", hidden_size=2560, num_layers=32, num_q_heads=16, num_kv_heads=4,
            head_dim=256, vocab_size=248320, max_seq_len=262144, rms_norm_eps=1e-06, rotary_dim=64,
            tie_word_embeddings=True, linear_num_key_heads=16, linear_num_value_heads=32,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            intermediate_size=9216,
        )
        return cfg

    @classmethod
    def qwen35_9b(cls) -> Qwen35Config:
        cfg = cls(
            name="qwen3.5-9b", hidden_size=4096, num_layers=32, num_q_heads=16, num_kv_heads=4,
            head_dim=256, vocab_size=248320, max_seq_len=262144, rms_norm_eps=1e-06, rotary_dim=64,
            tie_word_embeddings=False, linear_num_key_heads=16, linear_num_value_heads=32,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            intermediate_size=12288,
        )
        return cfg
