"""Capabilities and storage ABI of the special-vpu implementation."""

from __future__ import annotations
from dataclasses import dataclass, replace

from ..backend.errors import LoweringError
from ..ir.nodes import Hardware
from ..ir.vpu import MAX_TOPK
from ..machine import CoreSkeleton, MoeMappingEngine
from ..models.model_inst import ModelConfig
from ..quantization import QuantSpec
from dataflow_image.schema import GDN_DIM, GDN_HISTORY_BYTES, GDN_MAX_VALUES
from ..layout import GeometrySpec, QuantProfile


@dataclass(frozen=True, slots=True)
class Target:
    context: int = 32768
    request: int = 512
    lm_chunk: int = 2048
    base: int = 0x10000
    quant: QuantSpec = QuantSpec()
    fa_max_dim: int = 256
    profile: QuantProfile = QuantProfile()
    pair_qk: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.quant, QuantSpec):
            raise TypeError("expected a QuantSpec")
        if not isinstance(self.profile, QuantProfile) or type(self.pair_qk) is not bool:
            raise TypeError("invalid static quantization profile or rotary order")
        if self.profile.wide_head and self.lm_chunk > 1024:
            raise ValueError("INT8 LM chunks cannot exceed 1024 columns")
        if self.fa_max_dim not in (256, 512):
            raise ValueError("FA capacity must match p_fa_max_dim=256 or 512")
        for value in (self.context, self.request, self.lm_chunk, self.base):
            if type(value) is not int or value <= 0:
                raise ValueError("invalid target dimension or DDR base")
        if self.request > 512 or self.lm_chunk % 64 or self.lm_chunk > 2048 or self.base % 4096:
            raise ValueError("request <= 512, 64-aligned LM chunk <= 2048 and page aligned base required")

    def bind(self, cfg: ModelConfig) -> Target:
        context = min(cfg.max_seq_len, self.context)
        return replace(self, context=context, request=min(context, self.request))

    @property
    def hardware(self) -> Hardware:
        return Hardware(m=4, bk=256, route_cap=self.request, route_topk_max=max(MoeMappingEngine().supported_topk))


@dataclass(frozen=True, slots=True)
class Geometry(GeometrySpec):
    """Scheduling constraints on top of the portable model geometry."""
    def activation(self, mixer_width: int, core: CoreSkeleton = CoreSkeleton()) -> int:
        """Choose the N2 output independently of the earlier N1 row.

        Prefer disjoint ranges. The down input may overwrite X only in the
        last UG tile. Align X to 512 for complete scale-transfer groups.
        """
        if self.experts or self.inter <= max(mixer_width, core.addressable_act - mixer_width - self.hidden):
            return mixer_width
        return max(0, core.addressable_act - self.hidden) // 512 * 512

    def mid(self, x: int, width: int, core: CoreSkeleton = CoreSkeleton()) -> int:
        return x + self.hidden if self.experts or (width > x and x + self.hidden + width <= core.addressable_act) else 0

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> Geometry:
        # No registry names or checkpoint paths participate in instruction selection.
        experts = getattr(cfg, "num_experts", 0)
        inter = getattr(cfg, "moe_intermediate_size" if experts else "intermediate_size")
        keys = getattr(cfg, "linear_num_key_heads", 0)
        return cls(
            cfg.num_layers,
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.rope_dim,
            getattr(cfg, "full_attention_interval", 1),
            keys,
            getattr(cfg, "linear_num_value_heads", 0),
            cfg.attn_gate,
            experts,
            inter,
            getattr(cfg, "shared_expert_intermediate_size", 0),
            getattr(cfg, "tie_word_embeddings", False),
            norm=cfg.norm,
            topk=getattr(cfg, "num_experts_per_token", MAX_TOPK),
            key_dim=getattr(cfg, "linear_key_head_dim", GDN_DIM),
            value_dim=getattr(cfg, "linear_value_head_dim", GDN_DIM),
        )

    def act_requirements(self) -> tuple[tuple[int, str], ...]:
        """Lower bounds before binding X and the FFN scratch to a candidate."""
        h, physical = self.hidden, self.physical
        limits = [(self.wo + h + 6*self.head, "ActBuf Wo + X + 2Q + P")]
        if self.keys:
            limits.append((physical.out_k + h + 4*(GDN_HISTORY_BYTES // 2), "GDN grouped projections or history"))
        mixer = max(self.wo, physical.out_k)
        if self.experts:
            limits.append((mixer + h + max(self.inter, self.shared), "MoE mid above X"))
        else:
            # Only the final UG tile may overwrite X. X can be moved above
            # the live prefix, aligned to a complete DMA scale group.
            tile = max(1, self.ug_tile)
            prefix = (self.inter - 1) // tile * tile
            minimum = max(self.inter, h + (prefix + 511)//512*512)
            limits.append((minimum, f"FFN I={self.inter} needs a segmented down input"))
        return tuple(limits)

    def residency_constraints(self, core: CoreSkeleton = CoreSkeleton()) -> tuple[str, ...]:
        """Current single-row placement limits, independent of the operator contracts."""
        issues = []
        if self.hidden not in (512, 1024, 2048):
            issues.append(
                f"H={self.hidden} needs a new residual/scratch or non-power-of-two LD layout (VRF_H capacity 2048)"
            )
        for required, reason in self.act_requirements():
            if required > core.act_elements:
                issues.append(f"{reason} (ActBuf needs {required}, got {core.act_elements})")
            elif required > core.addressable_act:
                issues.append(f"{reason} (ActBuf needs {required}, exceeds 13-bit ACT_RANGE)")
        return tuple(issues)

    def constraints(self, cfg: ModelConfig, target: Target) -> tuple[str, ...]:
        return self.residency_constraints() + self.operator_constraints(cfg, target)

    def operator_constraints(self, cfg: ModelConfig, target: Target) -> tuple[str, ...]:
        issues = []
        h = self.hidden
        physical = self.physical
        if self.head not in (128, 256, 512) or self.rotation % 64:
            issues.append("FA requires head dimension 128/256/512 and whole RoPE groups")
        if self.head > target.fa_max_dim:
            issues.append(f"D={self.head} exceeds bitstream p_fa_max_dim={target.fa_max_dim}")
        if self.queries % (4 * self.kv):
            issues.append("GQA must comprise full four-lane decode tiles")
        if self.keys:
            if physical.values != 2 * self.keys:
                issues.append("LA requires two value heads per key head")
            if self.key_dim != GDN_DIM or self.value_dim != GDN_DIM:
                issues.append(f"LA requires {GDN_DIM}x{GDN_DIM} state matrices")
            if physical.values > GDN_MAX_VALUES or physical.values % 4:
                issues.append("GDN grouped projections or history exceed the current layout")
        # The mapper capability is checked separately against the selected
        # machine. Even a configurable mapper cannot change a fixed MAX opcode.
        if self.experts and (not MAX_TOPK <= self.experts <= 256 or self.topk != MAX_TOPK):
            issues.append(f"VPU MAX requires {MAX_TOPK}..256 experts and top-{MAX_TOPK}, "
                          f"got {self.experts} experts and top-{self.topk}")
        if self.experts and min(self.wo, physical.out_k or self.wo) < h:
            issues.append("MoE accumulator must fit below the activation row")
        if self.shared and self.shared % 128 or self.inter % 128:
            issues.append("split gate/up packs require complete pairs of 64-element groups")
        for n, wide in ((self.experts, target.profile.wide_router),
                        (self.vocab % target.lm_chunk, target.profile.wide_head),
                        (target.lm_chunk, target.profile.wide_head)):
            cols = 2 if wide else 4
            if n and (n % cols or (h // 64 * (n // cols)) % 16):
                issues.append(f"W{8 if wide else 4} K={h}, N={n} leaves an incomplete pack")
        # 256 * 257: one Flash command reaches 256 blocks of 256 keys, plus the causal tail.
        # The hand-written firmware lifted this by splitting a longer run (vpu_ops.h's
        # vpu_fa_run), which is what lets the board images run a 256K context; the schedules
        # compiled here still emit one command per run, so the limit is theirs until
        # machine.instructions.flash learns the same split.
        if self.vocab > 1 << 24 or target.context > 256 * 257 or self.layers > 65535:
            issues.append("vocabulary, context or layer count exceeds the control ABI")
        if target.quant != QuantSpec():
            issues.append("the selected quantization has no matching special-vpu template")
        return tuple(dict.fromkeys(issues))

    def require(self, cfg: ModelConfig, target: Target) -> None:
        problems = self.constraints(cfg, target)
        if problems:
            raise LoweringError("; ".join(problems))
