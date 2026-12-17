"""Template wiring and encoding, including the two legacy VEC extension selectors.

The current hardware consumes 32-bit words. Wider template IDs are candidate
ABIs with a wider VEC word. They must never be silently truncated for RV32.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256

from ..ir.cmd import Value
from ..ir.vpu import AccMode, C, Dst, P, Q, Template, Vec
from .core import FpgaResourceCost


class SfuBank(StrEnum):
    SIGMOID = "sigmoid"
    SOFTPLUS = "softplus"
    DECAY = "decay"
    GELU_TANH = "gelu_tanh"
    GELU_ERF = "gelu_erf"
    SQRTSOFTPLUS = "sqrtsoftplus"


class AccModeCap(StrEnum):
    UNSIGNED_BASE = "unsigned_base"
    SIGNED_SUM = "signed_sum"
    SEGMENTED_ACC = "segmented_acc"
    DECAY_NO_ACC = "decay_no_acc"


class InputModCap(StrEnum):
    P_RELU = "p_relu"
    P_CLAMP_ASYM = "p_clamp_asym"
    FUSED_LN_NORM = "fused_ln_norm"


class RrTargetCap(StrEnum):
    SCALAR_QUANT = "scalar_quant"
    VRF_VECTOR = "vrf_vector"


class EdgeCap(StrEnum):
    VRF_TO_FA_QK = "vrf_to_fa_qk"
    FA_O_TO_VRF = "fa_o_to_vrf"
    VRF_TO_INDEX_PORT = "vrf_to_index_port"


type Feature = SfuBank | AccModeCap | InputModCap | RrTargetCap | EdgeCap

_BASE = frozenset((SfuBank.SIGMOID, SfuBank.SOFTPLUS, SfuBank.DECAY))
_GELU = frozenset((SfuBank.GELU_TANH, SfuBank.GELU_ERF))
# vpu_lane_pkg.sv: entrance sample -> unit tap. None means no wire to that unit.
_WB = (7, 7, 7, 7, 5, 5, 5, 12, 12, 4, 4, 9, 9, 9, 14, 7)
_ACC = {Template.NORM: 5, Template.SFU_DECAY: 4, Template.SILU_L2: 14}
_MAX = {Template.PASS: 0, Template.MUL_C: 5, Template.MUL_Q: 5, Template.NORM: 5,
        Template.ROPE: 12, Template.UG: 14}


@dataclass(frozen=True, slots=True)
class TemplateRecord:
    name: str
    code: int
    wb_cycles: int
    acc_cycles: int | None = None
    max_cycles: int | None = None
    selector_mask: int = 0
    selector_value: int = 0
    inputs: int | None = None  # {need_p, need_q, need_c}
    pair_mode: int = 0        # scalar, one issue per pair, two issues per pair

    @property
    def opcode(self) -> int:
        return self.code << 25 | self.selector_value


_BASE_TABLE = tuple(
    TemplateRecord(
        t.name, int(t), _WB[t], _ACC.get(t), _MAX.get(t),
        inputs=t.needs_p << 2 | t.needs_q << 1 | t.needs_c,
        pair_mode=1 if t == Template.UG else 2 if t == Template.ROPE else 0,
    ) for t in Template
)
_LEGACY = {
    # h_src_c[1] selects GELU. h_src_c[0] chooses tanh or erf.
    SfuBank.GELU_TANH: TemplateRecord("GELU_TANH", Template.SILU, 9, None, 9, 3 << 8, 2 << 8, inputs=4),
    SfuBank.GELU_ERF: TemplateRecord("GELU_ERF", Template.SILU, 9, None, 9, 3 << 8, 3 << 8, inputs=4),
    AccModeCap.SIGNED_SUM: TemplateRecord("SIGNED_SUM", Template.NORM, 5, 5, None, 0x318, 0x318, inputs=4),
}
# Latencies for proposed modes are analytic estimates until a lane implements them.
_CANDIDATE_LATENCY: dict[Feature, int] = {
    SfuBank.SQRTSOFTPLUS: 4, AccModeCap.DECAY_NO_ACC: 4, AccModeCap.SEGMENTED_ACC: 5,
    InputModCap.P_RELU: 12, InputModCap.P_CLAMP_ASYM: 14, InputModCap.FUSED_LN_NORM: 17,
    RrTargetCap.VRF_VECTOR: 14, EdgeCap.VRF_TO_FA_QK: 1, EdgeCap.FA_O_TO_VRF: 1,
    EdgeCap.VRF_TO_INDEX_PORT: 1,
}


@dataclass(frozen=True, slots=True)
class VpuMicroFeatures:
    sfu_banks: frozenset[SfuBank] = _BASE
    acc_modes: frozenset[AccModeCap] = frozenset((AccModeCap.UNSIGNED_BASE,))
    input_mods: frozenset[InputModCap] = frozenset()
    rr_targets: frozenset[RrTargetCap] = frozenset((RrTargetCap.SCALAR_QUANT,))
    datapath_edges: frozenset[EdgeCap] = frozenset()
    template_id_bits: int = 4

    def __post_init__(self) -> None:
        for items, kind in ((self.sfu_banks, SfuBank), (self.acc_modes, AccModeCap),
                            (self.input_mods, InputModCap), (self.rr_targets, RrTargetCap),
                            (self.datapath_edges, EdgeCap)):
            if not isinstance(items, frozenset) or any(not isinstance(x, kind) for x in items):
                raise TypeError(f"expected frozenset[{kind.__name__}]")
        if not (_BASE <= self.sfu_banks and AccModeCap.UNSIGNED_BASE in self.acc_modes
                and RrTargetCap.SCALAR_QUANT in self.rr_targets):
            raise ValueError("base VPU capability removed")
        if InputModCap.FUSED_LN_NORM in self.input_mods and AccModeCap.SIGNED_SUM not in self.acc_modes:
            raise ValueError("fused LayerNorm requires signed accumulation")
        if type(self.template_id_bits) is not int or self.template_id_bits not in (4, 5, 6):
            raise ValueError("template ID width must be 4, 5 or 6")
        if self.template_id_bits == 4 and self.extensions - _LEGACY.keys():
            raise ValueError("legacy VEC table is full, select a wider candidate ABI")

    @property
    def extensions(self) -> frozenset[Feature]:
        return frozenset((*self.sfu_banks.difference(_BASE),
                          *self.acc_modes.difference((AccModeCap.UNSIGNED_BASE,)),
                          *self.input_mods, *self.rr_targets.difference((RrTargetCap.SCALAR_QUANT,)),
                          *self.datapath_edges))

    @property
    @lru_cache(maxsize=128)
    def templates(self) -> tuple[TemplateRecord, ...]:
        if not self.extensions:
            return _BASE_TABLE
        extras: list[TemplateRecord] = []
        for feature in sorted(self.extensions, key=lambda f: f.value):
            old = _LEGACY.get(feature)
            if self.template_id_bits == 4 and old:
                extras.append(old)
                continue
            code = len(_BASE_TABLE) + len(extras)
            if code >= 1 << self.template_id_bits:
                raise ValueError("VEC template table overflow")
            extras.append(TemplateRecord(feature.name, code,
                                         old.wb_cycles if old else _CANDIDATE_LATENCY[feature],
                                         old.acc_cycles if old else None, old.max_cycles if old else None,
                                         inputs=old.inputs if old else None))
        return _BASE_TABLE + tuple(extras)

    @property
    @lru_cache(maxsize=128)
    def table_hash(self) -> str:
        # Legacy feature switches enable reserved encodings; all implemented
        # opcodes keep their identity so adding a bank is monotone.
        rows = _BASE_TABLE + tuple(_LEGACY.values()) if self.template_id_bits == 4 else self.templates
        schema = [(r.name, int(r.code), r.selector_mask, r.selector_value) for r in rows]
        return sha256(repr((self.template_id_bits, schema)).encode()).hexdigest()

    def template(self, kind: Template | Feature) -> TemplateRecord:
        if isinstance(kind, Template):
            return _BASE_TABLE[kind]
        if not isinstance(kind, (SfuBank, AccModeCap, InputModCap, RrTargetCap, EdgeCap)):
            raise TypeError("expected a Template or a VPU extension")
        for t in self.templates[16:]:
            if t.name == kind.name:
                return t
        raise ValueError(f"disabled VEC extension {kind.name}")

    @property
    def disabled_selectors(self) -> tuple[TemplateRecord, ...]:
        if self.template_id_bits > 4:
            return ()
        return tuple(row for feature, row in _LEGACY.items() if feature not in self.extensions)

    def decode(self, word: int) -> TemplateRecord:
        if type(word) is not int or word < 0 or word >= (1 << (self.template_id_bits + 25)):
            raise ValueError("expected VEC class 0 in the selected instruction ABI")
        code = word >> 25
        table = self.templates
        for row in reversed(table):
            if row.code == code and word & row.selector_mask == row.selector_value:
                if row.selector_mask == 0 and self.template_id_bits == 4:
                    for ext in _LEGACY.values():
                        if ext.code == code and word & ext.selector_mask == ext.selector_value:
                            raise ValueError(f"disabled VEC extension {ext.name}")
                return row
        raise ValueError(f"unassigned VEC template {code}")

    def encode(self, kind: Template | Feature, fields: int) -> int:
        """Bind a VEC template to low bits [24:0]. Leave selector fields clear."""
        row = self.template(kind)
        if type(fields) is not int or not 0 <= fields < 1 << 25 or fields & row.selector_mask:
            raise ValueError("VEC operand collides with opcode")
        word = row.opcode | fields
        if self.decode(word) != row:
            raise ValueError("VEC fields select a different template")
        return word

    def encode_vec(self, ins: Vec, n: Value) -> Value:
        """Select a semantic operation before assigning bits to a symbolic length."""
        if isinstance(n, int) and not 1 <= n <= 2048:
            raise ValueError("VEC length is outside its 11-bit field")
        kind: Template | Feature = ins.template
        flags = (ins.p << 12 | ins.q << 10 | ins.c << 8 | ins.dst << 5
                 | ins.mode << 3 | ins.amax << 2 | ins.release << 1 | ins.wait)
        if ins.signed_sum:
            kind = AccModeCap.SIGNED_SUM
        elif ins.gelu:
            kind = SfuBank.GELU_ERF if ins.c == C.EXTENSION else SfuBank.GELU_TANH
        if not isinstance(kind, Template):
            # Legacy selectors encode semantics already named by the wide ID.
            flags &= ~_LEGACY[kind].selector_mask
        return ((n-1) << 14) | self.encode(kind, flags)

    def decode_vec(self, word: int) -> tuple[TemplateRecord, Vec]:
        """Resolve the table before interpreting any operand or timing field."""
        row = self.decode(word)
        fields = word & ((1 << 25)-1)
        if row.code < len(_BASE_TABLE):
            template = Template(row.code)
        else:
            selector = next((r for r in _LEGACY.values() if r.name == row.name), None)
            if selector is None:
                raise ValueError(f"{row.name} has no executable VEC implementation")
            if fields & selector.selector_mask:
                raise ValueError(f"reserved operand bits on wide {row.name}")
            fields |= selector.selector_value
            template = Template(selector.code)
        ins = Vec(template, (fields >> 14) + 1, P(fields >> 12 & 3), Q(fields >> 10 & 3),
                  C(fields >> 8 & 3), Dst(fields >> 5 & 7), AccMode(fields >> 3 & 3),
                  bool(fields & 4), bool(fields & 2), bool(fields & 1))
        if self.template_id_bits > 4 and row.code < len(_BASE_TABLE) and (ins.gelu or ins.signed_sum):
            raise ValueError("legacy selector on wide VEC ABI")
        return row, ins

    def area_delta(self, m: int) -> FpgaResourceCost:
        """Increment measured in the four lane experiments in qwen36_vit_ops.md."""
        cost = FpgaResourceCost()
        if self.sfu_banks & _GELU:
            cost += FpgaResourceCost(10, 7, 1)
        if AccModeCap.SIGNED_SUM in self.acc_modes:
            cost += FpgaResourceCost(110, 116)
        if InputModCap.FUSED_LN_NORM in self.input_mods:
            cost += FpgaResourceCost(37, 77)
        return cost * m

    @classmethod
    def signed_gelu(cls) -> VpuMicroFeatures:
        return cls(_BASE | _GELU, frozenset((AccModeCap.UNSIGNED_BASE, AccModeCap.SIGNED_SUM)))
