"""Constant-only C view of a frozen model, with inline arithmetic for the host."""
from __future__ import annotations

from .schema import GeometrySpec, ImageLayoutPlan


def defines(g: GeometrySpec, context: int, request: int, lm_chunk: int,
            base: int) -> tuple[tuple[str, int], ...]:
    "External v1 image ABI, also used by the independent layout probe."
    # Dense layers use the same W4 payload slot as one expert. With an
    # attention-only stack the compact GDN array has zero entries.
    fields = {
        "NUM_LAYERS": g.layers,
        "ATTN_PERIOD": g.period,
        "ATTN_GATE": int(g.attn_gate),
        "MOE_SHARED": int(g.moe_shared),
        "HIDDEN": g.hidden,
        "ATTN_NUM_Q": g.queries,
        "ATTN_NUM_KV": g.kv,
        "ATTN_HEAD": g.head,
        "ATTN_ROT": g.rotation,
        "GDN_NUM_K": g.keys or 2,
        "GDN_NUM_V": g.values or 4,
        "MOE_EXPERTS": g.experts or 1,
        "MOE_INTER": g.inter,
        "MOE_SHARED_INTER": g.shared,
        "VOCAB": g.vocab,
        "LM_CHUNK_N": lm_chunk,
        "MAX_SEQ_LEN": context,
        "MAX_PREFILL": request,
        "DDR_BASE": base,
    }
    return tuple(fields.items())


def emit_header(plan: ImageLayoutPlan, *, legacy: bool = False) -> str:
    plan.validate()
    g = plan.model_geometry.physical
    constants = dict(defines(g, plan.context, plan.request, plan.lm_chunk, plan["DDR_BASE"]))
    if legacy:
        if plan.abi != 2:
            raise ValueError("legacy headers require layout ABI 2")
        del constants["ATTN_GATE"], constants["MOE_SHARED"]
    constants.update(plan)
    constants.update(UG_TILE=plan.ug_tile, SHARED_TILE=plan.shared_tile, PAIR_QK=int(plan.pair_qk),
                     WIDE_HEAD=int(plan.profile.wide_head), WIDE_ROUTER=int(plan.profile.wide_router),
                     NUM_GDN_LAYERS=g.layers-g.layers//g.period, NUM_ATTN_LAYERS=g.layers//g.period)
    constants.update({f"ROPE{i}_BYTES": size for i, size in enumerate(plan.rope_sizes, 1)})
    out = ["/* Generated from layout.json. Addresses are absolute logical bytes. */",
           "#ifndef DF_MODEL_LAYOUT_GEN_H", "#define DF_MODEL_LAYOUT_GEN_H", "#include <stdint.h>",
           f'#define QWEN_LAYOUT_SHA256 "{plan.digest}"']
    for name, value in constants.items():
        suffix = "ull" if name.startswith("DDR_") or value > 0xffffffff else "u"
        out.append(f"#define QWEN_{name} {value}{suffix}")
    for name, base, stride in (
        ("embed_addr", "EMBED", "EMBED_ROW_BYTES"), ("lm_chunk_addr", "LM_HEAD", "LM_CHUNK_BYTES"),
        ("attn_w_base", "ATTN_W", "ATTN_LAYER_STRIDE"), ("gdn_w_base", "GDN_W", "GDN_LAYER_STRIDE"),
        ("gdn_st_base", "GDN_ST", "GDN_STATE_STRIDE"),
    ):
        if stride not in plan:
            continue
        out.append(f"static inline uint64_t qwen_{name}(uint32_t i) {{ "
                   f"return QWEN_DDR_{base}_BASE + (uint64_t)i * QWEN_{stride}; }}")
    out.append("""static inline uint32_t qwen_is_attn_layer(uint32_t i) {
    return i % QWEN_ATTN_PERIOD == QWEN_ATTN_PERIOD - 1u;
}
static inline uint32_t qwen_attn_idx(uint32_t i) { return i / QWEN_ATTN_PERIOD; }
static inline uint32_t qwen_gdn_idx(uint32_t i) { return i - qwen_attn_idx(i); }
static inline uint64_t qwen_moe_expert_addr(uint64_t base, uint32_t e) {
    return base + QWEN_MOE_OFF_EXPERTS + (uint64_t)e * QWEN_MOE_EXPERT_STRIDE;
}
static inline uint64_t qwen_kv_kpool(uint32_t layer, uint32_t kv) {
    return QWEN_DDR_KV_BASE + (uint64_t)layer * QWEN_KV_LAYER_STRIDE + (uint64_t)kv * QWEN_KV_HEAD_STRIDE;
}
static inline uint64_t qwen_kv_vpool(uint32_t layer, uint32_t kv) {
    return qwen_kv_kpool(layer, kv) + QWEN_KV_KPOOL_BYTES;
}
static inline uint64_t qwen_rope_addr(uint32_t pos, uint32_t rows) {
    return QWEN_DDR_ROPE_BASE + (rows > 1 ? QWEN_ROPE1_BYTES : 0u)
        + (rows > 2 ? QWEN_ROPE2_BYTES : 0u) + (rows > 3 ? QWEN_ROPE3_BYTES : 0u)
        + (uint64_t)pos * rows * QWEN_ROPE_POS_BYTES;
}
#endif
""")
    return "\n".join(out)
