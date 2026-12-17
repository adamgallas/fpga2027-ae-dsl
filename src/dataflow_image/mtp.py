"""MTP4 append-only snapshot, draft weights, KV and legacy binary stamp."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import struct
from typing import BinaryIO, Iterator

from .schema import ImageLayoutPlan, Leaf, NormConvention, Region, align, wbytes


VERSION = 1
WINDOW = 4
PIECE_WORDS = 416


@dataclass(frozen=True)
class MtpLayout:
    snap_base: int
    snap_bank_bytes: int
    mtp_base: int
    mtp_fc_base: int
    mtp_fc_bytes: int
    mtp_norm_embed: int
    mtp_norm_hidden: int
    mtp_norm_final: int
    mtp_kv_base: int
    mtp_pending: int
    mtp_end: int

    @classmethod
    def from_plan(cls, plan: ImageLayoutPlan) -> MtpLayout:
        """Attach the existing W4 draft ABI without modifying the target map."""
        plan.validate()
        g = plan.model_geometry
        if not g.attn_gate or not g.experts or not g.moe_shared or not g.keys:
            raise ValueError("MTP4 requires a gated hybrid MoE target with a shared expert")
        if g.norm is not NormConvention.ONE_PLUS or g.topk != 8:
            raise ValueError("MTP4 requires the Qwen3.5 normalization convention and top-8 router")
        if plan.profile.wide_router or plan.profile.wide_head:
            raise ValueError("MTP4 requires a W4 router and LM head")
        if plan.ug_tile * 2 != g.inter or plan.shared_tile * 2 != g.shared:
            raise ValueError("MTP4 requires two equal gate/up tiles per expert")
        return cls._place(hidden=g.hidden, head=g.head, queries=g.queries,
                          base=plan["DDR_END"], gdn_layers=g.layers - g.layers // g.period,
                          state_stride=plan["GDN_STATE_STRIDE"], attn_stride=plan["ATTN_LAYER_STRIDE"],
                          kv_stride=plan["KV_LAYER_STRIDE"])

    @classmethod
    def _place(cls, *, hidden: int, head: int, queries: int, base: int, gdn_layers: int,
               state_stride: int, attn_stride: int, kv_stride: int) -> MtpLayout:
        if hidden % 512 or not 512 <= hidden <= 2048 or head != 256:
            raise ValueError("MTP4 requires hidden=512..2048 in steps of 512 and D256 attention")
        if queries * head < 2 * hidden:
            raise ValueError("MTP FC needs two hidden rows below X_BASE")
        bank = WINDOW * gdn_layers * state_stride
        draft = base + 2 * bank
        fc = draft + attn_stride
        fc_bytes = wbytes(2 * hidden, hidden)
        embed = fc + fc_bytes
        row = 2 * hidden
        kv = align(embed + 3 * row, 4096)
        pending = kv + kv_stride
        end = align(pending + row + 128, 16384)
        if end > 28 << 30:
            raise ValueError("MTP extension exceeds DDR capacity")
        return cls(base, bank, draft, fc, fc_bytes, embed, embed + row,
                   embed + 2 * row, kv, pending, end)

    @property
    def stamp(self) -> bytes:
        # Last 32 logical bytes, last 16 on each physical side after splitting.
        return bytes(96) + struct.pack("<4sIIIQQ", b"MTP4", VERSION, WINDOW,
                                       PIECE_WORDS, self.mtp_end, self.mtp_base)

    def check_container(self, file: BinaryIO, base: int) -> None:
        """Check the boundary and stamp before using only the text prefix."""
        if file.seek(0, 2) != self.mtp_end - base:
            raise ValueError("invalid MTP4 container length")
        file.seek(-len(self.stamp), 2)
        if file.read() != self.stamp:
            raise ValueError("invalid MTP4 stamp")
        file.seek(0)

    def _manifest(self, base: int) -> dict[str, object]:
        return {"version": VERSION, "window": WINDOW, "piece_words": PIECE_WORDS,
                "quantization": "rtn_int4_g64", "shared": ["embed_tokens", "lm_head", "rope"],
                "image_bytes": self.mtp_end - base, **vars(self)}

    def regions(self, plan: ImageLayoutPlan) -> Iterator[Region]:
        """Static draft payloads in byte order. The two snapshot banks and KV are writable."""
        if self != self.from_plan(plan):
            raise ValueError("MTP4 overlay does not follow this base layout")
        h = plan.model_geometry.hidden
        yield from plan.record_regions("attn", self.mtp_base, layer=0)
        yield Region(self.mtp_fc_base, Leaf("mtp.fc", self.mtp_fc_bytes, (2*h, h), "w4", 16))
        for name, addr in (("norm_embed", self.mtp_norm_embed), ("norm_hidden", self.mtp_norm_hidden),
                           ("norm_final", self.mtp_norm_final)):
            yield Region(addr, Leaf("mtp." + name, 2*h, (h,)))
        stamp = Leaf("mtp.stamp", len(self.stamp), encoding="bytes", source="derived")
        yield Region(self.mtp_end - stamp.size, stamp)

    def overlay_manifest(self, plan: ImageLayoutPlan) -> dict[str, object]:
        """Bind the draft layout to a specific base without rehashing its weights."""
        if self != self.from_plan(plan):
            raise ValueError("MTP4 overlay does not follow this base layout")
        record = self._manifest(plan["DDR_BASE"])
        record.update(base_layout_sha256=plan.digest, stamp_sha256=sha256(self.stamp).hexdigest())
        spec = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        return {**record, "overlay_sha256": sha256(spec).hexdigest()}
