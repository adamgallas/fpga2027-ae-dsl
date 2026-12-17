"""Blocked attention over ready query regions and one shared K/V cache pair.

Models own projection, query distribution, arrival-triggered initialization
and output gathering. Both entry points consume ready q/state regions and
share the explicit m/l/o recurrence and one-block score lookahead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...ir.expr import Expr, minimum
from ...frontend.api import (
    ActBuf, ActRegion, Dram, Gemm, IndexArg, MetaRegion, ScalarSlot, TileRange,
    Vpu, VpuSlot, WkvBuf, tiles,
)
from ...ir.nodes import Value
from ...frontend.resources import ResourceRef, ResourceSpec


@dataclass(frozen=True)
class FlashState:
    m: ScalarSlot
    l: ScalarSlot
    o: VpuSlot


def flash_state(lane: IndexArg, *, value_dim: int) -> FlashState:
    m = Vpu.scalar_slot(lane=lane)
    l = Vpu.scalar_slot(lane=lane)
    o = Vpu.slot(lane=lane, shape=(value_dim,))
    state = FlashState(m, l, o)
    return state


def flash_init(state: FlashState, arriving: Value, *, value_dim: int) -> None:
    """Inherit the caller's actual query arrival, including a ring reception."""
    initial_m, initial_l, initial_o = Vpu.flash_seed(arriving, value_dim=value_dim)
    state.m.write(initial_m)
    state.l.write(initial_l)
    state.o.write(initial_o)


def flash_sink_init(
    state: FlashState, arriving: Value, sink: MetaRegion, *, value_dim: int,
    select: int | Expr | None = None,
) -> None:
    """Seed one virtual zero-value key: m=sink, l=1, o=0."""
    initial_m, initial_l, initial_o = Vpu.sink_seed(arriving, sink.pop(select=select), value_dim=value_dim)
    state.m.write(initial_m)
    state.l.write(initial_l)
    state.o.write(initial_o)


def _flash_attn_prepare(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, *, state: FlashState,
    begin: int | Expr, end: int | Expr, q_begin: int | Expr, q_end: int | Expr,
    shared_query: bool, score_scale: float,
) -> tuple[ActRegion, ScalarSlot]:
    key_rows = Dram.read_cache_entry(k_cache, begin, end)
    WkvBuf.push(key_rows)
    scores = Gemm.dot(q.pop(), WkvBuf.pop())
    probs = ActBuf.setup(lane=q.lane, shape=(end - begin,))
    alpha_saved = Vpu.scalar_slot(lane=q.lane)
    scaled = Vpu.scale(scores, score_scale)
    probs_flow, alpha, next_m, next_l = Vpu.online_softmax(
        scaled, state.m.read(), state.l.read(), q_begin=q_begin, q_end=q_end,
        shared_query=shared_query, key_begin=begin, key_end=end,
    )
    state.m.write(next_m)
    state.l.write(next_l)
    alpha_saved.write(alpha)
    probs.push(probs_flow)
    return probs, alpha_saved


def _flash_attn_consume(
    probs: ActRegion, alpha: ScalarSlot, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, begin: int | Expr, end: int | Expr,
) -> Value:
    value_rows = Dram.read_cache_entry(v_cache, begin, end)
    WkvBuf.push(value_rows)
    pv = Gemm.axpy(probs.pop(), WkvBuf.pop())
    updated_o = Vpu.pv_update(pv, state.o.read(), alpha.read())
    return updated_o


def _flash_attn(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, q_begin: int | Expr, q_end: int | Expr,
    shared_query: bool, score_scale: float | None = None,
) -> Value:
    """Prepare the next QK block before consuming the pending P/alpha pair."""
    if score_scale is None:
        score_scale = 1.0 / math.sqrt(head_dim)
    begin = kv_blocks.begin_expr
    end = kv_blocks.end_expr
    step = kv_blocks.step
    first_end = minimum(begin + step, end)
    probs, alpha = _flash_attn_prepare(
        q, k_cache, state=state, begin=begin, end=first_end, q_begin=q_begin, q_end=q_end,
        shared_query=shared_query, score_scale=score_scale,
    )
    for blk in tiles(begin + step, end, step, carry=(probs, alpha)):
        pending_probs, pending_alpha = blk.input
        next_probs, next_alpha = _flash_attn_prepare(
            q, k_cache, state=state, begin=blk.begin, end=blk.end,
            q_begin=q_begin, q_end=q_end, shared_query=shared_query,
            score_scale=score_scale,
        )
        updated = _flash_attn_consume(
            pending_probs, pending_alpha, v_cache, state=state,
            begin=blk.begin - step, end=blk.begin,
        )
        state.o.write(updated)
        blk.emit((next_probs, next_alpha))
    final_probs, final_alpha = blk.result
    final_extent = (end - begin - 1) % step + 1
    final_begin = end - final_extent
    updated = _flash_attn_consume(
        final_probs, final_alpha, v_cache, state=state, begin=final_begin, end=end,
    )
    attended = Vpu.row_div(updated, state.l.read())
    return attended


def flash_attn_decode(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, position: int | Expr,
    score_scale: float | None = None
) -> Value:
    """Attend with ready head lanes, all querying the same token position."""
    attended = _flash_attn(
        q, k_cache, v_cache, state=state, kv_blocks=kv_blocks, head_dim=head_dim, q_begin=position,
        q_end=position + 1, shared_query=True, score_scale=score_scale,
    )
    return attended


def flash_attn_prefill(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, token_begin: int | Expr,
    token_end: int | Expr, score_scale: float | None = None
) -> Value:
    """Attend with ready token lanes, querying token_begin + lane index."""
    attended = _flash_attn(
        q, k_cache, v_cache, state=state, kv_blocks=kv_blocks, head_dim=head_dim,
        q_begin=token_begin, q_end=token_end, shared_query=False, score_scale=score_scale,
    )
    return attended


def _flash_swa_prepare(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, *, state: FlashState,
    begin: int | Expr, end: int | Expr, q_begin: int | Expr, q_end: int | Expr,
    shared_query: bool, score_scale: float, window: int,
) -> tuple[ActRegion, ScalarSlot]:
    key_rows = Dram.read_swa_cache(k_cache, begin, end)
    WkvBuf.push(key_rows)
    scores = Gemm.dot(q.pop(), WkvBuf.pop())
    probs = ActBuf.setup(lane=q.lane, shape=(end - begin,))
    alpha_saved = Vpu.scalar_slot(lane=q.lane)
    scaled = Vpu.scale(scores, score_scale)
    probs_flow, alpha, next_m, next_l = Vpu.online_softmax(
        scaled, state.m.read(), state.l.read(), q_begin=q_begin, q_end=q_end,
        shared_query=shared_query, key_begin=begin, key_end=end, window=window,
    )
    state.m.write(next_m)
    state.l.write(next_l)
    alpha_saved.write(alpha)
    probs.push(probs_flow)
    return probs, alpha_saved


def _flash_swa_consume(
    probs: ActRegion, alpha: ScalarSlot, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, begin: int | Expr, end: int | Expr,
) -> Value:
    value_rows = Dram.read_swa_cache(v_cache, begin, end)
    WkvBuf.push(value_rows)
    pv = Gemm.axpy(probs.pop(), WkvBuf.pop())
    updated_o = Vpu.pv_update(pv, state.o.read(), alpha.read())
    return updated_o


def _flash_swa(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, q_begin: int | Expr, q_end: int | Expr,
    shared_query: bool, window: int, score_scale: float | None = None,
) -> Value:
    """Prepare the next QK block before consuming the pending P/alpha pair."""
    if score_scale is None:
        score_scale = 1.0 / math.sqrt(head_dim)
    begin = kv_blocks.begin_expr
    end = kv_blocks.end_expr
    step = kv_blocks.step
    first_end = minimum(begin + step, end)
    probs, alpha = _flash_swa_prepare(
        q, k_cache, state=state, begin=begin, end=first_end, q_begin=q_begin, q_end=q_end,
        shared_query=shared_query, score_scale=score_scale, window=window,
    )
    for blk in tiles(begin + step, end, step, carry=(probs, alpha)):
        pending_probs, pending_alpha = blk.input
        next_probs, next_alpha = _flash_swa_prepare(
            q, k_cache, state=state, begin=blk.begin, end=blk.end,
            q_begin=q_begin, q_end=q_end, shared_query=shared_query,
            score_scale=score_scale, window=window,
        )
        updated = _flash_swa_consume(
            pending_probs, pending_alpha, v_cache, state=state,
            begin=blk.begin - step, end=blk.begin,
        )
        state.o.write(updated)
        blk.emit((next_probs, next_alpha))
    final_probs, final_alpha = blk.result
    final_extent = (end - begin - 1) % step + 1
    final_begin = end - final_extent
    updated = _flash_swa_consume(
        final_probs, final_alpha, v_cache, state=state, begin=final_begin, end=end,
    )
    attended = Vpu.row_div(updated, state.l.read())
    return attended


def flash_swa_decode(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, position: int | Expr, window: int,
    score_scale: float | None = None
) -> Value:
    """Attend with ready head lanes, all querying the same token position."""
    attended = _flash_swa(
        q, k_cache, v_cache, state=state, kv_blocks=kv_blocks, head_dim=head_dim, q_begin=position,
        q_end=position + 1, shared_query=True, score_scale=score_scale, window=window,
    )
    return attended


def flash_swa_prefill(
    q: ActRegion, k_cache: ResourceRef | ResourceSpec, v_cache: ResourceRef | ResourceSpec, *,
    state: FlashState, kv_blocks: TileRange, head_dim: int, token_begin: int | Expr,
    token_end: int | Expr, window: int, score_scale: float | None = None
) -> Value:
    """Attend with ready token lanes, querying token_begin + lane index."""
    attended = _flash_swa(
        q, k_cache, v_cache, state=state, kv_blocks=kv_blocks, head_dim=head_dim,
        q_begin=token_begin, q_end=token_end, shared_query=False, score_scale=score_scale,
        window=window,
    )
    return attended


__all__ = [
    "flash_state", "flash_init", "flash_sink_init", "flash_attn_decode", "flash_attn_prefill",
    "flash_swa_decode", "flash_swa_prefill"
]
