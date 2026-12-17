"""MoE router projection, top-k and score normalization."""

from __future__ import annotations

from ...frontend.api import ActRegion, Vpu
from ...ir.nodes import Value
from ...frontend.resources import ResourceRef, ResourceSpec
from .blocks import linear


def router_scores(x: ActRegion, router_weight: ResourceRef | ResourceSpec, *,
                  k: int) -> tuple[Value, Value]:
    logits = linear(x, router_weight)
    # Renormalizing the selected softmax probabilities cancels the
    # all-expert denominator. Select original logits before any rounding
    # of probabilities, then normalize only the selected expert scores.
    scores, indices = Vpu.topk(logits, k=k)
    route_ids = Vpu.hold(indices)
    normalized = Vpu.softmax(scores)
    return normalized, route_ids
