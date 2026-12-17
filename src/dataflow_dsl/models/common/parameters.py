"""Parameter declarations for full attention and the optional shared expert."""

from __future__ import annotations

from typing import Protocol

from ...frontend.resources import ResourceArray, ResourceGroup, ResourceSpec, Resources


class AttentionShape(Protocol):
    """Only the projection shapes and optional output gate affect this resource group."""

    @property
    def num_q_heads(self) -> int: ...

    @property
    def num_kv_heads(self) -> int: ...

    @property
    def hidden_size(self) -> int: ...

    @property
    def head_dim(self) -> int: ...

    @property
    def q_proj_dim(self) -> int: ...

    @property
    def attn_gate(self) -> bool: ...


def attention_parameters(cfg: AttentionShape) -> dict[str, ResourceArray | ResourceSpec]:
    projection = Resources.weight((cfg.head_dim, cfg.hidden_size))
    fields: dict[str, ResourceArray | ResourceSpec] = dict(q=Resources.array(cfg.num_q_heads, projection))
    if cfg.attn_gate:
        fields["gate"] = Resources.array(cfg.num_q_heads, projection)
    fields.update(
        k=Resources.array(cfg.num_kv_heads, projection),
        v=Resources.array(cfg.num_kv_heads, projection),
        o=Resources.weight((cfg.hidden_size, cfg.q_proj_dim)),
        q_norm=Resources.meta((cfg.head_dim,)),
        k_norm=Resources.meta((cfg.head_dim,)),
    )
    return fields


def shared_parameters(width: int, hidden: int) -> dict[str, ResourceGroup | ResourceSpec]:
    if not width:
        return {}
    return dict(
        shared_gate=Resources.weight((1, hidden)),
        shared=Resources.group(
            gate_up=Resources.weight((2 * width, hidden)),
            down=Resources.weight((hidden, width)),
        ),
    )
