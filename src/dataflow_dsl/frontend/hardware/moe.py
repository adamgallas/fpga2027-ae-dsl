"""MoE workload handles and score delivery."""
from __future__ import annotations
from collections.abc import Iterator
from ...ir.nodes import Operation, Value
from ..arguments import DramResource, IndexArg
from ..builder import BuildError
from ..context import current_builder


class MoeBatch:
    __slots__ = ("token_ids", "count", "expert_i", "_route")

    def __init__(self, outputs: tuple[Value, Value, Value], route: MoeRoutes) -> None:
        self.token_ids, self.count, self.expert_i = outputs
        self._route = route

    def __iter__(self) -> Iterator[Value]:
        return iter((self.token_ids, self.count, self.expert_i))


class _MoeScore:

    def __init__(self, routes: MoeRoutes) -> None:
        self.routes = routes

    def pop(self) -> Value:
        batch = self.routes._batch
        if batch is None:
            raise BuildError("select a MoE batch before popping its score")
        return current_builder().moe_score_pop(
            self.routes.resource, batch.count, setup=self.routes.setup
        )


class MoeRoutes:
    __slots__ = ("resource", "setup", "_batch", "score")

    def __init__(self, resource: DramResource, setup: str) -> None:
        self.resource = resource
        self.setup = setup
        self._batch: MoeBatch | None = None
        self.score = _MoeScore(self)

    def read_next_batch(self) -> MoeBatch:
        self._batch = MoeBatch(
            current_builder().moe_read_next_batch(self.resource, setup=self.setup), self
        )
        return self._batch

    def read_batch_count(self) -> Value:
        return current_builder().moe_read_batch_count(self.resource, setup=self.setup)

    def push(self, *, token_ids: Value, expert_ids: Value, scores: Value) -> Operation:
        return current_builder().moe_publish(
            self.resource, token_ids, expert_ids, scores, setup=self.setup
        )


class _Moe:

    def setup(
        self, resource: DramResource, *, tokens: IndexArg, top_k: IndexArg,
        experts: IndexArg | None = None,
    ) -> MoeRoutes:
        setup = current_builder().moe_setup(
            resource, tokens=tokens, top_k=top_k, expert_count=experts
        )
        return MoeRoutes(resource, setup.id)


Moe = _Moe()
