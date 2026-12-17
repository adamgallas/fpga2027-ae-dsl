"""Explicit off-chip transfers."""
from __future__ import annotations
from ...ir.expr import Expr
from ...ir.nodes import Operation, Value
from ..arguments import DramResource, IndexArg
from ..resources import ResourceArray
from ..builder import BuildError
from ..context import current_builder


class _Dram:

    def read_state(
        self, resource: DramResource, *, position: IndexArg | None = None,
        reset: Expr | bool = False
    ) -> Value:
        return current_builder().read_state(resource, position=position, reset=reset)

    def write_state(self, resource: DramResource, value: Value) -> Operation:
        return current_builder().write_state(resource, value)

    def read_embedding(
        self, resource: DramResource, token_ids: DramResource | IndexArg,
        begin: IndexArg | None = None, end: IndexArg | None = None,
    ) -> Value:
        if begin is None and end is None:
            return current_builder().read_lookup(resource, token_ids)
        if begin is None or end is None:
            raise BuildError("batched embedding requires both begin and end")
        return current_builder().read_embedding(resource, token_ids, begin, end)

    def read_lookup(self, resource: DramResource, index: IndexArg) -> Value:
        return current_builder().read_lookup(resource, index)

    def read_lookup_entries(
        self, resource: DramResource, lookup_ids: DramResource,
        begin: IndexArg, end: IndexArg,
    ) -> Value:
        """Gather table rows using external U32 address-service output."""
        return current_builder().read_lookup_entries(resource, lookup_ids, begin, end)

    def read_weight(self, resource: DramResource) -> Value:
        return current_builder().read_weight(resource)

    def read_meta(self, resource: DramResource, *, to: IndexArg | None = None) -> Value:
        return current_builder().read_meta(resource, to=to)

    def read_meta_entries(self, resource: ResourceArray, begin: IndexArg, end: IndexArg) -> Value:
        """Read a contiguous metadata table stream; the destination determines lane supply."""
        return current_builder().read_meta_entries(resource, begin, end)

    def read_rope(
        self, resource: DramResource, begin: IndexArg, end: IndexArg, *, to: IndexArg | None = None
    ) -> Value:
        return current_builder().read_rope(resource, begin, end, to=to)

    def read_cache_entry(self, resource: DramResource, begin: IndexArg, end: IndexArg) -> Value:
        return current_builder().read_cache(resource, begin, end)

    def read_swa_cache(self, resource: DramResource, begin: IndexArg, end: IndexArg) -> Value:
        return current_builder().read_swa_cache(resource, begin, end)

    def write_swa_cache(
        self, resource: DramResource, begin: IndexArg, end: IndexArg, value: Value
    ) -> Operation:
        return current_builder().write_swa_cache(resource, begin, end, value)

    def write_conv_state(
        self, resource: DramResource, begin: IndexArg, end: IndexArg, value: Value
    ) -> Operation:
        """Append raw per-token projections to the off-chip history."""
        return current_builder().write_conv_state(resource, begin, end, value)

    def read_token_entry(self, resource: DramResource, begin: IndexArg, end: IndexArg) -> Value:
        return current_builder().read_token(resource, begin, end)

    def read_token_at(
        self, resource: DramResource, token_ids: Value, index: IndexArg, *,
        to: IndexArg | None = None,
    ) -> Value:
        return current_builder().read_token_at(resource, token_ids, index, to=to)

    def write_token_entry(
        self, resource: DramResource, begin: IndexArg, end: IndexArg, value: Value
    ) -> Operation:
        return current_builder().write_token(resource, begin, end, value)

    def write_token_at(
        self, resource: DramResource, token_ids: Value, index: IndexArg, value: Value, *,
        from_lane: IndexArg | None = None,
    ) -> Operation:
        return current_builder().write_token_at(
            resource, token_ids, index, value, from_lane=from_lane
        )

    def write_cache_entry(
        self, resource: DramResource, begin: IndexArg, end: IndexArg, value: Value
    ) -> Operation:
        return current_builder().write_cache(resource, begin, end, value)


Dram = _Dram()
