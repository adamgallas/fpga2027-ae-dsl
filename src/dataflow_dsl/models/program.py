"""Model-level program entries.

The semantic kernel checks each ``SemanticProgram`` independently. The command
backend links decode and prefill into one runtime ``is_prefill`` dispatch,
sharing declared DRAM paths and compatible command helpers. Entry-local IDs
and contracts remain separate; the selected entry owns its control arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ..ir.nodes import SemanticProgram, VerificationReport


@dataclass(frozen=True, slots=True)
class ModelProgram:
    name: str
    entries: Mapping[str, SemanticProgram]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("model program name cannot be empty")
        if not self.entries:
            raise ValueError("model program must contain at least one entry")
        if any(not name or not isinstance(program, SemanticProgram)
               for name, program in self.entries.items()):
            raise TypeError("entries must map non-empty names to SemanticProgram values")
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))

    @property
    def decode(self) -> SemanticProgram:
        return self.entry("decode")

    @property
    def prefill(self) -> SemanticProgram:
        return self.entry("prefill")

    def entry(self, name: str) -> SemanticProgram:
        try:
            return self.entries[name]
        except KeyError:
            known = ", ".join(self.entries)
            raise KeyError(f"unknown entry {name!r}; known: {known}") from None

    def verify_entries(self) -> dict[str, VerificationReport]:
        """Verify every entry independently with the semantic checker."""
        from ..verification.checker import verify_semantics

        reports = {name: verify_semantics(program) for name, program in self.entries.items()}
        return reports


__all__ = ["ModelProgram"]
