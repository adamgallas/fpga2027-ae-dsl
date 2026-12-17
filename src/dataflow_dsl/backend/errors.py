"""Source-located diagnostics shared by lowering and execution backends."""
from ..ir.nodes import SourceSpan


class LoweringError(ValueError):
    def __init__(self, message: str, loc: SourceSpan | None = None) -> None:
        self.loc = loc
        prefix = f"{loc.file}:{loc.line}:{loc.column + 1}: " if loc else ""
        super().__init__(prefix + message)
