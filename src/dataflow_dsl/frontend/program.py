"""Source program entry and separate hardware build options."""
from __future__ import annotations
from collections.abc import Callable
from functools import wraps
from typing import Any, Protocol
from ..ir.nodes import Hardware, SemanticProgram, SourceSpan
from .arguments import ResourceTree
from .builder import ProgramBuilder
from .context import capture
from .syntax import execute, parse_function
from .source import source_at


class ProgramFactory(Protocol):
    """Captured program with separate hardware build options."""

    def __call__(
        self, *args: Any, m: int = 8, bk: int = 64, hardware: Hardware | None = None, **kwargs: Any
    ) -> SemanticProgram:
        ...


def semantic_program(*, resources: ResourceTree | None = None, name: str | None = None,
                     ) -> Callable[[Callable[..., None]], ProgramFactory]:
    """Capture a model function; m/bk are build options, read via global hw."""

    def decorate(function: Callable[..., None]) -> ProgramFactory:

        @wraps(function)
        def build(
            *args: Any, m: int = 8, bk: int = 64, hardware: Hardware | None = None, **kwargs: Any
        ) -> SemanticProgram:
            source = parse_function(function)
            # Declaration provenance belongs to the entry, not the host line
            # which happened to call its factory this time.
            with source_at(SourceSpan(source.filename, source.definition.lineno, source.indent)):
                builder = ProgramBuilder(name or function.__name__, m=m, bk=bk, hardware=hardware)
                if resources is not None:
                    builder.register_resources(resources)
            builder._infer_arrivals = True
            with capture(builder):
                execute(function, *args, **kwargs)
            return builder.finish()

        setattr(build, "__dataflow_program__", True)
        return build

    return decorate
