"""The active semantic construction context; hardware objects carry no builder."""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from .builder import ProgramBuilder

_current: ContextVar[ProgramBuilder | None] = ContextVar("dataflow_dsl_builder", default=None)


def current_builder() -> ProgramBuilder:
    builder = _current.get()
    if builder is None:
        raise RuntimeError("DSL hardware calls require a semantic_program capture")
    return builder


@contextmanager
def capture(builder: ProgramBuilder) -> Iterator[ProgramBuilder]:
    token = _current.set(builder)
    try:
        yield builder
    finally:
        _current.reset(token)
