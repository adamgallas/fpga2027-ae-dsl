"""Explicit source provenance shared by the AST frontend and IR builder."""
from contextlib import contextmanager
from contextvars import ContextVar

from ..ir.nodes import SourceSpan

_current = ContextVar('dataflow_source_span', default=None)


def current_source() -> SourceSpan | None:
    return _current.get()


@contextmanager
def source_at(span: SourceSpan):
    token = _current.set(span)
    try:
        yield
    finally:
        _current.reset(token)
