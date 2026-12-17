"""Capture helper invocation interfaces without disturbing builder protocols.

Private markers survive loop/branch version binding. Only finish() turns them
into IR Calls, using the final bodies and producer versions.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import inspect

from ..ir.expr import Expr, as_expr
from ..ir.nodes import (
    Block, Call, CallArg, CallBinding, FunctionDecl, FunctionParameter,
    For, If, OnArrival, Operation, ResourceAddress, ResourceDecl, SourceSpan, Value,
)


def type_name(value):
    return f"{type(value).__module__}.{type(value).__qualname__}"


def snapshot(value, builder):
    """Encode supported DSL bindings; never capture a builder or Python id."""
    from .builder import BuildError
    from .resources import ResourceSpec, ResourceRef, ResourceGroup, ResourceArray, _view
    from .hardware.buffers import _LocalStorage, RegionWriter, SlotWriter, ActRow, VpuRow
    from .hardware.moe import MoeRoutes, MoeBatch
    from .control import TileRange, Tile
    from .selection import TopKRegion, SparseRegion, WkvEntry
    from .ring_queue import RingQueue
    from ..ir.control import ControlSequence

    def record(kind, members, *, resource=None):
        return CallArg(kind, type_name(value), resource=resource,
                       items=tuple(CallBinding(name, snapshot(item, builder)) for name, item in members))

    if value is None:
        return CallArg("none")
    if isinstance(value, Enum):
        return CallArg("enum", type_name(value), literal=str(value.value))
    if type(value) in (int, bool, float):
        return CallArg("constant", type_name(value), expr=as_expr(value))
    if isinstance(value, Expr):
        return CallArg("expression", type_name(value), expr=value)
    if type(value) is str:
        return CallArg("string", type_name(value), literal=value)
    if isinstance(value, ControlSequence):
        base = Value(value.id, value.type, value.producer, value.version, value.context)
        return replace(record("control_sequence", ((n, getattr(value, n)) for n in
                       ("begin", "end", "element"))), value=base)
    if type(value) is Value:
        return CallArg("value", type_name(value), value=value)
    if isinstance(value, ResourceGroup):
        return record("resource_group", value.items())
    if isinstance(value, ResourceArray):
        template = _view(value.template, value._prefix + ("[*]",),
                         value._template_prefix + ("[*]",), value._bounds + (value.count,))
        return record("resource_array", (("count", value.count), ("template", template)))
    if isinstance(value, (ResourceSpec, ResourceRef, ResourceDecl)):
        _, address = builder._address(value)
        return CallArg("resource", type_name(value), resource=address)
    if isinstance(value, (_LocalStorage, RegionWriter, SlotWriter, TopKRegion, SparseRegion, WkvEntry, RingQueue)):
        extras = []
        if isinstance(value, (ActRow, VpuRow)):
            extras.append(("index", value.index))
        if isinstance(value, (RegionWriter, SlotWriter)):
            extras.append(("group", value.group))
        if isinstance(value, SparseRegion):
            extras.append(("token", value.token))
        if isinstance(value, RingQueue):
            extras.append(("transport", builder._resources[value.transport.resource]))
        return record("handle", extras, resource=ResourceAddress(value.resource.id))
    if isinstance(value, MoeRoutes):
        # The Python cursor may refer to another captured branch/iteration.
        # Workload identity is resource + setup; current score/read versions
        # and their count operands are recorded by the operations themselves.
        result = record("handle", (("resource", value.resource),))
        return replace(result, items=result.items + (
            CallBinding("setup", CallArg("identity", "setup", literal=value.setup)),))
    if isinstance(value, MoeBatch):
        return record("record", ((n, getattr(value, n)) for n in ("token_ids", "count", "expert_i")))
    if isinstance(value, TileRange):
        return record("handle", ((n, getattr(value, n)) for n in
                      ("begin_expr", "end_expr", "step", "count_expr", "has_bounds", "carry", "export")))
    if isinstance(value, Tile):
        return record("handle", (("cursor", value._cursor), ("begin", value._begin_expr),
                      ("end", value._end_expr), ("step", value.step), ("has_bounds", value.has_bounds),
                      ("input", value._capture.input), ("export", value._capture.export)))
    if isinstance(value, Operation):
        return CallArg("identity", "operation", literal=value.id)
    if type(value) in (tuple, list):
        return record("tuple", ((str(i), item) for i, item in enumerate(value)))
    if type(value) is dict:
        return record("record", ((repr(key), item) for key, item in value.items()))
    if is_dataclass(value) and not isinstance(value, type):
        return record("record", ((f.name, getattr(value, f.name)) for f in fields(value)))
    # Source-backed bound helpers may use ordinary read-only receiver objects.
    # Inspect stored data only: never evaluate arbitrary properties/descriptors.
    if not type(value).__module__.startswith('dataflow_dsl.frontend.'):
        try:
            stored = object.__getattribute__(value, '__dict__')
        except AttributeError:
            stored = None
        if type(stored) is dict:
            members = {}
            for cls in reversed(type(value).__mro__):
                for name, item in vars(cls).items():
                    if not name.startswith('_') and not callable(item) and not hasattr(type(item), '__get__'):
                        members[name] = item
            members.update(stored)
            return record("record", members.items())
    raise BuildError(f"helper interface cannot capture {type_name(value)}")


@dataclass
class _Begin:
    id: str
    function: str
    arguments: tuple[CallBinding, ...]
    context: str | None
    loc: SourceSpan | None
    captures: dict[str, CallArg]


@dataclass
class _End:
    id: str
    result: CallArg


def invoke_helper(function, args, kwargs):
    from .context import current_builder
    from .source import current_source
    from .syntax import execute, parse_function

    builder = current_builder()
    source = parse_function(function)
    signature = inspect.signature(function)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    declarations = builder._functions
    identity = (function.__module__, function.__qualname__, source.filename, source.definition.lineno)
    if identity not in declarations:
        def annotation(value):
            if value is inspect.Signature.empty:
                return ""
            return value if isinstance(value, str) else inspect.formatannotation(value)
        declarations[identity] = FunctionDecl(
            f"fn{len(declarations)}", function.__module__, function.__qualname__,
            tuple(FunctionParameter(p.name, p.kind.name, annotation(p.annotation))
                  for p in signature.parameters.values()),
            SourceSpan(source.filename, source.definition.lineno, source.indent),
            hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
            annotation(signature.return_annotation),
        )
    call_id = f"call{builder._call_count}"
    builder._call_count += 1
    marker = _Begin(call_id, declarations[identity].id,
                    tuple(CallBinding(name, snapshot(value, builder)) for name, value in bound.arguments.items()),
                    builder._context, current_source(), {})
    builder._blocks[-1].append(marker)
    previous = builder._helper_capture
    builder._helper_capture = marker
    try:
        result = execute(function, *args, **kwargs)
        builder._blocks[-1].append(_End(call_id, snapshot(result, builder)))
        return result
    finally:
        builder._helper_capture = previous


def record_capture(builder, name, value):
    """Record data globals/closure cells actually looked up by a helper."""
    marker = builder._helper_capture
    if marker is None or name in marker.captures:
        return
    # Modules, hardware namespaces and callable identities are resolved by
    # the AST; they are not implicit tensor/control operands of this call.
    from types import ModuleType
    if isinstance(value, ModuleType) or callable(value):
        return
    from .builder import BuildError
    try:
        marker.captures[name] = snapshot(value, builder)
    except BuildError:
        # Native singleton namespaces (Vpu, Dram, hw, ...) carry no bindings.
        from .calls import native_calls
        owner = type(value)
        if any(getattr(member, '__qualname__', '').startswith(owner.__name__ + '.')
               for member in native_calls()):
            return
        if owner.__module__ == 'dataflow_dsl.frontend.control':
            return
        raise


def finish_calls(program, builder):
    """Package after all version rewrites, preserving the original node IDs."""
    def refresh(argument):
        value = argument.value
        if value is not None:
            value = builder._values.get(value.id, value)
        return replace(argument, value=value,
                       items=tuple(CallBinding(b.name, refresh(b.argument)) for b in argument.items))

    def wrap(block):
        stack = [(None, [])]
        for node in block.statements:
            if isinstance(node, _Begin):
                stack.append((node, []))
                continue
            if isinstance(node, _End):
                start, statements = stack.pop()
                if start is None or start.id != node.id:
                    raise ValueError("unbalanced helper capture")
                stack[-1][1].append(Call(
                    start.id, start.function,
                    tuple(CallBinding(b.name, refresh(b.argument)) for b in start.arguments),
                    refresh(node.result), Block(tuple(statements)), start.loc, start.context,
                    tuple(CallBinding(name, refresh(arg)) for name, arg in start.captures.items()),
                ))
                continue
            if isinstance(node, (For, OnArrival)):
                node = replace(node, body=wrap(node.body))
            elif isinstance(node, If):
                node = replace(node, then_body=wrap(node.then_body), else_body=wrap(node.else_body))
            stack[-1][1].append(node)
        if len(stack) != 1:
            raise ValueError("unclosed helper capture")
        return Block(tuple(stack[0][1]))

    return replace(program, body=wrap(program.body), functions=tuple(builder._functions.values()))
