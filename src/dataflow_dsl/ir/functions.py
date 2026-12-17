"""Helper-call interfaces and the explicit expanded semantic view.

Call bodies are already instantiated with their own values and resources.  This
module does not substitute arguments, infer a target ABI, or claim equivalent
bodies can share machine code.  Expansion preserves every hardware operation,
control scope and identity, and introduces no execution boundary.
"""
from __future__ import annotations

from dataclasses import replace

from .expr import ScalarType, free_symbols
from .nodes import (
    Block, Call, For, If, OnArrival, Operation,
    RingFieldCascade, RingStreamCascade, SemanticProgram,
)
from .types import ValueKind
from .validation import DecodeError, validate_structure


_PARAMETER_KINDS = frozenset((
    "POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD", "VAR_POSITIONAL",
    "KEYWORD_ONLY", "VAR_KEYWORD",
))
_ARG_KINDS = frozenset((
    "none", "constant", "expression", "string", "enum", "value", "resource",
    "resource_group", "resource_array", "record", "tuple", "handle", "identity",
    "control_sequence",
))


def _fail(message, call=None):
    where = ""
    if call is not None and call.loc is not None:
        where = f"{call.loc.file}:{call.loc.line}:{call.loc.column}: "
    raise DecodeError(where + message)


def validate_calls(program: SemanticProgram) -> None:
    """Validate frozen call interfaces independently of the AST builder.

    Resource effects, shape constraints, buffer versions and consumption remain
    checked on the expanded body by the semantic verifier.  Here we check the
    extra function/call identities, bound signatures and lexical references
    which would otherwise disappear during expansion.
    """
    functions = {}
    identities = set()
    for function in program.functions:
        if not function.id or function.id in functions:
            _fail(f"duplicate or empty function identity {function.id!r}")
        identity = (function.module, function.qualname, function.loc.file,
                    function.loc.line, function.source_digest)
        if identity in identities:
            _fail(f"duplicate function source identity {function.qualname!r}")
        identities.add(identity)
        functions[function.id] = function
        names = set()
        for parameter in function.parameters:
            if not parameter.name.isidentifier() or parameter.name in names:
                _fail(f"{function.id}: duplicate or invalid parameter {parameter.name!r}")
            names.add(parameter.name)
            if parameter.kind not in _PARAMETER_KINDS:
                _fail(f"{function.id}: unsupported parameter kind {parameter.kind!r}")
        if not function.module or not function.qualname or not function.source_digest:
            _fail(f"{function.id}: missing function source identity")

    def has_call(block):
        for node in block.statements:
            if isinstance(node, Call):
                return True
            if isinstance(node, (For, OnArrival)) and has_call(node.body):
                return True
            if isinstance(node, If) and (has_call(node.then_body) or has_call(node.else_body)):
                return True
        return False

    if not program.functions and not has_call(program.body):
        return

    resources = {r.id: r for r in program.resources}
    calls = set()
    producers = {}
    all_nodes = set()
    for function in program.functions:
        all_nodes.add(function.id)

    def expression(value, symbols, call):
        if value is None:
            return
        unknown = free_symbols(value) - symbols
        if unknown:
            _fail(f"{call.id}: call binding references unavailable symbols {sorted(unknown)}", call)

    def address(value, symbols, call, *, template=()):
        resource = resources.get(value.resource)
        if resource is None:
            _fail(f"{call.id}: call binding references unknown resource {value.resource!r}", call)
        if len(value.indices) > len(resource.family_bounds):
            _fail(f"{call.id}: too many resource family indices for {resource.name}", call)
        if len(value.indices) + len(template) != len(resource.family_bounds):
            _fail(f"{call.id}: incomplete resource family address for {resource.name}", call)
        if template != resource.family_bounds[len(value.indices):]:
            _fail(f"{call.id}: resource array extents disagree with family {resource.name}", call)
        for index, bound in zip(value.indices, resource.family_bounds):
            expression(index, symbols, call)
            if index.type != ScalarType.INDEX:
                _fail(f"{call.id}: resource indices must be integer control expressions", call)
            if index.op == "const" and not 0 <= index.literal < bound:
                _fail(f"{call.id}: resource index outside [0, {bound})", call)

    def argument(arg, values, symbols, node_ids, call, *, template=()):
        if arg.kind not in _ARG_KINDS:
            _fail(f"{call.id}: unknown call argument kind {arg.kind!r}", call)
        payloads = (arg.expr is not None, arg.value is not None,
                    arg.resource is not None, bool(arg.items), arg.literal is not None)
        expected = {
            "none": (False, False, False, False, False),
            "constant": (True, False, False, False, False),
            "expression": (True, False, False, False, False),
            "string": (False, False, False, False, True),
            "enum": (False, False, False, False, True),
            "value": (False, True, False, False, False),
            "resource": (False, False, True, False, False),
            "identity": (False, False, False, False, True),
        }.get(arg.kind)
        if expected is not None and payloads != expected:
            _fail(f"{call.id}: malformed {arg.kind} call argument payload", call)
        if arg.kind == "handle":
            if arg.expr is not None or arg.value is not None or arg.literal is not None:
                _fail(f"{call.id}: malformed handle argument payload", call)
        elif arg.kind == "control_sequence":
            if arg.value is None or arg.expr is not None or arg.resource is not None or arg.literal is not None:
                _fail(f"{call.id}: malformed control-sequence argument payload", call)
            if [item.name for item in arg.items] != ["begin", "end", "element"]:
                _fail(f"{call.id}: control sequence requires begin/end/element bindings", call)
        elif expected is None and any((arg.expr is not None, arg.value is not None,
                                       arg.resource is not None, arg.literal is not None)):
            _fail(f"{call.id}: composite argument must store named child bindings", call)
        if arg.kind == "constant" and arg.expr.op != "const":
            _fail(f"{call.id}: constant argument requires a literal expression", call)
        if arg.expr is not None:
            expression(arg.expr, symbols, call)
        if arg.value is not None:
            actual = values.get(arg.value.id)
            if actual is None:
                _fail(f"{call.id}: call binding references unavailable value {arg.value.id!r}", call)
            if repr(actual) != repr(arg.value):
                _fail(f"{call.id}: value snapshot {arg.value.id!r} disagrees with its producer", call)
        if arg.resource is not None:
            address(arg.resource, symbols, call, template=template)
        if arg.kind == "identity":
            if arg.literal not in node_ids:
                _fail(f"{call.id}: call binding references unavailable identity {arg.literal!r}", call)
            producer = producers.get(arg.literal)
            if (arg.type_name == "setup" and
                    (not isinstance(producer, Operation) or producer.kind != "moe.setup")):
                _fail(f"{call.id}: setup identity must refer to a MoE workload setup", call)
            if arg.type_name == "operation" and not isinstance(producer, Operation):
                _fail(f"{call.id}: operation identity must refer to an operation", call)
        names = [item.name for item in arg.items]
        if len(set(names)) != len(names):
            _fail(f"{call.id}: duplicate composite binding names", call)
        if arg.kind == "tuple" and names != [str(i) for i in range(len(names))]:
            _fail(f"{call.id}: tuple bindings must use ordered element indices", call)
        if arg.kind == "resource_array":
            if names != ["count", "template"]:
                _fail(f"{call.id}: resource array requires count and one template", call)
            count = arg.items[0].argument
            if (count.kind != "constant" or count.expr is None or
                    count.expr.type != ScalarType.INDEX or count.expr.op != "const" or
                    count.expr.literal <= 0):
                _fail(f"{call.id}: resource array count must be a positive integer", call)
            if arg.items[1].argument.kind not in ("resource", "resource_group", "resource_array"):
                _fail(f"{call.id}: resource array requires a resource template", call)
        for item in arg.items:
            child_template = template
            if arg.kind == "resource_array" and item.name == "template":
                child_template += (arg.items[0].argument.expr.literal,)
            argument(item.argument, values, symbols, node_ids, call, template=child_template)

    def register(node):
        if node.id in all_nodes:
            _fail(f"duplicate IR identity {node.id!r}")
        all_nodes.add(node.id)
        producers[node.id] = node

    def walk(block, values, symbols, node_ids, context):
        # Arrivals preserve lexical values; loops/branches expose only explicit
        # joined results. Calls themselves do not introduce an execution scope.
        values, symbols, node_ids = values.copy(), symbols.copy(), node_ids.copy()
        for node in block.statements:
            register(node)
            if isinstance(node, Call):
                if node.function not in functions:
                    _fail(f"{node.id}: undefined function {node.function!r}", node)
                if node.id in calls:
                    _fail(f"duplicate call identity {node.id!r}", node)
                calls.add(node.id)
                if node.context != context:
                    _fail(f"{node.id}: call context differs from its enclosing arrival", node)
                expected = [p.name for p in functions[node.function].parameters]
                supplied = [a.name for a in node.arguments]
                if supplied != expected:
                    _fail(f"{node.id}: argument names/order do not match function signature", node)
                captured = [a.name for a in node.captures]
                if len(captured) != len(set(captured)):
                    _fail(f"{node.id}: duplicate captured binding names", node)
                for item in (*node.arguments, *node.captures):
                    argument(item.argument, values, symbols, node_ids, node)
                values, symbols, node_ids = walk(node.body, values, symbols, node_ids, context)
                argument(node.result, values, symbols, node_ids, node)
            elif isinstance(node, Operation):
                for value in node.outputs:
                    values[value.id] = value
                    if value.type.kind == ValueKind.CONTROL:
                        symbols.add(value.id)
            elif isinstance(node, For):
                inner = values.copy()
                if node.parameter is not None:
                    inner[node.parameter.id] = node.parameter
                walk(node.body, inner, symbols | {node.variable.id}, node_ids | {node.id}, context)
                if node.result is not None:
                    values[node.result.id] = node.result
            elif isinstance(node, If):
                walk(node.then_body, values, symbols, node_ids | {node.id}, context)
                walk(node.else_body, values, symbols, node_ids | {node.id}, context)
                for result in node.results:
                    values[result.value.id] = result.value
            elif isinstance(node, OnArrival):
                inner = values.copy()
                inner[node.parameter.id] = node.parameter
                local_symbols = symbols.copy()
                if isinstance(node, RingFieldCascade):
                    inner.update((v.id, v) for v in node.states)
                    local_symbols.update(b.parameter.id for b in node.cond)
                    if node.group is not None:
                        local_symbols.add(node.group.id)
                inside, _, inner_ids = walk(node.body, inner, local_symbols,
                                             node_ids | {node.id}, node.id)
                values.update(inside)
                node_ids.update(inner_ids)
                if isinstance(node, RingStreamCascade) and node.result is not None:
                    values[node.result.id] = node.result
                if isinstance(node, RingFieldCascade):
                    values.update((v.id, v) for v in node.results)
            node_ids.add(node.id)
        return values, symbols, node_ids

    walk(program.body, {}, {p.id for p in program.parameters}, set(), None)


def expand_program(program: SemanticProgram, *, validate: bool = True) -> SemanticProgram:
    """Splice instantiated Call bodies into their callers, preserving identities.

    This is the compatibility view used by the current full semantic checker
    and numerical executors. It never substitutes inputs or copies a reusable
    generic function body: each Call already owns its exact instantiated body.
    """
    if validate:
        validate_structure(program)
        validate_calls(program)

    def block(value):
        statements = []
        for node in value.statements:
            if isinstance(node, Call):
                statements.extend(block(node.body).statements)
            elif isinstance(node, (For, OnArrival)):
                statements.append(replace(node, body=block(node.body)))
            elif isinstance(node, If):
                statements.append(replace(node, then_body=block(node.then_body),
                                          else_body=block(node.else_body)))
            else:
                statements.append(node)
        return Block(tuple(statements))

    return replace(program, body=block(program.body), functions=())
