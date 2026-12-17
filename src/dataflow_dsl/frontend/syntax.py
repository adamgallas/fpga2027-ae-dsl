"""Source-backed, restricted Python AST elaboration into SemanticProgram.

Statements are interpreted by the compiler. No rewritten Python is compiled or
executed, and Python iterators never determine hardware execution structure.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import operator
import sys
import textwrap
import types
from enum import Enum
from contextvars import ContextVar
from dataclasses import dataclass, replace, is_dataclass
from weakref import WeakKeyDictionary

from .calls import role_of, target_of, pop_consumer, slot_consumer, terminal_consumer
from .builder import BuildError
from ..ir.expr import Expr, ScalarType, as_expr, logical, logical_not, select, minimum, maximum
from ..ir.nodes import Value, BranchResult, SourceSpan
from .source import current_source, source_at
from ..ir.types import ValueKind


class RuntimeCondition:
    def __init__(self, expression):
        self.expression = as_expr(expression)
        if self.expression.type != ScalarType.BOOL:
            raise BuildError('runtime when requires a boolean control expression, not VPU data')

    def __bool__(self):
        raise BuildError('runtime when requires source-backed semantic_program capture')


_MISSING = object()
_cache = WeakKeyDictionary()
_active = ContextVar('dataflow_ast_functions', default=())
_modules = ContextVar('dataflow_ast_modules', default=())
_pure_evaluation = ContextVar('dataflow_ast_pure_evaluation', default=False)


def semantic_helper(function):
    """Enroll a source-backed helper outside the entry's module/package."""
    function.__dataflow_helper__ = True
    return function


def _enrolled(function):
    module = getattr(function, '__module__', '') or ''
    if module.startswith('dataflow_dsl.') and not module.startswith(('dataflow_dsl.models.', 'dataflow_dsl.examples')):
        return False
    return (getattr(function, '__dataflow_helper__', False)
            or module.startswith('dataflow_dsl.models.')
            or any(module == root or module.startswith(root + '.') for root in _modules.get()))


def static_condition(value):
    from ..ir.control import ControlSequence
    if isinstance(value, (Expr, Value, RuntimeCondition, ControlSequence)):
        raise BuildError('symbolic conditions require if Control.when(...); VPU data cannot be a condition')
    if type(value) not in (int, float, bool, str, tuple, list, dict, type(None)) and not isinstance(value, Enum):
        raise BuildError('Python object truth protocols are unsupported; use a static scalar')
    return bool(value)


def static_value(value):
    if isinstance(value, (Expr, int, float, bool, type(None))):
        return value
    if type(value) is tuple:
        return tuple(static_value(v) for v in value)
    raise BuildError('static branches may only prepare scalar configuration; use if Control.when for execution paths')


def _names(nodes, context):
    return {n.id for statement in nodes for n in ast.walk(statement)
            if isinstance(n, ast.Name) and isinstance(n.ctx, context)}


def live_block(statements, after=()):
    live = set(after)
    for node in reversed(statements):
        live = live_before(node, live)
    return live


def live_before(node, after):
    if isinstance(node, ast.If):
        return live_block(node.body, after) | live_block(node.orelse, after) | _names([node.test], ast.Load)
    if isinstance(node, ast.With):
        body = live_block(node.body, after)
        for item in node.items:
            if item.optional_vars:
                body -= _names([item.optional_vars], ast.Store)
            body |= _names([item.context_expr], ast.Load)
        return body
    if isinstance(node, ast.For):
        targets = _names([node.target], ast.Store)
        live = live_block(node.orelse, after)
        while True:
            more = live | (live_block(node.body, live) - targets)
            if more == live:
                return (live - targets) | _names([node.iter], ast.Load)
            live = more
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        reads = _names([node], ast.Load)
        if isinstance(node, ast.AugAssign):
            reads |= _names([node.target], ast.Store)
        return (set(after) - _names([node], ast.Store)) | reads
    if isinstance(node, ast.Return):
        return _names([node], ast.Load)
    return set(after) | _names([node], ast.Load)


@dataclass(frozen=True)
class RangeSpec:
    begin: object
    end: object
    step: object


@dataclass(frozen=True)
class CompletedTile:
    """Only the explicit loop result survives its lexical iteration scope."""
    tile: object

    @property
    def result(self):
        return self.tile.result


class Returned(Exception):
    def __init__(self, value):
        self.value = value


@dataclass(frozen=True)
class FunctionSource:
    definition: ast.FunctionDef
    filename: str
    indent: int
    locals: frozenset[str]


def parse_function(function):
    cached = _cache.get(function)
    if cached is not None:
        return cached
    try:
        lines, first = inspect.getsourcelines(function)
    except (OSError, TypeError) as exc:
        raise BuildError(f'{function.__qualname__}: DSL capture requires inspectable Python source') from exc
    text = ''.join(lines)
    dedented = textwrap.dedent(text)
    indent = len(lines[0]) - len(lines[0].lstrip())
    tree = ast.parse(dedented)
    ast.increment_lineno(tree, first - 1)
    definition = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if definition is None:
        raise BuildError(f'{function.__qualname__}: expected an inspectable function definition')
    forbidden = (ast.While, ast.Try, ast.TryStar, ast.Match, ast.AsyncFor, ast.AsyncWith,
                 ast.Global, ast.Nonlocal, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom,
                 ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda,
                 ast.NamedExpr, ast.Delete, ast.ClassDef, ast.AsyncFunctionDef)
    for statement in definition.body:
        for node in ast.walk(statement):
            if isinstance(node, forbidden) or isinstance(node, ast.FunctionDef):
                label = 'global/nonlocal scope mutation' if isinstance(node, (ast.Global, ast.Nonlocal)) else type(node).__name__
                raise BuildError(f'{function.__code__.co_filename}:{node.lineno}:{node.col_offset + indent}: unsupported DSL syntax: {label}')
    params = {a.arg for a in (*definition.args.posonlyargs, *definition.args.args, *definition.args.kwonlyargs)}
    if definition.args.vararg:
        params.add(definition.args.vararg.arg)
    if definition.args.kwarg:
        params.add(definition.args.kwarg.arg)
    locals_ = _names(definition.body, ast.Store) | params
    for node in ast.walk(definition):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            locals_.update(a.asname or a.name.split('.')[0] for a in node.names)
    result = FunctionSource(definition, function.__code__.co_filename, indent, frozenset(locals_))
    _cache[function] = result
    return result


def merge_value(builder, node, left, right):
    if left is _MISSING or right is _MISSING:
        raise BuildError('runtime branch output must be defined on both paths')
    if left is right:
        return left, ()
    if isinstance(left, Value) and isinstance(right, Value):
        if left.type.kind != ValueKind.FLOW or right.type.kind != ValueKind.FLOW:
            raise BuildError('only flow values can join across runtime branches; pop after the branch')
        result = Value(builder._id('v'), left.type, node.id, context=builder._context)
        builder._values[result.id] = result
        return result, (BranchResult(result, left.id, right.id),)
    if isinstance(left, (Expr, int, float, bool)) and isinstance(right, (Expr, int, float, bool)):
        return select(node.condition, as_expr(left), as_expr(right)), ()
    if type(left) is tuple and type(right) is tuple and len(left) == len(right):
        pairs = [merge_value(builder, node, a, b) for a, b in zip(left, right)]
        return tuple(v for v, _ in pairs), tuple(j for _, joins in pairs for j in joins)
    raise BuildError('runtime branches cannot choose Python objects or resource identities; use one declared resource')


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
           ast.BitXor: operator.xor, ast.LShift: operator.lshift, ast.RShift: operator.rshift}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Is: operator.is_, ast.IsNot: operator.is_not}


class Elaborator:
    def __init__(self, function, args, kwargs):
        from .context import current_builder
        self.function = function
        self.source = parse_function(function)
        signature = inspect.signature(function)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        self.env = dict(bound.arguments)
        self.closure = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
        self.builder = current_builder()
        self.loop_depth = self.branch_depth = self.static_depth = 0
        self.expired = set()
        caller = current_source()
        self.call_path = (() if caller is None else caller.call_path) + (
            f'{function.__qualname__} at {caller.file}:{caller.line}' if caller is not None
            else f'{function.__qualname__} at {self.source.filename}:{self.source.definition.lineno}',)

    def span(self, node):
        return SourceSpan(self.source.filename, node.lineno, node.col_offset + self.source.indent, self.call_path)

    def error(self, node, message, *, cause=None):
        where = self.span(node)
        error = BuildError(f'{where.file}:{where.line}:{where.column}: {message}\n  ' + '\n  '.join(where.call_path))
        error._ast_location = True
        raise error from cause

    def located_error(self, node, exc):
        message = str(exc) if isinstance(exc, BuildError) else f'{type(exc).__name__}: {exc}'
        self.error(node, message, cause=exc)

    def lookup(self, node):
        name = node.id
        if name in self.env:
            return self.env[name]
        if name in self.expired:
            self.error(node, f'{name}: loop-local value is outside its scope; use an explicit loop result')
        if name in self.source.locals:
            self.error(node, f'{name}: local is not defined on this path')
        if name in self.closure:
            value = self.closure[name].cell_contents
            from .functions import record_capture
            record_capture(self.builder, name, value)
            return value
        if name in self.function.__globals__:
            value = self.function.__globals__[name]
            from .functions import record_capture
            record_capture(self.builder, name, value)
            return value
        if hasattr(builtins, name):
            return getattr(builtins, name)
        self.error(node, f'unknown name {name}')

    def expression(self, node, *, pure=False, consumer=None, direct=False):
        with source_at(self.span(node)):
            try:
                return self._expression(node, pure=pure, consumer=consumer, direct=direct)
            except Returned:
                raise
            except Exception as exc:
                if isinstance(exc, BuildError) and getattr(exc, '_ast_location', False):
                    raise
                self.located_error(node, exc)

    def _expression(self, node, *, pure=False, consumer=None, direct=False):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.lookup(node)
        if isinstance(node, ast.Attribute):
            obj = self.expression(node.value, pure=pure, consumer=consumer)
            if node.attr.startswith('__'):
                self.error(node, 'private Python introspection is not supported')
            if isinstance(obj, CompletedTile) and node.attr != 'result':
                self.error(node, 'only tile.result is available outside the loop scope')
            return self.attribute(node, obj)
        if isinstance(node, ast.Subscript):
            from .resources import ResourceArray
            obj = self.expression(node.value, pure=pure, consumer=consumer)
            if type(obj) not in (ResourceArray, tuple):
                self.error(node, 'subscript selects a resource or static tuple, not tensor data')
            index = self.expression(node.slice, pure=True)
            if type(obj) is tuple and type(index) is not int:
                self.error(node, 'Python tuple indices must be static; use resource arrays')
            return obj[index]
        if isinstance(node, (ast.Tuple, ast.List)):
            values = tuple(self.expression(n, pure=pure, consumer=consumer) for n in node.elts)
            return values if isinstance(node, ast.Tuple) else list(values)
        if isinstance(node, ast.Dict):
            result = {}
            for key_node, value_node in zip(node.keys, node.values):
                if key_node is None:
                    self.error(node, 'dictionary expansion is unsupported')
                key = self.expression(key_node, pure=True)
                if type(key) not in (str, int, bool):
                    self.error(key_node, 'dictionary keys must be static strings or integers')
                result[key] = self.expression(value_node, pure=pure, consumer=consumer)
            return result
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left = self.control_operand(node.left, self.expression(node.left, pure=True))
            right = self.control_operand(node.right, self.expression(node.right, pure=True))
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp):
            value = self.control_operand(node.operand, self.expression(node.operand, pure=True))
            if isinstance(node.op, ast.Not):
                return logical_not(value) if isinstance(value, Expr) else not static_condition(value)
            if isinstance(node.op, ast.USub): return -value
            if isinstance(node.op, ast.UAdd): return +value
            if isinstance(node.op, ast.Invert): return ~value
        if isinstance(node, ast.BoolOp):
            result = self.expression(node.values[0], pure=True)
            for part in node.values[1:]:
                if not isinstance(result, Expr):
                    truth = static_condition(result)
                    if (isinstance(node.op, ast.And) and not truth) or (isinstance(node.op, ast.Or) and truth):
                        return result
                other = self.expression(part, pure=True)
                result = logical('and' if isinstance(node.op, ast.And) else 'or', result, other) if isinstance(result, Expr) or isinstance(other, Expr) else other
            return result
        if isinstance(node, ast.Compare):
            left = self.control_operand(node.left, self.expression(node.left, pure=True))
            result = True
            for op, right_node in zip(node.ops, node.comparators):
                if type(op) not in _COMPARE:
                    self.error(node, 'unsupported comparison')
                right = self.control_operand(right_node, self.expression(right_node, pure=True))
                part = _COMPARE[type(op)](left, right)
                result = logical('and', result, part) if isinstance(result, Expr) or isinstance(part, Expr) else result and part
                if result is False:
                    break
                left = right
            return result
        if isinstance(node, ast.IfExp):
            if self.marked(node.test):
                self.error(node, 'write a runtime if/else statement instead of a conditional expression')
            condition = static_condition(self.expression(node.test, pure=True))
            self.check_static(node)
            result = self.expression(node.body if condition else node.orelse, pure=pure, consumer=consumer, direct=direct)
            return static_value(result)
        if isinstance(node, ast.Call):
            return self.call(node, pure=pure, consumer=consumer, direct=direct)
        self.error(node, f'unsupported expression {type(node).__name__}')

    def control_operand(self, node, value):
        from ..ir.control import ControlSequence
        if isinstance(value, ControlSequence):
            return value
        if isinstance(value, Value):
            if value.type.kind == ValueKind.CONTROL:
                return value.expr
            self.error(node, 'VPU data cannot participate in control arithmetic or comparisons')
        if type(value) in (Expr, int, float, bool, str, type(None)) or isinstance(value, Enum):
            return value
        self.error(node, 'implicit Python arithmetic/comparison protocols are unsupported')

    def attribute(self, node, obj):
        from .resources import ResourceGroup
        if isinstance(obj, types.ModuleType):
            if node.attr not in vars(obj):
                self.error(node, f'{ast.unparse(node.value)} (module {obj.__name__}) has no attribute {node.attr!r}')
            return vars(obj)[node.attr]
        if isinstance(obj, ResourceGroup):
            return obj.__getattr__(node.attr)
        descriptor = inspect.getattr_static(obj, node.attr, _MISSING)
        if descriptor is _MISSING:
            self.error(node, f'unknown attribute {node.attr}')
        if isinstance(descriptor, property):
            if (descriptor.fget.__module__.startswith('dataflow_dsl.')
                    and not descriptor.fget.__module__.startswith('dataflow_dsl.models.')):
                return descriptor.fget(obj)
            if is_dataclass(obj) and _enrolled(descriptor.fget):
                token = _pure_evaluation.set(True)
                try: return execute(descriptor.fget, obj)
                finally: _pure_evaluation.reset(token)
            self.error(node, 'unregistered Python property; use a read-only configuration field')
        if inspect.isfunction(descriptor):
            return descriptor if isinstance(obj, type) else types.MethodType(descriptor, obj)
        if isinstance(descriptor, (staticmethod, classmethod)):
            self.error(node, 'configuration factories belong outside DSL functions')
        if isinstance(descriptor, types.MemberDescriptorType):
            return descriptor.__get__(obj, type(obj))
        if hasattr(type(descriptor), '__get__'):
            if type(obj) in (list, dict, set):
                self.error(node, 'cannot mutate Python containers inside a DSL function')
            self.error(node, 'unregistered Python descriptor')
        return descriptor

    def marked(self, node):
        return isinstance(node, ast.Call) and role_of(self.expression(node.func, pure=True)) == 'condition'

    def call(self, node, *, pure, consumer, direct):
        function = self.expression(node.func, pure=True)
        role = role_of(function)
        if _pure_evaluation.get() and role not in ('pure', 'reference', 'record'):
            self.error(node, 'configuration properties cannot produce hardware effects')
        if pure and role not in ('pure', 'reference', 'record'):
            self.error(node, 'effectful call is not allowed in a pure expression; bind its result first')
        if consumer is not None and role not in ('pure', 'reference', 'record'):
            allowed = direct and ((role == 'pop' and pop_consumer(consumer))
                                  or (role == 'slot_read' and slot_consumer(consumer))
                                  or (role == 'terminal' and terminal_consumer(consumer)))
            if not allowed:
                if role == 'slot_read':
                    self.error(node, 'a local slot read must bind directly to a VPU operand')
                self.error(node, 'nested producer: bind the result to a wire before its consumer; pop belongs at a hardware operand')
        if role == 'helper' and not _enrolled(target_of(function)):
            self.error(node, 'uncaptured callable is not a registered pure function; declare a source-backed semantic_helper')
        if role == 'foreign':
            self.error(node, 'uncaptured callable: cannot mutate Python containers or execute arbitrary Python')
        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                values = self.expression(arg.value, pure=True)
                if type(values) is not tuple: self.error(arg, 'only a fixed tuple may be unpacked')
                args.extend(values)
            else:
                args.append(self.expression(arg, pure=role == 'condition', consumer=function, direct=True))
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                self.error(kw.value, 'dynamic keyword expansion is unsupported')
            kwargs[kw.arg] = self.expression(kw.value, pure=role == 'condition', consumer=function, direct=True)
        if role == 'range':
            from .calls import validate_native_call
            validate_native_call(function, args, kwargs)
            if kwargs or not 1 <= len(args) <= 3:
                self.error(node, 'range expects one to three positional bounds')
            bounds = (0, args[0], 1) if len(args) == 1 else (*args, 1) if len(args) == 2 else tuple(args)
            return RangeSpec(*bounds)
        if role == 'helper':
            target = target_of(function)
            if inspect.ismethod(function):
                args.insert(0, function.__self__)
            from .functions import invoke_helper
            return invoke_helper(target, args, kwargs)
        from .calls import validate_native_call
        validate_native_call(function, args, kwargs)
        if function is min or function is max:
            values = args[0] if len(args) == 1 else args
            values = [as_expr(value) if type(value) not in (int, float, bool) else value
                      for value in values]
            if any(isinstance(v, Expr) for v in values):
                result = values[0]
                for value in values[1:]:
                    result = (minimum if function is min else maximum)(result, value)
                return result
        return function(*args, **kwargs)

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            from .hardware.buffers import ActRegion
            if type(value) is ActRegion:
                self.builder.bind_act_region_name(value.resource, target.id)
            if isinstance(value, Expr) and value.op == 'symbol':
                self.builder.bind_parameter_name(value.symbol, target.id)
            self.env[target.id] = static_value(value) if self.static_depth else value
            self.expired.discard(target.id)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            from .hardware.moe import MoeBatch
            if type(value) is MoeBatch:
                value = (value.token_ids, value.count, value.expert_i)
            if type(value) is not tuple:
                self.error(target, 'unpacking requires a fixed tuple of references')
            if len(value) != len(target.elts):
                self.error(target, 'unpacking arity mismatch')
            for item, part in zip(target.elts, value):
                self.assign(item, part)
            return
        self.error(target, 'cannot mutate Python objects; use explicit DSL resource operations')

    def check_static(self, node):
        arms = [node.test, node.body, node.orelse] if isinstance(node, ast.IfExp) else [node.test, *node.body, *node.orelse]
        for arm in arms:
            for part in ast.walk(arm):
                if isinstance(part, (ast.With, ast.For, ast.Return, ast.Raise, ast.AugAssign)):
                    self.error(part, 'static branches cannot contain execution scopes or early exits; choose an entry/helper in the model factory, or use if Control.when for execution paths')
                if isinstance(part, ast.Call):
                    try:
                        role = role_of(self.expression(part.func, pure=True))
                    except BuildError:
                        role = 'unknown'
                    if role != 'pure':
                        self.error(part, 'static branches cannot select hardware operations or helper calls; choose an entry/helper in the model factory, or use if Control.when for execution paths')
                if isinstance(part, (ast.Assign, ast.AnnAssign)):
                    targets = part.targets if isinstance(part, ast.Assign) else [part.target]
                    if any(not isinstance(t, ast.Name) for t in targets):
                        self.error(part, 'static branches cannot mutate resources or Python objects')

    def specialize(self, statements):
        """Resolve explicit model options before liveness and loop-carried checks.

        Only parameters and closure constants exist here. Never mutate the cached
        source tree, which may be elaborated for a different model next time.
        """
        from .control import Control
        from copy import copy
        result = []
        for node in statements:
            if isinstance(node, ast.If) and isinstance(node.test, ast.Call):
                test = node.test
                if (isinstance(test.func, ast.Attribute) and test.func.attr == 'static'
                        and self.expression(test.func.value, pure=True) is Control):
                    if len(test.args) != 1 or test.keywords:
                        self.error(test, "Control.static expects one boolean configuration expression")
                    enabled = self.expression(test.args[0], pure=True)
                    if type(enabled) is not bool:
                        self.error(test, "Control.static requires a compile-time bool, use Control.when for runtime")
                    result.extend(self.specialize(node.body if enabled else node.orelse))
                    continue
            if isinstance(node, (ast.For, ast.With, ast.If)):
                node = copy(node)
                node.body = self.specialize(node.body)
                if isinstance(node, (ast.For, ast.If)):
                    node.orelse = self.specialize(node.orelse)
            result.append(node)
        return result

    def block(self, statements, after=()):
        live = set(after)
        following = []
        for node in reversed(statements):
            following.append(set(live))
            live = live_before(node, live)
        for node, live in zip(statements, reversed(following)):
            with source_at(self.span(node)):
                try:
                    self.statement(node, live)
                except Returned:
                    raise
                except Exception as exc:
                    if isinstance(exc, BuildError) and getattr(exc, '_ast_location', False):
                        raise
                    self.located_error(node, exc)

    def statement(self, node, live):
        if isinstance(node, ast.Pass): return
        if isinstance(node, ast.Expr):
            self.expression(node.value)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is None: return
            value = self.expression(node.value)
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                self.assign(target, value)
        elif isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                self.error(node, 'cannot mutate Python objects')
            self.assign(node.target, _BINARY[type(node.op)](
                self.control_operand(node.target, self.lookup(node.target)),
                self.control_operand(node.value, self.expression(node.value, pure=True))))
        elif isinstance(node, ast.If):
            dynamic = self.marked(node.test)
            if (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
                    and node.col_offset == node.orelse[0].col_offset
                    and dynamic != self.marked(node.orelse[0].test)):
                self.error(node, 'an if/elif chain cannot mix static conditions and Control.when')
            if dynamic:
                self.runtime_if(node, live)
            else:
                condition = static_condition(self.expression(node.test, pure=True))
                self.check_static(node)
                self.static_depth += 1
                try: self.block(node.body if condition else node.orelse, live)
                finally: self.static_depth -= 1
        elif isinstance(node, ast.For):
            self.loop(node)
        elif isinstance(node, ast.With):
            self.with_scope(node, live)
        elif isinstance(node, ast.Return):
            if self.loop_depth or self.branch_depth:
                self.error(node, 'runtime loops/branches do not support early exits')
            if isinstance(node.value, ast.Call) and role_of(self.expression(node.value.func, pure=True)) not in ('pure', 'reference', 'record'):
                self.error(node, 'bind the operation result to a variable before return')
            raise Returned(None if node.value is None else self.expression(node.value, pure=True))
        elif isinstance(node, ast.Assert):
            if not static_condition(self.expression(node.test, pure=True)):
                self.error(node, 'static assertion failed')
        elif isinstance(node, ast.ImportFrom):
            # Resolve already loaded DSL exports; no import hooks execute here.
            if node.level or not node.module or not (node.module == 'dataflow_dsl' or node.module.startswith('dataflow_dsl.')):
                self.error(node, 'imports belong outside DSL functions')
            module = sys.modules.get(node.module)
            if module is None: self.error(node, 'import the module before building the DSL program')
            for item in node.names:
                if item.name == '*': self.error(node, 'star imports are unsupported')
                self.env[item.asname or item.name] = getattr(module, item.name)
        else:
            self.error(node, f'unsupported statement {type(node).__name__}')

    def runtime_if(self, node, live):
        marker = self.expression(node.test)
        if not isinstance(marker, RuntimeCondition):
            self.error(node.test, 'runtime if must use Control.when')
        for part in ast.walk(node):
            if isinstance(part, ast.Return): self.error(part, 'runtime branches do not support early exits')
        initial = self.env.copy()
        expired = self.expired.copy()
        exports = sorted(_names([*node.body, *node.orelse], ast.Store) & live)
        paths = []
        def run(body):
            self.env = initial.copy()
            self.expired = expired.copy()
            self.branch_depth += 1
            try:
                self.block(body, exports)
                # Each branch must resolve its own pending transport before
                # joining two *live* flow values. Never select a DMA by name.
                for name in exports:
                    value = self.env.get(name)
                    if (isinstance(value, Value)
                            and value.type.kind in (ValueKind.DRAM_READ, ValueKind.RING_POP)):
                        with self.builder.on(value) as flow:
                            self.env[name] = flow
                paths.append(self.env.copy())
            finally:
                self.branch_depth -= 1
        try:
            self.builder.if_(marker.expression, lambda _: run(node.body), lambda _: run(node.orelse))
        finally:
            self.env = initial
            self.expired = expired
        branch = self.builder._blocks[-1][-1]
        joins = []
        for name in exports:
            result, edges = merge_value(self.builder, branch, paths[0].get(name, _MISSING), paths[1].get(name, _MISSING))
            self.env[name] = result
            joins.extend(edges)
        self.builder._blocks[-1][-1] = replace(branch, results=tuple(joins))

    def loop(self, node):
        from .control import Tile, TileRange
        if node.orelse:
            self.error(node, 'for/else is unsupported')
        if not isinstance(node.target, ast.Name):
            self.error(node.target, 'a temporal loop has one scalar or tile variable')
        iterator = self.expression(node.iter)
        if not isinstance(iterator, (RangeSpec, TileRange)):
            self.error(node.iter, 'temporal for requires range or tiles; Python iterable expansion is unsupported')
        for part in ast.walk(node):
            if isinstance(part, ast.Return): self.error(part, 'runtime loops do not support early exits')
        assigned = _names(node.body, ast.Store)
        recurrent = (assigned & live_block(node.body)) - {node.target.id}
        if recurrent:
            self.error(node, 'implicit loop-carried local variables are unsupported: ' + ', '.join(sorted(recurrent)) + '; use explicit buffer state or tiles carry')
        initial = self.env.copy()
        if isinstance(iterator, TileRange):
            begin, end, step = iterator.begin_expr, iterator.end_expr, iterator.step
            carry, export = iterator.carry, iterator.export
        else:
            begin, end, step = iterator.begin, iterator.end, iterator.step
            carry, export = None, True
        tile = None
        try:
            with self.builder.loop(begin, end, step, name=node.target.id, carry=carry, export=export) as index:
                value = index
                if isinstance(iterator, TileRange):
                    tile = value = Tile(index, as_expr(begin), as_expr(end), step,
                                        has_bounds=iterator.has_bounds, capture=self.builder.loop_capture())
                self.env[node.target.id] = value
                self.loop_depth += 1
                try: self.block(node.body)
                finally: self.loop_depth -= 1
        finally:
            self.env = initial
        for name in assigned | {node.target.id}:
            self.env.pop(name, None)
        self.expired.update(assigned | {node.target.id})
        if tile is not None:
            self.env[node.target.id] = CompletedTile(tile)
            self.expired.discard(node.target.id)

    def with_scope(self, node, live):
        if len(node.items) != 1:
            self.error(node, 'write one hardware scope per with statement')
        item = node.items[0]
        if not isinstance(item.context_expr, ast.Call):
            self.error(node, 'with requires Ring.cascade')
        function = self.expression(item.context_expr.func, pure=True)
        if role_of(function) == 'condition':
            self.error(node, 'use if Control.when(...), not a with block')
        if role_of(function) != 'scope':
            self.error(node, 'with requires Ring.cascade')
        manager = self.expression(item.context_expr)
        with manager as value:
            if item.optional_vars is not None:
                self.assign(item.optional_vars, value)
            self.block(node.body, live)


def execute(function, *args, **kwargs):
    active = _active.get()
    if function in active:
        raise BuildError(f'{function.__qualname__}: recursive DSL helpers are unsupported')
    token = _active.set((*active, function))
    roots = None
    if not active:
        roots = _modules.set((function.__globals__.get('__package__') or function.__module__,))
    try:
        elaborator = Elaborator(function, args, kwargs)
        try:
            elaborator.block(elaborator.specialize(elaborator.source.definition.body))
        except Returned as result:
            return result.value
    finally:
        _active.reset(token)
        if roots is not None:
            _modules.reset(roots)
