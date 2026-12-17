"""Resolved callable roles for the source language, separate from IR contracts.

Only these native interfaces may execute during AST elaboration. Ordinary
helpers are interpreted as source; arbitrary Python callbacks are never run.
"""
from dataclasses import is_dataclass
from functools import lru_cache
import builtins
import inspect
import math
from types import BuiltinFunctionType, FunctionType, MethodType


@lru_cache(maxsize=1)
def native_calls():
    from . import control as f
    from .hardware.dram import _Dram
    from .hardware.buffers import _ActBuf, _VpuBuf, _VpuStateReg, _MetaBuf, _WkvBuf, _Region, _Slot, ActRegion, VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter, MetaRegion, ActRow, VpuRow, RegionWriter, ActLane
    from .hardware.ring import _Ring
    from .hardware.moe import MoeRoutes, _MoeScore, _Moe
    from ..ir import expr
    from .selection import _TopK, _Sparse, TopKRegion, SparseRegion, WkvEntry
    from .cascade import CascadeCapture
    from .field_cascade import FieldCascadeCapture
    from .ring_queue import RingQueue

    roles = {fn: 'pure' for fn in (
        min, max, abs, len, int, float, bool, tuple,
        math.sqrt, math.ceil, math.floor, math.isfinite,
        expr.as_expr, expr.const, expr.minimum, expr.maximum, expr.ceil_div,
        expr.logical, expr.logical_not, expr.same_expr,
    )}
    roles[builtins.range] = roles[f.range] = 'range'
    roles[f.tiles] = 'tiles'
    classes = (
        f._Control, f._Lane, _Dram, _ActBuf, _VpuBuf, _VpuStateReg, _MetaBuf,
        _WkvBuf, _Ring, _Region, _Slot, ActRegion,
        VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter, MetaRegion, ActRow, VpuRow, RegionWriter, ActLane,
        MoeRoutes, _MoeScore, _Moe, f.Tile,
        _TopK, _Sparse, TopKRegion, SparseRegion, WkvEntry,
        CascadeCapture, FieldCascadeCapture, RingQueue,
    )
    for cls in classes:
        for name, method in vars(cls).items():
            if name.startswith('_') or not inspect.isfunction(method):
                continue
            role = 'operation'
            if name in ('at', 'row') or cls is f._Lane:
                role = 'reference'
            elif cls is _Slot and name == 'read':
                role = 'slot_read'
            elif name == 'pop':
                role = ('terminal' if cls in (CascadeCapture, FieldCascadeCapture)
                        else 'receive' if cls in (_Ring, RingQueue)
                        else 'pop')
            elif cls is f._Control and name == 'when':
                role = 'condition'
            elif cls is _Ring and name == 'cascade':
                role = 'scope'
            roles[method] = role
    from .hardware import vpu
    roles.update({fn: 'operation' for fn in arithmetic_calls()})
    roles[vpu.hold] = roles[vpu.slot] = roles[vpu.scalar_slot] = 'operation'
    return roles


def target_of(function):
    return function.__func__ if type(function) is MethodType else function


def role_of(function):
    target = target_of(function)
    # Hashing an arbitrary callable can itself invoke user code. Only native
    # function objects are candidates for this identity-based dispatch table.
    role = (native_calls().get(target)
            if type(target) in (FunctionType, BuiltinFunctionType, type) else None)
    if role is not None:
        return role
    if type(target) is type and is_dataclass(target):
        # Validation runs before construction, including rejected custom or
        # default-factory initializers. Never classify a constructor as a helper.
        return 'record'
    return 'helper' if type(target) is FunctionType else 'foreign'


@lru_cache(maxsize=1)
def vpu_arithmetic_calls():
    from .hardware import vpu
    from ..semantics.ops import CONTRACTS, is_vpu_operator
    return frozenset(getattr(vpu, name) for name in vpu.__all__
                     if f'vpu.{name}' in CONTRACTS and is_vpu_operator(f'vpu.{name}'))


@lru_cache(maxsize=1)
def arithmetic_calls():
    """Only explicitly exported hardware callables may consume inline pops."""
    from .hardware import gemm
    return vpu_arithmetic_calls() | frozenset(getattr(gemm, name) for name in gemm.__all__)


def slot_consumer(function):
    target = target_of(function)
    return type(target) is FunctionType and target in vpu_arithmetic_calls()


def pop_consumer(function):
    target = target_of(function)
    from .hardware.dram import _Dram
    return type(target) is FunctionType and (target in arithmetic_calls() or target in (
        _Dram.write_token_entry, _Dram.write_token_at, _Dram.write_cache_entry,
    ))


def terminal_consumer(function):
    from .hardware.dram import _Dram
    return target_of(function) is _Dram.write_state


def _record_constructor_error(record):
    """Generated record initializers may only store the explicit references."""
    from dataclasses import MISSING, fields
    from types import MemberDescriptorType

    if type(record) is not type or not is_dataclass(record):
        return 'record construction requires an ordinary frozen dataclass'
    if not record.__dataclass_params__.frozen:
        return 'record construction requires a frozen dataclass'
    init = inspect.getattr_static(record, '__init__', None)
    if (not inspect.isfunction(init)
            or init.__code__.co_filename != '<string>'
            or init.__code__.co_name != '__init__'):
        return 'record constructors cannot have custom initialization'
    if inspect.getattr_static(record, '__post_init__', None) is not None:
        return 'record constructors cannot execute __post_init__'
    if inspect.getattr_static(record, '__new__', None) is not object.__new__:
        return 'record constructors cannot execute custom __new__'
    for item in fields(record):
        if item.default_factory is not MISSING:
            return 'record constructors cannot execute default_factory callbacks'
        descriptor = inspect.getattr_static(record, item.name, MISSING)
        if (descriptor is not MISSING and not isinstance(descriptor, MemberDescriptorType)
                and hasattr(type(descriptor), '__set__')):
            return 'record constructors cannot initialize descriptor fields'
    return None


def _control_scalar(value):
    from ..ir.expr import Expr, Symbol
    from ..ir.nodes import Value
    from ..ir.types import ValueKind

    return (type(value) in (int, float, bool, Expr, Symbol)
            or (type(value) is Value and value.type.kind == ValueKind.CONTROL))


@lru_cache(maxsize=1)
def _reference_types():
    from .control import Tile, TileRange
    from .hardware.buffers import ActRegion, VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter, MetaRegion, ActRow, VpuRow, RegionWriter, ActLane
    from .hardware.moe import MoeRoutes
    from ..ir.expr import Expr, Symbol, ScalarType, Stage
    from ..quantization import DynamicInt, FloatFormat
    from ..layout import NormConvention
    from ..ir.control import ControlSequence
    from ..ir.types import DType, MetaLayout, Space, ResourceRole, ValueKind, DistributionKind
    from ..ir.nodes import Value, ResourceDecl, ResourceAddress, VersionRef
    from .resources import (
        ResourceArray, ResourceGroup, ResourceRef, ResourceSpec,
    )
    from .selection import TopKRegion, SparseRegion, WkvEntry
    from .ring_queue import RingQueue

    return frozenset((
        NormConvention, DynamicInt, FloatFormat, Expr, Symbol, Value, ControlSequence, ResourceDecl, ResourceAddress, VersionRef,
        ScalarType, Stage, DType, MetaLayout, Space, ResourceRole, ValueKind, DistributionKind,
        ResourceArray, ResourceGroup, ResourceRef, ResourceSpec,
        ActRegion, VpuRegion, StateRegRegion, VpuSlot, ScalarSlot, SlotWriter, MetaRegion, ActRow, VpuRow, RegionWriter, ActLane,
        MoeRoutes, Tile, TileRange, TopKRegion, SparseRegion, WkvEntry, RingQueue,
    ))


def _stored_value(value):
    """Safe tuple/record payloads cannot hide a Python iteration protocol."""
    if type(value) in (int, float, bool, str, type(None)) or type(value) in _reference_types():
        return True
    if type(value) in (tuple, list):
        return all(_stored_value(item) for item in value)
    return False


def validate_native_call(function, args, kwargs):
    """Reject implicit callbacks before invoking an allowed Python primitive.

    Call identity alone does not make ``int(obj)``, ``tuple(obj)`` or
    ``min(values, key=callback)`` pure. This guard validates native scalar
    operations, reference-only records, and hardware arguments before their
    shape/control conversion can invoke an unknown host object's protocol.
    Operation-specific shape and port checks remain in the semantic rules.
    """
    from .builder import BuildError
    from ..ir import expr

    target = target_of(function)
    role = role_of(function)
    if role == 'record':
        error = _record_constructor_error(target)
        if error is not None:
            raise BuildError(error)
        if not all(_stored_value(v) for v in (*args, *kwargs.values())):
            raise BuildError('record fields must be scalars or known DSL references')
        return
    if role in ('operation', 'reference', 'range', 'tiles', 'condition', 'scope',
                'pop', 'slot_read', 'receive', 'terminal'):
        if not all(_stored_value(v) for v in (*args, *kwargs.values())):
            raise BuildError('hardware arguments must be scalars, tuples, or known DSL references; '
                             'implicit host object protocols are unsupported')
        return
    if role != 'pure':
        return
    if target in (min, max):
        if kwargs:
            raise BuildError('min/max do not accept key callbacks or keyword options in DSL code')
        values = args
        if len(args) == 1:
            if type(args[0]) not in (tuple, list):
                raise BuildError('min/max require scalar arguments or a static tuple/list')
            values = args[0]
        if not all(_control_scalar(v) for v in values):
            raise BuildError('min/max operands must be numeric scalars or control expressions')
        return
    if target is tuple:
        if kwargs or len(args) > 1:
            raise BuildError('tuple accepts one static tuple/list of references')
        if args and (type(args[0]) not in (tuple, list) or not _stored_value(args[0])):
            raise BuildError('tuple accepts a static tuple/list; arbitrary iteration is unsupported')
        return
    if target is len:
        if kwargs or len(args) != 1 or type(args[0]) not in (tuple, list, str):
            raise BuildError('len requires a static tuple/list/string')
        return
    if target in (abs, int, float, bool, math.sqrt, math.ceil, math.floor, math.isfinite):
        if kwargs or len(args) > 1 or not all(type(v) in (int, float, bool) for v in args):
            raise BuildError('numeric native conversion requires static numeric scalars; '
                             'runtime control values cannot become Python values')
        return
    if target in (expr.as_expr, expr.const, expr.minimum, expr.maximum, expr.ceil_div,
                  expr.logical, expr.logical_not, expr.same_expr):
        values = list(args)
        keywords = dict(kwargs)
        if target is expr.logical:
            operation = values.pop(0) if values else keywords.pop('op', None)
            if type(operation) is not str or operation not in ('and', 'or'):
                raise BuildError('logical requires a literal and/or operation')
        if not all(_control_scalar(v) for v in (*values, *keywords.values())):
            raise BuildError('expression operands must be numeric scalars or control expressions')
        return
    raise BuildError('native callable has no scalar argument contract')
