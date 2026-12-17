"""Structural validation shared by semantic checks and JSON decoding."""
from __future__ import annotations
from dataclasses import fields, is_dataclass
import math
import types as pytypes
from typing import get_args, get_origin, get_type_hints, Union
from functools import lru_cache
from . import expr, nodes as ir


class DecodeError(ValueError):
    pass


@lru_cache(maxsize=None)
def _record_types(record):
    return get_type_hints(record)


def validate_structure(obj, expected=ir.SemanticProgram, path="program"):
    """Reject malformed hand-built records too, before any semantic traversal."""
    origin = get_origin(expected)
    args = get_args(expected)
    if origin in (Union, pytypes.UnionType):
        for option in args:
            try: validate_structure(obj, option, path); return
            except DecodeError: pass
        raise DecodeError(f"{path}: expected {expected}, got {type(obj).__name__}")
    if origin is tuple:
        if not isinstance(obj, tuple): raise DecodeError(f"{path}: expected tuple")
        if len(args) == 2 and args[1] is Ellipsis:
            for i, value in enumerate(obj): validate_structure(value, args[0], f"{path}[{i}]")
        else:
            if len(obj) != len(args): raise DecodeError(f"{path}: tuple length mismatch")
            for i, (value, t) in enumerate(zip(obj,args)): validate_structure(value,t,f"{path}[{i}]")
        return
    if expected is type(None):
        if obj is not None: raise DecodeError(f"{path}: expected null")
        return
    if isinstance(expected, type) and is_dataclass(expected):
        if type(obj) is not expected: raise DecodeError(f"{path}: expected {expected.__name__}")
        annotations = _record_types(expected)
        for f in fields(obj): validate_structure(getattr(obj,f.name),annotations[f.name],f"{path}.{f.name}")
        if expected is expr.Expr:
            _validate_expression_record(obj, path)
        return
    if type(obj) is not expected: raise DecodeError(f"{path}: expected {expected.__name__}, got {type(obj).__name__}")
    if expected is float and not math.isfinite(obj): raise DecodeError(f"{path}: nonfinite float")


def _validate_expression_record(x, path):
    if x.op == "const":
        try:
            correct = expr.const(x.literal).type == x.type
        except TypeError:
            correct = False
        if not correct or x.args or x.symbol is not None:
            raise DecodeError(f"{path}: malformed constant")
        return
    if x.op in ("lane_index", "sequence_item"):
        if x.type != expr.ScalarType.INDEX or x.args or x.literal is not None or x.symbol is not None:
            raise DecodeError(f"{path}: malformed lane index")
        return
    if x.op == "symbol":
        if not x.symbol or x.args or x.literal is not None:
            raise DecodeError(f"{path}: malformed symbol reference")
        return
    arities = {"add": 2, "sub": 2, "mul": 2, "floordiv": 2, "mod": 2,
               "ceildiv": 2, "min": 2, "max": 2, "eq": 2, "lt": 2, "le": 2,
               "gt": 2, "ge": 2, "and": 2, "or": 2, "not": 1, "select": 3}
    if x.op not in arities or len(x.args) != arities[x.op] or x.literal is not None or x.symbol is not None:
        raise DecodeError(f"{path}: malformed expression {x.op}")
    types = tuple(a.type for a in x.args)
    boolean = expr.ScalarType.BOOL
    if x.op in ("and", "or", "not"):
        good = x.type == boolean and all(t == boolean for t in types)
    elif x.op in ("eq", "lt", "le", "gt", "ge"):
        good = x.type == boolean and types[0] == types[1] and (x.op == "eq" or types[0] != boolean)
    elif x.op == "select":
        good = types[0] == boolean and types[1] == types[2] == x.type
    else:
        good = types[0] == types[1] == x.type and x.type != boolean
        if x.op in ("floordiv", "ceildiv", "mod"):
            good = good and x.type == expr.ScalarType.INDEX
    if not good:
        raise DecodeError(f"{path}: incompatible expression operand types")
