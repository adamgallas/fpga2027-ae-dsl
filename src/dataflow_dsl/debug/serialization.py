"""Strict, versioned semantic IR JSON. Decoding does not certify semantics."""
from __future__ import annotations
from dataclasses import fields, is_dataclass
from enum import Enum
import json
from ..ir import expr, nodes as ir, types
from .. import quantization
from ..ir.validation import DecodeError, validate_structure


SCHEMA_VERSION = 46  # Immutable VPU operands. Accept prior programs from 44 and 45.


# Older artifacts used family names for identical operation records.
# Upgrade only Operation.kind, leaving user resource names and labels alone.
_ROTARY_KINDS = {
    "vpu.rope_llama": "vpu.rope_full",
    "vpu.rope_qwen3": "vpu.rope_full",
    "vpu.rope_gpt_oss": "vpu.rope_full",
    "vpu.rope_gemma4_local": "vpu.rope_full",
    "vpu.rope_qwen35": "vpu.rope_prefix",
    "vpu.rope_qwen4": "vpu.rope_prefix",
    "vpu.rope_gemma4_global": "vpu.rope_quarter",
}


MODULES = (expr, ir, types, quantization)
RECORDS = {c.__name__: c for m in MODULES for c in vars(m).values()
           if isinstance(c, type) and is_dataclass(c) and c.__module__ == m.__name__ and c is not expr.Facts}
ENUMS = {c.__name__: c for m in MODULES for c in vars(m).values()
         if isinstance(c, type) and issubclass(c, Enum) and c is not Enum}


def _encode(obj):
    if isinstance(obj, Enum): return {"enum": type(obj).__name__, "value": obj.value}
    if is_dataclass(obj): return {"node": type(obj).__name__, "fields": {f.name:_encode(getattr(obj,f.name)) for f in fields(obj)}}
    if isinstance(obj, tuple): return [_encode(v) for v in obj]
    if obj is None or type(obj) in (str,int,bool,float): return obj
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def _decode(obj, version):
    if isinstance(obj,list): return tuple(_decode(v, version) for v in obj)
    if isinstance(obj,dict):
        if set(obj) == {"enum","value"}:
            if version < 46 and obj['enum'] == 'ResourceRole' and obj['value'] == 'hold':
                raise DecodeError("VPU hold requires semantic schema 46")
            if obj['enum'] == 'Scale' and (version < 45 or type(obj['value']) is not int):
                raise DecodeError("invalid quantization scale")
            if obj['enum'] not in ENUMS: raise DecodeError("unknown enum")
            try: return ENUMS[obj['enum']](obj['value'])
            except (ValueError,TypeError) as exc: raise DecodeError(str(exc)) from exc
        if set(obj) != {"node","fields"} or obj['node'] not in RECORDS:
            raise DecodeError("unknown record or unexpected fields")
        cls=RECORDS[obj['node']]
        if version < 45 and (cls is ir.QuantAttrs or cls.__module__ == quantization.__name__):
            raise DecodeError("typed quantization requires semantic schema 45")
        if not isinstance(obj['fields'],dict) or set(obj['fields']) != {f.name for f in fields(cls)}:
            raise DecodeError(f"{cls.__name__}: missing or unknown fields")
        if version < 46 and cls is ir.Operation and obj['fields']['kind'] == 'vpu.hold':
            raise DecodeError("VPU hold requires semantic schema 46")
        try:
            values = {name:_decode(value, version) for name,value in obj['fields'].items()}
            if cls is ir.Operation:
                values["kind"] = _ROTARY_KINDS.get(values["kind"], values["kind"])
            return cls(**values)
        except (TypeError, ValueError) as exc:
            raise DecodeError(str(exc)) from exc
    return obj


def _object(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise DecodeError(f"duplicate JSON key {k}")
        result[k]=v
    return result


def to_json(program: ir.SemanticProgram, *, indent=2):
    validate_structure(program)
    return json.dumps({"artifact_kind":"semantic_program","schema_version":SCHEMA_VERSION,"program":_encode(program)},
                      ensure_ascii=False,allow_nan=False,indent=indent)+"\n"


def from_json(text: str):
    try:
        raw=json.loads(text,object_pairs_hook=_object,parse_constant=lambda s: (_ for _ in ()).throw(DecodeError(f"invalid number {s}")))
        if not isinstance(raw,dict) or set(raw)!={"artifact_kind","schema_version","program"}:
            raise DecodeError("invalid semantic artifact envelope")
        if raw['artifact_kind']!='semantic_program' or type(raw['schema_version']) is not int or raw['schema_version'] not in (44, 45, SCHEMA_VERSION):
            raise DecodeError("unsupported artifact kind or schema version")
        program=_decode(raw['program'], raw['schema_version']); validate_structure(program)
        return program
    except (json.JSONDecodeError,KeyError,TypeError,RecursionError) as exc:
        raise DecodeError(str(exc)) from exc
