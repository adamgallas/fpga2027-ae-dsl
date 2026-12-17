"""Model-owned resource declarations and structural resource addresses.

The model declares a resource tree once. A field such as
``params.layers[layer].q_wgt.head[head]`` is a :class:`ResourceRef`: it is an
address of one declared leaf, not a tensor read. DRAM operations consume that
reference and create the actual wire. Array indices therefore remain control
expressions and never turn into Python data indexing.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..ir.expr import Expr, ScalarType, as_expr, format_expr, key
from ..ir.types import DType, Distribution, MetaLayout, ResourceRole, Space


@dataclass(frozen=True, eq=False, slots=True)
class ResourceSpec:
    """The immutable leaf declaration shared by model code."""

    space: Space
    shape: tuple[object, ...] | None = None
    dtype: DType = DType.F32
    role: ResourceRole = ResourceRole.REGION
    distribution: Distribution | None = None
    layout: MetaLayout | None = None
    append: object | None = None
    label: str | None = None
    window: object | None = None

    def named(self, label: str) -> "ResourceSpec":
        return replace(self, label=label)


def _path_text(path: tuple[object, ...]) -> str:
    text = ""
    for part in path:
        if isinstance(part, str):
            if part == "[*]": text += "[*]"
            else: text = f"{text}.{part}" if text else part
        else:
            text += f"[{format_expr(part)}]"
    return text


def _template_text(path: tuple[object, ...]) -> str:
    text = ""
    for part in path:
        if isinstance(part, str):
            if part == "[*]": text += "[*]"
            else: text = f"{text}.{part}" if text else part
        else:
            text += "[*]"
    return text


@dataclass(frozen=True, eq=False, slots=True)
class ResourceRef:
    """A leaf resource selected from a declaration tree."""

    spec: ResourceSpec
    path: tuple[object, ...]
    template_path: tuple[object, ...]
    bounds: tuple[int, ...] = ()

    @property
    def space(self): return self.spec.space
    @property
    def shape(self): return self.spec.shape
    @property
    def dtype(self): return self.spec.dtype
    @property
    def role(self): return self.spec.role
    @property
    def distribution(self): return self.spec.distribution
    @property
    def layout(self): return self.spec.layout
    @property
    def append(self): return self.spec.append
    @property
    def label(self): return self.spec.label
    @property
    def window(self): return self.spec.window

    @property
    def declaration_name(self) -> str:
        return _template_text(self.template_path)

    @property
    def display_name(self) -> str:
        return _path_text(self.path)

    @property
    def indices(self) -> tuple[Expr, ...]:
        return tuple(part for part in self.path if not isinstance(part, str))

    def _key(self) -> tuple:
        parts = []
        for part in self.path:
            parts.append(("field", part) if isinstance(part, str) else ("index", key(part)))
        return (id(self.spec), tuple(parts))

    def __hash__(self): return hash(self._key())
    def __eq__(self, other):
        return isinstance(other, ResourceRef) and self._key() == other._key()
    def __repr__(self): return self.display_name


class ResourceArray:
    """A fixed-size family of identical resource/group declarations."""

    __slots__ = ("count", "template", "_prefix", "_template_prefix", "_bounds")

    def __init__(self, count: int, template, *, _prefix=(), _template_prefix=(), _bounds=()):
        if type(count) is not int or count <= 0:
            raise ValueError("resource array count must be a positive integer")
        if not isinstance(template, (ResourceSpec, ResourceGroup, ResourceArray)):
            raise TypeError("resource array template must be a resource leaf, group or array")
        self.count = count
        self.template = template
        self._prefix = tuple(_prefix)
        self._template_prefix = tuple(_template_prefix)
        self._bounds = tuple(_bounds)

    def _view(self, prefix, template_prefix, bounds):
        return ResourceArray(self.count, self.template,
                             _prefix=prefix, _template_prefix=template_prefix,
                             _bounds=bounds)

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise TypeError("resource arrays accept one control index, not a slice")
        expr = as_expr(index)
        if expr.type != ScalarType.INDEX:
            raise TypeError("resource array index must be an integer control expression")
        if expr.op == "const" and not 0 <= expr.literal < self.count:
            raise IndexError(f"resource array index {expr.literal} outside [0, {self.count})")
        prefix = self._prefix + (expr,)
        template_prefix = self._template_prefix + ("[*]",)
        bounds = self._bounds + (self.count,)
        return _view(self.template, prefix, template_prefix, bounds)

    def __iter__(self):
        raise TypeError("resource arrays are addressed with [control_index], not iterated")

    def __repr__(self): return f"{_path_text(self._prefix)}[*]"

    def _iter_leaves(self):
        yield from _iter_leaves(self.template, self._prefix + ("[*]",),
                                self._template_prefix + ("[*]",),
                                self._bounds + (self.count,))


class ResourceGroup:
    """A named resource namespace; fields are model declarations."""

    __slots__ = ("_fields", "_prefix", "_template_prefix", "_bounds", "__dict__")

    def __init__(self, *, _prefix=(), _template_prefix=(), _bounds=(), **fields):
        if not fields:
            raise ValueError("a resource group must declare at least one field")
        for name, node in fields.items():
            if not isinstance(node, (ResourceSpec, ResourceGroup, ResourceArray)):
                raise TypeError(f"resource field {name!r} is not a resource node")
        self._fields = dict(fields)
        self._prefix = tuple(_prefix)
        self._template_prefix = tuple(_template_prefix)
        self._bounds = tuple(_bounds)

    def _view(self, prefix, template_prefix, bounds):
        return ResourceGroup(_prefix=prefix, _template_prefix=template_prefix,
                             _bounds=bounds, **self._fields)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._fields:
            raise AttributeError(f"resource group has no field {name!r}")
        return _view(self._fields[name], self._prefix + (name,),
                     self._template_prefix + (name,), self._bounds)

    def items(self):
        return tuple((name, _view(node, self._prefix + (name,),
                                  self._template_prefix + (name,), self._bounds))
                     for name, node in self._fields.items())

    def __iter__(self): return (node for _, node in self.items())

    def _iter_leaves(self):
        for name, node in self._fields.items():
            yield from _iter_leaves(node, self._prefix + (name,),
                                    self._template_prefix + (name,), self._bounds)


def _view(node, prefix, template_prefix, bounds):
    if isinstance(node, ResourceSpec):
        return ResourceRef(node, tuple(prefix), tuple(template_prefix), tuple(bounds))
    if isinstance(node, ResourceGroup):
        return node._view(prefix, template_prefix, bounds)
    if isinstance(node, ResourceArray):
        return node._view(prefix, template_prefix, bounds)
    raise TypeError(f"unknown resource node {type(node).__name__}")


def _iter_leaves(node, prefix, template_prefix, bounds):
    if isinstance(node, ResourceSpec):
        yield ResourceRef(node, tuple(prefix), tuple(template_prefix), tuple(bounds))
    elif isinstance(node, ResourceGroup):
        for name, child in node._fields.items():
            yield from _iter_leaves(child, prefix + (name,), template_prefix + (name,), bounds)
    elif isinstance(node, ResourceArray):
        yield from _iter_leaves(node.template, prefix + ("[*]",),
                                template_prefix + ("[*]",), bounds + (node.count,))


def dram(shape, *, dtype=DType.F32, role=ResourceRole.TOKEN) -> ResourceSpec:
    return ResourceSpec(Space.DRAM, tuple(shape), dtype, role, Distribution.shared())


def weight(shape, *, dtype=DType.F32) -> ResourceSpec:
    return dram(shape, dtype=dtype, role=ResourceRole.WEIGHT)


def embedding(shape, *, dtype=DType.F32) -> ResourceSpec:
    """Vocabulary table with a dedicated lookup port; may also be tied to lm_head."""
    return dram(shape, dtype=dtype, role=ResourceRole.EMBEDDING)


def token_ids(shape) -> ResourceSpec:
    """Host-provided vocabulary indices, not floating activation rows."""
    return dram(shape, dtype=DType.U32, role=ResourceRole.TOKEN_IDS)


def lookup_ids(shape) -> ResourceSpec:
    """External address-service output, indexed by request token position."""
    return dram(shape, dtype=DType.U32, role=ResourceRole.LOOKUP_IDS)


def meta(shape, *, dtype=DType.F32) -> ResourceSpec:
    return dram(shape, dtype=dtype, role=ResourceRole.META)


def rope(shape, *, dtype=DType.F32) -> ResourceSpec:
    return dram(shape, dtype=dtype, role=ResourceRole.ROPE)


def cache(shape, *, dtype=DType.F32) -> ResourceSpec:
    return dram(shape, dtype=dtype, role=ResourceRole.CACHE)


def swa_cache(shape, *, window, dtype=DType.F32) -> ResourceSpec:
    """Absolute logical token space, with bounded sliding retention."""
    return replace(cache(shape, dtype=dtype), window=window)


def moe(shape, *, dtype=DType.U32) -> ResourceSpec:
    """Route mailbox with (token_capacity, entry_capacity) and U32 metadata."""
    return ResourceSpec(Space.MOE, tuple(shape), dtype, ResourceRole.ROUTE,
                        Distribution.shared())


def actbuf(*, shape=None, dtype=DType.F32, append=None) -> ResourceSpec:
    return ResourceSpec(Space.ACT, None if shape is None else tuple(shape), dtype,
                        ResourceRole.REGION, append=append)


def vpubuf(*, shape=None, dtype=DType.F32) -> ResourceSpec:
    return ResourceSpec(Space.VPU, None if shape is None else tuple(shape), dtype)


def metabuf(*, shape=None, dtype=DType.F32, layout=MetaLayout.BROADCAST) -> ResourceSpec:
    return ResourceSpec(Space.META, None if shape is None else tuple(shape), dtype,
                        ResourceRole.REGION, Distribution.shared(), layout=layout)


def state(shape, *, dtype=DType.F32) -> ResourceSpec:
    """Off-chip recurrent matrix snapshot (no token axis)."""
    return dram(shape, dtype=dtype, role=ResourceRole.STATE)



def conv_state(shape, *, window, dtype=DType.F32) -> ResourceSpec:
    """Off-chip raw projections [max_tokens,channels], retaining causal taps."""
    return replace(dram(shape, dtype=dtype, role=ResourceRole.WINDOW), window=window)


class Resources:
    """Factory namespace for model resource declarations."""
    group = staticmethod(ResourceGroup)
    array = staticmethod(ResourceArray)
    dram = staticmethod(dram)
    weight = staticmethod(weight)
    embedding = staticmethod(embedding)
    token_ids = staticmethod(token_ids)
    lookup_ids = staticmethod(lookup_ids)
    meta = staticmethod(meta)
    rope = staticmethod(rope)
    cache = staticmethod(cache)
    swa_cache = staticmethod(swa_cache)
    conv_state = staticmethod(conv_state)
    state = staticmethod(state)
    moe = staticmethod(moe)
    actbuf = staticmethod(actbuf)
    vpubuf = staticmethod(vpubuf)
    metabuf = staticmethod(metabuf)


__all__ = [
    "ResourceArray", "ResourceGroup", "ResourceRef",
    "ResourceSpec", "Resources", "actbuf", "dram", "meta",
    "metabuf", "vpubuf", "weight", "embedding", "rope", "cache", "swa_cache", "conv_state", "moe", "token_ids", "lookup_ids", "state",
]
