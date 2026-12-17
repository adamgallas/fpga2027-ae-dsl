"""Semantic IR construction shared by the AST frontend and direct builder API."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace
import inspect

from ..ir.expr import ScalarType, Stage, Symbol, as_expr, const, same_expr, free_symbols, substitute, select, minimum
from ..ir.nodes import RegionCarry
from ..ir.nodes import MetaSelectAttrs, RowAttrs, MetaShiftAttrs, Block, ControlRangeAttrs, EmptyAttrs, For, Hardware, If, OnArrival, Operation, RingSendAttrs, RingReceiveAttrs, MetaReadAttrs, MetaEntriesAttrs, StateReadAttrs, EmbeddingAttrs, LookupAttrs, GroupWriteAttrs, RingAttrs, VersionMerge, LoopVersionMerge, Yield, IndexedRangeAttrs, MoeReadAttrs, MoePublishAttrs, MoeScoreAttrs, MoeSetupAttrs, RangeAttrs, ResourceAddress, ResourceAttrs, ResourceDecl, SemanticProgram, SourceSpan, Value, VersionRef
from ..semantics.ops import effects_for, is_vpu_operator, output_types
from ..ir.nodes import RingFieldCascade, RingStreamCascade, Effect, EffectKind
from ..semantics.ring import (
    RingDomain, RingMessage, traffic_key, is_neighbor_send, take_receives, RingMatchError,
)
from .resources import (
    ResourceArray, ResourceGroup, ResourceRef, ResourceSpec,
)
from ..ir.types import DType, Distribution, DistributionKind, MetaLayout, ResourceRole, Space, ValueKind, ValueType


class BuildError(ValueError):
    pass


class _LoopCapture:
    def __init__(self, builder, loop, input=None, export=True):
        self.builder, self.loop = builder, loop
        self.result, self.input = None, input
        self.export = export
        self.region_initial = None
        self.region_carries = ()
        self.region_domain = None
        self.region_depth = None
        self.region_end = None
        self.region_initial_versions = ()

    def emit(self, value):
        if self.region_initial is not None:
            return self.emit_regions(value)
        # A pass-through loop still consumes its DMA or ring arrival. Bind
        # the yield at that receiver without synthesizing a VPU operation.
        if (self.builder._infer_arrivals and self.builder._context is None
                and isinstance(value, Value) and value.type.kind in (ValueKind.DRAM_READ, ValueKind.RING_POP)):
            from .arrivals import bind_arrival
            with bind_arrival(self.builder, value) as flow:
                return self.emit(flow)
        if not isinstance(value, Value) or value.type.kind is not ValueKind.FLOW:
            raise BuildError("loop export must be a flow value")
        if self.export and self.result is None:
            self.result = Value(self.builder._id("v"), value.type, self.loop)
        node = Yield(self.builder._id("y"), self.loop, value.id, self.builder._loc())
        self.builder._blocks[-1].append(node)
        return value

    def emit_regions(self, values):
        from .hardware.buffers import ActRegion, StateRegRegion, ScalarSlot
        if self.region_carries:
            raise BuildError('region carry must emit exactly once at the end of its loop body')
        if len(self.builder._blocks) != self.region_depth:
            raise BuildError('region carry emit must be unconditional in its own loop body')
        if not isinstance(values, tuple) or len(values) != len(self.region_initial):
            raise BuildError('region carry emit must match the initial tuple of regions')
        variable, begin, end, step = self.region_domain
        last = begin + ((end - begin - 1) // step) * step
        results, carries = [], []
        for initial, parameter, value, initial_version in zip(
            self.region_initial, self.input, values, self.region_initial_versions,
        ):
            if not isinstance(value, (ActRegion, StateRegRegion, ScalarSlot)):
                raise BuildError('region carry supports ActBuf and scalar slot handles only')
            source, prior = self.builder._resource(value.resource), self.builder._resource(initial.resource)
            if source.space != prior.space or source.dtype != prior.dtype:
                raise BuildError('region carry must retain the operand space and dtype')
            if source.shape is None or prior.shape is None or len(source.shape) != len(prior.shape):
                raise BuildError('region carry requires explicit shapes of equal rank')
            result_shape = tuple(
                (end - begin - 1) % step + 1
                if (same_expr(a, minimum(step, end - variable))
                    and same_expr(b, minimum(step, end - (begin - step))))
                else select(end > begin, substitute(a, {variable.symbol: last}), b)
                for a, b in zip(source.shape, prior.shape)
            )
            resource = self.builder._declare(source.name + '_result', source.space, source.dtype,
                                             result_shape, prior.distribution, uses=prior.uses)
            self.builder._versions[resource.id] = VersionRef(resource.id, self.loop)
            results.append(type(value)(resource))
            carries.append(RegionCarry(prior.id, parameter.resource.id, source.id, resource.id,
                                       initial_version,
                                       self.builder._versions.get(source.id)))
        self.result, self.region_carries = tuple(results), tuple(carries)
        self.region_end = len(self.builder._blocks[-1])
        return values


class ProgramBuilder:
    def __init__(self, name: str | None = None, *, m: int = 8, bk: int = 64, resources=None, hardware: Hardware | None = None):
        self.name = name or "program"
        self.hardware = hardware if hardware is not None else Hardware(m, bk)
        self._next = 0
        self._blocks = [[]]
        self._resources = {}
        # Keep the declaration object itself as the key.  Using ``id(spec)``
        # without retaining ``spec`` lets Python reuse an id for a later
        # temporary declaration and silently aliases two resources.
        self._spec_resources = {}
        self._parameters = []
        self._unnamed_parameters = set()
        self._unnamed_act_regions = set()
        self._preconditions = []
        self._shapes = {}
        self._pending_lanes = set()
        self._versions = {}
        self._values = {}
        self._fifo = []
        self._ring_pending = []
        self._context = None
        self._infer_arrivals = False
        self._inferred = set()
        self._received = {}
        self._loop_captures = []
        self._functions = {}
        self._call_count = 0
        self._helper_capture = None
        self.wkv = self._declare("rhs_fifo", Space.WKV, DType.F32, None,
                                 Distribution.shared(), ResourceRole.FIFO)
        self.ring = self._declare("ring", Space.RING, DType.F32, None,
                                  Distribution.shared(), ResourceRole.FIFO)
        if resources is not None:
            self.register_resources(resources)

    def _id(self, prefix):
        value = f"{prefix}{self._next}"
        self._next += 1
        return value

    def _loc(self):
        from .source import current_source
        source = current_source()
        if source is not None:
            return source
        frame = inspect.currentframe().f_back
        try:
            while frame:
                module = frame.f_globals.get('__name__', '')
                if (not module.startswith('dataflow_dsl.')
                        or module.startswith(('dataflow_dsl.models.', 'dataflow_dsl.examples.'))):
                    break
                frame = frame.f_back
            if frame:
                return SourceSpan(frame.f_code.co_filename, frame.f_lineno)
        finally:
            del frame
        return None

    def param(self, name=None, *, type=ScalarType.INDEX, lower=None, upper=None,
              stage=Stage.CONTROL, lane_extent=None):
        infer_name = name is None
        name = name or f"p{len(self._parameters)}"
        s = Symbol(self._id("s"), name, type, stage, lower, upper,
                   as_expr(lane_extent) if lane_extent is not None else None)
        self._parameters.append(s)
        if infer_name:
            self._unnamed_parameters.add(s.id)
        return s.expr

    def bind_parameter_name(self, symbol, name):
        """Keep the first source binding as a label, without changing identity."""
        if symbol not in self._unnamed_parameters:
            return
        self._parameters = [replace(p, name=name) if p.id == symbol else p
                            for p in self._parameters]
        self._unnamed_parameters.remove(symbol)

    def bind_act_region_name(self, resource, name):
        """Preserve the first AST variable label; aliases never change identity."""
        if resource.id in self._unnamed_act_regions:
            self._resources[resource.id] = replace(self._resources[resource.id], name=name)
            self._unnamed_act_regions.remove(resource.id)

    def require(self, predicate):
        predicate = as_expr(predicate)
        if len(self._blocks) != 1 or self._helper_capture is not None:
            raise BuildError("entry preconditions must be declared outside helpers, loops and branches")
        if predicate.type != ScalarType.BOOL or free_symbols(predicate) - {s.id for s in self._parameters}:
            raise BuildError("entry preconditions may only use boolean expressions of entry parameters")
        self._preconditions.append(predicate)

    def _declare(self, name, space, dtype, shape, distribution, role=ResourceRole.REGION,
                uses=None, layout=None, family_bounds=(), append=None, window=None, meta_entries=None):
        r = ResourceDecl(self._id("r"), name, space, dtype,
                         tuple(as_expr(x) for x in shape) if shape is not None else None,
                         distribution, role, as_expr(uses) if uses is not None else None,
                         layout, tuple(family_bounds), self._loc(),
                         as_expr(append) if append is not None else None,
                         as_expr(window) if window is not None else None,
                         as_expr(meta_entries) if meta_entries is not None else None)
        self._resources[r.id] = r
        if r.shape is not None:
            self._shapes[r.id] = r.shape
        return r

    def register_resources(self, resources):
        """Register each resource leaf once per declaration path."""
        if isinstance(resources, (ResourceGroup, ResourceArray)):
            for ref in resources._iter_leaves():
                self._bind_ref(ref)
        elif isinstance(resources, ResourceRef):
            self._bind_ref(resources)
        elif isinstance(resources, ResourceSpec):
            path = (resources.label or "resource",)
            self._bind_ref(ResourceRef(resources, path, path))
        else:
            raise BuildError("resources must be a ResourceGroup, ResourceArray, ResourceRef, or ResourceSpec")

    def _bind_ref(self, ref):
        key = (ref.spec, ref.template_path)
        if key not in self._spec_resources:
            self._spec_resources[key] = self._declare(
                ref.declaration_name, ref.space, ref.dtype, ref.shape,
                ref.distribution or Distribution.shared(), ref.role,
                layout=ref.layout, family_bounds=ref.bounds, append=ref.append, window=ref.window,
            )

    def _resource(self, resource):
        if isinstance(resource, ResourceRef):
            key = (resource.spec, resource.template_path)
            if key not in self._spec_resources:
                raise BuildError("resource object is not registered in this program")
            return self._spec_resources[key]
        if isinstance(resource, ResourceSpec):
            keys = [key for key in self._spec_resources if key[0] is resource]
            if not keys:
                raise BuildError(
                    "resource object is not registered in this program; "
                    "declare it in the model Resources.group tree first"
                )
            return self._spec_resources[keys[0]]
        if isinstance(resource, ResourceDecl) and resource.id in self._resources:
            return self._resources[resource.id]
        raise BuildError("operations require a declared ResourceSpec or program resource")

    def _address(self, resource):
        if isinstance(resource, ResourceRef):
            declaration = self._resource(resource)
            return declaration, ResourceAddress(declaration.id, resource.indices)
        declaration = self._resource(resource)
        return declaration, ResourceAddress(declaration.id)

    def _region_resource(self, resource):
        """On-chip versions are tracked per declaration, not per array element."""
        if isinstance(resource, ResourceRef) and resource.indices:
            raise BuildError(
                "indexed on-chip resource setup/push/pop is unsupported; "
                "use an anonymous ActBuf/VpuBuf/MetaBuf region"
            )
        return self._resource(resource)

    def dram(self, name, shape, *, role=ResourceRole.TOKEN, dtype=DType.F32):
        return self._declare(name, Space.DRAM, dtype, shape, Distribution.shared(), role)

    def region(self, resource, space=None, *, lanes=None, shape=None, dtype=None,
               use=None, layout=None, append=None):
        """Build a region declaration and emit its setup in the current block."""
        if isinstance(resource, (ResourceRef, ResourceSpec, ResourceDecl)):
            r = self._region_resource(resource)
            space = r.space if space is None else space
            if dtype is not None and dtype != r.dtype:
                raise BuildError("setup cannot change a resource dtype")
            shape = r.shape if shape is None else shape
            use = r.uses if use is None else use
            layout = r.layout if layout is None else layout
            append = r.append if append is None else append
        else:
            if space not in (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META):
                raise BuildError("region requires actbuf, vpubuf, vpu_state_reg or metabuf")
            r = self._declare(resource, space, dtype or DType.F32, shape,
                              Distribution.shared(), uses=use, layout=layout,
                              append=append)
        if space not in (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META):
            raise BuildError("setup requires actbuf, vpubuf, vpu_state_reg or metabuf")
        if space == Space.VPU_STATE_REG:
            shape = (1,) if shape is None else shape
            if len(shape) != 1 or not same_expr(as_expr(shape[0]), const(1)):
                raise BuildError("VpuStateReg stores exactly one scalar per lane")
        if space == Space.META:
            if layout == MetaLayout.ONE_TO_ONE:
                distribution = Distribution.prefix(lanes)
            else:
                distribution = Distribution.shared()
        elif lanes is None:
            # A pending prefix is local to capture. No unresolved storage
            # distribution may escape into the serialized program.
            distribution = Distribution.shared()
            self._pending_lanes.add(r.id)
        else:
            distribution = Distribution.prefix(lanes)
        r = replace(r, shape=tuple(as_expr(x) for x in shape) if shape is not None else None,
                    distribution=distribution, uses=as_expr(use) if use is not None else None,
                    layout=layout, append=as_expr(append) if append is not None else None)
        self._resources[r.id] = r
        if r.shape is not None:
            self._shapes[r.id] = r.shape
        self.emit("region.setup", ResourceAttrs(ResourceAddress(r.id)))
        return r

    def setup_region(self, space, *, lanes=None, shape=None, dtype=DType.F32,
                     layout=None, append=None, meta_entries=None):
        """Create an anonymous dynamic region for the global hardware façade."""
        if space not in (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META):
            raise BuildError("setup_region requires an on-chip space")
        r = self._declare(f"{space.value}_region_{len(self._resources)}", space,
                          dtype, shape, Distribution.shared(),
                          layout=layout, append=append, meta_entries=meta_entries)
        if space == Space.ACT:
            self._unnamed_act_regions.add(r.id)
        return self.region(r, lanes=lanes, shape=shape, dtype=dtype,
                           layout=layout, append=append)

    def emit(self, kind, attrs=EmptyAttrs(), inputs=(), *, rhs_type=None, ring_type=None,
              version=None, version_resource=None):
        from ..ir.control import ControlSequence
        if any(isinstance(v, ControlSequence) and v.element.op != 'sequence_item' for v in inputs):
            raise BuildError('derived control sequences bind through per-lane control ports, not data ports')
        inputs = tuple(self._values.get(v.id, v) for v in inputs)
        from .arrivals import arrival_operand, bind_arrival
        source = arrival_operand(self, kind, attrs, inputs)
        if source is not None:
            with bind_arrival(self, source) as wire:
                bound = tuple(wire if v.id == source.id else v for v in inputs)
                return self.emit(kind, attrs, bound, rhs_type=rhs_type, ring_type=ring_type,
                                 version=version, version_resource=version_resource)
        op_id = self._id("o")
        try:
            types = output_types(kind, attrs, inputs, self._resources, self._shapes, rhs_type, ring_type, getattr(self, "_field_group", None))
        except (KeyError, IndexError, TypeError) as exc:
            raise BuildError(f"cannot infer {kind}: {exc}. Input types: "
                             + ", ".join(str(v.type) for v in inputs)) from exc
        output_version = version
        if version_resource is not None:
            output_version = VersionRef(version_resource, op_id)
        outputs = tuple(Value(self._id("v"), t, op_id, output_version,
                              self._context if is_vpu_operator(kind) else None) for t in types)
        op = Operation(op_id, kind, tuple(v.id for v in inputs), outputs, attrs, loc=self._loc())
        op = replace(op, effects=effects_for(op, inputs))
        self._values.update((v.id, v) for v in outputs)
        self._blocks[-1].append(op)
        return outputs[0] if len(outputs) == 1 else op

    def read_token(self, resource, begin, end):
        _, address = self._address(resource)
        return self.emit("dram.read_token", RangeAttrs(address, as_expr(begin), as_expr(end)))

    def read_lookup(self, resource, index):
        _, table = self._address(resource)
        return self.emit("dram.read_lookup", LookupAttrs(table, as_expr(index)))

    def read_embedding(self, resource, token_ids, begin, end):
        _, table = self._address(resource)
        _, ids = self._address(token_ids)
        return self.emit("dram.read_embedding", EmbeddingAttrs(table, ids, as_expr(begin), as_expr(end)))

    def read_lookup_entries(self, resource, lookup_ids, begin, end):
        _, table = self._address(resource)
        _, ids = self._address(lookup_ids)
        return self.emit("dram.read_lookup_entries", EmbeddingAttrs(table, ids, as_expr(begin), as_expr(end)))

    def positions(self, begin, end):
        return self.emit("control.positions", ControlRangeAttrs(as_expr(begin), as_expr(end)))

    def read_token_at(self, resource, token_ids, index, *, to=None):
        _, address = self._address(resource)
        return self.emit(
            "dram.read_token_at", IndexedRangeAttrs(address, as_expr(index), as_expr(to) if to is not None else None),
            (token_ids,),
        )

    def read_rope(self, resource, begin, end, *, to=None):
        _, address = self._address(resource)
        return self.emit("dram.read_rope", RangeAttrs(address, as_expr(begin), as_expr(end), as_expr(to) if to is not None else None))

    def read_cache(self, resource, begin, end):
        _, address = self._address(resource)
        return self.emit("dram.read_cache", RangeAttrs(address, as_expr(begin), as_expr(end)))

    def read_swa_cache(self, resource, begin, end):
        _, address = self._address(resource)
        return self.emit("dram.read_swa_cache", RangeAttrs(address, as_expr(begin), as_expr(end)))

    def write_swa_cache(self, resource, begin, end, value):
        _, address = self._address(resource)
        return self.emit("dram.write_swa_cache", RangeAttrs(address, as_expr(begin), as_expr(end)), (value,))

    def write_conv_state(self, resource, begin, end, value):
        _, address = self._address(resource)
        return self.emit("dram.write_conv_state", RangeAttrs(address, as_expr(begin), as_expr(end)), (value,))

    def read_weight(self, resource):
        _, address = self._address(resource)
        return self.emit("dram.read_weight", ResourceAttrs(address))

    def read_meta(self, resource, *, to=None):
        _, address = self._address(resource)
        return self.emit("dram.read_meta", MetaReadAttrs(address, as_expr(to) if to is not None else None))

    def read_meta_entries(self, resource, begin, end):
        if not isinstance(resource, ResourceArray) or not isinstance(resource.template, ResourceSpec):
            raise BuildError("read_meta_entries requires an array of metadata leaves")
        _, address = self._address(resource[begin])
        return self.emit("dram.read_meta_entries", MetaEntriesAttrs(address, as_expr(end)))

    def write_token(self, resource, begin, end, value):
        _, address = self._address(resource)
        return self.emit("dram.write_token", RangeAttrs(address, as_expr(begin), as_expr(end)), (value,))

    def write_token_at(self, resource, token_ids, index, value, *, from_lane=None):
        _, address = self._address(resource)
        if (from_lane is None and value.type.kind == ValueKind.ACT_POP
                and value.type.distribution.kind == DistributionKind.AT_GROUP):
            from_lane = value.type.distribution.group
        return self.emit(
            "dram.write_token_at", IndexedRangeAttrs(address, as_expr(index), as_expr(from_lane) if from_lane is not None else None),
            (token_ids, value),
        )

    def write_cache(self, resource, begin, end, value):
        _, address = self._address(resource)
        return self.emit("dram.write_cache", RangeAttrs(address, as_expr(begin), as_expr(end)), (value,))

    def _fill_region(self, region, value):
        region = self._region_resource(region)
        if region.id in self._pending_lanes:
            distribution = value.type.distribution
            if distribution.kind == DistributionKind.AT_GROUP and same_expr(distribution.group, 0):
                distribution = Distribution.prefix(1)
            if distribution.kind != DistributionKind.PER_LANE:
                raise BuildError("whole fill needs a lane prefix; pass lane= for directed fills")
            region = replace(region, distribution=distribution)
            self._resources[region.id] = region
            self._pending_lanes.remove(region.id)
        return region

    def hold(self, value):
        if not isinstance(value, Value) or value.type.kind not in (
            ValueKind.FLOW, ValueKind.DRAM_READ, ValueKind.RING_POP
        ):
            raise BuildError("Vpu.hold needs a live data flow")
        from ..semantics.shape import held_type
        t = held_type(value.type)
        if t.distribution.kind != DistributionKind.PER_LANE:
            raise BuildError("Vpu.hold requires a lane prefix or group zero")
        r = self._declare(f"hold_{len(self._resources)}", Space.VPU, t.dtype, t.shape,
                          t.distribution, role=ResourceRole.HOLD)
        return self.emit("vpu.hold", ResourceAttrs(ResourceAddress(r.id)), (value,),
                         version_resource=r.id)

    def push(self, region, value):
        region = self._fill_region(region, value)
        op = self.emit("buffer.push", ResourceAttrs(ResourceAddress(region.id)), (value,))
        shape = value.type.shape
        producer = next((node for block in reversed(self._blocks) for node in reversed(block)
                         if isinstance(node, Operation) and node.id == value.producer), None)
        if (region.space == Space.META and region.layout == MetaLayout.ONE_TO_ONE
                and isinstance(producer, Operation) and producer.kind == "dram.read_meta_entries"):
            shape = shape[1:]
        self._shapes.setdefault(region.id, shape)
        self._versions[region.id] = VersionRef(region.id, op.id)
        return op

    def push_append(self, region, value):
        region = self._fill_region(region, value)
        op = self.emit("buffer.push_append", ResourceAttrs(ResourceAddress(region.id)), (value,))
        if region.append is not None and len(value.type.shape) in (1, 2):
            final_shape = (region.append * value.type.shape[-1],)
            # A declared shape remains a constraint for the independent verifier.
            self._shapes.setdefault(region.id, final_shape)
            if self._resources[region.id].shape is None:
                self._resources[region.id] = replace(self._resources[region.id], shape=final_shape)
        else:
            self._shapes.setdefault(region.id, value.type.shape)
        self._versions[region.id] = VersionRef(region.id, op.id)
        return op

    def push_at(self, region, group, value):
        region = self._region_resource(region)
        if region.id in self._pending_lanes:
            raise BuildError("directed fills need an explicit lane= prefix at setup")
        op = self.emit("buffer.push_at", GroupWriteAttrs(ResourceAddress(region.id), as_expr(group)), (value,))
        self._shapes.setdefault(region.id, value.type.shape)
        self._versions[region.id] = VersionRef(region.id, op.id)
        return op

    def ring_push(self, flow, *, to, when=True):
        target, predicate = as_expr(to), as_expr(when)
        op = self.emit("ring.push", RingSendAttrs(ResourceAddress(self.ring.id), target, predicate), (flow,))
        self._ring_pending.append(RingMessage(
            op.id, flow.type, target, neighbor=is_neighbor_send(flow.type, target, predicate),
        ))
        return op

    def ring_pop(self, *, lane):
        try:
            selected, pending = take_receives(self._ring_pending, as_expr(lane))
        except RingMatchError as exc:
            raise BuildError(f'{self._loc()}: {exc}') from None
        attrs = RingReceiveAttrs(ResourceAddress(self.ring.id), as_expr(lane),
                                 tuple(m.link for m in selected))
        result = self.emit("ring.pop", attrs, ring_type=selected[0].type)
        self._ring_pending = pending
        return result

    def read_state(self, resource, *, position=None, reset=False):
        _, address = self._address(resource)
        return self.emit("dram.read_state", StateReadAttrs(
            address, as_expr(position) if position is not None else None, as_expr(reset),
        ))

    def write_state(self, resource, value):
        _, address = self._address(resource)
        return self.emit("dram.write_state", ResourceAttrs(address), (value,))


    @contextmanager
    def ring_stream_cascade(self, push, *, active):
        from .cascade import CascadeCapture
        if self._context is not None:
            raise BuildError("Ring.cascade requires its own arrival scope")
        ident = self._id("cascade")
        active = as_expr(active)
        old = Value(self._id("v"), ValueType(ValueKind.CASCADE_STATE,
                    push.type.dtype, push.type.shape, Distribution.prefix(active)),
                    ident, context=ident)
        result = Value(self._id("v"), ValueType(ValueKind.FLOW,
                       push.type.dtype, push.type.shape, Distribution.at_group(active - 1)), ident)
        capture = CascadeCapture(self, ident, old, result)
        self._values[old.id] = old
        self._context = ident
        self._blocks.append([])
        try:
            yield capture
        finally:
            body = Block(tuple(self._blocks.pop()))
            self._context = None
            self._blocks[-1].append(RingStreamCascade(
                ident, push.id, old, body, self._loc(), active, result,
            ))
            self._values[result.id] = result

    def ring_gather(self, flow, *, to=0):
        return self.emit("ring.gather", RingAttrs(as_expr(to)), (flow,))

    def push_row(self, region, index, value):
        region = self._region_resource(region)
        op = self.emit("buffer.push_row", RowAttrs(ResourceAddress(region.id), as_expr(index)), (value,))
        self._versions[region.id] = VersionRef(region.id, op.id)
        return op

    def push_row_append(self, region, index, value):
        region = self._region_resource(region)
        op = self.emit("buffer.push_row_append", RowAttrs(ResourceAddress(region.id), as_expr(index)), (value,))
        self._versions[region.id] = VersionRef(region.id, op.id)
        return op

    def pop_row(self, region, index):
        region = self._region_resource(region)
        return self.emit("buffer.pop_row", RowAttrs(ResourceAddress(region.id), as_expr(index)), version=self._versions.get(region.id))

    def meta_select_pop(self, region, select):
        region = self._region_resource(region)
        return self.emit("meta.select_pop", MetaSelectAttrs(ResourceAddress(region.id), as_expr(select)),
                          version=self._versions.get(region.id))

    def meta_shift_pop(self, region, phase, lane):
        return self.emit("meta.shift_pop", MetaShiftAttrs(ResourceAddress(region.id), as_expr(phase), as_expr(lane)), version=self._versions.get(region.id))

    def pop(self, region):
        region = self._region_resource(region)
        return self.emit("buffer.pop", ResourceAttrs(ResourceAddress(region.id)), version=self._versions.get(region.id))

    def pop_at(self, region, group):
        region = self._region_resource(region)
        return self.emit("buffer.pop_at", GroupWriteAttrs(ResourceAddress(region.id), as_expr(group)),
                         version=self._versions.get(region.id))

    def wkv_push(self, value):
        op = self.emit("wkv.push", ResourceAttrs(ResourceAddress(self.wkv.id)), (value,))
        self._fifo.append((value.type, VersionRef(self.wkv.id, op.id)))
        return op

    def wkv_pop(self):
        if not self._fifo:
            raise BuildError("cannot infer an empty RHS FIFO pop")
        t, version = self._fifo.pop(0)
        return self.emit("wkv.pop", ResourceAttrs(ResourceAddress(self.wkv.id)), rhs_type=t, version=version)

    def loop_capture(self):
        if not self._loop_captures:
            raise BuildError("loop export is only valid inside a structured loop")
        return self._loop_captures[-1]

    def moe_setup(self, resource, *, tokens, top_k, expert_count=None):
        _, address = self._address(resource)
        self._versions.pop(address.resource, None)
        return self.emit(
            "moe.setup",
            MoeSetupAttrs(address, as_expr(tokens), as_expr(top_k),
                          as_expr(expert_count) if expert_count is not None else None),
        )

    def moe_read_next_batch(self, resource, *, setup):
        _, address = self._address(resource)
        op = self.emit("moe.read_next_batch", MoeReadAttrs(address, setup))
        self._versions[address.resource] = VersionRef(address.resource, op.id)
        return op.outputs

    def moe_read_batch_count(self, resource, *, setup):
        _, address = self._address(resource)
        return self.emit("moe.read_batch_count", MoeReadAttrs(address, setup))

    def moe_score_pop(self, resource, count, *, setup):
        _, address = self._address(resource)
        return self.emit("moe.score_pop", MoeScoreAttrs(address, as_expr(count), setup),
                          version=self._versions.get(address.resource))

    def moe_publish(self, resource, token_ids, expert_ids, scores, *, setup):
        _, address = self._address(resource)
        return self.emit("moe.publish", MoePublishAttrs(address, setup),
                          (token_ids, expert_ids, scores))

    @contextmanager
    def on(self, value, *, lane=None):
        ident = self._id("a")
        t = value.type
        distribution = t.distribution if lane is None else Distribution.prefix(as_expr(lane))
        p = Value(self._id("v"), ValueType(ValueKind.FLOW, t.dtype, t.shape, distribution), ident, context=ident)
        self._values[p.id] = p
        previous = self._context
        self._context = ident
        self._blocks.append([])
        try:
            yield p
        finally:
            body = Block(tuple(self._blocks.pop()))
            self._context = previous
            self._blocks[-1].append(OnArrival(ident, value.id, p, body, self._loc()))


    @contextmanager
    def loop(self, begin, end, step=1, *, name=None, carry=None, export=True):
        if not export and carry is None:
            raise BuildError("export=False requires a carry input")
        ident = self._id("f")
        variable = Symbol(self._id("s"), name or f"i{len(self._parameters)}")
        versions, shapes, fifo = self._versions.copy(), self._shapes.copy(), self._fifo.copy()
        ring_before = self._ring_pending.copy()
        outer_regions = tuple(self._resources)
        parameter = None
        region_carry = isinstance(carry, tuple)
        if carry is not None and not region_carry:
            if carry.type.kind not in (ValueKind.FLOW, ValueKind.DRAM_READ):
                raise BuildError("loop carry must be a live flow or token DMA arrival")
            parameter = Value(self._id("v"), replace(carry.type, kind=ValueKind.FLOW), ident)
            self._values[parameter.id] = parameter
        capture = _LoopCapture(self, ident, parameter, export=export)
        if region_carry:
            from .hardware.buffers import ActRegion, StateRegRegion, ScalarSlot
            if not carry or not export:
                raise BuildError('region carry requires a nonempty tuple and an exported result')
            if any(not isinstance(value, (ActRegion, StateRegRegion, ScalarSlot)) for value in carry):
                raise BuildError('region carry supports ActBuf and scalar slot handles only')
            parameters = []
            for value in carry:
                source = self._resource(value.resource)
                if source.shape is None or source.append is not None:
                    raise BuildError('region carry requires explicit ordinary, non-append regions')
                resource = self._declare(source.name + '_input', source.space, source.dtype,
                                         source.shape, source.distribution, uses=source.uses)
                self._versions[resource.id] = VersionRef(resource.id, ident)
                parameters.append(type(value)(resource))
            capture.input, capture.region_initial = tuple(parameters), carry
            capture.region_initial_versions = tuple(versions.get(value.resource.id) for value in carry)
            capture.region_domain = (variable.expr, as_expr(begin), as_expr(end), as_expr(step))
            capture.region_depth = len(self._blocks) + 1
        self._loop_captures.append(capture)
        self._blocks.append([])
        try:
            yield variable.expr
            if carry is not None and export and capture.result is None:
                raise BuildError("a carry loop requires emit; use export=False for a terminal sink")
        finally:
            body = Block(tuple(self._blocks.pop()))
            self._loop_captures.pop()
            if region_carry and capture.region_end != len(body.statements):
                raise BuildError('region carry emit must be the last hardware statement in its loop body')
            if traffic_key(self._ring_pending[:len(ring_before)]) != traffic_key(ring_before):
                raise BuildError("a loop cannot consume Ring sends from an outer scope")
            domain = RingDomain(ident, variable, as_expr(begin), as_expr(end), as_expr(step))
            self._ring_pending = [*ring_before, *(m.repeat(domain) for m in self._ring_pending[len(ring_before):])]
            body_versions = self._versions.copy()
            body_shapes = self._shapes.copy()
            merges = tuple(
                LoopVersionMerge(rid, self._id("lv"), versions.get(rid), body_versions.get(rid))
                for rid in outer_regions
                if self._resources[rid].space in (Space.VPU, Space.VPU_STATE_REG, Space.ACT, Space.META, Space.WKV, Space.TOPK, Space.SPARSE, Space.RING_QUEUE)
                and body_versions.get(rid) != versions.get(rid)
            )
            body = self._bind_loop_versions(body, merges)
            self._blocks[-1].append(For(ident, variable, as_expr(begin), as_expr(end), as_expr(step),
                                        body, self._loc(), None if region_carry else capture.result,
                                        carry.id if carry is not None and not region_carry else None,
                                        parameter, merges, capture.region_carries))
            if capture.result is not None and not region_carry:
                self._values[capture.result.id] = capture.result
            self._versions, self._shapes, self._fifo = versions, shapes, fifo
            for rid, version in body_versions.items():
                if rid not in self._resources:
                    continue
                resource = self._resources[rid]
                if resource.space == Space.MOE and version != versions.get(rid):
                    self._versions[rid] = VersionRef(rid, ident)
                if resource.space in (Space.VPU, Space.VPU_STATE_REG, Space.ACT, Space.META, Space.WKV, Space.TOPK, Space.SPARSE, Space.RING_QUEUE):
                    self._versions[rid] = version
                    if rid in body_shapes:
                        self._shapes[rid] = body_shapes[rid]
            for merge in merges:
                self._versions[merge.resource] = VersionRef(merge.resource, ident)

    def _bind_loop_versions(self, body, merges):
        """Bind body-local reads to recurrence headers, never hoisted holds.

        Capture learns the written region set only after the body completes.
        Nested branch/loop edges must be rebound too; consumer effects are
        reconstructed from value identities, so an outside hold stays outside.
        """
        by_resource = {merge.resource: merge for merge in merges}

        def bind(version, rid=None):
            rid = version.resource if version is not None else rid
            merge = by_resource.get(rid)
            if merge is not None and version == merge.entry_version:
                return VersionRef(rid, merge.header)
            return version

        def walk(block):
            statements = []
            for node in block.statements:
                if isinstance(node, Operation):
                    rid = node.attrs.resource.resource if node.kind in ("buffer.pop", "buffer.pop_at", "buffer.pop_row", "meta.shift_pop", "meta.select_pop") else None
                    outputs = tuple(replace(v, version=bind(v.version, rid)) for v in node.outputs)
                    self._values.update((v.id, v) for v in outputs)
                    node = replace(node, outputs=outputs)
                    node = replace(node, effects=effects_for(node, tuple(self._values[v] for v in node.inputs)))
                elif isinstance(node, OnArrival):
                    node = replace(node, body=walk(node.body))
                    if isinstance(node, RingFieldCascade):
                        versions = tuple(bind(v, a.resource) for a, v in zip(node.banks, node.versions))
                        effects = tuple(e for a, v in zip(node.banks, versions) for e in (
                            Effect(EffectKind.READ, a, v),
                            Effect(EffectKind.WRITE, a, VersionRef(a.resource, node.id))))
                        node = replace(node, versions=versions, effects=effects)
                elif isinstance(node, If):
                    node = replace(node, then_body=walk(node.then_body), else_body=walk(node.else_body),
                        versions=tuple(replace(m, then_version=bind(m.then_version, m.resource),
                                                 else_version=bind(m.else_version, m.resource))
                                       for m in node.versions))
                elif isinstance(node, For):
                    node = replace(node, body=walk(node.body), versions=tuple(
                        replace(m, entry_version=bind(m.entry_version, m.resource),
                                   backedge_version=bind(m.backedge_version, m.resource))
                        for m in node.versions))
                statements.append(node)
            return Block(tuple(statements))
        return walk(body)

    def _merge_branches(self, ident, regions, snapshots):
        versions, shapes, fifo, ring = snapshots[0]
        other_versions, other_shapes, other_fifo, other_ring = snapshots[1]
        if repr(fifo) != repr(other_fifo):
            raise BuildError("conditional branches must leave identical RHS FIFO contents")
        if traffic_key(ring) != traffic_key(other_ring):
            raise BuildError("conditional branches must balance their Ring sends and receives")
        merged, merged_shapes, phis = {}, {}, []
        for rid in regions:
            left, right = versions.get(rid), other_versions.get(rid)
            if left == right:
                if left is not None:
                    merged[rid] = left
            else:
                if self._resources[rid].space == Space.MOE:
                    # A branch may create and drain a whole workload. Its
                    # selected entry does not become a common score version.
                    # Per-path verification still checks setup identity and
                    # complete consumption; a later pop needs a new batch.
                    continue
                phis.append(VersionMerge(rid, left, right))
                merged[rid] = VersionRef(rid, ident)
            a, b = shapes.get(rid), other_shapes.get(rid)
            if a is not None and b is not None:
                if len(a) != len(b) or any(not same_expr(x, y) for x, y in zip(a, b)):
                    raise BuildError("conditional region shapes must agree")
            chosen = a if a is not None else b
            if chosen is not None:
                merged_shapes[rid] = chosen
        self._versions, self._shapes, self._fifo = merged, merged_shapes, list(fifo)
        self._ring_pending = list(ring)
        return tuple(phis)

    def if_(self, condition, then_body, else_body=None):
        """Build exclusive control/local branches and merge content versions."""
        from ..ir.expr import free_symbols
        local = bool(free_symbols(as_expr(condition)) & getattr(self, '_field_conditions', set()))
        ident = self._id("i")
        regions = tuple(self._resources)
        initial = self._versions.copy(), self._shapes.copy(), self._fifo.copy(), self._ring_pending.copy()
        branches, snapshots = [], []
        for callback in (then_body, else_body):
            self._versions, self._shapes, self._fifo, self._ring_pending = (x.copy() for x in initial)
            self._blocks.append([])
            if callback is not None:
                callback(self)
            branches.append(Block(tuple(self._blocks.pop())))
            snapshots.append((self._versions.copy(), self._shapes.copy(), self._fifo.copy(), self._ring_pending.copy()))
        phis = self._merge_branches(ident, regions, snapshots)
        node = If(ident, as_expr(condition), *branches, self._loc(), phis)
        if local:
            node = replace(node, scope=self._context)
        self._blocks[-1].append(node)

    @contextmanager
    def conditional(self, condition):
        """Capture a guarded block, retaining its path-local writes and yields."""
        ident = self._id("i")
        regions = tuple(self._resources)
        initial = self._versions.copy(), self._shapes.copy(), self._fifo.copy(), self._ring_pending.copy()
        self._blocks.append([])
        try:
            yield
        finally:
            body = Block(tuple(self._blocks.pop()))
            written = self._versions.copy(), self._shapes.copy(), self._fifo.copy(), self._ring_pending.copy()
            phis = self._merge_branches(ident, regions, (written, initial))
            self._blocks[-1].append(If(ident, as_expr(condition), body, Block(), self._loc(), phis))

    def finish(self):
        if len(self._blocks) != 1:
            raise BuildError("cannot finish inside an open block")
        if self._pending_lanes:
            unresolved = [r.name for r in self._resources.values() if r.id in self._pending_lanes]
            raise BuildError(f"cannot infer lane prefix without a fill for {unresolved}")
        program = SemanticProgram(self.name, self.hardware, tuple(self._parameters),
                               tuple(self._resources.values()), Block(tuple(self._blocks[0])),
                               tuple(self._preconditions))
        from .functions import finish_calls
        from .consumption import summarize_activations
        return summarize_activations(finish_calls(program, self))
