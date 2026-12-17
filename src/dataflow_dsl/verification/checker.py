"""Independent semantic verifier for the documented supported subset.

Loops are summarized, never enumerated. Unknown arithmetic produces obligations;
unsupported control/state effects produce diagnostics, never an opaque success.
"""
from __future__ import annotations
from dataclasses import dataclass, field, fields, is_dataclass, replace

from ..ir.expr import Expr, Facts, ScalarType, Stage, Symbol, ceil_div, const, free_symbols, key, logical_not, maximum, same_expr, minimum, substitute, select
from ..ir.nodes import ControlRangeAttrs, Diagnostic, EffectKind, For, If, RingSendAttrs, RingReceiveAttrs, MetaReadAttrs, MetaEntriesAttrs, StateReadAttrs, EmbeddingAttrs, LookupAttrs, GroupWriteAttrs, Yield, IndexedRangeAttrs, MoeReadAttrs, MoePublishAttrs, MoeScoreAttrs, MoeSetupAttrs, Obligation, OnArrival, Operation, RangeAttrs, ResourceAttrs, SemanticProgram, ResourceAddress, Value, VerificationReport, VersionRef
from ..semantics.ops import CONTRACTS, effects_for, is_vpu_operator, output_types
from .ring_queue import check_queue_op
from .sparse_table import check_sparse_table, merge_publications
from .metadata import check_selected_meta, prove_small_loop_domain
from .selection import check_selection_use, check_stream_op
from .operands import check_operands
from ..ir.nodes import RingStreamCascade
from .state import check_state_op, check_state_results, enter_stream_cascade, leave_stream_cascade
from .rows import check_row_op
from ..ir.nodes import MetaSelectAttrs, RowAttrs, MetaShiftAttrs, RingFieldCascade
from .field_cascade import check_cascade, check_forward
from .loops import sum_effect
from .region_carry import (validate_region_carries, initialize_region_parameters,
                          finish_region_iteration, export_region_results)
from ..semantics.ring import (
    RingDomain, RingMessage, traffic_key, is_neighbor_send, take_receives, RingMatchError, link_key,
)
from ..ir.validation import DecodeError, validate_structure
from ..ir.functions import validate_calls, expand_program
from ..ir.types import (
    DType, Distribution, DistributionKind, MetaLayout, ResourceRole, Space, ValueKind, ValueType,
)


@dataclass
class RegionState:
    shape: tuple[Expr, ...] | None
    filled: bool = False
    version: VersionRef | None = None
    writes: Expr = field(default_factory=lambda: const(0))
    appended: Expr = field(default_factory=lambda: const(0))
    element_shape: tuple[Expr, ...] | None = None
    issued: Expr = field(default_factory=lambda: const(0))
    lane_fills: list[tuple[Expr, Expr]] = field(default_factory=list)
    row_fills: list[tuple[Expr, Expr]] = field(default_factory=list)
    queue_setup_loops: tuple[str, ...] = ()
    row_append: bool = False
    selection_count: Expr | None = None
    transferred: bool = False

    def fork(self):
        return replace(self, lane_fills=self.lane_fills.copy(), row_fills=self.row_fills.copy())


@dataclass
class RouteWorkload:
    setup: str
    tokens: Expr
    top_k: Expr
    published: Expr = field(default_factory=lambda: const(0))
    reads: Expr = field(default_factory=lambda: const(0))
    batches: Expr | None = None


@dataclass
class Environment:
    symbols: dict[str, Symbol] = field(default_factory=dict)
    facts: Facts = field(default_factory=Facts)
    values: dict[str, Value] = field(default_factory=dict)
    regions: dict[str, RegionState] = field(default_factory=dict)
    version_aliases: dict[VersionRef, VersionRef | None] = field(default_factory=dict)
    fifo: list[tuple[ValueType, VersionRef]] = field(default_factory=list)
    pending_rhs: list[str] = field(default_factory=list)
    rhs_order: list[str] = field(default_factory=list)
    ring_pending: list[RingMessage] = field(default_factory=list)
    bindings: dict[str, Expr] = field(default_factory=dict)
    context: str | None = None
    context_distribution: Distribution | None = None
    epoch: int = 0
    flow_epochs: dict[str, int] = field(default_factory=dict)
    arrivals: set[str] = field(default_factory=set)
    moe_entries: dict[str, VersionRef] = field(default_factory=dict)
    moe_tokens: dict[str, Expr] = field(default_factory=dict)
    moe_counts: dict[str, Expr] = field(default_factory=dict)
    moe_published: set[str] = field(default_factory=set)
    moe_expert_bounds: dict[str, int] = field(default_factory=dict)
    workloads: dict[str, RouteWorkload] = field(default_factory=dict)
    sparse_rows: dict[str, tuple] = field(default_factory=dict)
    yields: dict[str, list[str]] = field(default_factory=dict)
    cascade: RingStreamCascade | None = None
    cascade_forwards: int = 0
    cascade_reads: int = 0
    field_cascade: RingFieldCascade | None = None
    field_forwards: list[Operation] = field(default_factory=list)
    field_reads: dict[str, int] = field(default_factory=dict)
    field_updates: dict[int, Expr] = field(default_factory=dict)
    branch_sources: dict[str, str] = field(default_factory=dict)
    field_results: dict[str, Expr] = field(default_factory=dict)
    state_results: dict[str, Expr] = field(default_factory=dict)
    path: tuple[str, ...] = ()
    guards: tuple[Expr, ...] = ()

    def fork(self):
        """Isolate mutable ledgers, never copy the immutable semantic program.

        Plain maps/lists contain frozen IR records or scalars. The few nested
        mutable ledgers are cloned explicitly below, including each yield list.
        """
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values = {name: value.copy() if isinstance(value, (dict, list, set)) else value
                  for name, value in values.items()}
        values.update(facts=self.facts.fork(),
                      regions={rid: state.fork() for rid, state in self.regions.items()},
                      workloads={rid: replace(state) for rid, state in self.workloads.items()},
                      yields={rid: items.copy() for rid, items in self.yields.items()})
        return Environment(**values)


class Checker:
    def __init__(self, program):
        self.loop_stack = []
        self.loop_nodes = []
        self.p = program
        self.resources = {r.id:r for r in program.resources}
        self.diagnostics = []
        self.obligations = []
        self.locations = {}
        self.producers = {}
        self.hold_definitions = set()
        self.ids = set()
        self.scope = Environment()
        self.loc = None
        self._reported = set()

    def error(self, code, message, *, related=()):
        related = tuple(x for x in related if x is not None)
        marker = (code,message,self.loc,self.scope.path,related)
        if marker not in self._reported:
            self._reported.add(marker)
            self.diagnostics.append(Diagnostic(code,message,self.loc,related,self.scope.path))

    def require(self, condition, code, message):
        proof = self.scope.facts.prove(condition)
        if proof is None and code == "LANES":
            proof = prove_small_loop_domain(self, condition)
        if proof is False: self.error(code,message)
        elif proof is None:
            marker = (code,key(condition),self.loc,self.scope.path)
            if marker not in self._reported:
                self._reported.add(marker)
                self.obligations.append(Obligation(code,condition,message,self.loc,self.scope.path))

    def define(self, id, loc):
        if not id or id in self.ids: self.error("DUPLICATE_ID",f"invalid or duplicate ID {id}")
        self.ids.add(id); self.locations[id]=loc

    def collect(self, block):
        for node in block.statements:
            self.loc=node.loc
            self.define(node.id,node.loc)
            if isinstance(node,Operation):
                contract = CONTRACTS.get(node.kind)
                if contract is None:
                    self.error("UNSUPPORTED_OP", f"unregistered operation {node.kind}")
                elif type(node.attrs) is not contract.attrs or not contract.accepts_inputs(len(node.inputs)) or len(node.outputs) != contract.output_count(node.attrs):
                    self.error("OP_STRUCTURE", f"{node.kind}: incorrect attributes or port count")
                elif node.kind == "vpu.hold":
                    rid = node.attrs.resource.resource
                    if rid in self.hold_definitions:
                        self.error("HOLD_RESOURCE", "a hold must have exactly one static definition")
                    self.hold_definitions.add(rid)
                for v in node.outputs:
                    self.define(v.id,node.loc); self.producers[v.id]=node
                    if v.producer != node.id: self.error("PRODUCER",f"{v.id}: producer does not name its defining operation")
            elif isinstance(node,For):
                for merge in node.versions:
                    self.define(merge.header, node.loc)
                if node.parameter is not None:
                    self.define(node.parameter.id, node.loc)
                    self.producers[node.parameter.id] = node
                    if node.parameter.producer != node.id:
                        self.error("PRODUCER", "loop input has the wrong producer")
                self.define(node.variable.id,node.loc); self.collect(node.body)
                if node.result is not None:
                    self.define(node.result.id, node.loc)
                    self.producers[node.result.id] = node
                    if (node.result.type.kind != ValueKind.FLOW or
                            node.result.producer != node.id or node.result.context is not None or
                            node.result.version is not None):
                        self.error("LOOP_RESULT", "loop result must be a fresh flow defined by For")
            elif isinstance(node,If):
                self.collect(node.then_body); self.collect(node.else_body)
                for join in node.results:
                    value = join.value
                    self.define(value.id, node.loc)
                    self.producers[value.id] = node
                    if value.producer != node.id or value.version is not None or value.type.kind != ValueKind.FLOW:
                        self.error("BRANCH_RESULT", "branch output must be a fresh flow defined by If")
            elif isinstance(node,OnArrival):
                if isinstance(node, RingFieldCascade):
                    if node.group is None:
                        self.error("CASCADE_STRUCTURE", "field cascade needs a group symbol")
                        continue
                    self.define(node.group.id, node.loc)
                    for binding in node.cond:
                        self.define(binding.parameter.id, node.loc)
                    for value in (*node.states, *node.results):
                        self.define(value.id, node.loc)
                        self.producers[value.id] = node
                        if value.producer != node.id:
                            self.error("PRODUCER", "field must name its cascade producer")
                elif isinstance(node, RingStreamCascade):
                    if node.active is None or node.result is None:
                        self.error("CASCADE_STRUCTURE", "stream cascade requires active and terminal result")
                        continue
                    self.define(node.result.id, node.loc)
                    self.producers[node.result.id] = node
                    if node.result.producer != node.id:
                        self.error("PRODUCER", "stream cascade result must name the cascade")
                self.define(node.parameter.id,node.loc); self.producers[node.parameter.id]=node
                if node.parameter.producer != node.id: self.error("PRODUCER",f"{node.parameter.id}: wrong arrival producer")
                self.collect(node.body)

    def expression(self, x, expected=None, *, allow_lane=False):
        if expected is not None and x.type != expected:
            self.error("EXPR_TYPE",f"expected {expected}, got {x.type}"); return False
        if x.op == "const":
            try: t = const(x.literal).type
            except TypeError: self.error("EXPR_TYPE","invalid literal"); return False
            if t != x.type or x.args or x.symbol is not None:
                self.error("EXPR_TYPE","malformed constant"); return False
            return True
        if x.op == "lane_index":
            if x.type != ScalarType.INDEX or x.args or x.literal is not None or x.symbol is not None:
                self.error("EXPR_TYPE", "malformed lane index"); return False
            if not allow_lane:
                self.error("UNSUPPORTED_LANE_PARAM", "Lane.index is only supported in local Ring routing ports"); return False
            return True
        if x.op == "symbol":
            symbol=self.scope.symbols.get(x.symbol)
            if symbol is None:
                self.error("SYMBOL_SCOPE",f"symbol {x.symbol} is not defined in this scope"); return False
            if symbol.type != x.type or x.args or x.literal is not None:
                self.error("EXPR_TYPE",f"malformed reference to {x.symbol}"); return False
            local_group = (self.scope.field_cascade is not None
                           and symbol.id == self.scope.field_cascade.group.id)
            if symbol.stage == Stage.LANE and not (allow_lane or local_group):
                self.error("UNSUPPORTED_LANE_PARAM","phase one accepts lane parameters as declarations, not executable predicates/addresses"); return False
            return True
        arity = {"add":2,"sub":2,"mul":2,"floordiv":2,"mod":2,"ceildiv":2,"min":2,"max":2,
                 "eq":2,"lt":2,"le":2,"gt":2,"ge":2,"and":2,"or":2,"not":1,"select":3}
        if x.op not in arity or len(x.args)!=arity[x.op] or x.literal is not None or x.symbol is not None:
            self.error("EXPR_STRUCTURE",f"malformed or unsupported expression {x.op}"); return False
        # Check pure branch expressions with their own facts. This preserves
        # the domain guard in select(d != 0, n // d, 0).
        if x.op in ("select", "and", "or"):
            valid = self.expression(x.args[0], ScalarType.BOOL, allow_lane=allow_lane)
            original = self.scope.facts
            for index, arg in enumerate(x.args[1:], 1):
                self.scope.facts = original.fork()
                positive = (index == 1) if x.op == "select" else x.op == "and"
                guard = x.args[0] if positive else logical_not(x.args[0])
                self.scope.facts.assume(guard)
                valid = self.expression(arg, allow_lane=allow_lane) and valid
            self.scope.facts = original
        else:
            valid = all([self.expression(a,allow_lane=allow_lane) for a in x.args])
        if not valid: return False
        types=[a.type for a in x.args]
        if x.op in ("and","or","not"):
            valid = x.type == ScalarType.BOOL and all(t==ScalarType.BOOL for t in types)
        elif x.op in ("eq","lt","le","gt","ge"):
            valid = x.type==ScalarType.BOOL and types[0]==types[1] and (x.op=="eq" or types[0]!=ScalarType.BOOL)
        elif x.op=="select": valid=types[0]==ScalarType.BOOL and types[1]==types[2]==x.type
        else: valid=types[0]==types[1]==x.type and x.type!=ScalarType.BOOL
        if x.op in ("floordiv","mod","ceildiv"): valid = valid and x.type==ScalarType.INDEX
        if not valid:
            self.error("EXPR_TYPE",f"invalid operand/result types for {x.op}"); return False
        if x.op in ("floordiv","mod"):
            self.require(x.args[1]!=0,"DIVISOR","divisor must not be zero")
        if x.op=="ceildiv": self.require(x.args[1]>0,"DIVISOR","ceildiv divisor must be positive")
        return True

    def lexical_expressions(self, record, symbols):
        """Check control references independently of execution-path facts.

        The effect checker retains a loop's final index for dependent result
        types. That type-level binding must never make the source index usable
        as a later DMA address, branch condition, or operator parameter.
        """
        if isinstance(record, Expr):
            for symbol in sorted(free_symbols(record) - symbols):
                self.error("SYMBOL_SCOPE", f"symbol {symbol} is not defined in this lexical control scope")
        elif isinstance(record, (tuple, list)):
            for item in record:
                self.lexical_expressions(item, symbols)
        elif is_dataclass(record):
            for item in fields(record):
                self.lexical_expressions(getattr(record, item.name), symbols)

    def lexical_control(self, block, outer_symbols):
        """Validate every explicit control operand, including dead branches.

        Value types are checked by the independent type/shape rules. Unlike
        executable operands, an exported flow's type may retain a final loop
        index describing its tail extent. Local resource declarations are
        checked where their setup executes, rather than at program entry.
        """
        symbols = set(outer_symbols)
        for node in block.statements:
            self.loc = node.loc
            if isinstance(node, Operation):
                self.lexical_expressions((node.attrs, node.effects), symbols)
                for effect in node.effects:
                    if effect.kind == EffectKind.DECLARE:
                        resource = self.resources.get(effect.resource.resource)
                        if resource is not None:
                            self.lexical_expressions(resource, symbols)
                symbols.update(v.id for v in node.outputs if v.type.kind == ValueKind.CONTROL)
            elif isinstance(node, For):
                self.lexical_expressions((node.begin, node.end, node.step), symbols)
                for carry in node.region_carries:
                    for rid in (carry.initial, carry.parameter, carry.result):
                        resource = self.resources.get(rid)
                        if resource is not None:
                            self.lexical_expressions(resource, symbols)
                self.lexical_control(node.body, symbols | {node.variable.id})
            elif isinstance(node, If):
                self.lexical_expressions(node.condition, symbols)
                self.lexical_control(node.then_body, symbols)
                self.lexical_control(node.else_body, symbols)
            elif isinstance(node, RingFieldCascade):
                self.lexical_expressions((node.banks, node.active, node.keep, node.effects), symbols)
                for binding in node.cond:
                    self.lexical_expressions(binding.element, symbols)
                local_symbols = {node.group.id, *(binding.parameter.id for binding in node.cond)}
                self.lexical_control(node.body, symbols | local_symbols)
            elif isinstance(node, OnArrival):
                if isinstance(node, RingStreamCascade):
                    self.lexical_expressions((node.active, node.effects), symbols)
                self.lexical_control(node.body, symbols)

    def distribution(self, d):
        if d.kind==DistributionKind.SHARED:
            if d.extent is not None or d.group is not None: self.error("DISTRIBUTION","shared values cannot carry lane/group selectors")
        elif d.kind==DistributionKind.PER_LANE:
            if d.extent is None or d.group is not None: self.error("DISTRIBUTION","prefix requires an extent only"); return
            if self.expression(d.extent,ScalarType.INDEX):
                self.require(d.extent>=1,"LANES","active prefix must contain at least one lane")
                self.require(d.extent<=self.p.hardware.m,"LANES","active prefix exceeds hardware m")
        else:
            if d.extent is not None or d.group is None: self.error("DISTRIBUTION","at_group requires a group only"); return
            if self.expression(d.group,ScalarType.INDEX):
                self.require(d.group >= 0, "LANES", "destination group must be nonnegative")
                self.require(d.group < self.p.hardware.m, "LANES", "destination exceeds hardware m")

    def shape(self, shape):
        for dim in shape:
            if self.expression(dim,ScalarType.INDEX): self.require(dim>=0,"SHAPE","shape dimensions must be nonnegative")

    def match_shape(self, got, expected, label):
        if len(got)!=len(expected): self.error("SHAPE",f"{label}: rank {len(got)} != {len(expected)}"); return
        for a,b in zip(got,expected): self.require(a==b,"SHAPE",f"{label}: dimensions differ")

    def match_distribution(self, a, b, label):
        if a.kind != b.kind: self.error("LANES",f"{label}: {a.kind} != {b.kind}"); return
        if a.extent is not None and b.extent is not None:
            self.require(a.extent==b.extent,"LANES",f"{label}: lane prefixes differ")
        if a.group is not None and b.group is not None:
            self.require(a.group==b.group,"LANES",f"{label}: groups differ")

    def match_type(self, a, b, label):
        if a.kind != b.kind or a.dtype != b.dtype: self.error("VALUE_TYPE",f"{label}: kind/dtype mismatch")
        self.match_shape(a.shape,b.shape,label); self.match_distribution(a.distribution,b.distribution,label)

    def symbol(self, symbol):
        if symbol.stage==Stage.STATIC:
            if symbol.lower is None or symbol.lower!=symbol.upper:
                self.error("STATIC_SYMBOL","static symbols must have a single declared value")
        if symbol.type != ScalarType.INDEX and (symbol.lower is not None or symbol.upper is not None):
            self.error("SYMBOL_BOUNDS","only index symbols have integer bounds")
        if symbol.lower is not None and symbol.upper is not None and symbol.lower>symbol.upper:
            self.error("SYMBOL_BOUNDS","empty symbol range")
        if symbol.stage==Stage.LANE:
            if symbol.lane_extent is None: self.error("SYMBOL_LANES","lane parameter needs an extent")
            elif self.expression(symbol.lane_extent,ScalarType.INDEX):
                self.require(symbol.lane_extent>=1,"LANES","lane parameter extent must be positive")
                self.require(symbol.lane_extent<=self.p.hardware.m,"LANES","lane parameter exceeds m")
        elif symbol.lane_extent is not None: self.error("SYMBOL_LANES","scalar cannot carry lane extent")
        self.scope.symbols[symbol.id]=symbol
        self.scope.facts.bounds[symbol.id]=(symbol.lower,symbol.upper)
        if symbol.lower is not None: self.scope.facts.assume(symbol.expr>=symbol.lower)
        if symbol.upper is not None: self.scope.facts.assume(symbol.expr<=symbol.upper)

    def resource(self, rid, spaces):
        r=self.resources.get(rid)
        if r is None: self.error("RESOURCE",f"unknown resource {rid}"); return None
        if r.space not in spaces:
            self.error("RESOURCE_SPACE",f"{r.name}: expected {spaces}, got {r.space}",related=(r.loc,)); return None
        if r.space not in (Space.DRAM,Space.WKV) and rid not in self.scope.regions:
            self.error("RESOURCE_SCOPE",f"{r.name}: setup has not executed in this scope",related=(r.loc,)); return None
        if rid in self.scope.regions and self.scope.regions[rid].transferred:
            self.error('REGION_MOVED', f'{r.name}: ownership was transferred to a loop carry'); return None
        return r

    def address(self, address, spaces=None):
        if not isinstance(address, ResourceAddress):
            self.error("RESOURCE_ADDRESS", "operation does not carry a structured resource address")
            return None
        r = self.resources.get(address.resource)
        if r is None:
            self.error("RESOURCE", f"unknown resource {address.resource}")
            return None
        if spaces is not None and r.space not in spaces:
            self.error("RESOURCE_SPACE", f"{r.name}: expected {spaces}, got {r.space}", related=(r.loc,))
            return None
        if len(address.indices) != len(r.family_bounds):
            self.error("RESOURCE_INDEX", f"{r.name}: expected {len(r.family_bounds)} indices, got {len(address.indices)}")
        for index, bound in zip(address.indices, r.family_bounds):
            if self.expression(index, ScalarType.INDEX):
                self.require(index >= 0, "RESOURCE_INDEX", f"{r.name}: index must be nonnegative")
                self.require(index < bound, "RESOURCE_INDEX", f"{r.name}: index must be below {bound}")
        return r

    def consume_activation(self, value):
        """Bind one issued ActBuf operand at its actual endpoint."""
        self.read_hold(value)
        self.scope.bindings[value.id] = self.scope.bindings.get(value.id, const(0)) + 1

    def read_hold(self, v):
        if v.version is None:
            self.error("UNFILLED_HOLD",f"{v.id}: no content version",related=(self.locations.get(v.producer),)); return
        resource = self.resources.get(v.version.resource)
        if resource is not None and resource.space == Space.MOE:
            if self.scope.moe_entries.get(resource.id) != v.version:
                self.error("STALE_MOE_SCORE", "score hold belongs to a previous or unselected entry")
            return
        rs=self.scope.regions.get(v.version.resource)
        if rs is not None and rs.transferred:
            self.error('REGION_MOVED', f'{v.id}: saved operand ownership was transferred to a loop carry'); return
        if rs is not None and rs.row_append:
            self.require(rs.appended == resource.append * resource.shape[0], "APPEND_INCOMPLETE",
                         "all row chunks must arrive before consumption")
        elif rs is None or not rs.filled:
            self.error("UNFILLED_HOLD",f"{v.id}: content is not filled in this path"); return
        if self.content_version(rs.version) != self.content_version(v.version):
            self.error("STALE_VERSION",f"{v.id}: saved version has been overwritten",related=(self.locations.get(v.version.writer),))

    def content_version(self, version, env=None):
        aliases = (env or self.scope).version_aliases
        seen = set()
        while version in aliases and version not in seen:
            seen.add(version)
            version = aliases[version]
        return version

    def filled_prefix(self, state, extent):
        return self.filled_intervals(state.lane_fills, extent)

    def filled_intervals(self, intervals, extent):
        """Consecutive directed fills prove readiness for a whole-region pop."""
        cursor = const(0)
        for begin, end in intervals:
            if self.scope.facts.prove(begin == cursor) is not True:
                return False
            cursor = end
        return self.scope.facts.prove(cursor == extent) is True

    def match_storage_destination(self, source, target, label):
        # A directed arrival at group 0 is a legal local write into Lane.first.
        # This is only a storage rule; it never relabels a GEMM/VPU operand.
        if self.scope.field_cascade is not None and target.kind == DistributionKind.PER_LANE:
            node = self.scope.field_cascade
            self.match_distribution(source, Distribution.at_group(node.group.expr), label)
            self.require(target.extent == node.active, "LANES", "cascade storage is local to its active prefix")
            return
        if source.kind == DistributionKind.AT_GROUP and target.kind == DistributionKind.PER_LANE:
            self.require(source.group == 0, "LANES", f"{label}: whole-region write must be local to group 0")
            self.require(target.extent == 1, "LANES", f"{label}: use at(g).push for directed prefix fills")
        else:
            self.match_distribution(source, target, label)

    def consume_rhs_entry(self, entry):
        if not self.scope.rhs_order or self.scope.rhs_order[0] != entry:
            self.error("FIFO_ORDER", "RHS entries must be issued in reservation/enqueue order")
        else:
            self.scope.rhs_order.pop(0)

    def flow(self, v, *, bulk_publication=False):
        check_selection_use(self, v, bulk_publication=bulk_publication)
        if v.id in self.scope.field_results:
            self.require(self.scope.field_results[v.id], 'CASCADE_RESULT_VALID',
                         'terminal field may be consumed only when released and valid')
        if v.type.kind != ValueKind.FLOW:
            self.error("FLOW_PORT",f"{v.id}: expected Flow, got {v.type.kind}"); return
        if self.scope.context is not None:
            if v.context!=self.scope.context:
                self.error("FLOW_CONTEXT",f"{v.id}: flow belongs to another arrival context")
        elif self.scope.flow_epochs.get(v.id)!=self.scope.epoch:
            self.error("FLOW_LIFETIME",f"{v.id}: old wire cannot replay across another data arrival")

    def op(self, op):
        self.loc=op.loc
        contract=CONTRACTS.get(op.kind)
        if contract is None:
            self.error("UNSUPPORTED_OP",f"unregistered operation {op.kind}"); return
        if type(op.attrs) is not contract.attrs or not contract.accepts_inputs(len(op.inputs)) or len(op.outputs)!=contract.output_count(op.attrs):
            self.error("OP_STRUCTURE",f"{op.kind}: incorrect attributes or port count"); return
        for id in op.inputs:
            if id not in self.scope.values:
                self.error("VALUE_SCOPE",f"{id}: undefined or escaped value"); return
        inputs=tuple(self.scope.values[id] for id in op.inputs)
        for v in op.outputs:
            self.shape(v.type.shape); self.distribution(v.type.distribution)
        attrs=op.attrs; r=None
        ring_type = None
        if isinstance(attrs,(MetaSelectAttrs,RowAttrs,MetaShiftAttrs,ResourceAttrs,StateReadAttrs,RangeAttrs,EmbeddingAttrs,LookupAttrs,IndexedRangeAttrs,MoeSetupAttrs,MoeReadAttrs,MoePublishAttrs,MoeScoreAttrs,GroupWriteAttrs,MetaReadAttrs,MetaEntriesAttrs,RingSendAttrs,RingReceiveAttrs)):
            r=self.address(attrs.resource)
            if r is None: return
        if r is not None and r.role == ResourceRole.HOLD and op.kind != "vpu.hold":
            self.error("HOLD_ACCESS", "an immutable VPU operand can only be used through its value")
            return
        if isinstance(attrs, (MoeReadAttrs, MoePublishAttrs, MoeScoreAttrs)):
            workload = self.scope.workloads.get(r.id)
            if workload is None:
                self.error("MOE_SETUP", "route operation requires a live setup in this scope")
            elif workload.setup != attrs.setup:
                self.error("STALE_MOE_WORKLOAD", "route handle belongs to an earlier or different setup")
        check_operands(self, op, inputs, contract.operands)
        if contract.validate is not None:
            contract.validate(self, op, inputs)
        if check_sparse_table(self, op, inputs) or check_selected_meta(self, op, inputs, r) or check_queue_op(self, op, inputs) or check_forward(self, op, inputs) or check_row_op(self, op, inputs, r) or check_stream_op(self, op, inputs):
            pass
        elif check_state_op(self, op, inputs, r):
            pass
        elif op.kind == "vpu.hold":
            self.flow(inputs[0])
            if r.role != ResourceRole.HOLD or r.space != Space.VPU or r.shape is None:
                self.error("HOLD_RESOURCE", "hold requires a fresh VPU operand declaration")
                return
            if r.id in self.scope.regions:
                self.error("DUPLICATE_SETUP", f"{r.name}: a hold cannot be reassigned")
                return
            self.distribution(r.distribution)
            self.shape(r.shape)
            self.match_type(op.outputs[0].type,
                            ValueType(ValueKind.HOLD, r.dtype, r.shape, r.distribution), r.name)
            version = VersionRef(r.id, op.id)
            if op.outputs[0].version != version:
                self.error("VERSION", "a hold must reference its defining operation")
            self.scope.regions[r.id] = RegionState(r.shape, filled=True, version=version, writes=const(1))
        elif op.kind == "region.setup":
            if r.space not in (Space.ACT,Space.VPU,Space.VPU_STATE_REG,Space.META):
                self.error("RESOURCE_SPACE","setup requires an on-chip region"); return
            if r.id in self.scope.regions:
                self.error("DUPLICATE_SETUP",f"{r.name}: region already declared on this path"); return
            self.distribution(r.distribution)
            if r.shape is not None: self.shape(r.shape)
            if r.space==Space.ACT:
                if r.uses is not None and self.expression(r.uses,ScalarType.INDEX): self.require(r.uses>=1,"ACT_USE","use must be positive")
            elif r.uses is not None: self.error("ACT_USE","only ActBuf has use counts")
            if r.append is not None:
                if r.space!=Space.ACT: self.error("APPEND_RESOURCE","append is only valid for ActBuf")
                elif self.expression(r.append,ScalarType.INDEX): self.require(r.append>=1,"APPEND_COUNT","append must be positive")
            if r.meta_entries is not None:
                if r.space != Space.META or r.layout not in (MetaLayout.BROADCAST, MetaLayout.ONE_TO_ONE):
                    self.error("META_SELECTED", "selected storage requires BROADCAST or ONE_TO_ONE metadata")
                if self.expression(r.meta_entries, ScalarType.INDEX):
                    self.require(r.meta_entries > 0, "META_ENTRIES", "metadata table must be nonempty")
                if r.shape is None:
                    self.error("META_SHAPE", "selected metadata needs an entry shape")
            if r.space==Space.META:
                if r.layout not in (MetaLayout.BROADCAST, MetaLayout.ONE_TO_ONE, MetaLayout.SHIFT_BROADCAST):
                    self.error("UNSUPPORTED_META_LAYOUT","phase two supports BROADCAST and ONE_TO_ONE meta")
                elif r.layout in (MetaLayout.BROADCAST, MetaLayout.SHIFT_BROADCAST) and r.distribution.kind!=DistributionKind.SHARED:
                    self.error("META_LAYOUT","BROADCAST meta must use a shared distribution")
                elif r.layout==MetaLayout.ONE_TO_ONE and r.distribution.kind!=DistributionKind.PER_LANE:
                    self.error("META_LAYOUT","ONE_TO_ONE meta must use a lane prefix")
            elif r.layout is not None: self.error("META_LAYOUT","MetaLayout is only valid for MetaBuf")
            if r.space in (Space.ACT,Space.VPU,Space.VPU_STATE_REG) and r.distribution.kind!=DistributionKind.PER_LANE:
                self.error("LANES","ActBuf/VpuBuf/VpuStateReg require a prefix distribution")
            self.scope.regions[r.id]=RegionState(r.shape, queue_setup_loops=tuple(loop.id for loop in self.loop_nodes))
        elif op.kind == "moe.setup":
            if self.scope.context is not None:
                self.error("CONTROL_IN_VPU", "route setup is a control-side operation")
            if r.space != Space.MOE or r.role != ResourceRole.ROUTE:
                self.error("RESOURCE_ROLE", "moe.setup requires a route resource")
            self.expression(attrs.tokens, ScalarType.INDEX)
            self.require(attrs.tokens >= 1, "MOE_TOKENS", "route input must be nonempty")
            self.require(attrs.tokens <= self.p.hardware.route_cap, "MOE_CAPACITY",
                         "route workload exceeds hardware route_cap; host must split submissions")
            self.require(attrs.top_k <= self.p.hardware.route_topk_max, "MOE_CAPACITY",
                         "route top-k exceeds hardware route_topk_max")
            if r.shape is not None:
                self.require(attrs.tokens <= r.shape[0], "MOE_CAPACITY", "route workload exceeds declared token capacity")
            if r.id in self.scope.workloads:
                self.finish_workload(self.scope.workloads[r.id])
            self.scope.workloads[r.id] = RouteWorkload(op.id, attrs.tokens, attrs.top_k)
            self.scope.moe_tokens[r.id] = attrs.tokens
            self.scope.moe_entries.pop(r.id, None)
            self.scope.moe_counts.pop(r.id, None)
            self.scope.moe_expert_bounds.pop(r.id, None)
            self.scope.moe_published.discard(r.id)
            self.expression(attrs.top_k, ScalarType.INDEX)
            if self.expression(attrs.top_k, ScalarType.INDEX):
                self.require(attrs.top_k >= 1, "TOPK", "MoE top-k must be positive")
            if attrs.expert_count is not None:
                if self.expression(attrs.expert_count, ScalarType.INDEX):
                    self.require(attrs.expert_count >= 1, "MOE_EXPERTS", "expert count must be positive")
                    self.require(attrs.top_k <= attrs.expert_count, "TOPK", "route top-k exceeds expert count")
                    # Model expert counts are static constants in this phase;
                    # retain a concrete bound for control-value expressions.
                    if attrs.expert_count.op == "const":
                        self.scope.moe_expert_bounds[r.id] = attrs.expert_count.literal
        elif op.kind in ("moe.read_next_batch", "moe.read_batch_count"):
            if self.scope.context is not None:
                self.error("CONTROL_IN_VPU", "route metadata reads are control-side MMIO")
            if r.space != Space.MOE or r.role != ResourceRole.ROUTE:
                self.error("RESOURCE_ROLE", "moe.read_next_batch requires a route resource")
            if r.id not in self.scope.moe_published:
                self.error("MOE_UNPUBLISHED", "publish routes before reading a batch")
            work = self.scope.workloads.get(r.id)
            if work is None:
                self.error("MOE_SETUP", "setup routes before reading workload metadata")
            else:
                self.require(work.published == work.tokens, "MOE_PUBLICATION_COUNT", "all token routes must be published before consuming the workload")
                if op.kind == "moe.read_batch_count":
                    if work.batches is not None:
                        self.error("MOE_SEALED", "read_batch_count already sealed this workload")
                    self.require(work.reads == 0, "MOE_SEALED", "read batch count before consuming entries")
                    work.batches = op.outputs[0].expr
                else:
                    work.reads = work.reads + 1
            if op.kind == "moe.read_next_batch":
                self.scope.moe_entries[r.id] = VersionRef(r.id, op.id)
                self.scope.moe_counts[r.id] = op.outputs[1].expr
        elif op.kind == "moe.score_pop":
            if r.space != Space.MOE or r.role != ResourceRole.ROUTE:
                self.error("RESOURCE_ROLE", "moe.score_pop requires a route resource")
            self.expression(attrs.count, ScalarType.INDEX)
            self.require(attrs.count >= 1, "MOE_SCORE", "score entry must have an active lane")
            if r.id not in self.scope.moe_entries:
                self.error("MOE_SCORE_ENTRY", "select a batch before reading scores")
            elif op.outputs[0].version != self.scope.moe_entries[r.id]:
                self.error("VERSION", "MoE score hold is not bound to its entry")
            if r.id in self.scope.moe_counts:
                self.require(attrs.count == self.scope.moe_counts[r.id], "MOE_SCORE_COUNT", "score count must match selected entry")
        elif op.kind == "moe.publish":
            if r.space != Space.MOE or r.role != ResourceRole.ROUTE:
                self.error("RESOURCE_ROLE", "moe.publish requires a route resource")
            if r.id not in self.scope.moe_tokens:
                self.error("MOE_SETUP", "setup route storage before publishing")
            self.scope.moe_published.add(r.id)
            ids, experts, scores = inputs
            if ids.type.kind != ValueKind.CONTROL or len(ids.type.shape) != 1:
                self.error("MOE_PUBLISH", "token IDs must be a control sequence")
            if experts.type.dtype != DType.U32 or scores.type.dtype != DType.F32:
                self.error("MOE_PUBLISH", "expert indices must be U32 and route scores F32")
            if experts.type.kind == ValueKind.HOLD:
                self.read_hold(experts)
            else:
                self.flow(experts)
            self.flow(scores)
            self.match_distribution(experts.type.distribution, scores.type.distribution, "route score/index lanes")
            if scores.type.distribution.kind != DistributionKind.PER_LANE:
                self.error("MOE_PUBLISH", "route publication requires a token lane prefix")
            work = self.scope.workloads.get(r.id)
            if work is not None and len(ids.type.shape) == 1:
                self.match_shape(experts.type.shape, (work.top_k,), "route indices")
                self.match_shape(scores.type.shape, (work.top_k,), "route scores")
                self.match_distribution(scores.type.distribution, Distribution.prefix(ids.type.shape[0]), "token sequence versus route lanes")
                if work.batches is not None or not same_expr(work.reads, 0):
                    self.error("MOE_SEALED", "cannot publish after workload consumption starts")
                work.published = work.published + ids.type.shape[0]
        elif op.kind == "control.positions":
            if not isinstance(attrs, ControlRangeAttrs):
                self.error("CONTROL_RANGE", "positions needs a control range")
            else:
                self.expression(attrs.begin, ScalarType.INDEX)
                self.expression(attrs.end, ScalarType.INDEX)
                self.require(attrs.end > attrs.begin, "RANGE", "position range must be nonempty")
                if self.scope.context is not None:
                    self.error("CONTROL_IN_VPU", "control positions are created by the control side")
        elif op.kind.startswith("dram."):
            if not self.resource(r.id,(Space.DRAM,)): return
            if r.shape is None: self.error("SHAPE","DRAM resource needs a declared shape"); return
            roles={
                "dram.read_token":ResourceRole.TOKEN,
                "dram.read_token_at":ResourceRole.TOKEN,
                "dram.write_token":ResourceRole.TOKEN,
                "dram.write_token_at":ResourceRole.TOKEN,
                "dram.read_rope":ResourceRole.ROPE,
                "dram.read_cache":ResourceRole.CACHE,
                "dram.write_cache":ResourceRole.CACHE,
                "dram.read_swa_cache":ResourceRole.CACHE,
                "dram.write_swa_cache":ResourceRole.CACHE,
                "dram.write_conv_state":ResourceRole.WINDOW,
                "dram.read_weight":ResourceRole.WEIGHT,
                "dram.read_embedding":ResourceRole.WEIGHT,
                "dram.read_lookup_entries":ResourceRole.WEIGHT,
                "dram.read_lookup":ResourceRole.WEIGHT,
                "dram.read_meta":ResourceRole.META,
                "dram.read_meta_entries":ResourceRole.META,
            }
            allowed_roles = {roles[op.kind]}
            if op.kind in ("dram.read_weight", "dram.read_embedding", "dram.read_lookup"):
                allowed_roles.add(ResourceRole.EMBEDDING)
            if r.role not in allowed_roles:
                self.error("RESOURCE_ROLE", f"{op.kind} cannot access {r.role}")
            if op.kind in ("dram.read_cache", "dram.write_cache") and r.window is not None:
                self.error("CACHE_PORT", "sliding cache requires the explicit SWA read/write port")
            if op.kind in ("dram.read_swa_cache", "dram.write_swa_cache", "dram.write_conv_state") and r.window is None:
                self.error("CACHE_PORT", "windowed DRAM port requires a declared window")
            if isinstance(attrs, MetaEntriesAttrs):
                if not r.family_bounds or not attrs.resource.indices or not r.name.endswith("[*]"):
                    self.error("RESOURCE_INDEX", "metadata entries require an array of metadata leaves")
                elif self.expression(attrs.end, ScalarType.INDEX):
                    self.require(attrs.count > 0, "META_RANGE", "metadata entry span must be nonempty")
                    self.require(attrs.end <= r.family_bounds[-1],
                                 "META_RANGE", "metadata entry span exceeds array capacity")
            if isinstance(attrs, LookupAttrs):
                if len(r.shape) != 2:
                    self.error("SHAPE", "lookup table must have [rows,dim] shape")
                    return
                if self.expression(attrs.index, ScalarType.INDEX):
                    self.require(attrs.index >= 0, "RANGE", "negative lookup index")
                    self.require(attrs.index < r.shape[0], "RANGE", "lookup index exceeds table capacity")
            if isinstance(attrs,EmbeddingAttrs):
                ids=self.address(attrs.token_ids, (Space.DRAM,))
                if ids is None: return
                expected_ids = (ResourceRole.LOOKUP_IDS if op.kind == "dram.read_lookup_entries"
                                else ResourceRole.TOKEN_IDS)
                if ids.role != expected_ids:
                    self.error("RESOURCE_ROLE", f"{op.kind} requires {expected_ids} indices")
                if ids.dtype!=DType.U32:
                    self.error("DTYPE", "table lookup IDs must be U32")
                if ids.shape is None or len(ids.shape)!=1 or len(r.shape)!=2:
                    self.error("SHAPE", "embedding lookup needs IDs [capacity] and weight [vocab_size,dim]")
                    return
                if self.expression(attrs.begin,ScalarType.INDEX) and self.expression(attrs.end,ScalarType.INDEX):
                    self.require(attrs.begin>=0,"RANGE","negative embedding position begin")
                    self.require(attrs.end>attrs.begin,"RANGE","embedding transfer must be nonempty")
                    self.require(attrs.end<=ids.shape[0],"RANGE","embedding positions exceed token-ID capacity")
                    self.require(attrs.end-attrs.begin<=self.p.hardware.m,"RANGE","embedding transfer exceeds hardware m")
            if isinstance(attrs,RangeAttrs):
                if attrs.group is not None:
                    if op.kind != "dram.read_rope":
                        self.error("DMA_GROUP", "directed range is supported only for RoPE")
                    self.expression(attrs.group, ScalarType.INDEX)
                    self.require(attrs.group >= 0, "LANES", "DMA destination must be nonnegative")
                    self.require(attrs.group < self.p.hardware.m, "LANES", "DMA destination exceeds m")
                    self.require(attrs.end - attrs.begin == 1, "META_RANGE", "directed RoPE reads one position")
                if len(r.shape)!=2: self.error("SHAPE","ranged DRAM resources must have [capacity,dim] shape"); return
                if self.expression(attrs.begin,ScalarType.INDEX) and self.expression(attrs.end,ScalarType.INDEX):
                    self.require(attrs.begin>=0,"RANGE","negative token begin")
                    self.require(attrs.end>attrs.begin,"RANGE","token transfer must be nonempty")
                    self.require(attrs.end<=r.shape[0],"RANGE","token range exceeds pool capacity")
                    if r.role == ResourceRole.CACHE and r.window is not None:
                        self.require(attrs.end-attrs.begin <= r.window + self.p.hardware.m - 1,
                                     "CACHE_CAPACITY", "cache range exceeds guarded sliding storage")
                    if op.kind in ("dram.read_token", "dram.read_rope", "dram.write_token", "dram.write_cache", "dram.write_swa_cache", "dram.write_conv_state"):
                        self.require(attrs.end-attrs.begin<=self.p.hardware.m,"RANGE","per-lane DRAM transfer exceeds hardware m")
            if op.kind in ("dram.read_token_at", "dram.write_token_at"):
                ids = inputs[0]
                if ids.type.kind != ValueKind.CONTROL or len(ids.type.shape) != 1:
                    self.error("INDEX_DMA", "indexed DMA needs a control token-id sequence")
                if self.expression(attrs.index, ScalarType.INDEX):
                    self.require(attrs.index >= 0, "INDEX_DMA", "indexed DMA position must be nonnegative")
                    producer = self.producers.get(ids.id)
                    extent = ids.type.shape[0] if len(ids.type.shape) == 1 else const(0)
                    if isinstance(producer, Operation) and producer.kind == "moe.read_next_batch":
                        extent = producer.outputs[1].expr
                    self.require(attrs.index < extent, "INDEX_DMA", "indexed DMA position must be below the sequence's valid count")
                if attrs.group is not None and self.expression(attrs.group, ScalarType.INDEX):
                    self.require(attrs.group >= 0, "LANES", "DMA group must be nonnegative")
                    self.require(attrs.group < self.p.hardware.m, "LANES", "DMA group exceeds hardware m")
                if op.kind == "dram.write_token_at":
                    v = inputs[1]
                    if v.type.kind == ValueKind.ACT_POP:
                        self.consume_activation(v)
                    else:
                        self.flow(v)
                    if v.type.dtype != r.dtype: self.error("DTYPE", "indexed token write dtype mismatch")
                    self.match_shape(v.type.shape, r.shape[1:], "indexed token write")
                    if attrs.group is None:
                        self.match_distribution(v.type.distribution, Distribution.prefix(1), "indexed token write")
                    elif v.type.distribution.kind == DistributionKind.PER_LANE:
                        self.require(attrs.group < v.type.distribution.extent, "LANES", "DMA output group is not active")
                    else:
                        self.match_distribution(v.type.distribution, Distribution.at_group(attrs.group), "indexed token write")
                else:
                    if self.scope.context is not None:
                        self.error("CONTROL_IN_VPU", "indexed token reads are control-side DMA")
                    self.scope.epoch += 1
            elif op.kind in ("dram.write_token", "dram.write_cache", "dram.write_swa_cache", "dram.write_conv_state"):
                v = inputs[0]
                if v.type.kind == ValueKind.ACT_POP and op.kind in ("dram.write_token", "dram.write_cache"):
                    self.consume_activation(v)
                else:
                    self.flow(v)
                if v.type.dtype!=r.dtype: self.error("DTYPE","DRAM row write dtype mismatch")
                self.match_shape(v.type.shape,r.shape[1:],"DRAM row write")
                if self.scope.field_cascade is not None:
                    self.require(attrs.end - attrs.begin == 1, "RANGE", "one row per emitting cascade group")
                    self.match_distribution(v.type.distribution, Distribution.at_group(self.scope.field_cascade.group.expr), "cascade cache write")
                else:
                    self.match_distribution(v.type.distribution,Distribution.prefix(attrs.end-attrs.begin),"DRAM row write")
            else:
                if self.scope.context is not None: self.error("CONTROL_IN_VPU","DRAM reads belong in control blocks, not arrival arithmetic")
                if op.kind in ("dram.read_token", "dram.read_embedding", "dram.read_lookup", "dram.read_lookup_entries"):
                    # Token/embedding data creates a new arrival. Weight/meta,
                    # rope and cache reads are control-side queue entries.
                    self.scope.epoch += 1
        elif op.kind == "buffer.push_at":
            if not self.resource(r.id, (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META)): return
            state = self.scope.regions[r.id]
            value = inputs[0]
            if not self.expression(attrs.group, ScalarType.INDEX): return
            if r.distribution.kind != DistributionKind.PER_LANE:
                self.error("LANES", "directed fills require a per-lane region")
                return
            self.require(attrs.group >= 0, "LANES", "write view group must be nonnegative")
            self.require(attrs.group < r.distribution.extent, "LANES", "write view is outside its region")
            if r.space == Space.META:
                producer = self.producers.get(value.id)
                if (r.layout != MetaLayout.ONE_TO_ONE or value.type.kind != ValueKind.DRAM_READ
                        or not isinstance(producer, Operation) or producer.kind not in ("dram.read_meta", "dram.read_rope")):
                    self.error("BUFFER_SOURCE", "directed metadata fills require read_meta(to=...) and ONE_TO_ONE")
                if self.scope.flow_epochs.get(value.id) != self.scope.epoch:
                    self.error("FLOW_LIFETIME", "directed metadata DMA crossed another arrival")
            elif r.space == Space.ACT and value.type.kind == ValueKind.DRAM_READ:
                producer = self.producers.get(value.id)
                if not isinstance(producer, Operation) or producer.kind != "dram.read_token_at":
                    self.error("BUFFER_SOURCE", "directed ActBuf DMA fill needs a token read")
                if self.scope.flow_epochs.get(value.id) != self.scope.epoch:
                    self.error("FLOW_LIFETIME", "directed DMA wire crossed another arrival")
            else:
                self.flow(value)
            self.match_distribution(value.type.distribution, Distribution.at_group(attrs.group), "directed local write")
            if r.append is not None:
                self.error("APPEND_MODE", "directed fills cannot write an append region")
            if state.filled:
                self.error("DIRECTED_REFILL", "directed initialization requires an unfilled region")
            for begin, end in state.lane_fills:
                self.require((attrs.group < begin) | (attrs.group >= end),
                             "LANE_REFILL", "the same lane cannot be initialized twice")
            if value.type.dtype != r.dtype:
                self.error("DTYPE", "directed fill dtype mismatch")
            if state.shape is None: state.shape = value.type.shape
            else: self.match_shape(value.type.shape, state.shape, r.name)
            state.lane_fills.append((attrs.group, attrs.group + 1))
            state.filled = self.filled_prefix(state, r.distribution.extent)
            state.version = VersionRef(r.id, op.id)
            state.writes = state.writes + 1
        elif op.kind in ("buffer.push", "buffer.push_append", "buffer.pop", "buffer.pop_at"):
            if not self.resource(r.id,(Space.ACT,Space.VPU,Space.VPU_STATE_REG,Space.META)): return
            state=self.scope.regions[r.id]
            if op.kind == "buffer.pop_at":
                if r.space != Space.ACT or r.distribution.kind != DistributionKind.PER_LANE:
                    self.error("ACT_PORT", "directed pop requires a prefix-distributed ActBuf")
                    return
                if self.expression(attrs.group, ScalarType.INDEX):
                    self.require(attrs.group >= 0, "LANES", "read group must be nonnegative")
                    self.require(attrs.group < r.distribution.extent, "LANES", "read group is not active")
            if op.kind in ("buffer.push", "buffer.push_append"):
                v=inputs[0]
                appending=op.kind=="buffer.push_append"
                if appending and r.append is None:
                    self.error("APPEND_RESOURCE",f"{r.name}: push_append requires append setup")
                if not appending and r.append is not None:
                    self.error("APPEND_MODE",f"{r.name}: append region must use push_append")
                allowed=(ValueKind.DRAM_READ,) if r.space==Space.META else ((ValueKind.FLOW,ValueKind.DRAM_READ) if r.space==Space.ACT else (ValueKind.FLOW,))
                if v.type.kind not in allowed: self.error("BUFFER_SOURCE",f"cannot fill {r.space} from {v.type.kind}")
                if v.type.kind==ValueKind.DRAM_READ:
                    producer=self.producers.get(v.id)
                    if r.space==Space.META:
                        valid_sources=("dram.read_meta", "dram.read_meta_entries", "dram.read_rope")
                    else:
                        valid_sources=("dram.read_token", "dram.read_token_at", "dram.read_embedding", "dram.read_lookup", "dram.read_lookup_entries")
                    if (r.space == Space.META and isinstance(producer, Operation)
                            and producer.kind == "dram.read_meta_entries" and r.layout not in (MetaLayout.ONE_TO_ONE, MetaLayout.SHIFT_BROADCAST)):
                        self.error("META_LAYOUT", "metadata entry spans require ONE_TO_ONE storage")
                    if not isinstance(producer,Operation) or producer.kind not in valid_sources:
                        self.error("BUFFER_SOURCE",f"{r.space} needs {valid_sources}, not an arbitrary DRAM wire")
                    if self.scope.flow_epochs.get(v.id)!=self.scope.epoch:
                        self.error("FLOW_LIFETIME","a DRAM wire cannot be held across another arrival")
                elif v.type.kind==ValueKind.FLOW: self.flow(v)
                if r.space==Space.ACT and not appending and state.filled: self.error("ACT_REFILL",f"{r.name}: ordinary ActBuf region cannot be filled twice")
                if not appending and (state.lane_fills or state.row_fills) and not state.filled:
                    self.error("PARTIAL_FILL", "whole-region push cannot overwrite pending directed initialization")
                if appending:
                    if r.space!=Space.ACT: self.error("APPEND_RESOURCE",f"{r.name}: only ActBuf supports push_append")
                    producer = self.producers.get(v.id)
                    bundle = isinstance(producer, Operation) and producer.kind == "ring.gather"
                    element_shape = v.type.shape[1:] if bundle else v.type.shape
                    appended = v.type.shape[0] if bundle else const(1)
                    if len(element_shape)!=1: self.error("APPEND_SHAPE",f"{r.name}: append needs a vector or ordered gather bundle")
                    if state.element_shape is None: state.element_shape=element_shape
                    else: self.match_shape(element_shape,state.element_shape,f"{r.name} append element")
                    state.appended=state.appended+appended
                    if r.append is not None: self.require(state.appended<=r.append,"APPEND_OVERFLOW",f"{r.name}: appended more elements than declared")
                    if r.append is not None and len(element_shape)==1:
                        expected_shape = (r.append*element_shape[0],)
                        if state.shape is None: state.shape=expected_shape
                        else: self.match_shape(state.shape, expected_shape, f"{r.name} concatenated dim")
                elif state.element_shape is None:
                    state.element_shape=v.type.shape
                if v.type.dtype!=r.dtype: self.error("DTYPE",f"{r.name}: fill dtype mismatch")
                producer=self.producers.get(v.id)
                shifted = r.space == Space.META and r.layout == MetaLayout.SHIFT_BROADCAST
                if shifted:
                    if isinstance(producer, Operation) and producer.kind == "dram.read_meta_entries":
                        self.match_distribution(v.type.distribution, Distribution.shared(), "four-row periodic table")
                        self.match_shape(r.shape, v.type.shape, "periodic table shape")
                    elif isinstance(producer, Operation) and producer.kind == "dram.read_meta":
                        self.match_distribution(v.type.distribution, Distribution.shared(), "four-row periodic table")
                        self.match_shape(r.shape, v.type.shape, "periodic table shape")
                    else:
                        self.error("META_LAYOUT", "periodic table fill requires metadata DMA")
                elif r.space==Space.META and r.layout==MetaLayout.BROADCAST and isinstance(producer,Operation) and producer.kind=="dram.read_rope":
                    self.require(producer.attrs.end-producer.attrs.begin==1,"META_RANGE","BROADCAST RoPE must read exactly one position")
                elif r.space == Space.META and r.layout == MetaLayout.ONE_TO_ONE and isinstance(producer, Operation) and producer.kind == "dram.read_meta_entries":
                    self.match_distribution(v.type.distribution, Distribution.shared(), "metadata table DMA")
                    self.match_shape(v.type.shape, (r.distribution.extent, *(state.shape or v.type.shape[1:])), r.name)
                else:
                    self.match_storage_destination(v.type.distribution,r.distribution,r.name)
                table_fill = r.space == Space.META and isinstance(producer, Operation) and producer.kind == "dram.read_meta_entries"
                if table_fill and not shifted and state.shape is None:
                    state.shape = v.type.shape[1:]
                if not appending and not shifted and not table_fill:
                    if state.shape is None: state.shape=v.type.shape
                    else: self.match_shape(v.type.shape,state.shape,r.name)
                state.filled=True; state.version=VersionRef(r.id,op.id); state.writes=state.writes+1
            else:
                if r.layout == MetaLayout.SHIFT_BROADCAST:
                    self.error("META_LAYOUT", "periodic metadata requires phase and consumer prefix")
                if not state.filled: self.error("UNFILLED_HOLD",f"{r.name}: pop before fill",related=(r.loc,))
                if r.append is not None:
                    self.require(state.appended == r.append, "APPEND_INCOMPLETE", "pop requires the complete concatenation")
                if op.outputs[0].version!=state.version: self.error("VERSION",f"{r.name}: pop does not bind current content")
                if self.scope.field_cascade is not None and r.distribution.kind == DistributionKind.PER_LANE:
                    self.require(r.distribution.extent == self.scope.field_cascade.active,
                                 "LANES", "cascade holds must cover exactly its token prefix")
                if r.space==Space.ACT:
                    state.issued=state.issued+1
                    if r.uses is not None: self.require(state.issued<=r.uses,"ACT_OVERUSE",f"{r.name}: more logical uses than declared")
        elif op.kind == "ring.push":
            if r.space != Space.RING or r.role != ResourceRole.FIFO:
                self.error("RING_RESOURCE", "Ring.push requires the global ring resource")
            source = inputs[0]
            if self.scope.context is None:
                self.error("RING_CONTEXT", "Ring.push is an output of the sending VPU arrival fragment")
            self.flow(source)
            if source.id in self.scope.arrivals:
                self.error("FLOW_LIFETIME", "ring send cannot replay an already consumed flow")
            self.scope.arrivals.add(source.id)
            self.expression(attrs.to, ScalarType.INDEX, allow_lane=True)
            self.expression(attrs.when, ScalarType.BOOL, allow_lane=True)
            neighbor = is_neighbor_send(source.type, attrs.to, attrs.when)
            if len(source.type.shape) != 1:
                self.error("RING_SHAPE", "point-to-point ring sends transport one vector")
            distribution = source.type.distribution
            if neighbor:
                self.require(distribution.extent >= 1, "RING_SOURCE", "neighbor source must be a nonempty prefix")
                self.require(distribution.extent <= self.p.hardware.m, "RING_SOURCE", "neighbor source exceeds m")
            else:
                self.expression(attrs.to, ScalarType.INDEX)
                if not same_expr(attrs.when, True):
                    self.error("RING_PREDICATE", "predicated sends require to=Lane.index+1, when=Lane.index+1<E on prefix E")
                self.require(attrs.to >= 0, "RING_DESTINATION", "ring destination must be nonnegative")
                self.require(attrs.to < self.p.hardware.m, "RING_DESTINATION", "ring destination must be below m")
                if distribution.kind == DistributionKind.PER_LANE:
                    self.require(distribution.extent == 1, "RING_SOURCE", "Ring.push needs one sending group or a predicated neighbor prefix")
                elif distribution.kind != DistributionKind.AT_GROUP:
                    self.error("RING_SOURCE", "Ring.push needs a local flow")
            self.scope.ring_pending.append(RingMessage(op.id, source.type, attrs.to, neighbor=neighbor))
        elif op.kind == "ring.pop":
            if r.space != Space.RING or r.role != ResourceRole.FIFO:
                self.error("RING_RESOURCE", "Ring.pop requires the global ring resource")
            if self.scope.context is not None:
                self.error("RING_CONTEXT", "Ring.pop declares a new receive arrival")
            self.expression(attrs.lane, ScalarType.INDEX)
            self.require(attrs.lane >= 1, "LANES", "ring receive prefix must be nonempty")
            self.require(attrs.lane <= self.p.hardware.m, "LANES", "ring receive prefix exceeds m")
            try:
                messages, remaining = take_receives(self.scope.ring_pending, attrs.lane, self.scope.facts)
            except RingMatchError as exc:
                self.error(exc.code, str(exc))
                return
            if tuple(link_key(m.link) for m in messages) != tuple(link_key(link) for link in attrs.sends):
                self.error("RING_MATCH", "receive links must consume the oldest payload per destination")
            if not messages:
                self.error("RING_EMPTY", "Ring.pop has no unmatched sends")
            else:
                ring_type = messages[0].type
                for message in messages:
                    self.match_shape(message.type.shape, ring_type.shape, "ring receive payload")
                    if message.type.dtype != ring_type.dtype:
                        self.error("DTYPE", "ring receive batch mixes payload dtypes")
            self.scope.ring_pending = remaining
            self.scope.epoch += 1
        elif op.kind == "ring.gather":
            source = inputs[0]
            if self.scope.ring_pending:
                self.error("RING_REMAINDER", "receive pending point-to-point traffic before ordered gather")
            if self.scope.context is not None:
                self.error("CONTROL_IN_VPU", "ring transfers are explicit routing operations outside VPU arithmetic")
            self.flow(source)
            if source.id in self.scope.arrivals:
                self.error("FLOW_LIFETIME", "a ring input cannot be replayed after consumption")
            self.scope.arrivals.add(source.id)
            self.expression(attrs.to, ScalarType.INDEX)
            self.require(attrs.to >= 0, "RING_DESTINATION", "ring destination must be nonnegative")
            self.require(attrs.to < self.p.hardware.m, "RING_DESTINATION", "ring destination must be below m")
            if len(source.type.shape) != 1:
                self.error("RING_SHAPE", "gather currently transports vector payloads")
            distribution = source.type.distribution
            if distribution.kind != DistributionKind.PER_LANE:
                self.error("RING_SOURCE", "gather requires a prefix flow")
            self.require(attrs.to == 0, "RING_DESTINATION", "gather collects the prefix in group 0")
            self.scope.epoch += 1
        elif op.kind in ("wkv.push","wkv.pop"):
            if not self.resource(r.id,(Space.WKV,)): return
            if self.scope.context is not None: self.error("CONTROL_IN_VPU","RHS transfers belong in control blocks")
            if op.kind=="wkv.push":
                v=inputs[0]; producer=self.producers.get(v.id)
                if (v.type.kind!=ValueKind.DRAM_READ or
                    v.type.distribution.kind!=DistributionKind.SHARED or
                    not isinstance(producer,Operation) or
                    producer.kind not in ("dram.read_weight", "dram.read_cache", "dram.read_swa_cache")):
                    self.error("RHS_SOURCE","RHS must be a shared weight or cache read")
                if self.scope.flow_epochs.get(v.id)!=self.scope.epoch: self.error("FLOW_LIFETIME","RHS wire has crossed another arrival")
                self.scope.fifo.append((v.type,VersionRef(r.id,op.id)))
                self.scope.rhs_order.append(op.id)
            else:
                if not self.scope.fifo: self.error("FIFO_EMPTY","pop from empty RHS FIFO"); return
                rhs_type,version=self.scope.fifo.pop(0)
                self.consume_rhs_entry(version.writer)
                if op.outputs[0].version!=version: self.error("FIFO_ORDER","RHS pop does not bind the oldest entry")
                self.scope.pending_rhs.append(op.outputs[0].id)
        elif op.kind.startswith("gemm."):
            lhs,rhs=inputs
            if self.scope.context is not None: self.error("CONTROL_IN_VPU","GEMM is not VPU arithmetic")
            if not self.scope.pending_rhs or self.scope.pending_rhs[0]!=rhs.id:
                self.error("FIFO_ORDER","GEMM does not consume the oldest issued RHS")
            else: self.scope.pending_rhs.pop(0)
            for v in inputs:
                if v.type.kind == ValueKind.ACT_POP:
                    self.consume_activation(v)
                elif v.type.kind == ValueKind.RHS_POP:
                    self.scope.bindings[v.id]=self.scope.bindings.get(v.id,const(0))+1
            self.scope.epoch+=1
        try:
            shapes={rid:s.shape for rid,s in self.scope.regions.items() if s.shape is not None}
            inferred=output_types(op.kind,attrs,inputs,self.resources,shapes,
                                  rhs_type=rhs_type if op.kind=="wkv.pop" else None,
                                  ring_type=ring_type, local_group=self.scope.field_cascade.group.expr if self.scope.field_cascade is not None else None)
            for v,t in zip(op.outputs,inferred): self.match_type(v.type,t,v.id)
        except (KeyError,IndexError,TypeError):
            self.error("SHAPE_INFERENCE",f"{op.kind}: missing or incompatible operand/resource shapes")
        expected_effects=effects_for(op,inputs)
        if not self.same_effects(op.effects, expected_effects):
            self.error("EFFECTS",f"{op.kind}: effects do not match the operation contract")
        for v in op.outputs:
            expected_context=self.scope.context if is_vpu_operator(op.kind) else None
            if v.context!=expected_context: self.error("FLOW_CONTEXT",f"{v.id}: invalid arrival context annotation")
            if op.kind not in ("vpu.hold", "buffer.pop", "buffer.pop_at", "buffer.pop_row", "meta.shift_pop", "meta.select_pop", "wkv.pop", "moe.score_pop", "topk.pop", "sparse.pop", "wkv.entry_pop", "ring.queue_pop") and v.version is not None:
                self.error("VERSION",f"{v.id}: fabricated storage version")
            self.scope.values[v.id]=v
            if v.type.kind == ValueKind.CONTROL:
                # A control result is a runtime scalar/sequence handle.  It
                # may be converted to an index expression only after this
                # operation, never treated as an activation flow.
                lower, upper = 0, None
                producer = self.producers.get(v.id)
                if isinstance(producer, Operation) and producer.kind == "sparse.pop":
                    domain = self.resources[producer.attrs.resource.resource].append
                    if domain is None:
                        self.error("RESOURCE_ATTRIBUTES", "sparse resource lacks an index bound")
                        continue
                    bound = self.scope.facts.interval(domain)[1]
                    upper = bound - 1 if bound is not None else None
                    self.scope.facts.assume(v.expr < domain)
                if isinstance(producer, Operation) and producer.kind == "moe.read_batch_count":
                    work = self.scope.workloads.get(producer.attrs.resource.resource)
                    lower = 1
                    if work is not None:
                        upper = self.scope.facts.interval(work.tokens * work.top_k)[1]
                if isinstance(producer, Operation) and producer.kind == "moe.read_next_batch":
                    route = producer.attrs.resource.resource
                    if v.id == producer.outputs[1].id:
                        lower, upper = 1, self.p.hardware.m
                        capacity = self.resources[route].shape
                        if capacity is not None and len(capacity) > 1:
                            bound = self.scope.facts.interval(capacity[1])[1]
                            if bound is not None: upper = min(upper, bound)
                        tokens = self.scope.moe_tokens.get(route)
                        if tokens is not None:
                            bound = self.scope.facts.interval(tokens)[1]
                            if bound is not None: upper = min(upper, bound)
                    elif v.id == producer.outputs[2].id:
                        bound = self.scope.moe_expert_bounds.get(route)
                        if bound is not None: upper = bound - 1
                self.scope.symbols[v.id] = Symbol(v.id, v.id, ScalarType.INDEX, Stage.CONTROL, lower, upper)
                self.scope.facts.bounds[v.id] = (lower, upper)
            if v.type.kind in (ValueKind.FLOW,ValueKind.DRAM_READ,ValueKind.RING_POP): self.scope.flow_epochs[v.id]=self.scope.epoch
            if v.type.kind in (ValueKind.ACT_POP,ValueKind.RHS_POP,ValueKind.RING_POP): self.scope.bindings.setdefault(v.id,const(0))

    def finish_region(self, rid):
        r=self.resources[rid]; state=self.scope.regions[rid]
        if state.transferred:
            return
        self.loc=r.loc
        if state.shape is None: self.error("UNRESOLVED_SHAPE",f"{r.name}: region shape is unresolved")
        if r.space in (Space.TOPK, Space.WKV):
            self.require(state.appended == r.append, "APPEND_COUNT", "complete stream input before resource exit")
            self.require(state.issued == 1, "STREAM_OUTPUT", "consume stream output exactly once")
        if r.space == Space.RING_QUEUE:
            self.require(state.appended == r.shape[1] * r.shape[2], "RING_QUEUE_UNFILLED", "send every head column before queue exit")
            self.require(state.issued == r.shape[0] * r.shape[1] * r.shape[2], "RING_QUEUE_REMAINDER", "receive every token/head entry exactly once")
        if r.space==Space.ACT:
            if not state.filled and not state.row_append: self.error("ACT_UNFILLED",f"{r.name}: ActBuf was never filled")
            if r.append is not None: self.require(state.appended==(r.append * r.shape[0] if state.row_append else r.append),"APPEND_COUNT",f"{r.name}: appended element count must equal declared append")
            if r.uses is not None:
                self.require(state.issued == r.uses, "ACT_USE_COUNT", f"{r.name}: issued logical uses must equal declared use")
            else:
                self.require(state.issued >= 1, "ACT_USE_COUNT", f"{r.name}: no reader for this activation")

    def finish_workload(self, work):
        self.loc = self.locations.get(work.setup, self.loc)
        self.require(work.published == work.tokens, "MOE_PUBLICATION_COUNT", "publish exactly the declared tokens before workload exit or reuse")
        if work.batches is not None:
            self.require(work.reads == work.batches, "MOE_BATCH_COUNT", "consume exactly the sealed workload's batch count")
        elif self.scope.facts.prove(work.tokens == 1) is True:
            # One token chooses k distinct experts, so every entry has count=1
            # and there are exactly k entries without a separate count read.
            self.require(work.reads == work.top_k, "MOE_BATCH_COUNT", "single-token decode must consume exactly top-k entries")
        else:
            self.error("MOE_UNSEALED", "multi-token workloads require read_batch_count and complete entry consumption before exit or reuse")

    @staticmethod
    def same_effects(actual, expected):
        if len(actual) != len(expected):
            return False
        for left, right in zip(actual, expected):
            if left.kind != right.kind or left.resource.resource != right.resource.resource:
                return False
            if len(left.resource.indices) != len(right.resource.indices):
                return False
            if any(not same_expr(a, b) for a, b in zip(left.resource.indices, right.resource.indices)):
                return False
            if left.version != right.version:
                return False
            if (left.group is None) != (right.group is None): return False
            if left.group is not None and not same_expr(left.group, right.group): return False
        return True

    def finish_pop(self, id):
        self.loc=self.locations.get(id)
        consumer = {ValueKind.RING_POP: "VPU receive fragment",
                    ValueKind.ACT_POP: "GEMM, ST or VR reader"}.get(self.scope.values[id].type.kind, "GEMM")
        self.require(self.scope.bindings[id]==1,"POP_BINDING",f"{id}: a pop must bind exactly one {consumer} on this path")

    def walk(self, block, environments):
        for node in block.statements:
            following=[]
            for env in environments:
                self.scope=env; self.loc=node.loc
                if isinstance(node,Operation): self.op(node); following.append(env)
                elif isinstance(node,If):
                    if node.scope is not None:
                        if env.field_cascade is None or node.scope != env.context:
                            self.error('CONTROL_BRANCH_SCOPE', 'local condition must name its enclosing cascade')
                    elif any(env.symbols[s].stage == Stage.LANE
                             for s in free_symbols(node.condition) if s in env.symbols):
                        self.error('CONTROL_LANE_PREDICATE', 'local conditions must bind through cascade.cond')
                    if not self.expression(node.condition,ScalarType.BOOL): following.append(env); continue
                    known=env.facts.prove(node.condition)
                    for positive,body in ((True,node.then_body),(False,node.else_body)):
                        if known is not None and known!=positive: continue
                        child=env.fork(); child.path+= (f"{node.id}:{'then' if positive else 'else'}",)
                        child.guards += (node.condition if positive else logical_not(node.condition),)
                        child.facts.assume(node.condition if positive else logical_not(node.condition))
                        children = self.walk(body,[child])
                        seen = set()
                        for merge in node.versions:
                            if merge.resource in seen:
                                self.error("VERSION_MERGE", "duplicate region merge")
                            seen.add(merge.resource)
                            expected = merge.then_version if positive else merge.else_version
                            for output in children:
                                self.scope = output
                                state = output.regions.get(merge.resource)
                                if state is None or state.version != expected:
                                    self.error("VERSION_MERGE", "branch content does not match merge input")
                                else:
                                    merged = VersionRef(merge.resource, node.id)
                                    output.version_aliases[merged] = expected
                                    state.version = merged
                        for output in children:
                            self.scope = output
                            for join in node.results:
                                source_id = join.then_value if positive else join.else_value
                                source = output.values.get(source_id)
                                if source is None:
                                    self.error("BRANCH_RESULT", "branch output source is undefined on this path")
                                    continue
                                self.flow(source)
                                self.match_type(join.value.type, source.type, "branch output")
                                if join.value.context != env.context:
                                    self.error("FLOW_CONTEXT", "branch output has the wrong arrival context")
                                output.values[join.value.id] = join.value
                                output.branch_sources[join.value.id] = source_id
                                output.flow_epochs[join.value.id] = output.epoch
                        following.extend(children)
                elif isinstance(node,Yield):
                    if not self.loop_stack or node.loop != self.loop_stack[-1]:
                        self.error("LOOP_YIELD", "yield must target the enclosing loop")
                    value = env.values.get(node.value)
                    if value is None:
                        self.error("LOOP_YIELD", "yield source is undefined on this path")
                    else:
                        self.flow(value)
                        env.yields.setdefault(node.loop, []).append(node.value)
                    following.append(env)
                elif isinstance(node,For): following.extend(self.loop(node,env))
                elif isinstance(node,RingFieldCascade): following.extend(check_cascade(self,node,env))
                elif isinstance(node,OnArrival): following.extend(self.arrival(node,env))
            environments=following
            if len(environments)>64:
                self.error("UNSUPPORTED_PATH_COUNT","phase-one checker supports at most 64 scalar paths per block")
                return environments[:64]
        return environments

    def arrival(self, node, env):
        if env.context is not None:
            self.error("UNSUPPORTED_NESTED_ARRIVAL","nested arrival fragments are unsupported"); return [env]
        source=env.values.get(node.source)
        if source is None:
            self.error("VALUE_SCOPE",f"{node.source}: undefined arrival source"); return [env]
        check_selection_use(self, source)
        if source.type.kind not in (ValueKind.FLOW,ValueKind.DRAM_READ,ValueKind.RING_POP):
            self.error("NO_ARRIVAL","holds/control values cannot trigger VPU")
        if source.type.kind == ValueKind.RING_POP:
            producer = self.producers.get(source.id)
            if not isinstance(producer, Operation) or producer.kind not in ("ring.pop", "ring.queue_pop"):
                self.error("RING_MATCH", "ring arrival must come from a registered receive")
            env.bindings[source.id] = env.bindings.get(source.id, const(0)) + 1
        if source.type.kind==ValueKind.DRAM_READ:
            producer=self.producers.get(source.id)
            if not isinstance(producer,Operation) or producer.kind not in ("dram.read_token", "dram.read_token_at", "dram.read_embedding", "dram.read_lookup", "dram.read_lookup_entries", "dram.read_state"):
                self.error("NO_ARRIVAL","only token/embedding/state DMA is a supported direct DRAM arrival")
        # A token DMA may wait while control-side setup is queued, but it may
        # not survive another token arrival or be used twice.
        if (source.id in env.arrivals or
                env.flow_epochs.get(source.id) != env.epoch):
            self.error("FLOW_LIFETIME","source flow cannot be replayed after another arrival or earlier fragment")
        env.arrivals.add(source.id)
        t=(ValueType(ValueKind.CASCADE_STATE,source.type.dtype,source.type.shape,Distribution.prefix(node.active))
           if isinstance(node, RingStreamCascade) else
           ValueType(ValueKind.FLOW,source.type.dtype,source.type.shape,source.type.distribution))
        self.match_type(node.parameter.type,t,"arrival parameter")
        if node.parameter.version is not None or node.parameter.context!=node.id:
            self.error("FLOW_CONTEXT","invalid arrival parameter metadata")
        if isinstance(node, RingStreamCascade):
            enter_stream_cascade(self, node, env)
        env.context=node.id; env.values[node.parameter.id]=node.parameter
        env.context_distribution = t.distribution
        env.flow_epochs[node.parameter.id]=env.epoch
        children=self.walk(node.body,[env])
        for child in children:
            if isinstance(node, RingStreamCascade):
                self.scope = child
                leave_stream_cascade(self, node, child)
            child.context=None
            child.context_distribution=None
            # Values remain addressable for diagnostics/explicit sinks. Arithmetic
            # in a different fragment must receive a fresh arrival parameter.
        return children

    def loop(self, node, env):
        if env.context is not None:
            self.error("UNSUPPORTED_VPU_LOOP","phase-one For is a control loop, not an operator micro-loop"); return [env]
        valid=all([self.expression(x,ScalarType.INDEX) for x in (node.begin,node.end,node.step)])
        if not valid: return [env]
        self.require(node.step>0,"LOOP_STEP","loop step must be positive")
        if env.facts.prove(node.step>0) is not True:
            self.error("UNSUPPORTED_LOOP_STEP","phase one needs a provably positive loop step"); return [env]
        delta=node.end-node.begin
        count=ceil_div(delta if env.facts.prove(delta>=0) is True else maximum(delta,0),node.step)
        # These are loop-entry facts shared by every region/effect summary.
        # Re-proving them per region multiplies structural proof work by all
        # declarations accumulated from preceding layers.
        at_most_one = env.facts.prove(count <= 1) is True
        nonempty = env.facts.prove(count > 0) is True
        if not validate_region_carries(self, node, env, count):
            return [env]
        merges = {}
        for merge in node.versions:
            state = env.regions.get(merge.resource)
            resource = self.resources.get(merge.resource)
            if merge.resource in merges:
                self.error("LOOP_VERSION", "duplicate loop content recurrence")
            merges[merge.resource] = merge
            if (state is None or resource is None or resource.space not in (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META, Space.WKV, Space.TOPK, Space.SPARSE, Space.RING_QUEUE)
                    or state.version != merge.entry_version):
                self.error("LOOP_VERSION", "loop entry version must name the current outer region content")
            for version in (merge.entry_version, merge.backedge_version):
                if version is not None and version.resource != merge.resource:
                    self.error("LOOP_VERSION", "loop recurrence references another region")
        if node.result is not None:
            self.require(count>0, "LOOP_RESULT_EMPTY", "a loop exporting a flow must execute at least once")
        elif node.parameter is not None:
            self.require(count>0, "LOOP_PHASE_NONEMPTY", "a carry-only loop must execute its terminal sink")
        child=env.fork(); child.path+=(f"{node.id}:iteration",)
        initialize_region_parameters(self, node, env, child)
        for rid, merge in merges.items():
            if rid in child.regions:
                header = VersionRef(rid, merge.header)
                child.regions[rid].version = header
                # A hoisted hold remains current only when no second
                # iteration can observe the preceding body's overwrite.
                if at_most_one:
                    child.version_aliases[header] = merge.entry_version
        self.scope=child
        if (node.initial is None) != (node.parameter is None):
            self.error("LOOP_CARRY", "loop initial source and parameter must be declared together")
        if node.parameter is not None:
            source = env.values.get(node.initial)
            if source is None:
                self.error("VALUE_SCOPE", "loop initial source is undefined")
            else:
                check_selection_use(self, source)
                if source.type.kind not in (ValueKind.FLOW, ValueKind.DRAM_READ):
                    self.error("LOOP_CARRY", "loop input requires an arriving data flow")
                if source.type.kind == ValueKind.DRAM_READ:
                    producer = self.producers.get(source.id)
                    if not isinstance(producer, Operation) or producer.kind not in ("dram.read_token", "dram.read_embedding", "dram.read_lookup", "dram.read_lookup_entries"):
                        self.error("LOOP_CARRY", "only token/embedding DMA may initialize a flow loop")
                if env.flow_epochs.get(source.id) != env.epoch or source.id in env.arrivals:
                    self.error("FLOW_LIFETIME", "loop initial flow is no longer live")
                self.match_type(node.parameter.type,
                                ValueType(ValueKind.FLOW, source.type.dtype, source.type.shape,
                                          source.type.distribution), "loop input")
                env.arrivals.add(source.id)
            if node.parameter.context is not None or node.parameter.version is not None:
                self.error("LOOP_CARRY", "loop input is a wire, not storage or a VPU-local value")
            if node.result is not None:
                self.match_type(node.result.type, node.parameter.type, "loop recurrence")
            child.values[node.parameter.id] = node.parameter
            child.flow_epochs[node.parameter.id] = child.epoch
        if node.variable.type!=ScalarType.INDEX or node.variable.stage!=Stage.CONTROL:
            self.error("LOOP_VARIABLE","loop variable must be a control index")
        if node.variable.lower is not None or node.variable.upper is not None or node.variable.lane_extent is not None:
            self.error("LOOP_VARIABLE", "loop bounds come from For, not extra symbol assumptions")
        self.symbol(node.variable)
        child.facts.assume(node.variable.expr>=node.begin)
        child.facts.assume(node.variable.expr<node.end)
        lower=env.facts.interval(node.begin)[0]; upper=env.facts.interval(node.end)[1]
        if (lower is None or lower < 0) and env.facts.prove(node.begin >= 0) is True:
            lower = 0
        child.facts.bounds[node.variable.id]=(lower,upper-1 if upper is not None else None)
        # A statically empty loop still gets checked structurally by collect;
        # no dynamic region or operand use is executed.
        if env.facts.prove(count==0) is True:
            for rid, merge in merges.items():
                if rid in env.regions:
                    exit_version = VersionRef(rid, node.id)
                    env.regions[rid].version = exit_version
                    env.version_aliases[exit_version] = merge.entry_version
            export_region_results(self, node, env)
            return [env]
        # This fact holds only while checking an executing iteration. The
        # outer scope must retain the possibility of zero executions.
        child.facts.assume(count > 0)
        child.facts.assume(node.end > node.begin)
        # Partition terminal and earlier iterations symbolically. This is not
        # loop unrolling: each phase still checks one structured body.
        last_condition = minimum(node.variable.expr + node.step, node.end) == node.end
        index_last = node.variable.expr == node.end - 1
        def contains_last(block):
            for item in block.statements:
                if isinstance(item, If):
                    condition = item.condition.args[0] if item.condition.op == "not" else item.condition
                    if (same_expr(condition, last_condition) or
                            (same_expr(node.step, 1) and same_expr(condition, index_last))):
                        return True
                    if contains_last(item.then_body) or contains_last(item.else_body): return True
                elif isinstance(item, OnArrival) and contains_last(item.body): return True
            return False
        split_last = contains_last(node.body) or (node.parameter is not None and node.result is None) or bool(node.region_carries)
        if split_last and not node.region_carries:
            self.require(count > 0, "LOOP_PHASE_NONEMPTY", "terminal-phase summaries require a nonempty loop")
        phases = []
        self.loop_stack.append(node.id)
        self.loop_nodes.append(node)
        for terminal in ((False, True) if split_last else (None,)):
            if terminal is False and at_most_one: continue
            phase = child.fork()
            phase.path += (f"{node.id}:terminal={terminal}",)
            phase.yields[node.id] = []
            if terminal is not None:
                phase.facts.assume(last_condition if terminal else logical_not(last_condition))
                if not terminal:
                    phase.facts.assume(minimum(node.variable.expr + node.step, node.end) < node.end)
                    phase.facts.assume(node.variable.expr + node.step < node.end)
                if same_expr(node.step, 1):
                    phase.facts.assume(index_last if terminal else logical_not(index_last))
                phase.facts.assume(count >= (1 if terminal else 2))
            phases.append((terminal, self.walk(node.body,[phase])))
        self.loop_stack.pop()
        self.loop_nodes.pop()
        children = [result for _, results in phases for result in results]
        for result in children:
            self.scope = result
            check_state_results(self)
            if traffic_key(result.ring_pending[:len(env.ring_pending)]) != traffic_key(env.ring_pending):
                self.error("UNSUPPORTED_RING_LOOP", "a loop cannot consume unmatched sends from an outer scope")
            if traffic_key(result.ring_pending) != traffic_key(children[0].ring_pending):
                self.error("UNSUPPORTED_RING_LOOP", "outstanding sends must have identical paths across iterations")
        terminal_by_path = {result.path: terminal for terminal, results in phases for result in results}
        deltas=[]
        for result in children:
            self.scope=result
            finish_region_iteration(self, node, result, terminal_by_path[result.path])
            for rid, merge in merges.items():
                state = result.regions.get(rid)
                if state is None or state.version != merge.backedge_version:
                    self.error("LOOP_VERSION", "loop backedge does not match the body exit content")
            for rid in set(result.regions)-set(env.regions): self.finish_region(rid)
            for id in set(result.bindings)-set(env.bindings): self.finish_pop(id)
            for rid, work in result.workloads.items():
                previous = env.workloads.get(rid)
                if previous is None or previous.setup != work.setup:
                    self.finish_workload(work)
            self.loc=node.loc
            def fifo_key(queue):
                return tuple((t.kind,t.dtype,tuple(key(d) for d in t.shape),t.distribution.kind,
                              key(t.distribution.extent) if t.distribution.extent is not None else None,
                              version) for t,version in queue)
            if fifo_key(result.fifo)!=fifo_key(env.fifo) or result.pending_rhs!=env.pending_rhs or result.rhs_order!=env.rhs_order:
                self.error("UNSUPPORTED_LOOP_FIFO","loop body must leave the external RHS FIFO and issued queue unchanged")
            for rid,state in env.regions.items():
                if result.regions[rid].version!=state.version:
                    r=self.resources[rid]
                    if r.space in (Space.ACT, Space.VPU, Space.VPU_STATE_REG, Space.META, Space.WKV, Space.TOPK, Space.SPARSE, Space.RING_QUEUE) and rid not in merges:
                        self.error("LOOP_VERSION", "written outer region is missing its loop content recurrence")
                    carry_act_append = r.space in (Space.ACT, Space.WKV, Space.TOPK, Space.RING_QUEUE) and r.append is not None
                    new_fills = result.regions[rid].lane_fills[len(state.lane_fills):]
                    if new_fills:
                        # A unit-step traversal fills each destination once.
                        # No amount of counted writes substitutes for proving
                        # which groups were initialized.
                        if (len(new_fills) == 1 and same_expr(node.step, 1)
                                and same_expr(new_fills[0][0], node.variable.expr)
                                and same_expr(new_fills[0][1], node.variable.expr + 1)):
                            result.regions[rid].lane_fills = [*state.lane_fills, (node.begin, node.end)]
                            result.regions[rid].filled = self.filled_prefix(result.regions[rid], r.distribution.extent)
                        else:
                            self.error("UNSUPPORTED_LANE_FILL", "directed initialization loop must visit each group in order once")
                            result.regions[rid].filled = False
                    new_rows = result.regions[rid].row_fills[len(state.row_fills):]
                    if new_rows:
                        if (len(new_rows) == 1 and same_expr(node.step, 1)
                                and same_expr(new_rows[0][0], node.variable.expr)
                                and same_expr(new_rows[0][1], node.variable.expr + 1)):
                            result.regions[rid].row_fills = [*state.row_fills, (node.begin, node.end)]
                            result.regions[rid].filled = self.filled_intervals(result.regions[rid].row_fills, r.shape[0])
                        else:
                            self.error("UNSUPPORTED_ROW_FILL", "row initialization must cover entries in order once")
                            result.regions[rid].filled = False
                    sparse_publication = r.space == Space.SPARSE and any(child.sparse_rows.get(rid) for child in children)
                    if r.space not in (Space.VPU, Space.VPU_STATE_REG) and not carry_act_append and not new_fills and not new_rows and not sparse_publication:
                        self.error("UNSUPPORTED_LOOP_STATE","loop writes require VpuBuf/VpuStateReg state, ActBuf append or proven directed fills")
                    else:
                        writes=result.regions[rid].writes-state.writes
                        self.require(writes>=0,"LOOP_STATE_WRITE","state write count must be nonnegative")
                        if carry_act_append:
                            appended=result.regions[rid].appended-state.appended
                            self.require(appended>=0,"LOOP_APPEND_WRITE","append counts cannot decrease on a loop path")
            changes={rid:result.regions[rid].issued-state.issued for rid,state in env.regions.items()}
            appends={rid:result.regions[rid].appended-state.appended for rid,state in env.regions.items()}
            writes={rid:result.regions[rid].writes-state.writes for rid,state in env.regions.items()}
            bindings={id:result.bindings[id]-n for id,n in env.bindings.items()}
            totals = []
            for effects in (changes, appends, writes, bindings):
                summed = {}
                for id, delta in effects.items():
                    total = sum_effect(delta, node.variable.expr, node.begin, node.end, node.step, count)
                    if total is None:
                        self.error("UNSUPPORTED_LOOP_EFFECT", "external effects need a uniform or clipped-tile sum")
                        total = const(0)
                    terminal = terminal_by_path[result.path]
                    if terminal is not None and total is not None:
                        last_begin = node.begin + (count - 1) * node.step
                        final = substitute(delta, {node.variable.id: last_begin})
                        if node.region_carries:
                            final = (count * final if final.op == 'const' and at_most_one
                                     else select(count > 0, final, 0))
                        total = final if terminal else total - final
                    summed[id] = total
                totals.append(summed)
            deltas.append(tuple(totals))
        if not children: return [env]
        final_children = [r for terminal, results in phases if terminal is not False for r in results]
        for terminal, results in phases:
            for result in results:
                self.scope = result
                emitted = result.yields.get(node.id, [])
                required = ((node.result is not None and terminal is not False) or
                            (node.parameter is not None and terminal is not True))
                if len(emitted) > 1 or (required and len(emitted) != 1):
                    self.error("LOOP_RESULT", "each required iteration path must yield exactly one flow")
                for value_id in emitted:
                    produced = result.values[value_id]
                    target = node.result if node.result is not None else node.parameter
                    if target is None:
                        self.error("LOOP_RESULT", "yield has no declared result or feedback parameter")
                    else:
                        self.match_type(target.type, produced.type, "loop result/feedback")
                        self.flow(produced)
        # Paths within a phase must still have identical effect summaries.
        # Across temporal phases, add their disjoint iteration-domain totals.
        combined = [dict.fromkeys(effects, const(0)) for effects in deltas[0]]
        offset = 0
        for terminal, results in phases:
            if not results: continue
            first = deltas[offset]
            for result, other in zip(results[1:], deltas[offset + 1:offset + len(results)]):
                for left, right in zip(first, other):
                    if any(not same_expr(left[r], n) and result.facts.prove(left[r] == n) is not True
                           for r, n in right.items()):
                        self.error("UNSUPPORTED_LOOP_EFFECT", "non-temporal loop branches need provably equal effect summaries")
            for total, effects in zip(combined, first):
                for rid, value in effects.items(): total[rid] = total[rid] + value
            offset += len(results)
        first = combined
        self.scope=env; self.loc=node.loc
        merge_publications(self, env, children, node)
        domain = RingDomain(node.id, node.variable, node.begin, node.end, node.step)
        env.ring_pending = [*env.ring_pending, *(m.repeat(domain)
                            for m in children[0].ring_pending[len(env.ring_pending):])]
        # Python's structured-for binding remains available after the loop.
        # This matters for a tail-aware exported flow: its prefix extent can
        # contain the final iteration variable (for example
        # ``min(m, S-last)``).  The binding is a control symbol only; it does
        # not make values from an arbitrary iteration escape the loop.
        self.symbol(node.variable)
        for rid,state in env.regions.items():
            resource=self.resources[rid]
            moved = any(result.regions[rid].transferred and not state.transferred
                        for result in children)
            if moved:
                # An outer declaration is one resource instance. A nested
                # ownership transfer cannot move it again on another trip,
                # nor leave its availability conditional on a zero-trip loop.
                self.require(count == 1, 'REGION_CARRY_REUSE',
                             'moving an outer resource requires exactly one enclosing iteration')
                env.regions[rid].transferred = True
            if (final_children and final_children[0].regions[rid].version!=state.version and
                resource.space in (Space.VPU, Space.VPU_STATE_REG, Space.ACT, Space.META, Space.WKV, Space.TOPK, Space.SPARSE, Space.RING_QUEUE)):
                env.regions[rid]=final_children[0].regions[rid].fork()
                # The copied child state describes one symbolic iteration.
                # Reset its additive counters to the outer value before the
                # closed-form loop totals are added below.
                env.regions[rid].issued=state.issued
                env.regions[rid].appended=state.appended
                env.regions[rid].writes=state.writes
                if not state.filled and env.regions[rid].filled:
                    self.require(count > 0, "LOOP_STATE_INIT", "initializing a region in a loop requires at least one iteration")
            if rid in merges:
                exit_version = VersionRef(rid, node.id)
                if at_most_one and nonempty:
                    contents = {self.content_version(result.regions[rid].version, result)
                                for result in final_children}
                    if len(contents) == 1:
                        env.version_aliases[exit_version] = contents.pop()
                env.regions[rid].version = exit_version
        for rid,n in first[0].items(): env.regions[rid].issued=env.regions[rid].issued+n
        for rid,n in first[1].items(): env.regions[rid].appended=env.regions[rid].appended+n
        for rid,n in first[2].items(): env.regions[rid].writes=env.regions[rid].writes+n
        for id,n in first[3].items(): env.bindings[id]=env.bindings[id]+n
        if any(result.epoch!=child.epoch for result in children) or children[0].epoch!=env.epoch:
            env.epoch+=1
        if final_children:
            for route, version in final_children[0].moe_entries.items():
                if env.moe_entries.get(route) != version:
                    env.moe_entries[route] = VersionRef(route, node.id)
        # Route publications and entry reads are execution counts, not Python
        # capture counts. Summarize the same structured loops as buffer uses.
        for rid, previous in tuple(env.workloads.items()):
            if any(rid not in child.workloads or child.workloads[rid].setup != previous.setup for child in children):
                # A later layer can reuse a route resource once the preceding
                # workload is drained. Each loop-local replacement must also
                # finish; it does not export an entry/score to the parent.
                self.finish_workload(previous)
                for result in children:
                    self.scope = result
                    work = result.workloads.get(rid)
                    if work is not None:
                        self.finish_workload(work)
                self.scope = env
                self.loc = node.loc
                env.workloads.pop(rid)
                env.moe_tokens.pop(rid, None)
                env.moe_counts.pop(rid, None)
                env.moe_entries.pop(rid, None)
                env.moe_expert_bounds.pop(rid, None)
                env.moe_published.discard(rid)
                continue
            if any((child.workloads[rid].batches is None) != (previous.batches is None) or
                   (previous.batches is not None and not same_expr(child.workloads[rid].batches, previous.batches))
                   for child in children):
                self.error("UNSUPPORTED_ROUTE_SCOPE", "read batch count in the scope that owns the workload, outside its publication/consumption loops")
            for attribute in ("published", "reads"):
                total = const(0)
                for terminal, results in phases:
                    phase_totals = []
                    for result in results:
                        delta = getattr(result.workloads[rid], attribute) - getattr(previous, attribute)
                        summed = sum_effect(delta, node.variable.expr, node.begin, node.end, node.step, count)
                        if summed is None:
                            self.error("UNSUPPORTED_ROUTE_SUM", "route effects need a uniform or clipped-tile sum")
                            summed = const(0)
                        if terminal is not None:
                            last_delta = substitute(delta, {node.variable.id: node.begin + (count - 1) * node.step})
                            summed = last_delta if terminal else summed - last_delta
                        phase_totals.append(summed)
                    if phase_totals:
                        if any(not same_expr(x, phase_totals[0]) for x in phase_totals):
                            self.error("UNSUPPORTED_ROUTE_SUM", "conditional paths have different route counts")
                        total = total + phase_totals[0]
                # Identical effects on both temporal phases partition the
                # original domain exactly. Avoid subtracting/adding a clipped
                # final span after min/max normalization has changed its form.
                raw = [getattr(result.workloads[rid], attribute) - getattr(previous, attribute)
                       for result in children]
                if raw and all(same_expr(x, raw[0]) for x in raw):
                    uniform = sum_effect(raw[0], node.variable.expr, node.begin, node.end, node.step, count)
                    if uniform is not None:
                        total = uniform
                setattr(previous, attribute, getattr(previous, attribute) + total)
            if env.facts.prove(previous.published > 0) is True:
                env.moe_published.add(rid)
        if node.result is not None and final_children:
            env.values[node.result.id] = node.result
            env.flow_epochs[node.result.id] = env.epoch
        export_region_results(self, node, env)
        return [env]

    def run(self):
        if not (4<=self.p.hardware.m<=32 and self.p.hardware.m%4==0): self.error("HARDWARE","m must be a multiple of 4 in [4,32]")
        if self.p.hardware.bk<=0: self.error("HARDWARE","bk must be positive")
        for name in ('route_cap', 'route_topk_max', 'vpu_pending_templates', 'ring_fifo_beats'):
            limit = getattr(self.p.hardware, name)
            if limit is not None and limit <= 0:
                self.error('HARDWARE', f'{name} must be positive')
        for r in self.p.resources: self.loc=r.loc; self.define(r.id,r.loc)
        for symbol in self.p.parameters: self.define(symbol.id,None)
        self.collect(self.p.body)
        if self.diagnostics: return self.report()
        entry_symbols = {symbol.id for symbol in self.p.parameters}
        for resource in self.p.resources:
            if resource.space in (Space.DRAM, Space.MOE, Space.RING) or resource.role == ResourceRole.FIFO:
                self.loc = resource.loc
                self.lexical_expressions(resource, entry_symbols)
        self.lexical_control(self.p.body, entry_symbols)
        if self.diagnostics: return self.report()
        env=self.scope=Environment()
        for symbol in self.p.parameters: self.symbol(symbol)
        for condition in self.p.preconditions:
            if self.expression(condition,ScalarType.BOOL):
                if env.facts.prove(condition) is False: self.error("PRECONDITION","entry precondition contradicts symbol bounds")
                env.facts.assume(condition)
        wkv=[r for r in self.p.resources if r.space==Space.WKV and r.role==ResourceRole.FIFO]
        if len(wkv)!=1: self.error("RHS_RESOURCE","program must declare exactly one shared RHS FIFO")
        rings=[r for r in self.p.resources if r.space==Space.RING]
        if len(rings)!=1: self.error("RING_RESOURCE","program must declare exactly one shared ring transport")
        for r in rings:
            if r.role != ResourceRole.FIFO or r.shape is not None:
                self.error("RING_RESOURCE", "ring transport has a FIFO role without implicit tensor storage")
        for r in self.p.resources:
            self.loc = r.loc
            if r.role == ResourceRole.HOLD:
                if (r.id not in self.hold_definitions or r.space != Space.VPU
                        or r.shape is None or r.family_bounds
                        or r.distribution.kind != DistributionKind.PER_LANE
                        or any(x is not None for x in (r.uses, r.append, r.layout, r.meta_entries, r.window))):
                    self.error("HOLD_RESOURCE", "hold requires a lane-local payload without buffer attributes")
            if r.space == Space.VPU_STATE_REG:
                # Structural invariants hold even for unused declarations.
                # Symbolic lane bounds are checked where setup executes.
                if r.shape is None or len(r.shape) != 1 or not same_expr(r.shape[0], const(1)):
                    self.error("STATE_REG_SHAPE", "VpuStateReg requires shape (1,) per lane")
                d = r.distribution
                if (d.kind != DistributionKind.PER_LANE or d.extent is None
                        or d.group is not None or d.extent.type != ScalarType.INDEX):
                    self.error("STATE_REG_LANES", "VpuStateReg requires an explicit lane prefix")
                elif not free_symbols(d.extent):
                    self.distribution(d)
                if (r.role != ResourceRole.REGION or r.family_bounds
                        or any(x is not None for x in (r.uses, r.append, r.layout, r.meta_entries))):
                    self.error("STATE_REG_ATTRIBUTES", "scalar slots have no use, append, table or family dimensions")
            if r.space == Space.RING_QUEUE:
                if (r.shape is None or len(r.shape) != 4 or r.role != ResourceRole.REGION
                        or r.append is None or r.uses is not None or r.layout is not None
                        or r.distribution.kind != DistributionKind.SHARED):
                    self.error("RING_QUEUE_RESOURCE", "ring queue requires explicit (tokens, groups, heads, dim) storage")
            if r.space in (Space.TOPK, Space.SPARSE) or (r.space == Space.WKV and r.role == ResourceRole.REGION):
                if r.shape is None or r.append is None or r.role != ResourceRole.REGION:
                    self.error("RESOURCE_ATTRIBUTES", "stream resources require a region shape and input/domain count")
                elif len(r.shape) not in ((2,) if r.space == Space.WKV else (1, 2) if r.space == Space.SPARSE else (1,)):
                    self.error("SHAPE", "selection requires a vector and RHS assembly requires a matrix")
            if r.window is not None:
                if r.space != Space.DRAM or r.role not in (ResourceRole.CACHE, ResourceRole.WINDOW) or r.shape is None or len(r.shape) != 2:
                    self.error("CACHE_WINDOW", "window retention belongs to a rank-two DRAM cache/conv state")
                if self.expression(r.window, ScalarType.INDEX):
                    self.require(r.window > 0, "CACHE_WINDOW", "sliding window must be positive")
            if r.role == ResourceRole.WINDOW:
                if r.space != Space.DRAM or r.window is None or r.shape is None or len(r.shape) != 2:
                    self.error("STATE_RESOURCE", "conv history requires DRAM [max_tokens,channels] with a window")
            if r.role == ResourceRole.STATE:
                if r.shape is None or not r.shape or r.space != Space.DRAM:
                    self.error("STATE_RESOURCE", "persistent history requires a shaped DRAM state resource")
                else:
                    self.shape(r.shape)
                    for dim in r.shape:
                        self.require(dim > 0, "STATE_SHAPE", "persistent history dimensions must be positive")
                if r.dtype != DType.F32:
                    self.error("STATE_DTYPE", "initial recurrent state implementation uses explicit F32")
                if r.uses is not None or r.append is not None or r.layout is not None:
                    self.error("STATE_RESOURCE", "persistent state has no ActBuf counts or MetaLayout")
            if r.space in (Space.DRAM,Space.WKV,Space.MOE,Space.RING):
                self.loc=r.loc; self.distribution(r.distribution)
                if r.distribution.kind!=DistributionKind.SHARED: self.error("RESOURCE_DISTRIBUTION","DRAM and Wkv resources are global")
                if r.space in (Space.DRAM, Space.MOE):
                    if r.shape is None: self.error("SHAPE","DRAM resource must declare a shape")
                    else: self.shape(r.shape)
                if r.space == Space.MOE:
                    if r.shape is None or len(r.shape) != 2:
                        self.error("MOE_RESOURCE_SHAPE", "route resources declare (token_capacity, entry_capacity)")
                    if r.dtype != DType.U32:
                        self.error("MOE_RESOURCE_DTYPE", "route metadata uses U32 indices and counts")
                if r.role in (ResourceRole.TOKEN_IDS, ResourceRole.LOOKUP_IDS):
                    if r.space != Space.DRAM or r.shape is None or len(r.shape) != 1:
                        self.error("SHAPE", "lookup IDs need a one-dimensional DRAM resource")
                    if r.dtype != DType.U32:
                        self.error("DTYPE", "lookup IDs must be U32")
                if r.uses is not None or r.layout is not None: self.error("RESOURCE_ATTRIBUTES","global resource has invalid region attributes")
        if self.diagnostics: return self.report()
        environments=self.walk(self.p.body,[env])
        for result in environments:
            self.scope=result
            check_state_results(self)
            for rid in result.regions: self.finish_region(rid)
            for id in result.bindings: self.finish_pop(id)
            for work in result.workloads.values(): self.finish_workload(work)
            if result.fifo or result.pending_rhs or result.rhs_order: self.error("FIFO_REMAINDER","unconsumed RHS entries remain at program exit")
            if result.ring_pending: self.error("RING_REMAINDER", "unmatched ring sends remain at program exit")
        return self.report()

    def report(self):
        return VerificationReport(tuple(self.diagnostics),tuple(self.obligations),self.p.preconditions,
                                  incomplete=self.p.incomplete)


def verify_semantics(program: SemanticProgram) -> VerificationReport:
    try: validate_structure(program)
    except (DecodeError,RecursionError) as exc:
        return VerificationReport((Diagnostic("IR_STRUCTURE",str(exc)),))
    try:
        validate_calls(program)
    except (DecodeError, RecursionError) as exc:
        return VerificationReport((Diagnostic("CALL_INTERFACE", str(exc)),))
    return Checker(expand_program(program, validate=False)).run()
