"""Frozen semantic records, usable independently of ProgramBuilder."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import StrEnum
from ..quantization import DynamicInt, FloatFormat
from .expr import Expr, ScalarType, Symbol, const, key
from .types import DType, Distribution, MetaLayout, ResourceRole, Space, ValueType


@dataclass(frozen=True, slots=True)
class SourceSpan:
    file: str
    line: int = 1
    column: int = 0
    call_path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Hardware:
    m: int = 8
    bk: int = 64
    route_cap: int = 4096
    route_topk_max: int = 8
    vpu_pending_templates: int | None = None
    ring_fifo_beats: int | None = None


@dataclass(frozen=True, slots=True)
class ResourceDecl:
    id: str
    name: str
    space: Space
    dtype: DType
    shape: tuple[Expr, ...] | None
    distribution: Distribution
    role: ResourceRole = ResourceRole.REGION
    uses: Expr | None = None
    layout: MetaLayout | None = None
    family_bounds: tuple[int, ...] = ()
    loc: SourceSpan | None = None
    append: Expr | None = None
    window: Expr | None = None
    meta_entries: Expr | None = None


@dataclass(frozen=True, slots=True)
class ResourceAddress:
    """A declared resource leaf plus its control-side array indices."""

    resource: str
    indices: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class VersionRef:
    resource: str
    writer: str


@dataclass(frozen=True, slots=True)
class Value:
    id: str
    type: ValueType
    producer: str
    version: VersionRef | None = None
    context: str | None = None

    @property
    def expr(self) -> Expr:
        """Control values can be used as later resource indices/counts."""
        if self.type.kind.value != "control":
            raise TypeError(f"{self.id} is not a control value")
        return Expr("symbol", ScalarType.INDEX, symbol=self.id)


class EffectKind(StrEnum):
    DECLARE = "declare"
    WRITE = "write"
    ISSUE = "issue"
    READ = "read"
    CONSUME = "consume"
    ENQUEUE = "enqueue"
    DEQUEUE = "dequeue"


@dataclass(frozen=True, slots=True)
class Effect:
    kind: EffectKind
    resource: ResourceAddress
    version: VersionRef | None = None
    group: Expr | None = None


@dataclass(frozen=True, slots=True)
class EmptyAttrs: pass


@dataclass(frozen=True, slots=True)
class ResourceAttrs:
    resource: ResourceAddress


@dataclass(frozen=True, slots=True)
class StateReadAttrs:
    resource: ResourceAddress
    position: Expr | None = None
    reset: Expr = field(default_factory=lambda: const(False))


@dataclass(frozen=True, slots=True)
class GroupWriteAttrs:
    resource: ResourceAddress
    group: Expr


@dataclass(frozen=True, slots=True)
class CascadeForwardAttrs:
    cascade: str


@dataclass(frozen=True, slots=True)
class RingAttrs:
    """Directed transfer on the fixed g -> (g+1)%m ring, never a crossbar."""
    to: Expr


@dataclass(frozen=True, slots=True)
class RingSendAttrs:
    resource: ResourceAddress
    to: Expr
    when: Expr = field(default_factory=lambda: const(True))


@dataclass(frozen=True, slots=True)
class RingLink:
    """A send and its intervening loop domains, outermost first."""
    send: str
    loops: tuple[str, ...] = ()
    begin: Expr | None = None
    end: Expr | None = None


@dataclass(frozen=True, slots=True)
class RingReceiveAttrs:
    resource: ResourceAddress
    lane: Expr
    sends: tuple[RingLink, ...]


@dataclass(frozen=True, slots=True)
class RingQueueSetupAttrs:
    resource: ResourceAddress
    transport: ResourceAddress


@dataclass(frozen=True, slots=True)
class RingQueuePushAttrs:
    resource: ResourceAddress
    transport: ResourceAddress
    head: Expr
    to: Expr


@dataclass(frozen=True, slots=True)
class RingQueuePopAttrs:
    resource: ResourceAddress
    group: Expr
    token: Expr
    begin: Expr
    end: Expr


@dataclass(frozen=True, slots=True)
class MetaReadAttrs:
    resource: ResourceAddress
    group: Expr | None = None


@dataclass(frozen=True, slots=True)
class MetaEntriesAttrs:
    """A contiguous span in the innermost leaf array, starting at resource."""
    resource: ResourceAddress
    end: Expr

    @property
    def count(self) -> Expr:
        return self.end - self.resource.indices[-1]


@dataclass(frozen=True, slots=True)
class RangeAttrs:
    resource: ResourceAddress
    begin: Expr
    end: Expr
    group: Expr | None = None


@dataclass(frozen=True, slots=True)
class LookupAttrs:
    resource: ResourceAddress
    index: Expr  # Runtime control scalar; independent of sequence position.


@dataclass(frozen=True, slots=True)
class EmbeddingAttrs:
    resource: ResourceAddress  # Parameter table [vocab_size, dim].
    token_ids: ResourceAddress  # U32 input sequence [capacity].
    begin: Expr
    end: Expr


@dataclass(frozen=True, slots=True)
class ControlRangeAttrs:
    begin: Expr
    end: Expr


@dataclass(frozen=True, slots=True)
class IndexedRangeAttrs:
    resource: ResourceAddress
    index: Expr
    group: Expr | None = None


@dataclass(frozen=True, slots=True)
class RmsNormAttrs:
    eps: Expr




@dataclass(frozen=True, slots=True)
class RopeAttrs:
    rotary_dim: Expr


@dataclass(frozen=True, slots=True)
class ScaleAttrs:
    scale: Expr


@dataclass(frozen=True, slots=True)
class QuantAttrs:
    """The operation states the rounding rule, independent of its readers."""
    spec: DynamicInt | FloatFormat


@dataclass(frozen=True, slots=True)
class TopKAttrs:
    k: Expr


@dataclass(frozen=True, slots=True)
class SwigluOaiAttrs:
    alpha: Expr
    limit: Expr


@dataclass(frozen=True, slots=True)
class SoftcapAttrs:
    cap: Expr


@dataclass(frozen=True, slots=True)
class FlashSeedAttrs:
    value_dim: Expr


@dataclass(frozen=True, slots=True)
class CausalSoftmaxAttrs:
    """Per-lane causal mask for a score block.

    ``q_begin:q_end`` identifies token positions; with shared_query all head
    lanes use the single position q_begin, otherwise lane g uses q_begin+g.
    RHS row r has mask position r*key_stride+key_offset, independently of its
    storage address and any RoPE position used to construct the cached row.
    The mask is control configuration, never a materialized tensor.
    """

    q_begin: Expr
    q_end: Expr
    key_begin: Expr
    key_end: Expr
    shared_query: bool = False
    window: Expr | None = None  # online_softmax: visible iff q-window < key <= q
    key_stride: Expr = field(default_factory=lambda: const(1))
    key_offset: Expr = field(default_factory=lambda: const(0))  # key position = row * stride + offset


@dataclass(frozen=True, slots=True)
class FillAttrs:
    value: Expr
    dim: Expr


@dataclass(frozen=True, slots=True)
class MoeSetupAttrs:
    resource: ResourceAddress
    tokens: Expr
    top_k: Expr
    expert_count: Expr | None = None


@dataclass(frozen=True, slots=True)
class MoeReadAttrs:
    resource: ResourceAddress
    setup: str


@dataclass(frozen=True, slots=True)
class MoePublishAttrs:
    resource: ResourceAddress
    setup: str


@dataclass(frozen=True, slots=True)
class MoeScoreAttrs:
    resource: ResourceAddress
    count: Expr
    setup: str


@dataclass(frozen=True, slots=True)
class RowAttrs:
    resource: ResourceAddress
    index: Expr


@dataclass(frozen=True, slots=True)
class FieldForwardAttrs:
    cascade: str
    valid: tuple[Expr, ...]
    slots: tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class MetaSelectAttrs:
    resource: ResourceAddress
    select: Expr


@dataclass(frozen=True, slots=True)
class MetaShiftAttrs:
    resource: ResourceAddress
    phase: Expr
    lane: Expr


@dataclass(frozen=True, slots=True)
class SplitAttrs:
    sizes: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class ClampAttrs:
    lower: Expr | None = None
    upper: Expr | None = None


@dataclass(frozen=True, slots=True)
class MluAttrs:
    reset: Expr




@dataclass(frozen=True, slots=True)
class TopKStreamAttrs:
    resource: ResourceAddress
    count: Expr
    k: Expr
    valid_count: Expr | None = None


@dataclass(frozen=True, slots=True)
class StreamPushAttrs:
    resource: ResourceAddress
    offset: Expr


@dataclass(frozen=True, slots=True)
class SparseIndexAttrs:
    resource: ResourceAddress
    index: Expr
    token: Expr | None = None


@dataclass(frozen=True, slots=True)
class SparsePublishAttrs:
    resource: ResourceAddress
    token: Expr | None = None


@dataclass(frozen=True, slots=True)
class SignedSqrtAttrs:
    min_abs: Expr


Attrs = (QuantAttrs | SignedSqrtAttrs | SparsePublishAttrs | MetaSelectAttrs | RingQueueSetupAttrs | RingQueuePushAttrs | RingQueuePopAttrs | RowAttrs | FieldForwardAttrs | MetaShiftAttrs | SplitAttrs | ClampAttrs | MluAttrs | TopKStreamAttrs | StreamPushAttrs | SparseIndexAttrs | CascadeForwardAttrs | RopeAttrs | EmptyAttrs | ResourceAttrs | StateReadAttrs | RangeAttrs | LookupAttrs | EmbeddingAttrs | RmsNormAttrs | ScaleAttrs |
         ControlRangeAttrs | IndexedRangeAttrs | TopKAttrs |
         CausalSoftmaxAttrs | FillAttrs | MoeSetupAttrs |
         MoeReadAttrs | MoePublishAttrs | MoeScoreAttrs | GroupWriteAttrs | RingAttrs |
         RingSendAttrs | RingReceiveAttrs | MetaReadAttrs | MetaEntriesAttrs |
         SwigluOaiAttrs | SoftcapAttrs | FlashSeedAttrs)


@dataclass(frozen=True, slots=True)
class Operation:
    id: str
    kind: str
    inputs: tuple[str, ...]
    outputs: tuple[Value, ...]
    attrs: Attrs = EmptyAttrs()
    effects: tuple[Effect, ...] = ()
    loc: SourceSpan | None = None


@dataclass(frozen=True, slots=True)
class Block:
    statements: tuple[Operation | For | If | RingFieldCascade | RingStreamCascade | OnArrival | Yield | Call, ...] = ()


@dataclass(frozen=True, slots=True)
class FunctionParameter:
    name: str
    kind: str
    annotation: str = ""


@dataclass(frozen=True, slots=True)
class FunctionDecl:
    """Source identity shared by all typed call instances of a helper.

    Bodies remain instantiated at Call sites until a later outlining pass.
    This declaration is not a target ABI or a claim of body equivalence.
    """
    id: str
    module: str
    qualname: str
    parameters: tuple[FunctionParameter, ...]
    loc: SourceSpan
    source_digest: str
    return_annotation: str = ""


@dataclass(frozen=True, slots=True)
class CallArg:
    """Immutable snapshot of a bound argument/result, never a Python object.

    Composite records retain named fields; resource_array stores one template
    and its extent rather than enumerating entries. Value snapshots refer to
    the existing producer, not to a copy of the hardware data.
    """
    kind: str
    type_name: str = ""
    expr: Expr | None = None
    value: Value | None = None
    resource: ResourceAddress | None = None
    items: tuple[CallBinding, ...] = ()
    literal: str | None = None


@dataclass(frozen=True, slots=True)
class CallBinding:
    name: str
    argument: CallArg


@dataclass(frozen=True, slots=True)
class Call:
    """Typed helper invocation with its authoritative instantiated body.

    No new arrival, execution barrier, data transfer or resource lifetime is
    introduced. Expansion simply splices the body into the caller's block.
    Arguments are capture bindings, not a rebindable generic function ABI.
    """
    id: str
    function: str
    arguments: tuple[CallBinding, ...]
    result: CallArg
    body: Block
    loc: SourceSpan | None = None
    context: str | None = None
    captures: tuple[CallBinding, ...] = ()


@dataclass(frozen=True, slots=True)
class RegionCarry:
    """Ownership transfer of a pending saved operand across a temporal loop.

    Parameter aliases initial contents on the first trip and backedge contents
    subsequently. Result aliases initial on zero trips, otherwise final backedge.
    Transfers do not copy payloads or turn issue order into completion order.
    """
    initial: str
    parameter: str
    backedge: str
    result: str
    initial_version: VersionRef | None
    backedge_version: VersionRef | None


@dataclass(frozen=True, slots=True)
class For:
    """A structured time loop with optional flow feedback and final output.

    A parameter without a result denotes feedback only: nonterminal paths
    yield the next input, while the terminal path may end at a storage sink.
    """
    id: str
    variable: Symbol
    begin: Expr
    end: Expr
    step: Expr
    body: Block
    loc: SourceSpan | None = None
    result: Value | None = None
    initial: str | None = None
    parameter: Value | None = None
    versions: tuple[LoopVersionMerge, ...] = ()
    region_carries: tuple[RegionCarry, ...] = ()


@dataclass(frozen=True, slots=True)
class LoopVersionMerge:
    """Content recurrence, distinct from an optional loop-carried flow.

    ``header`` selects entry on iteration zero and backedge thereafter.
    The owning For ID denotes the exit: entry for an empty loop, otherwise
    the final backedge. Neither identity denotes a physical buffer copy.
    """
    resource: str
    header: str
    entry_version: VersionRef | None
    backedge_version: VersionRef | None


@dataclass(frozen=True, slots=True)
class VersionMerge:
    resource: str
    then_version: VersionRef | None
    else_version: VersionRef | None


@dataclass(frozen=True, slots=True)
class BranchResult:
    value: Value
    then_value: str
    else_value: str


@dataclass(frozen=True, slots=True)
class If:
    id: str
    condition: Expr
    then_body: Block
    else_body: Block = Block()
    loc: SourceSpan | None = None
    versions: tuple[VersionMerge, ...] = ()
    results: tuple[BranchResult, ...] = ()
    scope: str | None = None  # Local control bindings belong to this arrival.


@dataclass(frozen=True, slots=True)
class Yield:
    """A path-local loop output binding, not a hardware operation."""
    id: str
    loop: str
    value: str
    loc: SourceSpan | None = None


@dataclass(frozen=True, slots=True)
class OnArrival:
    id: str
    source: str
    parameter: Value
    body: Block
    loc: SourceSpan | None = None


@dataclass(frozen=True, slots=True)
class ControlBinding:
    source: str  # The control.positions producer, before the arrival.
    element: Expr  # Pure expression over sequence_item.
    parameter: Symbol  # This group's scoped scalar binding.


@dataclass(frozen=True, slots=True)
class RingFieldCascade(OnArrival):
    """One SIMT template; separate M/L/U fields follow the token dependency."""
    banks: tuple[ResourceAddress, ...] = ()
    versions: tuple[VersionRef | None, ...] = ()
    states: tuple[Value, ...] = ()
    group: Symbol | None = None
    active: Expr | None = None
    cond: tuple[ControlBinding, ...] = ()
    keep: Expr | None = None
    results: tuple[Value, ...] = ()
    effects: tuple[Effect, ...] = ()
    field_groups: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class RingStreamCascade(OnArrival):
    # The source DMA feeds group 0; each following group receives its
    # predecessor's updated rows. No persistent on-chip matrix is declared.
    active: Expr | None = None
    result: Value | None = None
    effects: tuple[Effect, ...] = ()

    @property
    def state_parameter(self) -> Value:
        return self.parameter


@dataclass(frozen=True, slots=True)
class SemanticProgram:
    name: str
    hardware: Hardware
    parameters: tuple[Symbol, ...]
    resources: tuple[ResourceDecl, ...]
    body: Block
    preconditions: tuple[Expr, ...] = ()
    incomplete: tuple[str, ...] = ()
    functions: tuple[FunctionDecl, ...] = ()


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    loc: SourceSpan | None = None
    related: tuple[SourceSpan, ...] = ()
    path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Obligation:
    code: str
    condition: Expr
    message: str
    loc: SourceSpan | None = None
    path: tuple[str, ...] = ()


COVERAGE = (
    "structural_ids_and_scopes", "pure_expression_types_and_bounds",
    "helper_function_identities_typed_bindings_and_explicit_expansion",
    "logical_shapes_and_lane_distribution", "registered_ports_and_effects",
    "act_use_and_linear_pop_bindings", "balanced_rhs_fifo",
    "scalar_control_paths", "uniform_count_loop_summaries",
    "local_buffer_versions", "single_arrival_flow_fragments",
    "cache_and_rope_row_ports", "broadcast_and_one_to_one_meta",
    "basic_vpu_unary_flow_ops", "vpu_topk_ports", "moe_route_mailbox_effects",
    "act_append_regions", "vpubuf_loop_state", "vpu_scalar_state_registers",
    "ring_send_receive_domains_and_linear_bindings", "prefix_lane_initialization",
    "directed_meta_initialization", "whole_table_metadata_selection_and_reuse",
    "ordered_gather_bundle_append", "clipped_tile_effect_sums",
    "terminal_iteration_effect_sums", "path_local_loop_yields",
    "carry_only_terminal_sinks", "typed_actbuf_and_scalar_region_carries",
    "zero_trip_region_ownership_and_clipped_tail_shapes", "bounded_scalar_predicate_proofs",
    "conditional_content_version_merges", "branch_flow_result_joins", "moe_score_entry_versions",
    "moe_publication_and_batch_count_summaries", "directed_indexed_token_dma",
    "embedding_parameter_lookup_ports_and_ranges",
    "loop_content_entry_backedge_exit_versions", "moe_setup_handle_identity",
    "prefix_state_cascade_schema_ports_and_terminal_effects",
    "dram_streamed_gdn_local_ports_reset_and_writeback",
    "dram_seeded_ring_cascade_ports_forward_and_terminal_writeback",
    "swa_retention_declarations_and_transfer_capacity",
    "explicit_dram_conv_history_ports", "position_selected_state_reads",
    "predicated_neighbor_ring_rounds",
    "online_topk_contiguous_counts_and_versions", "reusable_single_query_sparse_indices", "guarded_token_sparse_publication_rows",
    "per_lane_topk_valid_prefixes_and_bulk_sparse_publication",
    "explicit_cache_rhs_append_entries", "local_mlu_operand_contracts",
    "local_row_initialization_versions_and_act_use", "chunk_major_token_row_append",
    "directed_rope_and_four_row_shift_broadcast",
    "compressor_cascade_field_versions_reset_forward_and_terminal_effects",
    "deepseek_mhc4_kernel_ports_shapes_and_packed_metadata",
    "bounded_ring_queue_columns_token_head_order_versions_and_consumption",
)
LIMITATIONS = (
    "Validation checks helper bindings and effects on the expanded bodies. Machine-level function boundaries are selected later by the compiler.",
    "Ring queues support head-column writes and token/group/head-tile rectangular reception. Queue capacity, multi-source ring arbitration, readiness and physical storage layout are not verified.",
    "State cascades support DRAM-seeded F32 GDN row streams and explicitly grouped compressor fields. Arbitrary state-alias disjointness, DRAM initialization/progress, transfer completion and physical state-row scheduling are not proved.",
    "Semantic capture accepts a restricted Python AST. Physical addresses, scheduling and executable target support are checked during compilation.",
    "Cache row mapping and cursor completion checks are separate backend utilities; this verifier does not prove publication, overwrite safety or asynchronous cache dependencies.",
    "No general lane predicates, physical MMIO binding, Ring.scatter/hop or KDA state kernels. Cascade cond binds explicit control-sequence expressions to scoped local parameters; initialization reads no old bank, while update reads one complete valid bank. Arbitrary state schemas and physical ring protocols are not proved.",
    "Effect sums support uniform counts, clipped tile extents and last/not_last phases of nonempty loops; first/not_first effects still need equal summaries. General masked refills and state schemas remain unsupported.",
    "Region carries transfer ordinary ActBuf and VpuStateReg ownership through one unconditional terminal tuple emit. Initial/backedge operands must be filled and unconsumed, parameter contents cannot be overwritten, and a backedge requires a fresh loop-local declaration. Repeated moves of an outer resource and conditional ownership exits remain unsupported; physical slot-reuse completion is a backend obligation.",
    "Ring receives match contiguous prefix destinations, from individual sends, one unit-step destination loop, or one predicated neighbor-prefix send plus a group-zero seed; destination FIFOs retain later messages and support overlapping intervals. Nested/conditional outstanding traffic and unprovable symbolic overlap remain unsupported.",
    "ONE_TO_ONE meta supports whole-range RoPE, directed read_meta/read_rope fills, and whole-table selected BROADCAST/ONE_TO_ONE storage. SHIFT_BROADCAST supports four rows and a scalar phase; predicated partial fills and arbitrary metadata permutations remain unsupported.",
    "Local row storage supports rank-two group-zero ActBuf/VpuBuf regions initialized once by a contiguous row loop; ActBuf rows also support one complete chunk-major append traversal. Arbitrary row overwrites, partial initialization, distributed row access and physical slot allocation remain unsupported.",
    "MoE supports token-tile publication and grouped expert batches; arbitrary token-ID contents, uniqueness, physical route protocols and token-level DMA visibility remain unchecked.",
    "Embedding lookup checks input/table declarations and position ranges; runtime must reject vocabulary IDs outside the table before issuing row reads.",
    "Online TopK accepts consecutive F32 score blocks with optional per-lane valid prefixes. Variable-length results only support direct index publication to a Sparse token table; generic Flow consumers are rejected. Sparse also supports a nonempty query/guarded row traversal. Arbitrary masks, variable physical packet encoding, top-k internal timing and runtime gather index contents remain unchecked.",
    "Semantic checks do not establish hardware timing or numerical equivalence. Validate the compiled commands with PerfSim and the bit-exact executor.",
)


@dataclass(frozen=True, slots=True, eq=False)
class VerificationReport:
    diagnostics: tuple[Diagnostic, ...] = ()
    obligations: tuple[Obligation, ...] = ()
    contracts: tuple[Expr, ...] = ()
    coverage: tuple[str, ...] = COVERAGE
    limitations: tuple[str, ...] = LIMITATIONS
    incomplete: tuple[str, ...] = ()

    def _comparison_key(self):
        # Expr.__eq__ constructs a DSL predicate. Reports instead compare the
        # structure of contracts and obligations, including after JSON decode.
        obligations = tuple((o.code, key(o.condition), o.message, o.loc, o.path)
                            for o in self.obligations)
        return (self.diagnostics, obligations, tuple(key(c) for c in self.contracts),
                self.coverage, self.limitations, self.incomplete)

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __hash__(self):
        return hash(self._comparison_key())

    @property
    def ok(self): return not self.diagnostics and not self.obligations and not self.incomplete

    @property
    def status(self):
        return "invalid" if self.diagnostics else ("unresolved" if self.obligations else
                ("incomplete_model" if self.incomplete else "valid_semantic_subset"))
