"""Online top-k, sparse selection and RHS append resource checks."""
from ..ir.expr import Expr, ScalarType, Stage, Symbol, const, same_expr
from ..ir.control import bind_element
from ..ir.types import DType, Distribution, DistributionKind, ResourceRole, Space, ValueKind
from ..ir.nodes import Operation, VersionRef
from ..semantics.shape import STREAM_OPS


def check_selection_use(c, value, *, bulk_publication=False):
    """Do not let a capacity shape erase a variable-length result's validity."""
    source = c.producers.get(value.id)
    if not isinstance(source, Operation) or source.kind != 'topk.pop':
        return
    state = c.scope.regions.get(source.attrs.resource.resource)
    if state is None or state.selection_count is None:
        return
    if bulk_publication and value.id == source.outputs[1].id:
        return
    c.error('TOPK_VALID_PREFIX',
            'variable-length TopK results only support direct index publication to a Sparse token table; '
            'capacity padding is not ordinary Flow data')


def check_valid_counts(c, op, inputs, resource):
    """Validate one symbolic lane and retain its valid candidate prefix."""
    element = op.attrs.valid_count
    if len(inputs) != (0 if element is None else 1):
        c.error('TOPK_COUNTS', 'valid_count requires exactly one positions source')
        return
    if element is None:
        return
    if resource.distribution.kind != DistributionKind.PER_LANE or resource.distribution.extent is None:
        c.error('TOPK_COUNTS', 'valid_count requires a lane prefix')
        return
    source = c.producers.get(inputs[0].id)
    if not isinstance(source, Operation) or source.kind != 'control.positions':
        c.error('TOPK_COUNTS', 'valid_count must derive from Control.positions')
        return
    begin, end = source.attrs.begin, source.attrs.end
    c.require(end - begin == resource.distribution.extent, 'TOPK_COUNTS',
              'valid_count needs one entry per token lane')
    outer = c.scope
    c.scope = outer.fork()
    lane = Symbol(f'{op.id}:lane', 'topk_lane', ScalarType.INDEX, Stage.CONTROL,
                  lower=0, upper=c.p.hardware.m - 1)
    c.symbol(lane)
    c.scope.facts.assume(lane.expr < resource.distribution.extent)
    c.scope.facts.assume(begin + lane.expr < end)
    count = bind_element(element, begin + lane.expr)
    if not c.expression(count, ScalarType.INDEX):
        c.scope = outer
        return
    c.require(count >= 0, 'TOPK_COUNTS', 'valid candidate count cannot be negative')
    c.require(count <= op.attrs.count, 'TOPK_COUNTS', 'valid candidates exceed the shared stream')
    c.scope = outer
    outer.regions[resource.id].selection_count = bind_element(
        element, begin + Expr('sequence_item', ScalarType.INDEX),
    )


def check_stream_op(c, op, inputs):
    if op.kind not in STREAM_OPS:
        return False
    from .checker import RegionState

    kind, a = op.kind, op.attrs
    r = c.address(a.resource)
    if r is None:
        return True
    expected_space = (
        Space.TOPK
        if kind.startswith("topk.")
        else Space.SPARSE if kind.startswith("sparse.") else Space.WKV
    )
    if r.space != expected_space:
        c.error("RESOURCE_SPACE", "wrong stream resource port")
        return True
    if r.shape is None or r.append is None:
        c.error(
            "RESOURCE_ATTRIBUTES",
            "stream resources require a shape and input/domain count",
        )
        return True
    if expected_space == Space.WKV and c.scope.context is not None:
        c.error("CONTROL_IN_VPU", "RHS assembly belongs in control blocks")
    if kind.endswith("setup"):
        if r.role != ResourceRole.REGION or r.uses is not None or r.layout is not None:
            c.error(
                "RESOURCE_ATTRIBUTES",
                "stream setup requires a dedicated region without ActBuf/meta attributes",
            )
        c.distribution(r.distribution)
        if expected_space == Space.TOPK:
            if r.dtype != DType.F32 or r.distribution.kind != DistributionKind.PER_LANE:
                c.error(
                    "TOPK_TYPE",
                    "online selection currently uses F32 scores on a lane prefix",
                )
        elif r.distribution.kind != DistributionKind.SHARED:
            c.error(
                "RESOURCE_DISTRIBUTION",
                "sparse index publication and RHS entries are shared",
            )
        if expected_space == Space.SPARSE and r.dtype != DType.U32:
            c.error("DTYPE", "sparse index storage must be U32")
        if r.id in c.scope.regions:
            c.error("DUPLICATE_SETUP", "stream resource already exists")
        c.scope.regions[r.id] = RegionState(r.shape)
        if r.shape is None:
            c.error("SHAPE", "stream resource needs a declared shape")
            return True
        c.shape(r.shape)
        if kind == "wkv.entry_setup":
            c.scope.rhs_order.append(r.id)
            if len(r.shape) != 2:
                c.error("SHAPE", "RHS entry requires a matrix")
                return True
            for dim in r.shape:
                c.require(dim > 0, "SHAPE", "RHS dimensions must be positive")
            c.require(
                r.append == r.shape[0],
                "SHAPE",
                "RHS row count differs from declared shape",
            )
        if kind != "wkv.entry_setup":
            for e in (a.count, a.k):
                c.expression(e, ScalarType.INDEX)
            c.require(a.k >= 1, "TOPK", "selection capacity must be positive")
            if kind == 'topk.setup' and a.valid_count is not None:
                c.require(a.count >= 0, 'TOPK', 'a score stream cannot have negative length')
            else:
                c.require(a.count >= a.k, "TOPK", "selection exceeds candidate count")
            if kind == 'topk.setup':
                c.scope.regions[r.id].version = VersionRef(r.id, op.id)
                # Setup initializes an empty candidate set, even when no score
                # block will arrive. Pop still checks the complete input count.
                c.scope.regions[r.id].filled = True
                check_valid_counts(c, op, inputs, r)
            elif a.valid_count is not None:
                c.error('TOPK_COUNTS', 'Sparse setup does not accept a TopK valid-count expression')
            c.require(r.append == a.count, "TOPK", "resource input count differs")
            c.match_shape(r.shape, (a.k,), "selection shape")
        return True
    state = c.scope.regions.get(r.id)
    if state is None:
        c.error("RESOURCE_SCOPE", "stream resource has no live setup")
        return True
    if kind in ("topk.push", "wkv.push_append"):
        v = inputs[0]
        if kind == "topk.push":
            c.flow(v)
            if len(v.type.shape) != 1:
                c.error("SHAPE", "top-k needs score vectors")
                return True
            c.match_distribution(v.type.distribution, r.distribution, "top-k lanes")
            c.expression(a.offset, ScalarType.INDEX)
            from ..ir.expr import same_expr, minimum

            tiled = any(
                same_expr(a.offset, loop.variable.expr)
                and same_expr(state.appended, loop.begin)
                and same_expr(
                    v.type.shape[0],
                    minimum(loop.variable.expr + loop.step, loop.end)
                    - loop.variable.expr,
                )
                for loop in c.loop_nodes
            )
            if not tiled:
                c.require(
                    a.offset == state.appended,
                    "TOPK_ORDER",
                    "score blocks must cover consecutive original row IDs",
                )
            width = v.type.shape[0]
        else:
            source = c.producers.get(v.id)
            if (
                v.type.kind != ValueKind.DRAM_READ
                or not isinstance(source, Operation)
                or source.kind not in ("dram.read_cache", "dram.read_swa_cache")
            ):
                c.error("RHS_SOURCE", "RHS append needs a cache DMA")
            if len(v.type.shape) != 2:
                c.error("SHAPE", "RHS append requires rows")
                return True
            c.match_shape(v.type.shape[1:], r.shape[1:], "appended RHS row")
            if c.scope.flow_epochs.get(v.id) != c.scope.epoch:
                c.error("FLOW_LIFETIME", "cache DMA cannot cross another arrival")
            width = v.type.shape[0]
        if v.type.dtype != r.dtype:
            c.error("DTYPE", "stream dtype mismatch")
        c.require(state.issued == 0, "STREAM_FINISHED", "cannot append after pop")
        state.appended += width
        c.require(
            state.appended <= r.append, "APPEND_OVERFLOW", "too much stream input"
        )
        state.writes += 1
        state.version = VersionRef(r.id, op.id)
        state.filled = True
    elif kind in ("topk.pop", "wkv.entry_pop"):
        c.require(
            state.appended == r.append,
            "APPEND_INCOMPLETE",
            "stream must receive its complete input",
        )
        c.require(state.issued == 0, "STREAM_FINISHED", "stream output is single use")
        state.issued += 1
        for output in op.outputs:
            if output.version != state.version:
                c.error("VERSION", "stream pop binds stale content")
        if kind == "wkv.entry_pop":
            c.consume_rhs_entry(r.id)
            c.scope.pending_rhs.append(op.outputs[0].id)
    elif kind == "sparse.push":
        ids = inputs[0]
        c.flow(ids)
        if ids.type.dtype != DType.U32:
            c.error("DTYPE", "sparse indices must be U32")
        c.match_shape(ids.type.shape, r.shape, "sparse index count")
        c.match_distribution(
            ids.type.distribution,
            Distribution.prefix(1),
            "single-query sparse publication",
        )
        if state.filled:
            c.error("SPARSE_OVERWRITE", "one publication per sparse setup")
        source = c.producers.get(ids.id)
        if (
            isinstance(source, Operation)
            and source.kind == "topk.pop"
            and ids.id == source.outputs[1].id
        ):
            top = c.resources[source.attrs.resource.resource]
            top_state = c.scope.regions.get(top.id)
            if top_state is not None and top_state.selection_count is not None:
                c.error('SPARSE_SOURCE', 'per-lane valid counts require bulk token-table publication')
            c.require(
                top.append == r.append,
                "SPARSE_DOMAIN",
                "selection index domain differs",
            )
        else:
            c.error(
                "SPARSE_SOURCE",
                "initial sparse implementation accepts online TopK indices",
            )
        state.version = VersionRef(r.id, op.id)
        state.filled = True
        state.writes += 1
    else:
        if not state.filled:
            c.error("SPARSE_UNPUBLISHED", "indices are not published")
        c.expression(a.index, ScalarType.INDEX)
        c.require(a.index >= 0, "RANGE", "negative sparse index")
        c.require(a.index < r.shape[0], "RANGE", "sparse index outside selected prefix")
        if op.outputs[0].version != state.version:
            c.error("VERSION", "sparse pop binds stale publication")
    return True
