"""Reusable per-token index publications, with guarded symbolic row proofs.

Rows are published once, by a unit-step token traversal or a whole token tile.
A consumer must prove the producer's path guard and selected-prefix bound.
Payloads remain in Sparse; no VPU tensor is read by the control processor.
"""
from dataclasses import dataclass
from ..ir.expr import Expr, ScalarType, key, same_expr, substitute, minimum, const
from ..ir.control import bind_element
from ..ir.nodes import Operation, VersionRef
from ..ir.types import DType, Distribution, Space


@dataclass(frozen=True)
class Publication:
    writer: str
    variable: str | None
    begin: Expr
    end: Expr
    count: Expr
    bound: Expr
    guards: tuple[Expr, ...]


def merge_publications(c, outer, children, loop):
    for rid in outer.sparse_rows:
        rows = list(outer.sparse_rows[rid])
        for child in children:
            for publication in child.sparse_rows.get(rid, ()):
                previous = next((p for p in rows if p.writer == publication.writer), None)
                if previous is None:
                    # Propagate the quantified row traversal, not its final row.
                    rows.append(publication)
                elif tuple(map(key, previous.guards)) != tuple(map(key, publication.guards)):
                    c.error('UNSUPPORTED_SPARSE_ROWS', 'publication paths need one common row guard')
        outer.sparse_rows[rid] = tuple(rows)


def check_sparse_table(c, op, inputs):
    if not op.kind.startswith('sparse.'):
        return False
    r = c.address(op.attrs.resource, (Space.SPARSE,))
    if r is None:
        return True
    if r.shape is None or len(r.shape) != 2:
        if getattr(op.attrs, 'token', None) is not None:
            c.error('SPARSE_ROW', 'row addressing requires token-table setup')
        return False
    from .checker import RegionState
    rows, capacity = r.shape
    if op.kind == 'sparse.setup':
        if op.attrs.valid_count is not None:
            c.error('TOPK_COUNTS', 'Sparse setup does not accept a TopK valid-count expression')
        if r.id in c.scope.regions:
            c.error('DUPLICATE_SETUP', 'Sparse table is already live')
        c.shape(r.shape)
        c.require(rows > 0, 'SPARSE_CAPACITY', 'token table is nonempty')
        c.require(rows <= c.p.hardware.m, 'SPARSE_CAPACITY', 'table covers one token tile')
        c.require(capacity > 0, 'SPARSE_CAPACITY', 'each row reserves a positive index capacity')
        c.require(op.attrs.k == capacity, 'SPARSE_CAPACITY', 'setup count matches row capacity')
        c.require(op.attrs.count == r.append, 'SPARSE_DOMAIN', 'setup domain matches resource')
        c.require(r.append >= 0, 'SPARSE_DOMAIN', 'candidate domain cannot be negative')
        if r.dtype != DType.U32 or r.distribution != Distribution.shared():
            c.error('SPARSE_RESOURCE', 'Sparse table stores shared U32 control indices')
        c.scope.regions[r.id] = RegionState(r.shape)
        c.scope.sparse_rows[r.id] = ()
        return True
    state = c.scope.regions.get(r.id)
    token = op.attrs.token
    if state is None:
        c.error('SPARSE_ROW', 'table access requires a live setup')
        return True
    if op.kind == 'sparse.push' and token is None:
        ids = inputs[0]
        c.flow(ids, bulk_publication=True)
        c.match_distribution(ids.type.distribution, Distribution.prefix(rows), 'token-tile publication')
        if ids.type.dtype != DType.U32 or len(ids.type.shape) != 1:
            c.error('SPARSE_SOURCE', 'publish per-lane U32 index vectors')
            return True
        producer = c.producers.get(ids.id)
        if not isinstance(producer, Operation) or producer.kind != 'topk.pop' or ids.id != producer.outputs[1].id:
            c.error('SPARSE_SOURCE', 'publish online TopK indices directly')
            return True
        top = c.resources[producer.attrs.resource.resource]
        top_state = c.scope.regions.get(top.id)
        if top_state is None or top_state.selection_count is None:
            c.error('SPARSE_SOURCE', 'bulk publication requires TopK per-lane valid counts')
            return True
        if ids.version != top_state.version:
            c.error('VERSION', 'publication binds a stale TopK result')
        c.require(ids.type.shape[0] <= capacity, 'SPARSE_CAPACITY', 'selection exceeds row capacity')
        c.require(top.append <= r.append, 'SPARSE_DOMAIN', 'candidates exceed table domain')
        if c.scope.sparse_rows.get(r.id):
            c.error('SPARSE_OVERWRITE', 'one publication per token row')
        count = minimum(ids.type.shape[0], top_state.selection_count)
        c.scope.sparse_rows[r.id] = (Publication(op.id, None, const(0), rows, count,
                                               top.append, c.scope.guards),)
        state.version = VersionRef(r.id, op.id)
        return True
    if token is None:
        c.error('SPARSE_ROW', 'table reads require an explicit token row')
        return True
    c.expression(token, ScalarType.INDEX)
    c.require(token >= 0, 'SPARSE_ROW', 'negative token row')
    c.require(token < rows, 'SPARSE_ROW', 'token row exceeds allocation')
    publications = c.scope.sparse_rows.get(r.id, ())
    if op.kind == 'sparse.push':
        ids = inputs[0]
        c.flow(ids)
        c.match_distribution(ids.type.distribution, Distribution.prefix(1), 'one token publication')
        if ids.type.dtype != DType.U32 or len(ids.type.shape) != 1:
            c.error('SPARSE_SOURCE', 'publish one U32 index vector')
            return True
        producer = c.producers.get(ids.id)
        if not isinstance(producer, Operation) or producer.kind != 'topk.pop' or ids.id != producer.outputs[1].id:
            c.error('SPARSE_SOURCE', 'publish online TopK indices directly')
            return True
        top = c.resources[producer.attrs.resource.resource]
        top_state = c.scope.regions.get(top.id)
        if top_state is not None and top_state.selection_count is not None:
            c.error('SPARSE_SOURCE', 'per-lane valid counts require bulk token-table publication')
            return True
        c.require(ids.type.shape[0] <= capacity, 'SPARSE_CAPACITY', 'selected prefix exceeds row capacity')
        c.require(top.append <= r.append, 'SPARSE_DOMAIN', 'row candidates exceed table domain')
        loop = next((loop for loop in reversed(c.loop_nodes) if same_expr(token, loop.variable.expr)
                     and same_expr(loop.step, 1) and same_expr(loop.begin, 0)
                     and same_expr(loop.end, rows)), None)
        if loop is None or loop is not c.loop_nodes[-1]:
            c.error('UNSUPPORTED_SPARSE_ROWS', 'publish rows in one unit-step token traversal')
            return True
        if publications:
            c.error('SPARSE_OVERWRITE', 'one guarded publication traversal per table')
        # Include scalar workload flags too: a guard need not mention the row.
        guards = c.scope.guards
        c.scope.sparse_rows[r.id] = (Publication(op.id, loop.variable.id, loop.begin, loop.end,
                                                ids.type.shape[0], top.append, guards),)
        # Writes are quantified by the publication descriptor, including its
        # guard; a conditional publication is not a uniform per-loop counter.
        state.version = VersionRef(r.id, op.id)
    else:
        c.expression(op.attrs.index, ScalarType.INDEX)
        if not publications:
            c.error('SPARSE_UNPUBLISHED', 'no preceding publication traversal')
            return True
        if len(publications) != 1:
            c.error('SPARSE_OVERWRITE', 'ambiguous publication identity')
            return True
        publication = publications[0]
        bindings = {} if publication.variable is None else {publication.variable: token}
        for guard in publication.guards:
            c.require(substitute(guard, bindings), 'SPARSE_UNPUBLISHED', 'read must imply the row publication guard')
        c.require(op.attrs.index >= 0, 'RANGE', 'negative sparse index')
        count = (bind_element(publication.count, token) if publication.variable is None
                 else substitute(publication.count, bindings))
        c.require(op.attrs.index < count, 'RANGE', 'index exceeds this row selected prefix')
        if op.outputs[0].version != state.version:
            c.error('VERSION', 'Sparse row read binds a stale table publication')
    return True
