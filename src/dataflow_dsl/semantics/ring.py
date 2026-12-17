"""Symbolic transport ledger. Records describe traffic, never queued tensors."""
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ..ir.expr import Expr, ScalarType, Symbol, Facts, const, key, same_expr, minimum, free_symbols
from ..ir.nodes import RingLink
from ..ir.types import DistributionKind, ValueType


@dataclass(frozen=True)
class RingDomain:
    id: str
    variable: Symbol
    begin: Expr
    end: Expr
    step: Expr


@dataclass(frozen=True)
class RingMessage:
    send: str
    type: ValueType
    to: Expr
    domains: tuple[RingDomain, ...] = ()
    neighbor: bool = False
    begin: Expr | None = None
    end: Expr | None = None

    @property
    def link(self) -> RingLink:
        return RingLink(self.send, tuple(d.id for d in self.domains), self.begin, self.end)

    def repeat(self, domain: RingDomain) -> "RingMessage":
        return replace(self, domains=(domain, *self.domains))


def traffic_key(messages: Sequence[RingMessage]) -> tuple:
    # IDs bind shape/dtype to the registered send; domains also need their
    # identities retained to distinguish one send from a loop of sends.
    return tuple((link_key(m.link), key(m.to), m.neighbor) for m in messages)


def is_neighbor_send(type: ValueType, to: Expr, when: Expr) -> bool:
    """Recognize one hop from groups 0..E-2 to 1..E-1, including E=1."""
    d = type.distribution
    index = Expr("lane_index", ScalarType.INDEX)
    return (d.kind == DistributionKind.PER_LANE and d.extent is not None
            and same_expr(to, index + 1) and same_expr(when, index + 1 < d.extent))


def link_key(link):
    return (link.send, link.loops, key(link.begin) if link.begin is not None else None,
            key(link.end) if link.end is not None else None)


class RingMatchError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


def destination_span(message):
    if message.neighbor:
        if message.domains:
            raise RingMatchError('UNSUPPORTED_RING_DOMAIN', 'finish neighbor rounds inside their loop')
        begin, end = const(1), message.type.distribution.extent
    elif not message.domains:
        begin, end = message.to, message.to + 1
    elif len(message.domains) == 1:
        domain = message.domains[0]
        if not same_expr(domain.step, 1) or not same_expr(message.to, domain.variable.expr):
            raise RingMatchError('UNSUPPORTED_RING_DOMAIN', 'send traversal must visit destination i with unit step')
        if any(domain.variable.id in free_symbols(dim) for dim in message.type.shape):
            raise RingMatchError('RING_SHAPE', 'payload shape varies across destinations')
        begin, end = domain.begin, domain.end
    else:
        raise RingMatchError('UNSUPPORTED_RING_DOMAIN', 'nested outstanding traversals need an explicit queue')
    return (message.begin if message.begin is not None else begin,
            message.end if message.end is not None else end)


def take_receives(messages, lane, facts=None):
    """Consume the oldest payload per destination; retain later payloads.

    Intervals describe symbolic destination traversals, not tensor allocation.
    Partial traversals retain their remaining destination slices. Ambiguous
    symbolic ordering is rejected rather than guessed.
    """
    facts = facts or Facts()
    facts = facts.fork()
    facts.assume(lane >= 1)
    pending, selected, cursor = list(messages), [], const(0)
    while not same_expr(cursor, lane):
        found = False
        earlier_boundaries = []
        for index, message in enumerate(pending):
            begin, end = destination_span(message)
            if same_expr(begin, end):
                continue
            starts = same_expr(begin, cursor)
            contains = facts.prove((begin <= cursor) & (cursor < end)) is True
            if not starts and not contains:
                if facts.prove(end <= cursor) is True:
                    continue
                if facts.prove(begin > cursor) is True:
                    # A later spanning send cannot jump ahead of this older
                    # payload at its destination. Split the interval there.
                    earlier_boundaries.append(begin)
                else:
                    raise RingMatchError('UNSUPPORTED_RING_DOMAIN', 'cannot prove per-destination FIFO order')
                continue
            stop = end if same_expr(end, lane) or facts.prove(end <= lane) is True else minimum(end, lane)
            for boundary in earlier_boundaries:
                if facts.prove(boundary < stop) is True:
                    stop = boundary
                elif facts.prove(boundary >= stop) is not True:
                    raise RingMatchError('UNSUPPORTED_RING_DOMAIN', 'cannot partition overlapping destination spans')
            if same_expr(cursor, stop):
                continue
            selected.append(replace(message, begin=cursor, end=stop))
            remainder = []
            if not same_expr(begin, cursor):
                remainder.append(replace(message, begin=begin, end=cursor))
            if not same_expr(stop, end):
                remainder.append(replace(message, begin=stop, end=end))
            pending[index:index + 1] = remainder
            cursor, found = stop, True
            break
        if not found:
            raise RingMatchError('RING_COVERAGE', 'receive has no preceding payload for every requested destination')
    pending = [m for m in pending if not same_expr(*destination_span(m))]
    return selected, pending
