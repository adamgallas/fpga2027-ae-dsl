"""ActBuf W36 service. Resolve individual beats only during contention."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from heapq import merge

from .streams import NarrowWrite
from .timeline import Clock, Overflow


def _overlaps(g: Clock, a: list[NarrowWrite], b: list[NarrowWrite]) -> Iterator[
        tuple[list[NarrowWrite], list[NarrowWrite]]]:
    # Both emitters preserve lane order. Join adjacent intervals while a
    # previous scale could still be queued (32 entries plus two pairs).
    t = g.time
    end = -1
    vw0: list[NarrowWrite] = []
    vw1: list[NarrowWrite] = []
    for burst in merge(a, b, key=lambda x: t[x.start]):
        if t[burst.start] > end:
            if vw0 and vw1:
                yield vw0, vw1
            vw0, vw1 = [], []
        end = max(end, t[burst.end] + 34)
        (vw0 if burst.granted != burst.end else vw1).append(burst)
    if vw0 and vw1:
        yield vw0, vw1


def _service(g: Clock, lane: int, vw0: list[NarrowWrite], vw1: list[NarrowWrite]) -> bool:
    t = g.time
    busy: set[int] = set()
    for burst in vw1:
        if not burst.touches(lane):
            continue
        # VW1 writes pairs on each odd element and immediately commits
        # the unpaired tail of an odd-length P vector.
        a, z, n = t[burst.start], t[burst.end], burst.count
        busy.update(a + i*(z-a)//n - 1 for i in range(2, n+1, 2))
        if n % 2:
            busy.add(z-1)
    if not busy:
        return False
    changed = False
    pending: deque[int] = deque()
    for burst in vw0:
        if not burst.touches(lane):
            continue
        a, z, n = t[burst.start], t[burst.end], burst.count
        for i in range(2, n+1, 2):
            # A pair enters the registered W36 request queue when the
            # second element arrives, eligible on the following clock.
            issue = a + i*(z-a)//n
            while pending and pending[0] < issue:
                pending.popleft()
            grant = issue
            while grant in busy:
                grant += 1
            busy.add(grant)
            pending.append(grant)
            if len(pending) > 2:
                raise burst.window.req.fail(f"VW0 pair queue overflow on lane {lane}", issue, Overflow)
            if i == n and grant > z:
                g.after(burst.granted, burst.end, grant-z, "ACT.W36.pair")
                changed = True
    pending.clear()
    for burst in vw0:
        if burst.header is None or not burst.touches(lane):
            continue
        issue = t[burst.header] + 1
        while pending and pending[0] < issue:
            pending.popleft()
        grant = issue
        while grant in busy:
            grant += 1
        pending.append(grant)
        busy.add(grant)
        if len(pending) > 32:
            raise burst.window.req.fail(f"VW0 scale queue overflow on lane {lane}", issue, Overflow)
        g.peaks["VW0.scale"] = max(g.peaks["VW0.scale"], len(pending))
        if grant > issue:
            assert burst.scale_granted is not None
            g.after(burst.scale_granted, burst.header, grant-issue+1, "ACT.W36.scale")
            changed = True
    return changed


def arbitrate_w36(g: Clock, vw0: list[NarrowWrite], vw1: list[NarrowWrite]) -> bool:
    """Add delayed grant dependencies, leaving non-competing streams compact."""
    g.peaks["VW0.scale"] = int(any(b.header is not None for b in vw0))
    if not vw1 or not vw0:
        return False
    changed = False
    for a, b in _overlaps(g, vw0, vw1):
        for lane in range(max(w.window.rows for w in a)):
            changed |= _service(g, lane, a, b)
    return changed
