"""Capture and replay the actual route descriptors consumed by the firmware."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from ..backend.interpreter import Transaction
from ..ir.cmd import Reg
from .schedule import Schedule

type Table = tuple[tuple[int, tuple[int, ...]], ...]


@dataclass(frozen=True, slots=True)
class Probe:
    past: int
    tokens: tuple[int, ...]
    flags: int
    routes: tuple[Table, ...]

    def validate(self, plan: Schedule) -> None:
        g, t = plan.geometry, plan.target
        size = len(self.tokens)
        if (type(self.past) is not int or self.past < 0 or not 1 <= size <= t.request
                or size + self.past > t.context or type(self.flags) is not int
                or self.flags not in (0, 1, 2, 3, 5, 7) or (self.flags & 4 and size > t.hardware.m)
                or any(type(i) is not int or not 0 <= i < g.vocab for i in self.tokens)):
            raise ValueError("invalid tuning request")
        expected = g.layers - int(not self.flags & 1) if g.experts else 0
        if len(self.routes) != expected:
            raise ValueError(f"expected {expected} route tables for this request")
        for table in self.routes:
            visits: list[set[int]] = [set() for _ in range(size)]
            for expert, lanes in table:
                if (type(expert) is not int or not 0 <= expert < g.experts
                        or not 1 <= len(lanes) <= t.hardware.m):
                    raise ValueError("invalid expert or batch size in tuning request")
                for token in lanes:
                    if type(token) is not int or not 0 <= token < size or expert in visits[token]:
                        raise ValueError("invalid token or duplicate expert assignment")
                    visits[token].add(expert)
            if any(len(ids) != g.topk for ids in visits):
                raise ValueError("incomplete top-k route table")

    def mapping(self, layer: int, count: int) -> Table:
        if count != len(self.tokens) or layer >= len(self.routes):
            raise ValueError("firmware requested a different routing workload")
        return self.routes[layer]

    @classmethod
    def capture(cls, past: int, tokens: Sequence[int], flags: int, events: Iterable[Transaction]) -> Probe:
        """Read TABLE offsets, not poll timing. Decode elides the sole token ID."""
        tables: list[Table] = []
        words: dict[int, int] = {}
        batches: int | None = None
        active = False

        def finish() -> None:
            if not active:
                return
            if not batches:
                raise ValueError("missing route table count")
            pos = 0
            items = []
            try:
                for _ in range(batches):
                    header = words.pop(pos)
                    count = header >> 16
                    if not 1 <= count <= 4:
                        raise ValueError("invalid route batch header")
                    pos += 1
                    if len(tokens) == 1 and flags & 1 and pos not in words and count == 1:
                        lanes: tuple[int, ...] = (0,)
                    else:
                        packed = [words.pop(pos+i) for i in range((count+1)//2)]
                        lanes = tuple(packed[i//2] >> (16*(i%2)) & 65535 for i in range(count))
                    items.append((header & 65535, lanes))
                    pos += (count+1)//2
            except KeyError as error:
                raise ValueError("missing route descriptor word") from error
            if words:
                raise ValueError("unclaimed route descriptor words")
            tables.append(tuple(items))

        for event in events:
            if event.reg == Reg.MOE and not event.read:
                finish()
                if event.value != len(tokens):
                    raise ValueError("mismatched route window")
                active, batches = True, None
            elif event.read and event.reg == Reg.MOE_COUNT:
                batches = event.value
            elif event.read and event.reg >= Reg.TABLE:
                if not active:
                    raise ValueError("table read without route setup")
                words[event.reg-Reg.TABLE] = event.value
        finish()
        return cls(past, tuple(tokens), flags, tuple(tables))


def encode(probes: Sequence[Probe]) -> str:
    return json.dumps(dict(version=1, requests=[asdict(x) for x in probes]), separators=(",", ":")) + "\n"


def digest(probes: Sequence[Probe]) -> str:
    return sha256(encode(probes).encode()).hexdigest()


def load(path: Path) -> tuple[Probe, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        if raw["version"] != 1 or not raw["requests"]:
            raise ValueError("expected a nonempty v1 workload")
        return tuple(Probe(p["past"], tuple(p["tokens"]), p["flags"],
                           tuple(tuple((e, tuple(ids)) for e, ids in layer) for layer in p["routes"]))
                     for p in raw["requests"])
    except (KeyError, TypeError) as error:
        raise ValueError("malformed tuning workload") from error


def skewed(experts: int, lanes: int, top: int, layer: int, count: int) -> Table:
    """Keep half of each top-k hot and rotate the remaining assignments."""
    hot = top//2
    ids: dict[int, list[int]] = {}
    for token in range(count-1, -1, -1):
        for i in range(top):
            expert = i if i < hot else hot + (i-hot + token + layer) % (experts-hot)
            ids.setdefault(expert, []).append(token)
    return tuple((e, tuple(ts[i:i+lanes])) for e, ts in sorted(ids.items())
                 for i in range(0, len(ts), lanes))
