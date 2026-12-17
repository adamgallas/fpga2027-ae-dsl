"""Interpreter of the structured scalar/IO part of L3. No model callbacks."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import operator
from typing import Protocol

from ..ir.cmd import (
    Block, Call, CmdIR, For, HwCmd, If, Index, Let, Mailbox, Origin, Read, Reg,
    Return, While, Word,
)
from ..ir.expr import evaluate
from ..ir.vpu import MAX_TOPK


class Device(Protocol):
    def write(self, reg: int, value: int, origin: object = None) -> None: ...
    def read(self, reg: int) -> int: ...


@dataclass(frozen=True, slots=True)
class Transaction:
    reg: int
    value: int
    origin: Origin
    read: bool = False


@dataclass(frozen=True, slots=True)
class Response:
    status: int
    mailboxes: tuple[int, ...]
    steps: int


class TraceDevice:
    """A deterministic progress oracle for control-only traces and timing sweeps.

    The caller may supply a real mapping table for each successive workload.
    Otherwise include the first experts and the last one in every token's top-k.
    """
    def __init__(self, experts: int = 0, *, topk: int = MAX_TOPK,
                 mapping: Callable[[int, int], Sequence[tuple[int, Sequence[int]]]] | None = None) -> None:
        self.experts, self.mapping, self.topk = experts, mapping, topk
        self.words: list[int] = []
        self.count = 0
        self.batch = 0

    def write(self, reg: int, value: int, origin: object = None) -> None:
        if reg != Reg.MOE:
            return
        if self.mapping:
            batches = self.mapping(self.batch, value)
        else:
            ids = [*range(self.topk - 1), self.experts - 1]
            batches = [(e, list(range(value))[::-1][i:i+4]) for e in ids for i in range(0, value, 4)]
        self.batch += 1
        self.words.clear()
        self.count = len(batches)
        for expert, tokens in batches:
            if (not 0 <= expert < self.experts or not 1 <= len(tokens) <= 4
                    or any(t < 0 or t >= value for t in tokens)):
                raise ValueError("invalid route-table record")
            self.words.append(expert | len(tokens) << 16)
            padded = [*tokens, 0]
            self.words.extend(padded[i] | padded[i+1] << 16 for i in range(0, len(tokens), 2))

    def read(self, reg: int) -> int:
        if reg == Reg.ARGMAX:
            return 0xf0000
        if 11 <= reg <= 14:
            return reg-10
        if reg == Reg.MOE_STATUS:
            return 1
        if reg == Reg.MOE_COUNT:
            return self.count
        if reg >= Reg.TABLE:
            return self.words[reg-Reg.TABLE]
        raise ValueError(f"unhandled control register {reg}")


_OPS: dict[str, Callable[[int, int], int]] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.floordiv,
    "%": operator.mod, "<<": operator.lshift, ">>": operator.rshift,
    "&": operator.and_, "|": operator.or_, "==": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}


class Interpreter:
    def __init__(self, program: CmdIR, device: Device, *,
                 observe: Callable[[Transaction], None] | None = None,
                 hw_params: int | None = None, budget: int = 50_000_000) -> None:
        self.program, self.device = program, device
        self.observe, self.budget = observe, budget
        self.params = program.machine.hw_params if hw_params is None else hw_params
        self.slots = {s.data: 0 for s in program.slots}
        self.funcs = {f.name: f for f in program.functions}
        self.initialized = False
        self.origin = Origin("reset")
        self.host: dict[int, int] = {}
        self.steps = 0
        self.frame: dict[str, int] = {}

    def eval(self, x: Word) -> int:
        op, a = x.op, x.args
        if op == "imm":
            assert isinstance(x.data, int)
            return x.data
        if op == "var":
            return self.frame[str(x.data)]
        if op == "slot":
            return self.slots[x.data]
        if op == "select":
            return self.eval(a[1] if self.eval(a[0]) else a[2])
        if op == "cast":
            v = self.eval(a[0])
        elif op == "index":
            y = x.data
            assert isinstance(y, Index)
            values = ({k: self.eval(arg) for (k, _), arg in zip(y.bindings, a, strict=True)}
                      if a else {k: self.frame[n] for k, n in y.bindings})
            v = int(evaluate(y.expr, values))
            if not 0 <= v < 1 << x.bits:
                raise ValueError(f"model index {v} is outside its representation")
        elif op == "call":
            v = self.invoke(str(x.data), tuple(self.eval(y) for y in a))
        else:
            lhs, rhs = self.eval(a[0]), self.eval(a[1])
            if op in ("<<", ">>") and rhs >= x.bits:
                raise ValueError(f"oversized shift at {self.origin}")
            v = _OPS[op](lhs, rhs)
        return v & ((1 << x.bits)-1)

    def _store(self, x: Word, value: int) -> None:
        v = value & ((1 << x.bits)-1)
        if x.op == "slot":
            self.slots[x.data] = v
        else:
            self.frame[str(x.data)] = v

    def invoke(self, name: str, args: Sequence[int]) -> int:
        f = self.funcs[name]
        old, self.frame = self.frame, {}
        try:
            for key, value in zip(f.args, args, strict=True):
                self._store(key, value)
            return self._block(f.body) or 0
        finally:
            self.frame = old

    def _block(self, nodes: Block) -> int | None:
        for n in nodes:
            self.steps += 1
            if self.steps > self.budget:
                raise RuntimeError(f"command progress budget exceeded at {self.origin}")
            if isinstance(n, HwCmd):
                x = self.eval(n.value)
                src = n.origin
                if self.origin.ids and not src.ids:
                    src = replace(src, ids=self.origin.ids, loc=self.origin.loc,
                                  kernel=self.origin.kernel, task=src.task or self.origin.task)
                if self.observe:
                    self.observe(Transaction(int(n.reg), x, src))
                self.device.write(int(n.reg), x, src)
            elif isinstance(n, Read):
                reg = n.base + self.eval(n.offset)
                if n.host:
                    x = self.host[reg]
                else:
                    x = self.params if reg == Reg.PARAMS else self.device.read(reg)
                    if self.observe:
                        self.observe(Transaction(reg, x, self.origin, True))
                self._store(n.dest, x)
            elif isinstance(n, Mailbox):
                i = self.eval(n.index)
                if i >= 4:
                    raise ValueError("invalid mailbox")
                self.host[8+i] = self.eval(n.value)
            elif isinstance(n, Let):
                self._store(n.dest, self.eval(n.value))
            elif isinstance(n, Call):
                args = tuple(self.eval(a) for a in n.args)
                saved = self.origin
                if n.origin.ids:
                    self.origin = n.origin
                elif n.origin.task:
                    self.origin = replace(saved, task=n.origin.task)
                x = self.invoke(n.name, args)
                self.origin = saved
                if n.result is not None:
                    self._store(n.result, x)
            elif isinstance(n, Return):
                return self.eval(n.value)
            elif isinstance(n, If):
                result = self._block(n.yes if self.eval(n.condition) else n.no)
                if result is not None:
                    return result
            elif isinstance(n, For):
                self._store(n.var, self.eval(n.begin))
                while self.eval(n.var) < self.eval(n.end):
                    result = self._block(n.body)
                    if result is not None:
                        return result
                    i, step = self.eval(n.var), self.eval(n.step)
                    if not step or i + step >= 1 << n.var.bits:
                        raise RuntimeError("non-progressing command loop")
                    self._store(n.var, i + step)
            elif isinstance(n, While):
                while self.eval(n.condition):
                    self.steps += 1
                    if self.steps > self.budget:
                        raise RuntimeError(f"blocked poll at {self.origin}")
                    result = self._block(n.body)
                    if result is not None:
                        return result
            else:
                raise TypeError(n)
        return None

    def run(self, tokens: Sequence[int], *, past: int = 0, flags: int = 1) -> Response:
        if any(type(i) is not int or not 0 <= i <= 0xffffffff for i in (past, flags, *tokens)):
            raise ValueError("unsigned host word required")
        self.host = {2: past, 3: len(tokens), 4: flags, **{512+i: x for i, x in enumerate(tokens)}}
        self.steps = 0
        if not self.initialized:
            self.invoke("init", ())
            self.initialized = True
        status = self.invoke(self.program.entry, ())
        return Response(status, tuple(self.host.get(8+i, 0) for i in range(4)), self.steps)


def trace(program: CmdIR, tokens: Sequence[int], *, past: int = 0, flags: int = 1,
          device: Device | None = None) -> tuple[Transaction, ...]:
    events: list[Transaction] = []
    if device is None:
        geometry = program.layout.geometry
        device = TraceDevice(geometry.experts, topk=geometry.topk) if geometry else TraceDevice()
    result = Interpreter(program, device, observe=events.append).run(tokens, past=past, flags=flags)
    if result.status:
        raise ValueError(f"firmware rejected request with code {result.status}")
    return tuple(events)
