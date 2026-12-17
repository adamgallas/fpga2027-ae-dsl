"""Binding of L0 control to physical leaf procedures and a host request ABI."""
from __future__ import annotations

from ..backend.errors import LoweringError
from ..ir.cmd import Axis, Index, Reg, Slot, Word, choose, minimum, val
from ..ir.engine import EngineIR
from ..ir.expr import Expr, Facts
from ..ir.tile import AddressOf, Conditional, EntryPoint, Instruction, Invoke, Loop, Operand, OutputScope, TileIR
from ..machine import CoreSkeleton, MachineInstance, Requirements
from .protocols import DEFAULT_PROTOCOLS, Protocols
from .expert import boot, guard
from .micro import Streams
from .policy import SchedulePolicy


class _Control:
    def __init__(self, s: Streams, tiles: TileIR, entry: EntryPoint, core: CoreSkeleton) -> None:
        self.core = core
        self.s = s
        self.epilogue = entry.epilogue
        self.tiles = tiles
        self.facts = Facts()
        self.bindings: dict[str, str] = {}
        self.first, self.rows = val(0), val(1)
        with s.function("many" if entry.prefill else "single", "past count flags", result=32) as args:
            self.past, self.count, self.flags = args
            self.x, self.ticket = s.let(0, "x"), s.let(0, "ticket")
            for role, symbol in entry.arguments:
                target = s.read(512, host=True) if role == "token" else getattr(self, role)
                self.bindings[symbol.id] = str(target.data)
                self.facts.bounds[symbol.id] = (symbol.lower, symbol.upper)
            for pred in entry.preconditions:
                with s.when(self.index(pred).eq(0)):
                    s.ret(2)
                self.facts.assume(pred)
            self.walk(entry.body)
            self.finish(OutputScope.REQUEST)
            s.ret()

    def finish(self, scope: OutputScope) -> None:
        if not self.epilogue or self.epilogue.scope != scope:
            return
        predict = self.flags & 1
        if scope == OutputScope.LAST_TILE:
            predict = predict & (self.first+self.rows).eq(self.count)
        with self.s.when(predict):
            results = {Operand.ALL_ROWS: self.flags & 4}
            if scope == OutputScope.REQUEST:
                rows = self.s.let(choose(results[Operand.ALL_ROWS], self.count, 1))
                results.update({Operand.RESULT_FIRST: self.count - rows, Operand.RESULT_ROWS: rows})
            for call in self.epilogue.calls:
                self.invoke(call, results)

    def index(self, expr: Expr) -> Word:
        return Word("index", data=Index(expr, self.facts.fork(), tuple(self.bindings.items())))

    def walk(self, body: tuple[Instruction, ...]) -> None:
        for node in body:
            if isinstance(node, Invoke):
                self.invoke(node)
            elif isinstance(node, Loop):
                self.loop(node)
            elif isinstance(node, Conditional):
                test = self.index(node.condition)
                if node.cache_exit:
                    allowed = (self.flags & 1).eq(0)
                    if self.epilogue and self.epilogue.scope == OutputScope.LAST_TILE:
                        allowed = allowed | (self.first+self.rows < self.count)
                    test = allowed & test
                old = self.facts
                with self.s.when(test):
                    self.facts = old.fork()
                    self.facts.assume(node.condition)
                    self.walk(node.yes)
                if node.no:
                    with self.s.otherwise():
                        self.facts = old.fork()
                        if not node.cache_exit:
                            self.facts.assume(~node.condition)
                        self.walk(node.no)
                self.facts = old

    def loop(self, node: Loop) -> None:
        f = self.facts
        lo, hi = f.interval(node.begin)[0], f.interval(node.end)[1]
        sl, sh = f.interval(node.step)
        if (lo is None or hi is None or sl is None or sh is None or lo < 0 or sl <= 0 or hi+sh > 1 << 32):
            raise LoweringError("RV32 loop lacks bounded positive progress")
        if node.tokens and (sh>4 or sl != sh):
            raise LoweringError("token tile exceeds physical lanes")
        start, end, step = (self.index(e) for e in (node.begin, node.end, node.step))
        first, rows = self.first, self.rows
        with self.s.loop(end, start, step, axis=Axis.LOCAL if node.tokens else Axis.LAYER) as i:
            self.facts = f.fork()
            self.facts.bounds[node.variable.id] = (lo, hi-1)
            self.facts.assume(node.variable.expr >= node.begin)
            self.facts.assume(node.variable.expr < node.end)
            self.bindings[node.variable.id] = str(i.data)
            if node.tokens:
                self.first = self.s.let(i-self.past, "first")
                self.rows = self.s.let(minimum(end-i, step), "rows")
            self.walk(node.body)
            if node.tokens:
                self.finish(OutputScope.LAST_TILE)
            self.bindings.pop(node.variable.id)
        self.facts, self.first, self.rows = f, first, rows

    def invoke(self, call: Invoke, results: dict[Operand, Word] | None = None) -> None:
        s = self.s
        bound = {
            Operand.FIRST: self.first, Operand.ROWS: self.rows, Operand.COUNT: self.count,
            Operand.ACTIVATION: self.x, Operand.TICKET: self.ticket,
            Operand.FRESH: (self.past.eq(0) | ((self.flags & 2)>>1)) & self.first.eq(0),
            Operand.HIDDEN_POOL: val(2 if Slot.RESIDUAL in s.slots else 1),
        }
        if results:
            bound.update(results)
        args = []
        for arg in call.arguments:
            if isinstance(arg, AddressOf):
                args.append(Word("call", (self.index(arg.index),), s.bits, arg.function))
            elif isinstance(arg, Operand):
                if arg not in bound:
                    raise LoweringError(f"unavailable prefill operand {arg.name}")
                args.append(bound[arg])
            else:
                args.append(self.index(arg))
        origin = self.tiles.leaves[call.tile].origin
        with s.at(origin.kernel, origin):
            if isinstance(call.function, Reg):
                if len(args) != 1 or args[0].bits != 32:
                    raise LoweringError("register invocation requires one 32-bit argument", origin.loc)
                if call.mixer_width is not None or call.check_status:
                    raise LoweringError("register invocation has no result", origin.loc)
                s.put(call.function, args[0])
            else:
                result = s.call(call.function, *args)
                if call.mixer_width is not None:
                    s.set(self.ticket, result)
                    assert self.tiles.control
                    s.set(self.x, self.tiles.control.geometry.activation(call.mixer_width, self.core))
                if call.check_status:
                    with s.when(result):
                        s.ret(result)
            if call.fence:
                s.put(Reg.FENCE, 0)


def lower_engines(tiles: TileIR, s: Streams, machine: MachineInstance,
                  req: Requirements, p: SchedulePolicy,
                  protocols: Protocols = DEFAULT_PROTOCOLS) -> EngineIR:
    plan = tiles.control
    assert plan
    g, t = plan.geometry.physical, plan.target
    boot(s)
    for family in protocols.families:
        if family.steps & plan.steps:
            family.emit(s, tiles, machine, p)
    for entry in plan.entries:
        _Control(s, tiles, entry, machine.core)
    with s.function("request", result=32):
        past = s.read(2, host=True)
        count = s.read(3, host=True)
        flags = s.read(4, host=True)
        with s.loop(4) as i:
            s.mailbox(i, 0)
        guard(s, req)
        invalid = (count.eq(0) | (count > t.request) | (past > t.context-count)
                   | (flags > 7) | (((flags>>2)&1) & ((flags&1).eq(0) | (count>4))))
        with s.when(invalid):
            s.ret(2)
        with s.loop(count) as i:
            token = s.read(512, i, host=True)
            with s.when(token >= g.vocab):
                s.ret(4)
        result = s.let(0)
        with s.when(count.eq(1) & (flags & 1)):
            s.set(result, s.call("single", past, count, flags))
        with s.otherwise():
            s.set(result, s.call("many", past, count, flags))
        s.put(Reg.FENCE, 0)
        s.ret(result)
    return s.graph()
