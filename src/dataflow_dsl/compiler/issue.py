"""Pass 6. Issue ready producers first, preserve queue order, assign static PCs."""
from __future__ import annotations

from dataclasses import replace
from collections.abc import Iterator

from ..backend.errors import LoweringError
from ..ir.cmd import (
    Block, Call, CmdIR, For, Func, HwCmd, If, Let, Read, Reg, Return, Statement, While, WindowRef, Word, walk,
)
from ..ir.engine import EngineIR, Queue, Window, queue
from ..machine import MachineInstance, Requirements
from ..machine.core import ACT_RANGE_ELEMENTS
from .image import ImageLayoutPlan
from .policy import SchedulePolicy
from .scalar import references, simplify
from .verify_cmd import verify_commands


def order(window: Window, dot_limit: int, *, hoist: bool = True) -> tuple[int, ...]:
    """List scheduling on queue heads. Never advance an unbackpressured producer past capacity."""
    bundles = window.bundles
    deps = window.dependencies()
    for b in bundles:
        if not b.commands or min(b.takes_dot, b.produces_dot) < 0:
            raise LoweringError("empty issue bundle or invalid DOT credit")
        if any(j < 0 or j >= len(bundles) for j in b.after):
            raise LoweringError("dependency outside issue window")
    pending = set(range(len(bundles)))
    done: set[int] = set()
    credit = 0
    result = []
    while pending:
        ready = [i for i in sorted(pending) if deps[i] <= done
                 and credit + bundles[i].produces_dot <= dot_limit]
        if not ready:
            raise LoweringError(f"cyclic issue dependencies or DOT overflow, waiting {sorted(pending)}")
        def priority(i: int) -> tuple[int, int]:
            q = bundles[i].queues
            return (0 if Queue.READ in q else 1 if Queue.GEMM in q else 2 if Queue.VPU in q else 3, i)
        pick = min(ready, key=priority) if hoist else ready[0]
        pending.remove(pick)
        done.add(pick)
        result.append(pick)
        credit += bundles[pick].produces_dot - bundles[pick].takes_dot
    if credit:
        raise LoweringError(f"DOT imbalance in issue window ({credit:+d} beats)")
    return tuple(result)


_STICKY = {Reg.RD_ROUTE, Reg.WR_ROUTE, Reg.RD_HI, Reg.WR_HI, Reg.MASK, Reg.RW, Reg.R1,
           Reg.AUX, Reg.ACT_RANGE, Reg.META_RANGE, Reg.KN}


def schedule(graph: EngineIR, layout: ImageLayoutPlan, machine: MachineInstance,
             requirements: Requirements, policy: SchedulePolicy,
             defines: tuple[tuple[str, int], ...] = ()) -> CmdIR:
    machine.require(requirements)
    if requirements.act_elements > ACT_RANGE_ELEMENTS:
        raise LoweringError("ActBuf capacity exceeds the 13-bit ACT_RANGE encoding")
    if layout["DDR_END"] > (1 << machine.core.mem_addr_bits):
        raise LoweringError("DMA image does not fit machine address space")
    def expand(block: Block) -> Iterator[Statement]:
        for node in block:
            if isinstance(node, WindowRef):
                win = graph.windows[node.index]
                for i in order(win, machine.core.dot_beats, hoist=policy.hoist):
                    yield from expand(win.bundles[i].commands)
            elif isinstance(node, (For, While)):
                yield replace(node, body=tuple(expand(node.body)))
            elif isinstance(node, If):
                yield replace(node, yes=tuple(expand(node.yes)), no=tuple(expand(node.no)))
            else:
                yield node

    funcs = tuple(replace(f, body=tuple(expand(f.body))) for f in graph.functions)
    raw = CmdIR(funcs, layout, machine, graph.slots, requirements.mask, defines)
    # Never legalize an ill-formed graph by deleting a malformed expression.
    verify_commands(raw)
    cmd = replace(raw, functions=optimize(funcs, sticky=policy.sticky, licm=policy.licm))
    verify_commands(cmd)
    return cmd


type _State = dict[Reg, Word]
type _Writes = tuple[set[Reg], set[Word]]


def _lower_bound(x: Word, constants: dict[Word, int]) -> int:
    """Unsigned lower bound, including dynamic choices of static trip counts."""
    if x.op == "imm" and isinstance(x.data, int):
        return x.data
    if x.op == "select":
        return min(_lower_bound(x.args[1], constants), _lower_bound(x.args[2], constants))
    return constants.get(x, 0)


def optimize(functions: tuple[Func, ...], *, sticky: bool, licm: bool = True) -> tuple[Func, ...]:
    """Forward must-analysis on the expanded, acyclic call graph.

    A retained expression denotes the value at its last write. Any assignment
    to a referenced variable or slot invalidates it. Calls may only affect the
    caller's slots and device registers. Unknown trip counts include zero.
    """
    pc = 0
    effects: dict[str, _Writes] = {}

    def writes(body: Block) -> _Writes:
        regs: set[Reg] = set()
        changes: set[Word] = set()
        for n in walk(body):
            if isinstance(n, HwCmd):
                regs.add(n.reg)
            elif isinstance(n, (Read, Let)):
                changes.add(n.dest)
            elif isinstance(n, For):
                changes.add(n.var)
            elif isinstance(n, Call):
                r, v = effects[n.name]
                regs.update(r)
                changes.update(v)
                if n.result is not None:
                    changes.add(n.result)
        return regs, changes

    def candidates(loop: For, changed: set[Word]) -> dict[Reg, HwCmd]:
        # A queue snapshots its configuration at commit. Only consider a
        # direct, unconditional first write before any use on that queue,
        # including uses hidden in a branch or an outlined procedure.
        seen: set[Queue] = set()
        moves: dict[Reg, HwCmd] = {}
        for node in loop.body:
            if isinstance(node, (For, While)) or any(isinstance(k, Return) for k in walk((node,))):
                break
            if (isinstance(node, HwCmd) and node.reg in _STICKY and queue(node.reg) not in seen
                    and not _calls(node.value) and not references(node.value) & changed):
                moves[node.reg] = node
            regs, _ = writes((node,))
            seen.update(queue(r) for r in regs)
        return moves

    def invalidate(state: _State, regs: set[Reg], modified: set[Word]) -> _State:
        return {r: x for r, x in state.items() if r not in regs and not references(x) & modified}

    def issue(body: Block, state: _State) -> tuple[Block, _State, bool]:
        nonlocal pc
        out: list[Statement] = []
        local: set[Word] = set()
        bounds: dict[Word, int] = {}
        falls_through = True
        for n in body:
            if isinstance(n, HwCmd):
                if sticky and n.reg in _STICKY:
                    if state.get(n.reg) == n.value:
                        continue
                    # A pure expression call can still read implicit slots.
                    if _calls(n.value):
                        state.pop(n.reg, None)
                    else:
                        state[n.reg] = n.value
                n = replace(n, origin=replace(n.origin, pc=pc))
                pc += 1
            elif isinstance(n, Let):
                if n.declare:
                    local.add(n.dest)
                    if n.dest not in assigned:
                        bounds[n.dest] = _lower_bound(n.value, bounds)
                else:
                    state = invalidate(state, set(), {n.dest})
            elif isinstance(n, Call):
                state = invalidate(state, *effects[n.name])
                if n.result is not None:
                    local.add(n.result)
            elif isinstance(n, Read):
                local.add(n.dest)
            elif isinstance(n, Return):
                falls_through = False
            elif isinstance(n, If):
                yes, a, live_a = issue(n.yes, state.copy())
                no, b, live_b = issue(n.no, state.copy())
                falls_through = live_a or live_b
                if live_a and live_b:
                    state = {r: x for r, x in a.items() if b.get(r) == x}
                else:
                    state = a if live_a else b
                n = replace(n, yes=yes, no=no)
            elif isinstance(n, (For, While)):
                # Only facts valid at entry AND along every backedge reach
                # the loop header. Rewriting the same invariant is harmless.
                _, updated = writes(n.body)
                moves: dict[Reg, HwCmd] = {}
                if (sticky and licm and isinstance(n, For) and n.begin.op == "imm"
                        and isinstance(n.begin.data, int) and n.begin.data < _lower_bound(n.end, bounds)):
                    moves = candidates(n, updated | {n.var})
                clobber: set[Reg] = set()
                for k in walk(n.body):
                    if isinstance(k, HwCmd):
                        if k.reg in moves and moves[k.reg].value != k.value:
                            del moves[k.reg]
                        if state.get(k.reg) != k.value:
                            clobber.add(k.reg)
                    elif isinstance(k, Call):
                        clobber.update(effects[k.name][0])
                        for reg in effects[k.name][0]:
                            moves.pop(reg, None)
                state = invalidate(state, clobber, updated)
                if moves:
                    prefix, state, _ = issue(tuple(moves.values()), state)
                    out.extend(prefix)
                nested, _, _ = issue(n.body, state.copy())
                n = replace(n, body=nested)
            out.append(n)
        return tuple(out), invalidate(state, set(), local), falls_through

    result = []
    for f in functions:
        assigned = {n.dest for n in walk(f.body) if isinstance(n, Let) and not n.declare}
        body, _, _ = issue(simplify(f.body), {})
        regs, changed = writes(body)
        effects[f.name] = regs, {x for x in changed if x.op == "slot"}
        result.append(replace(f, body=body))
    return tuple(result)


def _calls(x: Word) -> bool:
    return x.op == "call" or any(_calls(a) for a in x.args)
