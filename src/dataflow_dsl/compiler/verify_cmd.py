"""The command boundary must be executable without any backend repairs."""
from __future__ import annotations

from ..backend.errors import LoweringError
from ..ir.cmd import (
    Block, Call, CmdIR, For, Func, HwCmd, If, Index, Let, Mailbox, Read, Reg, Return, Slot,
    While, Word, walk,
)
from ..ir.expr import free_symbols


def verify_commands(cmd: CmdIR, *, entry_signature: tuple[tuple[int, ...], int] = ((), 32)) -> None:
    """Validate scope, call order, return values and the purity of scalar expressions."""
    slots = {x.data: x.bits for x in cmd.slots if x.op == "slot" and isinstance(x.data, Slot)}
    if len(slots) != len(cmd.slots):
        raise LoweringError("invalid or duplicate machine slot")
    if cmd.requirements & ~cmd.machine.mask:
        raise LoweringError("unavailable machine capability")
    if cmd.machine.vpu.template_id_bits == 4 and any(n.reg == Reg.VEC_WIDE for n in cmd.commands()):
        raise LoweringError("wide VEC port is unavailable on the deployed ABI")
    bound: dict[str, Func] = {}
    pure: set[str] = set()
    for f in cmd.functions:
        if f.name in bound:
            raise LoweringError(f"duplicate procedure {f.name}")
        _verify(f, bound, slots, pure)
        bound[f.name] = f
        if all(isinstance(n, (Let, If, Return)) and (not isinstance(n, Let) or n.dest.op != "slot")
               for n in walk(f.body)):
            pure.add(f.name)
    for name, (args, bits) in (("init", ((), 0)), (cmd.entry, entry_signature)):
        if (name not in bound or tuple(x.bits for x in bound[name].args) != args
                or bound[name].result_bits != bits):
            raise LoweringError(f"missing firmware entry or incorrect ABI for {name}")


def _verify(f: Func, bound: dict[str, Func], slots: dict[Slot, int], pure: set[str]) -> None:
    def require(valid: bool, detail: str) -> None:
        if not valid:
            raise LoweringError(f"{f.name}: {detail}")

    def callee(name: str, args: tuple[Word, ...], width: int) -> None:
        require(name in bound, f"unbound/recursive call {name}")
        target = bound[name]
        require(len(args) == len(target.args) and target.result_bits == width,
                f"incorrect signature for {name}")
        for expr, arg in zip(args, target.args, strict=True):
            require(expr.bits <= arg.bits, f"implicit narrowing of argument {arg.data} to {name}")

    def check(x: Word, scope: dict[str, int]) -> None:
        for operand in x.args:
            check(operand, scope)
        op, data = x.op, x.data
        if op == "var":
            require(scope.get(str(data)) == x.bits, f"unbound scalar {data}")
        elif op == "slot":
            require(isinstance(data, Slot) and slots.get(data) == x.bits, f"unbound slot {data}")
        elif op == "imm":
            require(isinstance(data, int) and 0 <= data < (1 << x.bits), "constant out of range")
        elif op == "index":
            if not isinstance(data, Index):
                raise LoweringError("missing mathematical index")
            require(free_symbols(data.expr) <= dict(data.bindings).keys(), "unbound semantic index")
            if x.args:
                require(len(x.args) == len(data.bindings), "index argument mismatch")
            else:
                require(all(v in scope for _, v in data.bindings), "index captures expired scalar")
        elif op == "call":
            callee(str(data), x.args, x.bits)
            require(data in pure, "side-effecting call inside a scalar expression")
        elif op in ("cast", "select"):
            require(len(x.args) == (1 if op == "cast" else 3), f"invalid {op}")
        else:
            require(op in ("+", "-", "*", "/", "%", ">>", "<<", "&", "|",
                           "==", "!=", "<", "<=", ">", ">=") and len(x.args) == 2,
                    f"unsupported scalar operation {op}")
            if op in ("%", "/"):
                require(x.args[1].op != "imm" or x.args[1].data != 0, "division by zero")

    def declare(x: Word, scope: dict[str, int]) -> None:
        name = str(x.data)
        require(x.op == "var" and name not in scope and name not in ("ctx", "cmd"), f"duplicate scalar {name}")
        scope[name] = x.bits

    def body(nodes: Block, scope: dict[str, int]) -> bool:
        returned = False
        for n in nodes:
            require(not returned, "unreachable command after return")
            if isinstance(n, HwCmd):
                require(n.value.bits == 32 and (0 <= n.reg < 256 or n.reg == Reg.VEC_WIDE),
                        "invalid 32-bit configuration write")
                check(n.value, scope)
            elif isinstance(n, Read):
                check(n.offset, scope)
                declare(n.dest, scope)
            elif isinstance(n, Let):
                check(n.value, scope)
                if n.declare:
                    declare(n.dest, scope)
                else:
                    require(n.dest.op in ("var", "slot"), "assignment to an expression")
                    check(n.dest, scope)
                require(n.dest.bits >= n.value.bits, "implicit narrowing in assignment")
            elif isinstance(n, Call):
                for a in n.args:
                    check(a, scope)
                callee(n.name, n.args, 0 if n.result is None else n.result.bits)
                if n.result is not None:
                    declare(n.result, scope)
            elif isinstance(n, Mailbox):
                check(n.index, scope)
                check(n.value, scope)
            elif isinstance(n, Return):
                check(n.value, scope)
                require(f.result_bits >= n.value.bits, "return type mismatch")
                returned = True
            elif isinstance(n, If):
                check(n.condition, scope)
                yes = body(n.yes, scope.copy())
                no = body(n.no, scope.copy())
                returned = yes and no
            elif isinstance(n, While):
                check(n.condition, scope)
                body(n.body, scope.copy())
            elif isinstance(n, For):
                nested = scope.copy()
                for x in (n.begin, n.end, n.step):
                    check(x, scope)
                require(n.step.op != "imm" or n.step.data != 0, "non-progressing loop")
                declare(n.var, nested)
                body(n.body, nested)
            else:
                raise LoweringError(f"unresolved issue node {n}")
        return returned

    scope: dict[str, int] = {}
    for arg in f.args:
        declare(arg, scope)
    returns = body(f.body, scope)
    require(f.result_bits == 0 or returns, "missing return")
