"""Local algebra for unsigned CPU words. Device reads never enter these trees."""
from __future__ import annotations

from dataclasses import replace
import operator
from collections.abc import Callable

from ..ir.cmd import (
    Block, Call, For, HwCmd, If, Index, Let, Mailbox, Read, Return, Statement, While, Word, walk,
)
from ..ir.expr import free_symbols

_OPS: dict[str, Callable[[int, int], int]] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.floordiv,
    "%": operator.mod, "<<": operator.lshift, ">>": operator.rshift,
    "&": operator.and_, "|": operator.or_, "==": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}
_BOOL = {"==", "!=", "<", "<=", ">", ">="}


def _bit(x: Word) -> bool:
    if x.op in _BOOL:
        return True
    if x.op in ("&", "|"):
        test = any if x.op == "&" else all
        return test(_bit(v) for v in x.args)
    if x.op == ">>" and x.args[1].op == "imm":
        v, shift = x.args
        if v.op == "&" and isinstance(shift.data, int):
            return any(k.op == "imm" and isinstance(k.data, int) and k.data >> shift.data <= 1
                       for k in v.args)
    return x.op == "imm" and x.data in (0, 1)


def fold(x: Word) -> Word:
    """Preserve width, wraparound and lazy evaluation, including guarded divisors."""
    def imm(value: int) -> Word:
        return Word("imm", bits=x.bits, data=value & ((1 << x.bits) - 1))

    op = x.op
    if op == "index" and isinstance(x.data, Index):
        expr = x.data.expr
        if expr.op == "const" and isinstance(expr.literal, int) and 0 <= expr.literal < 1 << x.bits:
            return imm(expr.literal)
        if not x.args:
            used = free_symbols(expr)
            bindings = tuple(b for b in x.data.bindings if b[0] in used)
            return replace(x, data=replace(x.data, bindings=bindings))
    if not x.args:
        return x
    a = fold(x.args[0])
    if op == "select" and a.op == "imm":
        return fold(x.args[1 if a.data else 2].cast(x.bits))
    args = (a, *(fold(arg) for arg in x.args[1:]))
    if op == "cast" and a.op == "imm" and isinstance(a.data, int):
        return imm(a.data)
    if op in _OPS:
        b = args[1]
        if a.op == b.op == "imm":
            assert isinstance(a.data, int) and isinstance(b.data, int)
            if not ((op in ("/", "%") and b.data == 0) or
                    (op in ("<<", ">>") and b.data >= a.bits)):
                return imm(_OPS[op](a.data, b.data))
        for v, k in ((a, b), (b, a)):
            if k.op != "imm":
                continue
            if op in ("&", "*") and k.data == 0:
                return imm(0)
            if ((op in ("+", "|") and k.data == 0) or (op == "*" and k.data == 1)
                    or (op == "&" and k.data == 1 and _bit(v))):
                return v.cast(x.bits)
        if op == "-" and a.op == "+" and a.bits == x.bits and b.op in ("var", "slot"):
            left, right = a.args
            if left == b or right == b:
                return (right if left == b else left).cast(x.bits)
    return replace(x, args=args)


def references(x: Word) -> frozenset[Word]:
    if x.op in ("var", "slot"):
        return frozenset((x,))
    if x.op == "index" and not x.args and isinstance(x.data, Index):
        # A nominal Index binding stores a name, with width supplied by
        # its lexical scope. Both widths must invalidate a cached value.
        return frozenset(Word("var", bits=bits, data=name) for _, name in x.data.bindings
                         for bits in (32, 64))
    return frozenset().union(*(references(a) for a in x.args))


def _expressions(node: Statement) -> tuple[Word, ...]:
    if isinstance(node, (HwCmd, Return, Let)):
        return (node.value,)
    if isinstance(node, (If, While)):
        return (node.condition,)
    if isinstance(node, For):
        return (node.begin, node.end, node.step)
    if isinstance(node, Read):
        return (node.offset,)
    if isinstance(node, Mailbox):
        return (node.index, node.value)
    if isinstance(node, Call):
        return node.args
    return ()


def simplify(body: Block) -> Block:
    def rewrite(node: Statement) -> Statement:
        if isinstance(node, (HwCmd, Return, Let)):
            return replace(node, value=fold(node.value))
        if isinstance(node, If):
            return replace(node, condition=fold(node.condition), yes=visit(node.yes), no=visit(node.no))
        if isinstance(node, While):
            return replace(node, condition=fold(node.condition), body=visit(node.body))
        if isinstance(node, For):
            return replace(node, begin=fold(node.begin), end=fold(node.end),
                           step=fold(node.step), body=visit(node.body))
        if isinstance(node, Read):
            return replace(node, offset=fold(node.offset))
        if isinstance(node, Mailbox):
            return replace(node, index=fold(node.index), value=fold(node.value))
        if isinstance(node, Call):
            return replace(node, args=tuple(map(fold, node.args)))
        return node

    def visit(nodes: Block) -> Block:
        return tuple(map(rewrite, nodes))

    folded = visit(body)
    # Host request data is immutable during one invocation. Accelerator
    # reads (including ready/count polls) and all stores are observable.
    used = {ref for n in walk(folded) for x in _expressions(n) for ref in references(x)}
    used.update(n.dest for n in walk(folded) if isinstance(n, Let) and not n.declare)

    def prune(nodes: Block) -> Block:
        result = []
        for n in nodes:
            if isinstance(n, Read) and n.host and n.dest not in used and n.offset.op == "imm":
                continue
            if isinstance(n, Let) and n.declare and n.dest not in used and n.value.op in ("var", "imm", "slot"):
                continue
            if isinstance(n, (While, For)):
                n = replace(n, body=prune(n.body))
            if isinstance(n, If):
                n = replace(n, yes=prune(n.yes), no=prune(n.no))
            result.append(n)
        return tuple(result)

    return prune(folded)
