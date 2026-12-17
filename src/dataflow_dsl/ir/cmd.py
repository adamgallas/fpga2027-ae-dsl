"""L3. Structured RV32 control with explicit, ordered device transactions.

An MMIO read is a statement. Expressions are pure: a backend can never
duplicate a read by substituting an operand twice. Host registers are
separate from accelerator registers, which are word offsets from CMD_BASE.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from typing import TYPE_CHECKING
from collections.abc import Iterator
import re

from .expr import Expr, Facts, key
from .nodes import SourceSpan

if TYPE_CHECKING:
    from ..compiler.image import ImageLayoutPlan
    from ..machine import MachineInstance


class Reg(IntEnum):
    RD_ROUTE = 0
    RD_LO = 1
    RD_HI = 2
    RD_LEN = 3
    WR_ROUTE = 4
    WR_LO = 5
    WR_HI = 6
    WR_LEN = 7
    FENCE = 8
    ARGMAX = 10
    RESULT = 11
    PARAMS = 15
    KN = 64
    GEMM = 65
    ACT_RANGE = 80
    ACT = 81
    META_RANGE = 112
    META = 113
    MASK = 128
    RW = 129
    R1 = 130
    AUX = 131
    VPU = 132
    GDN = 133
    CLEAR = 134
    MOE = 144
    VEC_WIDE = 256  # virtual port outside the 256-word hardware MMIO bank
    MOE_STATUS = -8192
    MOE_COUNT = -8191
    TABLE = 8192


class Kind(IntEnum):
    RAW = 0
    WPACK = 1
    KPACK = 2
    ACT = 3
    META = 4
    STATE = 5


class Slot(Enum):
    LD = auto()
    VW0 = auto()
    VW1 = auto()
    WIDE = auto()
    NARROW = auto()
    VS = auto()
    RD_HI = auto()
    WR_HI = auto()
    STATE_LEFT = auto()
    STATE_ADDR = auto()
    PENDING = auto()
    LAST_ROWS = auto()
    RESIDUAL = auto()
    LAST_BASE = auto()


@dataclass(frozen=True, slots=True)
class Origin:
    kernel: str
    ids: tuple[str, ...] = ()
    loc: SourceSpan | None = None
    task: str = ""
    pc: int = -1

    def __str__(self) -> str:
        source = f" ({self.loc})" if self.loc else ""
        return f"{self.kernel}/{self.task}#{self.pc}{source}"


@dataclass(frozen=True, slots=True, eq=False)
class Index:
    """A signed mathematical subexpression from L0, with its use-site facts."""
    expr: Expr
    facts: Facts
    bindings: tuple[tuple[str, str], ...]

    def __eq__(self, other: object) -> bool:
        # Expr.__eq__ constructs a symbolic predicate. The sticky pass
        # compares expression structure instead of evaluating predicates.
        return (isinstance(other, Index) and self.bindings == other.bindings
                and key(self.expr) == key(other.expr))

    def __hash__(self) -> int:
        return hash((self.bindings, key(self.expr)))


@dataclass(frozen=True, slots=True)
class Word:
    op: str
    args: tuple[Word, ...] = ()
    bits: int = 32
    data: str | int | Slot | Index = 0

    def __post_init__(self) -> None:
        if self.bits not in (32, 64):
            raise ValueError("expected a 32- or 64-bit unsigned register")
        if self.op in ("var", "call") and not identifier(str(self.data)):
            raise ValueError(f"invalid identifier {self.data!r}")

    def __bool__(self) -> bool:
        raise TypeError("a command expression must use structured control")

    def __add__(self, other: Value) -> Word:
        return binary("+", self, other)

    def __radd__(self, other: Value) -> Word:
        return self + other

    def __sub__(self, other: Value) -> Word:
        return binary("-", self, other)

    def __rsub__(self, other: Value) -> Word:
        return binary("-", other, self)

    def __mul__(self, other: Value) -> Word:
        return binary("*", self, other)

    def __rmul__(self, other: Value) -> Word:
        return self * other

    def __floordiv__(self, other: Value) -> Word:
        return binary("/", self, other)

    def __mod__(self, other: Value) -> Word:
        return binary("%", self, other)

    def __lshift__(self, other: Value) -> Word:
        return binary("<<", self, other)

    def __rshift__(self, other: Value) -> Word:
        return binary(">>", self, other)

    def __and__(self, other: Value) -> Word:
        return binary("&", self, other)

    def __rand__(self, other: Value) -> Word:
        return self & other

    def __or__(self, other: Value) -> Word:
        return binary("|", self, other)

    def __ror__(self, other: Value) -> Word:
        return self | other

    def eq(self, other: Value) -> Word:
        return binary("==", self, other)

    def ne(self, other: Value) -> Word:
        return binary("!=", self, other)

    def __lt__(self, other: Value) -> Word:
        return binary("<", self, other)

    def __le__(self, other: Value) -> Word:
        return binary("<=", self, other)

    def __gt__(self, other: Value) -> Word:
        return binary(">", self, other)

    def __ge__(self, other: Value) -> Word:
        return binary(">=", self, other)

    def cast(self, bits: int) -> Word:
        return self if bits == self.bits else Word("cast", (self,), bits)


type Value = int | Word


def identifier(name: str) -> bool:
    return re.fullmatch("[a-zA-Z][a-zA-Z_0-9]*", name) is not None


def val(x: Value) -> Word:
    if isinstance(x, Word):
        return x
    if not isinstance(x, int) or not 0 <= x < (1 << 64):
        raise ValueError(f"unsigned immediate out of range {x}")
    return Word("imm", bits=32 if x <= 0xffffffff else 64, data=int(x))


def binary(op: str, x: Value, y: Value) -> Word:
    a, b = val(x), val(y)
    if op in ("<<", ">>") and b.op == "imm" and int(str(b.data)) >= a.bits:
        raise ValueError("out-of-range shift")
    width = a.bits if op in ("<<", ">>") else max(a.bits, b.bits)
    if op in ("==", "!=", "<", ">", "<=", ">="):
        width = 32
    elif b.op == "imm" and ((op in ("+", "-", "|", "<<", ">>") and b.data == 0)
                            or (op in ("*", "/") and b.data == 1)):
        return a.cast(width)
    return Word(op, (a, b), width)


def choose(condition: Value, yes: Value, no: Value) -> Word:
    a, b = val(yes), val(no)
    return Word("select", (val(condition), a, b), max(a.bits, b.bits))


def minimum(x: Value, y: Value) -> Word:
    return choose(val(x) < y, x, y)


@dataclass(frozen=True, slots=True)
class HwCmd:
    reg: Reg
    value: Word
    origin: Origin


@dataclass(frozen=True, slots=True)
class Read:
    dest: Word
    base: int
    offset: Word
    host: bool = False


@dataclass(frozen=True, slots=True)
class Mailbox:
    index: Word
    value: Word


@dataclass(frozen=True, slots=True)
class Let:
    dest: Word
    value: Word
    declare: bool = True


@dataclass(frozen=True, slots=True)
class Call:
    name: str
    args: tuple[Word, ...]
    result: Word | None
    origin: Origin


@dataclass(frozen=True, slots=True)
class Return:
    value: Word


class Axis(Enum):
    LOCAL = auto()
    LAYER = auto()
    VOCAB = auto()


@dataclass(frozen=True, slots=True)
class For:
    var: Word
    begin: Word
    end: Word
    step: Word
    body: Block
    axis: Axis = Axis.LOCAL


@dataclass(frozen=True, slots=True)
class If:
    condition: Word
    yes: Block
    no: Block = ()


@dataclass(frozen=True, slots=True)
class While:
    condition: Word
    body: Block


@dataclass(frozen=True, slots=True)
class WindowRef:
    """An L2 reorderable basic block. Must be eliminated before L3."""
    index: int


type Statement = WindowRef | HwCmd | Read | Mailbox | Let | Call | Return | For | If | While
type Block = tuple[Statement, ...]


def walk(body: Block) -> Iterator[Statement]:
    for node in body:
        yield node
        if isinstance(node, (For, While)):
            yield from walk(node.body)
        elif isinstance(node, If):
            yield from walk(node.yes)
            yield from walk(node.no)


@dataclass(frozen=True, slots=True)
class Func:
    name: str
    args: tuple[Word, ...]
    body: Block
    result_bits: int = 0
    inline: bool = False

    def __post_init__(self) -> None:
        if not identifier(self.name) or self.result_bits not in (0, 32, 64):
            raise ValueError("invalid command procedure signature")


@dataclass(frozen=True, slots=True)
class CmdIR:
    functions: tuple[Func, ...]
    layout: ImageLayoutPlan
    machine: MachineInstance
    slots: tuple[Word, ...]
    requirements: int
    defines: tuple[tuple[str, int], ...] = ()
    entry: str = "request"

    def function(self, name: str) -> Func:
        return next(f for f in self.functions if f.name == name)

    def commands(self) -> Iterator[HwCmd]:
        for f in self.functions:
            for n in walk(f.body):
                if isinstance(n, HwCmd):
                    yield n
