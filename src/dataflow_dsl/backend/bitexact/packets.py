"""Decoded special-VPU packets. Numbers in this file are physical ABI fields."""
from __future__ import annotations

from dataclasses import dataclass

from ...ir.cmd import Reg
from ...ir.vpu import FixedPoint, Maximum, MaxMode, P, Quant, QuantDst, R1, RW, Vec
from ...machine import VpuMicroFeatures, instructions
from ...quantization import DynamicInt, Scale


@dataclass(frozen=True, slots=True)
class Commit:
    """One CPU write and the source record associated with it by the emitter."""
    pc: int
    reg: Reg
    word: int
    origin: object = None

    def __str__(self) -> str:
        where = "" if self.origin is None else f" from {self.origin}"
        return f"write #{self.pc} {self.reg.name}=0x{self.word:08x}{where}"


@dataclass(frozen=True, slots=True)
class Window:
    cmd: Commit
    ctx: int
    base: int
    n: int
    m: int
    wait: int
    src: int
    need: int
    scale: int = 0
    mode: int = 0
    blk: int = 0
    segment: bool = False
    repeat: int = 1

    @classmethod
    def decode(cls, cmd: Commit, span: int, lanes: int) -> Window:
        word = cmd.word
        base = span & 8191
        n = (span >> 13 & 8191) + 1
        m = (span >> 26 & 7) + 1
        if m > lanes or span >> 29:
            raise ValueError(f"invalid range word {span:#x} for {lanes} lanes")
        if cmd.reg == Reg.ACT:
            win = cls(cmd, word & 7, base, n, m, word >> 3 & 3, word >> 5 & 3, word >> 7 & 255,
                      word >> 15 & 3, word >> 17 & 3, word >> 25 & 15)
            if win.ctx >= 6 or word & 0xe1f80000 or (win.wait and win.src == 3):
                raise ValueError("invalid ActBuf command")
        else:
            win = cls(cmd, word & 3, base, n, m, word >> 2 & 3, word >> 4 & 1, word >> 5 & 255,
                      segment=bool(word & 8192), repeat=1 + (word >> 14))
            if win.ctx == 3 or base + n > 8192 or win.repeat > 256:
                raise ValueError("invalid MetaBuf command")
        if win.wait == 3:
            raise ValueError("invalid PUSH dependency")
        return win

    def ready(self, done: list[int]) -> bool:
        if self.wait == 0:
            return True
        # Atomic instructions: a CHASE consumer may also run after completion.
        distance = (self.need - done[self.src]) & 255
        if distance == 128:
            raise ValueError("ambiguous 8-bit ticket distance")
        return distance == 0 or distance > 128


@dataclass(frozen=True, slots=True)
class Multiply:
    cmd: Commit
    k: int
    n: int
    m: int
    int8: bool
    axpy: bool

    @classmethod
    def decode(cls, cmd: Commit, kn: int, lanes: int) -> Multiply:
        k, n = kn & 65535, kn >> 16
        m = (cmd.word & 255) + 1
        kind = (cmd.word >> 9) & 7
        axpy = bool(cmd.word & 256)
        if not k or not n or m > lanes or kind > 1:
            raise ValueError(f"invalid GEMM {k}x{n} with {m} lanes")
        # GEMM queues encode up to 512 beats at 4 INT4 or 2 INT8 columns.
        width = 1024 if kind else 2048
        if (axpy and (not kind or n != 128 or k > 256)) or (not axpy and (k % 64 or n > width)):
            raise ValueError(f"unsupported {'AXPY' if axpy else 'DOT'} shape {k}x{n}")
        return cls(cmd, k, n, m, bool(kind), axpy)


@dataclass(frozen=True, slots=True)
class Flash:
    base: int
    repeat: int
    causal: bool
    last: bool
    dim: int

    def visible(self, lane: int, n: int) -> int:
        return max(0, min(n, self.base + (lane if self.causal else 0)))


@dataclass(frozen=True, slots=True)
class Load:
    base: int
    n: int


@dataclass(frozen=True, slots=True)
class Heads:
    cores: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Barrier:
    mask: int


@dataclass(frozen=True, slots=True)
class Ring:
    mode: int
    lanes: int


type Instruction = Vec | Quant | Maximum | Flash | Load | Heads | Barrier | Ring


def decode_instruction(w: int, aux: int, *, reg: Reg = Reg.VPU,
                       vpu: VpuMicroFeatures = VpuMicroFeatures.signed_gelu()) -> Instruction:
    cls = instructions.command_class(vpu, reg, w)
    n = (w >> 14 & 2047) + 1
    if cls == 0:
        return vpu.decode_vec(w)[1]
    if cls == 1:
        if w & 1023:
            raise ValueError("reserved QUANT bits")
        v = w >> 27 & 3
        rule: DynamicInt | FixedPoint
        if v < 2:
            rule = DynamicInt(14 if v == 0 else 8, 64, Scale.AMP if w & 1024 else Scale.STEP)
        else:
            rule = FixedPoint(17 if v == 2 else 20)
        return Quant(n, rule, QuantDst(w >> 12 & 3), bool(w >> 26 & 1),
                     bool(w >> 25 & 1), bool(w >> 11 & 1))
    if cls == 2:
        mode = MaxMode(w >> 27 & 3)
        return Maximum(mode, (w >> 12 & 4095) + 1, P(w >> 24 & 3), w & 4095,
                       bool(w >> 26 & 1), aux if mode == MaxMode.ARGMAX else 0)
    if cls == 3:
        d = w >> 7 & 3
        if d == 3 or w & 127:
            raise ValueError("reserved FA encoding")
        return Flash(((w >> 17 & 1023) ^ 512) - 512, (w >> 9 & 255) + 1, bool(w >> 27 & 1),
                     bool(w >> 28 & 1), (256, 512, 128)[d])
    if cls == 4:
        if (w >> 27 & 3) == 1:
            return Heads((w & 4095, w >> 12 & 4095))
        if not (w >> 27 & 3):
            return Load(w & 4095, (w >> 15 & 2047) + 1)
    if cls == 5 and not (w & 0x1ffffc00):
        return Barrier(w & 1023)
    if cls == 6:
        return Ring(w >> 27 & 3, (w >> 25 & 3) + (w >> 22 & 4) + 1)
    raise ValueError(f"unknown VPU instruction {w:#x}")


@dataclass(frozen=True, slots=True)
class Issue:
    cmd: Commit
    m: int
    rw: RW
    r1: R1
    ins: Instruction

    @classmethod
    def decode(cls, cmd: Commit, regs: dict[Reg, int], lanes: int, vpu: VpuMicroFeatures) -> Issue:
        rw, r1, m = regs[Reg.RW], regs[Reg.R1], regs[Reg.MASK] + 1
        if m > lanes or rw >> 26 or r1 >> 13:
            raise ValueError("invalid VPU mask or VRF configuration")
        return cls(cmd, m, RW(rw & 4095, rw >> 12 & 4095, bool(rw >> 24 & 1), bool(rw >> 25 & 1)),
                   R1(r1 & 4095, bool(r1 >> 12 & 1)),
                   decode_instruction(cmd.word, regs[Reg.AUX], reg=cmd.reg, vpu=vpu))
