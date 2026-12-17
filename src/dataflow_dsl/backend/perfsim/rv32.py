"""Optional issue-time replay of the linked accelerator CPU RV32I image.

Replay checks the entire transaction stream supplied by the CmdIR interpreter.
Direct execution drives a device from machine instructions alone, including
reads of dynamically populated mapping tables. Both collect CPU issue times.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from struct import unpack_from

from ...ir.cmd import Origin
from ..interpreter import Device, Transaction

_RAM = 0x80000000
_HOST = 0xf0002000
_CMD = 0xf0008000
_MASK = (1 << 32) - 1


def _signed(x: int, bits: int = 32) -> int:
    sign = 1 << (bits-1)
    return (x ^ sign) - sign


@dataclass(frozen=True, slots=True)
class Issue(Transaction):
    pc: int = 0
    clocks: int = 0


@dataclass(frozen=True, slots=True)
class FirmwareRun:
    issued: tuple[Issue, ...]
    tail: int
    status: int
    mailboxes: tuple[int, ...]
    instructions: int

    @property
    def clocks(self) -> int:
        """CPU time with always-ready devices."""
        return self.tail + sum(i.clocks for i in self.issued)


class RV32:
    """VexRiscv small, RV32I, no bypass, iterative shifts and non-posted dBus.

    Starts at the reset vector only on construction. Each run resumes after
    HOST_DONE, preserving the prior firmware's registers, stack and .bss.
    """

    def __init__(self, binary: bytes, *, ram_bytes: int = 32768):
        if not binary or len(binary) > ram_bytes:
            raise ValueError("firmware image must fit in CPU RAM")
        self.mem = bytearray(ram_bytes)
        self.mem[:len(binary)] = binary
        self.pc = _RAM
        self.progress: dict[int, int] = {}
        self.regs = [0]*32

    def run(self, transactions: Iterable[Transaction], tokens: Sequence[int], *,
            past: int = 0, flags: int = 1, budget: int = 100_000_000) -> FirmwareRun:
        return self._request(transactions, None, tokens, past, flags, budget)

    def execute(self, device: Device, tokens: Sequence[int], *, past: int = 0, flags: int = 1,
                budget: int = 100_000_000) -> FirmwareRun:
        """Execute independently of the compiler, without an expected access stream.

        Device lifecycle and host-side state belong to the caller. Keep the same
        CPU and device for successive requests so RAM and tickets are preserved.
        """
        return self._request(None, device, tokens, past, flags, budget)

    def _request(self, transactions: Iterable[Transaction] | None, device: Device | None,
                 tokens: Sequence[int], past: int, flags: int, budget: int) -> FirmwareRun:
        host = {1: 1, 2: past, 3: len(tokens), 4: flags}
        host.update({512+i: token for i, token in enumerate(tokens)})
        boxes = [0]*4
        ops = iter(transactions) if transactions is not None else None
        issued: list[Issue] = []
        regs, mem, pc = self.regs, self.mem, self.pc
        ready = [0]*32
        sent = 0
        now = 4
        for step in range(1, budget+1):
            if pc & 3 or not _RAM <= pc <= _RAM + len(mem)-4:
                raise ValueError(f"invalid instruction PC {pc:#x}")
            word, = unpack_from("<I", mem, pc-_RAM)
            opcode = word & 127
            fn, rd = word >> 12 & 7, word >> 7 & 31
            a, b = word >> 15 & 31, word >> 20 & 31
            imm = _signed(word >> 20, 12)
            src1, src2 = regs[a], regs[b]
            if opcode not in (0x37, 0x17, 0x6f):
                now = max(now, ready[a])
            if opcode in (0x33, 0x23, 0x63):
                now = max(now, ready[b])
            next_pc = pc+4
            ticks, value = 1, 0
            if opcode in (0x37, 0x17):
                value = (word & 0xfffff000) + (pc if opcode == 0x17 else 0)
            elif opcode in (0x13, 0x33):
                if opcode == 0x13:
                    src2 = imm & _MASK
                elif word >> 25 not in (0, 32):
                    raise ValueError(f"unimplemented RV32 extension at {pc:#x}")
                if fn == 0:
                    value = src1-src2 if opcode == 0x33 and word >> 30 & 1 else src1+src2
                elif fn in (1, 5):
                    shift = src2 & 31
                    ticks = max(1, shift)
                    if fn == 1:
                        value = src1 << shift
                    else:
                        value = (_signed(src1) if word >> 30 & 1 else src1) >> shift
                elif fn == 2:
                    value = int(_signed(src1) < _signed(src2))
                elif fn == 3:
                    value = int(src1 < src2)
                elif fn == 4:
                    value = src1 ^ src2
                elif fn == 6:
                    value = src1 | src2
                else:
                    value = src1 & src2
            elif opcode in (0x63, 0x67, 0x6f):
                if opcode == 0x63:
                    if fn in (2, 3):
                        raise ValueError(f"invalid conditional branch at {pc:#x}")
                    same = src1 == src2
                    less = (_signed(src1) < _signed(src2)) if fn < 6 else (src1 < src2)
                    if (same if fn < 4 else less) != bool(fn & 1):
                        branch = ((word >> 31) << 12 | (rd & 1) << 11
                                  | (word >> 25 & 63) << 5 | rd & 30)
                        next_pc = pc + _signed(branch, 13)
                    rd = 0
                else:
                    value = next_pc
                    if opcode == 0x67:
                        next_pc = (src1 + imm) & ~1
                    else:
                        jump = ((word >> 31) << 20 | word & 0xff000 | (word >> 20 & 1) << 11
                                | (word >> 21 & 1023) << 1)
                        next_pc = pc + _signed(jump, 21)
                if next_pc != pc+4:
                    ticks += 4
            elif opcode in (0x03, 0x23):
                read = opcode == 0x03
                if not read:
                    imm = _signed((word >> 25) << 5 | rd, 12)
                    rd = 0
                addr = (src1 + imm) & _MASK
                size = 1 << (fn & 3)
                if fn > (5 if read else 2) or size > 4 or addr % size:
                    raise ValueError(f"invalid memory operation at {pc:#x}")
                ticks = 3
                off = addr - _RAM
                if 0 <= off <= len(mem)-size:
                    if read:
                        value = int.from_bytes(mem[off:off+size], "little", signed=fn < 4)
                    else:
                        mem[off:off+size] = src2.to_bytes(4, "little")[:size]
                elif size != 4:
                    raise ValueError(f"nonword MMIO at {pc:#x}")
                elif _HOST <= addr < _HOST + 4096:
                    index = (addr - _HOST)//4
                    if read and index in host:
                        value = host[index]
                        ticks += 2
                    elif not read and 8 <= index < 12:
                        boxes[index-8] = src2
                    elif not read and (0x2f <= index <= 0x3f or device is not None and 0x20 <= index <= 0x27):
                        # The DSL board ABI publishes its boot identity in the upper
                        # progress window. Handwritten firmware uses progress.h below it.
                        self.progress[index] = src2
                    elif not read and index == 5:
                        if ops is not None and next(ops, None) is not None:
                            raise ValueError("firmware reported done before the end of CmdIR")
                        self.pc = next_pc
                        return FirmwareRun(tuple(issued), now + 1 - sent, src2, tuple(boxes), step)
                    else:
                        raise ValueError(f"unexpected HOST access {addr:#x} at {pc:#x}")
                else:
                    reg = (addr - _CMD)//4
                    if device is not None:
                        origin = Origin("rv32", task=f"{pc:#x}", pc=len(issued))
                        if read:
                            value = device.read(reg)
                        else:
                            device.write(reg, src2, origin)
                            value = src2
                    else:
                        assert ops is not None
                        event = next(ops, None)
                        if (event is None or event.reg != reg or event.read != read
                                or (not read and event.value != src2)):
                            op = 'read' if read else f'write {src2:#x}'
                            raise ValueError(f"RV32 {pc:#x} MMIO #{len(issued)} {op} at {addr:#x} "
                                             f"disagrees with CmdIR {event}")
                        value, origin = event.value, event.origin
                    if read:
                        ticks += 2 if reg >= 8192 else 1
                    # First dBus cycle captures the command, then the
                    # router serves it. CPU acknowledgement follows.
                    fire = now + ticks - 2
                    issued.append(Issue(reg, value, origin, read, pc, fire-sent))
                    sent = fire
            elif opcode == 0x0f:
                rd = 0
            else:
                raise ValueError(f"invalid RV32I instruction {word:#x} at {pc:#x}")
            now += ticks
            if rd:
                regs[rd] = value & _MASK
                ready[rd] = now if opcode in (0x67, 0x6f) else now + 4
            pc = next_pc & _MASK
        raise RuntimeError(f"RV32 instruction budget exceeded at {pc:#x}")
