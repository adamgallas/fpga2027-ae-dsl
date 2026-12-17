"""Elide the prefill N1 copy when a recoverable E6M9 input row is available.

The only backing store valid across a mixer is an unmodified hidden-pool
tile. Embeddings, decode, and dense interlayer VRF handoffs stay resident.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..backend.errors import LoweringError
from ..ir.cmd import Kind, Slot, Word
from ..kernels import vpu
from ..kernels.actbuf import Context
from ..machine import MachineInstance
from .image import wbytes
from .micro import Streams, Wait


@dataclass(frozen=True, slots=True)
class ResidualRead:
    prefix: int
    total: int

    @classmethod
    def plan(cls, machine: MachineInstance, k: int, h: int) -> ResidualRead:
        if k % 64 or h % 512:
            raise LoweringError("unpacked residual width")
        # The last user of X precedes W_O on the weight FIFO. When more
        # than a FIFO of W_O is accepted, X has retired. Round the minimum
        # prefix up to a K round. Previously issued whole WPACKs beyond
        # this cut are retained. The GEMM performs one K reduction.
        stride = wbytes(64, h)
        cut = (machine.core.wkv_beats * 128 // stride + 1) * stride
        total = wbytes(k, h)
        if cut >= total:
            raise LoweringError("insufficient W_O rounds to retire X before the residual reload")
        return cls(cut, total)

    def finish(self, s: Streams, rows: Word, k: int, h: int, weights: Word, sent: Word) -> None:
        addr = s.slot(Slot.RESIDUAL)
        with s.when(addr), s.at("residual.reread"):
            with s.when(sent < self.prefix):
                s.fetch(Kind.WPACK, weights+sent, self.prefix-sent, 4)
                s.set(sent, self.prefix)
            # LD replaces the dead X row. N2 writes its new X only after
            # the add has consumed the full residual through VR.
            s.act(Context.LD, k, h, rows, blk=(h//8-1).bit_length())
            s.fetch(Kind.ACT, addr, rows*2*h)
            s.act(Context.VR, k, h, rows, wait=Wait.DONE, src=Context.LD, need=s.bump(Slot.LD))
        s.fetch(Kind.WPACK, weights+sent, self.total-sent, 4)
        with s.when(addr):
            s.lane(vpu.residual_norm(h, prefill=True))
            s.set(addr, 0)
        with s.otherwise():
            s.lane(vpu.residual_norm(h))


def initial_norm(s: Streams, width: int, *, scratch: int = 2048) -> None:
    program = vpu.rmsnorm(width, scratch=scratch)
    if Slot.RESIDUAL in s.slots:
        with s.when(s.slot(Slot.RESIDUAL)):
            s.lane(vpu.rmsnorm(width, scratch=scratch, act_e9=True))
        with s.otherwise():
            s.lane(program)
    else:
        s.lane(program)
