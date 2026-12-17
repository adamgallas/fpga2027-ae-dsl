"""Schedule choices. Neither model IDs nor case-specific hooks enter policy."""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum


class Opt(IntEnum):
    O0 = 0
    O2 = 2
    O3 = 3


@dataclass(frozen=True, slots=True)
class SchedulePolicy:
    opt: Opt = Opt.O2
    pipeline: bool = True
    stream_indices: bool = True
    reuse_lanes: bool = True
    interleave: bool = True
    hoist: bool = True
    chase: bool = True
    sticky: bool = True
    fa_lookahead: bool = True
    state_slices: int | None = None
    weight_packs: int | None = None
    psum_beats: int = 2
    defer_store: bool = True
    reload_residual: bool = False
    # A change to this width changes the byte image, even though GEMM K,
    # numerical order and the sizes of all DDR regions stay unchanged.
    ug_tile: int | None = None
    licm: bool = True
    peel_first_ug: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.opt, Opt):
            raise TypeError("expected Opt")
        if self.ug_tile is not None and (type(self.ug_tile) is not int
                or self.ug_tile % 64 or not 64 <= self.ug_tile <= 1024):
            raise ValueError("expert tile must be a multiple of 64 in [64, 1024]")
        if type(self.psum_beats) is not int or self.psum_beats not in (1, 2, 4) or any(
            v is not None and (type(v) is not int or v <= 0) for v in (self.state_slices, self.weight_packs)
        ):
            raise ValueError("invalid DMA policy")

    @classmethod
    def for_opt(cls, opt: int | Opt) -> SchedulePolicy:
        mode = Opt(opt)
        if mode == Opt.O0:
            return cls(mode, pipeline=False, stream_indices=False, reuse_lanes=False, interleave=False,
                       hoist=False, chase=False, sticky=False, licm=False, fa_lookahead=False, defer_store=False)
        return cls(mode)
