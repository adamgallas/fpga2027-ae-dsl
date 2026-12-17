"""Lossless WKV wire encoding, shared by the compiler builder and legacy exporters."""
from __future__ import annotations

import numpy as np

from .schema import BEAT_BYTES, GROUP, INT4_COLS_PER_BEAT, INT8_COLS_PER_BEAT, pack_bytes


def weight_packs(codes: np.ndarray, scales: np.ndarray, pack_beats: int = 16,
                 wide: bool = False) -> bytes:
    """Each K64 round sweeps N. Prepend one scale beat to every pack."""
    codes, scales = np.asarray(codes), np.asarray(scales)
    if codes.ndim != 2:
        raise ValueError("expected two-dimensional codes")
    k, n = codes.shape
    length = pack_bytes(k, n, pack_beats, wide)
    if scales.shape != (k // GROUP, n):
        raise ValueError(f"scales must be {(k // GROUP, n)}, got {scales.shape}")
    columns = INT8_COLS_PER_BEAT if wide else INT4_COLS_PER_BEAT
    rounds, beats = k // GROUP, (n + columns - 1) // columns
    pad = columns * beats - n
    if pad:
        codes = np.pad(codes, ((0, 0), (0, pad)))
        scales = np.pad(scales, ((0, 0), (0, pad)))
    # The output array is the wire layout. Avoid a Python loop over packs and
    # avoid widening a full projection to int64 in the nibble conversion.
    out = np.zeros(length, dtype=np.uint8).reshape(-1, 1 + pack_beats, BEAT_BYTES)
    scale_slots = out[:, 0].view("<u2").reshape(-1, 16, 4)
    data = codes.astype(np.uint8, copy=False).reshape(rounds, GROUP, beats, 2, columns // 2)
    values: np.ndarray
    if wide:
        values = data[..., 0]
        scale_slots[:, :pack_beats, ::2] = scales.reshape(-1, pack_beats, 2)
    else:
        values = (data[..., 0] & 15) | (data[..., 1] << 4)
        scale_slots[:, :pack_beats] = scales.reshape(-1, pack_beats, 4)
    out[:, 1:] = values.transpose(0, 2, 3, 1).reshape(-1, pack_beats, BEAT_BYTES)
    return out.tobytes()


def pack_gate_up(gate: tuple[np.ndarray, np.ndarray], up: tuple[np.ndarray, np.ndarray],
                 tile: int) -> bytes:
    """A complete K sweep per tile, with even gate and odd up columns.

    The original I=64 testbench uses two 32-pair sweeps. Firmware plans
    enforce the stricter 64-pair grouping at instruction selection.
    """
    h, width = gate[0].shape
    if (type(tile) is not int or tile % 32 or not 32 <= tile <= 1024 or not width or width % 64
            or gate[0].shape != up[0].shape or gate[1].shape != up[1].shape
            or gate[1].shape != (h // GROUP, width)):
        raise ValueError("invalid gate/up tile or projection shapes")

    def interleave(g: np.ndarray, u: np.ndarray, start: int) -> np.ndarray:
        return np.stack((g[:, start:start+tile], u[:, start:start+tile]), axis=-1).reshape(g.shape[0], -1)

    return b"".join(weight_packs(interleave(gate[0], up[0], i), interleave(gate[1], up[1], i))
                    for i in range(0, width, tile))
