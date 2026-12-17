"""Seeded physical weights for the two full-size MoE evaluations.

The layout defines all addresses. Each matrix is a separate deterministic
SHAKE128 stream, generated on its first DMA read. No checkpoint or RNG state
is needed, and the stream is independent of DMA burst boundaries.
"""
from bisect import bisect_right
from functools import lru_cache
from hashlib import shake_128
from math import cos, log2, sin, sqrt
from struct import pack

from dataflow_dsl.numeric.e6 import encode
from dataflow_image.schema import BEAT_BYTES, GDN_DIM, GDN_MAX_VALUES, GDN_TAPS, ImageLayoutPlan, Region

# Map -8 to zero in each nibble to give symmetric INT4 weights in [-7, 7].
_NIBBLE = [0 if i == 8 else i for i in range(16)]
_W4 = bytes(_NIBBLE[b & 15] | (_NIBBLE[b >> 4] << 4) for b in range(256))
_EMBED = [pack("<H", encode((i - 128) / 128, 9)) for i in range(256)]
_ONE = pack("<H", encode(1, 9))


def _matrix(key: bytes, region: Region) -> bytes:
    """Fill a WPACK image directly, with one E6M9 scale per K64 and column."""
    k, n = region.leaf.shape
    beats = region.leaf.pack
    stride = BEAT_BYTES * (1 + beats)
    # Target stddev ~1/sqrt(k). Signed nibbles have RMS 4.18, and a random
    # low scale byte multiplies the base power of two by about 1.25.
    exponent = -round(log2(6 * sqrt(k)))
    high = bytes([encode(2**exponent, 9) >> 8]) * (4 * beats)
    data = bytearray(shake_128(key).digest(region.size).translate(_W4))
    for start in range(0, region.size, stride):
        data[start + 1:start + 8 * beats:2] = high
        if n == 1:  # The shared gate occupies only column 0 of each beat.
            data[start + 8 * beats:start + BEAT_BYTES] = bytes(BEAT_BYTES - 8 * beats)
            for beat in range(beats):
                i = start + beat * 8
                data[i + 2:i + 8] = bytes(6)
                j = start + BEAT_BYTES * (beat + 1)
                data[j:j + BEAT_BYTES] = bytes(v & 15 for v in data[j:j + 64]) + bytes(64)
    return bytes(data)


class SyntheticWeights:
    """Read-only synthetic DDR. Runtime state is overlaid by the bit-exact device."""

    def __init__(self, layout: ImageLayoutPlan, seed: int = 2026):
        if layout.profile.wide_head or layout.profile.wide_router:
            raise ValueError("synthetic evaluation supports W4 only")
        self.seed = seed
        self.layout = layout
        self.regions = tuple(layout.regions())
        self._addresses = tuple(r.addr for r in self.regions)
        self._load = lru_cache(maxsize=4)(self._payload)

    def _payload(self, region: Region, index: int) -> bytes:
        role = region.leaf.role
        key = f"{self.seed}/{self.layout.model_geometry.vocab}/{region.name}/{index}".encode()
        if region.leaf.encoding == "w4":
            return _matrix(key, region)
        if role == "embed_tokens":
            x = shake_128(key).digest(self.layout.model_geometry.hidden)
            return b"".join(_EMBED[b] for b in x)
        if region.leaf.transform == "rope_interleave":
            lanes = int(role[-1])
            width = self.layout.model_geometry.rotation
            return b"".join(
                pack("<H", encode(fn((index + lane) / 1_000_000 ** (i / width)), 9))
                for i in range(0, width, 2) for fn in (cos, sin) for lane in range(lanes)
            )
        if role == "zero_page":
            return bytes(region.size)
        if role.startswith("gdn.tap_"):
            taps = b"".join(pack("<H", encode(2**-i, 9)) * GDN_DIM for i in range(GDN_TAPS))
            return taps * (region.size // len(taps))
        if role == "gdn.table":
            return (_ONE * GDN_DIM + bytes(2 * GDN_MAX_VALUES)
                    + pack("<H", encode(-1, 9)) * GDN_MAX_VALUES)
        if "gamma" in role or role == "attn.ones":
            return _ONE * (region.size // 2)
        raise ValueError(f"unsupported synthetic weight {region.name}")

    def read(self, address: int, size: int) -> bytes:
        """Support arbitrary partial reads across weights, alignment gaps and scratch."""
        end = address + size
        if size < 0 or not self.layout["DDR_BASE"] <= address <= end <= self.layout["DDR_END"]:
            raise ValueError("read outside model image")
        data = bytearray(size)
        i = max(0, bisect_right(self._addresses, address) - 1)
        while i < len(self.regions) and self._addresses[i] < end:
            r = self.regions[i]
            i += 1
            width = r.size
            if r.leaf.role == "embed_tokens":
                width = self.layout["EMBED_ROW_BYTES"]
            elif r.leaf.transform == "rope_interleave":
                width //= self.layout.context
            first = max(0, (address - r.addr) // width)
            last = min(r.size // width, (end - r.addr + width - 1) // width)
            for j in range(first, last):
                start = r.addr + j * width
                lo, hi = max(start, address), min(start + width, end)
                block = self._load(r, j)
                if len(block) != width:
                    raise ValueError(f"invalid payload size for {r.name}")
                data[lo-address:hi-address] = block[lo-start:hi-start]
        return bytes(data)
