"""Streaming materialization of a frozen layout from logical, already quantized tensors."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterator, Protocol

import numpy as np

from .check import check_manifest
from .packing import pack_gate_up, weight_packs
from .schema import GDN_DIM, GDN_MAX_VALUES, GDN_TABLE_WORDS, GDN_TAPS, ImageLayoutPlan, Region, TensorRef


class TensorSource(Protocol):
    def get(self, ref: TensorRef) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...


def _words(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind != "u" or arr.itemsize != 2 or arr.shape != shape:
        raise ValueError(f"{name} requires E6M9 uint16 {shape}, got {arr.dtype} {arr.shape}")
    return arr.astype("<u2", copy=False)


def _pairs(a: np.ndarray, heads: int, axis: int = 0) -> np.ndarray:
    """Insert an all-zero peer after each head along the physical axis."""
    x = np.moveaxis(a, axis, 0)
    if x.shape[0] % heads:
        raise ValueError("GDN channels do not divide into heads")
    y = np.zeros((2*x.shape[0], *x.shape[1:]), dtype=x.dtype)
    y.reshape(2*heads, -1)[::2] = x.reshape(heads, -1)
    return np.moveaxis(y, 0, axis)


class ImageBuilder:
    def __init__(self, plan: ImageLayoutPlan, source: TensorSource) -> None:
        plan.validate()
        self.plan = plan
        self.source = source
        self.g = plan.model_geometry

    def _matrix(self, ref: TensorRef, k: int, n: int, wide: bool = False) -> tuple[np.ndarray, np.ndarray]:
        data = self.source.get(ref)
        if not isinstance(data, tuple) or len(data) != 2:
            raise ValueError(f"{ref} requires codes and E6M9 scales")
        codes = np.asarray(data[0])
        if codes.dtype != np.int8 or codes.shape != (k, n):
            raise ValueError(f"{ref} requires signed codes {(k, n)}, got {codes.dtype} {codes.shape}")
        if not wide and (codes.min() < -8 or codes.max() > 7):
            raise ValueError(f"{ref} has codes outside W4")
        scales = _words(data[1], (k // 64, n), ref.role)
        if wide and (codes.min() < -127 or scales.max() >= 63 << 9):
            raise ValueError(f"{ref} requires symmetric W8 codes and nonnegative E6M9 scales")
        return codes, scales

    def _blob(self, r: Region) -> bytes:
        leaf, g = r.leaf, self.g
        role, transform = leaf.role, leaf.transform
        ref = TensorRef(role, r.layer, r.index)
        pad = g.values != g.physical.values
        if role == "zero_page":
            return bytes(r.size)
        if role == "attn.ones":
            return (31 << 9).to_bytes(2, "little") * g.head
        if transform == "rope_interleave":
            m = int(role[-1])
            x = _words(self.source.get(TensorRef("rope")), (self.plan.context+3, g.rotation), role)
            return np.lib.stride_tricks.sliding_window_view(x, m, axis=0)[:self.plan.context].tobytes()
        if transform == "table32":
            x = _words(self.source.get(ref), (GDN_DIM + 2*g.values,), role)
            table = np.zeros(GDN_TABLE_WORDS, dtype="<u2")
            table[:GDN_DIM] = x[:GDN_DIM]
            step = 2 if pad else 1
            slots = table[GDN_DIM:].reshape(2, GDN_MAX_VALUES)
            slots[:, :step*g.values:step] = x[GDN_DIM:].reshape(2, g.values)
            return table.tobytes()
        if role.startswith("gdn.tap_"):
            heads = g.values if role == "gdn.tap_v" else g.keys
            x = _words(self.source.get(ref), (heads, GDN_TAPS, GDN_DIM), role)
            return (_pairs(x, heads) if transform == "pair_v" else x).tobytes()
        if transform == "pair_prefix":
            order = np.arange(g.head)
            order[:g.rotation] = np.arange(g.rotation).reshape(2, -1).T.ravel()
        if leaf.encoding == "e6m9":
            x = _words(self.source.get(ref), leaf.shape, role)
            return (x[order] if transform == "pair_prefix" else x).tobytes()
        k, n = leaf.shape
        wide = leaf.encoding == "w8"
        if transform == "interleave_split_n":
            shared = role == "moe.shared_ug"
            left, right = (("moe.shared_gate_proj", "moe.shared_up_proj") if shared
                           else ("expert.gate", "expert.up"))
            return pack_gate_up(self._matrix(replace(ref, role=left), k, n//2),
                                self._matrix(replace(ref, role=right), k, n//2),
                                self.plan.shared_tile if shared else self.plan.ug_tile)
        if role == "lm_head":
            ref = replace(ref, start=r.index*self.plan.lm_chunk, count=n)
        if role in ("gdn.wa", "gdn.wb"):
            codes, scales = self._matrix(replace(ref, index=-1), k, g.values)
            if pad:
                codes, scales = _pairs(codes, g.values, 1), _pairs(scales, g.values, 1)
            if role == "gdn.wa":
                span = slice(r.index*n, (r.index+1)*n)
                codes, scales = codes[:, span], scales[:, span]
        elif transform == "pair_v" and role == "gdn.wo":
            codes, scales = self._matrix(ref, k//2, n)
            codes, scales = _pairs(codes, g.values), _pairs(scales, g.values)
        else:
            if transform == "pair_v":
                if r.index % 2:
                    return bytes(r.size)
                ref = replace(ref, index=r.index//2)
            codes, scales = self._matrix(ref, k, n, wide)
            if transform == "pair_prefix":
                codes, scales = codes[:, order], scales[:, order]
        return weight_packs(codes, scales, leaf.pack, wide)

    def blocks(self, region: Region) -> Iterator[bytes]:
        if region.leaf.role == "embed_tokens":
            for i in range(0, self.g.vocab, 1024):
                count = min(1024, self.g.vocab-i)
                ref = TensorRef("embed_tokens", start=i, count=count)
                yield _words(self.source.get(ref), (count, self.g.hidden), ref.role).tobytes()
        else:
            yield self._blob(region)

    def build(self, out: str | Path | None = None, *,
              metadata: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
              dry_run: bool = False, expected_sha256: str | None = None) -> dict[str, Any]:
        """Hash every logical byte, including zero holes. Publish the manifest last."""
        plan = self.plan
        base, end = plan["DDR_BASE"], plan["DDR_END"]
        dest = Path(out) if out is not None else None
        if not dry_run:
            if dest is None:
                raise ValueError("specify an output directory or use dry_run")
            dest.mkdir(parents=True, exist_ok=True)
        with (nullcontext(None) if dry_run else TemporaryDirectory(dir=dest)) as tmp:
            stage = Path(tmp) if tmp else None
            handle = (stage / "logical.bin").open("wb") if stage else None
            digest = sha256()
            zeros = bytes(1 << 20)
            entries: list[dict[str, Any]] = []
            cursor = base

            def gap(n: int) -> None:
                if n < 0:
                    raise ValueError("overlapping or out-of-order image region")
                while n > 0:
                    digest.update(zeros[:n])
                    n -= len(zeros)

            with handle if handle else nullcontext():
                for r in plan.regions():
                    gap(r.addr-cursor)
                    if handle:
                        handle.seek(r.addr-base)
                    local = sha256()
                    count = 0
                    for data in self.blocks(r):
                        local.update(data)
                        digest.update(data)
                        count += len(data)
                        if handle and handle.write(data) != len(data):
                            raise OSError("short DDR image write")
                    if count != r.size:
                        raise ValueError(f"{r.name} packed {count} bytes, expected {r.size}")
                    entries.append(dict(name=r.name, addr=r.addr, bytes=count, sha256=local.hexdigest()))
                    cursor = r.addr + count
                gap(end-cursor)
                if handle:
                    handle.truncate(end-base)
            result = dict(version=2, ddr_base=base, ddr_end=end, layout_sha256=plan.digest,
                          image_sha256=digest.hexdigest(), regions=entries,
                          written_bytes=sum(e["bytes"] for e in entries))
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                raise ValueError("rebuilt image_sha256 differs from expected content")
            if plan.machine_sha256:
                result["machine_sha256"] = plan.machine_sha256
            if metadata is not None:
                extra = metadata() if callable(metadata) else metadata
                if result.keys() & extra.keys() or "machine_sha256" in extra:
                    raise ValueError("export metadata cannot override the frozen image contract")
                result.update(extra)
                check_manifest(plan, result)
            if stage and dest:
                manifest = stage / "manifest.json"
                manifest.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
                (stage / "logical.bin").replace(dest / "logical.bin")
                manifest.replace(dest / "manifest.json")
            return result
