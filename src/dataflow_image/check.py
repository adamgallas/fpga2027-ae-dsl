"""Check image metadata offline, then optionally verify every byte of the flat stream."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import re
from typing import Any

from .schema import ImageLayoutPlan


def digest_field(doc: Mapping[str, Any], name: str) -> str:
    value = doc.get(name)
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"missing or malformed {name}")
    return value


def needs_host_id(variant: Mapping[str, Any]) -> bool:
    """Only currently deployable Zynq boards implement the DSL1 startup protocol."""
    return variant.get("schema") == 1 and variant.get("board") in ("zu3eg", "zu4ev")


def check_binary_id(plan: ImageLayoutPlan, binary: bytes, variant: Mapping[str, Any]) -> None:
    """Verify the identity stored in a linked binary or in reconstructed board RAM."""
    identity = plan.digest
    if needs_host_id(variant):
        if not plan.machine_sha256 or variant.get("machine_fingerprint") != plan.machine_sha256:
            raise ValueError("firmware machine_sha256 mismatch")
        identity += plan.machine_sha256
    if bytes.fromhex(identity) not in binary:
        raise ValueError("firmware layout_sha256 or board machine_sha256 missing from model.bin")


def _geometry_matches(actual: object, expected: Mapping[str, Any]) -> bool:
    # Strict JSON equality distinguishes false from 0 and an integer from a float.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def legacy_firmware(plan: ImageLayoutPlan, meta: Mapping[str, Any]) -> bool:
    """A v2 bundle can carry either the original geometry or the explicit model options."""
    return plan.abi == 2 and _geometry_matches(meta.get("geometry"), plan.model_geometry.legacy_geometry())


def check_firmware(meta: Mapping[str, Any]) -> ImageLayoutPlan:
    """Bind a v2 firmware ABI, including its compiled tile widths, to the embedded plan."""
    if type(meta.get("version")) is not int or meta["version"] != 2:
        raise ValueError("compiler images require v2 firmware")
    plan = ImageLayoutPlan.from_json(json.dumps(meta.get("layout_plan")))
    target, layout = meta.get("target"), meta.get("layout")
    expected = dict(context=plan.context, request=plan.request, lm_chunk=plan.lm_chunk,
                    base=plan["DDR_BASE"], profile=asdict(plan.profile), pair_qk=plan.pair_qk)
    if (not isinstance(target, dict)
            or not (legacy_firmware(plan, meta) or _geometry_matches(meta.get("geometry"), asdict(plan.model_geometry)))
            or any(type(target.get(k)) is not type(v) or target[k] != v for k, v in expected.items())):
        raise ValueError("firmware ABI disagrees with layout.json")
    if meta.get("ddr_bytes") != dict(plan):
        raise ValueError("physical byte address or stride mismatch")
    if (not isinstance(layout, dict) or layout.get("ug_tile") != plan.ug_tile
            or layout.get("shared_tile") != plan.shared_tile):
        raise ValueError("physical layout differs from the frozen tile widths")
    if (plan.digest != meta.get("layout_sha256") or not plan.machine_sha256
            or plan.machine_sha256 != meta.get("machine_sha256")):
        raise ValueError("layout_sha256 or machine_sha256 mismatch")
    variant = meta.get("machine_variant")
    board = meta.get("board")
    if (not isinstance(board, str) or not isinstance(variant, dict) or type(variant.get("schema")) is not int
            or variant.get("machine_fingerprint") != plan.machine_sha256):
        raise ValueError("missing or inconsistent firmware machine variant")
    if variant["schema"] == 1:
        if board != variant.get("board"):
            raise ValueError("firmware board disagrees with machine variant")
    elif variant["schema"] == 2:
        record = variant.get("machine")
        if (not isinstance(record, dict) or not isinstance(record.get("platform"), dict)
                or record["platform"].get("board") != board
                or sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                != plan.machine_sha256):
            raise ValueError("firmware machine variant differs from board or fingerprint")
    else:
        raise ValueError("unknown firmware machine variant schema")
    return plan


def check_manifest(plan: ImageLayoutPlan, manifest: Mapping[str, Any]) -> None:
    """Require every static leaf exactly once, in ascending logical address order."""
    plan.validate()
    if not isinstance(manifest, dict):
        raise ValueError("expected an image manifest")
    for field, value in (("version", 2), ("ddr_base", plan["DDR_BASE"]), ("ddr_end", plan["DDR_END"])):
        if type(manifest.get(field)) is not int or manifest[field] != value:
            raise ValueError(f"manifest {field} disagrees with layout")
    if digest_field(manifest, "layout_sha256") != plan.digest:
        raise ValueError("layout_sha256 mismatch")
    if "pair_qk" in manifest and manifest["pair_qk"] is not plan.pair_qk:
        raise ValueError("manifest pair_qk disagrees with layout")
    if plan.machine_sha256 or "machine_sha256" in manifest:
        if digest_field(manifest, "machine_sha256") != plan.machine_sha256:
            raise ValueError("machine_sha256 mismatch")
    digest_field(manifest, "image_sha256")
    check_regions(plan, manifest)


def check_regions(plan: ImageLayoutPlan, manifest: Mapping[str, Any]) -> None:
    """Check an ordered static region table and its total length, including legacy exports."""
    entries = manifest.get("regions")
    if not isinstance(entries, list):
        raise ValueError("expected a region list")
    written = 0
    for region, entry in zip_longest(plan.regions(), entries):
        if region is None or not isinstance(entry, dict):
            raise ValueError("missing, malformed or extra image region")
        if (entry.get("name") != region.name or type(entry.get("addr")) is not int
                or entry["addr"] != region.addr or type(entry.get("bytes")) is not int
                or entry["bytes"] != region.size):
            raise ValueError(f"manifest region mismatch at {region.name}")
        digest_field(entry, "sha256")
        written += region.size
    if type(manifest.get("written_bytes")) is not int or manifest["written_bytes"] != written:
        raise ValueError("manifest written_bytes disagrees with layout")


class RegionHash:
    """Compute a logical digest while validating static payloads and reserved bytes."""
    def __init__(self, manifest: Mapping[str, Any]) -> None:
        self._digest = sha256()
        self._pos = manifest["ddr_base"]
        self._end = manifest["ddr_end"]
        self._static = "regions" in manifest
        self._entries = iter(manifest.get("regions", ()))
        self._region = next(self._entries, None)
        self._local = sha256()

    def update(self, data: bytes) -> None:
        self._digest.update(data)
        if self._static:
            view = memoryview(data)
            pos, end = self._pos, self._pos + len(data)
            while pos < end:
                r = self._region
                if r is None or pos < r["addr"]:
                    stop = min(end, r["addr"]) if r else end
                    if data.count(0, pos - self._pos, stop - self._pos) != stop - pos:
                        raise ValueError(f"nonzero reserved bytes at or after {pos:#x}")
                else:
                    limit = r["addr"] + r["bytes"]
                    stop = min(limit, end)
                    if stop <= pos:
                        raise ValueError("overlapping image regions")
                    self._local.update(view[pos - self._pos:stop - self._pos])
                    if stop == limit:
                        if self._local.hexdigest() != r["sha256"]:
                            raise ValueError(f"SHA256 mismatch for {r['name']}")
                        self._region = next(self._entries, None)
                        self._local = sha256()
                pos = stop
        self._pos += len(data)

    def digest(self) -> str:
        if self._pos != self._end or self._region is not None:
            raise ValueError("incorrect logical image length")
        return self._digest.hexdigest()


class ImageHash(RegionHash):
    """Validate the complete image hash, even on streams without a region table."""
    def __init__(self, manifest: Mapping[str, Any]) -> None:
        self._expected = digest_field(manifest, "image_sha256")
        super().__init__(manifest)

    def finish(self) -> None:
        if self.digest() != self._expected:
            raise ValueError("logical image_sha256 mismatch")


def verify_image(plan: ImageLayoutPlan, manifest: Mapping[str, Any], path: str | Path) -> None:
    """Check the complete logical.bin with a single bounded-memory pass."""
    check_manifest(plan, manifest)
    image = ImageHash(manifest)
    with Path(path).open("rb") as src:
        while data := src.read(4 << 20):
            image.update(data)
    image.finish()
