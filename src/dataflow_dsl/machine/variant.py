"""Read Vivado schema 1 and losslessly round-trip candidate machines in schema 2.

Schema 1 records stay in the subset understood by accel_variant.tcl. A
candidate requiring a new port, engine or opcode must not look deployable
to the existing Vivado flow.
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace
from enum import Enum
import json
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints

from .core import BOARD_LANES, DmaInterface, PlatformProfile, PROFILES
from .instances import MachineInstance, record
from .vpu_features import VpuMicroFeatures


def _decode(kind: Any, obj: Any) -> Any:
    if get_origin(kind) is UnionType:
        val, none = get_args(kind)
        if none is type(None):
            return None if obj is None else _decode(val, obj)
    if get_origin(kind) is frozenset:
        if type(obj) is not list:
            raise ValueError("expected a set encoded as a list")
        items = frozenset(_decode(get_args(kind)[0], x) for x in obj)
        if len(items) != len(obj):
            raise ValueError("duplicate set member")
        return items
    if isinstance(kind, type) and is_dataclass(kind):
        expected = get_type_hints(kind)
        if kind is PlatformProfile and isinstance(obj, dict):
            obj = {"share_rom": False, "lane_opt": "baseline", **obj}
        if not isinstance(obj, dict) or expected.keys() != obj.keys():
            raise ValueError(f"wrong fields for {kind.__name__}")
        return kind(**{k: _decode(v, obj[k]) for k, v in expected.items()})
    if issubclass(kind, Enum):
        return kind(obj)
    if type(obj) is not kind:
        raise ValueError(f"expected {kind.__name__}, got {obj!r}")
    return obj


def _schema1(machine: MachineInstance) -> dict[str, Any]:
    profile = machine.platform
    board = profile.board
    pcie = board in ("u200", "u250")
    axi = profile.dma == DmaInterface.AXI
    mux = profile.mux
    m = machine.core.m
    uram = machine.core.use_uram
    gating = profile.clock_gating
    monitor = profile.monitor
    fa = machine.engines.fa.max_dim
    mtp4 = machine.engines.la.mtp_double_rate
    # The one subtractive switch: the build has the GDN datapath unless it was removed, so the
    # macro is NO_GDN and the record's flag is the positive form (accel_variant.tcl, "gdn").
    gdn = machine.engines.la.enabled
    signed_gelu = machine.vpu == VpuMicroFeatures.signed_gelu()
    if (board not in PROFILES or profile.part != PROFILES[board].part or m not in BOARD_LANES[board]
            or (pcie and (not axi or gating)) or (not pcie and mux)
            or fa not in (256, 512) or monitor != (not axi and board in ("zu4ev", "zu5ev"))):
        raise ValueError("unsupported board or switch combination")
    caps = [k for k, v in (("mtp4", mtp4), ("vit", signed_gelu)) if v]
    macros = [k for k, v in (("DMA_AXI", axi), ("USE_URAM", uram), ("SHARE_ROM", profile.share_rom),
                              ("DMA_MONITOR", monitor), ("FPGA_MUX", mux), ("NO_GDN", not gdn), ("GDN_MTP4", mtp4),
                              ("VPU_VIT", signed_gelu)) if v]
    default_uram = board != "zu3eg"
    tag = "".join("_" + cap for cap in caps)
    if axi and not pcie:
        tag += "_axi"
    if gating:
        tag += "_gated"
    if uram != default_uram:
        tag += "_uram" if uram else "_bram"
    if mux:
        tag += "_mux"
    if fa == 512:
        tag += "_fa512"
    if not gdn:
        tag += "_nogdn"
    if m != BOARD_LANES[board][0]:
        tag += f"_m{m}"
    if profile.share_rom != (m > 4):
        tag += "_sharedrom" if profile.share_rom else "_privaterom"
    if profile.lane_opt != "baseline":
        if (board, m) != ("zu5ev", 8):
            raise ValueError("lane optimization requires ZU5EV with eight lanes")
        macros.extend(("GEMM_LOCAL_CTRL", "ACTBUF_LOCAL_WRITE", "ACTBUF_LOCAL_VR", "ACTBUF_LOCAL_VW1"))
        if profile.lane_opt == "pair":
            macros.append("GEMM_PAIR_WEIGHTS")
        tag += "_ctrl_" + profile.lane_opt
    word = sum(int(v) << i for i, v in
               enumerate((mtp4, signed_gelu, fa == 512, axi, uram, gating, monitor, not gdn)))
    return {
        "schema": 1, "name": board + tag, "board": board, "part": profile.part,
        "family": "fpga" if pcie else "zynqu", "dma": profile.dma.value,
        "fabric": "mux" if mux else "smartconnect", "gating": int(gating), "uram": int(uram),
        "monitor": int(monitor), "gdn": int(gdn), "fa_dim": fa, "lanes": m,
        "capability_word": word, "caps": caps,
        "macros": macros, "params": {"p_clock_gating": int(gating), "p_fa_max_dim": fa, "p_m": m},
        "core_hz": profile.clock_hz,
        **({"lane_opt": profile.lane_opt} if profile.lane_opt != "baseline" else {}),
    }


def _legacy(obj: dict[str, Any]) -> MachineInstance:
    board = obj.get("board")
    if type(board) is not str or board not in PROFILES:
        raise ValueError(f"unsupported variant board {board!r}")
    base = PROFILES[board]
    caps = obj.get("caps")
    macros = obj.get("macros")
    if type(caps) is not list or type(macros) is not list:
        raise ValueError("expected caps and macros lists")
    for key in ("uram", "gating", "monitor", "gdn"):
        if type(obj.get(key)) is not int or obj[key] not in (0, 1):
            raise ValueError(f"invalid {key} switch")
    dma = DmaInterface(obj.get("dma", ""))
    speed = 64 if dma == DmaInterface.AXI else 128
    hz = obj.get("core_hz", base.clock_hz)
    if "core_mhz" in obj:
        mhz = obj["core_mhz"]
        if type(mhz) is not int or ("core_hz" in obj and mhz * 1_000_000 != hz):
            raise ValueError("invalid or inconsistent profile frequency")
        hz = mhz * 1_000_000
    if type(obj.get("fa_dim")) is not int or type(obj.get("lanes")) is not int:
        raise ValueError("invalid FA or lane count")
    profile = replace(base, dma=dma, clock_hz=hz, read_bytes_per_cycle=speed, write_bytes_per_cycle=speed,
                      share_rom="SHARE_ROM" in macros, lane_opt=obj.get("lane_opt", "baseline"),
                      monitor=bool(obj["monitor"]), clock_gating=bool(obj["gating"]), mux=obj.get("fabric") == "mux")
    default = MachineInstance.baseline(obj["fa_dim"])
    machine = replace(default, core=replace(default.core, m=obj["lanes"], use_uram=bool(obj["uram"])),
                      platform=profile,
                      engines=replace(default.engines, la=replace(default.engines.la, enabled=bool(obj["gdn"]),
                                                                    mtp_double_rate="mtp4" in caps)),
                      vpu=VpuMicroFeatures.signed_gelu() if "vit" in caps else VpuMicroFeatures())
    for key, value in _schema1(machine).items():
        if key == "params":
            params = obj.get(key)
            if params is not None and (not isinstance(params, dict) or
                                       any(type(params.get(k)) is not int or params[k] != v for k, v in value.items())):
                raise ValueError("variant params disagree with resolved switches")
        elif key == "name":
            if type(obj.get(key)) is not str or not obj[key]:
                raise ValueError("invalid variant name")
        elif key not in ("core_hz", "capability_word") or key in obj:
            if type(obj.get(key)) is not type(value) or obj[key] != value:
                raise ValueError(f"variant {key} disagrees with resolved switches")
    return machine


def variant_json(machine: MachineInstance) -> str:
    try:
        obj = _schema1(machine)
        if _legacy(obj) != machine:
            raise ValueError("candidate has non-legacy fields")
    except ValueError:
        obj = {"schema": 2, "machine": record(machine)}
    obj["machine_fingerprint"] = machine.fingerprint
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate field {k}")
        result[k] = v
    return result


def parse_variant(data: str) -> MachineInstance:
    obj = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(obj, dict) or type(obj.get("schema")) is not int:
        raise ValueError("invalid machine variant")
    if obj["schema"] == 1:
        machine = _legacy(obj)
    elif obj["schema"] == 2 and obj.keys() == {"schema", "machine", "machine_fingerprint"}:
        machine = _decode(MachineInstance, obj["machine"])
    else:
        raise ValueError("unsupported variant schema")
    if obj.get("machine_fingerprint", machine.fingerprint) != machine.fingerprint:
        raise ValueError("variant fingerprint differs from hardware fields")
    return machine


def read_variant(path: str | Path) -> MachineInstance:
    return parse_variant(Path(path).read_text(encoding="utf8"))


def write_variant(machine: MachineInstance, path: str | Path) -> None:
    Path(path).write_text(variant_json(machine), encoding="utf8")
