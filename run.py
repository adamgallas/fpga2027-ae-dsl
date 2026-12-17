#!/usr/bin/env python3
"""Reproduce one or all Dataflow DSL results from this directory, offline."""
import argparse
from dataclasses import replace
from functools import cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
MODELS = ("qwen3-30b-a3b", "qwen3.5-35b-a3b")
TOKENS = [1]
PERF_PAST = 362
SEED = 2026
sys.dont_write_bytecode = True
sys.path[:0] = [str(SRC), str(ROOT)]


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(label, actual, expected):
    if actual != expected:
        if isinstance(expected, dict) and isinstance(actual, dict):
            for k in expected:
                if k in actual:
                    check(f"{label}.{k}", actual[k], expected[k])
            raise ValueError(f"{label} fields differ: {set(expected) ^ set(actual)}")
        if isinstance(expected, list) and isinstance(actual, list):
            for i, (a, b) in enumerate(zip(actual, expected)):
                check(f"{label}[{i}]", a, b)
            raise ValueError(f"{label} length {len(actual)}, expected {len(expected)}")
        raise ValueError(f"{label} got {actual!r}, expected {expected!r}")


def build_native(directory):
    # Load the extension before importing any module that selects a DOT implementation.
    if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
        raise RuntimeError("Python.h missing. Install development headers for this CPython.")
    build = SRC / "dataflow_dsl/backend/bitexact/build_native.py"
    subprocess.run([sys.executable, "-I", "-S", str(build), "--output", directory],
                   check=True, stdout=subprocess.DEVNULL)
    sys.path.insert(0, directory)
    from dataflow_dsl.backend.bitexact import native_available
    if not native_available():
        raise RuntimeError("Cannot load the compiled W4/VPU extension")


def codegen(compiled, out, rebuild):
    from dataflow_image.schema import ImageLayoutPlan
    if rebuild:
        from dataflow_dsl.compiler import compile_firmware
        fw = compile_firmware(compiled.source, out, hw_root=ROOT / "hw", compiled=compiled)
        print(f"  Rebuilt RV32 firmware, RAM {fw.ram_bytes:,}/32,768 B", flush=True)
    else:
        (out / "model.c").write_bytes(compiled.emit_c().encode())
        compiled.layout.write(out)
    shutil.copyfile(ROOT / "hw/cases/system/common/accel.h", out / "accel.h")
    layout = ImageLayoutPlan.load(out / "layout.json")
    check("layout", layout.digest, compiled.layout.digest)
    return dict(c_bytes=(out / "model.c").stat().st_size, c_sha256=digest(out / "model.c"),
                header_sha256=digest(out / "model_layout_gen.h"), accel_sha256=digest(out / "accel.h"),
                layout_sha256=layout.digest)


def firmware(compiled, path, expected):
    from dataflow_dsl.machine import variant_json
    from dataflow_image.check import check_binary_id
    binary = path.read_bytes()
    check_binary_id(compiled.layout, binary, json.loads(variant_json(compiled.commands.machine)))
    check("RV32 image SHA-256 (reference toolchain: GCC 13.4.0)", sha256(binary).hexdigest(), expected["sha256"])
    return binary


def replay(binary, events, past):
    from dataflow_dsl.backend.perfsim import RV32
    # RV32.run checks each MMIO load address and each store address and value.
    issued = RV32(binary).run(events, TOKENS, past=past)
    check("RV32 status", issued.status, 0)
    return issued


def perf(compiled, binary, out):
    from dataflow_dsl.backend.perfsim import PerfSim

    @cache
    def portable(origin):
        if origin.loc is None:
            return origin
        # Keep file:line navigable after extracting the artifact elsewhere.
        loc = replace(origin.loc, file=Path(origin.loc.file).relative_to(ROOT).as_posix())
        return replace(origin, loc=loc)

    events = compiled.trace(TOKENS, past=PERF_PAST)
    issued = replay(binary, (replace(e, origin=portable(e.origin)) for e in events), PERF_PAST)
    machine = compiled.commands.machine
    report = PerfSim(machine, compiled.timing).run(issued)
    hz = machine.platform.clock_hz
    report.write_trace(out / "trace.json", clock_mhz=hz / 1e6)
    metrics = dict(clock_hz=hz, cycles=report.cycles, events=len(report.events),
                   instructions=issued.instructions, traffic=report.traffic, past=PERF_PAST,
                   tokens=TOKENS, trace_sha256=digest(out / "trace.json"))
    save(out / "perf.json", dict(**metrics, ms=report.cycles * 1000 / hz, busy=report.busy,
                                 stalls=report.stalls, queue_peaks=report.peaks))
    return metrics


def numerical(compiled, binary, out, ref, *, reference=False):
    from weights import SyntheticWeights
    weights = SyntheticWeights(compiled.layout, seed=SEED)
    plan = compiled.source
    if reference:
        from dataflow_dsl.numeric.ffn import MoeResult
        from dataflow_dsl.numeric.image import PackedImage
        routes = []

        def observe(event):
            if isinstance(event.result, MoeResult):
                routes.append([batch.expert for batch in event.result.table])

        image = PackedImage(plan, compiled.layout, weights.read)
        result = plan.run_bitexact(image.weights(), TOKENS, observe=observe)
    else:
        from dataflow_dsl.backend.bitexact import Runner
        from dataflow_dsl.compiler.workload import Probe
        events = []
        runner = Runner(compiled, weights.read, observe=events.append)
        result = runner.run(TOKENS)
        issued = replay(binary, events, 0)
        check("RV32 mailbox", issued.mailboxes[0], result.predictions[0])
        probe = Probe.capture(0, TOKENS, 1, events)
        probe.validate(plan)
        routes = [[expert for expert, _ in table] for table in probe.routes]

    # Hash the published KV prefix in head order using canonical page padding.
    kv, gdn = sha256(), sha256()
    for cache_entry in result.state.attention:
        for h in range(len(cache_entry.keys)):
            for page in cache_entry.packed(h):
                kv.update(page)
    for state in result.state.recurrent:
        gdn.update(state.hist_bytes())
        gdn.update(state.state_bytes())
    row, = result.logits
    raw = struct.pack(f"<{len(row)}H", *row)
    (out / "logits.bin").write_bytes(raw)
    metrics = dict(seed=weights.seed, past=0, tokens=TOKENS, prediction=result.predictions[0],
                   faults=int(result.faults), vocab=len(row), logits_sha256=sha256(raw).hexdigest(),
                   kv_sha256=kv.hexdigest(), gdn_sha256=gdn.hexdigest() if result.state.recurrent else None,
                   experts_by_layer=routes)
    save(out / "bitexact.json", metrics)
    golden = (ref / "logits.bin").read_bytes()
    check("reference logit bytes", len(golden), len(raw))
    if raw != golden:
        i = next(i for i, (a, b) in enumerate(zip(raw, golden)) if a != b) // 2
        check(f"logits[{i}]", row[i], struct.unpack_from("<H", golden, 2*i)[0])
    return metrics


def run(name, args):
    from dataflow_dsl.compiler import capture, compile_model
    from dataflow_dsl.models import config
    print(f"\n{name}", flush=True)
    ref = ROOT / "reference" / name
    expected = json.loads((ref / "expected.json").read_text(encoding="utf-8"))
    check("model", name, expected["model"])
    out = ROOT / "out" / name
    if args.stage == "reference":
        out = out / "reference"
    out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    compiled = compile_model(capture(config(name)), opt=2)
    g = compiled.source.geometry
    print(f"  {g.layers} layers, H={g.hidden}, top-{g.topk}/{g.experts}, vocab={g.vocab:,}", flush=True)
    if args.stage != "reference":
        c = codegen(compiled, out, args.rebuild)
        save(out / "codegen.json", c)
        check("codegen", c, expected["codegen"])
        print(f"  PASS codegen   {c['c_bytes']:,} B C source  ({monotonic()-start:.1f} s)", flush=True)
        if args.stage == "codegen" and not args.rebuild:
            return
        binary = firmware(compiled, (out if args.rebuild else ref) / "model.bin", expected["firmware"])
    else:
        binary = None
    if args.stage in ("all", "perf"):
        start = monotonic()
        p = perf(compiled, binary, out)
        check("perf", p, expected["perf"])
        print(f"  PASS perf      {p['cycles']:,} clocks, {p['events']:,} events  ({monotonic()-start:.1f} s)", flush=True)
    if args.stage in ("all", "bitexact", "reference"):
        start = monotonic()
        stage = "reference" if args.stage == "reference" else "bitexact"
        print(f"  Running {stage} ...", flush=True)
        b = numerical(compiled, binary, out, ref, reference=stage == "reference")
        check(stage, b, expected["bitexact"])
        print(f"  PASS {stage}  token {b['prediction']}, {b['vocab']:,} logits, "
              f"{b['faults']} faults  ({monotonic()-start:.1f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "codegen", "perf", "bitexact", "reference"],
                        default="all", nargs="?", help="default: all three products. reference runs the slower kernel model")
    parser.add_argument("--model", choices=MODELS, help="default: both models")
    parser.add_argument("--rebuild", action="store_true", help="relink and verify identical RV32 images with GCC 13.4.0")
    args = parser.parse_args()
    if sys.version_info < (3, 13) or sys.implementation.name != "cpython":
        parser.error("use CPython 3.13 or later")
    if args.stage == "reference":
        if args.rebuild:
            parser.error("the kernel reference does not use firmware")
        from importlib.util import find_spec
        if not find_spec("numpy"):
            parser.error("optional reference run requires NumPy (tested with 2.3.5)")
    start = monotonic()
    with TemporaryDirectory() as tmp:
        if args.stage in ("all", "bitexact"):
            print("Building native W4 and VPU kernels ...", flush=True)
            build_native(tmp)
        for name in (args.model,) if args.model else MODELS:
            run(name, args)
    print(f"\nPASS  {monotonic()-start:.1f} s  {ROOT / 'out'}")


if __name__ == "__main__":
    main()
