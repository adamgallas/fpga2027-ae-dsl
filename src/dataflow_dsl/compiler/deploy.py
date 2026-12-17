"""Build one self-consistent bundle, publishing its hash manifest last."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from dataflow_image.check import check_binary_id

from ..backend.rv32.toolchain import Firmware, build_firmware
from .compile import Compilation, compile_model
from .manifest import command_digest
from ..debug.serialization import to_json
from ..ir.expr import format_expr
from ..machine import CoreSkeleton, emit_glue, variant_json
from ..models import model_inst
from .flash import FlashLayout
from .schedule import Branch, Kernel, Node, Repeat, Schedule, lower
from .target import Target


def capture(config: model_inst.ModelConfig, target: Target = Target()) -> Schedule:
    bound = target.bind(config)
    hw = bound.hardware
    model = model_inst.build(config, m=hw.m, bk=hw.bk, hardware=hw, quant=target.quant)
    return lower(model, config, bound)


def _control(nodes: tuple[Node, ...]) -> list[dict]:
    records: list[dict] = []
    for n in nodes:
        if isinstance(n, Kernel):
            records.append(
                dict(
                    kernel=n.step.name,
                    args=[format_expr(a) for a in n.args],
                    origins=n.origins,
                    line=n.loc.line if n.loc else None,
                )
            )
        elif isinstance(n, Repeat):
            records.append(
                dict(
                    loop=n.variable.id,
                    begin=format_expr(n.begin),
                    end=format_expr(n.end),
                    step=format_expr(n.step),
                    tokens=n.tokens,
                    body=_control(n.body),
                )
            )
        elif isinstance(n, Branch):
            records.append(
                dict(
                    branch=format_expr(n.condition),
                    cache_exit=n.cache_exit,
                    yes=_control(n.yes),
                    no=_control(n.no),
                )
            )
        else:
            raise TypeError(n)
    return records


def describe(plan: Schedule, core: CoreSkeleton = CoreSkeleton()) -> dict:
    g = plan.geometry.physical
    issues = plan.issues(core)
    return dict(
        version=1,
        flash=asdict(FlashLayout.allocate(g, core)) if not issues else None,
        layout=dict(
            gdn_values=g.values,
            gdn_value_stride=g.values // g.keys if g.keys and g.keys == plan.geometry.values else 1,
            ug_tile=g.ug_tile,
            shared_tile=g.expert_tile(g.shared),
            attention_x=g.activation(g.wo, core),
            gdn_x=g.activation(g.out_k, core) if g.keys else None,
            ungated_ones=not g.attn_gate,
        ),
        geometry=asdict(plan.geometry),
        target=asdict(plan.target),
        unsupported=issues,
        numeric_supported=not issues or plan.segmented_reference,
        results=["cache", "last_argmax", "lane_argmax"],
        decode=_control(plan.decode.body),
        prefill=_control(plan.prefill.body),
    )


def compile_firmware(
    plan: Schedule,
    output: Path,
    *,
    ram_bytes: int = 32768,
    prefix: str | None = None,
    hw_root: Path | None = None,
    optimize: str = "s",
    compiled: Compilation | None = None,
    verify: tuple[tuple[int, int, int], ...] = (),
) -> Firmware:
    artifact = compiled or compile_model(plan)
    if artifact.source is not plan:
        raise ValueError("firmware and manifest must use the same captured schedule")
    ram_bytes = min(ram_bytes, artifact.commands.machine.platform.ram_bytes)
    source = artifact.emit_c()
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output, prefix=".stage-") as tmp:
        root = Path(tmp)
        path = root / "model.c"
        path.write_text(source, encoding="utf-8")
        # Build with the full target header and its capability assertions.
        # The board loader checks the versioned artifact set. The published
        # source embeds the same constants for standalone recompilation.
        with TemporaryDirectory(dir=root, prefix=".include-") as include:
            glue = emit_glue(artifact.commands.machine, artifact.requirements)
            (Path(include) / "accel_gen.h").write_text(glue["accel_gen.h"], encoding="utf-8")
            image = build_firmware(
                path, root, ram_bytes=ram_bytes, prefix=prefix, hw_root=hw_root, optimize=optimize,
                include_dirs=(Path(include),), defines=("DF_USE_ACCEL_GEN",),
            )
        # Verification is done before publication. A failed request or
        # hardware deadline cannot replace the previous working bundle.
        checks = []
        for past, count, flags in verify:
            if not 1 <= count <= plan.target.request:
                raise ValueError("invalid verification request length")
            report = artifact.measure((0,)*count, past=past, flags=flags,
                                      binary=image.binary.read_bytes(), timeline=False)
            checks.append(dict(past=past, count=count, flags=flags, cycles=report.cycles,
                               peaks=report.peaks, traffic=report.traffic))
        meta = describe(plan, artifact.commands.machine.core)
        meta["verified_probes"] = checks
        meta["timing"] = asdict(artifact.timing)
        meta["layout"].update(ug_tile=artifact.layout.ug_tile, shared_tile=artifact.layout.shared_tile)
        if meta["flash"]:
            meta["flash"]["ahead"] = artifact.tiles.tile("ATTENTION").pipeline.ahead
        machine = artifact.commands.machine
        variant = json.loads(variant_json(machine))
        check_binary_id(artifact.layout, image.binary.read_bytes(), variant)
        artifact.layout.write(root)
        meta.update(version=2, layout_plan=artifact.layout.document(), board=machine.platform.board,
                    machine_variant=variant, ddr_bytes=dict(artifact.layout), layout_sha256=artifact.layout.digest,
                    machine_sha256=machine.fingerprint, hw_params=machine.hw_params,
                    required_caps=artifact.requirements.mask, policy=asdict(artifact.policy),
                    command_sha256=command_digest(artifact.commands),
                    trials=[asdict(trial) for trial in artifact.trials])
        meta["semantic_sha256"] = {
            mode: sha256(to_json(entry.program, indent=None).encode()).hexdigest()
            for mode, entry in (("decode", plan.decode), ("prefill", plan.prefill))
        }
        meta["bytes"] = {k: v for k, v in asdict(image).items() if isinstance(v, int)}
        meta["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir())}
        meta["optimize"] = optimize
        manifest = root / "firmware.json"
        manifest.write_text(json.dumps(meta, indent=2, default=lambda v: v.name) + "\n", encoding="utf-8")
        for path in sorted(root.iterdir()):
            if path != manifest:
                path.replace(output / path.name)
        manifest.replace(output / manifest.name)
        return replace(
            image,
            elf=output / image.elf.name,
            binary=output / image.binary.name,
            map_file=output / image.map_file.name,
            asm=output / image.asm.name,
            lanes=tuple(output / p.name for p in image.lanes),
        )
