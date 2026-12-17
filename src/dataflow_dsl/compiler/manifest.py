"""Human-readable command tree and reproducible hashes for published firmware."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import TYPE_CHECKING

from ..ir.cmd import CmdIR, Index, Word
from ..ir.expr import format_expr
from ..ir.nodes import SourceSpan

if TYPE_CHECKING:
    from .compile import Compilation


def _record(node: object) -> object:
    if isinstance(node, Enum):
        return f"{type(node).__name__}.{node.name}"
    if isinstance(node, SourceSpan):
        return dict(file=node.file.rsplit("/src/", 1)[-1], line=node.line, column=node.column,
                    call_path=[s.split(" at ")[0] for s in node.call_path])
    if isinstance(node, Index):
        # Bounds proofs are consumed by the emitter. Retain the original
        # expression and its bindings, independent of the spelling of C.
        return dict(expr=format_expr(node.expr), bindings=node.bindings)
    if isinstance(node, Word):
        return [node.op, node.bits, _record(node.data), *(_record(a) for a in node.args)]
    if isinstance(node, frozenset):
        return [_record(item) for item in sorted(node, key=str)]
    if isinstance(node, tuple):
        return [_record(item) for item in node]
    if is_dataclass(node) and not isinstance(node, type):
        return {"type": type(node).__name__,
                **{f.name: _record(getattr(node, f.name)) for f in fields(node)}}
    if node is None or isinstance(node, (int, str, bool)):
        return node
    raise TypeError(f"unrecognized command field {type(node)!r}")


def describe_commands(cmd: CmdIR) -> dict[str, object]:
    return dict(version=1, machine_sha256=cmd.machine.fingerprint, layout_sha256=cmd.layout.digest,
                requirements=cmd.requirements, entry=cmd.entry, defines=dict(cmd.defines),
                slots=_record(cmd.slots), functions=_record(cmd.functions))


def command_digest(cmd: CmdIR) -> str:
    return sha256(json.dumps(describe_commands(cmd), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def describe_passes(artifact: Compilation) -> dict[str, object]:
    """Inspectable pass products. The semantic IR has a separate lossless codec."""
    from .deploy import describe
    from .issue import order
    ir, program = artifact.engines, artifact.commands
    windows = [
        dict(queues=[[q.name for q in sorted(b.queues, key=str)] for b in win.bundles],
             bundles=_record(win.bundles), dependencies=[sorted(e) for e in win.dependencies()],
             issue=order(win, program.machine.core.dot_beats, hoist=artifact.policy.hoist))
        for win in ir.windows
    ]
    return {
        "control": describe(artifact.source, program.machine.core),
        "tiles": dict(tasks=_record(artifact.tiles.leaves), control=_record(artifact.tiles.control),
                      policy=_record(artifact.policy), trials=_record(artifact.trials)),
        "engines": dict(functions=_record(ir.functions), windows=windows),
        "cmd": describe_commands(program),
        "layout": program.layout.document(),
        "requirements": _record(artifact.requirements),
    }
