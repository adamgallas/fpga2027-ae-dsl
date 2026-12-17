"""Mechanical L3 rendering. No model, kernel, scheduling or layout decisions."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import json
from struct import unpack

from dataflow_image.check import needs_host_id

from ...ir.cmd import (Block, Call, CmdIR, For, HwCmd, If, Index, Kind, Let, Mailbox,
                       Read, Reg, Return, Slot, While, Word, identifier)
from ...kernels.actbuf import Context
from ...machine import MachineInstance, variant_json
from ...machine.codegen import firmware_constants
from ..errors import LoweringError
from .expr import emit_expr


_HOST_WORDS = {2: "HOST_PAST_SEQ_LEN", 3: "HOST_TOKEN_SIZE", 4: "HOST_RUN_FLAGS", 512: "HOST_TOKEN_BASE"}
_COMPARISONS = ("==", "!=", "<", ">", "<=", ">=")
_VPU_CLASSES = ("VEC", "QUANT", "MAX", "FA", "LA", "BARRIER", "RING")


def render(x: Word, *, lane_count: int | None = None,
           widths: Mapping[str, int] | None = None, predicate: bool = False) -> str:
    def child(v: Word, *, test: bool = False) -> str:
        return render(v, lane_count=lane_count, widths=widths, predicate=test)

    op, a = x.op, x.args
    if op == "var":
        return str(x.data)
    if op == "imm":
        return str(x.data) + ("ull" if x.bits == 64 else "u")
    if op == "slot":
        assert isinstance(x.data, Slot)
        return "ctx." + x.data.name.lower()
    if op == "cast":
        return f"((uint{x.bits}_t){child(a[0])})"
    if op == "select":
        return f"({child(a[0], test=True)} ? {child(a[1])} : {child(a[2])})"
    if op == "index":
        idx = x.data
        assert isinstance(idx, Index)
        bindings: dict[str | tuple, str] = dict(idx.bindings)
        bits: dict[str | tuple, int] = {}
        if a:
            for (k, _), arg in zip(idx.bindings, a, strict=True):
                bindings[k], bits[k] = child(arg), arg.bits
        elif widths:
            bits = {k: widths[v] for k, v in idx.bindings if v in widths}
        return emit_expr(idx.expr, idx.facts, bindings, lane_count=lane_count, binding_bits=bits,
                         word_bits=None if predicate else x.bits)
    if op == "call":
        return f"df_{x.data}(cmd" + "".join(","+child(v) for v in a) + ")"
    expr = f"({child(a[0])} {op} {child(a[1])})"
    # Comparisons have C type int. A following shift must stay unsigned.
    return f"((uint32_t){expr})" if op in _COMPARISONS and not predicate else expr


def _decl(x: Word) -> str:
    return f"DF_LOCAL uint{x.bits}_t {render(x)}"


def _read(n: Read, offset: str) -> str:
    """Host and mapping-table blocks have their own pointers in accel.h."""
    def index(name: str) -> str:
        return name if n.offset.op == "imm" and n.offset.data == 0 else f"{name} + {offset}"

    if n.host:
        base = _HOST_WORDS.get(n.base, f"{n.base}u")
        return f"host_block()[{index(base)}]"
    if n.base == Reg.TABLE:
        return f"moe_word({offset})"
    if n.base in (Reg.MOE_STATUS, Reg.MOE_COUNT):
        name = Reg(n.base).name
        return f"((volatile uint32_t *)MOE_BASE)[{index(name)}]"
    if Reg.RESULT < n.base < Reg.PARAMS:
        return f"cmd[{index(f'DF_REG_RESULT + {n.base - Reg.RESULT}u')}]"
    if 0 <= n.base < 256 and n.base in Reg:
        return f"cmd[{index('DF_REG_' + Reg(n.base).name)}]"
    raise LoweringError(f"unknown command read base {n.base}")


def _fields(value: Word) -> Iterator[Word]:
    """Flatten only associative ORs of pure uint32_t operands."""
    if value.op == "|" and value.bits == 32:
        for arg in value.args:
            yield from _fields(arg)
    else:
        yield value


def _packed(cmd: HwCmd, machine: MachineInstance, expr: Callable[[Word], str]) -> str:
    """Spell constant fields together, preserving the signed Index subtrees."""
    fixed = 0
    runtime = []
    for term in _fields(cmd.value):
        if term.op == "imm":
            assert isinstance(term.data, int)
            fixed |= term.data
        else:
            runtime.append(term)

    def shifted(bits: int) -> bool:
        return all(t.op == "<<" and t.args[1].op == "imm" and isinstance(t.args[1].data, int)
                   and t.args[1].data >= bits for t in runtime)

    parts: list[str] = []
    if cmd.reg == Reg.RD_ROUTE and not runtime and (fixed & 7) in Kind:
        kind = Kind(fixed & 7)
        name = "KIND_WKV" if kind == Kind.RAW else f"KIND_{kind.name}"
        return f"ROUTE_WORD({name}, {fixed >> 3}u)" if fixed >= 8 else name
    if cmd.reg == Reg.KN and not runtime:
        return f"KN_WORD({fixed & 65535}u, {fixed >> 16}u)"
    if cmd.reg == Reg.ACT and shifted(3) and (fixed & 7) in Context:
        parts.append(f"CTX_{Context(fixed & 7).name}")
        fixed &= ~7
    elif cmd.reg == Reg.META and shifted(2) and (fixed & 3) != 3:
        parts.append(("META_PUSH_WIDE", "META_PUSH_NARROW", "META_POP")[fixed & 3])
        fixed &= ~3
    elif cmd.reg == Reg.VPU:
        shift = machine.vpu.template_id_bits + 25
        cls = fixed >> shift
        if not runtime and cls == 0:
            row = machine.vpu.decode(fixed)
            parts.append(f"DF_T_{row.name}_OP")
            fixed ^= row.opcode
        elif 0 < cls < len(_VPU_CLASSES):
            parts.append(f"(VCLS_{_VPU_CLASSES[cls]} << {shift})")
            fixed &= (1 << shift) - 1
    if fixed or not (parts or runtime):
        parts.append(f"0x{fixed:08x}u" if parts or fixed > 255 else f"{fixed}u")
    parts.extend(expr(t) for t in runtime)
    return " | ".join(parts)


def emit_body(block: Block, depth: int = 1, *, machine: MachineInstance,
              bindings: Mapping[str, int] | None = None) -> Iterator[str]:
    """Render a scheduled block using the widths of enclosing function parameters."""
    widths = dict(bindings or {})

    def expr(value: Word, *, test: bool = False) -> str:
        return render(value, lane_count=machine.core.m, widths=widths, predicate=test)

    def nested(body: Block) -> Iterator[str]:
        return emit_body(body, depth+1, machine=machine, bindings=widths)

    def declare(var: Word) -> str:
        widths[str(var.data)] = var.bits
        return _decl(var)

    pad = "    " * depth
    for n in block:
        if isinstance(n, HwCmd):
            value = _packed(n, machine, expr)
            text = f"cmd[DF_REG_{n.reg.name}] = {value};  /* #{n.origin.pc} */"
        elif isinstance(n, Read):
            text = f"{declare(n.dest)} = {_read(n, expr(n.offset))};"
        elif isinstance(n, Mailbox):
            text = f"host_block()[HOST_MBOX0 + {expr(n.index)}] = {expr(n.value)};"
        elif isinstance(n, Let):
            left = declare(n.dest) if n.declare else expr(n.dest)
            text = f"{left} = {expr(n.value)};"
        elif isinstance(n, Call):
            left = declare(n.result)+" = " if n.result is not None else ""
            text = f"{left}df_{n.name}(cmd" + "".join(","+expr(v) for v in n.args) + ");"
        elif isinstance(n, Return):
            text = f"return {expr(n.value)};"
        elif isinstance(n, For):
            var = expr(n.var)
            yield pad + f"for ({declare(n.var)} = {expr(n.begin)}; {var} < {expr(n.end)}; {var} += {expr(n.step)}) {{"
            yield from nested(n.body)
            del widths[var]
            text = "}"
        elif isinstance(n, (If, While)):
            keyword = "if" if isinstance(n, If) else "while"
            yield pad + f"{keyword} ({expr(n.condition, test=True)}) {{"
            yield from nested(n.yes if isinstance(n, If) else n.body)
            if isinstance(n, If) and n.no:
                yield pad + "} else {"
                yield from nested(n.no)
            text = "}"
        else:
            raise TypeError(n)
        yield pad + text


def _publish_host_id(program: CmdIR) -> bool:
    machine = program.machine
    return program.layout.geometry is not None and needs_host_id(json.loads(variant_json(machine)))


def emit_functions(program: CmdIR) -> str:
    """Shared unit up through the entry procedure, before the host-specific main."""
    machine = program.machine
    if machine.vpu.template_id_bits != 4 or any(n.reg == Reg.VEC_WIDE for n in program.commands()):
        raise LoweringError("wider VEC template IDs are simulation-only on the current RV32 MMIO ABI")
    out = [
        "/* Generated from CmdIR. Store numbers refer to Origin.pc in cmd.json. */",
        '#include "accel.h"',
        "#ifdef DF_USE_ACCEL_GEN",
        '#include "accel_gen.h"',
        f'_Static_assert(__builtin_strcmp(DF_MACHINE_FINGERPRINT, "{machine.fingerprint}") == 0,',
        '               "accel_gen.h does not match the selected machine");',
        "#else",
        "/* Standalone bundle. Same definitions as the matching accel_gen.h. */",
        *firmware_constants(machine),
        "#endif",
        "#define DF_LOCAL __attribute__((unused))",
        f'/* Image ABI {program.layout.digest} */',
    ]
    if _publish_host_id(program):
        # The same object is the offline bundle identity and the boot-time
        # progress window payload. Both processor interfaces are little-endian.
        payload = bytes.fromhex(program.layout.digest + machine.fingerprint)
        words = ", ".join(f"0x{w:08x}u" for w in unpack("<16I", payload))
        out.extend(["#define DF_HOST_ID_ABI 1u",
                    "static const uint32_t df_host_id[16] __attribute__((used, retain)) = {" + words + "};"])
    elif program.layout.geometry is not None:
        # The linker removes unused .rodata. Keep the 32-byte identity reachable
        # in the final binary, including standalone builds using --gc-sections.
        literal = ",".join(str(x) for x in bytes.fromhex(program.layout.digest))
        out.append("static const unsigned char df_layout_id[32] "
                   "__attribute__((used, retain)) = {" + literal + "};")
    for key, value in program.defines:
        name = program.layout.macro_prefix + key
        if not identifier(name) or not isinstance(value, int):
            raise LoweringError("invalid firmware constant")
        out.append(f"#define {name} {value}{'ull' if key == 'DDR_BASE' or value > 0xffffffff else 'u'}")
    out.append("typedef struct {")
    for var in program.slots:
        assert isinstance(var.data, Slot)
        out.append(f"    uint{var.bits}_t {var.data.name.lower()};")
    out.extend(["} df_ctx_t;", "static df_ctx_t ctx;"])
    for f in program.functions:
        result = f"uint{f.result_bits}_t" if f.result_bits else "void"
        inline = "inline " if f.inline else ""
        pars = "DF_LOCAL volatile uint32_t *cmd" + "".join(", "+_decl(a) for a in f.args)
        out.append(f"\nstatic {inline}{result} df_{f.name}({pars}) {{")
        out.extend(emit_body(f.body, machine=machine, bindings={str(a.data): a.bits for a in f.args}))
        out.append("}")
    return "\n".join(out) + "\n"


def emit_commands(program: CmdIR) -> str:
    out = ["\nint main(void) {", "    volatile uint32_t *cmd = cmd_block();", "    df_init(cmd);"]
    if _publish_host_id(program):
        out.extend(["    /* Publish DSL1 last. Host words 0x20..0x27 remain available for progress. */",
                    "    volatile uint32_t *host = host_block();",
                    "    host[0x2fu] = 0u;",
                    "    for (uint32_t i = 0; i < 16u; ++i) host[0x30u + i] = df_host_id[i];",
                    "    host[0x2fu] = 0x314c5344u;"])
    out.extend(["    for (;;) {", "        wait_run();", f"        report_done(df_{program.entry}(cmd));",
                "    }", "}", ""])
    return emit_functions(program) + "\n".join(out)
