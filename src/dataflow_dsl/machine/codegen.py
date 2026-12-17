"""Generate matching C and SystemVerilog constants, template ROM and compatibility predicates.

The optional read-only capability block is an *interface proposal*. No address
is assumed for it. The legacy hardware only exposes the HW_PARAMS register.
"""
from __future__ import annotations

from ..ir.cmd import Reg
from .core import WeightFormat
from .instances import Capability, MachineInstance, Requirements
from .variant import variant_json


def _words(machine: MachineInstance, req: Requirements) -> tuple[tuple[str, int, int, str], ...]:
    """Each entry is a hardware word, a firmware constant and a compatibility operator."""
    core, e = machine.core, machine.engines
    actual = sum(1 << i for i, w in enumerate(WeightFormat) if w in core.supported_wfmt)
    need = sum(1 << i for i, w in enumerate(WeightFormat) if w in req.weight_formats)
    rows = [("HW_CAPS", machine.mask, req.mask, "subset"), ("HW_PARAMS", machine.hw_params, 0, "legacy"),
            ("W_FORMATS", actual, need, "subset"), ("TICKET_BITS", core.ticket_bits, req.ticket_bits, "=="),
            ("LA_HEADS", e.la.heads_per_admission if e.la.enabled else 0, req.la_heads, "==" if req.la_heads else "skip")]
    for name, value in machine.limits.items():
        rows.append((name.upper(), value, getattr(req, name), ">="))
    for i in range(0, 64, 8):
        rows.append((f"TEMPLATE_HASH_{i // 8}", int(machine.vpu.table_hash[i:i+8], 16),
                     int(req.table_hash[i:i+8], 16), "=="))
    if max(e.moe.supported_topk | req.topk) > 256:
        raise ValueError("top-k exceeds the 256-bit capability bitmap")
    for i in range(8):
        def bitmap(values: frozenset[int]) -> int:
            return sum(1 << ((k - 1) % 32) for k in values if (k - 1) // 32 == i)

        rows.append((f"TOP_K_{i}", bitmap(e.moe.supported_topk) if e.moe.enabled else 0, bitmap(req.topk), "subset"))
    if any(not 0 <= v < 1 << 32 for _, actual, need, _ in rows for v in (actual, need)):
        raise ValueError("capability field exceeds 32 bits")
    return tuple(rows)


def firmware_constants(machine: MachineInstance) -> tuple[str, ...]:
    """C names consumed by model.c, also embedded in standalone v1 bundles."""
    suffix = "u" if machine.vpu.template_id_bits == 4 else "ull"
    return (
        *(f"#define DF_REG_{reg.name} 0x{reg:02x}u" for reg in Reg
          if 0 <= reg < 256 and reg != Reg.VEC_WIDE),
        *(f"#define DF_T_{row.name}_OP 0x{row.opcode:x}{suffix}" for row in machine.vpu.templates),
    )


def emit_glue(machine: MachineInstance, requirements: Requirements | None = None) -> dict[str, str]:
    """Produce a complete in-memory bundle. Consumers choose the output directory."""
    core = machine.core
    req = requirements or Requirements(m=core.m, n=core.n, axpy_groups=core.axpy_groups,
                                       mtp_double_rate=machine.engines.la.mtp_double_rate,
                                       ticket_bits=core.ticket_bits, table_hash=machine.vpu.table_hash)
    machine.require(req)
    bits = machine.vpu.template_id_bits
    fingerprint = machine.fingerprint
    rows = _words(machine, req)
    header = [
        "#ifndef DF_ACCEL_GEN_H", "#define DF_ACCEL_GEN_H", "#include <stdint.h>",
        f'#define DF_MACHINE_FINGERPRINT "{fingerprint}"',
        f"#define DF_VEC_ID_BITS {bits}u", f"#define DF_HW_WORDS {len(rows)}u",
        f"#define DF_CLASS_SHIFT {bits+25}u",
        f"#define DF_REQUIRED_CAPS 0x{req.mask:08x}u",
        f"#define DF_M {core.m}u", f"#define DF_N {core.n}u",
        f"#define DF_AXPY_GROUPS {core.axpy_groups}u",
        f"#define DF_STATE_WRITE_BYTES {machine.engines.la.state_write_bytes}u",
        *firmware_constants(machine),
    ]
    sv = [
        "`default_nettype none", "package machine_gen_pkg;",
        f"    localparam logic [255:0] MACHINE_FINGERPRINT = 256'h{fingerprint};",
        f"    localparam int VEC_ID_BITS = {bits};",
        f"    localparam int CLASS_SHIFT = {bits+25};",
        f"    localparam int HW_WORDS = {len(rows)};",
        f"    localparam int M = {core.m};",
        f"    localparam int N = {core.n};",
        f"    localparam int AXPY_GROUPS = {core.axpy_groups};",
        f"    localparam int STATE_WRITE_BYTES = {machine.engines.la.state_write_bytes};",
    ]
    assertions = []
    for cap in Capability:
        value = int(bool(machine.mask & cap))
        header.append(f"#define DF_HAS_{cap.name} {value}u")
        sv.append(f"    localparam bit HAS_{cap.name} = 1'b{value};")
    # The route numbers, beat/capacity units and event directions must agree
    # across dispatch and firmware even if the external MMIO ABI is unchanged.
    def plugin_constant(name: str, number: int) -> None:
        if not 0 <= number < 1 << 32:
            raise ValueError(f"plugin constant out of range: {name}")
        header.append(f"#define DF_{name} {number}u")
        sv.append(f"    localparam logic [31:0] {name} = 32'd{number};")

    for plugin in machine.plugins:
        prefix = f"PLUGIN_{plugin.engine.name}"
        for j, offset in enumerate(plugin.mmio_slots):
            plugin_constant(f"{prefix}_MMIO_{j}", offset)
        for kind, streams in (("RD", plugin.dma_rd_sinks), ("WR", plugin.dma_wr_srcs)):
            for j, stream in enumerate(streams):
                stem = f"{prefix}_{kind}_{j}"
                plugin_constant(stem + "_ROUTE", stream.route)
                plugin_constant(stem + "_BEAT_BYTES", stream.beat_bytes)
                plugin_constant(stem + "_CAPACITY_BYTES", stream.capacity_bytes)
        for port in plugin.lane_ports:
            plugin_constant(f"{prefix}_PORT_{port.name}", 1)
        for consume in (False, True):
            mask = sum(1 << event.bit for event in plugin.sync_events if event.consume == consume)
            plugin_constant(f"{prefix}_{'CONSUME' if consume else 'LEVEL'}_MASK", mask)
    guards = []
    for i, (name, actual, need, match) in enumerate(rows):
        header.extend((f"#define DF_{name} 0x{actual:08x}u", f"#define DF_IDX_{name} {i}u"))
        sv.append(f"    localparam logic [31:0] {name} = 32'h{actual:08x};")
        if match == "skip" or not need and match in (">=", "subset"):
            continue
        if match == "legacy":
            expr = req.c_guard("v")
        elif match == "subset":
            expr = f"((v & 0x{need:x}u) == 0x{need:x}u)"
        else:
            expr = f"(v {match} 0x{need:x}u)"
        guards.append(expr.replace("v", f"p[DF_IDX_{name}]"))
        assertions.append(f'_Static_assert({expr.replace("v", f"DF_{name}")}, "incompatible {name}");')
    header.extend((*assertions, "static inline int df_hw_compatible(volatile const uint32_t *p) {",
                   "    return " + " &&\n           ".join(guards) + ";", "}"))
    sv.extend(("    function automatic logic [31:0] hw_caps_word(input int i);", "        case (i)"))
    sv.extend(f"            {i}: hw_caps_word = {name};" for i, (name, _, _, _) in enumerate(rows))
    sv.extend(("            default: hw_caps_word = '0;", "        endcase", "    endfunction", "",
               "    typedef struct packed {", "        logic valid, ports_known;",
               "        logic need_p, need_q, need_c;", "        logic [1:0] pair_mode;",
               "        logic [4:0] wb_cycles, acc_cycles, max_cycles;", "        logic acc_en, max_en;",
               "    } tmpl_t;", "    function automatic tmpl_t decode_template(",
               "        input logic [VEC_ID_BITS+24:0] vec);", "        tmpl_t t;", "        t = '0;"))
    # Later matches override base rows, exactly as reserved selector bits do on legacy hardware.
    for row in machine.vpu.templates:
        prefix = f"DF_T_{row.name}"
        header.extend((f"#define {prefix} {row.code}u",
                       f"#define {prefix}_SEL_MASK 0x{row.selector_mask:x}u",
                       f"#define {prefix}_INPUTS {row.inputs if row.inputs is not None else -1}",
                       f"#define {prefix}_PAIR {row.pair_mode}u",
                       f"#define {prefix}_ACC {row.acc_cycles if row.acc_cycles is not None else -1}",
                       f"#define {prefix}_MAX {row.max_cycles if row.max_cycles is not None else -1}",
                       f"#define {prefix}_WB {row.wb_cycles}u"))
        condition = f"vec[VEC_ID_BITS+24:25] == {bits}'d{row.code}"
        if row.selector_mask:
            condition += f" && (vec[9:0] & 10'h{row.selector_mask:x}) == 10'h{row.selector_value:x}"
        sv.extend((f"        if ({condition}) begin", f"            // {row.name}",
                   f"            t = {{1'b1, 1'b{int(row.inputs is not None)}, 3'd{row.inputs or 0}, 2'd{row.pair_mode},"
                   f" 5'd{row.wb_cycles}, 5'd{row.acc_cycles or 0}, 5'd{row.max_cycles or 0},"
                   f" 1'b{int(row.acc_cycles is not None)}, 1'b{int(row.max_cycles is not None)}}};",
                   "        end"))
    for row in machine.vpu.disabled_selectors:
        sv.append(f"        if (vec[VEC_ID_BITS+24:25] == {bits}'d{row.code}"
                  f" && (vec[9:0] & 10'h{row.selector_mask:x}) == 10'h{row.selector_value:x}) t = '0;")
    header.extend(("#endif", ""))
    sv.extend(("        return t;", "    endfunction", "endpackage", "`default_nettype wire", ""))
    return {"accel_gen.h": "\n".join(header), "machine_gen_pkg.sv": "\n".join(sv),
            "variant.json": variant_json(machine)}
