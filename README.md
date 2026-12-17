# Dataflow DSL and compiler for FPGA inference

**We designed a Python dataflow DSL and implemented its compiler. This artifact lets you reproduce RISC-V C generation, cycle-level performance simulation with Perfetto traces, and bit-exact inference from the same DSL programs.**

[中文](README.zh-CN.md) · [DSL → C example](#from-a-routed-expert-to-risc-v-c) · [Qwen3 MoE DSL](src/dataflow_dsl/models/modeling_qwen3moe/functions.py) · [Qwen3.5 MoE DSL](src/dataflow_dsl/models/modeling_qwen35_moe/functions.py) · [MIT](LICENSE)

Both Qwen3-30B-A3B and Qwen3.5-35B-A3B run at full model dimensions. The C covers prefill and decode. Each simulator runs one decode token through every layer. After cloning, the default run works offline without pip packages, pretrained weights, a GPU, an FPGA or a RISC-V toolchain.

## Run

Use Linux x86-64 with **CPython 3.13**, matching development headers (`Python.h`) and a C++17 compiler (`c++` or set `CXX`). Allow 2 GiB free RAM and 500 MiB disk. Only bit-exact execution builds a native extension.

```sh
git clone https://github.com/adamgallas/fpga2027-ae-dsl.git
cd fpga2027-ae-dsl
python3.13 run.py
```

Expect three `PASS` lines per model and a final `PASS`. A mismatch exits nonzero. Both models took **about 82 s** total (9 s compiling, 23 s simulating and exporting traces, 49 s on inference), with 0.8 GiB peak RAM. Tested on one Intel Core Ultra 9 285H thread with Ubuntu 20.04, CPython 3.13.9 and g++ 9.4.0.

## From a routed expert to RISC-V C

In [the decode loop](src/dataflow_dsl/models/common/moe.py#L51-L60), the router chooses eight experts for each token. The DSL uses the expert ID to select weights and the routing score to accumulate each expert’s contribution.

```python
for blk in tiles(cfg.num_experts_per_token):
    batch = routes.read_next_batch()
    expert = P.experts[batch.expert_i.expr]
    output = expert_mlp(x, expert, intermediate_size=cfg.moe_intermediate_size, quant=quant)
    weighted = Vpu.bcast_mul(output, routes.score.pop())
    updated = Vpu.add(weighted, acc.read())
    if Control.when(blk.not_last):
        acc.write(updated)
    else:
        blk.emit(updated)
```

The [compiler](src/dataflow_dsl/compiler/experts.py#L96-L130) fixes the weight layout at compile time. At runtime, `moe_word` reads the next batch header from the accelerator. The following excerpt shows one iteration of `df_decode` in `out/qwen3-30b-a3b/model.c` (lines 536–548, spacing adjusted).

```c
DF_LOCAL uint32_t read_7 = moe_word(cursor_1);
cursor_1 = ((cursor_1 + 1u) + (((read_7 >> 16u) + 1u) / 2u));
DF_LOCAL uint32_t r_8 = df_expert(cmd, x, (x + 2048u), 1u, 0u, 0u, 0u,
    ((base + 139264u) + ((read_7 & 65535u) * 2506752u)));
cmd[DF_REG_RD_ROUTE] = ROUTE_WORD(KIND_WPACK, 4u);  /* #191 */
df_rd(cmd, (((base + 139264u) + ((read_7 & 65535u) * 2506752u)) + 1671168u), 835584u);
cmd[DF_REG_ACT_RANGE] = 0x005fe000u | (x + 2048u);  /* #192 */
cmd[DF_REG_ACT] = CTX_GEMM | 0x00008028u | ((r_8 & 255u) << 7u);  /* #193 */
cmd[DF_REG_KN] = KN_WORD(768u, 2048u);  /* #194 */
cmd[DF_REG_GEMM] = 0u;  /* #195 */
cmd[DF_REG_VPU] = DF_T_COPY_C_OP | 0x00000278u;  /* #196 */
cmd[DF_REG_RW] = 0u;  /* #197 */
cmd[DF_REG_R1] = 0u;  /* #198 */
cmd[DF_REG_VPU] = DF_T_MUL_ADD_OP | 0x01ffc13au;  /* #199 */
```

**Check one address.** The low 16 bits of `read_7` hold the expert ID. In the [bit-exact run](reference/qwen3-30b-a3b/expected.json#L51-L61), `bitexact.json` lists expert 9 first in layer 0. The offset and stride in `layout.json` give `139264 + 9 × 2506752 = 22,700,032` bytes from the layer’s MoE base. The final `DF_T_MUL_ADD_OP` applies the routing score and accumulates the result.

## Expected results

| Model | Layers | Top-k / experts | C source (bytes) | Simulated cycles | Next token ID | Logits checked |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-30b-a3b` | 48 | 8 / 128 | 41,656 | 15,418,654 | 18,267 | 151,936 |
| `qwen3.5-35b-a3b` | 40 | 8 / 256 | 59,579 | 15,526,827 | 25,304 | 248,320 |

Outputs go to `out/<model>/`. Each stage also runs separately. Append `--model qwen3.5-35b-a3b` to select one model.

| Command | Products and checks |
|---|---|
| `python3.13 run.py codegen` | Emit RV32 `model.c`, `layout.json` and `model_layout_gen.h`. Copy `accel.h` and verify all four outputs. |
| `python3.13 run.py perf` | Simulate token `[1]` with 362 prior tokens and fixed synthetic routing at 300 MHz. Check cycles, traffic and trace. Inspect `perf.json` or open `trace.json` in [Perfetto](https://ui.perfetto.dev/). |
| `python3.13 run.py bitexact` | Run token `[1]` from empty state. Compare every little-endian E6M9 word in `logits.bin`, layer routes, KV/GDN state hashes and prediction with the kernel reference. Expect zero faults in `bitexact.json`. |

[weights.py](weights.py) generates deterministic W4 weights on demand (seed 2026, one E6M9 scale per 64 weights). All layers and experts have distinct matrices. Each token activates eight routed experts per layer. The predicted IDs only test numerical reproducibility.

Both simulations regenerate C and check MMIO accesses against the bundled RV32 image. PerfSim includes RV32 instruction timing. See `reference/<model>/expected.json` for exact checks. The target uses a 32,768-token context and a 512-token request limit.

**Optional checks.** `python3.13 run.py reference` recomputes the kernel-level results in about 150 s with NumPy 2.3.5. `python3.13 run.py codegen --rebuild` relinks both images and checks byte identity with the original Xilinx RV32 GCC 13.4.0 toolchain. Set `RISCV_PREFIX` to the path prefix ending in `-`. Other compilers may emit different bytes.
