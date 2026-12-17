# Dataflow DSL · Artifact evaluation

[中文](README.zh-CN.md) · [Qwen3 MoE DSL](src/dataflow_dsl/models/modeling_qwen3moe/functions.py) · [Qwen3.5 MoE DSL](src/dataflow_dsl/models/modeling_qwen35_moe/functions.py)

Compile both full-size models, simulate one decode request per model, and check bit-exact inference. The default run works offline with no pip packages, checkpoint, GPU, FPGA or RISC-V toolchain.

## Run

Use Linux x86-64 with **CPython 3.13**, matching development headers (`Python.h`) and a C++17 compiler (`c++` or set `CXX`). Allow 2 GiB free RAM and 500 MiB disk. Only bit-exact execution builds a native extension.

```sh
git clone https://github.com/adamgallas/fpga2027-ae-dsl.git
cd fpga2027-ae-dsl
python3.13 run.py
```

Expect three `PASS` lines per model and a final `PASS`. A mismatch exits nonzero. Both models took **about 82 s** total (9 s compiling, 23 s simulating and exporting traces, 49 s on inference), with 0.8 GiB peak RAM. Tested on one Intel Core Ultra 9 285H thread with Ubuntu 20.04, CPython 3.13.9 and g++ 9.4.0.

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
