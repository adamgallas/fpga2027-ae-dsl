# Dataflow DSL · 复现实验

[English](README.md) · [Qwen3 MoE DSL](src/dataflow_dsl/models/modeling_qwen3moe/functions.py) · [Qwen3.5 MoE DSL](src/dataflow_dsl/models/modeling_qwen35_moe/functions.py)

一次运行即可为两个完整尺寸的模型生成 RISC-V C、模拟单 token 解码性能并验证逐位推理。默认流程可离线运行，无需 pip 包、模型下载、GPU、FPGA 或 RISC-V 工具链。

## 一键运行

建议使用 Linux x86-64、**CPython 3.13**、配套开发头文件（`Python.h`）和 C++17 编译器（`c++` 或设置 `CXX`）。预留 2 GiB 可用内存和 500 MiB 磁盘。只有逐位推理需要编译本机扩展。

```sh
git clone https://github.com/adamgallas/fpga2027-ae-dsl.git
cd fpga2027-ae-dsl
python3.13 run.py
```

每个模型应显示三项 `PASS`，最后再显示一次总的 `PASS`。任何一项不符都会返回非零退出码。两个模型合计实测**约 82 秒**，其中编译约 9 秒，仿真与导出约 23 秒，逐位推理约 49 秒。峰值内存约 0.8 GiB。测试环境为 Intel Core Ultra 9 285H 单线程、Ubuntu 20.04、CPython 3.13.9 和 g++ 9.4.0。

## 预期结果

| 模型 | 层数 | 激活 / 路由专家总数 | C 源码字节数 | 模拟周期 | 预测 token ID | 校验 logits 数 |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-30b-a3b` | 48 | 8 / 128 | 41,656 | 15,418,654 | 18,267 | 151,936 |
| `qwen3.5-35b-a3b` | 40 | 8 / 256 | 59,579 | 15,526,827 | 25,304 | 248,320 |

产物位于 `out/<模型名>/`。下表中的命令可以单独运行，末尾加 `--model qwen3.5-35b-a3b` 可限定模型。

| 命令 | 产物与校验内容 |
|---|---|
| `python3.13 run.py codegen` | 生成 RV32 的 `model.c`、`layout.json` 和 `model_layout_gen.h`，复制 `accel.h` 并校验这四个文件。 |
| `python3.13 run.py perf` | 在 300 MHz 下以固定合成路由模拟输入 `[1]`，历史长度为 362。校验周期、流量和轨迹。查看 `perf.json`，或用 [Perfetto](https://ui.perfetto.dev/) 打开 `trace.json`。 |
| `python3.13 run.py bitexact` | 从空状态输入 `[1]`，与核级参考逐个比较 `logits.bin` 的小端 E6M9 字，同时核验逐层路由、KV/GDN 状态摘要和预测 ID。`bitexact.json` 的 `faults` 应为 0。 |

[weights.py](weights.py) 按需生成 W4 合成权重，种子为 2026，每 64 个权重共享一个 E6M9 缩放因子。每层、每个专家都有独立矩阵，每个 token 在每层激活 8 个路由专家。预测 ID 只用于验证数值复现性。

两项仿真都会重新生成 C，并用包内的 RV32 镜像核对 MMIO 访问。PerfSim 计入 RV32 指令时序。各项校验值见 `reference/<模型名>/expected.json`。部署目标的上下文容量为 32,768，单次请求上限为 512 个 token。

**可选复核**　安装 NumPy 2.3.5 后运行 `python3.13 run.py reference`，约 150 秒可重新计算核级参考结果。运行 `python3.13 run.py codegen --rebuild` 可重新链接并逐字节比对两份镜像。请使用原版 Xilinx RV32 GCC 13.4.0，将 `RISCV_PREFIX` 设为以 `-` 结尾的工具链路径前缀。其他编译器的输出可能不同。
