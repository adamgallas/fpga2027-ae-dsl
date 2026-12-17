# 面向 FPGA 推理的 Dataflow DSL 与编译器

**我们设计了一套基于 Python 的数据流 DSL，并实现了配套编译器。通过同一份模型 DSL，可以复现 RISC-V C 代码生成、周期级性能仿真与 Perfetto 轨迹导出，以及逐位精确推理。**

[English](README.md) · [DSL → C 示例](#从-moe-专家选择到-risc-v-c) · [Qwen3 MoE DSL](src/dataflow_dsl/models/modeling_qwen3moe/functions.py) · [Qwen3.5 MoE DSL](src/dataflow_dsl/models/modeling_qwen35_moe/functions.py) · [MIT](LICENSE)

一条命令即可运行完整尺寸的 Qwen3-30B-A3B 和 Qwen3.5-35B-A3B。生成的 C 覆盖 prefill 和 decode。两项仿真各执行一次单 token 解码，覆盖模型的全部层。克隆后默认流程可离线运行，无需 pip 包、预训练权重、GPU、FPGA 或 RISC-V 工具链。

## 一键运行

建议使用 Linux x86-64、**CPython 3.13**、配套开发头文件（`Python.h`）和 C++17 编译器（`c++` 或设置 `CXX`）。预留 2 GiB 可用内存和 500 MiB 磁盘。只有逐位推理需要编译本机扩展。

```sh
git clone https://github.com/adamgallas/fpga2027-ae-dsl.git
cd fpga2027-ae-dsl
python3.13 run.py
```

每个模型应显示三项 `PASS`，最后再显示一次总的 `PASS`。任何一项不符都会返回非零退出码。两个模型合计实测**约 82 秒**，其中编译约 9 秒，仿真与导出约 23 秒，逐位推理约 49 秒。峰值内存约 0.8 GiB。测试环境为 Intel Core Ultra 9 285H 单线程、Ubuntu 20.04、CPython 3.13.9 和 g++ 9.4.0。

## 从 MoE 专家选择到 RISC-V C

在[解码循环](src/dataflow_dsl/models/common/moe.py#L51-L60)中，路由器为每个 token 选择 8 个专家。DSL 用专家编号索引权重，再用路由分数对各专家的输出加权累加。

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

[编译器](src/dataflow_dsl/compiler/experts.py#L96-L130)在编译期确定权重布局。运行时，RISC-V 核通过 `moe_word` 从加速器读取下一个批次的头部。下面是 `out/qwen3-30b-a3b/model.c` 第 536–548 行中 `df_decode` 的循环体，仅调整了空格和换行。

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

**核对一个权重地址。** `read_7` 的低 16 位是专家编号。打开逐位推理生成的 `bitexact.json`，对照[参考结果](reference/qwen3-30b-a3b/expected.json#L51-L61)，第 0 层首先处理专家 9。代入 `layout.json` 中的偏移和步长，得到该专家权重相对本层 MoE 基址的偏移 `139264 + 9 × 2506752 = 22,700,032` 字节。最后的 `DF_T_MUL_ADD_OP` 完成路由加权与累加。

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
