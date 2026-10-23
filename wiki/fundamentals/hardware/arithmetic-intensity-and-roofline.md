---
title: 算术强度与 roofline 分析
type: concept
tags:
  - gpu
  - performance
  - matmul
sources:
  - raw/repositories/2026-09-21/cs336-lectures
  - raw/papers/2026-09-21/marlin
  - raw/papers/2026-09-21/qserve
updated: 2026-10-23
---

# 算术强度与 roofline 分析

判断算子主要受带宽还是算力限制，可以帮助选择优化方向。当解码中的权重读取占主导时，压缩权重可能缩短耗时；批量增大、计算成本占主导后，仅减少权重流量的收益可能变小。具体结果还取决于实际计算精度和内核开销。本页给出这类判断的记账方法：两个强度量的定义、常见算子的取值，以及由它导出的临界批量。

定义与算例以 Stanford CS336 讲义（本地快照 `lecture_02.py`，含算子算术强度的逐项计算与 roofline 图）为准；临界批量的换算在 MARLIN 论文 §3.1 中给出同形推导（A10、$b_{opt}\approx50$），QServe 论文 §3.1 用同一框架比较 W4A16／W8A8／W4A8。硬件层级结构见 [GPU 的执行模型与存储层次](gpu-execution-and-memory-hierarchy.md)，量化侧的执行分类见 [量化矩阵乘法的缩放与执行路径](../../implementation/quantized-matmul-scaling-execution.md)。

## 1. 先分清两个术语

讲义专门提示这两个缩写发音相同、含义不同：

- **FLOPs**：浮点运算量，衡量「做了多少计算」；
- **FLOP/s**（也写作 FLOPS）：每秒浮点运算次数，衡量「硬件有多快」。

把两者混淆会直接导致错误结论，例如把「权重少了 4 倍」读成「时间少了 4 倍」。

## 2. 两个强度量

讲义把一次计算抽象为三步：输入从内存送到加速器、执行计算、结果写回内存。假设计算与通信可以完全重叠，忽略启动等成本时，理想耗时取两者的较大值；实际耗时通常不小于这个下界：

$$t_{\mathrm{ideal}}=\max\left(t_{\mathrm{compute}},\ t_{\mathrm{memory}}\right),\qquad t_{\mathrm{compute}}=\frac{\mathrm{FLOPs}}{P_{\mathrm{peak}}},\qquad t_{\mathrm{memory}}=\frac{\mathrm{Bytes}}{B}.$$

于是有两个可以比较的量：

- **加速器强度** $I_{\mathrm{acc}}=P_{\mathrm{peak}}/B$：硬件每搬一字节能算多少浮点运算；
- **算术强度** $I=\mathrm{FLOPs}/\mathrm{Bytes}$：这次计算每搬一字节实际做了多少。

在这个双资源模型中，判定规则是：$I<I_{\mathrm{acc}}$ 时受内存带宽限制（memory-bound），$I>I_{\mathrm{acc}}$ 时受算力限制（compute-bound）。讲义给出的 H100 数值是 $P_{\mathrm{peak}}=989.5$ TFLOP/s（BF16，不含稀疏）与 $B=3.35$ TB/s，对应 $I_{\mathrm{acc}}\approx295$ FLOP/Byte。

这个峰值属于 BF16 Tensor Core 矩阵运算。选择 $P_{\mathrm{peak}}$ 时必须同时匹配运算类型与执行单元：ReLU 的比较、GELU 的特殊函数或多项式计算不能直接套用 Tensor Core 峰值。Bytes 与 B 也要针对同一级存储；按 HBM 流量计算的强度应配 HBM 带宽，不能拿 L2 流量搭配 HBM 带宽。下面保留讲义的运算量与最少流量算例，实际瓶颈另按这些条件判断。

## 3. 常见算子的算术强度

以下按讲义的函数逐项列出（输入输出均为 bf16，即每元素 2 字节，$n$ 为元素数或矩阵维度）：

| 计算 | 运算量（讲义计数） | 搬运字节 | 算术强度 | 模型提示与适用条件 |
|---|---:|---:|---:|---|
| ReLU | $n$ 次比较 | $4n$ | $1/4$ | 流量占比高；仍需核比较指令吞吐 |
| GELU | 约 $20n$，依赖近似实现 | $4n$ | 约 $5$ | 需同时核特殊函数或近似计算吞吐 |
| 点积 | $2n-1$ | $4n+2$ | 约 $1/2$ | 流量占比高，归约也可能限制执行 |
| 矩阵向量乘（$n\times n$） | $n(2n-1)$ | $2n+2n^2+2n$ | 约 $1$ | 大权重、低复用时常受带宽限制 |
| 大矩阵乘（$n\times n$ 乘 $n\times n$） | $n^2(2n-1)$ | $6n^2$ | 约 $n/3$ | $n$ 大且有效使用 Tensor Core 时可能受算力限制 |

表中假设每个输入只读一次、输出只写一次，没有计入中间结果、重复加载或额外元数据；GEMM 能否接近这个流量还取决于分块复用。讲义将各项都与同一个 Tensor Core 峰值比较，本页不据此确认逐元素算子的瓶颈。GELU 与 ReLU 的运算数不同，既不能据此推断延迟比，也不能仅因算术强度较低就断言两者一样快；小尺寸、低并行度和具体指令吞吐都需另核。

## 4. roofline 与 MFU

把「算术强度—性能」画成图就是 roofline：横轴是算术强度，每个硬件的可用性能是一条先上升后水平的折线，**拐点就是该硬件的加速器强度**（讲义对 roofline 图的三点说明）。按这个模型，可用性能的上界为

$$P_{\mathrm{roof}}=\min(P_{\mathrm{peak}},BI),\qquad U_{\mathrm{roof}}=\min\left(1,\frac{I}{I_{\mathrm{acc}}}\right).$$

$U_{\mathrm{roof}}$ 是理想利用率上界，不是测量得到的 MFU。讲义 `tensor_operations_flops` 所讨论的实际利用率需要实测耗时：对约定好的运算量 F，有 $U_{\mathrm{measured}}=F/(t_{\mathrm{measured}}P_{\mathrm{peak}})$；模型层面称 MFU 时还要明确模型 FLOPs 的计数口径。高算术强度只说明带宽上界不再更紧，不保证寄存器、指令吞吐、并行度和启动成本都能达到峰值。讲义给出的 MFU 经验值也不能视为每种 kernel 都应达到的指标。

## 5. 由它导出量化研究的两个常用判断

**小批量、权重流量主导的解码可以受益于权重压缩。** 单序列的一步线性层近似 GEMV；多序列批处理把 token 行合成 $M>1$ 的 GEMM，权重可跨行复用。只有权重读取主导且没有被反量化等成本抵消时，降低权重位宽才可能近似按比例减少这部分时间。长上下文还可能由 KV 读取主导，不能把权重流量模型套到整个解码阶段。

**权重读取主导的临界批量可以估算。** 设权重位宽为 $w$ 位、批量为 $b$（即每个权重被使用 $b$ 次）。每个权重占 $w/8$ 字节、贡献 $2b$ 次浮点运算，因此算术强度近似为

$$I\approx\frac{2b}{w/8}=\frac{16b}{w},\qquad \text{受内存限制当且仅当}\quad b<\frac{I_{\mathrm{acc}}\,w}{16}.$$

代入检验：A10 的加速器强度约 200 FLOP/Byte，4 位权重给出 $b<50$——与 MARLIN 论文按「读完一个 4 位权重的时间可执行约 100 次浮点运算」得到的 $b_{opt}\approx50$ 一致；同一算法在 H100（$I_{\mathrm{acc}}\approx295$）上给出 $b<74$。在相同 P_peak 与 B 口径下，位宽越低，同样批量的算术强度越高，反而更接近或进入受算力限制的一侧；批量增大后这个不等式反过来，转向受算力限制，此时低比特的价值从「省流量」变成「用更高吞吐的计算单元」。这正是 QServe 论文用 W4A16 与 W8A8 的交叉点（其估算中 $m\approx78$）讨论精度组合的原因。

比较 W4A16 与 W8A8 等不同执行路径时，P_peak 也可能改变，必须分别重新计算 I_acc，不能只改变位宽而沿用另一计算单元的峰值。

以上换算是本页依据讲义定义与两篇论文同类推导整理，用于量级判断；真实内核还受元数据、启动延迟与访存模式影响，不能直接当作加速比预测。

## 6. 测量口径

- **峰值不等于实测。** 加速比需要相同任务和计时范围下的基线延迟；若另报告利用率，须说明 FLOPs 与峰值口径，不能从规格直接推定。
- **必须绑定数据类型。** 峰值算力随 dtype 变化（BF16／INT8／INT4 不同），带宽通常不变，因此加速器强度也随精度改变；跨精度的 FLOP/s 不能直接比较。
- **必须绑定批量与阶段。** 记录实际线性层的 $M$，即本轮合并处理的 token 行数，而不只记录 prefill/decode 名称。多请求 decode 与分段 prefill 都可能形成 GEMM；[模型计算基础](../model/transformer-autoregressive-inference.md)与 [vLLM 调度](../../implementation/vllm-inference-execution.md)解释阶段和形状的关系。
- **roofline 是上界模型。** 它忽略启动延迟、内存局部性、调度与内核融合，因此能判断瓶颈方向，不能替代实测。

块内复用怎样改变流量见 [分块矩阵乘与融合](../operators/gpu-kernel-computation-patterns.md)；异步执行、缓存策略和有效带宽怎样测量见 [算子正确性与性能测量](../../implementation/kernel-correctness-and-benchmarking.md)。

## 7. 从单算子到真实数据流

本页未运行基准或 profiler。讲义的算例按单独算子计账；真实模型融合后的算术强度需按实际数据流重新计算。块尺度、零点等元数据也会改变每字节可承载的元素数，格式预算见 [FP8 与 Microscaling](../numeric-formats/fp8-and-mx-data-formats.md)与 [GGUF 块格式](../../implementation/gguf-block-quantization-formats.md)。

使用实测 DRAM/L2 字节、硬件计数器与时间线检验这些上界时，见 [GPU 算子性能分析](../../implementation/gpu-kernel-performance-analysis.md)。算法最少字节与 profiler 实际流量需要分开，远低于上界也可能由启动、工作不足或依赖等待造成。

## 来源身份

| 来源 | 版本或快照 |
| --- | --- |
| stanford-cs336/lectures（`https://github.com/stanford-cs336/lectures/tree/8b59b50730766695c2ffedd1a79c50cd09b9eb91`） | `8b59b50730766695c2ffedd1a79c50cd09b9eb91` |
| MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models（`https://arxiv.org/abs/2408.11743v1`） | `arXiv:2408.11743v1` |
| QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving（`https://arxiv.org/abs/2405.04532v3`） | `arXiv:2405.04532v3` |
