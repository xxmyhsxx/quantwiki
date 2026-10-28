---
title: DecDEC：按当前激活从主存读取量化残差
type: method
tags:
  - weight-quantization
  - reconstruction
  - serving
sources:
  - raw/papers/2026-10-20/decdec
  - raw/repositories/2026-10-20/decdec
updated: 2026-10-28
---

# DecDEC：按当前激活从主存读取量化残差

DecDEC 为单用户、小 batch 的低位 LLM decode 增加动态误差补偿：低位权重常驻 GPU，原权重与低位恢复权重的残差压成 4 bit 存在 CPU；每步按当前激活选择少量输入通道，由 GPU 直接读取这些通道的残差并计算补偿。它用主存容量和 PCIe 访问恢复部分质量，不要求将整个高精度模型放入显存，也不把 CPU 残差预算当作消失。

本页依据 OSDI 2025 正式稿 §3–5 和固定源码 `3fe31a9483d0a474c460cbfa9782e44ba01113d2` 的 APLinear/Any-Precision 补偿主链；未运行模型、编译或复现性能。论文是权重仅量化、消费级 CPU/GPU 平台的方案，不由此推定大 batch GEMM、多用户服务或其他互连也有相同收益。

## 1. 输入通道为什么适合按需补偿

统一使用列输入 $x\in\mathbb R^{d_{\rm in}}$、权重 $W\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$，令低位恢复权重为 $\widehat W$，残差 $E=W-\widehat W$，其独立量化恢复值为 $\widetilde E$。选择输入通道集合 $S$ 后，输出为

$$\widehat y=\widehat Wx+\sum_{i\in S}\widetilde E_{:,i}x_i.$$

当前 $|x_i|$ 很大时，该通道的权重误差可能被放大；完整输入通道又有连续的输出维，适合成段读取。论文和物理存储采用转置布局 $d_{\rm in}\times d_{\rm out}$，所以称被选通道为残差的一“行”；上式逻辑列与物理行是同一对象，不是选择输出通道。（§3、图 3/6。）

排序 $|x_i|$ 是廉价代理，没有同时计算残差列范数与向量方向。真实误差为

$$Wx-\widehat y=\sum_{i\notin S}E_{:,i}x_i+\sum_{i\in S}(E-\widetilde E)_{:,i}x_i.$$

选中通道也只恢复到 $\widehat W+\widetilde E$，并非精确原权重；不同通道误差还能抵消。教学标量例：两项误差原为 $+1,-1$，未补偿总误差为零，若只精确补一项，反而剩下非零误差。因此作者在所测模型上随预算改善的趋势不是任意输入的单调保证。（误差展开与反例为整理者推导。）

## 2. 残差格式与在线选择

残差使用独立于主体量化器的对称均匀 4-bit 表示，每个输出通道一个尺度，码为 $[-7,7]$，通过离线网格搜索选尺度。物理数组每个 int32 打包八个残差值，`DECLinear.load_dec_data` 要求形状为 `(in_features, out_features // 8)`；scale 长度是 `out_features`。CPU 载荷约为 $d_{\rm in}d_{\rm out}/2$ 字节，尺度另计。主体可以是 AWQ 的均匀格式，也可以是 SqueezeLLM/Any-Precision 的码本格式；补偿不要求二者使用同一量化器。（§4.2；`DECLinear.py`。）

每块包含 **1024 个输入通道**，并非总共 1024 块。维度整除时有 $d_{\rm in}/1024$ 块，每块选 $k_{\rm chunk}$ 个，总数 $k=(d_{\rm in}/1024)k_{\rm chunk}$，比例 $\rho=k_{\rm chunk}/1024$。固定代码也处理末尾短块，按实际块长比例向下取整配额。（§4.3；`dec.cu`。）

每块将当前绝对激活分到 32 个幅值桶，从大桶向小桶取数，最后一桶不精确排序。桶边界离线按校准分布设置，在预计第 k 大值附近保留分辨率，并覆盖更大幅值。校准固定的是桶边界，当前输入决定索引。块间固定配额及桶内截断是两层近似：即使最后一桶能精排，某块集中出现许多大值时，也不等于全局精确 top-k。

## 3. 为什么 zero-copy 仍然需要带宽和同步

`create_dec_config_templated` 为 CPU 残差和 scale 分配 `cudaHostAllocMapped` 页锁定区，将原数据复制进去，再取得设备可读地址。运行时 GPU SM 对这些 host 地址发起 PCIe 读，省去逐小行提交 DMA 和持久显存残差副本，实际字节仍跨 PCIe。初始化期间还可能同时保留源 CPU tensor 与映射副本，不能只按单份最终载荷估全部主存峰值。（`dec_config.cu`。）

补偿融合核先把所选索引和激活写入 GPU buffer，`grid.sync()` 后各 block 按输出段读取完整选择集，反量化、乘加，并将结果加到输出。全 grid 同步服务的是“各输出段需要所有已选通道”，不是每个 block 仅使用自己选中的输入块。（§4.3、图 10；`dec.cu`。）

所核 APLinear decode 路径共用同一个输出，靠两路都使用原子累加汇合：

1. `APLinear.forward` 在主流执行 `output.zero_()`，并准备当前输入。
2. `dec_anyprec_templated` 在主流记录入口 event，补偿在主流启动；子流等待该 event 后运行主体 Any-Precision GEMV。
3. 补偿的 `ATOMIC_ADD` 与主体的 `atomicAdd` 都累加到这份已清零输出，没有另一路普通整值写入将补偿覆盖。
4. 子流记录完成 event，主流等待它；主流自身也已顺序完成补偿，之后才加 bias 和消费输出。

入口 event 保证输入/初始化先完成，原子操作保护重叠期间的共享写入，出口 event 保证后续可消费；三者不能互相替代。原子归约顺序仍可能改变有限精度结果。该结论限于所核匹配主体，不能替换成任意使用普通写出的 GEMV。（`APLinear.py`；`decdec.cu`；`anyprec.cu`；`dec.cu`。）

此 APLinear 在输入序列长度大于 1 时走反量化后普通 GEMM，不走该 decode 补偿入口；所以“每层有补偿”不能脱离阶段理解。映射区与 config、stream、event 的完整异常/销毁可达性没有在本轮全面审核。

## 4. 可隐藏预算与 tuner 的实际目标

忽略元数据、启动和争用，主体 b-bit 权重读取量约为 $bd_{\rm in}d_{\rm out}/8$，补偿读取量约为 $4\rho d_{\rm in}d_{\rm out}/8$。要将补偿藏在主体读权重的时间内，大致要求

$$\rho\lesssim\frac b4\frac{B_{\rm PCIe}}{B_{\rm GPU}}.$$

例如 GPU/PCIe 带宽比为 16、主体 3 bit 时，上界估计为 $\rho\le3/64$，对应每 1024 通道最多约 48 个。它假定双方接近带宽上限，未计输出尺度读取、选择、发请求的 SM、并发竞争和启动；不能直接当成实际最优配置。（§5.1；公式为同一带宽模型的改写。）

tuner 先搜索补偿 block 数的上限并粗增各类层的配额，再细增可承担额外延迟的层类型，满足给定线性层 slowdown 目标。目标是尽量增加通道数，不是求模型损失或质量的全局最优。主体越快，可隐藏窗口也可能越小；更多补偿 block 还会争夺主体 SM，不能只看 PCIe 带宽。（§4.4。）

## 5. 作者证据支持的范围

作者在 Llama-3-8B-Instruct、Phi-3-medium-4k-instruct 上评估 AWQ/SqueezeLLM 的 3/3.5/4-bit 主体，质量包括 WikiText PPL、带 CoT 的 BBH 和 GPT-4o 评分的 MT-Bench。3.5 bit 是半数 decoder block 用 3 bit、其余 4 bit，不是一种新物理码。随机、静态与动态精确选取的对照支持所测输入上动态幅值代理的价值；MT-Bench 随预算变化不总明显。（§5.2、图 13–16。）

端到端评估覆盖 RTX 4090/4080S/4070S/4070M/4050M，主体分别接 LUTGEMM 与 Any-Precision，PyTorch 管线使用 `torch.compile`，平均生成 1024 token 的每 token 时间；tuner 目标线性层时间与实际全模型 slowdown 分别报告。论文未由这一协议证明全部 prompt/batch/硬件的收益，本项目也未复现相应数字。（§5.3。）

[EoRA](eora.md)以固定低秩因子补偿任务加权误差，DecDEC 按输入动态选择完整残差通道；[Strata 的专家分层](../implementation/strata-qwen-expert-memory-and-execution.md)决定专家在哪里执行，DecDEC 则保持主体在 GPU，只按需取补偿。这些机制改变的是不同资源与误差环节，组合仍需核预算和执行顺序。

## 来源身份

- *DecDEC: A Systems Approach to Advancing Low-Bit LLM Quantization*，OSDI 2025 正式会议稿，pp.803–819，`https://www.usenix.org/conference/osdi25/presentation/park-yeonhong`。
- `SNU-ARC/DecDEC`，commit `3fe31a9483d0a474c460cbfa9782e44ba01113d2`；配套 Any-Precision 子模块 `a3257d02740cc5757c78673da534b0630ff3a4ea`，`https://github.com/SNU-ARC/DecDEC/tree/3fe31a9483d0a474c460cbfa9782e44ba01113d2`。
