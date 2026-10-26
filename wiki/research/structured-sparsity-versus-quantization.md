---
title: 2:4 稀疏与继续降位：共同预算、删除能量与量化下限
type: comparison
tags:
  - sparsity
  - quantization-error
  - data-format
  - performance
sources:
  - raw/papers/2026-10-26/24-sparsity
updated: 2026-10-26
---

# 2:4 稀疏与继续降位：共同预算、删除能量与量化下限

从一个量化模型继续压缩，可以保留全部值再降精度，也可以删除一半值以使用半结构化稀疏。两条路线的字节、硬件吞吐和质量并不相同。*Is 2:4 Sparsity Still Worth It?*（arXiv:2610.28947v1）将它们放到同存储预算及同名义 Tensor Core 档位下比较，并区分“仍有更低密集精度可选”与“已经到所用栈的精度下限”。

作者在所测两种 8B 模型、算子和三代 GPU 上发现：下限以上通常应先考虑继续降位；下限上叠加稀疏仍可加速，但质量恢复与实际稀疏格式成为关键成本。这是固定候选和实验范围的结论，不是所有模型、任务及硬件的普遍排序。本页按论文解释，未运行作者程序或设备实验。

## 1. 2:4 的分组轴由计算决定

稀疏 MMA 的一个操作数以保留值和索引表示，沿 GEMM 的归约维度每四个保留两个。一次 GEMM 只有一个操作数使用这种稀疏格式，不能把 A、B 同时减少一半再推算四倍收益。

| 稀疏对象 | 可改写的计算 | 硬件约束的分组轴 |
| --- | --- | --- |
| 权重 W | $Y=XW^\top$ | 输入特征 |
| 线性输入 X | $Y=XW^\top$ | 隐藏特征 |
| Query Q | $S=QK^\top$ | head 维 |
| Key K | $S^\top=KQ^\top$ | head 维 |
| Value V | $O^\top=V^\top P^\top$ | 历史 token |
| 注意力概率 P | $O=PV$ | key 位置 |

权重可离线选掩码、压缩和重训；其余对象在推理时生成，须支付准备成本。尤其 V 按 token 分组，不等于按每个 token 的通道选大值；Q/K 与 V 的稀疏轴不可混用。概率 P 的实验在 softmax 前每四个 logits 保留两个，然后仅在保留项上归一化，已改变整个概率向量，不属于简单的逐项置零误差模型。（Background、Operands and Forced Axes。）

## 2. 同字节比较为何不是稀疏 INT4 对稠密 INT4

对称稠密 INT$b$，每 $g$ 个原元素共享一个 FP16 scale，成本为 $b+16/g$ bit/原元素。硬件元素式 2:4 为每个保留值保存 2 bit 位置码，平均每个原元素多 1 bit，所以稀疏 INT$k$ 为

$$b_{sp}=\frac{k}{2}+1+\frac{16}{g}.$$

因此当 $k=2m$ 时，稀疏 INT$2m$ 与稠密 INT$(m+1)$ 同预算。固定 $g=128$：

| 稀疏配置 | bit/原元素 | 同预算稠密配置 |
| --- | ---: | --- |
| INT8 + 2:4 | 5.125 | INT5 |
| INT6 + 2:4 | 4.125 | INT4 |
| INT4 + 2:4 | 3.125 | INT3 |

2:4 FP16 则需 $16/2+1=9$ bit，已多于 FP8 的约 8 bit。理论上六种掩码可压到 $\log_2(6)/4\approx0.646$ bit/原元素，但那不是这里的硬件编码。零点、尺度布局或分组若改变，预算必须重算。（Equal Bits、附录 Bit Accounting。）

同预算的 INT3/INT5 不要求原生 Tensor Core 支持，因为该比较只问存储与质量，可在计算前反量化。FP4 的块尺度也另计：MXFP4 为 4.25、dense NVFP4 约 4.5 bit/元素。部分实验只能配到相同或更低成本；MXFP4 比对应稀疏 INT6 多 0.125 bit 的例外必须保留，不能把全部比较称作精确等字节。

## 3. 同名义算力又是另一套比较

以 dense BF16/FP16 吞吐为 1，论文的 2 倍档位比较“一个操作数为 2:4 的 FP16 GEMM”和“两个操作数均 FP8/INT8 的 dense GEMM”；4 倍档位在 Blackwell 上比较 sparse FP8 与 dense FP4。名义档位并不要求双方存储相同，也不是实测加速比。

动态输入的计时必须包括各自准备：稀疏侧选择、压缩、写索引及可能的量化，dense 侧也支付量化。静态权重则离线完成准备，只计 kernel。论文稀疏侧用 cuSPARSELt 算法/split-K 穷举，dense 侧用库默认 heuristic；精度最好的动态 shift/variance 修正没有计入稀疏速度。质量配置、timing 配置和搜索投入并不完全一样，不能拼成一套经实测的最佳质量/最快执行同时成立配置。（Measuring Speed。）

L40S、H100、RTX PRO 6000（SM120）的 prefill 线性形状上，sparse FP16 权重相对 dense FP8 的速度比分别为 0.89/0.74/0.84；Blackwell sparse FP8 相对 dense NVFP4 为 0.66。这里小于 1 表示稀疏更慢。把基线固定为 dense FP8 后，sparse FP8 相对同精度基线又有 1.33–1.65 倍；这是换了比较对象，不能将两组比值看成矛盾。FP8 仅是下述 Ada/Hopper 浮点栈的下限，Blackwell 还有 dense FP4 可选。（Speed 表，Llama-3.1-8B、2K–16K token 投影形状中位数。）

“下限”限定为所用格式与推理栈：论文将 Ada/Hopper 的低精度浮点路径取 FP8，Blackwell 取 FP4，存储取实用四位权重；它明确未纳入 Ada 的 INT4 Tensor Core。不能改述成芯片本身绝无更低算术，或所有执行栈都有相同下限。

## 4. 为什么给保留值加精度救不回被删的信息

对按硬件轴分组的张量 $A$，幅值 2:4 丢弃每组两个最小绝对值。定义删除能量占比

$$\rho_{2:4}(A)=\frac{\sum_g(a_{g,small1}^2+a_{g,small2}^2)}{\|A\|_F^2}.$$

它取决于每组内部结构和分组轴。整体直方图或 kurtosis 相同的两个排列，可能有完全不同的删除损失。

固定掩码、未对保留值另作误差补偿时，被删位置的误差与保留位置的量化误差支撑不重叠，张量平方误差可精确相加。令 $e_b(A)$ 为 dense $b$ bit 的相对误差能量，$e_{2m}^{kept}(A)$ 按整个原张量能量归一化，则同预算的张量误差比满足

$$R_{pred}^2=\frac{\rho_{2:4}(A)+e_{2m}^{kept}(A)}{e_{m+1}(A)}.$$

稀疏获胜要求删除能量小于两种舍入误差的差。提高保留值位宽只能减少第二项，不能消除 $\rho$；dense 网格在相应高分辨率近似下，每多一位使步长减半、平方误差约降至四分之一。这解释趋势，不是任意低位宽、裁剪分布下的精确缩放律。（Analysis，式 Energy Loss、Equal Bits。）

例如教学向量 $(10,0.1,9,0.1,0.1,8,0.1,7)$，元素式 2:4 只丢四个 0.1，删除能量为 0.04。若换成两两捆绑的 4:8，按 pair 能量选最好的两个 pair，只能保留 $(10,0.1)$、$(9,0.1)$，删除能量为 113.02。都是 50% 零，合法可保留集合却不同；这个人工反例不代表实际模型的平均比例。

### 张量误差不能直接代替算子与任务误差

对 $Y=XW^\top$、权重误差 $E$，随机输入矩阵的期望输出平方误差为 $\mathbb E\|XE^\top\|_F^2=\operatorname{Tr}(E\Sigma_XE^\top)$，其中 $\Sigma_X=\mathbb E[X^\top X]$；若按 token 平均，两侧同步除以 token 数。只有适当各向同性等条件下，才与 $\|E\|_F^2$ 成固定比例。输入、权重同时量化还含各自误差和交叉项；SparseGPT/GPTQ 的补偿也不是上面的简单基本方法。与 [YAQA](../methods/yaqa.md) 的联系正是：丢失多少能量和这个方向对输出有多贵，是不同问题。

作者的准则在多数对象上能追踪差距和排序，但近胜负边界的稀疏获胜召回很低。概率 P 还因重归一化脱离简单模型；不能将该式当作所有 Attention 结构稀疏的精确预测器。（Testing the Analysis。）

## 5. 算子实验与整模型证据分别到哪里

下限以上实验使用 Llama-3.1-8B-Instruct 和 Qwen3-8B；两侧以同一 128 条、2048 token C4 校准，算子在 8 条 LongBench 与 8 条 C4 文档上测量。每个 cell 固定模型、对象、预算/档位和格式，$R$ 为最佳稀疏配置误差除最佳量化配置误差，再在样本/投影、层之间按 log 中位数聚合。最佳来自声明的等努力菜单，不是所有可能算法的全局最佳。（Methodology、附录 Measurement Details。）

作者在所有存储预算的聚合结果中未见 2:4 获胜；compute cell 中有少数对较弱对手的胜出，但对 FP8/NVFP4 的对应比较没有胜出。这不表示每层、每样本都如此，更不覆盖未测的训练稀疏模型。

整模型检查将一个对象家族在所有层压缩，测 WikiText-2、GSM8K 和部分 RULER。GSM8K 只用前 250 题、8-shot CoT、greedy、256 新 token、无 chat template；RULER 只取五任务、每项 25 个例子、16K 长度。附近 cell 的局部中位数胜者常与整模型不同：少数早期层可能很差，干净输入上的算子测量也没有包含跨层误差传播。PPL、检索、推理三个终点还可相互冲突；未显著差异不等于通过质量等价检验。（Above the Floor、附录 Model-Level Checks；见[模型质量评测](../implementation/model-quality-evaluation.md)。）

## 6. 在量化下限叠加稀疏，质量要怎样恢复

下限实验换用 Llama-3.1-8B base 和其 Sparse-Llama 变体，不能与上节 Instruct 参考混用。Sparse-Llama 已用 13B token 重训；作者另从固定 SparseGPT 掩码开始，为元素式 2:4 和 pairwise 4:8 各做一次 1B token 蒸馏，FineWeb-Edu、同顺序数据、固定掩码、4 张 H100、每学生约 16 小时，未调参多次训练。（At the Floor、附录 Retraining Details。）

| 表中配置 | WikiText-2 PPL | GSM8K（250 题，%） |
| --- | ---: | ---: |
| dense FP8 | 6.36 | 55.2 |
| FP8 + 一次性 2:4 | 17.82 | 2.8 |
| FP8 + 已重训 13B token 的 2:4 | 8.19 | 63.2 |
| FP8 + 本文重训 1B token 的 2:4 | 8.25 | 30.8 |
| dense NVFP4 | 6.98 | 46.0 |
| sparse NVFP4 pairwise + 本文重训 1B token | 10.22 | 13.2 |

两条 FP8 重训路线的 PPL 接近，GSM8K 却相差很大；不能只看 PPL 判断恢复结束。13B 与 1B 的数据和配方不同，也不能把差距完全归因于 token 数。表中高于 dense 的个别准确率是有限题集结果，不证明稀疏提升普遍推理能力。（Stacking 表。）

### Blackwell 的稀疏 FP4 是 pairwise 4:8

在作者核对的 RTX PRO 6000 SM120、cuSPARSELt 0.8.1 路径，连续八值分成四个相邻 pair，只能保留两个 pair；两个 GEMM 操作数的局部尺度均沿归约维每 32 位置共享，dense NVFP4 则为 16。其逻辑成本约为 $4/2+4/8+8/32=2.75$ bit/原元素，不是元素式 2:4 的索引公式。

元素式掩码不能直接送入该设备路径，也不能把元素式稀疏训练模型无损转成 pairwise。论文消融发现模式限制比尺度变粗贡献更大，但结论限所测格式；[SharQ](../methods/sharq.md)另外用稠密残差补信息，已改变计算图，不能套本篇单稀疏路径的误差和成本结论。

## 7. 服务收益保留固定版本和计时条件

作者在单 H100、vLLM 0.11.2、LLM Compressor 0.8.1 上比较 dense base 与重训 Sparse-Llama，使用 CUDA Graph、4096 context、85% memory utilization、关闭 prefix cache。FP8 权重 per-channel、激活 dynamic per-token，LM head 不量化。Prefill 为 64 个各 2048 token 的随机提示，decode 为 256 token、忽略 EOS；三次运行取中位数。这里没有验证其他 vLLM 版本的稀疏支持。

FP8 下，dense/sparse 的 prefill 为 58.9/74.6 千 token/s，约提高 26.7%；decode batch 1 为 198/234 token/s，batch 64 为 8556/9914 token/s；加载权重内存为 8.5/6.1GiB，包含未压缩 embedding/head。作者另用 dense kernel 服务相同稀疏权重，速度收益消失而任务分数不变，支持收益来自稀疏 kernel；整网收益小于线性层收益，因为 Attention 等计算仍存在。（End-to-End Serving 表、Timing Details。）

同表 GSM8K 的 dense/sparse FP8 为 56.8%/61.2%，作者没有检出显著差异；不将其写成证明等价或稀疏质量更优。该表与上节静态质量表来自不同执行路径，保留各自参考和数值。BF16 稀疏服务路径并不更快，decode 小矩阵收益也依设备、缓存和内存带宽而变；四位权重存储下限未在本篇计时。

本次研读正文、位预算/模型检查/计时/重训/FP4 格式附录及代表主表，未重建全部 22 万余配置、逐格复算全部附表或读取匹配作者代码内部。逻辑预算、作者模拟和设备报告分别保留，不据论文推断本项目 A100 或其他栈的实际收益。

## 来源身份

- Is 2:4 Sparsity Still Worth It? Semi-Structured Sparsity versus Quantization in LLM Inference，arXiv:2610.28947v1，`https://arxiv.org/abs/2610.28947v1`；§2–6、附录 Bit Accounting、Measurement/Model Checks、Timing、Sparse FP4、Retraining 及所引表；预算代入和八元素反例为整理者计算。
