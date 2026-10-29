---
title: TwinPrune：分开压缩预填 token 与解码视觉 KV
type: method
tags:
  - vlm
  - token-pruning
  - kv-cache
  - evaluation
sources:
  - raw/papers/2026-10-21/twinprune
  - raw/repositories/2026-10-21/twinprune
  - raw/papers/2026-10-26/pope-token-set-audit
updated: 2026-10-30
---

# TwinPrune：分开压缩预填 token 与解码视觉 KV

TwinPrune 用同一份空间特征差异分数控制两个操作：prefill 中压缩视觉序列，减少后续语言层工作；prefill 结束后驱逐视觉 KV，减少后续生成读取的缓存。两者可以分别启用，也可以组合，但发生时间、压缩对象和质量风险不同。论文的另一项贡献是指出：只看第一个答案 token 的评分协议，无法测出该 token 已确定之后才发生的 KV 删除的影响。

本页依据 arXiv:2610.17530v2 的 11 页 PDF、同版 TeX，以及官方仓库 commit `3d6e26c885fe2af1b0fce36a231e54cd13444e5b` 的 README、文件树与方法图片。**该版未包含所引补充材料**，`appendix_refs.tex` 明写 appendix omitted；仓库仅有说明、图片和网页，没有可执行算法。下文区分主文能确认的操作、图示意图和未取得的实现细节，未运行模型或核验作者性能。

## 1. 为什么先确定评分能看到哪个阶段

设 prefill 最后一个输入位置的 hidden state 为 $h_T$，贪心生成的第一个 token 为

$$y_1=\arg\max_v[W_oh_T]_v.$$

如果在这个前向之后才删缓存，$h_T$ 及已经算出的 logits 不变；修改后的缓存从计算 $y_2,y_3,\ldots$ 才开始起作用。若评分只读取 $y_1$ 或固定候选集合上的首步 argmax，分数就对这次后置驱逐不敏感。（§3.1，式 1。）

这个结论有三个条件：prefill 本身未被修改、首步 logits 先于驱逐产生、评分确实只依赖首步。它不意味着首 token 对 **prefill 压缩** 不敏感，也不意味着名为 POPE、MMBench 或 ScienceQA 的所有评测代码都使用单步提取。自由生成再解析完整回答时，需要按真实提取规则判断；词面上回答很短也不能替代这个检查。首步 Yes/No 提取的另一种风险见 [POPE token 集合审计](../implementation/pope-token-set-audit.md)。

作者把所用的首步评分称为 prefill probe，把 TextVQA 全答案 exact match、DocVQA 的 ANLS 编辑距离和 MM-Vet 的完整回答评判称为 full-pipeline probe。后者能观察两阶段共同影响，若要归因还须分别控制 prefill 与 decode 的改动。

在 InternVL-3.5-8B 的表 1，decode 删掉全部视觉 KV 后，TextVQA 预测字符串相对完整模型的变化率约为 45.5%，MMBench/POPE/SQA 对应为 0.54%/0.38%/0.20%。这支持所测协议的阶段差异；后三个非零数未由主文解释，不能改写成实测严格零变化。变化率也不是准确率下降幅度。

还要把“首步读出是否忠实”与“首步是否覆盖干预”分开。Prefill 改动可能只改变非胜出候选的 logits，错误的候选集合便能在实际首 token 不变时制造分数变化；但如果仅在首步 logits 固定之后删 KV，即使提取器有错，它读取的同一份首步 logits 也不会因此改变。修复提取器解决前一问题，完整生成评分才能进一步观察后置驱逐；两个条件不能互相替代。（按 §3.1 的时序和 POPE 审计机制所作的整理者解释。）

## 2. 所谓密度实际测量邻域差异

在规则 $H\times W$ 视觉网格上，以某一层 hidden state $x_{ij}\in\mathbb R^d$ 定义

$$\rho_{ij}^{(w)}=1-\frac1{|\mathcal N_w(i,j)|}\sum_{(i',j')\in\mathcal N_w(i,j)}
\frac{\langle x_{ij},x_{i'j'}\rangle}{\|x_{ij}\|\|x_{i'j'}\|},\qquad
\rho_{ij}=\max_{w\in\{3,5,7\}}\rho_{ij}^{(w)}.$$

邻域不含自身。邻居方向相似时，$\rho$ 低；局部结构变化大时，$\rho$ 高。因此论文的 density 不是“附近 token 越多越高”，而是局部非冗余代理。它不直接使用问题文本，不证明高分位置必定包含答案，也不证明局部平滑区域可无损删除。（§4.1，式 2。）

主文称一次早层计算的分数供两阶段复用，但不应把“评分器不显式读问题”推广成任何层 hidden 都与问题无关；后者仍取决于模型模板与因果可见关系。边缘窗口、零范数、不同裁块的网格边界和具体层插入接口，当前材料未给完整实现契约。

## 3. Prefill 先选代表点，合并细节仍有缺口

在选定层 $L$，对 $N$ 个视觉 token 保留 $k=\lceil N(1-r)\rceil$ 个代表。$r$ 在这里是**删除率**。先把 $\rho$ 归一化为 $\tilde\rho\in[0,1]$，定义余弦距离 $D_{ij}=1-\langle\hat x_i,\hat x_j\rangle$，从最大 $\rho$ 的位置起步。之后维护每个未选点到已选集合的最近距离：

$$m_j=\min_{i\in S}D_{ij},\qquad
s=\arg\max_{j\notin S}(m_j+\beta\tilde\rho_j),\qquad
m_j\leftarrow\min(m_j,D_{sj}).$$

默认 $\beta=0.3$。$m_j$ 优先补当前代表未覆盖的方向，$\rho$ 偏向局部有变化的点；选中一个新代表后，所有候选的最近距离都更新，再做下一次选择。$\beta=0$ 去掉密度偏好，但首 seed 仍按密度确定，不能据此断言与任意 FPS 实现逐点一致。（§4.2，式 3。）

论文图 3 和摘要称，把低分 source token 合并进高分 destination anchors，再传给后续层；§4.2 则详细写了上述选择递推、选中索引排序和未选 KV 行删除。**该版没有交代 source 怎样匹配 destination、按什么权重更新代表、合并后密度如何对应到各层 KV**。这些内容指向未提交的完整算法附录，仓库 README 也没有补齐。因此可以解释“保留代表并汇入其他内容”的设计意图，但不能把最近邻均值、加权和或直接丢弃任选一种当作已核方法。

选中索引排序只能保持物理顺序，不能单独确定 RoPE 坐标或合并语义；这些接口为何不同，见 [视觉 token 的成员与位置](../fundamentals/model/vision-language-model-tokens-and-quantization.md)。

主文还报告两类 Triton kernel 和按 $(N,D,k,\beta)$ 缓存的 CUDA Graph，用来减少逐次 FPS 的启动开销。这是作者实现描述，固定仓库没有对应源码。固定窗口的局部密度可随 $N$ 线性增长，但主文的两两距离矩阵有 $N^2$ 个元素，$k$ 步选点也需反复更新候选；不能把局部评分的复杂度写成整个选择与合并过程对 $N$ 总是线性。

## 4. Decode 在预填结束时一次性删视觉 KV

令 $N_{\rm post}$ 是 prefill 压缩后的视觉数量，decode 保留率为 $q$。论文保留

$$k_{\rm dec}=\lceil N_{\rm post}q\rceil$$

个最高密度视觉位置对应的 KV，其余视觉 KV 在边界处一次性驱逐；文本 KV 不属于这次视觉选集。保留者继续使用原先已经做过 RoPE 旋转的 key，不重旋转；后续 query 的坐标沿原始 prompt 长度续接，不按短缓存重编号。（§4.3。）论文写作 `original_prefill_length+1`，具体零起始/一起始约定未核，不能直接当作任意框架的数组索引公式。

这与生成过程中不断更新的滑动窗口不同，也不因先删一次就免去后续生成 token 的 KV 增长。若同时启用 prefill，$q$ 的分母是 $N_{\rm post}$，不是原始 $N$；不计取整时，先留一半、再留四分之一，最终视觉位置约为原来的八分之一。被删后尚能生成第一个 token，不能证明后续仍可回看同样证据。

“两阶段独立”指两种开关可分别控制，不是质量损失可相加、计算与内存完全解耦。Prefill 也会改变可用 KV 与表征；合并后 score/KV 的完整对应仍受上一节材料缺口限制。

## 5. 哪些结果有可读的主表支持

主文实验覆盖 InternVL-3.5 的 2B/4B/8B/38B、Qwen3-VL 的 2B/4B 与 LLaVA-1.5-7B；实验集群为 RTX A6000 48 GB，38B 分在两卡。表 2 的 prefill 计时单独注明 InternVL-3.5-8B、batch=8、HD 12 tiles、3,072 个视觉 token。$L=0$、删除 80% 的 B3 行报告 3.24 倍 prefill speedup，主文另列每样本 487.7→150.8 ms；它不是完整回答延迟或在线服务吞吐。

同表 B3 的 Avg-4 为 0.8003，完整模型为 0.8411，且 FastV 的 TextVQA 单项和速度高于本方法；因此不能把 3.24 倍解释成质量无损或每项最优。表内部分方法行仍标为 `CAC (ours)`，按表的作者归属记录，不据旧标签推定另有已取得实现。带 LoRA 恢复的 B3b 另有训练成本，不与免训练行混为一类。（表 2。）

表 3 给出 decode-only 的直接比较。以下是 InternVL-3.5-8B、视觉 KV 保留 12.5% 时的作者结果：

| 方法 | TextVQA exact match，5,000 题 | MM-Vet，218 题 | DocVQA ANLS，5,349 题 |
| --- | ---: | ---: | ---: |
| 完整缓存 | 0.733 | 0.756 | 0.642 |
| H2O | 0.552 | 0.497 | 0.347 |
| SnapKV | 0.573 | 0.513 | 0.377 |
| Density | 0.648 | 0.551 | 0.382 |

Density 在该压缩点领先表中对照，但三个任务都低于完整缓存。DocVQA 保留 25%/50% 时，SnapKV 又略高；“复用同一分数”是省去额外评分的工程取舍，不是所有任务的普遍最优性。只缩小视觉 KV 也不等于整卡峰值显存按同比例下降。

## 6. 缺失材料限制哪些结论

主文将 coreset 误差界、density top-k 的覆盖半径主张、跨架构结构失效解释及联合网格指向缺失附录。当前版本只能确认作者提出过这些主张，不能核其假设、证明和完整数字，也不把它们作为任意未来 query 或深层输出的误差保证。

已读材料足以说明阶段分工、评分盲区、局部密度和选点递推，以及主表的取舍；尚不足以复建完整合并算法或核对 Triton/CUDA 路径。后续若取得补充材料与算法源码，应优先补 source/destination、合并后分数与 KV 映射，再判断理论和性能主张是否与同一实现相符。

## 来源身份

- TwinPrune: Density-Aware Two-Phase Token Pruning for Vision-Language Models，arXiv:2610.17530v2，`https://arxiv.org/abs/2610.17530v2`。
- Kai-Liu001/TwinPrune，commit `3d6e26c885fe2af1b0fce36a231e54cd13444e5b`，`https://github.com/Kai-Liu001/TwinPrune/tree/3d6e26c885fe2af1b0fce36a231e54cd13444e5b`；仅说明、图片与网页。
- Token-Set Choice Confounds POPE: A Systematic Audit of Yes/No Extraction in VLM Hallucination Evaluation，arXiv:2610.25964v3，`https://arxiv.org/abs/2610.25964v3`；用于区分首步读出失真与后置干预不可见，未核该论文对TwinPrune实际提取器的适用性。
