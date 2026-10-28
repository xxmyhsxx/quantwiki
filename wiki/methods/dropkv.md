---
title: DropKV：从单 token 输出扰动选择保留的 KV
type: method
tags:
  - kv-cache
  - pruning
  - attention
sources:
  - raw/papers/2026-10-20/dropkv
  - raw/repositories/2026-10-20/dropkv
  - raw/repositories/2026-10-20/kvpress
updated: 2026-10-28
---

# DropKV：从单 token 输出扰动选择保留的 KV

DropKV 为历史 KV 选择保留位置：用观察窗口中的 query，估计单独删除每个 token 会改变多少 Attention 输出，再删除代价小的位置。它把整个 KV 条目移出后续 attention，与降低每个条目位宽的[缓存量化](../theory/kv-cache-quantization-objects-and-granularity.md)不同。

本页依据 arXiv:2610.22130v1 的方法、主定理、多 query 推广和评分内核说明，并定向核读作者 `afb97c2af09418ca58399dba50e6f956bb8ef153` 的缓存生命周期、评分参考接口，以及 kvpress `8f893c8a35059a3d992ada7688121f6b60619bec` 的 DropKVPress。论文的 max-pooling 与两份固定源码的 average-pooling 不同；近似定理、具体启发式及设备收益分别说明。本轮未运行或逐行审核全部 Triton 设备体。

## 1. 删除的影响包括重新归一化

对一个固定 query/head，$K,V\in\mathbb R^{n\times d}$，$p=\operatorname{softmax}(Kq/\sqrt d)$，原输出 $a=\sum_i p_iv_i$。删除集合 $J$ 后保持 query 与剩余 K/V 不变，令 $P_J=\sum_{i\in J}p_i<1$，剩余概率为 $p_i/(1-P_J)$，于是

$$a_{-J}=\frac{a-\sum_{i\in J}p_iv_i}{1-P_J},\qquad
\Delta(J)=a_{-J}-a=\frac{\sum_{i\in J}p_i(a-v_i)}{1-P_J}.$$

分母来自 softmax 重新归一化，分子保留残差方向。这是当前 head 输出的恒等式，不包含输出投影 $W_O$、后续层重算或未来 query 的变化。（Method，Perturbation 引理及附录证明。）

单删 $j$ 的代价为

$$g_j=\|\Delta(\{j\})\|_2=\frac{p_j}{1-p_j}\|a-v_j\|_2.$$

DropKV 用最小的 k 个单删分数替代集合搜索。它既考虑 attention 权重，也考虑 value 与当前输出的差异，但丢掉了集合内抵消。教学例 $p=(0.1,0.1,0.8)$、$v=(-1,1,0)$ 有 $a=0$；前两个 token 单删各产生 $\pm1/9$，同时删除却有 $\Delta=0$。因此“单删分数准确”不等于“联合删除最优”。

## 2. 从观察窗口到实际保留集合

对最后 $w$ 个 query 累积平方代价：

$$S_j=\sum_{t=1}^{w}\left(\frac{p_j^{(t)}}{1-p_j^{(t)}}\right)^2\|a^{(t)}-v_j\|_2^2.$$

GQA 中，先在各 query head 内对窗口求和，再对共享同一个 KV head 的 $\mathfrak g$ 个 query head **取平均**，得到每个 KV head 的每位置分数。求和与平均是线性的，交换这两项归约不改变实数结果；pooling 放在它们之后，不能把任意非线性 pooling 移进来。高分表示应保留，删除最小分数或保留最大分数是同一排序方向。（Multi-Query Aggregation；作者 `dropkv_scores_reference`；kvpress `_compute_scores`。）

论文算法 1 随后使用 MaxPool1D、保护最近窗口，代表设置是 $w=8$、pool 宽度 11。MaxPool 会把一个高分扩散到邻域，倾向于连带保留邻近位置；这是对操作效果的解释，不是单 token 扰动定理的一部分。

固定作者 `DropKVCache._compute_keep_indices` 和 kvpress `DropKVPress.score` 实际都用 `avg_pool1d`。平均池化也让邻域影响评分，但不会像 max 那样将邻域统一抬到局部峰值，可能改变排名；不能用同名方法或同一公式宣称二者完整等价。kvpress 默认窗口 32、pool 7，也不同于论文实验的 8/11。

## 3. 压缩发生在何时，预算包括什么

作者默认 `single_pass` 路径在一层首次 prefill 得到完整 K/V 后计算保留索引。它将压缩 K/V 保存为后续缓存，却将完整 K/V 返回给这一次 attention，因此本次 prefill 不立刻用压缩后的缓存重算。普通 decode 分支只拼接新 K/V，不重新评分或每步重新压到原比例；位置使用累计 `_seen_tokens`，不能用压缩后的存储长度代替 RoPE 逻辑位置。（`dropkv_cache.py`：`update`、`get_seq_length`。）

默认保留数是

$$n_{\rm keep}=\min(n,\max(\lfloor\rho n\rfloor,w,1)).$$

最近 w 个受保护位置属于这个总数，不是额外加 w。若 $\rho=0.05$、$n=1000$、$w=8$，保留 50 个，其中包含最后 8 个；再生成 m 个 token 且不重复压缩时，缓存约为 $50+m$，不是始终占逻辑历史的 5%。短序列保护下界还可能使实际保留率高于名义值。（代码公式的教学展开。）

固定代码另提供 chunked prefill 的 `last_chunk`、`every_chunk` 和 `budget` 策略，可在块间累积或重新压缩；它们改变后续块看到的历史，不能当作默认单次压缩的同一执行轨迹。`max_kv_tokens` 约束块间存储量，不约束拼接完整临时 K/V 的瞬时峰值。兼容入口没有取得 query 时会保存完整 KV、关闭该层淘汰；不能只因构造了 DropKVCache 就推定压缩已发生。kvpress 的 `compression_ratio` 表示删除比例，作者的 `keep_ratio` 表示保留比例，二者要先换算。

## 4. 近似保证的条件和作用范围

定理只在共同候选池 $\mathcal L$ 中比较大小为 k 的删除集，假设每个候选 $p_j\le\varepsilon$、$k\varepsilon<1$，且残差 $r_j=a-v_j$ 落在同一个开半空间内的锥中：存在单位向量 u，使

$$u^\top r_j\ge c\|r_j\|_2,\qquad c>0.$$

小概率控制重新归一化分母，锥条件阻止分子严重抵消。设 $F(J)=\|\Delta(J)\|_2$、$G(J)=\sum_{j\in J}g_j$，三角不等式与锥投影给出

$$c(1-\varepsilon)G(J)\le F(J)\le\frac{G(J)}{1-k\varepsilon}.$$

独立分数的 top-k 最小化 G，将这两个界接起来就得到

$$F(\widehat J)\le\frac{F(J^*)}{c(1-\varepsilon)(1-k\varepsilon)}.$$

这不是对所有 token 无条件成立的结论；原始加权残差在全体位置上和为零，不能不加判断便把严格锥条件套到全体。论文使用低 attention 候选池，并报告部分早层和 query 不满足条件。（Theoretical Guarantees、附录 Main Proofs。）

多 query 分数按 $\gamma_j=(g_j^{(1)},\ldots,g_j^{(w)})$ 的 $\ell_2$ 范数排序，但证明比较的目标是 $F_\Sigma(J)=\sum_t\|\Delta^{(t)}(J)\|_2$。用 $\|\gamma\|_1\le\sqrt w\|\gamma\|_2$，附录命题得到额外 $\sqrt w$ 因子；GQA 展开成 $\mathfrak gw$ 个 head/query 对时因子为 $\sqrt{\mathfrak gw}$。共同候选池必须对各 query 可见，条件按每个 query 满足，锥轴可不同但使用共同 c/ε 界。

这些界只覆盖 **pooling 前的 raw score**，不保证 max/average pooling 后的集合、未来 query、整层或任务损失。论文在 128K prefill 采样三模型的单 query/head/layer 条件，有限界覆盖并非 100%，条件成立子集的单 query 最坏界中位数约 10–12；不能把这项边际统计当作实际末 8 query 共同池条件已经联合验证。（附录 Numerical Verification、Multi-Query Near-Optimality。）

## 5. 评分核省去了哪些中间量

先用 FlashAttention 式流式 softmax 得到观察 query 的 a 和逐行 LSE，再按 K/V tile 重算

$$p_j^{(t)}=\exp(\mathrm{logit}_j^{(t)}-\mathrm{LSE}^{(t)}),\qquad
\|a-v_j\|^2=\|a\|^2+\|v_j\|^2-2a^\top v_j.$$

评分核沿 query 累积分数，最终只写 batch/head/位置的 score，不物化完整 attention 或 $w\times n\times d$ 的距离张量。split-K 时须先合并各分区 softmax 统计和输出，得到全范围 a/LSE 后才能评分；归一化后的局部分区输出不能直接相加。（Triton Kernel Implementation、附录内核伪码。）

论文伪码还将 p 转 BF16 再计算权重，并在 $1-p$ 加 epsilon；这些数值步骤可能影响峰值处排名，不属于精确扰动恒等式。作者仓库含 Triton 路径，kvpress 固定集成则是 PyTorch 实现；本轮只核前者参考接口和缓存包装、后者评分实现，未核全部设备指令或验证逐位一致。

## 6. 质量与性能分别读

作者质量比较在 A100-80GB 上覆盖 Llama-3.1-8B-Instruct、MegaBeam-Mistral-7B-512K、Qwen2.5-7B-Instruct-1M，使用 RULER 16K–128K 与 LongBench 的 16 个英文/代码任务，比较 5/10/30% 缓存预算；如 Llama 在 128K、5% 的 RULER 平均得分为 82.00。该结果支持具体预算和任务下的质量，不证明每个 head 的删除集最优。（Experiments 及 RULER 主表。）

评分性能的 19.8 倍来自 A100-80GB、n=128K、B=1、w=8、5% 预算下相对匹配 PyTorch 参考的评分阶段，临时 scratch 约 9GB 降至 17MB。matched-batch prefill 报告的最高 9.9% 使用 $\delta=(t_{py}-t_{tri})/t_{tri}$，不是以原时间为分母的下降百分比；九格中还有一格约 -0.1%。各自最大可容纳 batch 下的 decode 吞吐比较含容量收益，不能归给评分核的 decode 加速。论文 Discussion 也把 Triton decode-time 核列为后续工作。（Memory and Latency、附录 Serving Throughput。）

逻辑删除是否立即释放物理页，取决于 gather/compact 和页共享；当前 dense gather 包装不代表任意分页后端。删除后的保留状态也仍含原历史参与计算的影响，[AKV](../implementation/akv-cache-operation-history.md)进一步解释为什么它不等于缩短文本后重新 prefill。

## 来源身份

- *DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction*，arXiv:2610.22130v1，`https://arxiv.org/abs/2610.22130v1`。
- `AozhongZhang/DropKV`，commit `afb97c2af09418ca58399dba50e6f956bb8ef153`，`https://github.com/AozhongZhang/DropKV/tree/afb97c2af09418ca58399dba50e6f956bb8ef153`。
- `NVIDIA/kvpress`，commit `8f893c8a35059a3d992ada7688121f6b60619bec`，`https://github.com/NVIDIA/kvpress/tree/8f893c8a35059a3d992ada7688121f6b60619bec`。
