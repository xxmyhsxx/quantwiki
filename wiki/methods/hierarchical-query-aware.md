---
title: 高分辨率视觉剪枝：样本预算、裁块路由与逐词选点
type: method
tags:
  - vlm
  - token-pruning
  - attention
sources:
  - raw/papers/2026-10-21/hierarchical-query-aware
updated: 2026-10-30
---

# 高分辨率视觉剪枝：样本预算、裁块路由与逐词选点

Hierarchical and Query-Aware Visual Token Pruning 是用于裁块式高分辨率 LVLM 的免训练方法。它在视觉编码器和 projector 之后、语言模型第一层之前，依次决定每个样本留多少 token、每个裁块分多少预算、裁块内具体留哪些 patch。问题文本参与后两步，使同一图像可以随问题保留不同证据；图像复杂度决定第一步，不依赖问题。

本页依据 arXiv:2610.24102v1 全部六页及同版 TeX，重点核对 §III、算法 1、表 I–V 和图 3。该条目没有独立作者实现，位置 ID、取整余量再分配和在线统计更新均不能据论文推定；没有运行模型或复现性能。

## 1. 为什么把预算与选点分开

LLaVA-NeXT 的全图缩略图保留整体布局，局部裁块保留细字和小物体。论文设置每个视图产生 $P=24\times24=576$ 个 patch，投影到语言隐藏维 $D$；一个缩略图加四个局部裁块对应名义 2,880 个位置。视觉编码、投影与语言层的关系见 [VLM 的输入链](../fundamentals/model/vision-language-model-tokens-and-quantization.md)。

仅依赖视觉 CLS attention 可能保留醒目背景而丢掉问题询问的小物体。仅按问题决定“哪个裁块重要”，又不能识别同一裁块内的关键 patch。因此方法同时改变三个尺度的选择，而不是用一个问题分数直接对全图做 top-k。所有视图仍先经过视觉编码器，节省主要来自缩短语言输入，不能把名义剪枝比例当成视觉编码器的节省比例。

## 2. 样本预算用缩略图多样性调节

令 $\hat v_{0,p}$ 是样本 $j$ 的单位范数投影后缩略图 token，论文以

$$H_j=1-\left\|\frac1P\sum_{p=1}^{P}\hat v_{0,p}\right\|_2^2$$

度量方向多样性。若所有向量方向相同，均值的范数接近 1，$H_j$ 接近 0；若方向分散，均值变短，$H_j$ 增大。这是特征多样性的代理，不是直接数物体、测任务难度或计算 Shannon 熵。（§III-B，式 1。）

以目标平均保留率 $R$ 为中心，为样本分配

$$R_j=\operatorname{clip}\left(\kappa R\exp\frac{H_j-\mu_H}{\sigma_H T_s},\ R_{\min},R_{\max}\right).$$

$\mu_H,\sigma_H$ 来自**整个评测基准的样本**；$\kappa$ 使截断后的 $M$ 个比率满足 $M^{-1}\sum_jR_j=R$。默认 $T_s=10$、$R_{\min}=0.72R$、$R_{\max}=2R$。复杂图分到更多预算，简单图少留一些，约束的是该集合的平均比率。（§III-B，式 2；§IV-A。）

因此该版评测包含集合级统计条件，不能直接写成已实现的单请求在线策略。平均 $R_j$ 固定也不严格保证平均 token 数或 FLOPs 固定：实际裁块数、有效区域、取整和 attention 的二次项还会影响成本。

即使先排除这些计数差异，预算波动本身也会影响二次项。作一个整理者的理想化推导：所有样本原有视觉数均为 $N$、文本数均为 $T$，无截断或取整，$\mathbb E[R_j]=R$，则语言输入长度为 $n_j=T+NR_j$，有

$$\mathbb E[n_j^2]=(T+NR)^2+N^2\operatorname{Var}(R_j).$$

若将相同模型的 prefill FLOPs 近似写成 $F(n)=c_1n+c_2n^2$，其中 $c_2>0$，自适应分配相对固定 $R$ 的平均增量便是 $c_2N^2\operatorname{Var}(R_j)$。一次项不变，二次项增加。真实多分辨率输入还存在长度相关性和有效区域差异，实际时延也受 kernel、内存与选择开销影响，不能由这个理想化式子推定增幅。

所以表 I 的 97.8→98.0 支持作者在相同**平均名义保留率**下观察到相对质量均值改善；表 V 把两者都列为 10.88 TFLOPs，仍不足以据此确认逐样本成本核算下的精确等算力对照。质量增量可能同时涉及预算分配与实际成本变化，当前表格不能将二者独立拆开。

## 3. 裁块路由与 patch 评分使用两种文本表示

缩略图直接按自己的末层 CLS attention 保留 $\lfloor PR_j\rfloor$ 个 token。对 $n$ 个局部裁块，先用 **CLIP 双塔空间**的裁块 CLS 特征 $f_i$ 和问题句子 EOS 特征 $u$ 计算 $c_i=\cos(f_i,u)$，再分配

$$\pi_i=\operatorname{softmax}(c/\tau)_i,\qquad
r_i=\min\left(R_j(1+\pi_i-1/n),1\right),\qquad
b_i=\min(\lfloor Pr_i\rfloor,|\Omega_i|).$$

$\Omega_i$ 是裁块真正覆盖图像的有效位置，排除 padding；$\tau=0.01$。相关裁块得到较大的 $b_i$，但这一步还没有选出具体 patch。（§III-C，式 3。）

论文称裁块平均比率精确为 $R_j$；整理者核算发现，这只在上限截断未触发时由 $\sum_i\pi_i=1$ 直接成立。随后取整、有效位置上限也会减少实际数量，主文没有给出将余量重新分配的规则。不能把这条公式解释成任何输入下都精确用满预算。

裁块内部改用 **LLM 输入空间**：问题 token 从语言模型嵌入表取出 $E\in\mathbb R^{T\times D}$，视觉 projector 提供 $V_i\in\mathbb R^{P\times D}$。两者逐行单位化，得到

$$S=\hat E\hat V_i^\top\in\mathbb R^{T\times P},\qquad
Z_{t,p}=\frac{S_{t,p}-\mu_{t,\Omega_i}}{\sigma_{t,\Omega_i}+\epsilon},\qquad
q_{i,p}=\max_t Z_{t,p}.$$

每行先在该裁块的有效 patch 上标准化，才跨问题 token 取最大值。这样，某个标点或高频词若对各 patch 都有偏高相似度，不会仅凭其基线较高支配最大值；某 patch 只要相对突出地匹配一个问题 token，就能得到高分。这类似逐词的软 OR，不是要求每个词都在同一 patch 上匹配。（§III-D，式 4–5，算法 1。）

标准化去掉的是每词相似度图的均值和尺度，并未证明已消除全部文本偏差。低方差行仍可能放大噪声，最大值也不解释句法、否定或物体关系。共享输入维度使这个代理可计算，不能单凭“同一空间”证明余弦就是可靠的语义相关性。

## 4. 问题分数与局部、全局视觉分数共同选点

对有效位置定义 $z(x)$ 为减均值、除以标准差加 epsilon。局部分数是

$$l_{i,p}=\beta z(a_i)_p+(1-\beta)z(q_i)_p,$$

其中 $a_i$ 为当前裁块末层 CLS attention。这里的 $z(q_i)$ 是在逐词标准化、取最大值之后，再把**最终 patch 分数图**标准化，目的是与 $z(a_i)$ 配尺度，并非重复处理同一个张量。

全局分数 $g_i$ 把缩略图末层 CLS attention 双线性插值到去 padding 的高分辨率特征图，再取对应裁块区域。最终使用

$$s_{i,p}=\alpha\frac{g_{i,p}}{\|g_i\|_2}+(1-\alpha)\frac{l_{i,p}}{\|l_i\|_2},\qquad
\mathcal K_i=\operatorname{Top}_{b_i}\{s_{i,p}:p\in\Omega_i\}.$$

默认 $\alpha=0.7,\beta=0.5$。全局项偏向保留整图上下文，局部项结合裁块显著性与问题证据；输出是缩略图保留子集和各 $\mathcal K_i$，没有把被删内容合并到新向量。（§III-E，式 6–8。）与 [Bifocal](bifocal.md) 的粗区域摘要不同，这里仍是原 token 子集选择。

### 4.1 α 与全局图的相对起伏共同影响排序

分别归一化完整向量，并不使两张图在排序中的影响固定为 $\alpha:(1-\alpha)$。只比较 patch $p,q$ 时，起作用的是

$$s_p-s_q=\alpha\frac{g_p-g_q}{\|g\|_2}+(1-\alpha)\frac{l_p-l_q}{\|l\|_2}.$$

在同一有效集合上，$l$ 是两个零均值图的线性组合，仍为零均值；全局非负图 $g$ 的均值却保留在范数中。令 $g=\mu_g\mathbf1+g_c$、$\sum_pg_{c,p}=0$，并定义 $\chi_g=\|g_c\|_2/\|g\|_2$。去掉对所有 patch 相同的常数后，排序等价于使用

$$\widetilde s=\alpha\chi_g\frac{g_c}{\|g_c\|_2}+(1-\alpha)\frac{l}{\|l\|_2}.$$

以上假设所除范数非零；$g_c=0$ 时直接把全局变化项视为零。全局图若完全平坦，则对任意 $\alpha<1$，排序只由局部图决定；即使 $\alpha=0.7$，也不能说“70%的选点决定来自全局”。$\chi_g$ 大时，全局变化项的系数更大，但具体 patch 的排序仍取决于两张图的方向和差值。

这是从式 7 得到的整理者分解：原式隐含地让全局图的**相对起伏**参与缩放，未将全局图先中心化。相对起伏不同于 Shannon 熵或经校准的可靠性；作者没有据此证明更集中的图一定更可信，也没有另行学习一道置信门。

## 5. 结果与计量边界

作者在单张 RTX 4090、LLaVA-NeXT-7B 上报告八项评测。VizWiz、GQA、SQA-I、TextVQA、MMBench、AI2D 用 accuracy，MME 用 perception score，POPE 用三个子集平均 F1。表 I 的 Avg. 是八项**各自除以完整模型成绩后再求均值**，不是合并样本的正确率。

| 论文配置 | 名义保留率 | Avg. 相对成绩 | POPE 平均 F1 |
| --- | ---: | ---: | ---: |
| 完整模型 | 100% | 100.0% | 87.6 |
| 固定样本比率 | 25% | 97.8% | 88.5 |
| 复杂度分配 | 25% | 98.0% | 88.3 |
| 固定样本比率 | 10% | 94.6% | 87.8 |
| 复杂度分配 | 10% | 94.8% | 87.8 |

$R$ 以包含 padding 的 2,880 个名义位置为分母。25% 下 POPE 的 0.7 分提升来自自适应行 88.3−87.6；固定比率行提升 0.9 分，二者不能混用。复杂度分配也未在每个单项都优于固定比率。（表 I。）POPE 分数改善是这套评测的作者结果，不能单独证明一般幻觉率降低；具体答案提取的影响见 [POPE 提取协议审计](../implementation/pope-token-set-audit.md)。

效率表 V 使用 POPE 的 9,000 个问题、batch=1：完整模型为 32.78 TFLOPs 的 LLM prefill 工作量、16.55 GB 峰值显存、3.15 问题/秒；25% 自适应配置为 10.88 TFLOPs、14.84 GB、6.35 问题/秒，约 2.0 倍吞吐。表中 Perf. 98.0% 来自八项质量均值，并非这 9,000 个问题的准确率。

同表 HERO 的 prefill FLOPs 也为 10.88 TFLOPs，吞吐却为 4.87 问题/秒；论文没有通过阶段计时解释这部分差异。本页保留作者报告，不把吞吐差全部归于本方法的理论 token 节省，也不推定未报告的输出长度、计时重复或其他硬件结果。

## 来源身份

- Hierarchical and Query-Aware Visual Token Pruning for High-Resolution LVLMs，arXiv:2610.24102v1，`https://arxiv.org/abs/2610.24102v1`。
