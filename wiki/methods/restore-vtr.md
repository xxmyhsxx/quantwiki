---
title: RESTORE：视觉压缩后的 attention 校正与代表性合并
type: method
tags:
  - vlm
  - token-merging
  - attention
sources:
  - raw/papers/2026-10-29/restore-vtr
  - raw/repositories/2026-10-29/restore-vtr
updated: 2026-10-30
---

# RESTORE：视觉压缩后的 attention 校正与代表性合并

RESTORE 改善视觉 token 压缩后送入语言模型的表示：一部分名额保留原 token，其余名额由相似 token 合并得到；保留原位置，并用簇大小和相对距离校正 attention。它试图同时减轻合并内容失真与视觉 attention 总量下降，不改变数值位宽，也不能恢复已经平均掉的细节。

本页依据 ICML 2026／PMLR 306 正式版 §3–4、附录 A–D，核读作者 commit `38b952518ca5aa8f2e6e3770796cff8c7d32258e` 的 LLaVA/HoloV 压缩、合并和 LLaMA attention 主链。论文机制、固定代码差异与教学推导分别说明；未运行模型，未核 Qwen/NeXT 的完整执行路径。

## 1. 从原成员和合并摘要构造预算

设原视觉序列有 $N_v$ 行，输出预算为 $n_v$，比例 $\gamma$ 决定原成员名额 $\gamma n_v$，其余 $(1-\gamma)n_v$ 行由剩余视觉 token 合并得到，默认 $\gamma=0.5$。论文 §4.1 的“pruning”指保留这部分高分原成员，不能理解成只剩 $(1-\gamma)n_v$ 个输入可合并。原成员的评分复用 HoloV、DivPrune、VisPruner 等基线，RESTORE 不统一替换这些评分。

对待合并集合的归一化特征 $u_i=x_i/\|x_i\|_2$，构造 $C_{ij}=u_i^\top u_j$。论文 §3.3 式5–8以

$$R_i=\sum_j C_{ij},\qquad d_i=1-\max_{j:R_j>R_i}C_{ij},\qquad a_i=R_i d_i$$

排名选择锚点。$R_i$ 偏好能代表更多成员的点，$d_i$ 抑制已被更强代表覆盖的点；其他 token 分配给余弦最相似的锚，再平均特征。簇可以跨空间位置，特征代表性不保证二维空间均匀覆盖。

**固定代码的比较方向与论文不同。** `tokenreduction/tore/merge.py::distinctive_anchor_merging` 对 $[B,N,N]$ 矩阵使用 `density.unsqueeze(1) < density.unsqueeze(2)`，行 $i$、列 $j$ 实际满足 $R_j<R_i$，不是论文的 $R_j>R_i$。代码还把无符合对象时的最大相似度设为0，避免论文空集合最大值未定义的问题。本页保留两者，不能据此把该快照的选择结果直接视为式6–8的执行；质量影响未测。

## 2. 为什么位置和 attention 要分开处理

压缩后连续重编号会缩短相对位置；沿用原位置则保留原间距，但视觉 key 数减少。对于固定 logits，删除视觉 key 后，剩余每个 key 的概率都乘以同一常数。设原分母 $Z$、删除后的分母 $Z'<Z$，则

$$a_i'=a_i Z/Z',\qquad a_i'-a_i=a_i(Z-Z')/Z'.$$

因此原本权重大者获得更大的**绝对增量**，剩余 key 两两之间的概率比不变；这不是 softmax 自动改变了剩余 token 的相对排序。若文本 key 仍在，删除正权重视觉 key 会降低视觉总 mass；全部 key 都是视觉时，总视觉 mass 仍为1。真实多层执行还会改变隐藏状态和 logits，附录 B 的固定 logit 推导不能单独证明全部下游现象。

论文用 RoPE 频率的余弦均值描述位置衰减趋势：

$$D(\delta)=\frac{2}{d_h}\sum_{j=1}^{d_h/2}\cos(\delta\theta_j),\quad
\theta_j=10000^{-2(j-1)/d_h}.$$

这是只取旋转因子的代理，随距离振荡；实际 $q^\top k$ 还依赖内容系数，不能由 $D$ 推出所有 attention 单调衰减。论文图2在 LLaVA-1.5、GQA、576→64 的观察，是该诊断的实证依据。

## 3. 校正的是指数权重，不能重建完整输出

论文式4及表5的校正可写为

$$\widehat A_{mn}=\operatorname{softmax}_n\big[z_{mn}+\log\{s_n(c-D(|p_m-p_n|))\}\big],\qquad c=2.$$

$s_n$ 为摘要代表的原 token 数；未合并成员和文本的大小为1。把乘积写入对数，等于把原指数权重乘以 $s_n(c-D)$，不是用 $\log s_n$ 乘 $(c-D)$。默认 $D\in[-1,1]$，故 $c-D\ge1$；远距离的平均趋势通常对应较大补偿。校正改变归一化分母，因而也改变其他 key 的概率。

式4的距离项对所有可见key使用，固定代码也构造完整query-key距离bias，并非只对视觉key加分。令未校正的压缩序列视觉mass为 $M\in(0,1)$，乘子为 $b_n=s_n(c-D)$；以原attention权重分别在视觉组和其余key组内求加权平均，记为 $\bar b_V,\bar b_O$，则固定当前logits有

$$M'=\frac{M\bar b_V}{M\bar b_V+(1-M)\bar b_O},\qquad M'>M\iff\bar b_V>\bar b_O.$$

例如 $M=0.2$，两组平均倍率为2/1时 $M'=1/3$；若为1/2则降到 $1/9$。这是教学归一化例。视觉通常更远、摘要大小也更大，为经验改善提供动机，但距离振荡和内容分布会影响两组平均倍率；即使 $M'>M$，也不保证恰好恢复完整序列的目标mass或输出。论文图2报告的是所测模型的恢复程度，不是该式对任意输入的单调保证。

簇大小校正有一个精确但很强的理想情形：簇中所有 key 对当前 query 的 logit 相同、Value 也相同，则用该 Value 和偏置 $\log s$ 可合并其分子和分母贡献。实际簇的 key、Value、位置不同，平均后的 $q^\top\bar k$ 也不能一般替代多个指数之和；距离项是经验补偿，不是逐 query 的重建解。

合并 token 用簇成员原位置的中位数作位置，随后按位置排序，文本保留完整序列中的位置。中位数是一个一维代表点，不能表达不规则簇的全部形状。附录 A 对 M-RoPE 将各轴 $D_g(\Delta_g)$ 按频率维数占比加权，轴的原坐标和频率分配仍需由具体模型提供。

固定 LLaVA 代码有更窄的执行条件：`forward_restore` 写死35个系统 token、head维128、base10000及4096项距离表；prefill 第一层视觉大小统一为 $N_v/n_v$，之后采用实际簇大小。`reorder_vis_position_ids` 对偶数簇取较低中位数，同步排列特征、簇成员映射和大小。decode 位置补上 $N_v-n_v$ 的长度差，新文本大小为1；attention 中的距离 bias **只在 prefill 添加**，decode 延续已存 token size。不能把这条路径描述为每步重新计算完整式4。

## 4. 作者结果与适用边界

表1在 LLaVA-1.5-7B 的八个基准上，HoloV＋RESTORE 保留64/576视觉 token 时，平均相对原模型得分为96.5%，基线为92.2%。这是各任务相对分数的汇总，不是96.5%的统一准确率，也不说明每项都提高。附录 C 的 TextVQA 和 OCRBench 反例表明，合并会稀释局部文字；提高原成员比例可以缓解，不能用 attention 总量恢复掩盖内容损失。

表9的 GQA、8×NVIDIA A5000 设置中，完整模型总耗时6分05秒、prefill 227.8 ms；HoloV 64 token 为3分39秒、145.6 ms；加 RESTORE 后为3分43秒、151.1 ms，GQA得分55.1→59.0。其额外成本换取质量恢复，不能称为比同预算 HoloV 更快。$N_v^2$ 相似度矩阵及压缩后成对距离 bias 也有计算和存储成本。

与 [Bifocal](bifocal.md) 的空间粗块摘要相比，RESTORE 的合并簇由特征相似性形成，额外校正摘要参与 attention 的权重；与 [SPLIT-VLM](split-vlm.md) 的区域配额不同，它不提供逐空间区域的最低保留名额。位置、覆盖和 attention mass 是不同条件，见 [VLM 的表示与压缩接口](../fundamentals/model/vision-language-model-tokens-and-quantization.md)。

## 来源身份

- Improving Visual Token Reduction via Rectifying Distortions for Efficient Multimodal LLM Inference，ICML 2026／PMLR 306，cho26b；`https://proceedings.mlr.press/v306/cho26b.html`。
- cvlab-yonsei/RESTORE，commit `38b952518ca5aa8f2e6e3770796cff8c7d32258e`；`https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e`。
