---
title: FoveaTree：可压缩性空间树与查询引导的分辨率选择
type: method
tags:
  - vlm
  - video
  - token-pruning
  - token-merging
sources:
  - raw/papers/2026-10-26/foveatree
updated: 2026-10-28
---

# FoveaTree：可压缩性空间树与查询引导的分辨率选择

FoveaTree 是免训练的视频视觉 token 压缩方法。前期 MGDE 用浅层特征估计空间区域是否适合合并，构造四叉树并删除、合并或保留区域；语言模型中期 ATP 再沿继承的树传播问题相关性，把有限输出预算分配给不同区域的分辨率。

它把前期可压缩性和后期查询相关性放在同一空间层次上，但没有显式跨时间建树。与 [SheafPrune](sheafprune.md) 的特征相似图传播不同，这里的边是区域父子关系；与 [Varest](varest.md) 的全覆盖语义合并不同，MGDE 会直接丢弃部分大区域。本页依据 arXiv:2610.16744v1 的方法、实现/预算/树聚合附录和代表结果；未取得可核算法源码，也未运行模型。

## 1. 合并失真怎样形成空间树

对一个原生时间单元的浅层视觉特征 $z_p$，设 $\bar z_p=z_p/(\|z_p\|+\epsilon)$，区域 R 有 $n_R$ 个有效格。MGDE 定义

$$\mathcal D(R)=n_R-\left\|\sum_{p\in R}\bar z_p\right\|_2,\qquad
G(R)=\mathcal D(R)-\sum_{k=1}^4\mathcal D(R^{(k)}).$$

方向相近时向量相加保留较大范数，粗表示失真较低；方向相异时部分抵消，更有理由分开。子区有效格划分父区，所以整理者改写得

$$G(R)=\sum_{k=1}^4\left\|\sum_{p\in R^{(k)}}\bar z_p\right\|_2
-\left\|\sum_{p\in R}\bar z_p\right\|_2\ge0,$$

最后一步来自三角不等式。这是分开子区能减少多少代理失真，不是 Shannon 信息量，也不保证任务敏感性。

MGDE 用 layer-0 视觉特征，从补齐后的不交叠 $8\times8$ 根沿 8→4→2→1 分裂。每次优先分裂收益最大的可分区域，要求 $G>0.005$，并保证**整个时间单元森林**的叶数不超过 $L_{max}$，不是每根分别有一份额度。默认 InternVL3.5/LLaVA-OneVision 的 cap 为 196，Qwen3-VL 为 120，Qwen2.5-VL 为本单元网格格数。

终端区域大小决定操作：边长至少 4 的低密度区域直接删除；$2\times2$ 区域把 projector 后格向量平均为一个 token；单格保留。所有 survivor 保存空间 support、树祖先和最早 raster 位置。MGDE 的树有浅层估计职责，实际被平均的 token 则是投影后特征，两者不是同一个张量。它不会绕过正常视觉编码成本。

cap 统计全部终端区域，包含随后被删除的粗叶，因此不直接等于 MGDE 的输出 token 数；这些默认上限也不由后期保留率 r 计算。大区域一旦删除，后期只保留有 survivor 的树枝，ATP 没有原特征可将其复活；已经合成一个 token 的 $2\times2$ 区域也成为不可再拆的存活叶。因此“保留区域结构”不等于全图内容都被表示。（Merge-Gain Density Estimation；MGDE tree capacity。）

## 2. 注意力怎样沿树决定细分

在 decoder layer 18，取问题位置集合 Q 的 text-to-vision attention，平均问题位置和 heads：

$$a_v=\frac1{|Q|H}\sum_{q\in Q,h}A_{qhv}.$$

各单元用经验 2/98 百分位缩放并裁到 $[0,1]$，得到叶相关性 $\rho_v$。内节点取存活后代的最大值 $\rho_u=\max_{v\in V(u)}\rho_v$。高分证据不会因同区弱分支多而被平均稀释；但最大值也会向上传递孤立的错误高分，并不是保证消除 attention drift 的校正。

还计算当前语言 hidden states 的区域异质性：

$$\delta_u=1-\frac1{n_u}\left\|\sum_{v\in V(u)}\frac{h_v^\ell}{\|h_v^\ell\|+\epsilon}\right\|_2,
\qquad \kappa_u=\delta_u+\rho_u.$$

求和对象是当前语言层的 MGDE 存活 token，$n_u$ 是这些 token 数：一个 $2\times2$ 摘要与一个单格各计 1，不按原面积加权。高相关性或内部方向差异大，都提高该枝的展开优先级；低优先枝可用更粗的表示。$\delta$ 在此是异质性，不是 SheafPrune 的度数指数。这里没有把 parent 与 child 都作为独立输出重复计费，而是选择一个不交叠 frontier：每个存活单位恰归某个终端 cluster。

对固定存活树，max 聚合满足 $|\max\rho-\max\rho'|\le\|\rho-\rho'\|_\infty$。这仅说明已归一叶分数的扰动不会在 max 本身放大，不覆盖百分位缩放、树结构变化、cut 的离散切换或最终答案误差。（Attention Tree Pruning；Properties of Tree-Based Aggregation。）

## 3. 怎样恰好切到预算，又允许不足

以每个原生时间单元原始视觉数 $N_t$ 定输出上限 $B_t$，MGDE 剩余 $M_t$：

$$B_t=\min(N_t,\lceil rN_t\rceil),\qquad K_t=\min(B_t,M_t).$$

若 $M_t\le B_t$，直接保留全部 survivor，不合成、不 padding，也不从其他时间单元借 token。只有 $M_t>B_t$ 时，ATP 恰好输出 $B_t$。

有多个根时加一个单元级 routing node，从它开始维护 frontier。每次选最高 $\kappa$ 的可展开节点；若它有 k 个有效孩子，完整展开使 frontier 数增加 k−1。若完整展开会超预算，当前数为 F、还差 $d=B_t-F$，就用 d 个最高优先孩子加一个“剩余兄弟 cluster”替父节点：

$$F-1+d+1=B_t.$$

例如预算 5、frontier 当前 3，某节点有 4 孩子；完整展开会得到 6，故按孩子各自的 $\kappa$ 展开两个优先孩子，把另外两个兄弟合成一个，共得 5。此时达到预算，算法结束，不再重新展开 residual cluster。这个 cluster 聚合的是同父的剩余子树，不是在全图自由拼接任意 token；routing node 的孩子可来自同单元不同根。整数例为教学推演。

终端 cluster 的输出为

$$\widehat h_C=\sum_{v\in C}\frac{\rho_v+\epsilon}{\sum_{v'\in C}(\rho_{v'}+\epsilon)}h_v^\ell.$$

正权和为 1，所以它处于 constituent hidden states 的凸包内，不等于无损保存所有成员。位置锚定到最高 attention 成员的原 RoPE 坐标，按时间单元/raster 恢复顺序。该层须先算出问题位置的 attention 才能选树；合并只作用于视觉 hidden，文本沿用本层输出，与压缩视觉一起进入后层继续更新，不必等待全部 decoder 层完成 prefill。此前各层 KV 保持不变，之后各层为压缩 prefix 建立短缓存；不是在层 18 追溯重算前层 KV。（Token Budget Alignment，Unit-local resolver 与 Weighted merging。）

## 4. 时间单元、层深与证据范围

主文用“每帧”简写，附录实际以 backbone 原生时间单元计数。InternVL3.5/LLaVA-OneVision 每采样帧一个单元；Qwen2.5/3-VL 的 `temporal_patch_size=2`，64 个采样帧形成 32 单元。动态分辨率时各单元 $N_t$ 也可不同。树在单元内组织空间，不对相邻单元显式建立运动或事件关系，不能把视频任务成绩当作新增时间建模机制。

保留率是**最终输出上限相对原网格**，不是跨层平均。早层处理 $M_t$，ATP 后处理 $K_t$；若 MGDE 提前压得更少，最终数会低于上限。作者预算审计中 InternVL3.5、Video-MME 30% 配置每输入上限 4928，实际均值 4881.93。因此与填满预算的基线是同最大预算比较，不是逐样本等 token 数。也不能直接用这个 30% 与 [Varest](varest.md) 的层平均比率比较计算量。

作者在单 A800 80GB、batch 1、BF16、SDPA、贪心解码下评测；Video-MME 效率最多采样 64 帧，非 VDC 任务最多 8 个新 token，VDC 为 512。InternVL3.5-8B、30% 上限配置报告延迟 2.484→2.006 s、TFLOPs 322.0→150.8；计时包含树构造、attention 提取和剪枝并排除 warm-up。这些是作者条件下的结果，未由本项目复现。

论文的空间选择热图与无参考视频的 ATP 消融支持所测鲁棒性，不能证明任意视频的主要证据都在中心。少输出 token 也不自动保证更低的完整推理成本，需要同时计入在哪层压缩及其额外开销。

## 来源身份

- FoveaTree: Information-Density Trees for Query-Guided Visual Token Pruning in Video Large Language Models，arXiv:2610.16744v1，`https://arxiv.org/abs/2610.16744v1`。
