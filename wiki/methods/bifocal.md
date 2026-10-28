---
title: Bifocal：细粒度证据与粗粒度上下文的视觉压缩
type: method
tags:
  - vlm
  - token-pruning
  - token-merging
sources:
  - raw/papers/2026-10-21/bifocal
  - raw/repositories/2026-10-21/bifocal
updated: 2026-10-28
---

# Bifocal：细粒度证据与粗粒度上下文的视觉压缩

Bifocal 是免训练的视觉 token 压缩方法：原始 patch 保留问题所需细节，粗空间块汇总其余内容；进入语言模型后再缩减一次。它针对的缺口是，仅选出目标物体仍可能损失定位需要的参照物、背景和空间分布。与只保留原 token 子集的 [TOPS](tops.md) 相比，它增加了有损的粗上下文表示，而非只改善保留成员的评分。

本页研读 arXiv:2610.18399v2 的整体方法、范数解释与覆盖算法附录、主要质量表和效率表，并核固定 commit `e50d76571ac933e641d8259f0f5e6c80953d9d85` 的 `selection.py`、`query.py`、`llava.py`、配置与 LLaMA 剪枝块。代码范围为所选单图 LLaVA 路径，没有运行模型，也未据此核定 Qwen/NeXT 的全部分支。

## 1. 为什么同时保留细节与粗上下文

论文 Mixed-Granularity Pruning Framework 在 LLaVA-1.5-7B、RefCOCO testA/testB 上比较同为 144 个视觉位置的选择。仅保留目标真值框内 patch 的 Acc@0.5 为 39.14/27.80；80 个细 patch 加 64 个区域池化摘要为 63.02/46.18，完整 576 patch 为 64.47/47.48。这是作者的受控诊断：准确命中目标不保证保留定位所需的全图信息，不是说任意池化都优于任意选择。

细 token 与粗 token 共同支付预算。第一阶段数为 $N_1=N_q+N_i+N_c$：查询细点、图像覆盖细点和粗块摘要。第一阶段把 patch 原样或汇总送入，不等于能重建原特征；之后的第二阶段还会删除视觉位置。

## 2. 查询评分怎样结合词、图像与背景抑制

正常视觉前向提供 patch 特征和 ViT 的 CLS-to-patch attention，不需要先运行完整语言模型。查询词由 LLM 输入嵌入表取得，词内子词向量平均；projector 把 patch 映到同一嵌入空间。代码还从模板中提取查询，去掉部分固定回答指令。

设投影后 patch 为 $p_j$、词向量为 $e_w$。每词对 patch 的余弦图先作 $3\times3$ 均值平滑，再逐图 min-max 归一化为 $\hat s_w(j)$。平滑是降低局部评分噪声的经验处理，不保证保住任意小物体或文字。

图像参考图 $S$ 来自带截距的逐图回归：

$$\nu_j=\mathcal G(\|p_j\|_2),\qquad \widetilde a=\mathcal G a,
\qquad (\hat\beta,\hat b)=\arg\min_{\beta,b}\sum_j(\widetilde a_j-\beta\nu_j-b)^2,
\qquad S_j=\widetilde a_j-\hat\beta\nu_j-\hat b.$$

这里是**先取范数、再平滑标量图**，不是先平滑向量再取范数。范数在 LayerNorm 后仍可通过共同高激活方向影响 attention，附录 Norm Bias 从方向分解得到单 head 的 $a_j=n_jc_j$。但实际用投影范数线性回归只是近似校正；与范数共变的真实内容也会被减掉，不能把 $S$ 称为精确内容分离。

以词图和 $S$ 的非负 Pearson 相关作词权，得到

$$\alpha_w\propto[\operatorname{corr}(\hat s_w,S)]_+,\quad \sum_w\alpha_w=1,
\qquad R_j=\prod_w\hat s_w(j)^{\alpha_w},
\qquad I_j=[\operatorname{mm}(R)_j\operatorname{mm}(S)_j\operatorname{mm}(-\nu)_j]^{1/3}.$$

加权几何均值让多个有权重的词共同支持同一位置，近似软 AND；它不理解句法或关系词的完整语义。$S$ 先避免高范数背景主导**词权与内容参考**，$-\nu$ 再对最终候选施加独立的低范数偏好，两步职责不同。回归并不能完全消除 sink，所以后一步并非数学上的重复抵消，也不能保证高范数总是无用背景。固定代码给相关权重加 $10^{-6}$，并给归一化/log 输入加 epsilon；理想公式中全相关非正或图为常数的情况，不能直接按无保护除法理解。（Methodology，Query-Focused Evidence；`query_map`、`fuse`。）

## 3. 先定位置，再选细点，最后填粗内容

固定源码的顺序消除了粗内容与细选择之间的循环依赖：

1. 在 $24\times24$ 原网格上划 $8\times8$ 个粗块，每块 $3\times3$；由全块 CLS attention 质心取整，先定 64 个粗位置。
2. 排除粗位置后按 $I$ 取查询细点。图像覆盖以这些查询点和粗位置对应的**原始视觉 patch 向量**作 seed，并不把粗池化向量放入相似度矩阵。
3. 贪心选完图像细点，合成全部细集合 $Q$；重新汇总每块 $B_b$ 内的剩余 $R_b=B_b\setminus Q$，填充粗内容。
4. 粗 token 和细 token 按原位置排序，在视觉特征空间形成短序列，再经过 projector 进入语言模型。

覆盖使用 projector **之前**的视觉特征 $x_j$、非负原 CLS attention $a_j$：

$$F(A)=\sum_j a_j\max(0,\max_{i\in A}\cos(x_j,x_i)),\qquad
\Delta(t)=\sum_j a_j[\cos(x_t,x_j)-\operatorname{cov}_j]_+.$$

每选一个点就更新所有 patch 的最佳覆盖 $\operatorname{cov}_j$。位置仅用来索引 seed 的原 patch，不作为额外坐标加入余弦。因此图像路线会优先补当前代表不足的内容，也不保证所选位置一定在查询目标之外。该非负 facility-location 目标单调且次模；贪心性质属于这个代理目标，不是最终任务质量保证。（Image-Intrinsic Evidence 与 Algorithm for Image-Intrinsic Evidence Selection。）

非空剩余块的内容与位置分别为

$$\bar x_b=\frac{\sum_{j\in R_b}a_jx_j}{\sum_{j\in R_b}a_j},\qquad
\hat r_b=\left\lfloor\frac{\sum_{j\in B_b}a_jr_j}{\sum_{j\in B_b}a_j}+\frac12\right\rfloor.$$

位置来自整个块，内容只来自未选细点。粗位置被细选择排除，且各块不交叠，因此所核正常路径不会把一块的全部原位置都选作细点；`residual_pool` 仍对空剩余块提供全块摘要回退，不能把“每 patch 恰贡献一路”推广到任意外部调用。回退维持 token 数，但会重复已有细内容。代码池化在 projector 前，非线性 projector 一般不与平均交换；不能把它当作 projector 后池化的等价实现。

## 4. 第二阶段的密度、位置与层平均预算

在所核 32 层 LLaVA 路径，完成前 16 层后，取最后非视觉文本位置到视觉位置的跨 head 平均 attention $t_j$。在原二维网格把第一阶段的粗、细位置都标为 1，在每个位置的 $3\times3$ 邻域计数 $c_j$，含自身、边界外按零补齐：

$$\widetilde t_j=t_j[(1-\lambda)+\lambda c_j/9].$$

配置 $\lambda=1$，即直接乘存活比例。孤立点即便 attention 高，也会比成片位置受到更强惩罚；这不是对稀疏位置的补偿。粗 token 在这里按其质心位置计一个点，不把整个粗块都标为存活。top-k 后从第 17 层起使用短序列。（`_window_counts`、`_density_prior`、decoder loop。）

图像位于用户问题之前时，因果 attention 不允许视觉 hidden states 读取后文问题。问题感知来自最后文本状态同时可见图像与问题，不能照主文的简略说法把它解释为视觉 token 已读过问题。所核代码视觉 RoPE 使用原 patch 索引，文本坐标保留完整视觉窗口的间隔；二阶段 gather 继续保留坐标，而非对短序列重编号。序列存储行和位置 ID 的区别见 [VLM 对象](../fundamentals/model/vision-language-model-tokens-and-quantization.md)。

配置令 $N_1=7K/4$、$N_2=K/4$，前后各 16 层，所以层平均为 $K$。例如 $K=128$ 时，第一阶段为 224＝80 查询细点＋80 覆盖细点＋64 粗 token，第二阶段保留 32；并非每层处理 128。只有指定预算满足取整与容量约束时才按此配置执行。

## 5. 结果支持什么

作者主表在 LLaVA-1.5-7B、层平均 128 视觉 token 下，11 项一般多模态指标的逐项相对基线均值为 96.3%；这不是绝对正确率，也不包含同表之外全部 grounding 指标。所核效率附录在 TextVQA、同模型/预算报告 prefill 50.36→28.61 ms、TTFT 89.32→70.61 ms，但该表段未给足硬件、batch 与计时重复条件，本页不把它泛化为部署速度保证。选择、平滑、相似度矩阵和贪心也有开销，减少 token 不等于按比例加速。

## 来源身份

- Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs，arXiv:2610.18399v2，`https://arxiv.org/abs/2610.18399v2`。
- EIT-NLP/Bifocal，commit `e50d76571ac933e641d8259f0f5e6c80953d9d85`，`https://github.com/EIT-NLP/Bifocal/tree/e50d76571ac933e641d8259f0f5e6c80953d9d85`。
