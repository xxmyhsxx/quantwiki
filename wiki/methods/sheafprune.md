---
title: SheafPrune：关系约束的分数传播与度数校正
type: method
tags:
  - vlm
  - token-pruning
  - graph-propagation
sources:
  - raw/papers/2026-10-26/sheafprune
updated: 2026-10-28
---

# SheafPrune：关系约束的分数传播与度数校正

SheafPrune 在语言模型前一次性选择视觉 token 子集。它先用文本—视觉关系形成初始重要性，再沿另一张视觉图传播标量分数，最后按邻居数量校正排名。约 4.5M 参数的选择器通过冻结 VLM 的回答损失训练；它不池化被删内容，也不保证完整空间覆盖。

本页依据 arXiv:2610.13263v1 的方法、算子/训练/位置/评测附录与主要消融。已保存的公开仓库只有说明和图片，未取得可执行算法或检查点；论文提及的补充代码未在本地来源中取得。下文是论文机制和整理者推导，不是源码或运行验证。

## 1. 输入、候选与跨模态初始化

有效视觉集合 $V$ 包含可剪候选 $C$ 和必留结构位置，例如 image-newline。保留率 $\rho$ 给候选预算

$$k=\min\{|C|,\max(1,\lceil\rho|C|\rceil)\}.$$

结构位在预算外保留。两张评分图均在**全部有效视觉位置**上构造，结构位也可接收和传播分数，最后才只在 $C$ 中 top-k；不能直接改成仅候选图。无候选或无视觉时有跳过分支。

选择器文本仅含 system、此前已完成对话和当前问题，排除目标答案、未来轮次、图像占位与 padding。输入 embedding 不自带完整顺序，所以额外用两层、256 宽、四头双向 encoder，加学习位置与 $g(\rho)=\operatorname{MLP}([\rho,\log\rho])$。双向处理的是已允许的上下文，不是让选择器读取答案；无需先执行完整语言模型。

文本和视觉各自 LayerNorm，再经 $F_T,F_V$ 投影到默认 128 维并除以 $\|z\|+\epsilon$。对文本 j、视觉 i：

$$E_{ji}=\|\widehat z_j^t-\widehat z_i^v\|_2^2,\qquad A_{ji}=e^{-E_{ji}/\tau_E},\qquad
\alpha_j=\operatorname{softmax}_{j\in T}(w_{imp}^{\top}\widehat z_j^t+b_{imp}).$$

边强度表示比较空间中的相容性，$\alpha$ 表示文本来源的权重，两者不混成同一个 softmax。稳定归一化下向量范数至多为 1；只有精确单位向量时才有 $E=2-2\cos$ 的简写。

每个有效文本只留最强的 $K_{tv}=\min(|V|,\max(32,\lceil0.05|V|\rceil))$ 个视觉邻居。以稀疏 affinity 的行列权和形成 $D_T,D_V$：

$$P=D_T^{-1/2}\widetilde A D_V^{-1/2},\qquad r=P^\top\alpha.$$

$r$ 在有效视觉内 min-max 为 $\widehat r$；近常数时设为 0.5，不放大数值噪声。把视觉接口特征 $x_i^v$ 的范数 min-max 成 $\overline n$，在候选集合内计算标准差和 z-score，形成

$$s_i^{(0)}=(1-\lambda)\overline n_i+
\lambda\operatorname{std}_{C}(\overline n)\,
\frac{\widehat r_i-\operatorname{mean}_{C}(\widehat r)}{\operatorname{std}_{C}(\widehat r)+\epsilon},\qquad \lambda=\sigma(\ell_\lambda).$$

相关性中心化后可为负，所以 $s^{(0)}$ 是分数而非概率。范数取自选择器视觉接口，论文的共同训练宽度 4096 不说明所有 backbone 的原生宽度相同；跨 backbone 的精确特征抽取层、适配器和检查点加载细节尚未完整核定，不能补猜成某个统一 ViT 层。（Budget-Conditioned Initialization；Text Encoding、Cross-Modal、Visual Graph 附录。）

## 2. 行归一化为何还需要度数校正

第二张图独立于文本—视觉二部图。用视觉接口原特征余弦，在全部有效非对角对上取 95 分位阈值，保留过阈关系并显式加 self-loop。它是特征关系图，不是二维邻格图；并列相似度会影响实际保边比例。支持对称，但每个节点邻居数可以不同。

$$T_{ii'}=\frac{\mathbb1[i'\in\mathcal N(i)]\exp(\operatorname{sim}_{ii'})}
{\sum_{l\in\mathcal N(i)}\exp(\operatorname{sim}_{il})},\qquad
s^{(\ell+1)}=s^{(\ell)}T,\qquad f_i=\frac{s_i^{(t)}}{d_i^\delta},\quad d_i=|\mathcal N(i)|.$$

这里仅一次指数，即对 cosine 做 masked softmax；不是 `softmax(exp(cosine))`。非边严格为零，负 cosine 只要过阈也可有边。默认 $t=3,\delta=1$。行向量更新意味着每个来源沿行分配分数，目的节点接收的是各来源相加。

行归一化令每个来源发出的权重和为 1，却不约束某个目的节点收到多少。若初始均匀 $s_j^{(0)}=c$：

$$s_i^{(1)}=c\sum_jT_{ji}.$$

列和可以不同，因此均匀初始也会形成非均匀排名。度数校正另按邻居**数量**调整接收分数，不是再做一次行归一，也不同于除以指数相似度的加权度。

教学例：三节点 A—B—C，self cosine 为 1，邻边 cosine 为 0，端点无边。$s^{(0)}=(1,1,1)$ 一轮后约为 $(0.943,1.114,0.943)$；除以含 self 的度数 $(2,3,2)$ 后约为 $(0.472,0.371,0.472)$，次序翻转。此例说明两步职责不同，不是作者任务实验或默认三轮输出。对负分，除较大度数会使其更接近零，不能无条件说高 degree 一定受到更大排名惩罚。

即使正分长期收敛，连通分量内的平稳权重也与**加权度** $w_i$ 成比例；校正后为 $w_i/d_i^\delta$。默认三步不等于已达此极限，校正不完全抵消传播，也不保证低 degree 必选、每个区域都有代表。（Support-Constrained Propagation；Finite-step redistribution and long-run degree bias。）

## 3. “Sheaf-guided”对应哪段数学

sheaf 视角让不同类型的局部状态经过各自映射，在同一个边空间比较。对固定样本、固定边集及 LN 后状态 $y_j,y_i$，定义

$$a_j=\|F_Ty_j\|+\epsilon,\quad a_i=\|F_Vy_i\|+\epsilon,\qquad
R_{j\to e}=F_T/a_j,\quad R_{i\to e}=F_V/a_i.$$

把这些样本相关标量固定后，restriction $R$ 是到 $\mathbb R^{128}$ 边空间的线性映射，其分歧能量

$$\|R_{j\to e}y_j-R_{i\to e}y_i\|^2=E_{ji}$$

正是上节跨模态能量。完整输入到能量的映射仍因编码、归一化和选边而非线性。它也可视为归一化投影的距离比较，并不因此获得另一种未说明的表达能力。后续视觉阶段传的是 $sT$ 标量分数，没有使用上述跨模态 sheaf Laplacian 作扩散。（Sheaf-Theoretic Background and Method Positioning。）

## 4. 训练门控怎样接到物理删除

候选最终分数先 z-score 为 $\overline f$，令 $\theta_k$ 为第 k 大标准分数，按原索引稳定处理同分：

$$m_i^{soft}=\sigma((\overline f_i-\operatorname{sg}(\theta_k))/\beta),\quad
m_i=m_i^{soft}+\operatorname{sg}(m_i^{hard}-m_i^{soft}).$$

前向仍是恰好 k 个候选；反向通过 sigmoid 向分数传梯度。在所有语言层的 key attention 概率上乘门后重新归一化：

$$p'_{qj}=\frac{\mu_jp_{qj}}{\sum_l\mu_lp_{ql}+\epsilon},$$

视觉候选用 $\mu=m$，文字和必留结构用 1。参数冻结不等于切断对输入的导数，答案 CE 可以穿过冻结的语言计算，回到选择器的连续分数与投影。

上述 STE 明确用于**最终选择**，不能据此声称所有选边也有可微替代。按论文硬邻居/阈值操作作局部导数分析，分支固定时梯度可流经保留 affinity 数值、$\alpha$ 和融合参数；离散邻居身份变化本身没有普通连续导数。视觉图由冻结接口特征构造。此处是对给定运算的解释，尚无可执行代码证明额外梯度实现。

推理只执行一次选择，物理 gather 视觉、mask 和原 position ID，保留原顺序及需要的多轴坐标。训练门控与物理删除不是同一执行：作者 FP32 检查最大 logit 差为 $5.147\times10^{-3}$，超过其 $10^{-3}$ 严格阈值，因此论文没有声称严格数值等价。所有报告的质量/效率结果使用删除路径。（Fixed-Budget Selection、Physical Removal 附录。）

## 5. 消融、主曲线与性能边界

剪除率 $p=1-\rho$ 与建图分位数不是同一参数。固定 LLaVA-NeXT-8B、$p=0.9,t=3,q_v=0.05,\delta=1$ 的十任务相对均值 RA 为：完整方法 89.39%、均匀初始化 88.19%、无 degree 校正 72.80%。均匀初始化仍使用训练后的其余配置，不是未训练方法的对照；小差异也未自动获得统计显著性。消融支持传播与校正在所测条件的重要性，不能把增益全归给学习的 query 初始化。

主图在每个 backbone/预算点从 $\delta\in\{0,0.5,1,2\}$ 选择最好结果，22/28 领先是这个**包络协议**下的计数。现有汇总未确立该选择来自独立 held-out 集，所以不能称免调参部署曲线。复用一个 trained checkpoint 与固定一个推理超参数是两件事。

计时使用四任务各 15 样本，共 60 样本，3 次 warm-up、每样本 10 次 CUDA-event 重复，包含选择器；部分 decoder 内部基线还应用 backbone 相关的词表 head 计时修正。必留结构在候选预算之外，所以保留 10% 候选可能对应 11.6% 总视觉位置。稀疏传播前仍物化文本 attention、跨模态和视觉相似矩阵，辅助空间含 $O(N_t^2+N_tN_v+N_v^2)$；视觉编码和 projector 成本也已经发生。prefill 收益与 FLOP 节省均不能替代完整答案 wall-clock 或任意硬件结果。

它与 [Varest](varest.md) 的共同点是用最终回答损失训练选择器，区别是这里冻结 backbone、在首个语言层前选择子集；Varest 先区域合并，再在中点选择并适配 backbone。二者的结构预算、训练成本与比较指标需要分别保留。

## 来源身份

- SheafPrune: Sheaf-Guided Graph Propagation for Visual Token Pruning，arXiv:2610.13263v1，`https://arxiv.org/abs/2610.13263v1`。
