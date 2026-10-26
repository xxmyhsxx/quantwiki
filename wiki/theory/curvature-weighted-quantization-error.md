---
title: 曲率加权量化误差：Fisher、双侧度量与量化集合
type: concept
tags:
  - sensitivity
  - second-order
  - quantization-error
sources:
  - raw/papers/2026-10-26/yaqa
  - raw/papers/2026-09-21/llm-mq
  - raw/papers/2026-09-23/rgsq
  - raw/papers/2026-09-26/casa-cross-layer-sensitivity
  - raw/papers/2026-09-22/hawq-v2
  - raw/papers/2026-09-26/quantization-price-prediction
updated: 2026-10-26
---

# 曲率加权量化误差：Fisher、双侧度量与量化集合

相同大小的量化扰动可能有不同任务代价。曲率度量为不同方向赋予不同权重，但必须先区分被近似的损失、统计来源、坐标约定及允许的量化候选。本页以 RGSQ v1 §III–IV 为实例展开，并修正其列向量化因子顺序；推导中额外限制与反例属于整理者分析。

## 1. 任务 Hessian、模型 Fisher 与经验梯度外积

一般任务损失满足局部展开

$$L(\theta+e)-L(\theta)=g^\top e+\tfrac12e^\top H e+o(\|e\|^2).$$

只有在相应驻点、期望消去或其他有依据的条件下，才能忽略一阶项。$H$ 也不必半正定；实际任务准确率还是离散指标，不是这个局部光滑展开本身。

另一种对象是以当前模型分布为参考的前向 KL：

$$D_{KL}(p_\theta\|p_{\theta+e})=\tfrac12e^\top F e+o(\|e\|^2),\qquad
F=\mathbb E_{u\sim p_\theta}[\nabla\log p_\theta(u)\nabla\log p_\theta(u)^\top].$$

在可交换求导与积分等正则条件下，score 期望为零，Fisher 等于负的期望对数似然 Hessian。这不要求当前模型在真实标签数据上是损失驻点，因为展开对象不同。

校准数据和真实/生成标签的梯度外积平均通常是经验 Fisher 代理；若标签并非从当前模型分布采样，就不能仅凭外积形式把它与上式 Fisher 恒等。RGSQ 的模态统计还做了因子化与加权融合，必须保留这些近似层次。

## 2. 线性层的双侧度量来自哪里

对单 token 列向量 $x$ 和输出梯度 $g$，有 $\nabla_W L=gx^\top$。列优先展开得到 $\operatorname{vec}(gx^\top)=x\otimes g$，单样本外积为 $(xx^\top)\otimes(gg^\top)$。用两个期望的乘积近似联合期望，得到

$$F_W\approx A\otimes S,\quad A=\mathbb E[xx^\top],\quad S=\mathbb E[gg^\top].$$

它忽略输入与输出梯度二阶乘积之间的统计依赖，不是一般恒等式。跨 token 或跨层项也需另行建模。

对 $E\in\mathbb R^{d_o\times d_i}$，

$$\operatorname{vec}_{col}(E)^\top(A\otimes S)\operatorname{vec}_{col}(E)
=\operatorname{tr}(S E A E^\top)
=\|S^{1/2}EA^{1/2}\|_F^2.$$

行优先展开对应 $S\otimes A$，两种记号都可用，但不能混用。RGSQ 式 14 的中间乘积遵循列优先，末行却交换了因子，本页依恒等式修正。Kronecker 与 reshape 的基本关系见 [可逆变换与 Kronecker 乘积](../fundamentals/mathematics/invertible-transforms-and-kronecker-products.md)。

当 $S=I$、$A=XX^\top/N$，该二次型为 $\|EX\|_F^2/N$，即按 token 平均的平方输出误差。若按全部输出元素取 MSE，还需除以输出通道数 $d_o$。固定候选的排序不受这个正比例因子影响，梯度与阈值的尺度却会改变；归约口径见[二阶重构](layer-reconstruction-second-order-compensation.md#1.1%20%E4%BA%8C%E9%98%B6%E7%9F%A9%E7%9A%84%E5%BD%92%E7%BA%A6%E4%B8%8E%E5%88%86%E7%89%87%E5%90%88%E5%B9%B6)。输入 Gram 已表达方向差异，欧氏输出重构并不等于各权重方向等价。

[YAQA](../methods/yaqa.md)进一步区分怎样估计两侧因子：token 级 sketch A 降低方差但舍弃部分序列相关项，逐序列 sketch B 保留整段权重梯度结构但只做一轮因子迭代。两者从原模型输出采样目标来估计模型 Fisher，不是直接用真实标签的经验梯度外积；后续双向舍入反馈也不等于对原网格作任意欧氏化。统计估计、因子近似和离散求解须分别判断。

## 3. 阻尼与模态融合都会改变度量

因子是未中心化二阶矩，均值项不能随意删去。PSD 因子可以有零空间，零代价不表示该方向在真实任务中绝对安全，可能只是校准未覆盖。

对 $A_\delta=A+\delta I$、$S_\delta=S+\delta I$，代价变为

$$\operatorname{tr}(S E A E^\top)
+\delta\operatorname{tr}(E A E^\top)
+\delta\operatorname{tr}(S E E^\top)
+\delta^2\|E\|_F^2.$$

这说明阻尼不只提供可逆性，也明确增加了误差惩罚。应记录绝对阻尼、相对特征值下界和对角近似分别做了什么。

RGSQ 先用模态系数分别混合 A/S，再做乘积。它产生跨模态因子配对，通常不同于 $\sum_m\pi_m(A_m\otimes S_m)$。方法不同不等于其中一个自动错误，但必须知道真正求解的是哪个代理。

## 4. 欧氏化必须同时搬运约束

若 A/S 正定，线性映射 $T(W)=S^{1/2}WA^{1/2}$ 可逆；目标范数可以欧氏化，但量化约束也必须变为 $T(\mathcal Q)$。对 $T(W)$ 直接应用原来的整数网格，通常求解了另一个问题。

这与低秩近似有关键区别：可逆左右变换保持矩阵秩，所以 [加权低秩近似](../fundamentals/mathematics/invertible-transforms-and-kronecker-products.md#6.%20%E6%BF%80%E6%B4%BB%E5%8A%A0%E6%9D%83%E7%9A%84%E4%BD%8E%E7%A7%A9%E8%BF%91%E4%BC%BC) 可以保留秩约束；一般混合矩阵不保持逐元素量化网格、分组共享尺度或指定打包格式。

因此检查“可直接套用旧量化器”时，应分别问：目标是否等价、可行集合是否等价、求解器是否解该目标、映回结果是否可部署。RGSQ 的具体反例及论文/代码差异见 [RGSQ](../methods/rgsq.md)。

## 5. 标量敏感度为何存在不可消去的失真

记 $J(E)=\operatorname{tr}(SEAE^\top)$。若双侧因子正定，$J(E)/\|E\|_F^2$ 的极值分别是 $m=\lambda_{min}(A)\lambda_{min}(S)$ 和 $M=\lambda_{max}(A)\lambda_{max}(S)$。用任何正标量 $\alpha\|E\|_F^2$ 代替 $J$，对全部误差方向的最坏双向乘性失真为 $\max(M/\alpha,\alpha/m)$；最优标量 $\sqrt{mM}$ 也只能把它降至 $\sqrt{\kappa(A)\kappa(S)}$。（CASA Theorem 3.1。）

[HAWQ-V2](../methods/hawq-v2.md) 的平均 trace 在等方向能量或各向同性扰动假设下有解释，但与这个最坏方向最优标量解决的不是同一问题。条件数大表明存在坏方向，不证明有限量化候选一定实现它。对角因子保留坐标异质性，也仍舍弃旋转后的相关方向。[CASA](../methods/casa.md) 进一步说明这种区别如何影响有限预算分配，以及跨层有符号项如何使独立求和失效。

## 6. 从误差度量到配置选择

[Quantization Price](../methods/quantization-price-prediction.md) 把位宽、粒度和变换作为候选误差生成器，以 forward KL 的局部二阶价格比较。其平均输出曲率与平均输入矩相乘仍需因子分离近似；进一步用 trace 乘总误差能量，还会丢掉输出误差方向。共同判断标准是：理论目标、统计代理、实际评分和最终测试是否仍对应同一个对象。

## 7. 候选量化扰动的一阶评分

[LLM-MQ](../methods/llm-mq.md)给每层各位宽生成扰动 $E_{i,b}=Q_b(W_i)-W_i$，以 $s_{i,b}=|\langle g_i,E_{i,b}\rangle|$ 比较候选；这里 $g_i=\nabla_{W_i}\mathcal L(W)$ 是对该层权重的梯度，矩阵内积对权重元素求和。它衡量误差在损失梯度方向的投影，既不是梯度范数，也不是逐元素绝对乘积之和。例如 $g=(1,1)$、$E=(1,-1)$ 的绝对内积为0，但绝对乘积和为2；方向抵消可能隐藏较大的扰动。论文式1的扰动反号不影响绝对分数，但正向损失展开仍应保留 $Q(W)-W$ 的方向。

各层选定扰动 $E_i$ 后，令联合 $E$ 为 $\operatorname{vec}(E_i)$ 的拼接，$\|E\|^2=\sum_i\|E_i\|_F^2$ 是同一欧氏参数坐标下的二范数平方；未改变参数的扰动为0，所有梯度均在同一 $W$ 处计算。在这个共同展开点，联合一阶量满足 $|\sum_i\langle g_i,E_i\rangle|\le\sum_i s_i$。若损失沿整个扰动线段二次可微且 Hessian 算子范数有界为 $\Lambda$，Taylor积分余项给出条件界

$$|\mathcal L(W+E)-\mathcal L(W)|\le\sum_i s_i+\frac\Lambda2\|E\|^2.$$

该界含完整联合Hessian的控制，不要求它半正定，也不能删除余项后当作任意2-bit扰动的保证。**教学排序反例：**$\mathcal L(w)=w_1+100w_2^2$，在0处 $g=(1,0)$。候选A扰动 $(0,0.1)$ 的一阶分数0、真实增量1；候选B扰动 $(0.1,0)$ 的分数0.1、真实增量0.1。仅按一阶分数会偏向A；这是局部代理的限制，不是已运行作者量化器的结果。

梯度为0也不表示二阶无效：$\mathcal L(w)=\tfrac12(w_1^2-w_2^2)$ 在0处梯度为0、Hessian不定，却有精确二阶方向代价。选择一阶、PSD重构/Fisher或联合状态经验代理，须先确认损失对象、统计与候选范围；非半正定不能单独证明某一类评分普遍更好。上述数学条件与反例为整理者展开，LLM-MQ式1–5只给候选一阶评分及独立相加的预算规划。

## 来源身份

| 来源 | 版本 | 范围 |
| --- | --- | --- |
| LLM-MQ（`https://neurips2023-enlsp.github.io/papers/paper_4.pdf`） | SHA-256 `9a2101ae6befaff5566fc1ed1bd78cbf10ccb4a7e2c3ae2b985e9c3845562dc0` | §2.2式1–5；方向、条件余项界及有限候选反例为整理者核对与展开 |
| RGSQ: Riemannian Geometry-Sensitive Quantization for Large Vision-Language Models（`https://arxiv.org/abs/2609.25492v1`） | arXiv:2609.25492v1 | §III–IV 的统计与目标；因子顺序、阻尼展开和约束搬运为本文核对与推导 |
| Beyond Scalar Sensitivity（`https://arxiv.org/abs/2609.25916v1`） | arXiv:2609.25916v1 | Theorem 3.1，标量最坏乘性失真及其量词 |
| HAWQ-V2（`https://arxiv.org/abs/1911.03852v1`） | arXiv:1911.03852v1 | §2.1，平均trace的方向假设 |
| Predicting Quantization Price（`https://arxiv.org/abs/2609.28270v1`） | arXiv:2609.28270v1 | §3、附录B.1/D.2，因子分离与实际评分 |

- Model-Preserving Adaptive Rounding（`https://arxiv.org/abs/2505.22988v1`），arXiv:2505.22988v1；§3.1–3.2 的序列统计、两类 sketch 和舍入反馈。
