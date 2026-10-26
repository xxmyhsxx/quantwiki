---
title: DRQ：在固定量化网格内控制最坏方向的重构误差
type: method
tags:
  - ptq
  - reconstruction
  - weight-quantization
  - calibration
sources:
  - raw/papers/2026-10-26/drq
paper_version: arXiv:2610.11226v1
updated: 2026-10-26
---

# DRQ：在固定量化网格内控制最坏方向的重构误差

DRQ（Distributionally Robust Quantization）接在已有 weight-only PTQ 后面，离线修改整数码，保持位宽、分组、尺度、zero-point 和推理算子。它针对的问题是：校准输入上的层输出重构更准，不一定让模型质量更好；即使只比较层重构，输入分布变化也可能使两个量化候选的优劣反转。

方法在原重构损失上增加一个受约束的最坏输入方向误差，再在固定网格内搜索少量整数码修改。它需要校准激活和浮点参考权重，不属于免校准方法。新增成本发生在离线细化；没有新增推理参数或算子，不代表离线免费或任务质量获得理论保证。

本页研读 v1 正文、算法与理论相关附录，定向核对算法参数、MoE 稀疏校准、代表主表和推理开销协议。没有取得并核对匹配作者实现，也没有运行模型；下述成绩为作者报告。

## 1. 重构目标为什么依赖输入分布

采用输入列向量约定：$W,\widehat W\in\mathbb R^{m\times d}$，$X\in\mathbb R^{d\times n}$，每列是一个 token。令 $E=\widehat W-W$，则

$$
L(\widehat W)=\frac1n\|EX\|_F^2
 =\operatorname{tr}(EHE^\top),\qquad H=XX^\top/n.
$$

$H$ 是未中心化的输入二阶矩，不是整个网络任务损失的 Hessian；与 [GPTQ 局部重构推导](../theory/layer-reconstruction-second-order-compensation.md)中 $2XX^\top$ 的记号和归约不同。输入很少激发的方向，在这个目标里权重较低；沿该方向留下的误差未必小。

换一批输入后，二阶矩变成 $H+\Delta$，候选的重构损失增加

$$
\operatorname{tr}(E\Delta E^\top).
$$

不同候选的误差方向不同，因此损失不一定等幅增加。教学上，取两个候选误差 $E_1=(0,1)$、$E_2=(0.5,0)$，校准 $H=\operatorname{diag}(1,0.01)$：原损失分别为 $0.01$、$0.25$。若第二方向二阶矩增加 1，即 $\Delta=\operatorname{diag}(0,1)$，新损失成为 $1.01$、$0.25$，排序反转。这里只比较两个候选，没有声称它们是整个量化网格的最优解。

这种分布变化与“同一数据上局部 MSE 不等于最终 PPL”是两件事。后者还包含后续非线性、层间作用与任务目标的差异。作者在 Llama-3.2-1B-Instruct、AWQ 3 bit 上逐次只替换一层的试验中，32 次降低校准重构损失的修改，有 18 次使同一批校准数据上的模型 PPL 变差；这说明问题不能全部归给换了数据集。（§1、图 1。）

## 2. DRQ 只考虑哪些变化

若任意放大输入，最坏误差可以无界。论文因此只允许

$$
\Delta\succeq0,\qquad \operatorname{tr}(C\Delta)\le\alpha,
\qquad C\succ0,\quad \alpha\ge0.
$$

$\Delta\succeq0$ 表示二阶矩增加半正定分量，例如给输入加独立零均值噪声；一般真实分布变化的二阶矩差可以是不定矩阵，不自动属于这个集合。$\alpha$ 是变化预算，$C$ 决定各方向使用预算的成本。沿 $u$ 加 $\Delta=tuu^\top$ 时，成本为 $t\,u^\top Cu$；同样的 $\alpha$ 下，成本较低的方向允许更大变化。

论文选择

$$
C=(1-\beta)H+\beta I,\qquad 0<\beta\le1.
$$

当 $\beta<1$ 时，校准二阶矩较小的方向成本较低；$\beta I$ 保证所有方向都有正成本。$\beta=1$ 时按欧氏方向一视同仁。这是设计的扰动模型，不是已测得的部署分布。

对 $L_1<L_2$ 的两个候选，在所有允许变化下保持候选 1 不差于候选 2，恰好需要对每个 $u^\top Cu=1$ 满足

$$
\alpha\bigl(\|E_1u\|_2^2-\|E_2u\|_2^2\bigr)
\le L_2-L_1.
$$

左侧是变化可能带来的相对劣势，右侧是原有领先幅度。某方向违反条件时，$\Delta=\alpha uu^\top$ 就构成允许集合内的反例。这一定理比较的是层重构损失，不是 PPL 排名。（§3.1，附录 Reconstruction loss comparison。）

## 3. 为什么最坏情况变成谱范数

DRQ 最小化固定网格上的最坏重构：

$$
\min_{\widehat W\in\mathcal Q}
\max_{\Delta\succeq0,\ \operatorname{tr}(C\Delta)\le\alpha}
\operatorname{tr}\bigl(E(H+\Delta)E^\top\bigr).
$$

令 $A=C^{1/2}\Delta C^{1/2}$，就有 $A\succeq0$、$\operatorname{tr}(A)\le\alpha$；新增误差变成
$\operatorname{tr}(BA)$，其中 $B=C^{-1/2}E^\top EC^{-1/2}\succeq0$。把全部预算放到 $B$ 的最大特征方向即可达到上界，所以

$$
L_{\rm DRQ}(\widehat W)
=L(\widehat W)+\alpha\,S_C(\widehat W),\qquad
S_C=\max_{u^\top Cu=1}\|Eu\|_2^2
=\|EC^{-1/2}\|_2^2.
$$

最后的 $\|\cdot\|_2$ 是矩阵最大奇异值，不是元素平方和。这个正则项抑制误差最集中的方向，而不是将所有权重误差等权相加。上述教学例在 $C=I,\alpha=1$ 时，两个候选的鲁棒目标为 $1.01$、$0.5$，会偏向原校准损失较大的候选 2。它解释选择为什么可能变化，没有模拟模型实验。（§3.2，附录 Worst-case reconstruction loss。）

精确 min-max 恒等式不等于实际搜索得到全局最优：数值求最坏方向、受限整数搜索和最终任务质量还要分别判断。附录关于更多校准样本的定理，也预先假设总体重构最优与评价目标存在失配；它证明这种既有失配不一定被增加同分布样本消除，没有证明增加数据总是无用。

### 3.1 最大特征向量怎样变回输入方向

$B=C^{-1/2}E^\top EC^{-1/2}$ 的单位最大特征向量 $z$ 位于变换后的坐标，原输入方向是

$$
u=C^{-1/2}z,\qquad \|z\|_2=1
\ \Longrightarrow\ u^\top Cu=1.
$$

这是把 $C$ 定义的椭球归一化变成单位球，再将方向变回输入坐标。$C^{-1/2}$ 指正定矩阵的对称逆平方根；一般不能把 $z$ 原样当作 $u$。等价地，输入方向满足广义特征方程 $E^\top Eu=\lambda Cu$，无需把两套坐标的“单位长度”混为一谈。

取整理者构造的二维例子：

$$
C=\begin{bmatrix}2&1\\1&2\end{bmatrix},\qquad E=(1,1).
$$

这可由论文配方的 $\beta=0.5$、$H=\left[\begin{smallmatrix}3&2\\2&3\end{smallmatrix}\right]$ 得到。$C$ 沿 $(1,1)$ 的特征值为3，因此

$$
B=\frac13\begin{bmatrix}1&1\\1&1\end{bmatrix},\quad
\lambda_{\max}=\frac23,\quad
z=\frac1{\sqrt2}(1,1)^\top,\quad
u=\frac1{\sqrt6}(1,1)^\top.
$$

$u$ 的欧氏长度不是1，但 $u^\top Cu=1$；$\|Eu\|_2^2=2/3$。若预算 $\alpha=3$，取

$$
\Delta^*=3uu^\top=
\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix},
$$

就有 $\operatorname{tr}(C\Delta^*)=3$，新增误差
$E\Delta^*E^\top=2=\alpha\lambda_{\max}$，恰好用满预算并达到最坏值。
若误用 $\Delta=3zz^\top$，成本为9，已经超出预算。该例只核对坐标、约束与目标，没有模拟作者的数值特征方向求解器。（§3.2；附录 Worst-case reconstruction loss，例子为整理者展开。）

## 4. 怎样修改整数码

固定组尺度 $s>0$ 与 zero-point $z$ 后，权重 $\hat w=s(q-z)$ 只随整数码 $q$ 改变。DRQ 使用基方法完成缩放／旋转后的浮点参考和同坐标激活，避免拿变换前后不同对象作比较。处理完当前 block 后，用细化后的 block 生成下一 block 的校准输入。（附录 Algorithmic Details。）

每层先留 512 个激活向量用于搜索，另留两个各 256 的 checking 子集；它们在该层细化期间固定。一次迭代包括：

~~~text
估计当前权重在 C 度量下的最坏方向 u
暂时固定 u，对整数码替换计算目标变化
每个输出行保留 8 个单码候选，再测试改动不同权重的候选对
每行至多保留一个能下降的单码或双码修改
按各行收益排序，组合若干不同长度的前缀成为候选矩阵
对每个候选重新估计它自己的最坏方向与鲁棒损失
同时检查搜索集、两个 checking 集的普通重构损失上限
接受通过检查且鲁棒损失最低的候选；没有通过者则停止
~~~

重新求最坏方向很关键：旧方向上的误差降低后，另一个方向可能成为新的最坏方向。双码候选则允许同一行内的修改相互补偿，不能把单码收益直接相加当作精确组合收益。

作者最多做 3 轮，测试前缀比例 $\{0,1/32,1/16,1/8,1/4,1/2,1\}$。普通重构上限相对于初始 PTQ 权重：GPTQ 允许增加 3%，其他基方法为 1%；不是每轮再宽松同样比例。$\alpha$ 和 $\beta$ 用另取的 64 个 Pile 验证样本选择。checking 子集用于筛选候选，不能再称独立最终测试集。（算法 1；附录 Algorithmic Details。）

MoE 专家可能收不到足够 token。Qwen3-30B-A3B 的论文配置在至少 3 个 token 时缩小三个不相交子集；1–2 个 token 全部用于搜索，没有独立 checking；0 token 时采用 RTN 初始化、$H=C=I$。因此“两份 checking 都通过”的条件不能覆盖所有专家。无 token 分支没有凭空补出真实分布覆盖，所测 201 个零 token 线性层也没有改变初始整数码。（附录 Calibration tokens and expert refinement。）

## 5. 结果、成本与适用边界

主要质量设置为 W2/W3/W4A16、group size 128，默认 WikiText-2 训练集的 128 条、每条 2048 token 校准，A800 80 GB。模型包含 Llama-3.2／3.1 Instruct 与 Qwen3-30B-A3B；平均准确率来自 PIQA、HellaSwag、WinoGrande、ARC-E/C、BoolQ、MMLU 七任务，不能与其他论文不同任务均分直接比较。（§4.1。）

代表结果如下，均为论文主表：

| 模型与基配置 | C4 PPL：原 PTQ → +DRQ | 七任务平均准确率：原 PTQ → +DRQ |
| --- | ---: | ---: |
| Llama-3.2-3B-Instruct，GPTQ W3A16 | 30.34 → 22.11 | 55.83% → 60.24% |
| Llama-3.1-70B-Instruct，GPTQ W2A16 | 31.77 → 27.11 | 48.23% → 54.56% |

这些是恢复部分量化损失，不代表回到浮点质量。例如后一模型的浮点 C4 PPL 为 8.24，平均准确率 80.64%。细化也不保证每项指标都改善：Llama-3.1-8B GPTQ W3 的 WikiText-2 PPL 从 8.60 变为 8.61，虽 C4 和平均准确率改善。严重失效的 AWQ W2 仍可能保持很高 PPL。（Dense-model 主表。）

离线要缓存激活、求方向并测试候选；“推理零额外算子”不能被写成“整体没有额外成本”。论文的部署对照单独使用 Llama-3.1-8B-Instruct、W4A16／G128、A800、vLLM 0.6.3 eager，batch 1/4/8、输入 128/2048、输出 128 token。保留相同布局和算子的模型，配对延迟变化为 $-0.80\%$–$+0.82\%$，模型张量占用相同。这支持所测部署的开销结论，不构成所有 backend 已验证的承诺。（Inference overhead 附录。）

DRQ 给出的理论控制对象始终是指定扰动集合内的线性层平方重构。它不证明多层生成任务的鲁棒性，也不覆盖所有真实分布变化；数值方向求解与匹配作者代码尚未由本项目运行核验。

## 来源身份

- When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization，arXiv:2610.11226v1，`https://arxiv.org/abs/2610.11226v1`。
