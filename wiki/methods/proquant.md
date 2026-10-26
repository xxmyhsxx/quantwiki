---
title: ProQuant：联合选择专家剪枝、位宽与路由补偿
type: method
tags:
  - ptq
  - moe
  - mixed-precision
  - pruning
sources:
  - raw/papers/2026-10-26/proquant
  - raw/repositories/2026-10-26/proquant
paper_version: arXiv:2610.30779v1
code_commit: 2a6926222970944772a7751125a415bd19946b5e
updated: 2026-10-26
---

# ProQuant：联合选择专家剪枝、位宽与路由补偿

ProQuant 面向 MoE 的极低平均权重预算：每次只激活少数专家，并没有消除保存全部专家的成本。它先联合决定删除哪些专家、其余专家用多少位，再量化，最后微调少量归一化尺度来恢复生成质量。

两部分各有职责：PoP（Prune-or-Prioritize）从 $\{0,2,3\}$ bit 选择，0 bit 表示删除专家；RoCo（Routing-Consistent RMSNorm Finetune）调整送给专家的表示，同时补偿 router，使这次局部缩放不直接改变给定输入的路由 logits。它仍需要校准和微调，不是只改一个静态位宽表。

本页依据论文 v1 的方法、算法、设置、主表与相关附录，并定向核对固定代码的 Qwen3 主线。没有运行模型、求解器或设备 kernel；Qwen3.5 论文结果与本地仅有的 Qwen3 代码分开判断。

## 1. 为什么把 0 bit 加进候选集

MoE 对输入 $z$ 选择 top-$K$ 专家，输出为

$$
y=\sum_{i\in A(z)}g_i(z)E_i(z),
$$

$g_i$ 是所选专家中的重归一化路由权重。通常混合精度方法保留所有专家，再分配不同位宽。作者的观察是，在所测模型和极低预算下，1 bit 专家的表示失真可能沿层传播，后面较高精度层未必能补回。

PoP 因此直接排除 1 bit，允许删除部分专家，把释放的预算分给剩余专家。删除会改变可供 top-$K$ 选择的集合，原来排名稍后的存活专家可能接替；不是保留原 top-$K$ 后把某项贡献置零就结束。

例如有 4 个等大小专家、$K=2$、按原始专家数计平均 1.5 bit，总预算是 6 个“专家位宽单位”。$\{0,0,3,3\}$ 可行，存活专家实际都是 3 bit；这不表示存在 1.5 bit 的单个量化器。若剪枝上限为 25%，最多删 1 个，就不能选择该组合，$\{0,2,2,2\}$ 才是同预算的一种可行配置。例子只解释约束，不评价质量。（§3.2。）

## 2. 用什么成本分配预算

对第 $l$ 层、第 $i$ 个专家、候选位宽 $b$，论文定义

$$
C_{l,i,b}=
\frac{1}{|A_{l,i}|}
\sum_{t\in A_{l,i}}g_{l,i}(z_{t,l}^{B})
\left\|E_{l,i}(z_{t,l}^{B})
-\widehat E_{l,i}^{\,b}(z_{t,l}^{B})\right\|_2.
$$

$A_{l,i}$ 是路由到该专家的 token 集合；误差是整个专家输出的 L2 范数，**没有平方**，不是单个权重矩阵的 MSE。用路由权重加权后，除以实际激活次数，估计的是该专家被激活时的平均代价，不能再解释成按全体 token 频率加权的总损失。

$z^B$ 来自已经量化的前缀，目的是让评分看见部分前缀误差。它仍是一张在选定背景配置下测得的局部成本表，不会随最终所有专家的联合分配自动更新。$b=0$ 的成本把专家输出近似为零，即把差值改成 $\|E_i(z)\|_2$；真实物理删除还会引起候选集合和重归一化变化，所以该成本也没有精确包含全部替代路由效应。

令 $\eta_{l,i,b}\in\{0,1\}$ 表示选中候选，论文求

$$
\min_\eta\sum_{l,i,b}C_{l,i,b}\eta_{l,i,b},
\quad
\sum_b\eta_{l,i,b}=1,
\quad
\sum_{l,i,b}b\eta_{l,i,b}\le BLE,
$$

并要求每层
$\sum_i\eta_{l,i,0}\le\min(E-K,\rho E)$。
$L$ 是 MoE 层数，$E$ 是每层原专家数，$B$ 是目标平均位宽，$\rho$ 是最大删除比例。保留至少 $K$ 个专家保证仍能 top-$K$，不会保证剪枝没有质量损失。

这个整数线性规划可在给定成本表和约束下求分配；不能把求解器最优性扩大为最终任务损失最优。不同大小专家还需要按参数量计费，见[混合精度与预算](../theory/mixed-precision-allocation.md)。（§3.2、算法 1。）

## 3. 为什么 RoCo 能改专家输入而抵消局部路由变化

专家前 RMSNorm 输出为 $z=\gamma\odot\operatorname{Norm}(x)$。RoCo 学习 $\delta$，令正尺度 $s=\exp(\delta)$，执行

$$
\widetilde\gamma=\gamma\odot s,\qquad
\widetilde W_r=W_rD_s^{-1},\qquad
\widetilde z=zD_s.
$$

对**同一个当前层输入 $x$**，精确算术下

$$
\widetilde z\widetilde W_r^\top=zW_r^\top.
$$

例如 $z=(2,3)$、router 某行权重 $(4,5)$，原 logit 为 23；$s=(2,0.5)$ 后，专家输入变为 $(4,1.5)$，router 行变为 $(2,10)$，logit 仍为 23。专家权重没有相反缩放，因而专家实际收到的表示改变，可以补偿量化误差。

这个等式只排除“本层 RMSNorm 更新直接引起的 router logits 改变”。前层量化、剪枝与微调会改变 $x$，物理剪枝又已经移除候选；它不保证全模型逐 token 的专家选择与浮点模型相同。有限精度下的参数折叠和边界相近的 logits 还需另核，不能把代数恒等式直接写成设备逐位保证。

论文冻结其他参数，以浮点教师与量化学生输出分布的 $D_{\rm KL}(p_{\rm FP}\|p_{\rm Q})$ 学习尺度，涉及 attention 前与 MoE 前的归一化，后者配 router 逆缩放；训练后将尺度折入归一化权重及对应 router。它没有重新训练专家整数码，也没有新增推理时缩放节点。（§3.3、算法 2。）

## 4. 三阶段怎样衔接到固定代码

总体顺序为：在量化背景下估计候选成本 → 解预算分配并剪专家 → 按保留专家的位宽做 GPTQ → RoCo 蒸馏 → 折叠并保存。论文使用 GPTQ、group size 128、非对称网格；裁剪代理为权重误差绝对值的 $2.4$ 次幂之和。（算法与实现附录。）

固定 commit 的对应位置和边界如下：

| 环节 | 所读实现与实际行为 |
| --- | --- |
| 成本 | `expert_costs.py:_compute_layer_costs` 对路由到的输入计算专家输出 L2 范数，乘 gate，再除实际 count。无输入的成本保留 NaN，`utils/expert_cost_utils.py` 以同层同位宽的已观察均值填补并标记；这是插补，不是该专家的观测误差。 |
| 前缀 | `uniform_bit` 背景只接受正整数 `average_bits`，默认 2；不能把论文任意平均预算 $B=1.5/2.5$ 自动当作该参数。支持的 `fp` 背景是另一种评分条件。 |
| 分配 | `allocation/ilp_solvers.py:PoPSolver` 使用成本表、每专家 one-hot、总位宽和逐层剪枝上限，另加“各层删除数量相等”的约束；这比论文列出的 ILP 可行域更窄。 |
| 剪枝 | `pruning/qwen3.py:prune_qwen3_experts` 删除专家模块并切掉 router 对应输出行，把存活 ID 连续重排，保存旧新映射；要求每层删相同数量、存活数不少于 top-$K$。 |
| 微调 | `router_finetune/norm_distill.py:RouterCompensatedNorm` 将原 norm 输出单独交给 router，缩放后的输出交给专家；折叠时按实际存储 dtype 的新旧 norm 权重比求已实现尺度，再逆缩放 router。训练时的 hook 与最终折叠不是相同的浮点计算过程。 |

所读损失实现为教师软标签交叉熵；固定教师时，它与正向 KL 相差教师熵常数，不能把它当成反向 KL。代码允许只调 post norm 或同时调 input norm，按配置判断，不能由类存在就认定所有实验启用。

README 将此固定分支限定为 Qwen3-30B-A3B-Instruct-2507，Qwen3.5 需要另一个分支及环境；本轮未取得并核对那个分支。GPTQ 全部数值分支、保存格式及运行内核也没有完整核读或执行。

## 5. 作者实验与预算口径

论文在两张 A800 上使用 C4 的 128 条、长度 2048、seed 0 序列估计成本、GPTQ 校准和 RoCo；同一校准集并不是独立的最终质量证据。QKVO 固定 4 bit，router 等保持高精度，Qwen3.5 shared experts 固定 4 bit；所谓 1.5/2/2.5 bit 是 routed experts 的平均，不能称为整模型位宽。

主要生成评测为 GSM8K、MATH-500、GPQA-Diamond、IFEval、MMLU-Redux、BFCL-v3，使用 EvalScope、non-thinking，temperature 0.7、top-p 0.8、top-k 20，并按任务限制生成长度。以 Qwen3-30B-A3B-Instruct-2507 为例，六任务平均分：BF16 为 80.94，ProQuant 在 2.5/2/1.5 bit 为 78.45/74.49/67.30。它支持这组任务和采样协议下的能力保留，不意味着与浮点等价。（主表与实现附录。）

结果也不表示所有指标胜出：同模型 2 bit 的 ProQuant C4 PPL 为 14.57，GEMQ 为 13.49；相应生成平均分却为 74.49、50.42。这说明概率评测与自回归生成要分别观察，不是说 PPL 没有用途。候选集消融表的 $\{0,2,3\}$ 均分为 74.49，正文消融段写为 74.07，本页采用可定位的表值并保留该差异，不自行改成一致。（主表、PPL 表、PoP 消融。）

论文用每组两个 16 bit 元数据估算每个保留权重的存储比：

$$
r(b)=b/16+(16+16)/(128\cdot16)=b/16+1/64.
$$

Qwen3 在平均专家 1.5 bit 时的 8.093 GB 是分参数类别计算的模型容量，且公式仍计入被删专家的元数据，作者称其为保守上界。它不是实测 GPU 峰值，也不含 KV／运行工作区；Qwen3.5 计算还排除了视觉编码器。预算和真实部署成本不能互换。（Model Size Calculation 附录。）

## 来源身份

- ProQuant: Preserving Expert Quality over Quantity in Ultra-Low-Bit Quantization of Mixture-of-Experts Models，arXiv:2610.30779v1，`https://arxiv.org/abs/2610.30779v1`。
- ThrowBug/ProQuant，commit `2a6926222970944772a7751125a415bd19946b5e`，`https://github.com/ThrowBug/ProQuant/tree/2a6926222970944772a7751125a415bd19946b5e`。
