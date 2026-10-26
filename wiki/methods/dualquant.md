---
title: DualQuant：只用权重求解的双尺度 W4A4 量化
type: method
tags:
  - ptq
  - weight-quantization
  - activation-quantization
  - equivalent-transform
sources:
  - raw/papers/2026-10-26/dualquant
  - raw/repositories/2026-10-26/dualquant
paper_version: arXiv:2610.13767v1
code_commit: d84b7e9dff653320e47c06a365eb8295c1825bc3
updated: 2026-10-26
---

# DualQuant：只用权重求解的双尺度 W4A4 量化

DualQuant 面向同时量化线性层权重与激活的推理。它只用静态权重，在行、列两个方向求缩放，使低比特表示重构原权重；推理时再把列尺度移到输入侧，对缩放后的激活动态量化。它省去的是求解这些尺度所需的校准前向，仍有离线迭代、在线激活统计与量化。

与 [SmoothQuant](smoothquant.md) 的关键区别是尺度的信息来源：SmoothQuant 使用校准激活与权重统计；DualQuant 最小化权重重构误差，再用同一列尺度调整激活。权重目标不包含真实激活，因此“可以这样执行”是代数关系，“这样执行改善激活和任务质量”依赖作者实验，不能混成同一个保证。

本页依据论文 v1 的正文方法、实验设置、主表及优化、激活消融、部署等附录，另静态核对固定代码的单 split 主线。没有运行模型、作者 backend 或 GPU；论文报告和代码差异分别说明。

## 1. 双尺度改变了什么

设输入 $X\in\mathbb R^{B\times n}$、权重 $W\in\mathbb R^{m\times n}$，线性层输出为 $XW^\top$。普通逐行或逐行分组量化给每个权重组一个尺度；同组某个元素特别大时，其他元素也共享被拉宽的网格。

DualQuant 对一个权重 tile 写成

$$
\widehat W=D_\alpha^{-1}Q(D_\alpha W D_\beta)D_\beta^{-1}
           =D_u\,\widehat Q\,D_v,
\qquad u=\alpha^{-1},\quad v=\beta^{-1}.
$$

$D$ 表示相应向量构成的对角矩阵，$\widehat Q$ 是量化后的值。对不含额外内部尺度的单位网格，它就是 INT4 整数或 FP4 等级；若 $Q$ 自带块尺度，还必须把该尺度计入表示。$u$ 沿输出行，$v$ 沿输入列。在分组实现中，行尺度还随输入组变化，不能把整层所有组压成一个输出尺度。（正文 §4.2，算法 1。）

两侧尺度让不同输出行、不同输入通道共同适配网格。比如取教学矩阵

$$
W=\begin{bmatrix}2&8\\1&4\end{bmatrix},\qquad
u=(2,1),\quad v=(1,4),\quad
\widehat Q=\begin{bmatrix}1&1\\1&1\end{bmatrix},
$$

就有 $W=D_u\widehat QD_v$，四个量化值均可用整数 1 表示。这个人工构造只说明表示自由度；没有声称作者求解器一定得到这组尺度，也没有证明激活更易量化。

列尺度可以移到激活一侧：

$$
X\widehat W^\top=(XD_v)\widehat Q^\top D_u.
$$

因此推理量化的是 $\widetilde X=XD_v$，随后用相应低比特 GEMM 和尺度恢复输出。$v$ 由权重离线求得，动态激活量化器仍要从当前 $\widetilde X$ 求每 token／组的原生尺度；两者粒度和来源不同。不同投影可有不同 $v$，不能无条件像共享输入缩放那样全部融合到同一个前置归一化层。（§4.2、§4.4。）

### 1.1 两个输入组的贡献在哪里相加

上面的 $D_u\widehat QD_v$ 描述一个权重 tile。把整层沿输入维分成两组：
$X=[X_1\ X_2]$、$\widehat W=[\widehat W_1\ \widehat W_2]$，其中
$\widehat W_g=D_{u_g}\widehat Q_gD_{v_g}$。块矩阵乘法给出

$$
\widehat Y=X_1\widehat W_1^\top+X_2\widehat W_2^\top
=\sum_{g=1}^2 (X_gD_{v_g})\widehat Q_g^\top D_{u_g}.
$$

每组先对输入施加自己的列尺度，与该组量化权重相乘，再恢复该组各输出行的尺度，最后按输出坐标相加。若还有 bias，只在归约后加一次。$u_{o,g}$ 随输入组 $g$ 变化时，不能把它移到跨组求和外面。

若激活也量化，令 $A_g=Q_X(X_gD_{v_g})$ 表示量化后恢复到数值域的激活，上式对应 $\sum_g A_g\widehat Q_g^\top D_{u_g}$。进一步假设对称整数网格、两侧输入组边界一致、激活每 token／组一个恢复尺度 $a_{t,g}$，$\widehat Q_g$ 就是没有内部尺度的整数码，则

$$
\widehat Y_{t,o}=\sum_g a_{t,g}u_{o,g}
\underbrace{\sum_{j\in g}q^X_{t,j}q^W_{o,j}}_{\text{组内整数部分和}}.
$$

若权重量化器还有内部组尺度，也要乘入对应组的系数；不能遗漏或将已折叠的尺度再乘一遍。这里描述数值依赖，不要求每组部分和都落到独立张量：融合 kernel 可以在内部恢复并归约，实际累加精度与次序由实现决定。

以下为两组各2个输入、两个输出的教学例。令激活网格恰能表示缩放后的输入，不另加激活误差：

$$
X_1=(1,2),\quad v_1=(1,2),\quad
\widehat Q_1=\begin{bmatrix}1&2\\2&1\end{bmatrix},\quad u_1=(0.5,2);
$$
$$
X_2=(3,1),\quad v_2=(2,1),\quad
\widehat Q_2=\begin{bmatrix}1&-1\\1&2\end{bmatrix},\quad u_2=(2,0.25).
$$

| 输入组 | 缩放后的输入 | 乘量化值后的部分和 | 乘本组行尺度后的贡献 |
| --- | --- | --- | --- |
| 1 | $(1,4)$ | $(9,6)$ | $(4.5,12)$ |
| 2 | $(6,1)$ | $(5,8)$ | $(10,2)$ |

相加得到 $(14.5,14)$。若先将未恢复的部分和加成 $(14,14)$，再错用第一组尺度，就得到 $(7,28)$。普通逐组权重量化也必须保留组尺度与组内部分和的对应；DualQuant 增加的是拟合的输入列尺度及其激活侧作用，跨组归约本身并不是新发明。

此处是分组公式的展开与人工例子。固定代码 `wrap_dualquant_layer` 逐输入组求尺度，`_reconstruct_block_alpha_beta` 已将行尺度乘进各组浮点重构权重，再拼接；所读模拟路径由浮点 `Linear` 完成输入维归约，不是在运行时显式输出上表四列。论文的真实打包 kernel 未在本轮核对。（§4.2、§4.4；固定代码对应函数。）

## 2. 为什么固定量化值后容易求尺度

离线目标是

$$
\min_{\alpha,\beta}
\left\|W-D_\alpha^{-1}Q(D_\alpha WD_\beta)D_\beta^{-1}\right\|_F^2,
\quad
u_i\in\mathbb F_\alpha,\quad v_j\in\mathbb F_\beta.
$$

它只测权重误差，不是层输出重构，也没有 Hessian 或激活样本。难点是同一尺度既改变量化值的选择，又参与外部恢复，整个目标不是普通可微最小二乘。

论文把尺度的这两种用途暂时分开：固定内侧尺度得到 $\widehat Q$，求外侧重构尺度，再同步并重新量化。固定 $v$ 和 $\widehat Q$ 时，令 $R=\widehat QD_v$，第 $i$ 行变成

$$
\min_{u_i}\|W_{i,:}-u_iR_{i,:}\|_2^2,
\qquad
u_i^*=\frac{\langle W_{i,:},R_{i,:}\rangle}{\|R_{i,:}\|_2^2}.
$$

例如 $W_{i,:}=(2,5)$、$R_{i,:}=(1,2)$，得到 $u_i^*=12/5=2.4$，恢复为 $(2.4,4.8)$，平方误差为 $0.2$；用 $u_i=2$ 时误差为 $1$。若格式只允许离散尺度，还须在允许集合中选最接近 $2.4$ 的值。这个标量问题的目标等于常数加 $\|R_{i,:}\|_2^2(u_i-u_i^*)^2$，所以最近投影确实最小化当前固定量化值的子问题。

更新行尺度并重新量化后，固定新的 $u$、$\widehat Q$，令 $S=D_u\widehat Q$，列更新同理：

$$
v_j^*=\frac{\langle S_{:,j},W_{:,j}\rangle}{\|S_{:,j}\|_2^2}.
$$

算法 1 的顺序是：

~~~text
初始化正的行、列尺度
重复 T 轮：
    用当前尺度量化，得到 Qhat
    固定 Qhat 和列尺度，求行恢复尺度 u，并投影到允许格式
    同步内侧行尺度，重新量化
    固定 Qhat 和新的 u，求列恢复尺度 v，并投影
    同步内侧列尺度
用最终尺度重新生成量化权重，保存所需尺度
~~~

这是交替求解，不需要通过舍入算子反向传播。分母为零、尺度下溢和有限精度处理属于实现条件，不能只靠这个非退化公式覆盖。（§4.3；附录 Optimization background、Closed-form optimal solutions。）

## 3. 格式约束与收敛结论的范围

论文为 INT4 使用 $G=64$，为 MXINT4／MXFP4 使用 $G=32$，为 NVFP4 使用 $G=16$；恢复尺度的允许集合分别按 BF16、E8M0 和 FP8 UE4M3 处理。这是论文所用格式配方，不代表任意增加第二尺度后，产物无需额外布局与 kernel 支持就自动成为原生格式。

尺度投影应在更新中参与：先在连续尺度上求解、最后一次性取整，通常不会得到相同结果。但需分清两个保证：

- 固定量化值时，最近尺度投影最小化相应的一维二次子问题。
- 整个算法还会重新选择量化值，前一个子问题下降不能直接证明重新量化后的真实权重目标每步都下降。

论文定理额外假设 $\widehat Q$ 在有限轮数后完全不再改变，再讨论下降与坐标驻点；附录首先证明连续尺度的固定 $\widehat Q$ 结论，再讨论格式投影。这不等于全局最优，也不等于任意初始化、任意退化矩阵都无条件收敛。定理的非退化假设写到行，列更新也需要非零分母；不能把“各行非零”自行扩大为“各列非零”。图中变化接近零是数值观察，也不等于严格证明有限轮后完全不变。作者用 $T=15$ 作为所测设置的经验选择。（§4.3、§5 消融；附录 Proof of Theorem。）

## 4. 权重求出的尺度为何还要单独评估激活

权重目标只控制 $\|\widehat W-W\|_F$，而实际输出同时包含权重与激活量化误差。即使权重重构变好，也不能据此认定真实输入下的输出误差或生成质量下降。$v$ 会改变输入各通道范围，但不知道当前数据的大小与相关性，可能改善某些分布，也可能不适合另一些分布。

作者因此在 Llama-3.1-8B 第 0 个 block、INT4／$G=64$ 上固定量化权重，用 256 条输入比较施加与不施加列尺度的激活 SQNR：七种投影的平均增益为 $0.33$ dB，block 输出报告增益为 $0.53$ dB。这支持该实验中的部分激活侧收益；不是对所有层、模型和输入的界。附录未在该表旁完整定义缩放前后 SQNR 的共同参考和补偿测量口径，本页保留作者报告，不把数字当作已独立复核的因果分解。（附录 Isolated activation-side effect。）

作者的列尺度与 SmoothQuant 尺度在不同投影、迁移强度下相关性不同，甚至有负相关。因此不能解释成“权重精确恢复了激活统计”。[校准与范围选择](../theory/calibration-and-range-selection.md)进一步区分离线拟合、在线统计与评测数据。

## 5. 作者结果支持什么

论文将每个 Transformer block 的线性投影量化，保留 `lm_head` 高精度。质量主表是 GH200 80 GB 上的 fake quant：低比特值恢复成 FP16／BF16 后执行；对照中需要校准的方法使用 WikiText-2 训练集的 256 条、长度 8192 的序列。AWQ+ 是加上激活量化的扩展，SINQ+ 是本文作者扩展到 W/A 与新格式的版本，不能把结果无条件归给原方法默认实现。（§5 设置与基线附录。）

以同一主表的 Llama-3.1-8B 为例：

| 配置 | WikiText-2 PPL | C4 PPL |
| --- | ---: | ---: |
| BF16 | 5.62 | 8.82 |
| INT4／G64，SmoothQuant | 6.98 | 11.75 |
| INT4／G64，DualQuant | 6.73 | 11.35 |
| MXFP4／G32，SmoothQuant | 7.44 | 12.51 |
| MXFP4／G32，DualQuant | 7.35 | 12.70 |

这组结果说明竞争力，也保留一个直接反例：MXFP4 的 WikiText-2 更好，C4 却略差，不能写成所有数据集均胜出。（主表 Llama-family W+A PPL。）

真实打包部署另测 Llama-3.1-8B、INT4／G64、RTX 4090 24 GB，并使用 Nunchaku/SVDQuant 后端。作者报告 WikiText-2、序列长度 8192 的 PPL 为 6.74，fake quant 为 6.73。82 token 的无 KV prefill、生成 100 token／最终 182 token KV 的 decode，在 batch 1／16 下相对 BF16 报告 $1.39$–$2.46\times$ 端到端加速，内存减少 $2.51$–$2.61\times$。激活量化含列缩放占 W4A4 GPU 时间 $4.3$–$6.1\%$，不是相对无列缩放实现测出的纯增量成本。MX/NV 主表不能借此宣称已验证相同真实部署收益。（Runtime and memory analysis；Real packed W4A4 deployment 附录。）

## 6. 固定代码怎样接入，哪里尚未匹配

固定 commit 的主线是 `main.quantise_model` → `methods/dualquant.py:Dualquant.wrap` → `layer_wrapper_dualquant.py:wrap_dualquant_layer`。方法声明 `needs_calib_acts=False`，该路径不收集校准激活。配置文件选择单 split、行列双尺度、15 轮、列 L1 初始化和行 absmax 初始化。

`wrap_dualquant_layer` 沿输入维切成组，每组用输出行共同求列尺度。开启激活量化且设置 `scaled_before_quant` 时，它把已恢复行尺度的浮点权重写回 `Linear`，把 $v=1/\beta$ 交给 `PermLinear`；前向先转 FP32 乘 $v$，再调用激活格式量化并转回层 dtype，最后执行浮点 `Linear`。这是模拟路径，不能因数值等级低比特就称权重已打包、GEMM 已低精度。未启用该选项时，列尺度也乘回权重；多 split 分支返回 `None`，不能外推单 split 的激活侧接法。

论文与这个版本还存在以下可定位差异：

- `dualquant_with_alpha_and_beta` 每轮显式投影 `alpha_inv`，`beta_inv` 没有同样的格式投影；element-mode NVFP4 另有下限保护。不能称其已逐项实现论文两侧尺度约束。
- `_init_beta` 返回列 L1 统计的倒数，`_init_alpha` 从列归一化后的 absmax／最大等级取倒数；论文的初始化简写不能直接当作这里的同名 forward scale。
- 所带 JSON 令 `dualquant_to_element_tensor=false`，内迭代调用自带内部块尺度的量化器；`true` 才用 element-only 网格。最终重构仍走 `_final_block_quant`。推导时固定的“量化值”必须按实际分支理解。

`blockfmt/__init__.py` 要求外部 `BLOCKFMT_BACKEND` 提供 `Format`，作者 README 说明该库不可公开再分发；本地没有取得它。仓库另有真实 INT4 包装、补丁与基准脚本，本轮没有核完整 Nunchaku 依赖／设备实现，也未编译或运行。由此可以确认所读调用、尺度与模拟路径，不能声称已复现论文成绩或验证完整格式契约。

## 来源身份

- DualQuant: Dual-scale Calibration-free Weight-and-Activation Quantization for LLMs，arXiv:2610.13767v1，`https://arxiv.org/abs/2610.13767v1`。
- MahsaMoonlike/dualquant，commit `d84b7e9dff653320e47c06a365eb8295c1825bc3`，`https://github.com/MahsaMoonlike/dualquant/tree/d84b7e9dff653320e47c06a365eb8295c1825bc3`。
