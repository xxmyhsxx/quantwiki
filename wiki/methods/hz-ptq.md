---
title: H_Z-PTQ：用层输出 Fisher 指导权重与激活量化
type: method
tags:
  - ptq
  - second-order
  - weight-quantization
  - activation-quantization
sources:
  - raw/papers/2026-11-19/hz-ptq
updated: 2026-11-19
---

# H_Z-PTQ：用层输出 Fisher 指导权重与激活量化

H_Z-PTQ 先估计线性层输出的哪些扰动更容易改变整模型的预测分布，再用这个度量选坐标、权重量化范围和舍入，最后选择激活裁剪率。权重和激活都会改变同一个层输出，所以在这里评价误差，可以给两者共用一个起点。校准要通过原模型反传以收集梯度。推理使用所选变换、整数权重和随输入计算的激活范围。

## 从预测分布到层输出的代价

按论文的行输入记号，$X\in\mathbb R^{s\times d_i}$、$W\in\mathbb R^{d_i\times d_o}$，$Z=XW\in\mathbb R^{s\times d_o}$。$s$ 是序列位置数。固定输入和层之外的网络，以 $p_Z$ 为参考预测分布，比较用量化层输出 $\widehat Z$ 得到的 $p_{\widehat Z}$。记 $U=Z-\widehat Z$。在 $\widehat Z=Z$ 处，前向 KL 为零，关于 $\widehat Z$ 的梯度也为零。对足够小的扰动，剩下的二阶项约为 $\tfrac12\operatorname{vec}_{\rm row}(U)^\top F_Z\operatorname{vec}_{\rm row}(U)$。这个展开点由两分布相同给出。若用真实标签任务损失展开，一阶项需另外检查，按这里的 $U$ 定义其符号为负。（§3.1–3.2，式 (3)–(6)。）

从原模型分布采 $y\sim p_Z$，对 $-\log p_Z(y)$ 反传，得 $G=\nabla_Z[-\log p_Z(y)]$。在通常的 Fisher 正则条件下，平均行展开梯度外积给出 $F_Z$。直接存它需要 $(sd_o)^2$ 个元素。作者对每份非零采样梯度取两个 Gram 因子 $A=GG^\top$（位置 × 位置）、$B=G^\top G$（输出通道 × 输出通道），以 $c=\|G\|_F^2$ 归一化。其样本代理等价于

$$F_\otimes=\frac{A\otimes B}{c},\qquad
\|\operatorname{vec}_{\rm row}(U)\|_{F_\otimes}^2=\frac{\operatorname{tr}(AUBU^\top)}c.$$

若 $G=uv^\top$ 为秩一，$A=\|v\|^2uu^\top$、$B=\|u\|^2vv^\top$，分母恰好消掉两倍数，得到该样本的完整梯度外积。梯度秩更高时只是近似。$G=0$ 的样本对原 Fisher 外积贡献为零，写成归一化式时需单独约定零贡献。位置因子来自输出梯度，可强调会影响最终预测的位置。它和 [YAQA](yaqa.md) 的权重空间 Fisher 所在的变量轴不同。权重量化误差 $X\Delta W$ 和激活量化误差 $\Delta XW$ 都能代入这里的 $U$。二者何时可相加，见[曲率加权量化误差](../theory/curvature-weighted-quantization-error.md)。（§3.2–3.3，附录 A.1。）

## 沿一次校准推进四个决定

收集 $C_o=\mathbb E[G^\top G]$、$C_w=\mathbb E[G_WG_W^\top]$ 和逐位置梯度能量向量 $\mathbb E[\operatorname{diag}(GG^\top)]$，其中 $G_W=X^\top G$，$G_X=GW^\top$。因此 $C_x=\mathbb E[G_X^\top G_X]=WC_oW^\top$。变换 $X_T=XT$、$W_T=T^{-1}W$ 保持浮点 $Z$，使 $G_{X_T}=G_XT^{-\top}$、$G_{W_T}=T^\top G_W$。据此可在所得坐标换算旧统计。（§3.2–3.4，附录 A.2–A.3。）

1. **选变换。** 附录 A.1 在给定样本/梯度和步长下，把每个舍入误差视为独立、零均值、均匀分布，方差是步长平方除以 12，并暂忽略裁剪。式 (11) 中，激活侧以相对能量 $A_{tt}/c$ 给各 token 的网格跨度平方加权，权重侧以 $B_{jj}/c$ 给各输出通道的跨度平方加权。分开平均跨度和梯度范数还用到二者的协方差可忽略。若 $P=MM^\top$，平衡目标为 $\operatorname{tr}(C_wP)+\operatorname{tr}(C_xP^{-1})$，两因子正定时 $P=C_w^{-1}\mathbin{\#}C_x$，$\#$ 为矩阵几何均值。正文对 $M=P^{1/2}$ 做块对角近似，再右乘正交 Hadamard 以减小组内跨度。右乘正交矩阵保持已平衡的梯度范数。解析最优性只属于正定的范数平衡子问题。（式 (11)–(12)，附录 A.1–A.2。）
2. **在当前权重 tile 上搜范围并定码。** 固定 $T$。把只含权重误差的 $U=X_T\Delta W_T$ 代入层输出代理，trace 循环移位后，位置因子 $A$ 变成权重输入侧的 $X_T^\top A X_T=G_{W_T}G_{W_T}^\top$，通道因子仍是 $B$。论文再将两个因子分别取均值，近似还要求样本梯度总能量近似常数、因子的误差加权相关项很小。

   每个量化 tile 包含 $k_i$ 个输入通道和 $k_o$ 个输出通道，共用一个尺度。论文在逐块处理前分别按两轴的 Fisher 块迹排序，使高迹块优先，再在排序后网格从右下按反对角线走。两侧的 block-LDL 按 $k_i,k_o$ 分解 $T^\top C_wT$ 与 $C_o$，得到 $L_i,D_i$ 和 $L_o,D_o$。若 $k_o=1$，正的 $D_o[k]$ 对同一 tile $(j,k)$ 的候选只是公共倍数。对各尺度候选，把当前舍入输入量化，用 $D_i[j]$ 衡量还原值离原变换权重的距离，保存得分最好的尺度和对应硬码。附录 B 在 $[\max|w|,2\max|w|]$ 内取 500 个候选范围参数。
3. **把刚定码的误差反馈到后续 tile。** 权重的舍入输入从 $W_T$ 起步。每定好一个 tile，就用它的残差 $\Delta W=W_T-Q(W^{(t)};s_w)$，其余位置置零。式 (16) 用 $L_i^\top\Delta W L_o$ 更新剩余 tile 的舍入输入。沿既定顺序为下一 tile 重搜尺度并定码，仍用原 $W_T$ 为参照，用更新后的 $W^{(t+1)}$ 生成候选。$L$ 的具体三角约定、遍历遇同分时的次序和实际掩码留待匹配代码。（§3.5，式 (13)–(16)。）
4. **确定激活裁剪率。** 权重阶段之后，对每一候选 $\gamma_x$ 用校准序列中的实际 $X_T$ 求量化步长、量化并得到扰动 $\Delta X_T=X_T-Q(X_T;\gamma_x)$。式 (17) 以同一份校准统计给这些扰动打分。对位置 $t$ 的行向量 $e_t=(\Delta X_T)_{t,:}$，该代理累加 $a_t e_t(T^{-1}C_xT^{-\top})e_t^\top$，$a_t=\mathbb E[\|G_{t,:}\|_2^2]$。这一展开说明逐位置能量只作权重，候选扰动来自每条序列本身。附录 B 用 32 条序列比较 $[0.5,1]$ 内 100 个候选。式 (10) 用调整后的 $W_T^*$ 描述目标，式 (17) 用原模型梯度经坐标变换得到的因子近似它，最后量化权重是否进入统计重算未由代码验证。选好 $\gamma_x$ 后，推理按当前输入求范围和步长。g32 两组实验固定 $\gamma_x=1$。（式 (10)、(17)，附录 B–C。）

这些近似分开了求解过程。若权重与激活误差较大、同向或大量来自系统性裁剪，联合输出误差的交叉项可能显著。此时应使用实际 $\widehat Z$ 再算参考预测 KL 与目标任务指标。

## 作者实测覆盖

主比较使用 Llama 3.2 1B Instruct、Llama 3 8B、Ministral 8B Instruct、Qwen3 8B。校准是 DCLM-Edu 随机 2048 条、每条 2048 token，正文报告校准依赖方法的三个种子均值与标准差。评价为 2048 长度的 WikiText PPL、六个常识任务的平均归一化准确率（PIQA、WinoGrande、HellaSwag、ARC-E/C、LAMBADA）。W4A4KV4 权重逐输出通道、激活逐 token，变换的块为 128。另有 W4-g32 与 W4A4-g32，变换分块为 32。

- 图 1 用 Llama 3.2 1B Instruct 的 W4A4 线性层扰动比较代理分数与参考输出 KL，双轴均以 dB 表示。层输出 Fisher 和 Kronecker 代理的相关强于层输出 Frobenius 损失或权重空间 Fisher。这回答的是同一测量的代理选择，未直接测得任务分数的排序能力。
- W4A4KV4 中，Llama 3.2 1B Instruct 的 WikiText PPL 为 16.05，对照 FlatQuant+GPTQ 为 17.23，常识均分为 54.21 对 52.95。Llama 3 8B 的同一对照中，PPL 7.06 对 7.19，常识均分却为 67.25 对 67.32。g32 的第 3 表以 PPL 优势更一致，例如 Qwen3 8B W4A4 的 9.99 对 CAT+GPTQ 的 10.11。在 Qwen3 8B W4A4KV4 消融里，用 Hadamard 替代梯度平衡使 PPL 从 10.43 升到 25.19，而简化 Hessian 得 10.42；消融影响依赖模型。（§4、表 2–5。）

附录给出了校准与打分配置。所读 v1 未注明匹配硬件、整数内核或吞吐测试，也未取得独立作者实现。离线开销包括反传、因子存储、变换与候选搜索。在线需实现所选坐标下的激活变换和动态量化，逆变换可预并入权重。W4A4KV4 的 KV4 是该对照的一项配置，本文核读的曲率机制作用在所述线性层。向 W2 或图文模型迁移时，需重新验证小扰动、标签采样和位置曲率假设。

## 来源身份

- *A Unified Hessian-Guided Framework for Post-Training Quantization*，arXiv:2610.40345v1，`https://arxiv.org/abs/2610.40345v1`。研读 §2–5、式 (3)–(17)、图 1–3、表 1–8 与附录 A–C。
