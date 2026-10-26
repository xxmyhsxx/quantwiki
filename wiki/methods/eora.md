---
title: EoRA：为固定压缩主体构造任务相关的低秩补偿
type: method
tags:
  - ptq
  - low-rank
  - reconstruction
  - calibration
sources:
  - raw/papers/2026-10-20/eora
  - raw/repositories/2026-10-20/eora
updated: 2026-10-27
---

# EoRA：为固定压缩主体构造任务相关的低秩补偿

EoRA 在量化或剪枝后的固定模型旁增加低秩分支，用少量任务校准数据决定补偿方向，无需反向传播。一个压缩主体可以搭配不同任务的旁路，调节恢复质量与额外存储、执行成本。它需要原始权重和压缩权重的差，不能只凭一份缺少参考权重的压缩模型直接求解。

加权低秩近似的代数与 [QERA-exact](qera.md) 转置后相同；本页着重说明 EoRA 的固定主体、任务校准、模型状态传播，以及论文描述和固定实现的具体边界。依据 arXiv:2410.21271v6 的方法、定理、任务设置和代表结果，并核读 NVlabs/EoRA commit `6a42e2edcc7559422d14ccf79b0105b2d8a78c76` 的 `EoRA/eora.py` 中所选 eigen 路径；未运行作者程序或设备内核。

## 1. 低秩预算应该补哪种误差

采用列输入：$W,\widehat W\in\mathbb R^{m\times k}$，$X\in\mathbb R^{k\times N}$，其中 $\widehat W$ 是压缩主体解码后的数值矩阵，固定不动。令 $D=W-\widehat W$，求

$$\min_{\operatorname{rank}(C)\le r}\|(D-C)X\|_F^2,\qquad C=BA,$$

其中 $B\in\mathbb R^{m\times r}$、$A\in\mathbb R^{r\times k}$。部署计算为 $\widehat W x+B(Ax)$。普通残差 SVD 对 $D$ 截断，最小化权重空间误差 $\|D-C\|_F^2$；EoRA 希望减少经任务输入激发后的输出误差。（§2–3、Algorithm 1。）

沿用已有低秩知识的教学例：$D=\operatorname{diag}(2,1)$、$XX^\top=\operatorname{diag}(0.01,100)$、秩预算 1。普通 SVD 保留第一方向，未补第二方向的输出误差平方为 100；输入加权后应保留第二方向，剩余误差只有 $2^2\times0.01=0.04$。重要性由残差与输入共同决定，不能只按权重残差大小排序。

## 2. 投影、截断和逆投影为何组成一个解

令输入 Gram 为 $G=XX^\top=Q\Lambda Q^\top$，定义 $F=Q\sqrt\Lambda$，则 $FF^\top=G$，因此

$$\|(D-C)X\|_F^2=\operatorname{tr}[(D-C)G(D-C)^\top]=\|(D-C)F\|_F^2.$$

$G$ 是未中心化输入二阶统计，不应减均值。若按有效 token 数整体归一化，只乘全局正常数，不改变同一固定问题的最优 $C$；对不同样本不均匀加权则会改变目标。

当 $G\succ0$ 时 $F$ 可逆，右乘 $F$ 保持秩。令 $Z=CF$，对 $DF$ 作秩 $r$ 截断

$$Z_r=U_rS_rV_r^\top,\qquad C_\star=Z_rF^{-1}.$$

最小误差是 $DF$ 被舍弃奇异值的平方和。可将奇异值平方根分到两因子：$B=U_r\sqrt{S_r}$、$A=\sqrt{S_r}V_r^\top F^{-1}$。论文把全部奇异值放到 $B'$ 的写法与此乘积等价；因子有限精度时不保证逐 bit 等价。（§3、Theorem 1；平方目标、尾和与因子分配为等价教学展开。）

投影及逆投影发生在离线求因子时，推理无需再计算 $G,Q,F$。但 $F$ 含尺度，并非正交旋转；不能套用正交变换“转置就是逆”的结论。$G$ 对称只保证可特征分解，不保证特征值正或 $F$ 可逆。奇异时可在观测子空间用伪逆构造最优响应，未观测方向不由校准数据确定；小特征值取逆还可能放大因子。谱修补、阻尼、量化因子都会改变理想问题或实际精度，须单独说明。

## 3. 固定代码实际累积什么统计

论文 §3 将 $\widetilde X$ 描述为校准集上的平均激活，又在 Theorem 1 中以 $XX^\top$ 推导输出目标。先平均激活再外积与先外积再平均一般不同，不能仅凭这个名称推定实现。（固定 `llama_sequential_eigen`，`eora.py:385–528`。）

实际 hook 接收按行存 token 的输入，转 FP32，对每个序列计算 `inp.transpose(1,2) @ inp`，再沿 batch 求和；它没有先平均激活，也没有减均值。但累积式也不是标准等权均值。令配置中的固定序列数为 $N_s$，第 $j$ 次 hook 的 batch 大小为 $b_j$，该次 batch 内各序列 Gram 的和为 $G_j$，累计量为 $S_j$，实现为

$$S_j=\frac{N_s}{N_s+b_j}S_{j-1}+\frac{G_j}{N_s},\qquad S_0=0.$$

在所选一序列一次的调用中 $b_j=1$，后来的样本具有更大权重。例如 $N_s=2$ 时，$S_2=G_1/3+G_2/2$，不等于 $(G_1+G_2)/2$，通常也不是它的常数倍。可将其解释为一份非均匀加权输入度量：理想截断 SVD 对这份实际 $S$ 求解，不自动最小化等权拼接校准数据的输出误差。改变数据遍历顺序还可能改变统计。这是静态代码核对，不是已测得模型质量差异。

随后代码将统计转 FP64 做 `eigh`。若发现负特征值，将负值替换为最小正特征值；没有为零特征值作相同修补，也未覆盖不存在正特征值时的通用处理。因此不能称它保证任意经验统计可逆。构造 $F,F^{-1}$ 后转 FP32，对 $DF$ 做 SVD，最终两因子转成压缩权重 dtype。负谱修补与有限精度意味着实际结果不必等于原始经验目标的理想解析解。

## 4. 校准时哪一版模型产生输入

所核主入口先得到压缩权重，再重新加载原始模型进入 eigen 补偿，按 **Transformer block** 顺序推进。

1. 先捕获第一 block 的输入，当前 block 内所有目标线性层注册 hook；它们此时仍用原始权重前向，收集各自统计。
2. 移除 hook 后，逐个为这些线性层求 $A,B$，暂将该层数值权重设为 $\widehat W+BA$，同时将因子按 `lora_A.weight`、`lora_B.weight` 名称放入返回字典。
3. 整个 block 都替换后重新前向，把补偿后输出作为下一 block 输入。

所以“上游已补偿”指已经完成的前序 block；同一 block 内后一线性层采统计时，前一线性层仍用原始权重。若中间有非线性，部署时前一层变为 $\widehat W+BA$ 后，后一层实际输入未必等于采统计时的输入。这份闭式解只针对收集到的固定输入，不是全网 teacher 输出与压缩模型输出差的联合最优。

临时合并为稠密权重是校准传播方式，不意味着最终部署必须把旁路合入压缩主体。另一个 `compressed_lowrankLinear.forward` 路径显式计算浮点 `x @ compressed_weight.T + lora_B(lora_A(x))`。本轮核到因子返回、后续模块装载及所选前向，未据键名宣称已经完成可切换适配器的导出/服务接入。模型状态的采集与传播条件可与[校准和范围选择](../theory/calibration-and-range-selection.md)对照。

## 5. 任务恢复与执行成本分别判断

论文使用单 H100，主要考察 LLaMA2-7B/13B、LLaMA3-8B，压缩包括 GPTQ 3/4 bit、SparseGPT 2:4 剪枝及组合。语言生成用 128 条长度 2048 的 WikiText2 校准序列；ARC-C 和数学任务用 32 条相应任务训练数据加 32 条 C4。任务专用校准不等于需要反传，也不保证旁路迁移到另一任务同样有效。（§4，Experiments Details。）

量化主表中 LLaMA3-8B、秩 128、W3 的 WikiText2 PPL 从未补偿 15.64 降到 EoRA 10.06，ARC-C 从 20.90% 到 31.74%；W4 的 PPL 从 7.00 到 6.80，但 ARC-C 的 EoRA 47.44% 低于 Act-S 47.86%。这些是各自任务校准下的作者报告，不能写成一个通用旁路同时取得所有指标或任何压缩设置全面最好。（表 `gptq_r128`。）

旁路有 $r(k+m)$ 个参数；16 bit 因子约占 $2r(k+m)$ 字节，另需 $Ax$ 与 $B(Ax)$。共享压缩主体、离线无需训练，都不表示推理免费。论文提出在量化主路内核中计算 $B(Ax)$ 并累加到共享输出缓冲，减少主路结果写回后再为旁路读取的搬运，并报告相对 FP16 的速度；本轮所核浮点 wrapper 不能证明该整数融合内核已接入。因子再量化也会改变闭式重构，需要对应格式、质量和内核证据。后续 [BiLoCo](biloco.md)进一步把因子精度纳入表示预算，必须另外判断其约束和执行条件。

当前未核独立融合设备体、全部附录表和多适配器运行，也未运行模型。可确认的是加权补偿的代数、固定 eigen 路径的统计与状态流，以及这些条件相对于理想目标的差异。

来源：*EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation*，arXiv:2410.21271v6，§2–4、Theorem 1、Algorithm 1、量化主表与 Inference Speed Evaluation 附录；`https://arxiv.org/abs/2410.21271v6`。源码 NVlabs/EoRA commit `6a42e2edcc7559422d14ccf79b0105b2d8a78c76`，`EoRA/eora.py` 所选路径。
