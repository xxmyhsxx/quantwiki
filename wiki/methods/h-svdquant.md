---
title: H-SVDQuant：低秩保护、Hessian 消去与 W4A4 残差选码
type: method
tags:
  - ptq
  - low-rank
  - reconstruction
  - activation-quantization
sources:
  - raw/papers/2026-10-26/h-svdquant
updated: 2026-10-26
---

# H-SVDQuant：低秩保护、Hessian 消去与 W4A4 残差选码

H-SVDQuant 为扩散 Transformer 的 W4A4 量化保留很小的高精度低秩旁路。它在选择残差整数码时，先解析消去可重新拟合的低秩输出因子，使残差目标不再惩罚保护子空间内能够补回的权重误差；激活感知扩展还加入低比特残差对激活舍入误差的放大。这与先固定量化主体、再寻找补偿的[QERA](qera.md)有不同的优化对象。

本页依据 Deflating the Hessian: Rank-4 W4A4 Quantization for Multimodal Diffusion Transformers，arXiv:2610.11315v2。已核正文、关键消元/初始化/平滑推导和详细算法、代表表及PDF第4页公式。本地未取得匹配作者实现，未运行上游程序、生成模型或GPU。

## 1. 两路算子与精确误差

本篇采用行输入 $X\in\mathbb R^{m\times c}$、权重 $W\in\mathbb R^{c\times n}$，$m$ 是校准输入向量数，不是提示条数。用正对角矩阵 $D$ 做等价变换 $\widetilde X=XD^{-1},\widetilde W=DW$。部署的实数算子为

$$\widehat Y=\widetilde X L_1L_2+Q_A(\widetilde X)\widehat R,\quad L_1\in\mathbb R^{c\times r},\quad L_2\in\mathbb R^{r\times n}.$$

低秩因子保持FP16/BF16，第一路使用未做A4量化的 $\widetilde X$；第二路才使用动态分组A4输入和低比特残差权重。低秩旁路额外保存 $r(c+n)$ 个高精度参数并执行两次小矩阵乘，不能把完整存储直接计为 $4cn$ bit。

令 $C=\widetilde W-L_1L_2-\widehat R$、$E_A=Q_A(\widetilde X)-\widetilde X$，则

$$Y-\widehat Y=\widetilde XC-E_A\widehat R.$$

定义 $H=\widetilde X^\top\widetilde X/m$、$\Sigma_A=E_A^\top E_A/m$、$\|B\|_M^2=\operatorname{Tr}(B^\top MB)$，精确平方误差为

$$\frac1m\|Y-\widehat Y\|_F^2=\|C\|_H^2+\|\widehat R\|_{\Sigma_A}^2-\frac2m\operatorname{Tr}(C^\top\widetilde X^\top E_A\widehat R).$$

这里的激活误差乘的是最终量化残差 $\widehat R$，不能替换成量化前的临时残差。条件零均值舍入噪声假设才能在期望中去掉交叉项；实际确定性4 bit舍入不自动满足这一条件。（§3.1、附录A与D末。）

## 2. 消去可重拟合因子怎样改变度量

先在所选代理中固定 $D,L_1,\widehat R$。最小化 $\tfrac12\|\widetilde W-L_1L_2-\widehat R\|_H^2$ 对 $L_2$ 的正规方程给出一个最小范数解：

$$L_2^*=(L_1^\top HL_1)^\dagger L_1^\top H(\widetilde W-\widehat R).$$

$\dagger$ 为Moore–Penrose伪逆；奇异时不能直接换成普通逆。把最优因子代回得到

$$H_\perp=H-HL_1(L_1^\top HL_1)^\dagger L_1^\top H,\qquad H_\perp L_1=0,$$

以及剩余权重目标 $\tfrac12\|\widetilde W-\widehat R\|_{H_\perp}^2$。这不是丢弃原始输入中的重要方向，而是计算“低秩分支最优补偿以后，仍补不了多少误差”。恒等式依赖每个候选都允许重新拟合 $L_2$，若把 $L_2$ 冻住不改，不能继续使用同一个解释。

**教学例：**固定 $H=\operatorname{diag}(100,1)$、$L_1=(1,0)^\top$，有 $L_1^\top HL_1=100$，消去后 $H_\perp=\operatorname{diag}(0,1)$。第一方向可由重拟合的 $L_2$ 吸收，所以不再向残差量化计权重重构费用；第二方向仍要由残差表示。此例固定保护子空间，没有声称完整初始化必然选坐标轴，也没有模拟实际INT4码字。（§3.2命题1、附录B；例子为整理者展开。）

### 2.1 解析最优不等于确定性W4A4输出最优

上式在实数最小二乘模型中，对论文代理的 $L_2$ 条件子问题精确最优。下一节的激活惩罚 $\lambda_A\|\widehat R\|_{\overline\Sigma_A}^2/2$ 不含 $L_2$，因此启用它也不改变这一步的闭式解。在固定 $D,L_1,\widehat R$、满足条件零均值激活噪声的期望模型下，同一公式也可解释为期望重构目标的解。

但对缓存中实际确定性 $E_A$，完整输出最小二乘的目标是

$$\min_{L_2}\frac1{2m}\left\|\widetilde X\widetilde W-Q_A(\widetilde X)\widehat R-\widetilde XL_1L_2\right\|_F^2.$$

令 $K=\widetilde X^\top E_A/m$、$G=L_1^\top HL_1$，由完整算子作正规方程，得到一个最小范数解

$$L_{2,\rm full}^*=G^\dagger L_1^\top\left[H(\widetilde W-\widehat R)-K\widehat R\right].$$

相对论文代理公式，多出 $-G^\dagger L_1^\top K\widehat R$；只有这项为零时两式一致。此式是按第1节精确误差作的整理者推导，不声称作者实现了这一步完整输出拟合。最后按完整W4A4 MSE筛选访问状态，也不会自动将其 $L_2$ 重新优化为 $L_{2,\rm full}^*$。（原文§3式4–8、附录B及D末明确分开的精确误差与代理。）

## 3. 激活感知为何同时改变目标和距离

作者用分组范围构造激活噪声的对角代理：

$$\overline\Sigma_A=\operatorname{Diag}(s_A),\qquad(s_A)_i=\frac{1}{12\kappa_A^2}\mathbb E_t\max_{j\in\mathcal G(i)}\widetilde X_{tj}^2,\qquad\kappa_A=2^{b_A-1}-1.$$

$\mathcal G(i)$ 是包含通道 $i$ 的激活组；同token同组共用量化尺度。$\Delta^2/12$ 来自均匀舍入噪声近似，这里没有估计跨通道相关误差。选择 $\lambda_A\ge0$ 后，代理为

$$\mathcal L=\tfrac12\|\widetilde W-L_1L_2-\widehat R\|_H^2+\tfrac12\lambda_A\|\widehat R\|_{\overline\Sigma_A}^2.$$

第二项不依赖 $L_2$，故仍可消去它。完成平方得到

$$M_Q=H_\perp+\lambda_A\overline\Sigma_A,\quad T_Q=M_Q^\dagger H_\perp\widetilde W,\quad\mathcal L_{\rm code}=\tfrac12\|\widehat R-T_Q\|_{M_Q}^2+\text{与码无关的常数}.$$

由于两个矩阵均为半正定，$H_\perp\widetilde W$ 属于 $M_Q$ 的值域，因此伪逆目标满足完成平方所需的方程。不能只把GPTQ中的Hessian换成 $M_Q$ 而继续使用任意旧目标：噪声项同时调整了拟合目标与度量。（§3、附录D末。）

**收缩目标的教学例：**沿用 $H_\perp=\operatorname{diag}(0,1)$，设 $\overline\Sigma_A=I,\lambda_A=1$，一列 $\widetilde w=(10,2)^\top$。则 $M_Q=\operatorname{diag}(1,2)$，$t=(0,1)^\top$。忽略离散网格时，第二方向的目标从2变为1，是在权重重构与激活噪声放大间折中；第一方向的低秩补偿并不免除低比特残差承载该方向时的激活噪声费用。此例不证明真实A4舍入满足代理噪声模型。

实际求解用小对角加载保证分解稳定。用 $M_Q+\epsilon I$ 且重新求 $T_\epsilon=(M_Q+\epsilon I)^{-1}H_\perp\widetilde W$，相当于给原码目标加 $\epsilon\|\widehat R\|_F^2/2$；在初始残差 $R_0$ 周围做另一条稳定化则以 $R_0$ 为中心。加上从目标构造组尺度的差异，未加载连续目标等价，不表示两条实际路径生成同样整数码。原始 $H_\perp L_1=0$ 是未加载恒等式，不能宣称稳定化后的度量仍精确消去该方向。

## 4. 初始化、平滑与两轮候选怎样衔接

初始化先取 $H_{\rm reg}=H+\rho I\succ0$，计算

$$L^*=H_{\rm reg}^{-1/2}[H_{\rm reg}^{1/2}\widetilde W]_r,$$

其中 $[\cdot]_r$ 是秩 $r$ 截断SVD。它对这个正则化加权低秩问题最优；不是普通权重SVD，也不是整个联合量化问题最优。它提供输入侧保护子空间，之后的 $L_2$ 会随最终整数码再拟合。

平滑闭式初始化为 $d_i\propto[h_i/(\sum_j|P_{ij}|^p)]^{1/(p+2)}$，$p\ge1$ 是非分组 $\ell_p$ 范围松弛的指数。这里的 $P$ 和曲率均在更新 $D$ 前的原输入坐标中定义；不是加权SVD使用的 $H_{\rm reg}$，也不是下一步已平滑的 $H$。闭式要求 $h_i>0$ 且对应残差行范数非零；退化通道的具体数值处理未由匹配代码核实。随后按几何均值归一化，可在缓存上做log空间细化；不能称为原始分组W4A4目标的无条件闭式最优解。（§3.2、附录C–D。）

详细算法按两轮处理：

1. 只积累一次原坐标 $H_0=X^\top X/m$。第一轮取 $P=W,h_i=(H_0)_{ii}$。第二轮令上一轮原坐标保护因子 $A_{\rm prev}=D_{\rm prev}^{-1}L_{1,\rm prev}$，取 $P=W-A_{\rm prev}L_{2,\rm prev}$，并令 $h_i$ 为 $H_0-H_0A_{\rm prev}(A_{\rm prev}^\top H_0A_{\rm prev})^\dagger A_{\rm prev}^\top H_0$ 的第 $i$ 个对角元。
2. 更新 $D$，变换激活、权重和 $H=D^{-1}H_0D^{-1}$，重新初始化保护子空间。
3. 计算 $H_\perp$。激活感知路径用 $(M_Q,T_Q)$ 做GPTQ式选码；权重路径则量化初始化残差 $R_0=\widetilde W-L_1L_{2,0}$。
4. 对所得 $\widehat R$ 重拟合 $L_2$，用缓存输入上的动态W4A4输出MSE评价整个候选，保留访问过的最好 $(D,L_1,L_2,\widehat R)$。

重新初始化子空间、离散GPTQ及噪声代理都不构成完整目标的精确坐标下降证明。保留最好访问状态保证不会交付比已访问状态更差的缓存MSE，但不保证全局最优、独立数据泛化或生成质量单调提高。

## 5. 作者证据及适用条件

主要DiT为PixArt-Σ、SANA-1.6B、FLUX.1-dev、Qwen-Image 50步，W4A4/group64、rank4高精度分支；128条SVDQuant校准提示，跨block用参考激活、块内顺序回放。主表除PixArt用 $\lambda_A=0.05$ 外，其余取0；**不启用激活代理仍会实际量化激活**，不能称作W4A16，也不能把主表全部收益归于激活感知项。

MJHQ-5K/sDCI-1K评测以相同提示、seed、初始latent、1024×1024与步数配对原生教师。SANA的MJHQ上，rank4 SVDQuant/H-SVDQuant的PSNR为19.64/20.25、LPIPS为0.176/0.161；ImageReward却为1.1213/1.1053。教师保真提升不等于每个语义/偏好指标都更好，rank4也并非在全部模型和指标上优于rank32或DiRotQ。（§4–5、主表。）

Qwen3-8B另用group128与128条×512 token校准。受控2×2消融中，固定普通/加权初始化时，消去度量使PPL分别减少0.020/0.006，完整配方的较大收益不能全算在单一Hessian消去上。rank0已有10.72 PPL，也说明rank4/32比较同时含平滑、量化和校准差别。（§6、诊断与消融表。）

论文报告SANA离线PTQ时间30.0→4.8分钟，这是校准费用，不能推出推理快6.25倍。rank4相对rank32的旁路参数缩小八倍，也不意味着整个模型容量、FLOP或延迟缩小八倍。完整硬件分派、融合、物理打包及端到端性能均未由本次静态研读验证。

## 来源身份

- Deflating the Hessian: Rank-4 W4A4 Quantization for Multimodal Diffusion Transformers，arXiv:2610.11315v2，`https://arxiv.org/abs/2610.11315v2`；§3–6、附录消元/子空间/平滑及详细算法，代表主表与消融；教学矩阵例为整理者推导。
