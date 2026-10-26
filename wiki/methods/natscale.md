---
title: NatScale：校准专家敏感性反差并分配量化预算
type: method
tags:
  - mixed-precision
  - moe
  - sensitivity
  - ptq
sources:
  - raw/papers/2026-10-26/natscale
updated: 2026-10-26
---

# NatScale：校准专家敏感性反差并分配量化预算

NatScale 为 MoE routed experts 选择 gate、up、down 三个投影的量化配置，在编码载荷的字节预算下优化一张候选成本表。它保留专家敏感性排序，但校准分数之间的差距，再结合联合输出误差与权重结构先验分配资源。它改变的是离线配置选择，不是每个 token 在线切换专家位宽。

本页依据 Beyond Expert Rankings: Contrast Calibration for Mixed-Precision MoE Quantization，arXiv:2610.20353v1。已核正文、反差/残差/求解器附录及代表实验；本地未取得匹配作者实现，未运行求解器、量化模型或硬件实验。

## 1. 排序相同，预算选择仍可不同

设 $i$ 是“层—专家”，$c_i$ 包含 gate/up/down 的格式与候选权重，$C_i(c_i)$ 为编码载荷字节，$B$ 为总上限。目标是

$$\min_{c_i\in\mathcal C_i}\sum_i d_i(c_i),\qquad\sum_i C_i(c_i)\le B.$$

这里的 $d_i$ 是经验代理，不是最终任务损失。即使敏感性排序固定，权重比值也会改变候选升级的价值。**教学例：**两个专家分数比为2:1，略去不改变分配的共同归一化，记 $g_A=2,g_B=1$；等字节升级只能选一个，未加权局部成本分别减少1和3。权重 $w=g$ 时收益为2和3，选B；权重 $w=g^2$ 时收益为4和3，选A。两种权重都保持A排在B前，但分配不同。只排序会漏掉候选误差收益及分数反差。（§3–4；例子为整理者构造。）

## 2. 梯度统计与反差校准

在原生 checkpoint 上，令 $v_{i,t}=\partial\mathcal L_{\rm CE}/\partial y_{i,t}$，损失是求和的 next-token 交叉熵，测量位置为专家 down 输出。设输出宽度为 $H_i$、第 $s$ 个 fold 实际路由事件数为 $n^{\rm orig}_{s,i}$，先求

$$G_i=\frac{\sum_s\sum_{t\in\mathcal T^{\rm orig}_{s,i}}\|v_{i,t}\|_2^2}{H_i\max\{\sum_s n^{\rm orig}_{s,i},1\}},\qquad g_i=\frac{G_i}{|\mathcal I|^{-1}\sum_jG_j}.$$

它是被激活事件上的每分量平均梯度能量，不是累计出现次数；全局归一化保留跨层相对尺度，不能各层单独除均值后还声称跨层关系相同。若所有 $G_i$ 都为0，应先拒绝空正支持，再进行归一化，不能执行零分母。路由与下游网络已经参与这个输出梯度的形成，不应再凭名称额外乘一个未经定义的 gate 权重。

只在正支持 $\mathcal I_+=\{i:g_i>0\}$ 上，令 $w_i=g_i^\beta$，并将平方权重归一化：

$$q_i(\beta)=\frac{g_i^{2\beta}}{\sum_{j\in\mathcal I_+}g_j^{2\beta}},\quad u_i=1/|\mathcal I_+|,\quad\mathcal J(q,u)=D_{\rm KL}(q\|u)+D_{\rm KL}(u\|q)=\tau.$$

$\mathcal J$ 衡量专家权重分布与均匀分布的差别，不是原模型与量化模型输出的 KLD。平方对应论文选定的能量坐标；实际成本使用 $w_i$，不是 $q_i$，也不按 $q_iB$ 直接分配字节。若分数正且不恒定，$\mathcal J$ 随 $\beta\ge0$ 连续严格增加，从0到无穷，因此每个 $\tau>0$ 有唯一正解，可用带括区间的求根法确定。零分数保持零权重；空支持或正分数全相等时拒绝正目标，不自动改成统一权重。（§3.2、附录A。）

整理者展开：取 $x_i=\log g_i,t=2\beta$、$\psi(t)=\log(N^{-1}\sum_i e^{tx_i})$，有 $\mathcal J=t[\psi'(t)-\psi'(0)]$，$\psi''(t)=\operatorname{Var}_{q^{(t)}}x>0$，直接得到严格单调性。近乎相等但不完全相等的分数仍会被放大到固定反差；该校准不判断微小差异是否只是采样噪声。

默认 $\tau=1$ nat 来自论文对非负能量的最大熵参考及幅值 $\sqrt g$ 的 Weibull 拟合恒等式，是统计锚点，不是部署质量最优定理。正文的反差扫描也显示不同预算、KLD与PPL可能偏好不同目标。（§4、附录A。）

## 3. 三个投影的误差为什么一起测

对固定回放输入，专家候选输出为

$$y_i^c(x)=W_{i,D}^{c_D}\Phi_i(W_{i,G}^{c_G}x,W_{i,U}^{c_U}x),\qquad\Phi(a,b)=\operatorname{SiLU}(a)\odot b$$

（具体模型还可能有裁剪与数值格式）。gate/up 在非线性乘积中交互，down 又作用于被改变的激活，单独测三个投影再相加会漏掉交叉项。令同一回放输入上的残差为 $\Delta y=y_i^c-y_i^0$，则

$$M_{s,i}(c)=\frac{\sum_{t\in\mathcal T^{\rm rep}_{s,i}}\|\Delta y_{i,t}(c)\|_2^2}{H_i\max\{n^{\rm rep}_{s,i},1\}},\quad E_i(c)=\sum_s\pi_sf_{s,i}\sqrt{M_{s,i}(c)},\quad f_{s,i}=n^{\rm orig}_{s,i}/T_s.$$

六个fold等权 $\pi_s=1/6$。这是输出差的原始RMS，不再除以原生输出RMS。先对每fold取RMS，再乘原始路由频率，最后求和；不是先平均MSE再开平方。梯度统计描述“使用时对输出扰动多敏感”，$f$ 再表示这类事件的暴露量。与 [ProQuant](proquant.md) 的条件平均成本不同，不能把二者都称作同一种频率加权目标。

结构先验按三个投影平均：

$$A_i(c)=\tfrac13\sum_{p\in\{G,U,D\}}\chi_{i,p}(c_p)\frac{\widetilde\alpha}{\alpha_{i,p}}\operatorname{Var}(W_{i,p})2^{-2b_{i,p}(c_p)},\qquad d_i(c)=w_iA_i(c)E_i(c).$$

$\alpha_{i,p}$ 是权重谱尾指数，$\widetilde\alpha$ 是全目标投影的中位数；$b$ 对整数格式用名义位数、向量格式用有效bpw。DeepSeek候选保留原生MXFP4时 $\chi=0$，其他候选一律 $\chi=1$。该乘积是经验组合，不是由 Taylor 展开唯一推导的损失等式；结构因子的位宽衰减与实测误差虽都有关精度，不能自行删掉一项或将其解释为独立概率。

原文在局部路由不变、匹配原生输入事件下用 Cauchy–Schwarz 得到一阶影响上界，含 $f\sqrt G\sqrt M$。它没有推出任意校准幂、结构先验及回放事件均使 $d$ 成为最终CE变化上界。实际 $M$ 的回放事件集与原始梯度事件集可不同；原始频率为正但回放为空时，论文规定该项MSE为0，不能据此认定该专家无量化误差。（附录B、C。）

候选回放遵循各 checkpoint 的局部算术：Qwen保留BF16中间舍入，DeepSeek还含clamp与分块FP8激活重构；矩恒等式评价down映射时没有再做最终BF16输出舍入。该模型不是设备结果逐位复现，也不固定最终整网的路由。联合误差在不同预算/任务的消融中并非总胜过分别测量。（§5、附录C及消融。）

## 4. 字节预算、LP下界与可行取整

缓存梯度、频率、候选权重和误差后，改变 $\tau$ 或 $B$ 只需重新加权与求解，不必重新跑模型。$\tau$ 是预先指定的反差目标，数据决定对应指数，预算另进求解器。固定目录包含NINT整数和NVQ向量格式及其候选权重，不是临时任意选择组大小。候选数为每投影14种的Qwen专家 $14^3=2744$ 组合，以及11种的DeepSeek专家1331组合；缓存和矩复用节省重复回放，前期收集仍有成本。

求解先检查每专家最小载荷之和不超过预算，再移除支配点并构造各专家“载荷—成本”的下凸包。允许在候选间使用分数混合得到LP下界，按每新增字节减少的成本选择升级；遇到只付得起一部分的边界，取整从较小载荷端开始，再接受满足前置配置且剩余字节足够的后续升级。分数混合只是优化松弛，不是部署时随机选择两个位宽。

算法还允许调用方提供一个已有的完整配置映射，原文称optional parent map；它不是LP的分数解，也不是算法自动生成的搜索树节点。只有它使用同一候选目录、在当前预算下可行，且当前代理目标严格小于新取整结果时，才用它替换返回值。未提供时只比较新求解的结果。（附录C算法。）

设离散最优值为 $J^\star$、LP最优为 $J^{\rm LP}$、返回可行目标为 $J(\widehat c)$，则

$$0\le J(\widehat c)-J^\star\le J(\widehat c)-J^{\rm LP}.$$

证书只度量固定候选表上的求解误差，不能界定代理与任务损失的差距。减去每行完整成本的最小值、再除全局正尺度不会改变分配，因为每专家恰选一项；先把MSE减最小值再开平方则会改变目标，二者不同。

主实验约束 routed-weight 编码载荷，头信息另报；适配基线把header计入各自预算。相同名义2/2.5/3 bpw不表示完全相同最终字节、格式约束或运行内存。整模型实验另扩展共享专家/部分投影，并使用UD重要性矩阵及整模型byte ceiling，不能与默认routed-only范围混用。（§5、基线与整模型附录。）

## 5. 作者结果与未验证范围

主实验为Qwen3.6-35B-A3B、Qwen3.8-Flash-Next及DeepSeek-V4-Flash-0731，使用同一批MixedFlowQuant候选；512条×2048 token，来自Magpie、UltraChat、WritingPrompts，分六fold。WikiText-2评测在独立512-token窗口中计分位置256～510的255个next-token输出，比较原生KLD、top-token一致率与PPL。（§5.1。）

Qwen3.8-Flash-Next、名义2.5 routed bpw时，AlphaQ/NatScale的KLD为0.2487/0.1941，Top1为82.82%/84.86%，但PPL为4.7987/4.8344，AlphaQ更低。三模型九配置中NatScale的KLD与Top1均最好，PPL七项最好；这是对所适配分配规则的比较，GEMQ对照没有其完整GPTQ/渐进量化/router训练流程。下游LiveCodeBench点估计也由MODE更高，不能把原生输出保持概括为所有能力更好。

本次核对正文、反差/残差/缓存/取整附录及代表主表，回查PDF第3页公式；未重建全部热图/曲线或全部整模型后端。没有匹配作者代码与实际模型运行，因此不报告真实性能、显存、泛化保证或硬件收益。

## 来源身份

- Beyond Expert Rankings: Contrast Calibration for Mixed-Precision MoE Quantization，arXiv:2610.20353v1，`https://arxiv.org/abs/2610.20353v1`；§3–5、附录A–C及代表主表，教学预算例与单调性展开另行标明。
