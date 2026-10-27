---
title: MPQ：保留候选不确定性，再对硬码字作局部修复
type: method
tags:
  - ptq
  - weight-quantization
  - reconstruction
  - second-order
sources:
  - raw/papers/2026-10-26/mpq
  - raw/repositories/2026-10-26/mpq
updated: 2026-10-27
---

# MPQ：保留候选不确定性，再对硬码字作局部修复

MPQ（Message-Passing Quantization）是在固定量化码本内选择权重的离线求解器。它先让每个块暂时保留多个候选的概率，用离散码本模块和线性重构模块交换信息；然后逐块选出硬码字，再用块坐标下降修复。目标是改善跨块耦合下的选码起点，部署时仍只保存离散码字及原格式所需元数据，不运行消息传递。

本文依据 arXiv:2610.32127v1 的问题、方法、理论条件、实现附录和代表评测，并定向核读作者 commit `f18c817b2e1f03d2068454763a7188dfccd2b6b2` 的求解器、秩空间线性模块和局部修复路径。未运行作者程序或核完整导出、推理后端。

## 1. 为什么不能只给每块选最近码字

设校准输入 $X\in\mathbb R^{m\times n}$，一个输出行的原权重转置为 $w\in\mathbb R^n$。将输入维划成 $B$ 个不重叠的 $d$ 维块，每块约束到有限码本 $\mathcal C_b$，求

$$\min_{x\in\prod_b\mathcal C_b}E(x),\qquad E(x)=\frac12\|Xw-Xx\|_2^2.$$

这是[层输出重构](../theory/layer-reconstruction-second-order-compensation.md)的单行目标。$H=X^\top X$ 的非对角项使一个块的误差改变其他块的最佳选择；总候选数为 $\prod_b|\mathcal C_b|$，不能一般地逐块独立求最近点。（§3。）

一个整理者例子：$X=[1,1]$、$w=(0.49,0.49)^\top$，每坐标码本为 $\{0,1\}$。逐权重最近舍入选 $(0,0)$，输出差为 0.98，目标为 0.4802；$(1,0)$ 或 $(0,1)$ 的输出差只有 $-0.02$，目标为 0.0002。这里一个权重的偏差可以补另一个。例子说明耦合与修复价值，不是 MPQ 一定找到全局解的证明。

## 2. 有限温度分布保留什么信息

论文构造求解用 Gibbs 分布

$$p_\beta(x)\propto e^{-\beta E(x)}\prod_b\rho_b(x_b),\qquad
\rho_b(c)\propto\exp\!\left[-\frac{\|c-w_b\|_2^2}{2\tau^2\sigma_b^2}\right].$$

$\beta>0$ 是逆温度，$\sigma_b$ 是固定块尺度，$\tau$ 控制向原始权重锚定的宽度。有限温度保留近似等好的候选；锚定抑制过早远离原权重。在有限 $\beta$ 下，精确 MAP 等价于最小化 $E(x)+\beta^{-1}R(x)$，其中 $R(x)=\sum_b\|x_b-w_b\|^2/(2\tau^2\sigma_b^2)$，所以它确实改变这一阶段的搜索目标，不能只称无影响的数值技巧。（§3、附录 Extrinsic-message updates。）

有限码本上先验处处为正时，形式上的 $\beta\to\infty$ 会使分布集中到原 $E$ 的最小值集合；但实际算法是有限步近似推断，并不精确枚举联合后验或必须达到无限逆温度。最后坐标下降只优化 $E$，不再包含锚定项。

## 3. 两个模块怎样交换信息

VAMP（Vector Approximate Message Passing）用可计算的局部概率与 Gaussian 消息近似联合推断。收到中心 $r_{1,b}\in\mathbb R^d$ 和精度 $\gamma_1>0$ 后，离散模块计算

$$q_b(c)\propto\rho_b(c)\exp\!\left[-\frac{\gamma_1}{2}\|c-r_{1,b}\|_2^2\right],\quad
\widehat x_{1,b}=\sum_c c\,q_b(c),$$

并计算协方差 $\Sigma_{1,b}$。均值可能不在码本中，暂时表达候选之间的不确定性；$q_b$ 是这个近似模块的后验，不是已求得精确联合 Gibbs 分布的真实边缘。（§4.1、附录 Exact denoiser sensitivity。）

线性模块收到另一组中心和精度 $r_2,\gamma_2$，求连续 Gaussian 子问题

$$\widehat x_2=(\beta H+\gamma_2I)^{-1}(\beta X^\top Xw+\gamma_2r_2).$$

第一项照顾输出重构，第二项保留来自码本模块的意见；它将各块放回同一个耦合线性问题。两个模块重复交换后，码本选择可受到其他块的影响。

传出的不是原封不动的后验均值。设某模块收到 $r,\gamma$，输出 $\widehat x$、平均导数 $\alpha$。离散模块有 Jacobian 恒等式 $\partial\widehat x/\partial r=\gamma\Sigma$，因此 $\alpha=\gamma\overline v$，其中 $\overline v=\sum_b\operatorname{tr}\Sigma_b/n$ 是每坐标平均后验方差。线性模块也满足同样关系，其协方差为 $(\beta H+\gamma I)^{-1}$。

将后验用各向同性 Gaussian 的平均方差匹配，精度为 $\eta=1/\overline v=\gamma/\alpha$。Gaussian 自然参数相减，得到去除输入贡献后的消息

$$\gamma_{\rm out}=\eta-\gamma,\qquad
r_{\rm out}=\frac{\eta\widehat x-\gamma r}{\gamma_{\rm out}}.$$

这解释了为什么先算 $\alpha$，以及“减去收到的信息”的含义。模块内部的矩与导数可以精确计算，不等于整个联合后验精确。实际还需阻尼、精度范围和有效性保护；不能假定任意输入下外传精度都自动为正。（附录 Extrinsic-message updates、Exact linear-module sensitivity；固定代码 `solver.py` 与 `utils` 调用。）

$\beta$ 通过线性模块的残差和后验 trace 作经验 Bayes/EM 更新，配阻尼和限幅，而不是简单设定每轮无限升温或降温。论文给出均方误差式初始化；代码另有初始化配置与输出残差估计分支，本文不将这些路径宣称逐参数等同。

## 4. 秩空间计算与最终硬化

取紧 SVD $X=U S V^\top$，保留全部 $r=\operatorname{rank}(X)$ 个非零奇异方向。令 $T=SV^\top\in\mathbb R^{r\times n}$、$\widetilde y=U^\top Xw$，则

$$\|Xw-Xx\|^2=\|\widetilde y-Tx\|^2.$$

这里目标 $Xw$ 已在 $X$ 的列空间，未留下非零正交分量。这是坐标压缩，不是任意丢弃小奇异值的近似。若 $r=n$，不存在秩降低；线性模块仍可利用谱分解计算。若 $r<n$，线性模块保留输入消息的零空间分量，离散先验仍会约束这些方向。（§4.1；固定 `linear.py:linear_mmse_exact`。）

软迭代结束后，逐块取 $x_b=\arg\max_c q_b(c)$，形成合法码字。各边缘众数的组合不一定是联合 MAP，也不保证硬化后比贪心起点更好。令 $T_b$ 为 $T$ 中对应第 $b$ 个权重块的列，随后维护 $u=\widetilde y-Tx$，逐块执行

$$x_b^{\rm new}=\arg\min_{c\in\mathcal C_b}\frac12\|u-T_b(c-x_b)\|^2,\qquad
u\leftarrow u-T_b(x_b^{\rm new}-x_b).$$

全码本搜索对当前块是精确的，但其他块固定，因此只能作局部修复。理想精确算术下包含原码字的搜索不会增加 $E$，不意味着任务 PPL 必然单调下降；多块同时变化才有利的配置也可能被错过。先验已不进入这个目标。（§4.2、Algorithm 1。）

固定代码有 `block_cd` 与 `topk_block_cd` 两种候选范围。`E8P12Provider` 的 Gram 模式在码本全表上作度量选点，`E8P12TopKProvider` 只在保留子集内选；另有对角度量和稳定化 Cholesky。不能把全部代码分支都称为原始目标的全码本精确搜索，浮点接受检查也与理论理想步分别说明。本文核读到候选生成、原始局部二次误差接受和残差更新，未执行这些路径。（`solver.py`、`polish/block_cd.py`、`solvers/vamp_topk_polish.py`。）

全表枚举也要核对所用度量。`stabilize_cholesky` 先尝试原始局部 Gram，失败后才加对角扰动。若分解和候选距离均使用同一稳定化度量 $\widetilde G_b=G_b+\lambda I$，其中 $G_b=T_b^\top T_b$、$\lambda>0$，选点中心为 $x_b+\widetilde G_b^{-1}T_b^\top u$，则其候选排序等价于最小化原块目标加 $\lambda\|c-x_b\|^2/2$。这可能改变最佳候选；随后用原始 $G_b$ 检查该候选是否可接受，并不等于重新找到了原目标的最优码字。默认 `accept_tol=0` 按算得的误差拒绝非下降步；若设置正容差，还须另看允许的相对增长。此处是对固定 `linear.py:stabilize_cholesky` 与 `block_cd.py` 的教学展开，不宣称已测得任务质量影响。

## 5. 理论和实验支持到哪里

论文的集中界使用理想化模型：右正交不变（ROI）的测量矩阵、均匀抽取的真码字、独立 Gaussian 观测噪声，并假设阻尼 VAMP 已到局部稳定的 state-evolution 固定点。在无锚定极限下，每块等效为精度 $\gamma_1^\star$ 的白噪声通道，误选概率由

$$\sum_{j\ne j^\star}\exp\!\left[-\gamma_1^\star\|c^{(j)}-c^{(j^\star)}\|^2/8\right]$$

上界控制。它解释精度提高与码字间距的关系；密集码本可能使界很松。真实激活、有限锚定和有限迭代不满足全部假设，不能以该界证明真实 PTQ 全局收敛或更低 PPL。AWQ 对线性模块谱代理的影响也可能有正有负，论文给出路径导数与实测诊断，而非任意缩放都改善的结论。（§5、理论附录。）

主实验使用 128 条长度 2048 的 C4 校准序列，激活保持 16 bit。3/4 bit 标量配置为组大小 128、AWQ 后接 RHT；2 bit 配置采用 8 维、$2^{16}$ 个码字的 E8P12，索引平均每权重 2 bit，额外元数据另计。默认 16 轮 VAMP 加三遍 CD，贪心基线另加相同三遍 CD，以区分初始化与修复收益。（§6.1。）

Llama-3 8B 主表的 WikiText2/C4 PPL：3 bit MPQ 为 7.81/10.88，GPTQ+CD 为 8.43/11.63；2 bit MPQ 为 11.63/14.77，LDLQ+CD 为 12.76/15.96。两位配置中 VAMP 硬化本身可能很差，CD 是完整方法的重要部分，不能只报软阶段优势。这里采用 TeX 实际启用的主表，未使用同文件中保留的注释旧表。（§6.2、Solver scalability。）

作者在 RTX 5090 测的是求解器时间，排除预处理、导出和评测；没有由此得到推理加速。论文称最终可用 GPTQ 或 QuIP# 对应格式和内核，但本文未沿打包、加载和设备消费全链核查，不能由求解器返回索引推定任意后端兼容。

来源：*MPQ: A Message-Passing View of Post-Training Quantization*，arXiv:2610.32127v1，§3–6、实现与理论附录；`https://arxiv.org/abs/2610.32127v1`。源码 `poseidonchan/MPQ`，commit `f18c817b2e1f03d2068454763a7188dfccd2b6b2`，实际核读范围如上。
