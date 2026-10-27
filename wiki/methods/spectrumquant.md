---
title: SpectrumQuant：先对齐主轴，再均衡量化坐标的方差
type: method
tags:
  - ptq
  - rotation
  - activation-quantization
sources:
  - raw/papers/2026-10-20/spectrumquant
updated: 2026-10-27
---

# SpectrumQuant：先对齐主轴，再均衡量化坐标的方差

SpectrumQuant 根据校准激活的协方差选择正交坐标系，减少一组坐标共享量化范围时由最大坐标方差决定的网格浪费。它先用协方差特征基对齐主轴，再用 Hadamard 型矩阵把各主方向的能量均匀混合；整个构造不需要梯度训练。旋转可离线融合的位置沿用已有 Transformer 旋转框架，非线性之后等位置仍有在线变换。

本文依据 arXiv:2610.20303v1 的动机、方法、实验设置、代表主表和协方差估计附录。其精确保证是经验协方差的坐标方差均衡；量化噪声最优还依赖共享范围和高分辨率近似，不是实际四比特输出或整网质量最优。本地未取得配套作者实现，未运行模型。

## 1. 为什么改变坐标会影响量化

按行保存 token，令输入 $X\in\mathbb R^{n\times d}$、权重 $W\in\mathbb R^{d\times m}$。正交 $Q\in\mathbb R^{d\times d}$ 满足

$$Y=XW=(XQ)(Q^\top W).$$

这保持未量化线性层的结果，但改变激活和权重在坐标轴上的分布。共享 scale 的均匀量化器必须用同一间距分辨组内所有数值；少数大坐标撑大范围时，小坐标会被粗糙舍入。改变坐标可以改善这个问题，但两侧量化难度可能一起变化。相关等价变换与权重离群反例见[旋转基础](../theory/orthogonal-rotation-and-hadamard-quantization.md)。（§3、§5。）

方法接收校准激活和待量化模型，输出旋转及融合后再量化的模型。它不新增一套整数码本，也不要求推理时逐 token 重新估计协方差。

## 2. 对齐之后为什么还要混合

理论令激活已中心化，记

$$\Sigma=\frac1nX^\top X=U\Lambda U^\top,\qquad \Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_d).$$

一般非零均值数据的协方差应由 $X_c=X-\mathbf1\mu^\top$ 估计，不能直接把原始 $X^\top X/n$ 称为居中协方差。论文附录用 Welford 更新均值和中心化统计。估计中减均值是为了选 $U$，不表示将部署激活改成 $X_c$；实际等价变换仍作用于原始输入。非零均值对实际范围的影响不由方差目标控制。（§4.1、附录 Welford Algorithm。）

先乘 $U$ 得到对角协方差 $\Lambda$：各主方向已与坐标轴对齐，但高能量仍集中在大特征值坐标。再取归一化 Hadamard $H$，其每个元素的平方均为 $1/d$，构造

$$Q=UH,\qquad \Sigma_{\rm rot}=Q^\top\Sigma Q=H^\top\Lambda H.$$

第 $i$ 个坐标方差为

$$\left(\Sigma_{\rm rot}\right)_{ii}=\sum_k\lambda_k H_{ki}^2=\frac{\operatorname{tr}\Sigma}{d}.$$

$\Sigma_{\rm rot}$ 属于旋转激活 $XQ$，不是线性层输出 $Y=XW$。所有坐标分到相同的总方差份额。特征值仍是原来的 $\lambda_k$，非对角相关也可以保留；这不是白化或将椭球变成球。已有[椭球与共享范围推导](../theory/orthogonal-rotation-and-hadamard-quantization.md)说明同一构造的几何含义，本页补其论文目标与部署位置。（§4.2。）

一个整理者二维例子说明为什么不直接使用固定 $H$。取

$$\Sigma=\begin{bmatrix}5&4\\4&5\end{bmatrix},\qquad H=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.$$

原坐标已经各有方差 5，直接变换得到 $H^\top\Sigma H=\operatorname{diag}(9,1)$，最大坐标方差反而增到 9。该例特征基可取 $U=H$，于是 $UH=I$，结果保留两个方差 5。固定 Hadamard 的效果取决于数据原来的主轴；先对齐再混合才有这里的均衡保证。

## 3. “协方差最大化”优化的对象

论文所谓 covariance maximization 是最大化变换后协方差的非对角元素平方和。正交变换保持其 Frobenius 范数和 trace，因此这等价于最小化对角方差的平方和。设 $v_i=(Q^\top\Sigma Q)_{ii}$，则

$$\sum_i v_i^2\ge\frac{(\sum_i v_i)^2}{d}=\frac{(\operatorname{tr}\Sigma)^2}{d}.$$

等号当且仅当所有 $v_i$ 相等。$Q=UH$ 给出达到下界的构造，而不是唯一解。（§4.1–4.2。）

把 $H$ 换成正交 $V$ 时，只需对当前谱满足 $\sum_k\lambda_kV_{ki}^2=\operatorname{tr}\Sigma/d$。若要求同一个 $V$ 对**所有**谱都成立，才得到每个 $V_{ki}^2=1/d$ 的必要充分条件。不能把这个更强的通用条件当成某个固定谱全部解的描述；例如 $\Sigma=\lambda I$ 时任意正交矩阵都保持等方差。

Hadamard 型蝶形矩阵 $B$ 是其中可快速执行的子集：在合适的分级配对中采用 $\pi/4$ 等角度，使最终每个元素幅值为 $1/\sqrt d$，此时也可构造 $Q=UB$。任意角度、任意配对的 butterfly 不能仅凭名称取得保证，实际仍须满足最终矩阵条件。维度不支持所需 Hadamard 时，还要说明混合基数等构造条件。（§4.2，Proposition 4.2、solution-space 图。）

## 4. 从方差目标到量化噪声需要哪些条件

论文设同组各坐标共用范围 $[-A,A]$，且

$$A=c\sqrt{\max_i v_i},\qquad \Delta=\frac{2A}{2^b},$$

其中 $c$ 与旋转和坐标无关。再采用高分辨率、忽略过载的噪声近似 $\sigma_q^2=\Delta^2/12$，得到

$$D_{\rm proxy}(Q)=d\frac{c^2}{3}2^{-2b}\max_i v_i.$$

正交变换保持 $\sum_i v_i=\operatorname{tr}\Sigma$，故最大方差至少为平均方差；均衡构造使这个代理达到下界。这与上一节的平方和目标共享相同最优均衡条件。（§4.3。）

这段推理不能覆盖所有实际设置：逐 token 非对称范围取决于同一 token 的最大最小值，不等于跨 token 的最大坐标方差；重尾、非零均值、裁剪误差、低位宽网格相位和分组边界也可能改变结果。论文用 $c=3$ 举覆盖率例子时还依赖分布，不能对任意激活作统一概率保证。中心化协方差可奇异，正交均衡本身不要求求逆，但这不消除范围模型的限制。

它也没有同时优化权重量化。令 $A_{\rm rot}=XQ$、$W_{\rm rot}=Q^\top W$，量化误差为 $E_A=\widehat A_{\rm rot}-A_{\rm rot}$、$E_W=\widehat W_{\rm rot}-W_{\rm rot}$，则精确输出差为

$$\widehat A_{\rm rot}\widehat W_{\rm rot}-A_{\rm rot}W_{\rm rot}=E_AW_{\rm rot}+A_{\rm rot}E_W+E_AE_W.$$

方差噪声模型只为激活侧提供动机，未控制权重误差和交叉项。论文在变换后另用 GPTQ 处理权重，不能据此宣称三项总和最优。它与[PrismQuant](prismquant.md)的区别也在目标：前者均衡坐标方差，后者将主要能量送入仿射量化可承载的组常数方向；不同量化器几何不能仅凭“谱对齐”互换。

## 5. 模型中哪些变换离线，哪些仍在线

论文沿用四类旋转位置，权重方向按本页行 token 约定理解。（§5，rotational-invariance 图与 Implementation Details。）

| 位置 | 作用与选取 | 执行关系 |
| --- | --- | --- |
| $R_1$ | 残差流的全局坐标；跨层汇聚激活后一次求 $U$，再接混合矩阵 | 与 embedding、各层输入/输出投影和 head 成对融合；各残差分支保持共同坐标 |
| $R_2$ | Value 到输出投影之间的可融合旋转，使用校准后的 $UH$ 或 $UB$ | 由对应 Value/输出权重成对吸收 |
| $R_3$ | RoPE 之后 Query/Key 使用相同正交变换，保持点积 | 主实验仍用在线随机 Hadamard，不能任意移到 RoPE 之前 |
| $R_4$ | FFN 非线性之后、down projection 之前 | 主实验仍在线 Hadamard，逆变换由 down 权重吸收 |

RMSNorm 的标量范数归一化与正交变换可交换，但逐通道增益必须先融合到相邻权重；一般非线性不能任意交换。$R_1$ 用汇总协方差求得，所以均衡保证只针对汇总统计，各层若主轴不同，不会同时自动等方差。采用共享坐标是为了与残差连接及跨层融合配合，单层收益仍是经验问题。

因此，离线闭式旋转主要减少校准优化成本，不能说整个推理图没有在线变换。作者在 MacBook Air M4 上报告 Llama-3 8B 的吞吐接近无变换基线，但当前未核其执行实现，不能据此证明所有变换都被融合或在任意后端零开销。

## 6. 证据与尚未覆盖范围

主实验用 128 条长度 2048 的 WikiText2 校准样本，权重用 GPTQ，激活逐 token 非对称量化，报告 W4A4KV4。主结果表（TeX 标签 `main-results-table`）对 Llama-2 7B/13B/70B、Llama-3 8B、Mistral 7B 给出三个语料的平均 PPL 和八项零样本任务平均准确率，使用五个 seed。以 Llama-3 8B 为例，$UH$ 的平均 PPL 为 $10.99\pm0.12$、平均准确率 $62.57\pm0.50$，QuaRot 对应 $12.10\pm0.13$、$59.70\pm0.61$；这些 PPL 不是单独 WikiText2 的值。DartQuant 在部分模型或指标仍更好，不能写成全面领先。（Main Results 主表。）

校准成本表的 70B 条目为 SpectrumQuant 2.25 GPU-hour、22.42 GiB，SpinQuant 46.40 GPU-hour、218.72 GiB。正文另称预存激活后单 A6000 需 43 分钟，CPU 51 分钟，但没有交代 43 分钟与 2.25 GPU-hour 如何对应，计时口径尚未厘清。表内 $46.40/2.25\approx20.6$ 与作者约 21 倍的说法相近；不能改用 43 分钟重算这个比值，也不能自行认定表格统计了哪些额外阶段。本文未核复现实验或完整计时实现。

尚未核读作者实现、全部附录逐项结果和真实部署路径；上述数字是作者报告。当前可确认的是闭式协方差构造、条件化噪声解释与论文模型接入方案，不能由此推定未见分布、每层量化或端到端设备性能。

来源：*SpectrumQuant: Spectrum Alignment for LLM Quantization*，arXiv:2610.20303v1，§3–5、solution-space 图、主结果与校准成本表、附录 Welford Algorithm；固定地址 `https://arxiv.org/abs/2610.20303v1`。
