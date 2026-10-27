---
title: ApexQuant：重新旋转残差，构造可截断的多级量化表示
type: method
tags:
  - ptq
  - rotation
  - codebook
  - low-bit
sources:
  - raw/papers/2026-10-20/apexquant
  - raw/repositories/2026-10-20/apexquant
updated: 2026-10-27
---

# ApexQuant：重新旋转残差，构造可截断的多级量化表示

ApexQuant 对权重作多级残差量化，每级使用新随机旋转，再用同一阶段码本编码当前残差。较早各级的码和尺度不再回改，因此一个高精度产物的前缀就是较低精度产物；混合精度请求还能复用共同的权重前缀。主要路线只读权重、不读校准激活，代价是没有利用输入敏感方向来优化输出误差。

本文依据 arXiv:2610.07904v1 的背景、理论、方法、代表实验及服务/内核附录，并核读作者 commit `42b6efd532c5c1cf4df730ffd969d1bfbe8016c5` 的逐级产物、旋转、标量/E8P codec、所选压缩线性层与分级 launcher。没有运行作者编码器、发布模型、GPU 或服务。论文 Haar 旋转定理、Hadamard 实现、作者实测和本文教学推导分别说明。

## 1. 每一级保存一个可独立解码的增量

对一个 $g$ 维权重组 $w$，令 $r_0=w$。第 $p$ 级取与当前残差独立的新正交变换 $R_p$，计算

$$s_p=\|r_p\|_2,\qquad u_p=R_pr_p/s_p,\qquad
c_p=s_pR_p^\top q(u_p),\qquad r_{p+1}=r_p-c_p.$$

$q$ 返回固定阶段码本的重构值，保存的是它的索引、组尺度 $s_p$ 及可复现旋转的配置。前 $P$ 级解码为 $\widehat w_P=\sum_{p=0}^{P-1}c_p$。零残差不适合直接除范数，实际需要数值保护。（理论 Eq. pass、方法节；固定 `vq/progressive_artifact.py`。）

普通[残差与加性量化](../theory/codebook-quantization-and-bit-budget.md)已经逐级编码剩余误差；这里特别要求每级重新随机化方向，避免先前量化留下的特殊残差形状持续喂给同一个不匹配码本。并未训练每级新码本或根据校准输入选择方向。

## 2. 为什么理论上能反复使用同一阶段

若 $R_p$ 从正交群的 Haar 均匀分布独立抽取，条件于任何非零 $r_p$，方向 $u_p$ 都在单位球面均匀分布，且与 $s_p$ 独立。因为当前残差只由旧旋转生成，新旋转仍独立，所以同一论证可逐级应用。球面单坐标均值为零、方差 $1/g$，但各坐标不独立。（Re-isotropization 命题、Spherical marginal 引理。）

定义一个阶段在单位球面上的平均平方误差为

$$\rho^2=\mathbb E_u\|u-q(u)\|_2^2.$$

正交性给出 $\|r_{p+1}\|^2=s_p^2\|u_p-q(u_p)\|^2$，利用方向与范数独立，得到

$$\mathbb E[\|r_{p+1}\|^2\mid r_p]=\rho^2\|r_p\|^2,\qquad
\frac{\sqrt{\mathbb E\|r_P\|^2}}{\|w\|}=\rho^P.$$

这是对随机旋转取期望的权重误差规律，不是每个组每次都同倍率下降，也不直接保证 KL、PPL 或任务分数。整理者例：若 $\rho^2=0.1$，两级后期望平方残差为原来的 0.01，相对 RMS 为 0.1，不能误写成相对 RMS 为 0.01。（Decay Law 命题。）

同一球面输入分布意味着某一类码本的最优解无需每级重新拟合；不等于未经额外证明的现成 E8P 或 trellis 构造一定是该类全局最优，也不比较不同类。Lloyd–Max 的数值求解同样应与任意初始化全局最优区分。

部署采用随机符号 Hadamard，而非 Haar。其有限轨道不能把任意方向变成连续球面均匀分布，论文明确该命题不对它原样成立。作者测得的接近程度是所测权重上的经验结果，不是任意输入的误差界。[旋转与球面分布](../theory/orthogonal-rotation-and-hadamard-quantization.md)解释这种区别。

## 3. 标量、E8P 与 trellis 如何成为一个阶段

阶段可以编码单个坐标、八维子块或较长序列，残差递推不依赖某一种码本。

| 阶段 | 量化对象与所存索引 | 论文在每元素 2 bit 时报告的 $\rho^2$ |
| --- | --- | ---: |
| 标量 Lloyd–Max | 球面边缘密度对应的四级码，每元素 2 bit | 0.1171 |
| E8P | 八维结构码字，每子块 16 bit | 0.0906 |
| Trellis | bitshift trellis 路径，Viterbi 编码；$L$ 决定状态数 $2^L$，表中 $L=14$ | 0.0720 |

这些是阶段误差或所列实验估计，不是模型任务误差；不同 trellis 宽度及早期产物还使用不同配置，不能跨表混用。（Three data-free stages、阶段主表、Kernel implementation 附录。）

以 $g=512$、E8P 为例，一个归一化组分成 64 个八维子块，各存一个 16-bit 索引，共 1024 bit，再共用该级这个组的 $s_p$。原始格坐标尺度还需匹配球面子块幅值。固定 `E8PCodec` 用已知球面分布的合成样本，为给定 $g$ 搜索一个 codec 级全局尺度 $a_g$：对码本格点 $\ell$，编码选择最近的 $a_g\ell$，解码也返回 $a_g\ell$。它不是每子块额外学习并保存的模型 scale，更不能省掉而直接将单位球面坐标和原始格点比较。（`vq/e8p_codec.py` 构造、encode/decode。）

固定标量 codec 按真实位宽紧凑打包：两位索引每字节四个；E8P 用 16-bit 索引表达八维值。只看一个未打包的整数张量 dtype，不能判断最终每权重位宽。

## 4. 前缀保持的是什么，尺度又怎样计费

编码第 $p$ 级只依赖当前残差和已确定配置，不读取最终总级数，也不重写旧级。因此在 codec、seed、组宽、分块和数值路径一致时，$P$ 级产物前 $P'$ 级与独立运行到 $P'$ 的产物相同。它不是一个更宽单级量化器的最优结果，也不保证低精度前缀已经达到可用质量。（Elastic inference。）

代码每级使用 `seed+p`，各输出行和输入组复用该级相同组宽的旋转；独立随机种子的工程实现不等同数学上的 Haar 独立性。先将范数夹到最小值，再舍入 FP16，并用这份**舍入后的尺度**归一化、解码和更新残差，使后级针对实际解码留下的误差。由于尺度不再是精确范数，归一化向量也不再严格在单位球面，不能把理论等式逐 bit 套给实现；FP16 溢出/下溢仍需另判。

令 $b$ 为一个阶段平均每元素的索引位数。每级每组另存一个 FP16 尺度，整组无 padding 时，索引与尺度预算为

$$b_{\rm stored}=P(b+16/g).$$

$b=2,g=512$ 时，一、二、三级分别为 2.03125、4.0625、6.09375 bit/weight。与 [StagQ](stagq.md) 多精度前缀不同，这里新增一级也新增一套组尺度，不能套用所有位平面共用元数据的预算。

若真实输入宽度 $K$ 不能整除 $g$，补到 $K_{\rm pad}=g\lceil K/g\rceil$，每个真实权重需计 $P(b+16/g)K_{\rm pad}/K$。例如 $K=768,g=512,P=2,b=2$ 时约 5.4167 bit/weight。格式配置、码本、未量化层和运行缓冲另计；原生层可能把驻留 scale 扩成 FP32，也要与文件 FP16 预算区分。（`stored_bits_per_weight`、压缩线性层构造。）

`row_block` 改变矩阵乘的形状，可能通过浮点近似平局改变后级码字。因此固定条件下的前缀一致，不表示改变编码分块、backend 或独立重跑随机状态仍逐字节相同。代码注释中的既有测量不作本项目复现结论。

附加低秩旁路后，还要区分主体编码与完整层。所有精度共享同一旁路时，主体旧码仍可截取，但旁路不保证对每个精度都最优；若每级使用独立旁路，切换时还须选择对应因子，不能仅靠截码切换整个层。具体误差与计费由[主体前缀和低秩补偿的组合分析](../research/low-bit-representation-design.md)展开，不将这个教学组合计为作者已经实现的能力。

## 5. 不先还原完整权重怎样计算输出

对一个组和一级增量，代数恒等式为

$$x^\top c_p=s_p(R_px)^\top q(u_p).$$

因此先旋转输入片段，再从索引恢复当前码字参与点积，就能计算这一项，无需先重构整层稠密权重。固定代码在同一级、同组宽复用旋转，旋转后的输入可跨输出通道复用；但每级旋转不同，仍要做相应的旋转、解码与乘加。这是保持原算子的重写，不是免费的额外精度。

混合 tiers $(3,3,2,2)$ 指四个请求行各使用同一权重产物的三、三、二、二级前缀，即 $\widehat y_i=x_i\widehat W_{P_i}^\top$。按精度降序排列后，前两级处理四行，第三级只处理前两行。共享的是共同级的权重表示与读取，整个 batch 所需的权重集合只含这三级；计算仍取决于各级消费的行数，实际 split-K/tiling 也不保证物理 DRAM 每个字节恰好读取一次。行排序与输出还原是调用者职责。（Nested decoding in service；`gemlite_splitk_nonuniform_tiered`。）

论文服务附录一处用“single launch”描述融合分级计算，同节又描述每级 launch；所核 Python tiered launcher 实际逐级 `_launch_plane`。因此本文按实际路径区分，不把压缩融合统称一个 GPU launch。

固定 `ProgressiveTrellisLinear.forward` 在单行走压缩 GEMV，在支持的中等行数/组宽走压缩 GEMM，其他情况调用单层 `dequantize` 后 `F.linear`。主精度评测也有先重构再做稠密乘法的路径。因此“从不解压到 16 bit 权重”只能用于已选压缩路径，不能概括所有实现；临时单层重构与整个模型长期驻留稠密权重是不同的存储范围。本轮核分派与格式输入，未核所有 Triton 设备体、计时或真实模型数值。

## 6. 实验支持与主要代价

主表在 WikiText2 raw、序列长 2048，对原模型与量化模型分布计算每 token KL。四位类中标量为一个四位阶段，E8P/trellis 为两个两位阶段，后者才保留两位前缀；不能仅因都叫四位就忽略这个区别。Mistral-7B 的 trellis 两级、4.06 bit/weight KL 为 0.019，一级、2.03 bit/weight 为 1.903，低级前缀仍可能损失很大。（Experiments 主表。）

Limitations 与弹性比较附录报告 LLaMA2-7B：四位 ApexQuant trellis PPL 5.61、校准 QTIP 5.17；两位对应 71.80 与 5.86。校准方法利用输入曲率避开昂贵误差方向，无数据的权重几何规律不能代替这种信息。更多级降低期望权重误差，不自动消除整网误差传播。

服务附录的 13.95 对 21.76 毫秒，比较混合前缀与独立产物，经 CUDA Graph 捕获、max autotune，tiers 为 $(3,3,2,2)$。测量对象是随机权重的五种 Mistral 线性形状，再乘 32-block 深度；不含 Attention、KV cache、Norm、RoPE、embedding 或采样，不能称完整生成/生产服务延迟。当前未确认该服务数值所用具体设备，不将另一个 RTX 4090 编码基准的硬件套用到此处。prefill 的每级乘加在关键路径上，作者未测这套服务比较的 prefill。

多级还要支付相对理想码率的额外预算：忽略元数据、以 Gaussian rate–distortion 函数为参照时，为取得同一失真，每级比理想码多花 $\Delta_1=b+\tfrac12\log_2\rho^2$ bit/weight，$P$ 级累计 $P\Delta_1$，这不是新增平方误差的单位。可截断表示的价值是共享多个精度的产物与执行前缀，不意味着同一总预算优于任意单级宽码本。（The price of elasticity 命题。）

来源：*ApexQuant: Data-Free Elastic Quantization by Residual Re-Isotropization*，arXiv:2610.07904v1，Background、Theory、Method、Experiments、Limitations、Nested decoding in service 和 Kernel implementation 附录；`https://arxiv.org/abs/2610.07904v1`。源码 `afristrup/ApexQuant` commit `42b6efd532c5c1cf4df730ffd969d1bfbe8016c5`，实际核读范围如上。
