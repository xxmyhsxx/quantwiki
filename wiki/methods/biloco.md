---
title: BiLoCo：用二值秩分量分担 NVFP4 的表示与执行负担
type: method
tags:
  - ptq
  - low-rank
  - low-bit
  - kernels
sources:
  - raw/papers/2026-10-26/biloco
  - raw/repositories/2026-10-26/biloco
updated: 2026-10-27
---

# BiLoCo：用二值秩分量分担 NVFP4 的表示与执行负担

BiLoCo 将一部分权重表示为许多带尺度的二值秩一项，其余权重用 NVFP4。二值因子只存正负号，使相同存储预算能够购买更多分量；在所测小 batch 形状下，融合内核还把符号计算安排到 FP4 GEMM 空闲的资源上，限制额外延迟。更多分量不保证更多独立方向或更高模型质量，单次 kernel 启动也不保证补偿免费。

依据 arXiv:2610.32243v1 的方法、理论及证明、内核设计、代表结果与限制，并核读作者 commit `88e8b5850e935e8a4ed07f2345d3a7c4ccb0b5ff` 的 `peel.py`、模拟层、符号打包、原生 launcher 及所选同步/分派局部。CUTLASS 子模块固定为 `8debf77437753beca676eb3c6bf97b56a5f9fd68`；未编译或运行设备代码，未核全部 CUTLASS/模式内部。

## 1. 同样字节可以买多少秩分量

对 $W\in\mathbb R^{m\times n}$，BF16 秩 $k$ 两侧因子需要 $16k(m+n)$ bit。BiLoCo 使用

$$C=\sum_{i=1}^r\alpha_i u_iv_i^\top,\quad u_i\in\{\pm1\}^m,\ v_i\in\{\pm1\}^n,$$

每项另存一个 BF16 系数 $\alpha_i$，需要 $r(m+n+16)$ bit。等预算时 $r=16k(m+n)/(m+n+16)$，大矩阵约为 $16k$，不是严格相等，也不保证符号项线性独立。这里的 $r$ 是分量数/秩上界。（§3.1–3.2。）

主残差按每 16 个值存 E2M1 四比特码、配一个 FP8 组尺度，理想约为 4.5 bit/weight，另有张量元数据和对齐。两路权重的平均位宽估算为

$$b_{\rm total}\approx4.5+\frac{r(m+n+16)}{mn}.$$

例如 $m=n=5120,r=128$ 时，旁路增加约 0.0501 bit/weight；这不是整个模型含缓存的显存比例。存储便宜只能说明可以尝试更多方向，是否比少数 BF16 分量有用，仍取决于谱、符号表达能力和量化后误差。论文的 $\gamma=\|C\|_F/\|W\|_F$ 是范数比代理，不应称为平方能量比例或任务质量指标。

## 2. 先拆权重，再量化剩余部分

不同于 [EoRA](eora.md) 固定已压缩主体后拟合残差，BiLoCo 先从原权重拆出 $C$，令 $R=W-C$，再量化 $R$。主实验先作 SmoothQuant 平滑：对行输入 $X$、输出存储方向权重 $W$，用正对角 $S$ 形成 $X_s=XS^{-1},W_s=WS$，于是 $X_sW_s^\top=XW^\top$。以下 $W,X$ 简写为平滑后的对象，不能把平滑输入与未变换权重混用。（§3.2、§4 Setup；固定 `layer.py`。）

贪心剥离从 $R_0=W$ 开始，每项随机初始化符号 $v$，交替

$$u\leftarrow\operatorname{sign}(Rv),\qquad v\leftarrow\operatorname{sign}(R^\top u).$$

零值按固定规则选正号。给定符号后，展开平方误差可得

$$\alpha=\frac{u^\top Rv}{mn},\qquad R\leftarrow R-\alpha uv^\top,\qquad
\|R_{\rm old}\|_F^2-\|R_{\rm new}\|_F^2=\frac{(u^\top R_{\rm old}v)^2}{mn}.$$

每次单边符号更新最大化当前双线性量，系数对固定符号是精确最优。默认只交替五轮，不保证已经到稳定点、得到全局最优符号，或达到某个统一近似比。（Algorithm 1、理论节及证明附录；`peel.py:binary_peel`。）

全部符号选完后，联合重拟合所有系数。令

$$A_{ij}=(u_i^\top u_j)(v_i^\top v_j),\qquad b_i=u_i^\top Wv_i.$$

无正则时解 $A\alpha=b$，是固定全部符号的最小二乘解；符号本身不重选。代码加入 $\epsilon=10^{-6}\max_i|A_{ii}|$，实际解 $(A+\epsilon I)\alpha=b$，对应 ridge 正则，不能把无正则下“原残差不增”无条件套到这个实现。重拟合后**重新计算** $R=W-\sum_i\alpha_i u_iv_i^\top$，最后才量化这份新残差，不能继续使用贪心旧残差。（§3.2、`peel.py:refit_alphas/decompose`。）

上述目标是权重 Frobenius 代理，没有使用 EoRA 的输入 Gram，也没有直接最小化 NVFP4 量化后的误差。较小残差范数有望降低量化范围，但不保证每组峰值或尺度更小：例如向量 $(1.1,0)$ 的范数比 $(1,1)$ 小，最大绝对值却更大。残差分布、组尺度搜索与最终质量须另看证据。条件 cut-norm 衰减还要求每步符号搜索达到未保证的 oracle 近似比，不能当作五轮算法的实际保证。

## 3. 旁路保护了哪部分量化误差

令参考输出 $Y=XW^\top$，理想两路计算为

$$\widehat Y=\widehat X\widehat R^\top+X\widehat C^\top,\qquad
\widehat C=\sum_i\widehat\alpha_i u_iv_i^\top,$$

其中 $\widehat X=Q_A(X)$、$\widehat R=Q_W(R)$ 是 NVFP4 解码值，旁路使用平滑后但未经 A4 量化的 BF16 输入。符号乘法可化为加减，$\alpha$ 缩放仍有乘法，归约、打包载入和等待也仍有成本。

令 $E_R=R-\widehat R$、$E_C=C-\widehat C$、$E_X=X-\widehat X$，且离线 $W=C+R$，精确展开为

$$Y-\widehat Y=X(E_R+E_C)^\top+E_X\widehat R^\top.$$

若旁路表示精确，$E_C=0$，抽出的 $C$ 同时避开主路的 W4 与 A4 舍入；A4 误差乘的是最终量化残差 $\widehat R$，不是完整 $W$。但系数舍入、旁路累加、BF16 输出等实际误差还在，原始输入转 BF16 也没有被这个相对 BF16 参考的式子消除。两路误差共同作用，不由贪心权重代理自动控制。与 [H-SVDQuant 的两路误差](h-svdquant.md)对照时，还要保留其不同模型、低秩约束及选码目标。

固定 `BiLoCoLinear` 是精度评测的模拟量化路径：存稠密 BF16 `V_scaled/U_T`，用普通矩阵乘执行旁路。它不能证明一比特物理载荷；真正的符号打包与原生融合入口在 `kernel.py` 的另一条路径。本文未将两者自动合并成已验证的模型端到端部署链。

## 4. 一个 kernel 如何配合两路工作

论文内核建立在 CUTLASS SM100 族块尺度 FP4 GEMM 上，所测设备是 B300（SM103，148 SM）。本节以 $M$ 表示 token 行数，$K=n$ 为输入宽度，$N=m$ 为输出宽度。主路 tile 为 $128\times64$，所选 $M\le128$ 的输入行补到 128，只形成一个 token tile；输出宽度为 $N$ 时约需 $\lceil N/64\rceil$ 个主 CTA（线程块）。在重叠调度中，侧 CTA 占用剩余资源算 $z_i=\alpha_i(Xv_i)$；主路 epilogue 将符号 $u_i$ 展开为输出修正，加到 FP32 累加器后写 BF16。（Kernel Design。）

主 CTA 不能仅凭本 CTA 的 barrier 判断其他 CTA 已完成。所核实现有不同协议：Mode 2 发布后以 GPU release 到达计数、主 CTA acquire 轮询当前 epoch 的目标计数；Mode 4 轮询带当前 epoch 标签的值；Mode 5 先算修正再进入主 GEMM。标签/计数区分本次结果和旧缓冲，不能把所有模式描述为同一 tagged-load 协议。（`biloco_gemm.cu` 的 `z_unit`、`wait_and_stage_z`、`poll_z_tagged` 与 launcher 局部。）

这类跨 CTA 等待需要被等待的生产者有机会运行。如果等待的主 CTA 占满可驻留资源，侧 CTA 无法启动，就可能无法前进。host 检查要求主 tile 数不超过 SM 数，并限制具体 shape/mode；要使用侧 CTA 重叠还须留出资源。主 tile 全驻留是执行进展条件，旁路能否在 GEMM 时间内完成则是另一个性能条件。输出很宽的 gate/up 不能套用此核，需换执行方式；论文的数学表示本身仍可由普通两路计算执行。源码没有因此证明任意形状会自动安全回退。

batch 与秩增大时，符号工作约随 $Mr$ 增长，而补到 128 行的主 GEMM 时间相对平坦。论文与 Python `DEFAULT_MODE` 对部分大 $Mr$ 使用 Mode 5：仍一个 launch，但失去这段重叠。连续普通调用可用 epoch 避免逐次清空，CUDA Graph 捕获后 epoch 参数固定，`BiLoCoGemm.reset()` 仍需放入捕获区域开头清零复用状态；不能宣称永远无需 reset。任意跨流、并发共享缓冲和全部 tag 生命周期未核。

## 5. 作者报告的质量与速度范围

质量实验用 128 条长度 2048 的 C4 校准，SmoothQuant 指数 0.5、每项五轮符号交替，权重和激活均用 NVFP4 组尺度搜索，KV 保持 BF16。六个符号初始化取均值与标准差。Llama-3 8B 的 WikiText2 PPL：NVFP4 7.00、SVDQuant BF16 秩 32 为 6.92、BiLoCo 秩 512 为 $6.84\pm0.01$。秩 512 与 BF16 秩 32 近似等向量存储预算，不能将相同秩与相同预算混为一种比较。该模型两项 downstream 平均准确率仍低于 SVDQuant，PPL 改善不等于全部任务更好。（§4，PPL 与 downstream 主表。）

局部内核计时在 B300、$K=N=5120$，一张 CUDA Graph 捕获 64 次 launch，15 轮交错测量取每 launch 中位数，对比同轮最快的对应 FP4-only 核。$M=1,r=128$ 为 6.33 微秒，对应 FP4-only 5.85 微秒，约慢 8%；$M=32,r=128$ 的耗时为对应基线的 2.56 倍，即延迟增加约 156%。比值的参考随同轮测量略变，不能跨行用一个固定微秒数重算所有比值。（Decode Kernel Efficiency。）

结果支持在所测 $M=1$、秩 16–512 时以约 6%–11% 额外延迟执行符号修正；batch 增大后的成本取决于秩与形状。它不支持比无旁路 FP4 更快、任意层形状适用或模型端到端相同收益。本文未编译、运行或核所有设备分支。

来源：*BiLoCo: Binary Low-Rank Corrections for Post-Training Quantization*，arXiv:2610.32243v1，§3–4、Proofs、Limitations；`https://arxiv.org/abs/2610.32243v1`。源码 `jindavid/BiLoCo` commit `88e8b5850e935e8a4ed07f2345d3a7c4ccb0b5ff`，所选路径如上。
