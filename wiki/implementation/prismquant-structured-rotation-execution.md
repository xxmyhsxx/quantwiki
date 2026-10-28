---
title: PrismQuant 的结构化旋转：离线折叠、在线 R4 与参考运行时
type: implementation
tags:
  - rotation
  - activation-quantization
  - kernels
sources:
  - raw/papers/2026-10-20/prismquant
  - raw/repositories/2026-10-20/prismquant
updated: 2026-10-28
---

# PrismQuant 的结构化旋转：离线折叠、在线 R4 与参考运行时

PrismQuant 将激活主能量转到量化组内的共同水平，让非对称量化器的浮点 offset 承载这部分数值。本页沿固定源码 `2590eae091dd94de6dd4684d4d5d5d26def22fdd` 的 dense Llama/Qwen3 路径，解释旋转因子怎样生成和配对、哪些计算折进权重，以及剩余 R4 怎样与量化打包衔接。[方法页](../methods/prismquant.md)解释谱目标和论文证据。

公开 `load_model` 是保留浮点权重和缓存的 QDQ 参考加载器；仓库另有融合 R4 内核，但加载器没有自动调用它们。这两条路径分别提供数值参考和打包实现，不能把它们拼成已经运行的整数服务链。本轮仅静态核读所列主链，未下载 checkpoint、运行模型、编译或测 GPU。

## 1. 从主方向到可加载的因子

`calibration.fit_rotation` 将输入展成 $X\in\mathbb R^{N\times d}$，显式构造 FP64 未中心化二阶矩 $X^\top X/N$，用 `eigh` 取最大的 $k$ 个特征方向；$1\le k\le d/g$，组长 $g$ 必须为二次幂并整除 $d$。这个小型精确参考入口需要 $O(d^2)$ 统计存储，不是论文宽层随机子空间校准的完整实现。

`rotations.factor_from_vectors` 依次构造 Householder 反射，将第 $i$ 个主方向送到第 $i$ 组首坐标 $e_{ig}$，同时保留早先已对齐方向。随后统计反射后的坐标能量：排列 $\Pi$ 保留这些锚点，未用组首槽填低能量坐标，其余坐标向剩余能量较小的组分配。符号矩阵 $D$ 只改变坐标正负；归一化块 Hadamard $H$ 将组首坐标变成 $\mathbf1/\sqrt g$。因此

$$R=HD\Pi G,\qquad Rv_i=\pm u_i,$$

其中 $u_i$ 是某一组的单位常数向量。符号可能改变共同水平的正负，不改变它在组内相同的性质；$k$ 是选择的主方向数，实际低秩修正还会跳过无需反射的方向。（`rotations.py`：`_householders_to_anchors`、`balanced_orders`、`RotationFactor.apply`。）

保存的 `RotationFactor` 包括维度、组长、反射向量、`active`、源/目标排列与锚点误差。它不包含全部符号：`ModelRotations.signs` 按 variant 的种子、R1/R2/R4 标签和层号生成符号并缓存设备副本。因此因子文件、variant、层和权重必须配套；仅加载一份反射文件不足以确定实际 $R$。`transpose` 则按 Hadamard、符号、逆排列、逆序反射实施真正的逆变换。

## 2. 哪些变换可折叠，R4 为什么例外

对列向量线性层，$W_dx=(W_dR^\top)(Rx)$。折叠并没有省去数学上的逆，而是把它并入另一侧的权重。

`fuse_norms_and_rotate` 先将 RMSNorm 增益乘进消费权重，再把增益设为 1；无增益 RMSNorm 的归一化分母只依赖向量范数，可以与正交残差坐标变换配合。R1 因而折入 embedding/head、残差读取权重和残差输出权重。共享 embedding/head 在最终 norm 融合前先解除权重绑定，避免同一存储被当作两个不同变换对象修改。R2 在 Value 输出按 head 施加，并折入 `o_proj` 对应 head 块；GQA 展开后的各块使用配套变换。（`folding.py`、`model.py`。）

R4 位于门控之后：

$$h=\operatorname{SiLU}(W_gx)\odot(W_ux),\qquad y=W_dh.$$

一般正交混合不能穿过 SiLU 与逐元素乘法，所以权重改成 $W_d'=W_dR^\top$ 后仍须在线算 $Rh$。这是实数、未量化的等价式；有限精度折叠和后续量化会引入各自误差。

融合准备可再省去在线排列与符号。令 $T=D\Pi$，将 gate 权重只排列为 $\Pi W_g$，up 权重改为 $D\Pi W_u$，便有

$$h'=\operatorname{SiLU}(\Pi W_gx)\odot(D\Pi W_ux)=Th.$$

排列与逐元素函数交换，符号放在线性的 up 分支；若给 gate 同样加符号，需要 $\operatorname{SiLU}(-a)=-\operatorname{SiLU}(a)$，该条件不成立。`fold_swiglu_weights` 还要求 gate/up 无 bias。在线算 $HG'h'$，其中 $G'=TGT^\top$，于是 $HG'h'=HTGh=Rh$。down 权重已经配对完整 $R$，这里不再额外乘一次 $T$。（`fused.py`。）

## 3. 两个内核的坐标与数据流

统一用行批次：原始门控输出为 $X$，折叠后的输出为 $X'=XT^\top$。为避免与论文的 WY 字母方向混淆，把源码 `compact_wy` 返回值记为 $A,B\in\mathbb R^{d\times r}$；实际行运算是

$$XG^\top=X-(XA)B^\top,\qquad G=I-BA^\top.$$

`FoldedR4.from_factor` 存 $Y'=TA$、$W''=HTB$，故

$$U=X'Y',\qquad Z=X'H^\top-U(W'')^\top=XR^\top.$$

$X'$ 是已经变换到 $T$ 坐标的门控输出；$U\in\mathbb R^{N\times r}$ 是压缩投影，$Z\in\mathbb R^{N\times d}$ 回到完整 R4 输出坐标。修正矩阵的秩低，不代表删除其余激活。`WYFactor.apply_g`、`FoldedR4.apply` 与这组坐标对应。

v3 的首核按 token 和通道 split 计算投影部分和，第二核对每个 128 元素组执行 Hadamard、归并 split、减去低秩修正，然后直接求量化元数据与打包。首核以 BF16 Tensor Core 乘法和 FP32 累加执行；$Y'$ 可拆成多项 BF16，各项独立累加后再合并，以免小项在大部分和中过早消失。rank 轴至少补到 16 列供 `tl.dot` 使用，写出只保留有效列；补零宽度不等于实际对齐秩。（`kernels/r4_fused_v3.py`。）

第二核写出 `uint8` 载荷，每字节低/高半字节各一个 INT4，以及每 token、每组的 FP16 scale 和浮点 offset。忽略对齐时每组是 $64+2+2=68$ 字节，即 4.25 bit/value；旋转因子和投影工作区另计。输出必须由匹配这些元数据和布局的消费者读取，拥有打包核不等于已经接通整数 GEMM。

## 4. 共同水平与有限精度量化

量化器先算 $s=(\max z-\min z)/15$、$o=\min z$，把二者舍入成 FP16，再用这些已舍入参数选码和恢复：

$$q_i=\operatorname{clip}_{[0,15]}\operatorname{round}((z_i-o_{16})/s_{16}),\qquad \widehat z_i=s_{16}q_i+o_{16}.$$

教学小组 $(100,100.1,100.2,100.3)$ 的范围为 0.3，理想 $s=0.02$、$o=100$、码为 $(0,5,10,15)$；共同水平不必用整数码重新表示。然而将整个小组平移到约 1000，FP16 offset 的间隔变粗，offset 舍入就可能改变选码并造成裁剪。真实误差同时包含网格和元数据误差，不能由范围平移不变推出恢复结果平移不变。

固定 `dynamic_asym_int4` 使用 `torch.round`，并额外保护正尺度舍入为 FP16 零的情形；融合 `_quantize_pack_store` 则用 `floor(t+0.5)`，只在 FP32 原尺度非正时回退为 1。二者在中点舍入及极小正尺度下存在契约差异，因此数学意图相同也不能声称所有输入逐位等价。这里保留静态差异，未测模型后果。（`quantization.py`；v3 导入的 `r4_fused_v2.py` 量化助手。）

## 5. 参考加载器怎样使用这些状态

`load_model` 先取得固定 base/checkpoint，恢复未存在线性层分片里的 embedding/head 与 norm 状态，再载入每层已量化后恢复到浮点容器的线性权重。R4 先注册旋转 pre-hook，再注册输入量化 pre-hook，因此 down 实际先旋转、再做激活 QDQ。R2 使用 V 投影后 hook；PrismQuant 分支不增加 Hadamard 基线的 R3。（`model.py`、`runtime.py`。）

缓存也保留浮点原值，每次 attention 读取当前历史时重新生成 QDQ 临时量和高精度修正，并不把 packed INT4 持久写回 cache。以从 1 开始计的 token 长度 $L$ 看，K 的已量化前缀长度是 $32\lfloor(L-1)/32\rfloor$：$L=32$ 尚留完整 32 个 K，$L=33$ 才将前 32 个划入量化区，新 K 留高精度。V 对当前 query 保留最近 32 个 token，高精度区滑动；K 高精度区则在 1 到 32 之间循环。多 query prefill 按每个 query 的因果位置施加相应修正，不能只用最后一个 query 的范围解释整块。（`_kivi_key_qdq`、`_residual_masks`、`RuntimeHooks.attention`。）

`close` 移除注册的 hooks，恢复旧 attention 实现，并解除全局注册表对 bound method 的引用。它不是将模型权重逆旋转回 base model 的操作。公开 loader 不调用 `fold_swiglu_weights` 或 v3 两核，故参考加载与融合执行须分别核对；本页不推定全部 MoE、外部后端、checkpoint 数值或设备性能已匹配。

## 来源身份

- *PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers*，arXiv:2609.32429v2，`https://arxiv.org/abs/2609.32429v2`。
- `ForeverBlue816/PrismQuant`，commit `2590eae091dd94de6dd4684d4d5d5d26def22fdd`，`https://github.com/ForeverBlue816/PrismQuant/tree/2590eae091dd94de6dd4684d4d5d5d26def22fdd`。
