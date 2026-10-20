---
title: mHC 多路残差：系数计算、两路例子与延后回写
type: concept
tags:
  - inference
  - residual
  - normalization
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-20
---

# mHC 多路残差：系数计算、两路例子与延后回写

mHC 在 Attention、MoE 等子层之间保留多路残差。每次先从多路状态中混出一个子层输入，子层计算完成后，再将输出分配回各路，并混合旧状态。它扩宽的是残差主干；昂贵的 Attention/MoE 仍处理单路隐藏向量，不因为有多路残差就执行多遍。

本页依据 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b` 和其固定 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的推理实现。结构动机与矩阵性质按代码作解释及推导，不代替原方法的训练实验或质量结论。具体 decoder 接口与算子调用见[DeepSeek-V4.1 模型实现](../../implementation/deepseek-v41-model-implementation.md)。

## 1. 为什么把残差主干分成多路

普通残差更新可写成 $x_{l+1}=x_l+F_l(N_l(x_l))$：子层输出回到同一条宽度为 $D$ 的状态。多层产生的信息持续写进这条状态。mHC 将状态扩为 $R_l\in\mathbb R^{m\times D}$，每路仍宽 $D$，让网络能够保留和组合更多残差分量，再按当前状态决定子层读哪些组合、输出写向哪些路。

这不是将 $m$ 路分别送入 $F_l$。pre 混合先生成一个 $D$ 维向量，Attention/MoE 仍执行一次；保存的主干则继续有 $mD$ 个元素。相应代价是更多残差激活、混合系数和内存访问，不能说所有显存都扩大 $m$ 倍，也不能说额外状态没有成本。

各路并没有人为指定“语义路”或“位置路”。首层 `expand_to_mhc` 甚至会从同一个 embedding 向量建立各路；后续不同的混合与回写才允许它们演化出不同状态。多路结构提供容量与连接选择，是否学到有效分工属于训练结果。（`hc.py:_hc_fused_post_pre`；`mhc_ops.py:expand_to_mhc`。）

残差混合矩阵也不能任意放大旧主干。理想情况下，非负矩阵 $C$ 的行、列和均为 1；按本页轴约定，输出路 $j$ 的旧状态贡献 $\sum_i C_{i,j}R_i$ 是输入路的凸组合，因此其范数不超过输入路范数的最大值。理想约束在这部分避免无界缩放，但**不保证整层或整个训练过程稳定**：post 写入和子层函数仍会改变幅度，实际有限次 Sinkhorn 与浮点舍入也不是精确数学投影。这是对约束作用的推导，不是本轮训练验证。

## 2. pre、post 和残差混合分别做什么

先取一个 token，省略 token/batch 轴。设当前主干为 $R_i\in\mathbb R^D$，$i=1,\ldots,m$。以 `hc_shifted=False` 的时序说明：

$$Z=\sum_{i=1}^m a_iR_i,\qquad X=N(Z),\qquad U=F(X),$$

$$R^+_j=b_jU+\sum_{i=1}^m C_{i,j}R_i.$$

| 系数 | 形状 | 作用 |
| --- | --- | --- |
| pre：$a$ | $m$ | 决定子层读入哪种残差组合 |
| post：$b$ | $m$ | 决定子层输出以多大权重写入每一路 |
| residual mix：$C$ | $m\times m$ | 决定旧残差各路怎样流向新残差各路 |

这里 $C_{i,j}$ 的 $i$ 是输入路，$j$ 是输出路。将各路排成行矩阵时，post 为 `C.T @ R + b[:, None] * U`，不是 `C @ R`。系数都在本次 $F$ 执行前由当前 $R$ 计算；post 只是等 $U$ 产生后才应用，不是等子层算完才根据 $U$ 预测系数。

## 3. 系数怎样从主干计算出来

以下是固定 DeepGEMM `tests/test_mega_mhc.py:mhc_reference` 中系数部分的等价展开。该 reference 先完成上一子层 post；这里把它更新后的主干称为本次 $R$，避免混淆两次系数。

先展平所有残差路，用整个 $mD$ 元素的 RMS 缩放投影：

$$\rho_{\mathrm{HC}}(R)=\sqrt{\frac{1}{mD}\sum_{i,d}R_{i,d}^2+\epsilon_{\mathrm{HC}}},\qquad g=\frac{W\operatorname{vec}(R)}{\rho_{\mathrm{HC}}(R)}.$$

`W` 对应有效参数 `fn`，形状是 $[m^2+2m,mD]$；HF 参数中已折入相应 norm weight，不应再额外乘一遍。将 $g$ 分成 $g_{\rm pre}$、$g_{\rm post}$、$g_{\rm res}$，长度分别为 $m,m,m^2$。学习到的 `scale` 是三组标量，`base` 则为每个输出系数分别保留偏置：

$$a=\sigma(s_{\rm pre}g_{\rm pre}+\beta_{\rm pre})+\epsilon_{\rm pre},$$

$$b=\gamma\,\sigma(s_{\rm post}g_{\rm post}+\beta_{\rm post}),$$

$$C=\operatorname{Sinkhorn}\!\left(\operatorname{reshape}_{m\times m}(s_{\rm res}g_{\rm res}+\beta_{\rm res})\right).$$

$\sigma$ 为 sigmoid，$\gamma$ 为配置的 `hc_post_mult_value`。pre/post 各元素独立变换，**没有 softmax 的和为 1 约束**。三个 scale、base、fn 是训练得到并在推理中固定的参数；当前 $R$ 改变时，系数仍会随 token 和层间状态改变。

固定 reference 的 Sinkhorn 从每行 softmax 加 epsilon 开始，再归一化列；随后有限次交替归一化行和列。它约束的是旧残差的 $m\times m$ 混合，而不是强制 pre/post 成为概率分布。（`test_mega_mhc.py:_sinkhorn_reference/mhc_reference`。）

还有一次不同的 RMSNorm：$N(Z)$ 处理混合后的 $D$ 维输入，使用子层 norm weight、epsilon 和输出 scale。它与计算系数时遍历 $mD$ 元素的 $\rho_{\mathrm{HC}}$ 不是同一统计量。RMSNorm 的定义和 epsilon 条件见[归一化统计](layernorm-rmsnorm-and-partial-statistics.md)。

生产路径的 `mhc_pre_big_fuse` 将系数投影交给 DeepGEMM，再由 TileKernels 归约与生成混合系数；满足条件时 Mega mHC 进一步融合前一个 post。上述 reference 便于看清计算对象，不表示生产路径调用这些 PyTorch 表达式。（`mhc_modeling.py:mhc_pre_big_fuse`；`hc.py:_hc_pre/_mega_mhc`。）

## 4. 两路、两维的小张量例子

取一个中间层 token，$m=2,D=2$，当前主干为

$$R=\begin{bmatrix}1&0\\0&1\end{bmatrix}.$$

这是教学状态，不是首层 embedding 展开状态。为使算术可读，使用 FP64、各 epsilon 为 0、子层 norm weight/输出 scale 为 1，并取 $\gamma=2$；所有分母均非零。真实模型有 epsilon、BF16/FP32 舍入及不同融合约束；本例的 $m=2$ 也不是在声称 Mega mHC 内核支持两路。

### 4.1 先构造一组完整参数，算出系数

$\operatorname{vec}(R)=[1,0,0,1]$，$\rho_{\mathrm{HC}}=\sqrt{1/2}$。将这个数记为固定常数 $\rho_0$，一次性选取教学参数：

$$q=[-\ln3,\ \ln3,\ \ln(2/3),\ -\ln9,\ \ln4,\ 0,\ 0,\ \ln4]^T,$$

$$W=\rho_0\,q\,[1,0,0,0],\qquad s=[1,1,1],\qquad\beta=0.$$

$W$ 是明确的 $8\times4$ 矩阵，只有第一列非零；它选好后固定，不随后续输入重造。按上一节公式，$g=W\operatorname{vec}(R)/\rho_{\mathrm{HC}}=q$，并非直接跳过投影指定最终 gate。于是

$$a=[\sigma(-\ln3),\sigma(\ln3)]=[0.25,0.75],$$

$$b=2[\sigma(\ln(2/3)),\sigma(-\ln9)]=[0.8,0.2].$$

残差部分的 logits 为 $\left[\begin{smallmatrix}\ln4&0\\0&\ln4\end{smallmatrix}\right]$，每行 softmax 得到

$$C=\begin{bmatrix}0.8&0.2\\0.2&0.8\end{bmatrix}.$$

它的列和也已经为 1，因此本例后续 Sinkhorn 迭代不再改变它。这里 $a$ 和 $b$ 恰好都和为 1 是参数构造的结果，不是一般规则。

### 4.2 pre：子层读到什么

$$Z=0.25[1,0]+0.75[0,1]=[0.25,0.75].$$

对子层输入做 RMSNorm，RMS 为 $\sqrt{(0.25^2+0.75^2)/2}=\sqrt5/4$，因此

$$X=\frac{Z}{\sqrt5/4}=[1/\sqrt5,3/\sqrt5]\approx[0.447214,1.341641].$$

只有这一个二维向量进入 Attention/MoE；两个残差向量仍保存在主干。此刻 `HCLazyPostData` 保存 $R,b,C$，本次非 shifted pre 系数已用于生成 $X$，无须留给本次 post。

### 4.3 post：输出怎样写回各路

只考察 mHC，设本次子层给出 $U=[2,-1]$；这里不模拟 Attention/MoE 内部。先看旧残差混合，再加入输出：

| 新残差路 | 旧主干贡献 | 子层输出贡献 | 最终状态 |
| --- | --- | --- | --- |
| 第 1 路 | $0.8[1,0]+0.2[0,1]=[0.8,0.2]$ | $0.8[2,-1]=[1.6,-0.8]$ | $[2.4,-0.6]$ |
| 第 2 路 | $0.2[1,0]+0.8[0,1]=[0.2,0.8]$ | $0.2[2,-1]=[0.4,-0.2]$ | $[0.6,0.6]$ |

$$R^+=\begin{bmatrix}2.4&-0.6\\0.6&0.6\end{bmatrix}.$$

两个新状态都仍宽 $D=2$，但含有不同的旧状态和新输出组合。下一子层会用自己的 fn/scale/base，从 $R^+$ 重新计算系数；不能复用本次 $a,b,C$ 当作所有层的固定混合。

[可运行教学例子](../../assets/mhc-residual-mixing/two-route-example.py)以 NumPy FP64 重算完整投影、系数、norm 和 post，并核对立即/延后两种日程得到相同主干及下一 pre。两路双随机矩阵必为对称矩阵，单凭它无法检验转置方向；脚本额外用一个非对称三路置换核对 $C$ 的输入/输出轴。脚本未导入上游框架、运行 GPU 或复现实际 BF16/TF32 舍入。

## 5. 为什么要延后回写

从数学上说，$U$ 一产生就能计算 $R^+$。DeepInfer 通常选择先保留 `(U, HCLazyPostData(R,b,C))`，到下一子层开始时再做上一 post，并紧接着做下一 pre 和 norm：

```text
立即回写：pre_A → Attention → post_A → pre_FFN → MoE → post_FFN → …
延后回写：pre_A → Attention → [post_A + pre_FFN] → MoE → [post_FFN + 下一 pre] → …
```

两种日程的逻辑数据依赖相同。延后不是让下一子层读取旧 $R$，也不是少执行一次 post；必须先得到 $R^+$，再据它准备下一输入。保存的 post 系数属于上一子层，随后生成的系数属于下一子层，不可混用。

这样安排为融合提供了相邻计算。`hc.py:_hc_fused_post_pre` 检查到完整 lazy 数据且满足平台/形状条件时，调用 `deep_gemm.mega_mhc`，一次承接上一 post、本次系数生成、pre 混合、norm 和可选 FP8 输出；不满足条件则仍显式调用 `hc_post`，再 `_hc_pre`。这是执行组织的优化，不是 mHC 数学定义必须延后。

固定 SM100 设备体给出了更具体的边界：Post worker 计算并舍入得到新残差，同时累积统计，并将其作为后续系数投影的操作数；这省去了一部分独立 post 核边界和后续重复准备。但**新残差仍会写入设备存储**。非 shifted 的 `run_normal_worker` 还会从 `new_residual` 读取各路，应用刚算出的 pre 系数并计算子层 norm；源码甚至专门将这次写入设为倾向保留 L2 的缓存提示。不能把“融合”解释成新残差完全不落显存或不存在再次读取。（固定 DeepGEMM 的 `impls/sm100_mega_mhc.cuh` Post/store 段；`epilogue/sm100_mega_mhc.cuh:run_normal_worker`。）

延后还需要保留旧主干、系数和子层输出的生命周期；它不意味着释放更早。Engram 等要在 post 后插入计算的路径会阻止相应融合。模型最后没有下一子层时，`DeepseekModel.forward` 显式完成最后的 `hc_post`，再收拢残差主干。具体执行收益取决于设备和配置，本轮未测量。

`hc_shifted=True` 是另一件事：它将 pre 系数的使用错开到下一子层，首层用 one-hot 初始化，需要额外保存 `pre_layer_mix`。这改变了“哪一组 pre 系数作用于哪个输入”；lazy post 只是安排回写时间，不能将两者混为同一优化。（`hc.py:_hc_pre/_hc_fused_post_pre`；`hc_lazy.py:HCLazyPostData`。）

## 来源身份

- DeepSeek-AI / DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；所用文件为 `hc.py`、`hc_lazy.py`、`mhc_ops.py`、`mhc_modeling.py`、主干收尾及父仓库指定 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 `tests/test_mega_mhc.py:mhc_reference/_sinkhorn_reference`、SM100 Mega mHC 的 Post/store 和 non-shifted norm 设备段。2026-10-20 静态核读，教学算术另用 CPU FP64 核对；未引入原论文的实验结论，未做模型或设备性能复现，也未审计完整设备流水与同步协议。
