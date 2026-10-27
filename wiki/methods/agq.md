---
title: AGQ：动作敏感性与恢复开销引导的矩阵位宽分配
type: method
tags:
  - ptq
  - vlm
  - mixed-precision
  - compression
sources:
  - raw/papers/2026-10-27/agq
  - raw/repositories/2026-10-27/agq
updated: 2026-10-27
---

# AGQ：动作敏感性与恢复开销引导的矩阵位宽分配

AGQ 面向 OpenVLA-OFT 动作策略，先以动作变化和权重恢复成本为依据，在字节预算内给每个矩阵分配 1–4 bit，再学习通道量化参数并无损编码。部署时压缩权重常驻 GPU，进入 Transformer block 才恢复其 BF16 权重，退出即释放临时矩阵；实际矩阵乘法仍用 BF16。它主要降低存储与显存要求，压缩更多不保证推理更快。

依据 arXiv:2610.33074v1 的 Proposed Method、Evaluation 及相应结果表，定向核对官方 commit `cb9ea147c7a33904a068efbd3bc9d6a33493ff3f` 的分配、通道校准、动作探测、计时与块生命周期实现。没有运行模型、闭环任务或 GPU benchmark；发布代码与历史探测格式的差异在下文保留。

## 1. 用动作偏差判断哪些矩阵应少降 bit

每次只将一个矩阵 $i$ 量化为 W4，其余参数保持 BF16。对同一观测比较两份策略输出的动作序列，计算

$$S_i=\mathbb E_{\rm bal}\left[\frac1{6H}\sum_{h=0}^{H-1}\|a_h^{(i)}-a_h^{\rm BF16}\|_2^2\right],\qquad H=8.$$

每个 $a_h$ 只含归一化后的位置 3 维和旋转 3 维，**不含夹爪**。先在轨迹内平均观测，再在任务内平均轨迹，最后平均任务，避免长轨迹支配结果。这是同输入预测偏差，不是量化策略 rollout 后的轨迹偏差，也不是闭环成功率本身。（Action-Guided Bit Allocation；代码 `runtime/profiling.py:balanced_action_mse`。）

一次 W4 探测为更低位宽提供排序先验，减少逐矩阵、逐位宽扫描成本；它依赖不同精度间有一定敏感性一致性，不能保证 W4 排序在 W1 仍成立。当前代码的 `probe_action_sensitivity` 默认使用发布版未学习的行量化器，明确允许传入历史量化器；不能把新扫描自动标为论文原始探测数据。

## 2. 存储约束与恢复开销怎样进入分配

另取同输入 W4 配置与 BF16 基线的计时差作为恢复成本代理：

$$C_i=\max(T_i^{\rm W4}-T_i^{\rm BF16},0),\qquad\rho_i=\frac{S_i}{\sum_jS_j}+\lambda\frac{C_i}{\sum_jC_j}.$$

在视觉、语言 backbone 内分别归一化和求解：

$$\min_{b_i\in\{1,2,3,4\}}\sum_i\rho_i(4-b_i)^2,\qquad\sum_iA_i(b_i)\leq B.$$

一个矩阵统一采用一个整数位宽，以保持规则解码。高 $\rho_i$ 意味着更强地惩罚激进降 bit。$C_i$ 加入的是“恢复昂贵的矩阵应更保守”的经验优先级，**不是**各候选精度的延迟预测；即使都恢复为 BF16，也不能从该式推出多给一 bit 必然减少恢复时间。论文通过 $\lambda$ 消融评估整体效果，不能将目标函数称为直接最小化延迟。

`core/allocation.py` 用二元 MILP 选择候选，独立核对所得解的字节预算和目标值。默认行格式成本为

$$A_i(b)=O\left\lceil\frac{Cb}{8}\right\rceil+3O,$$

其中 $O,C$ 是输出、输入通道数，每行另有 2 字节 BF16 scale 和 1 字节 zero/reserved；还支持显式传入其他候选格式的字节成本。某归一化分量总和为零时，发布代码将该分量记为零。限时可行解会报告求解 gap，不能自动称为已证明全局最优。

流程先固定分配、再校准、再编码；默认候选成本不是最终 Huffman 压缩后的字节。论文没有把编码节省空间反馈给第二轮位宽分配。最终压缩率按真实导出字节计算，和分配时的格式预算应分别记录。一般背景见 [混合精度分配](../theory/mixed-precision-allocation.md)。

## 3. 固定位宽后，只学习通道量化参数

对 $W\in\mathbb R^{O\times C}$，每个输出行有一组裁剪边界 $\ell_j,u_j$、步长 $s_j$ 和整数零点 $z_j$。W2–W4 令 $Q=2^b-1$：

$$s_j=(u_j-\ell_j)/Q,\quad z_j=\operatorname{clip}(\operatorname{round}(-\ell_j/s_j),0,Q),$$

$$q_{jk}=\operatorname{clip}(\operatorname{round}(W_{jk}/s_j)+z_j,0,Q),\qquad\hat W_{jk}=s_j(q_{jk}-z_j).$$

代码先对步长做正值保护并舍入到 BF16，再计算零点。学习的是裁剪系数，原始权重与位宽固定。W1 则固定符号，学习每行幅度，不照搬上述多级零点公式。（Per-Channel Calibration；`core/calibration.py:LearnedLinear`。）

教学例：$b=2,\ell=-0.8,u=1.2$，忽略 BF16 舍入时 $s=2/3,z=1$，实际网格端点是 $-2/3$ 与 $4/3$。学习的边界不必等于零点取整后的实际端点，不能只看裁剪区间而忽略导出网格。

块重建使用学生量化上游输入 $\hat h$ 与教师 BF16 上游输入 $h$：

$$L_\ell=\mathbb E\operatorname{MSE}\bigl(f_\ell(\hat h;\hat W),f_\ell(h;W)\bigr).$$

目标是当前 block 的隐藏输出，不是最终动作损失；动作偏差用于前面的位宽分配。它与 [TLQ 的 PassAct2](tlq.md) 两边共享量化路径输入不同。发布版 `calibrate_block` 允许独立 `teacher_inputs`，缺省则共用输入；调用者必须显式提供教师路径才能符合上述双路径目标。当前模块是受 OmniQuant 启发的裁剪与块重建，不等于完整 OmniQuant 的全部可学习等价变换。

## 4. 无损编码不再增加量化误差，但需要恢复工作

W2 的 4 个相邻码，或 W3/W4 的 2 个相邻码，组成联合 Huffman 符号，符号最多 256 种；W1 保留原始位打包。编码块划分为可独立解码的段，使用前缀查找减少串行逐 bit 遍历。计入码表与块索引后，若没有更小则回退 raw packing。

无损指恢复的整数码和原 $s,z$ 不变，故不额外增加量化误差，不意味着恢复没有延迟。部署顺序为：

1. 编码权重与元数据在 GPU 常驻。
2. 进入 block，恢复 packed codes，并融合 unpack/dequant，生成该块临时 BF16 矩阵。
3. 执行原 block 的 BF16 矩阵乘法；语言块包含 7 个目标矩阵，视觉块包含 4 个。
4. 退出 block 时统一释放临时稠密权重，包括异常路径。

`runtime/blockwise.py:install_block_lifetime` 用 `try/finally` 维护此生命周期，明确限于推理且不支持并发/重入 forward；临时矩阵不会跨块缓存。每次再进入该块仍需恢复，不能理解为整次部署只解码一次。低比特存储格式与低比特算术执行的区别可参见 [FoldQuantVLA](foldquantvla.md)。

## 5. 把质量、模型字节与峰值显存一起看

论文在 LIBERO 的 OpenVLA-OFT 上评测，各配置 600 个闭环 episode。所有评测用 RTX3090，部分校准用 A100；延迟取十个固定输入的平均，每次预测 8 个动作，排除观测预处理和动作后处理，不是完整控制环延迟。（Evaluation。）

表中的 W3、W2.5、W2 是目标矩阵权重的平均位宽配置标签，单矩阵仍只取整数 bit。主体实际平均应按参数量加权：$\bar b=\sum_iO_iC_ib_i/\sum_iO_iC_i$，而不是按矩阵数平均；离散分配与格式字节约束下应另报告实际达到值，不能只用名义标签推算完整模型大小。W1.5* 是另外标注的视觉/语言不对称配置。

| 配置 | 总体成功率 | 相对 BF16 | 解释 |
| --- | ---: | ---: | --- |
| BF16 | 96.9% | — | 质量对照 |
| AGQ W3 | 92.7% | −4.2 个百分点 | 保留较高任务能力 |
| AGQ W2.5 | 70.5% | −26.4 个百分点 | 质量下降已明显 |
| AGQ W1.5* | 25.5% | −71.4 个百分点 | 视觉 W4、语言约 W1.5；目标权重平均约 1.75 bit |

W1.5* 不是全模型平均 1.5 bit。该点完整模型存储从 15.457 降至 2.534 GB，约 $6.10\times$；峰值显存从 16.082 降至 3.537 GB，约 $4.55\times$。预算外仍有临时 BF16 权重、激活与缓冲，存储压缩倍数不能直接当峰值显存倍数。

BF16 延迟为 187.3 ms，无编码低比特配置为 243.6–254.4 ms；编码 W1.5* 为 310.4 ms，编码 W2.5 为 473.9 ms。W1.5* 编码节省 0.122 GB，却增加 59.9 ms。这些结果支持“以恢复成本换取容量”，不能只报压缩率便称推理加速；其他硬件发布结果也不是同条件对照。

## 来源身份

- AGQ: Action-Guided Ultra-Low-Bit Quantization for Vision-Language-Action Models，`arXiv:2610.33074v1`，`https://arxiv.org/abs/2610.33074v1`。
- Qiuxu00/AGQ，`commit cb9ea147c7a33904a068efbd3bc9d6a33493ff3f`，`https://github.com/Qiuxu00/AGQ/tree/cb9ea147c7a33904a068efbd3bc9d6a33493ff3f`。
