---
title: TGQ：用扫描前特征选择固定的 token 分组量化范围
type: method
tags:
  - ptq
  - activation-quantization
  - calibration
  - state-space-model
sources:
  - raw/papers/2026-10-26/tgq
updated: 2026-10-26
---

# TGQ：用扫描前特征选择固定的 token 分组量化范围

Token-Group Quantization（TGQ）针对 Mamba 图像超分辨率模型的激活量化。同一层的空间 token 经过输入相关的 selective scan 后，数值范围可能差别很大；一个共享裁剪范围难以兼顾。TGQ 离线学习少量分组范围，并训练一个扫描前预测器，推理时为每个 token 选择范围表中的一项，不重新统计或优化裁剪边界。

本页依据 arXiv:2610.16261v1。论文的主要流程冻结主干权重；训练预测器和校准裁剪范围属于两个不同阶段。它量化的是指定激活和权重路径，不是 [PACE](pace.md) 的长序列递归状态存储，也不补齐 PACE 的 buffer 提交实现。

## 1. 分组要解决哪一种范围冲突

Selective scan 的简化递推为 $h_t=\bar A_th_{t-1}+\bar B_tx_t$、$y_t=C_th_t+Dx_t$，其中参数依赖当前输入。图像特征展平成空间 token 序列后，不同位置可能形成不同幅度的激活。作者在 MambaIRv2-Light 的 20 个 ASSM block 中，测得 18 个 block 扫描后的 token 范围变异系数高于扫描前；这是所测模型的观察，不是任意 SSM 的定理。（Preliminaries、Observations。）

**教学例：**2 bit 仿射网格覆盖 $[0,16]$ 时步长为 $16/3$，数值 1 会舍为 0；若改成 $[0,1]$，数值 12 又被裁到 1。分组可让两类 token 分别使用不同范围，但随机分组未必将这两类分开。目标是让同组 token 的舍入与裁剪折中相近，而不是按语义类别、空间邻近或单个最大值机械分组。

最直接的分组需要看到扫描后的激活，但本 block 的扫描内部量化已经需要组 ID，不能等 block 执行完才决定。论文的下游 oracle 要先观察各目标位置、再分组并重跑量化 block；TGQ 则用扫描前特征预测这个分组，解除观察与使用之间的时序依赖。

## 2. 离线标签怎样变成推理前可用的组 ID

校准时，对每个 token、每个目标位置提取四维描述量：

$$\phi(x_i)=[q_{0.99}(|x_i|),q_{0.999}(|x_i|),\operatorname{RMS}(x_i),\max|x_i|].$$

分位数在该 token 的通道元素上计算，分别描述主体、尾部和极端尺度。每个 token–layer 样本拼接八个位置的描述量，得到 32 维向量；将校准样本跨层汇集，运行一次 K-means，形成伪标签 $g_i^{*(\ell)}$。这些量只在离线阶段生成，不是部署时预测器的输入。（Quantization-Aware Pseudo-Labels。）

预测器读取扫描前特征 $\widetilde x_i^{(\ell)}$，以交叉熵学习伪标签：

$$\widehat g_i^{(\ell)}=\arg\max_{g\in\{1,\ldots,K\}}[f_\theta(\widetilde x_i^{(\ell)})]_g.$$

MambaIRv2-Light 的预测器为共享的 $48\to64\to K$ 两层 FFN，中间 GELU；默认 $K=8$。附录用 Adam、学习率 $10^{-3}$、20 epochs、batch 1024、80/20 划分训练。它跨层共享参数，但每层输入不同，所以同一个空间位置可以在不同层获得不同组 ID。作者约 84% 的留出伪标签 top-1 不是语义分类准确率，更不是量化质量保证。（Pre-scan Group Prediction；附录 Predictor Details。）

描述量是量化误差曲线的代理，不是充分统计量。论文以高分辨率近似解释主体舍入与尾部裁剪，但极低位宽不自动满足该近似；同组优选范围是否接近仍由所测数据和最终质量检验。

## 3. 为预测到的组校准范围，而非继续使用理想标签

冻结预测器后重新播放校准集，按实际预测的 $\widehat g$ 收集激活。每层、位置、组分别保存边界 $[l_{\ell,m,g},u_{\ell,m,g}]$。重新收集很关键：预测器不完全复现 K-means，部署范围必须匹配实际会被路由到该组的数据。

先对这些池做量化 MSE 初始化，再只优化边界张量。推理量化可写为

$$\widehat x_i^{(\ell,m)}=Q(x_i^{(\ell,m)};l_{\ell,m,\widehat g_i^{(\ell)}},u_{\ell,m,\widehat g_i^{(\ell)}},b),$$

$$Q(x;l,u,b)=l+s\operatorname{clip}\!\left(\operatorname{round}\frac{x-l}{s},0,2^b-1\right),\quad s=\frac{u-l}{2^b-1}.$$

同一 token 在一个 block 的八个位置共享组 ID，但每个位置有自己的表。因此“同组”不要求扫描内部参数与后续线性输入具有相同尺度。默认 20 blocks、8 sites、8 groups、每项两个边界，共 2560 个边界标量；按每个 2 字节存约 5KB，未计预测器、对齐与其他量化状态。这是按论文结构的教学计数，不是设备内存测量。

```mermaid
flowchart LR
  A[当前 token 的扫描前特征] --> B[冻结的共享 FFN]
  B --> C[本层组 ID]
  C --> D[本层各位置的固定范围表]
  D --> E[扫描内部及后续线性激活量化]
```

组 ID 随输入变化，预测器和范围表在部署前固定。“无运行时统计”指不计算下游分位数、不重新聚类或调整边界，不表示没有输入相关决策、预测计算和表查找。（Bound Initialization、Deployment Details。）

## 4. FPR 怎样让范围校准关注图像结构

范围初始化后，用浮点教师的超分输出 $y$ 和量化学生输出 $\widehat y$ 校准。基础损失包含像素 L1 与归一化中间特征差，特征取所有 ASSM block 的残差输出。FPR（Frequency-Preserving Refinement）额外比较图像频谱。

令 $w$ 为二维 Hann 窗，$Y=\mathcal F(y\odot w)$、$\widehat Y=\mathcal F(\widehat y\odot w)$，则

$$L_{\rm FPR}=\tfrac12\||Y|-|\widehat Y|\|_1+
\tfrac12\|\operatorname{wrap}(\angle Y-\angle\widehat Y)\|_1,$$

其中 wrap 把相位差映到 $(-\pi,\pi]$，避免跨 $\pm\pi$ 的两个邻近相位被当成相差接近 $2\pi$。幅度约束频率能量，相位约束边缘和纹理位置；这是教师匹配目标，不是频率提高的理论保证。零幅系数的相位数值处理和梯度细节需匹配实现，论文公式本身没有给出全部分支。

最终 $L=L_{pix}+5L_{feat}+0.01L_{FPR}$。范围细化 3000 步、batch 8；主干、预测器、伪标签和位宽均固定。该阶段仍有教师前向及学生反向，不能因称 PTQ 就当作没有优化成本。主协议只需低分辨率输入，监督来自浮点教师，不需要高分辨率真值。带 LoRA 的 Weight-training PTQ 是另一组设置，不能混入冻结权重主表。（Method、Experimental Setup。）

## 5. 量化范围与作者结果

八个分组位置为 `out_proj`、`convffn2.fc1/fc2` 和扫描内部 `xs/dts/delta/Bs/Cs`。论文报告低比特线性/pointwise 卷积路径占 85.9% FLOPs，扫描操作数再占 4.9%；其余量化位置使用普通逐层范围，敏感或收益有限的模块保留浮点。操作数以低比特码表示不等于递归状态累加和整个 selective scan 都用同一低精度算术。（附录 Quantization Scope。）

主实验以 96 个 DF2K 训练集低分辨率 patch 校准，在 Set5、Set14、BSD100、Urban100、Manga109 上测 YCbCr 的 Y 通道 PSNR/SSIM，边界裁去超分倍率。MambaIRv2-Light、2 倍超分、W4A4 的分组消融为：

| 分组规则 | Set14 PSNR（dB） | Urban100 PSNR（dB） |
| --- | ---: | ---: |
| 逐层范围 | 32.45 | 30.34 |
| 随机分组 | 31.76 | 29.91 |
| 扫描前 K-means | 32.84 | 30.77 |
| 扫描后 oracle | 33.41 | 31.57 |
| 扫描前预测分组 | 33.24 | 31.34 |

分组更多本身不足以改善。预测分组弥补逐层到 oracle 差距约 82.3%/81.3%，但仍低于 oracle。另一组固定分组的损失消融中，像素与归一化特征匹配的 Urban100 为 30.99dB，加完整 FPR 为 31.34dB；不能将两个消融的差重复相加。默认 K=8 在 Light 上趋于饱和，Base 的最优组数略变，不是所有模型的通用常数。（Ablation Study。）

## 6. 四位数值范围与物理部署分别说明

作者部署路径冻结全部表、尺度和预测器，将分组查表、裁剪、舍入和反量化融合进 CUDA kernel，线性层使用预量化权重与整数 kernel；量化码限制在四位范围，但采用字节对齐整数 buffer。不能仅由 W4A4 标签推断所有中间载荷均为双 nibble 打包或四倍容量压缩。

Set5、MambaIRv2-Light、2 倍超分、batch 1 的作者端到端延迟：A6000 的 FP16、基础四位、TGQ 分别 180.7/102.7/106.2ms；Jetson Orin Nano 为 3149.6/1380.1/1410.7ms。相对 FP16 为 1.70/2.23 倍，相对基础四位仍有约 3.4%/2.2% 开销。计时包含预测和量化路径，每图 5 次预热、10 次计时、设备同步；CUDA Graph 按遇到的输入 shape 捕获并复用，构图时间不计入。它不是任意分辨率、冷启动或 LLM decode 的速度。（Latency 表、附录 Deployment Details。）

论文另给 MambaIRv1/Base、SwinIR、Vision Mamba 等迁移和通道旋转组合，提供有限的可组合证据；不能据此将预测器直接用于语言模型。TGQ 选择 token 的范围，[LIRQuant](lirquant.md)改变通道变换，两者作用轴不同，组合时仍须重做相应统计与校准。

本次研读正文、描述量/预测器/量化范围/部署附录和主要消融；未逐格核全部迁移附表、读取匹配代码内部或运行模型。作者源码已有本地固定快照，但不能将存档视为上述数值和 CUDA 路径已经实现核对。

## 来源身份

- Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution，arXiv:2610.16261v1，`https://arxiv.org/abs/2610.16261v1`；§3–6，附录 Rationale for Descriptors、Predictor Details、Implementation Details、Deployment Details 与相关消融；范围冲突和边界表计数为教学例。
