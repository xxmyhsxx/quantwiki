---
title: LIRQuant：按通道敏感性分配局部旋转能力
type: method
tags:
  - ptq
  - rotation
  - sensitivity
  - activation-quantization
sources:
  - raw/papers/2026-10-26/lirquant
updated: 2026-10-26
---

# LIRQuant：按通道敏感性分配局部旋转能力

LIRQuant 用可学习旋转改善低比特权重、激活和 KV 的数值分布，但不在每个局部位置学习一个覆盖全部通道的稠密矩阵。它先按局部功能失真和量化噪声给通道排序，再隔离两组：高敏感组学习旋转，低敏感组使用固定 Hadamard。划分由校准集确定，推理时不随输入重新排序。

依据 arXiv:2610.25675v1 的正文和相关附录。本方法仍保留全宽可学习的全局残差旋转；“局部隔离”不表示取消了全部全局旋转，也不表示高敏感组使用更高位宽。作者实现和性能作为论文报告保留，本次未取得匹配仓库或运行模型。

## 1. 为什么隔离通道，再决定怎样旋转

离群值拉大共享网格的步长，可能使多数较小数值的舍入误差增加。旋转通过混合通道重新分布能量，但全宽可学习矩阵的参数和训练成本较高。LIRQuant 的观察是：不同通道对量化噪声的承受能力不同，因而可以把学习能力集中在一部分通道。

设插入点宽度为 $d$，$P$ 按敏感性把高敏感通道排在前 $k$ 维。局部变换写为

$$T=P^\top\begin{bmatrix}M_{hi}&0\\0&H_{lo}\end{bmatrix}P.$$

$M_{hi}\in\mathbb R^{k\times k}$ 可学习，$H_{lo}$ 固定；用于正交等价的两块均须满足相应正交条件，Hadamard 也须归一化。$P$ 的逆向恢复可以与相邻权重排列合并，不要求每次都显式恢复原通道顺序。（§3 的 Locally Isolated Transformation。）

这种结构禁止跨组混合，因此不是无代价地保留全宽旋转的表达能力。论文比例消融中，只有 10% 通道可学习时反而变差，作者归因为小块难以充分扩散集中离群能量；50% 在该组试验最好。它是经验选择，不是“敏感通道越少越好”的结论。

**教学计数：**$d=128,k=64$ 时，局部可学习矩阵从 $128^2=16384$ 个元素降至 $64^2=4096$。该比例只针对这个局部矩阵；整网还含全局旋转、原模型权重、激活和优化器状态，不能据此计算整网显存。

## 2. 敏感性为何同时乘上噪声强度

插入点激活为 $z_p$，局部目标为 $f_p(z_p)$。先固定未扰动参考，定义距离函数 $d_p(\epsilon)=D_p(f_p(z_p+\epsilon),f_p(z_p))$，$D_p$ 可取局部输出平方距离。作者将 $G_p$ 定义为 $d_p$ 在零扰动处 Hessian 的数据均值的一半。在小扰动二阶近似、通道噪声零均值且互不相关等条件下，局部失真近似为

$$\mathcal D_p\approx\sum_jG_{p,jj}\sigma_{p,j}^2,\qquad s_{p,j}=G_{p,jj}\sigma_{p,j}^2.$$

$G_{p,jj}$ 衡量局部输出对该方向的依赖，$\sigma_{p,j}^2$ 衡量该量化配置会在该方向产生多少误差。将数据平均曲率与噪声方差分离也需要相应统计近似；确定性裁剪、共享尺度和舍入不自动满足这些条件。进一步加上权重量化代价时，作者忽略激活与权重误差的交叉项，不是精确的联合量化恒等式。（§3，附录 Sensitivity Derivation。）

**教学例：**两个通道的功能敏感性为 100 和 1，噪声二阶矩为 0.001 和 1，乘积为 0.1 和 1。只看功能敏感性会优先第一通道，噪声加权评分则优先第二通道。评分改变的是变换能力的分配，仍需最终量化网络验证。

不同位置使用不同局部目标，不能统称为最终模型 Fisher：

| 插入位置 | 被保护的局部计算 | 评分保留什么 |
| --- | --- | --- |
| Attention/FFN 输入 | 一组输入投影的输出 | 输入通道量化误差能量乘对应权重列能量，并加输入能量乘权重量化误差能量，对投影求和 |
| Q/K 头内 | 注意力 logits，作为局部 KL 的代理 | $\mathbb E[\|\Delta q_j\|^2\|k_j\|^2+\|q_j\|^2\|\Delta k_j\|^2]/d_h$ |
| V/O 头内 | 固定浮点注意力 $A_{fp}$ 下的 value 传播和输出投影 | $A_{fp}\Delta v_j$、$A_{fp}v_j$ 的能量分别乘 O 投影权重和误差的能量 |
| FFN down 输入 | 门控激活 $z$ 经 down 投影后的输出 | $\|\Delta z_j\|^2\|w_{down,j}\|^2+\|z_j\|^2\|\Delta w_{down,j}\|^2$ |

例如 QK 评分用 logits-MSE 近似注意力分布失真，没有保留完整 softmax 曲率；VO 评分固定 $A_{fp}$，不同时重算 QK 误差。它们服务通道排序，不是四条路径真实误差的独立精确分解。（§3 的 Sensitivity Instantiation。）

表中的 Attention/FFN 输入评分还用于分析残差输入通道的异质性；它不表示默认架构在这些输入处另加一套局部分组。主文的残差通道集中度和跨层重合分析支持保留全宽 $R_G$，Integration 明确规定 $R_G$ 不作排列。实际按敏感性划分的是后文的 Q/K、V/O 和 down 三类局部位置，不能把通用工作流程中的“每个插入点”扩写成对 $R_G$ 也排序分组。（Cross-Layer/Intra-Layer Analysis、Integration。）

## 3. 四类变换怎样接入 Transformer

采用行 token，线性权重写为 $W[in,out]$。对局部正交 $T$，浮点下 $(XT)(T^\top W)=XW$；量化后两个坐标系的舍入不同，学习才有意义。全局残差旋转记为 $R_G$，局部三类变换分别记为 $T_{qk},T_{vo},T_d$，避免与其他论文的 R1/R2 编号混淆。

| 位置 | 配对关系 | 推理阶段 |
| --- | --- | --- |
| 全局残差 $R_G$ | embedding、输入/输出投影、head 共同换坐标；RMSNorm 增益先吸入后续权重 | 使用全宽可学习矩阵，不作敏感性排列；可离线折叠 |
| RoPE 后 Q/K 的 $T_{qk}$ | $(QT_{qk})(KT_{qk})^\top=QK^\top$；Q/K 必须用同一正交变换 | 在线，K 在相应变换后量化写 cache；不能随意穿过 RoPE |
| V/O 的 $T_{vo}$ | 注意力概率矩阵记为 $A$，$A(VT_{vo})=(AV)T_{vo}$，再以 O 权重中的 $T_{vo}^\top$ 抵消 | 两端可离线折叠；头内及 GQA 映射仍需匹配 |
| 门控结果至 down 的 $T_d$ | $(zT_d)(T_d^\top W_dR_G)=zW_dR_G$ | 激活侧在线，逆变换折入 down；不跨过非线性融合 |

原论文在这些位置保留 RMSNorm、RoPE 和 softmax 等高精度计算。浮点正交等价说明计算图为何成立，不保证量化后无误差；完整条件可对照[SpinQuant](spinquant.md)和[旋转机制](../theory/orthogonal-rotation-and-hadamard-quantization.md)。（§3 的 Integration。）

默认各局部位置使用 50/50 划分。非二次幂的低敏感维度按附录支持的 $K2^m$ 构造 $H_K\otimes H_{2^m}$，比例须舍入到有效维度；不能对任意维度直接调用二次幂 FWHT。不同层的局部分组和学习矩阵独立，全局残差坐标则跨层一致。

## 4. 从校准统计到最终四位模型

先在校准集上收集激活及量化误差，为三个局部位置按评分确定 $P$ 和 $k$；全局 $R_G$ 保持全宽。固定分组后，冻结原模型权重，训练旋转参数。损失为量化网络的 next-token CE，不是把通道评分直接作为训练损失。

论文主文描述局部 $M_{hi}$ 的学习，Integration 又明确保留全宽可学习 $R_G$。实现设置报告对角初始化、RiemannAdam、200 步、初始学习率 $3\times10^{-2}$ 和余弦衰减；校准为 WikiText-2 的 128 段、每段 2048 token、batch 8。权重使用对称 per-channel GPTQ，激活使用对称 per-token RTN，W4A4 默认还包含 KV4。没有匹配代码时，不从这些描述补猜内部 STE、精确正交参数化、权重伪量化与最终 GPTQ 的全部阶段顺序。（§3–4。）

训练完成后固定变换，融合可离线部分，量化和导出权重；推理仍根据当前 token 计算激活码与尺度。静态通道划分不等于激活尺度恒定，旋转参数也不是最终打包的四位模型。

## 5. 质量与成本的证据边界

主表的 Llama-3-8B，W4A4KV4：SpinQuant、FlatQuant、LIRQuant 的 WikiText-2 PPL 分别为 7.43、7.12、6.81，六任务均值为 69.11%、71.33%、71.60%。这些是本篇内的基线设置；六任务为 ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande，不能与 YAQA 的五项或 SpinQuant 原文八项均值直接拼接。附录比例扫描重新抽取校准集，50% 的 PPL 6.78 不与主表 6.81 构成同一配置下的矛盾。（主结果表、比例消融及附录 Full Ratio Sweep。）

校准开销表在单节点 8 张 H20 96GB 上测旋转学习加权重量化，总墙钟与每设备峰值分别报告；Llama-3-8B 为 25 分钟、GPU 20.3GB、Host 16GB。主文另有单 H20、全宽局部矩阵的受控比较，不能将两处资源条件混为一次测量。参数减少、FSDP 和旋转计算精度均影响成本，不能把整个耗时差归因于局部矩阵大小。

推理附录使用单张 A100-SXM4-80GB，对照 FP16，融合在线变换、per-token 归约、INT4 量化和 packing，并用 CUDA Graph 固定 decode 形状。Llama-3-8B、batch 4、长度 128 时，prefill 为 2.18 倍、decode 为 0.95 倍；长度 8192 时分别为 2.32 和 1.40 倍。另一个长度 2048 的 batch 扫描中，batch 1 decode 为 0.75 倍、batch 64 为 1.82 倍。在线成本是否摊薄取决于场景，不能把 prefill 或大 batch 数字当作单请求 decode 速度。（Efficiency Analysis、附录 Inference Efficiency Details。）

[ResQ](resq.md)给部分子空间更高精度，LIRQuant 给部分通道更多变换能力；两者不能只因都有两组就视为同一方法。[YAQA](yaqa.md)的整模型曲率用于反馈舍入，LIRQuant 的局部噪声评分则用于一次通道划分，最后再用整网 CE 学旋转。

本次核读全文、敏感性推导、Hadamard 构造、开销、推理设计和比例/评分消融，未逐格复算全部任务附表。未取得匹配代码、验证融合实现或运行质量/速度；W3/A3、其他格式及输入自适应分组不由本篇四位试验推定。

## 来源身份

- LIRQuant: An Efficient Locally Isolated Rotation Quantization Method for Large Language Models，arXiv:2610.25675v1，`https://arxiv.org/abs/2610.25675v1`；主文与附录 Sensitivity Derivation、Hadamard Transforms、Calibration Overhead、Inference Efficiency、Full Ratio Sweep；局部计数、评分例与统一坐标记号为整理者展开。
