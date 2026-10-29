---
title: ImpQuant：按 token 重要性校准权重并分开量化离群通道
type: method
tags:
  - vlm
  - ptq
  - reconstruction
  - activation-quantization
sources:
  - raw/papers/2026-10-29/impquant
  - raw/repositories/2026-10-29/impquant
updated: 2026-10-30
---

# ImpQuant：按 token 重要性校准权重并分开量化离群通道

ImpQuant 是视觉语言模型的 PTQ 方法。它保留图文序列，在离线校准时让较重要的 token 对权重重构有更大影响；需要量化激活时，再把少数离群通道与其余通道分开缩放。两部分分别回答“有限低比特权重应优先拟合哪些输入”和“少数大值是否挤掉其他激活的量化分辨率”。它不按 token 分配不同权重位宽，也不剪枝 token。

本页依据 ICML 2026 / PMLR 306 正式版 zhou26c 的主文、附录 A–C，并定向核作者 commit `863751e6d5066dc6fdb1a974d25fee02efe5ebc8` 的校准、权重求解与激活前向。论文、公开实现和作者设备结果分别保留；本库没有运行模型或低比特内核。

## 1. 从平均重构到重要位置的重构

设线性层权重为 $W\in\mathbb R^{d_o\times d_i}$，校准输入 $X\in\mathbb R^{d_i\times N}$ 的每列对应一个 token。普通输出重构最小化 $\|(\widehat W-W)X\|_F^2$。若大量背景位置反复出现，它们可能占据大部分目标，即使最终回答只依赖少数细节。

ImpQuant 为每个位置给出非负因子 $p_i$，组成 $P=\operatorname{diag}(p_i)$：

$$J(\widehat W)=\|(\widehat W-W)XP\|_F^2
=\sum_i p_i^2\|(\widehat W-W)x_i\|_2^2.$$

因此 $p_i$ 是**误差向量前的因子**，实际平方误差系数为 $p_i^2$；将 $p_i$ 加倍会把该项放大四倍。按行展开有 $J=\sum_u e_u H e_u^\top$，其中 $e_u=\widehat w_u-w_u$、$H=XP^2X^\top$。这个输入 Gram 是局部重构度量，不能直接称为最终问答损失的精确 Hessian。（§3.1、3.3，式1、3；等价展开为整理者推导。）

与 [MBQ、VLMQ](../research/mbq-vlmq-comparison.md) 相比，关键差别是因子来自什么信号、如何归一化，以及它进入哪个求解器；“细粒度”本身不是质量保证。

## 2. 文字接收的 attention 与视觉的两种探针

文字位置 i 的因子来自所有查询位置对它的 attention：

$$p_i=L_t\frac1{H_a}\sum_{h=1}^{H_a}\sum_{k=1}^{N}A^{(h)}_{k,i}.$$

$A^{(h)}$ 是 softmax 后的 attention，$H_a$ 是头数；这里统计收到多少关注，不是该文字自己看向视觉多少。固定代码使用最后一个语言层，排除无效查询位置。attention 是代理信号，不保证与任务敏感度等价。（式2；`pre_quant.py::_collect_text_importance_last_layer_attn`。）

视觉位置 i 则在原始图文上下文 X 上做两种干预，观察第一个待预测 token 的词表分布：

1. 把所有视觉位置替换成 token i 的副本，得到 $\widetilde X^{(i)}$；取最大预测概率 $c_i=\max_y f(y\mid\widetilde X^{(i)})$。它衡量单个特征重复后能否维持尖锐预测，**不检验预测是否正确**。
2. 只把位置 i 置零，得到 $X^{(-i)}$；计算 $d_i=\operatorname{JSD}(f(\cdot\mid X^{(-i)}),f(\cdot\mid X))$。它衡量缺少该特征会改变多少输出，与真正删除位置、重排 mask 不同。

论文组合为

$$r_i=-\alpha\log c_i+\frac1{d_i+\epsilon},\qquad p_i=\frac{L_v}{r_i}.$$

较高 c 与较大 d 都使 r 减小、p 增大：一个探针偏向单独表达能力，另一个偏向当前上下文中的不可替代性。若 d 近零，倒数项会压低 p，即使重复该特征时模型很自信。JSD 可写为 $\tfrac12D_{KL}(a\|m)+\tfrac12D_{KL}(b\|m)$，$m=(a+b)/2$，避免把两个方向的 KL 直接相加冒充 JSD。（§3.3，PDF第4页的视觉公式已回看原图。）

两次干预都可能偏离真实图像表示分布，语言先验也可能产生高 c。它们是带任务上下文的启发式，不能证明该 token 在任意问题下都重要。每图约需 $2N_v$ 次探针前向，另有参考/attention 前向；并行分批能减少调用次数，不能取消计算量。论文称小校准集使开销可接受，但没有给出完整探针校准时间表。

## 3. 从统计到量化产物，再到推理

论文默认用256张随机 MSCOCO 图像及对应描述校准，权重组长128，$\alpha=1.5,L_t=1,L_v=0.1$；每层按平均激活绝对值选最高1%的通道为离群集合 $\mathcal J$。（§4.1、附录 A。）

整体过程是先在浮点参考上收集重要性，再逐层收集输入统计、按加权重构量化权重，并把当前层输出交给下一层。论文式4–5用组内二次目标和组间补偿描述求解意图；公开实现实际调用带阻尼的 GPTQ 逆 Hessian Cholesky 顺序舍入，不能称为精确枚举求得式4的组内最优。二阶补偿的约束与推导见[层重构](../theory/layer-reconstruction-second-order-compensation.md)。

对 token 激活 $x_i\in\mathbb R^{d_i}$，令 $x_i^H=x_i\odot\mathbf1_{\mathcal J}$、$x_i^L=x_i\odot(1-\mathbf1_{\mathcal J})$：两者都保留原通道维度，另一组位置补零，所以可以相加。代码也可取出两组子向量分别量化，再写回原通道；不能把长度不同的子向量直接相加。两组使用相同激活位宽 $b_A$，分别计算每 token 的动态尺度

$$\Delta_i^S=\frac{\max_{j\in S}|x_{i,j}|}{2^{b_A-1}-1},\qquad
\widehat x_i=Q(x_i^H;\Delta_i^H)+Q(x_i^L;\Delta_i^L),\quad S\in\{H,L\}.$$

$Q$ 是舍入、截断至有符号整数范围后乘回尺度。离群集合固定，尺度随输入变化；离群通道仍为 $b_A$ bit，没有额外 FP16 旁路。例如一组最大值100、其余最大值1时，单一 INT8 步长约0.787，拆组后普通通道步长约0.00787。这是量化分辨率的教学计算，不是模型精度实验。（式6–7。）

固定代码额外包含以下契约，不能直接套用论文默认：

| 环节 | 固定代码的实际行为 |
| --- | --- |
| 模态归一化 | `fixed_modality_weights` 将文字因子 RMS 归为1、视觉归为 $\sqrt{0.1}$（默认scale均为1）；视觉/文字**每位置平均平方系数比**为0.1，总贡献仍取决于位置数及误差 |
| 探针参数 | `impquant_alpha=0.1`、JSD epsilon为0.01；不等于附录的α=1.5 |
| 校准数量 | CLI缺省 `n_samples=128`，论文统一使用256；README示例没有覆盖该值 |
| 通道缩放 | 搜索输入尺度 S，使用 $W'=WS,X'=S^{-1}X,H'=S^{-1}HS^{-1}$ 后调用 GPTQ；缓存保存量化后的 W′、S和离群mask |
| 层间传播 | 校准中将权重除回S后传播输出，未在此路径插入完整 A8 激活量化；离群mask由缩放前统计选取 |
| 推理前向 | `apply_impquant` 检查缓存格式/位宽/组长，替换为 `ImpQuantLinear`；输入除S，激活分组QDQ，再用浮点权重调用 `F.linear` |

这里的RMS范围是**整个校准集的全部有效位置**：文字与视觉分别统计，所有图像合在一起，只计算一次模态缩放，随后各层复用这份token权重；不是逐图或逐层各归一化。代码先以 $L_t=L_v=1$ 计算原始因子，再按两类全局RMS缩放。第2节“d小压低p”描述原始因子：同一模态内，跨图与图内的相对比值仍保留；若全部视觉原始因子共同缩小同一倍数，这个公共倍数会被RMS归一化抵消。因此代码保护的是全局固定模态强度下的相对重要性，不保留所有视觉位置一起降低的绝对置信尺度。（`_collect_global_token_importance`、`fixed_modality_weights`。）

核读位置为 `weight_quant.py`、`modality_weights.py`、`pre_quant.py::run_impquant_weight_importance`、`gptq/quantizer.py::fasterquant`、`activation_quant.py` 和 `quantizer.py`。当前入口没有展示整数权重打包与原生 W4A8 GEMM，因而源码可支持算法的浮点模拟解释，不能独立复建论文的 A100 原生速度。

## 4. 冗余与曲率之间需要额外假设

论文命题3.1用线性预测残差协方差 $\Sigma_{i\mid-i}=\Sigma_{ii}-\Sigma_{i,-i}\Sigma_{-i,-i}^{-1}\Sigma_{-i,i}$ 的 trace $\xi_i$ 表示新信息量，主张某类残差方向满足 $v^\top H_{task}v\le C\xi_i$。附录 B 依赖经验 Fisher 近似、任务曲率与数据协方差谱对齐，以及**扰动确实沿低方差残差方向**；它没有从两种探针推出最佳 p，也没有推出任意量化误差都安全。

这里的 Schur 补一般是**最佳线性预测的残差协方差**，只有联合高斯等条件下才直接等同于普通条件协方差。更要避免把它当成单独扰动 token i 的边际方差界。教学反例：$h_1=z+\varepsilon u,h_2=z$，z、u独立且方差1，则残差方差为 $\varepsilon^2$，但只沿 $v=(1,0)$ 扰动的边际方差为 $1+\varepsilon^2$。附录式14若从局部残差特征向量直接跳到这个完整空间 v，并不能成立。需要说明残差坐标怎样嵌回全空间，或额外限制扰动方向。

因此本页保留该理论的动机与条件，不将其当作“冗余 token 上的一切量化误差代价都小”的证明。任务 Hessian、模型 Fisher 与重构 Gram 的差别见[曲率加权误差](../theory/curvature-weighted-quantization-error.md)。

## 5. 作者的质量与速度证据分别支持什么

主表覆盖 LLaVA-OneVision-7B、Qwen2.5-VL-7B、InternVL2-8B，W3A16及W4A8，六个VQA指标按作者表内百分制平均。Qwen2.5-VL-7B 的 FP16平均76.61，W3A16的MBQ为72.64、ImpQuant为74.38；W4A8的RTN为69.77、ImpQuant为73.85。两种位宽设置及其基线各自比较，不互相归因。（表2。）

W4A8消融中完整方案平均73.85，去掉重要性为71.38，去掉离群拆组为73.33；这支持两部分在该模型/协议下的增量。POPE测的是物体存在问答，量化有时优于浮点，不能写成量化必然加重幻觉；例如Qwen W3A16的ImpQuant平均Acc为87.84，而SmoothQuant的F1 86.53高于ImpQuant 86.48，不能声称所有指标全胜。（表3–4。）

作者在 A100、Qwen2.5-VL-7B 的 W4A8 **decode TPOT**中报告：batch1，FP16 45.2 ms/token、RTN 30.7、ImpQuant 31.1；相对FP16约1.45倍，较RTN约多1.30%。batch4为62.4/42.1/42.4。未给这张表的完整输入/输出长度和部署内核版本，不能解释成整次图像问答时延、任意batch收益或本库复现。（§4.4、表5。）

拆分两组并不增加非零元素总数，但若实现为两次稠密矩阵乘法，硬件不会自动省掉补零工作；需要切分、融合和匹配内核才可能实现论文的MAC论述。离线探针成本、在线量化成本与完整服务收益须分别计量。

## 来源身份

- ImpQuant: Fine-Grained Importance-Aware Quantization for Large Vision-Language Models，ICML 2026 / PMLR 306，zhou26c；`https://proceedings.mlr.press/v306/zhou26c.html`。
- Ulricall/ImpQuant，commit `863751e6d5066dc6fdb1a974d25fee02efe5ebc8`；`https://github.com/Ulricall/ImpQuant/tree/863751e6d5066dc6fdb1a974d25fee02efe5ebc8`。
