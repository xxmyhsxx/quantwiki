---
title: CLIP量化的准确率、校准、OOD与分布变化评测
type: source
tags:
  - vlm
  - evaluation
  - reliability
  - ptq
  - qat
sources:
  - raw/papers/2026-10-29/vlm-quantization-reliability
  - raw/repositories/2026-10-29/vlm-quantization-reliability
updated: 2026-10-30
---

# CLIP量化的准确率、校准、OOD与分布变化评测

Less Precise Can Be More Reliable 评测 CLIP 等模型量化后能否维持分类、置信度和分布外识别能力。它的核心结果是：这些能力不会同步变化；某些配置的噪声鲁棒性与校准变好，面对自然风格变化或伪相关却可能变差。作者以特征谱分析和截断干预解释这种取舍，而非提出一个适用于所有VLM的量化算法。

本页依据ICML 2026 / PMLR 306正式版 bouguerra26a 的主文、附录 A–D、F及相关G节。对象是CLIP、SigLIP、ALIGN、CoCa等**非自回归评测路径**，不是LLaVA或Qwen-VL生成可靠性。作者代码快照 `8d355badade3b56af947cd3a3795b0ad9e725310` 只有“Code coming soon”说明，未取得量化器、全量CSV、TensorRT转换或评测实现；以下实验与设备结果均为作者报告，本库未复现。

## 1. 实际改变了哪部分模型

零样本分类先把图像编码成向量，与类别提示的文本向量比较相似度，再以训练好的logit scale产生概率。量化可以改变图像表示、文本表示或两者，也可能使原logit scale不再适合新分布。固定类别词表时可以预计算文本向量，所以论文区分仅视觉量化和图文联合量化；动态提示下则不能无条件复用同一文本缓存。（§3.1。）

研究包括10个预训练checkpoint、16种策略，位宽为W8A8/W6A8/W4A8。PTQ含MinMax、SmoothQuant、IGQ-ViT、QwT、APQ-ViT、QuaRot、Outlier Suppression及Q-VLM；训练策略含STE/LSQ、对比蒸馏与对比加特征MSE、QAT-LoRA和Q-ViT等变体。本文使用的移植配置和其他Wiki原方法实现不是自动等同的。（§3.1。）

附录 C明确包括attention内的线性层及卷积，**最后的encoder投影层例外**；“全线性层量化”不能理解成每个参数、所有算子与输出均转整数。主研究使用fake quantization：round/clip再反量化成浮点运行，模拟数值误差；并不提供这些配置的原生低比特速度。每种代理场景用CC3M、YFCC或SBU的1000图文对，AdamW模型学习率 $10^{-6}$、LSQ步长学习率 $10^{-4}$；量化后的logit tuning另调比例，骨干固定。完整逐方法scale粒度、训练步数、prompt与边界参数未随实现取得。（附录 C.2、G.3、G.6。）

附录 C.5按10×3位宽×2范围×3seed×3代理集×16策略列出8640个模型状态，并按每状态约82种评估说明约708,480次评测。它是同一checkpoint跨数据、评分器和设置的组合数，不是70万个独立训练模型或独立统计样本；原始清单未公开取得，不能逐项确认总量。H200集群约12,000 GPU小时是作者报告，不是本库投入。

## 2. 五类判断要分别保留分母

| 问题 | 指标和数据 | 不能据此替代什么 |
| --- | --- | --- |
| 同分布是否答对 | 零样本Top-1；ImageNet等分类集 | 校准或拒识能力 |
| 概率是否符合正确率 | ECE、可靠性图；固定分箱与同一数据协议 | 错误排序、选择性覆盖率 |
| ID/OOD能否分开 | AUROC、FPR95；9组ID/OOD配对与6种评分器 | 已知类Top-1或越狱ASR |
| 输入变化后还是否答对 | ImageNet-A/R/V2/Sketch；severity3的噪声、失焦、亮度与对比度扰动 | 有意小幅对抗攻击 |
| 是否更依赖背景等伪线索 | CounterAnimal自然/反常子集的相对退化 | 任意人群公平性或因果去偏 |

令 $A_f(D),A_q(D)$ 为浮点和量化模型在同一D上的准确率，原文式1定义相对退化

$$\delta_D=\frac{A_f(D)-A_q(D)}{A_f(D)}.$$

正值为退化、负值为改善，不能与直接百分点差混用。OOD的AUROC越高越好，FPR95是在固定检测率工作点看误报，越低越好；六种评分是MSP、Energy、Entropy、MCM、NegLabel、EOE，必须在同一ID/OOD与评分下比较。校准及选择性排序的区别见[模型质量评测](model-quality-evaluation.md)。（§3.2、附录 C.3–4。）

CounterAnimal将自然子集记N、反常子集记C，定义

$$RSG(m)=1-\frac{A_m(C)}{A_m(N)},\quad
\Delta RSG=RSG(q)-RSG(f),\quad
Vuln_{add}=\delta_C-\delta_N.$$

两者均意在判断反常子集是否受损更多，并非两个独立证据。整理者代数展开为

$$\Delta RSG=\frac{A_f(C)}{A_f(N)}\frac{Vuln_{add}}{1-\delta_N},$$

在各分母和基线准确率为正时符号一致，但数值尺度不同。它们是干预后的组间表现指标，不能单凭差值断定某个内部神经元学到了背景。（§3.2、表1。）

## 3. 改善发生在什么配置，哪些结果会反向

图1从6720个W8A8评估工作点展示约40%校准改善、其中7.8%同时改善准确率和校准。这是所筛工作点的比例，不能当作新模型量化后成功的先验概率。图7的鲁棒性汇总进一步只取未变化数据上相对退化小于2%的“成功W8A8”配置；它报告合成扰动相对改善均值8.9%，不包含所有失败配置，也不是8.9个百分点。其聚合缺少可运行结果表，本页不另推算精确加权。（图1、4、7、附录 B/F。）

**校准能改善，但文本量化常使其更脆弱。** 图4在不同方法、预训练来源和视觉/联合范围上显示不同方向，训练及logit tuning可补偿部分尺度不匹配。图5的LAION视觉量化示例在四数据集均值上，ECE为6.9%→QAT后3.1%→调scale后1.1%。1.1%属于选定QAT加后校准轨迹，不能当作全部PTQ结果。正logit scale改变置信度、通常不改变固定logits的Top-1类别，因此校准变化可与准确率脱钩。（§4.2、图4–5。）

**抗合成噪声的改善不外推到自然变化和伪相关。** 图7中自然变化并非每个架构显著退化，存在非显著或不同方向；总体取舍不能写成所有模型必然变好/变坏。CounterAnimal表1的Simple PTQ在W4A8为ΔRSG=12.5±0.6、Vuln=10.3±0.4；Rot+LSQ分别为4.0±0.3和4.4±0.3，仍有代价。W8A8的Rot+LSQ接近零变化，不能外推到4位。（§4.4–5、表1。）

作者还观察PTQ退化与权重dropout敏感性相关r=0.91，并将其解释为参数冗余缓冲；WIT/DFN、LAION等来源及模型容量交互影响量化。预训练数据与架构并非完整交叉的随机实验，不能把相关性写成“已证明数据清洗单独导致可靠性增益”。（§4.1、附录 A。）

## 4. 特征谱怎样连接“去噪”和“丢细节”

这里的谱是样本特征矩阵的SVD谱，按奇异值从大到小排序；后部rank常对应较小方差方向，**不是图像Fourier空间频率**，也不表示每个尾方向一定是噪声。作者把低方差方向更易被量化误差淹没称为“低通滤波”，应保留为特征谱机制解释。（§5、图8–9、附录 D。）

**固定浮点基底检查同一方向受损多少。** 令 $X,X_q\in\mathbb R^{n\times d}$ 为同一样本的浮点/量化倒数第二层视觉特征，μ为浮点均值，$(X-\mu)=U\Sigma V^T$。将两套特征投到同一个原始方向 $v_k$，计算

$$P_S^{(k)}=\frac1n\|(X-\mu)v_k\|^2,\quad
P_E^{(k)}=\frac1n\|(X-X_q)v_k\|^2,\quad
SQNR_k=10\log_{10}\frac{P_S^{(k)}}{P_E^{(k)}+\epsilon}.$$

论文另定义 $\sigma_{q,k}=\|(X_q-\mu)v_k\|/\sqrt n$，并与其记作 $\sigma_{FP32,k}$ 的量作log差。为保持同单位，浮点端应使用方向RMS，即SVD原始奇异值除 $\sqrt n$；原式未明确这一步，缺实现时不能假定数值已闭合。SQNR低表示此方向误差相对原信号大，即使量化特征的能量因噪声增加也可能出现，不应只凭能量变小判断信息损失。固定基底保持原方向身份，不能在此处随量化能量重新排序。（附录 D.1、式2–8；单位说明为整理者核对。）

**重算基底检查量化模型如何重新组织。** 对 $X_q-\mu_q$ 重新SVD得到 $V_q$。对任一模型m，以 $V_{m,I}$ 表示其rank区间I的基向量，送去评分的特征是

$$\tilde x_{m,I}=\mu_m+(x_m-\mu_m)V_{m,I}V_{m,I}^T,\qquad
\ell_{m,I}=\mathcal H_m(\tilde x_{m,I}),\quad p_{m,I}=\operatorname{softmax}(\ell_{m,I}).$$

即**加回该模型自身均值**，不是只送零均值坐标；固定浮点基底的分析则使用浮点μ，不能混同。$\mathcal H_m$ 抽象表示从此层特征到类别logits的原评分器，包括余下投影及与类别文本向量比较、归一化/scale等所需操作。论文称其为“不变的原分类头/zero-shot text projection”，未给所有骨干中这些操作的确切顺序或完整配置，本页不补造实现。rank扫描内保持原评分器不变，也不表示图文联合量化的q与f必有相同文本向量和scale。（附录 D.1–2、式8/10。）

该实验比较各自基底的区间准确率，并另比较前k方向能量占总能量的CDF。此时rank区间只代表各模型自身能量顺序，不保证同一语义方向。图9中低rank准确率/能量占比上升、较后rank辨别能力下降，支持“有限容量向主要方向集中”的解释。（附录 D.2、式9–12。）

**截断干预补充机制证据。** 作者还在FP32特征上做SVD，直接截到8/16/32/64/128/256/512维后按上述公式加回FP32均值，再经不变的 $\mathcal H_f$ 评分。按该干预设计，改变的是重构特征，不是每个rank再训练投影、替换类别文本或调scale；具体归一化接入仍缺源码。作者观察ECE、分类、模糊扰动和CounterAnimal指标随rank变化，在部分范围重现量化的收益与代价，增强尾部特征损失的解释，但不是证明量化等于截断，也不能证明所有配置、所有可靠性变化由此唯一造成。基底从相关评测特征计算，这是诊断干预，不是已校准可直接部署的无泄漏压缩器。（附录 D.3、图11–13。）

一种教学近似是：若某方向误差功率不随原方向方差同比下降，小方差方向的SQNR就更低。该条件能解释观察，不能把真实rounding误差无条件当成独立各向同性噪声。QAT还会改变权重和表示，不能仅凭“加噪声”描述其全部效果。

## 5. 模拟质量与实际TensorRT速度分别举证

主研究以fake quant隔离数值误差。附录G.3通过量化张量取值数检查网格，但“整张量最多256种值”仅适用于共享单一8位网格；每通道多scale的反量化并不受同一总数上限约束。因此该自述检查不能证明所有粒度实现正确。没有代码也无法检查其逐组验证、clip/zero-point和转换一致性。

正式版另有一项实际部署：CLIP ViT-B/32-WIT、仅视觉骨干、文本嵌入预计算、CIFAR-100，RTX4070、CUDA12.4、TensorRT10.5，batch64，100轮预热后用同步CUDA events计1000批，10seed。INT8使用LSQ训练尺度与显式Q/DQ转换。（§6、附录 G.5。）

| 作者部署 | CIFAR-100准确率 | 批时延 | 视觉骨干大小 |
| --- | ---: | ---: | ---: |
| PyTorch FP32 | 64.47 | 120.89 ms | 302.1 MB |
| TensorRT FP16 | 64.43±0.05 | 22.70 ms | 178.7 MB |
| TensorRT INT8（LSQ） | 66.30±0.39 | 15.66 ms | 118.4 MB |

相对PyTorch FP32的7.72倍含执行框架变化；相同TensorRT的FP16→INT8约1.45倍，更接近此表的精度部署对照，但仍含QAT与引擎优化差异。表中size是视觉骨干，不是峰值显存或完整图文模型。模糊实验以各自干净分数为基准看下降量，INT8少降2.21–4.92个百分点；不是整套OOD与伪相关的设备实测。（表2–3。）

论文称完整转换脚本随代码发布，但已收固定仓库只有占位README，故发布主张与实际取得范围必须并列保留。本页不把70万模拟工作点升级成70万原生引擎验证，也不从该项LSQ部署推断Rot+LSQ或其他架构同速。生成式VLM的另一路可靠性证据见[量化与选择性预测](../theory/quantization-reliability-and-selective-prediction.md)，其答案概率和弃答协议不能直接用本页CLIP分类分数替代。

## 来源身份

- Less Precise Can Be More Reliable: A Systematic Evaluation of Quantization’s Impact on VLMs Beyond Accuracy，ICML 2026 / PMLR 306，bouguerra26a；`https://proceedings.mlr.press/v306/bouguerra26a.html`。
- CEA-LIST/less-precise-more-reliable-vlms，占位快照commit `8d355badade3b56af947cd3a3795b0ad9e725310`；`https://github.com/CEA-LIST/less-precise-more-reliable-vlms/tree/8d355badade3b56af947cd3a3795b0ad9e725310`。
