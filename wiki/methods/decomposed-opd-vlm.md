---
title: VGS：在学生生成前缀上增强视觉蒸馏并保护语言先验
type: method
tags:
  - vlm
  - distillation
  - visual-grounding
  - training
sources:
  - raw/papers/2026-10-29/decomposed-opd-vlm
  - raw/repositories/2026-10-29/decomposed-opd-vlm
updated: 2026-10-30
---

# VGS：在学生生成前缀上增强视觉蒸馏并保护语言先验

Decomposed On-Policy Distillation 将视觉语言蒸馏中的“匹配教师语言偏好”与“匹配图像带来的分布变化”分开讨论。其 Visual Gradient Steering（VGS）在标准蒸馏上增加视觉目标，再保护容易发生梯度冲突的位置，帮助较小学生利用视觉证据推理。它改的是训练目标和更新方向，不是权重位宽、token预算或推理架构。

本页依据 ICML 2026 / PMLR 306 正式版 yoon26f 的§2–9、附录 A–E和必要表图。作者固定仓库 commit `1c7936c2f7b6a7923ff5b1531f78fe2010b15b33` 只有一行 `# Decomposed_OPD`，没有算法实现；下述流程是论文层面的解释，不能称已核trainer。本库没有训练或运行模型。

## 1. On-policy与KL方向是两条不同选择

On-policy指前缀由当前学生生成，教师在学生实际访问的位置提供监督；off-policy可用数据回复或教师生成的前缀。KL方向则决定在**同一前缀**下怎样比较两个词表分布。两者可以组合，不能把“学生前缀”直接等同于reverse KL。（§2.1。）

给定图像I、提示x，从多模态学生 $p_S(\cdot\mid I,x)$ 采样一条回复τ。对每个共同前缀 $c_t=(x,\tau_{<t})$，计算四个完整词表分布：

$$p_I=p_S(\cdot\mid I,c_t),\quad p_0=p_S(\cdot\mid c_t),\quad
q_I=q_T(\cdot\mid I,c_t),\quad q_0=q_T(\cdot\mid c_t).$$

下标0指同一段学生已生成文字下不提供图像，并非另外采样一条text-only回复。该前缀可能已经叙述视觉细节，所以无图分布仍能利用此前写下的信息；不能把它当完全没有视觉信息的因果干预。

标准局部项为 $\ell_{std,t}=D_{KL}(p_I\|q_I)$，语言项为 $\ell_{lang,t}=D_{KL}(p_0\|q_0)$；轨迹内按回复长度平均，外层期望都在同一多模态学生采样分布上。后者不会把训练数据自动换成纯文本。（式2–7。）

## 2. 用教师的有图/无图比值构造视觉目标

Bayes恒等式在拥有一致联合分布时给出

$$\log p(\tau\mid I,x)=\log p(\tau\mid x)+\log p(I\mid\tau,x)-\log p(I\mid x).$$

论文据此将教师的视觉信息增益写成有图与无图log概率差，再与学生自己的语言先验组合。对一个固定前缀，其可计算形式为

$$q^*(v)=\frac{p_0(v)q_I(v)/q_0(v)}{Z},\qquad
Z=\sum_v p_0(v)q_I(v)/q_0(v),$$
$$q^*=\operatorname{softmax}(\log p_0+\log q_I-\log q_0),\qquad
\ell_{vis,t}=D_{KL}(p_I\|q^*).$$

需要词表及token身份一致、同一前缀、有正概率支持；数值实现还需稳定的log-space计算。$q_I/q_0$强调教师看到图后相对语言先验增强的词，而p0保留学生自己的语言基底。若 $p_0=q_0$，则 $q^*=q_I$；若 $q_I=q_0$，则 $q^*=p_0$。后一情形只说明教师不因图改变，**不保证学生有图分布已经等于p0或视觉loss为零**。（式8–11；归一化与边界展开为整理者推导。）

Bayes恒等式约束同一个模型的概率关系；把教师的比值移植到学生p0上，是论文**跨模型构造训练目标的设计选择**。它把教师的相对视觉响应视为可迁移信号，并没有由Bayes推出该组合必然更接近真实答案。教师视觉响应错误、师生语言支持或能力差异过大时，这个迁移前提可能失效；实验只能支持所测配方中的效果。

这里“分解”不能写成 $L_{std}=L_{lang}+L_{vis}$ 的普遍恒等式。概率的log比值可分解，但上述KL分别按pI与p0取期望，且视觉目标有新的Z；权重和归一化并不消失。论文的几何“折中”是所测模型的梯度现象，不是任意分布、参数化下的严格等分角定理。

此外，每步归一化的乘比目标是论文采用的自回归构造；不能仅由序列级Bayes式推出它等于某个全序列乘比后验的全部条件分布。缺少未来后缀归一化的说明时，两者应分开。所谓视觉信息增益反映模型分布响应，也不直接证明真实感知正确或因果归因。

## 3. 为什么增强视觉项还需要语言保护

论文用教师的 Visual Dependency Score（VDS）衡量每个位置看到图后改变多少：

$$VDS_t=D_{KL}(q_I\|q_0).$$

作者按VDS分十个等频bin观察梯度：低依赖时语言/视觉方向夹角约60°，最高依赖时约92°，标准目标距视觉方向仍约42°。这是固定验证设置中的统计观察，不是每个位置必然正交。高VDS也可能来自教师看错图后强烈改变预测，不能直接当可靠性权重。（§3.2、图3。）

主方法使用固定γ增强全部位置的视觉项，再仅对高VDS位置保护语言：

$$\ell_{LP}(\tau)=\frac1{|\tau|}\sum_t\mathbf1[VDS_t>Q_{0.7}]
D_{KL}(p_0\|q_0),$$
$$L_{VGS-LP}=\kappa\ E_{\tau\sim p_S(\cdot\mid I,x)}
\left[\ell_{std}(\tau)+\gamma\ell_{vis}(\tau)+\lambda\ell_{LP}(\tau)\right].$$

$Q_{0.7}$ 是VDS的70%分位数。LP保留按**全回复长度**归约的高依赖语言loss，没有再除选中位置数；因此它的整体强度同时取决于选中比例和λ。论文主设置γ=2、λ=0.01。高VDS不只决定视觉项是否存在，而是决定LP位置；附录E按VDS三档分配γ是另一实验，不能混入主方法。（式13、16–18、25。）

κ原意是用 $\|g_{std}\|/\|g_{std}+\gamma g_{vis}\|$ 控制梯度幅度。实际为避免每步算norm，2B固定0.41、4B固定0.36，依据附录A中的稳定比率观察。它不保证每一步相同norm；原分母也未包含新增LP，AdamW的预条件与weight decay还会改变最终参数步长，不能称“实际参数更新长度完全不变”。（式15、§5.2、附录A。）

## 4. 从rollout到更新，论文还缺哪些执行契约

可以从正文确认的顺序是：在多模态问题上采样学生τ；在同一τ的前缀上求四份分布；构造q*、VDS及高依赖位置；归约标准/视觉/语言保护项；按κ缩放后更新学生，再用更新后的学生收集下一批前缀。教师冻结。语言目标只用于训练，推理只运行训练后的多模态学生。（图2、§4–5。）

但以下选择会改变梯度或实际数据，论文与占位仓库没有闭合，不能凭常见OPD实现补齐：

- q*包含学生p0，未明确构造目标时是否stop-gradient；保留或停止这条梯度会改变视觉loss对无图分支的作用。
- 外层学生采样期望怎样求梯度，是否把离散rollout视作固定、是否加score-function项，以及KL的完整词表/截断实现，未给匹配代码。
- 移除图像后如何保持共同文字前缀、位置与mask对应，VDS分位数在单回复、batch还是更大集合中统计，未给可执行约定。
- κ是否只作分离出的标量、对数概率稳定化、长度/EOS/padding mask和分布式归约，尚未核到实现。

这些缺口限制精确复建、梯度角度的独立复核与数值对齐；不妨碍理解四分布构造和作者要增强哪类训练信号。没有实际源码时，不能提供一套自定的trainer并称为作者实现。

## 5. 质量、抽样口径与训练成本

作者先在Vision-SR1-47K上用GRPO训练Qwen3-VL-8B-Instruct教师2 epochs，再蒸馏2B/4B学生1 epoch，视觉编码器不冻结。报告TRL、8×A100 80GB、AdamW学习率 $10^{-6}$、global batch512、rollout温度1/top-p1、输入上限16384、回复上限2048。（附录B表3–4。）

七个评测包括MMMU-Pro四选项、LogicVista、MathVerse的VD/VO、VisualPuzzles、MathVision、VlmsAreBlind。表1中2B平均greedy准确率为标准43.74、VGS46.10；4B为56.64、58.12（均按作者印刷汇总）。**Acc@16是温度1的16次独立生成平均准确率**，不是至少答对一次的pass@16，也不是多数票。（§6、表1。）

原表仍有数值差异需保留：4B七项VGS显示值平均约58.19，不等于印刷58.12；汇总58.12−56.64为1.48个百分点，也不等于Improvement列1.56。2B MMMU-Pro显示48.07−45.83为2.24，Improvement列却写2.14。这些差异已回看PDF第6页，不是文本抽取造成；本页不静默修正作者结果或据此精确排名。4B VisualPuzzles还从40.75降到40.31，主表不支持“所有项目都提高”。

附录C报告VGS每训练步约为标准OPD的1.375倍，增量主要来自无图前向，不是推理慢/快1.375倍。还需计教师GRPO、学生rollout、四分布求值和学生反向；附录没有给本库可重现的绝对计时管线。与GRPO联合的表2支持所测平均收益，仍有单项下降，不能声称语言保护对任意任务提供不退化保证。

部署时只用小学生，节省可来自8B→2B/4B，但论文这项训练机制没有降低权重位宽或证明同一学生每token内核加速。推理收益须另测相同长度、batch、硬件和后端。

## 来源身份

- Decomposed On-Policy Distillation for Vision-Language Reasoning: Steering Gradients for Visual Grounding，ICML 2026 / PMLR 306，yoon26f；`https://proceedings.mlr.press/v306/yoon26f.html`。
- hee-suk-yoon/Decomposed_OPD，commit `1c7936c2f7b6a7923ff5b1531f78fe2010b15b33`，仅占位README；`https://github.com/hee-suk-yoon/Decomposed_OPD/tree/1c7936c2f7b6a7923ff5b1531f78fe2010b15b33`。
