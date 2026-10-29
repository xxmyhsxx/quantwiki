---
title: GridS：用可微连续采样压缩 VLA 视觉输入
type: method
tags:
  - vla
  - token-pruning
  - training
sources:
  - raw/papers/2026-10-29/grid-sampler
  - raw/repositories/2026-10-29/grid-sampler
updated: 2026-10-30
---

# GridS：用可微连续采样压缩 VLA 视觉输入

GridS（Differentiable Grid Sampler）在视觉编码器与VLA的语言/动作Transformer之间，学习少量连续采样坐标，用双线性插值生成短视觉序列。它不只选原patch的子集，而是构造新的特征；训练通过动作损失把采样位置调整到有助于控制的区域，推理时按固定数量采样。

本页依据 ICML 2026／PMLR 306 正式版 §3–4、附录 G–J及相关实验设置，核读作者 commit `11d58d7252dca16422d77428ebed7cc86310a177` 的 OpenPI `models/grid.py`、`pi0.py`和LeRobot `active_token_sampler.py`、SmolVLA接入。没有训练、机器人运行或GPU计时；其他机器人、全部配置和外部依赖未全核。

## 1. 从全图摘要预测固定数量的坐标

完整视觉编码器先输出 $T\in\mathbb R^{H\times W\times C}$。全局平均池化得到图像摘要 $z\in\mathbb R^C$，再由MLP输出 $K$对归一化坐标：

$$z=\frac1{HW}\sum_{i,j}T_{ij},\qquad P=\sigma(\operatorname{MLP}(z))\in[0,1]^{K\times2}.$$

$K$ 是训练/模型配置给定的预算，不按当前图像复杂度自动变长；两路相机各取16点时是 $2\times16$ 个视觉位置，不能把“每视图16”直接当作整请求16。少量坐标可以集中在接触点或边缘，但没有强制不同采样点分离，也没有逐区域覆盖约束。

论文称它task-aware，指动作任务的训练损失指导采样。已读两个实现的坐标预测器都只接收当前图像特征的池化值，**不直接接收当前语言指令、机器人state或动作query**；语言随后才拼入下游模型。同一视觉特征输入下，切换指令不会单独改变这一步的坐标。训练后的视觉编码器和后续策略可以学习任务相关信息，这与逐问题条件化是两回事。

## 2. 双线性插值怎样让动作误差移动坐标

对归一化点 $(u,v)$，OpenPI主实现映为特征格坐标 $x=u(W-1),y=v(H-1)$。令 $x_0=\lfloor x\rfloor,y_0=\lfloor y\rfloor$，格内偏移为 $\alpha=x-x_0,\beta=y-y_0$。用 $T_{00},T_{10},T_{01},T_{11}$ 表示四邻格的**特征向量**，则

$$F(x,y)=(1-\alpha)(1-\beta)T_{00}+\alpha(1-\beta)T_{10}
+(1-\alpha)\beta T_{01}+\alpha\beta T_{11}.$$

论文式3的 $P_k$ 在这里指邻点承载的特征，不是把二维坐标直接相加得到 $C$ 维token。四权重非负、和为1。格内部有

$$\frac{\partial F}{\partial x}=(1-\beta)(T_{10}-T_{00})+\beta(T_{11}-T_{01}).$$

动作损失的 $\partial\mathcal L/\partial F$ 与该差分相乘，再沿坐标MLP反传，因此模型能学习向哪个方向采样；这不是显式提供目标接触点标签。插值是分段可微，格边界处需要实现的梯度约定，不能把floor索引称为处处光滑。四邻特征相同时，上式梯度为零，插值本身不给坐标提供移动方向。

在教学标量格 $T_{00}=0,T_{10}=2,T_{01}=4,T_{11}=6$ 上，$(\alpha,\beta)=(0.25,0.5)$ 得到 $F=2.5$，$\partial F/\partial x=2$；若后续损失希望 $F$ 变大，梯度下降可推动 $x$ 增大。这解释了连续坐标如何参与学习，不是机器人实测。

连续采样减轻了“只能选整数patch中心”的限制，但不能创造编码器没有编码的亚patch像素信息，也不能保证凸组合仍精确保留接触边界。ViT输出可能已经汇集全图上下文；一个位置的向量不应理解成只包含该patch的原像素。

## 3. 几何编码和下游接口

采样打破了原规则格顺序，故再加入坐标编码：

$$T_k^{spa}=F(P_k)+\operatorname{CoordMLP}(P_k).$$

它告诉下游模型新特征来自哪个位置，与语言Transformer的一维序列位置职责不同。输出保持预测器的 $K$ 个槽顺序，无需把它解释成原patch索引；然后拼接语言及动作所需的输入和mask。OpenPI `Pi0.embed_prefix`先逐相机运行完整图像encoder，再reshape、调用sampler，更新有效图像mask长度，再加语言；SmolVLA `embed_prefix`采用相同接入位置并在之后缩放嵌入。dense视觉encoder工作没有因此省掉。

OpenPI坐标MLP为 $C\to512\to2K$，坐标编码为 $2\to256\to C$；主调用 `noise=False`。LeRobot路径先把 $[0,1]$ 坐标映到 $[-1,1]$，调用 `F.grid_sample(..., align_corners=False, mode="bilinear")`，默认零padding。它对应 $x=uW-0.5$，与OpenPI的 $u(W-1)$ **不是同一种边缘坐标约定**；接近边缘时可能混入padding。OpenPI手工采样未显式夹紧 $x_1,y_1$，端点的索引行为还依赖JAX。这里没有运行边缘样本，不能宣称两框架在所有坐标下等价。

训练只使用原动作任务损失，联合微调采样器和策略，不增加真值attention或坐标监督。最近邻舍入在格内对坐标的梯度为零，因此不能直接提供上述移动信号；附录 H用最近邻替代后成功率下降4.1个百分点、移除坐标编码下降3.6个百分点，是作者在所测LIBERO设置下的消融，不是所有动作模型的定理。

## 4. 性能、覆盖和泛化的实际含义

表1在LIBERO、单RTX Pro6000、32语言token的口径下，$\pi_0$从256→16视觉token时，FLOPs为216.01→51.65G，平均成功率94.4→96.0；表中Time为8.17→6.05秒，按任务完成时长统计。§4.3.2另测每动作chunk推理，batch1仅约1.2倍，batch128约3.2倍；任务完成秒数不能直接当作单次模型调用时延。16/256=6.25%是视觉长度比，完整计算仍约23.9%，也不能称为只需6.25%的完整模型计算。

真实SO100、SmolVLA、RTX3090实验另有条件。表3的叠方块消融中，$K=4/8/16/32$成功率为0/28.5/61.9/19.0%，OOD为0/19.1/38.1/0%。这支持预算需要与任务和训练相匹配；“更少点必然更泛化”不成立。附录 G单token在LIBERO接近dense成功率的结果，也不能证明已学得因果物理机制或适用于真实机器人的精细接触。

附录 I的retention map定义为每个dense特征与所有采样特征的最大余弦相似度。高分只说明在该特征度量中有相似代表，不保证同一空间区域被采到、信息可逆或动作正确。位置编码、特征相似和任务成功应分开判断。

与 [FastVLA](fastvla.md) 按历史集中度调整每次动作预测的视觉名额不同，GridS学习连续特征位置但保持配置给定的 $K$；与 [UHR-BAT](uhr-bat.md) 的区域均值摘要相比，它的插值只用每个点的邻格，且坐标由任务训练得到。几种输出语义见 [VLM压缩接口](../fundamentals/model/vision-language-model-tokens-and-quantization.md)。

## 来源身份

- See What Matters: Differentiable Grid Sample Pruning for Generalizable Vision-Language-Action Model，ICML 2026／PMLR 306，feng26x；`https://proceedings.mlr.press/v306/feng26x.html`。
- Fediory/Grid-Sampler，commit `11d58d7252dca16422d77428ebed7cc86310a177`；`https://github.com/Fediory/Grid-Sampler/tree/11d58d7252dca16422d77428ebed7cc86310a177`。
