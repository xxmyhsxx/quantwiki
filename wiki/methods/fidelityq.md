---
title: FidelityQ：两位镜像标量表示与预测分歧驱动的恢复
type: method
tags:
  - ptq
  - weight-quantization
  - calibration
  - reconstruction
sources:
  - raw/papers/2026-10-20/fidelityq
updated: 2026-10-26
---

# FidelityQ：两位镜像标量表示与预测分歧驱动的恢复

FidelityQ 在两位权重量化中连接两个问题：四个重构值怎样适配权重分布并保持规则解码；量化后哪些输入上的预测改变最大，值得投入有限恢复数据。IAC 先拟合每行两对镜像码点，将其编码为两个符号平面；KIC 再按教师与量化模型的预测分歧挑选完整序列，只调整每行的两个重构幅值。

两阶段共用同一表示。IAC 量化后不保存完整浮点权重用于推理，KIC 也不更新原始权重或重新选码。本文依据 arXiv:2610.14934v1 的主文、理论、算法和部署附录。归档的公开仓库仍只提供说明与图示，未取得可执行作者量化实现；所有质量和性能数字均为论文报告。

## 1. 先改变分布，再拟合四个标量值

采用行 token 约定，$X\in\mathbb R^{N\times d}$、$W\in\mathbb R^{m\times d}$，输出为 $XW^\top$。随机带符号 Hadamard 变换 $Q$ 同时作用于 $X'=XQ$、$W'=WQ$，保持 $X'(W')^\top=XW^\top$。离群能量在坐标之间重新分配，便于使用少量标量码点；模型接入仍须满足[正交变换的等价条件](../theory/orthogonal-rotation-and-hadamard-quantization.md)。（§3.2，IAC Stage 1。）

论文用中心高斯分布作参考：在固定方差的连续分布中，它的微分熵最大，四级 MMSE 标量解为两对非零镜像值。这个参考不证明每一行经过一次随机旋转都严格高斯、均值精确为零或坐标相互独立。附录还区分了符号放在 Hadamard 左/右时行均值的方差；随机期望为零不能当作每个固定样本为零。（附录 A，Source centering。）

IAC 对每条变换后权重行拟合 $0<m_{1,r}<m_{2,r}$，使用集合 $\mathcal C_r=\{-m_{2,r},-m_{1,r},m_{1,r},m_{2,r}\}$：

$$
\min_{0<m_1<m_2}\frac1d\sum_j\min_{c\in\{\pm m_1,\pm m_2\}}(w'_{rj}-c)^2.
$$

实际通过交替迭代求解：先按最近码点分配权重，再将内/外两组幅值分别更新为所分配权重绝对值的均值。这是在镜像四点家族内拟合经验分布；交替迭代不保证任意经验行的全局最优，非对称经验分布的无约束四点最优也未必在此家族内。（§3.2，Stage 2。）

## 2. 四个非均匀值怎样由两个符号平面精确表示

令每行共享两个幅度

$$a_{1,r}=\frac{m_{2,r}+m_{1,r}}2,\qquad a_{2,r}=\frac{m_{2,r}-m_{1,r}}2.$$

取 $S_1,S_2\in\{-1,+1\}^{m\times d}$，则

$$\widehat W'=\operatorname{diag}(a_1)S_1+\operatorname{diag}(a_2)S_2.$$

四种符号组合恰好得到 $\{\pm m_1,\pm m_2\}$。例如 $m_1=0.5,m_2=1.5$，得到 $a_1=1,a_2=0.5$：$(+,+)$ 为 1.5，$(+,-)$ 为 0.5，$(-,+)$ 为 -0.5，$(-,-)$ 为 -1.5。每个权重保存两个符号位，每行另存两个幅度。（§3.2，Stage 3；附录 A 的表示命题。）

相应线性计算可展开为

$$
X'(\widehat W')^\top
=(X'S_1^\top)\operatorname{diag}(a_1)
+(X'S_2^\top)\operatorname{diag}(a_2).
$$

两个幅度在行内共享，因此可以提出点积；解码保留规则算术结构，无需逐元素索引任意码本。这种转换在实数算术下不增加重构误差，仍有最初的量化误差，以及幅度存储、点积和合并的有限精度误差。它不表示模型计算整体无损。

若两个幅度都存 FP16，线性权重的理想平均存储为 $2+32/d$ bit/weight；$d=4096$ 时约 2.0078 bit。它不含 embedding/head、对齐、在线变换和缓存。与[低比特表示设计](../research/low-bit-representation-design.md)中的任意码本相比，FidelityQ 限定了码点家族，从而允许两路算术解码；两位码本编号本身并不能保证这种结构。

## 3. 拟合码点、顺序补偿和恢复的先后关系

算法 1 的流程是先装入 QuaRot 式离线/在线变换，再按层推进：对变换后的原始行拟合幅值，固定幅值，用 GPTAQ 顺序赋码并补偿剩余坐标，最后把实际选码转成符号平面。之后启用目标位宽的激活与 KV 量化，得到供 KIC 评分的学生模型。不能把初始最近分配直接当成顺序补偿后的最终码。（附录 B，算法 1。）

拟合与顺序补偿使用不同对象。前一节拟合的是原始变换权重 $w'$；补偿到第 $j$ 列时，面对的是已经调整过的 $\widetilde w_{rj}$。附录 A 对固定输入二阶矩、固定顺序且剩余坐标连续最优的二次重构给出

$$\ell_r=\sum_j d_je_{rj}^2,\qquad e_{rj}=\widetilde w_{rj}-q_{rj},\quad d_j>0,$$

其中 $q_{rj}$ 在此表示重构值，$d_j$ 由剩余输入度量的逆对角决定。它与[因果反馈中的瞬时误差](error-feedback-quantizer-design.md)相接，但符号 $q$ 的含义不同。

整理加权和可得 $\ell_r=\bar d\sum_je_{rj}^2+d\operatorname{Cov}_j(d_j,e_{rj}^2)$。敏感度较均匀时，加权与未加权的顺序残差更接近；这不证明在补偿前拟合 $w'$ 的目标精确最小化补偿后的 $\ell_r$。GPTAQ 还处理浮点/量化层输入差异，完整调用不能只用上述固定输入恒等式概括。（附录 A，Sequential sensitivity decomposition；重构背景见[二阶补偿](../theory/layer-reconstruction-second-order-compensation.md)。）

## 4. KIC 如何找出预测变化集中的完整序列

教师 $f$ 和 IAC 学生 $\widehat f$ 在同一候选序列前缀上给出 next-token 分布。对每个位置取教师概率最大的 512 个 token ID，并分别把教师和学生分布限制、重新归一化到这同一支持集，得到 $\widetilde p_f,\widetilde p_{\widehat f}$。位置损伤为

$$d_t(x)=\operatorname{KL}(\widetilde p_f(\cdot\mid x_{<t})\|\widetilde p_{\widehat f}(\cdot\mid x_{<t})).$$

对一条序列，取 $d_t$ 位于最高四分位的集合 $\mathcal T_{0.25}(x)$，以这些位置的均值评分：

$$s(x)=\frac1{|\mathcal T_{0.25}(x)|}\sum_{t\in\mathcal T_{0.25}(x)}d_t(x).$$

按 $s$ 选择最高分的 $K$ 条**完整序列**，并在完整序列上恢复；尾部位置用于评分，没有被剪成孤立训练 token。这样保留前缀上下文，同时避免少数受损位置被全序列平均稀释。按“至少达到分位数阈值”取集合时，重复值可能使数量超过恰好四分之一。（§3.3，damage 与 sequence score 两式。）

这里衡量教师与学生的分歧，而非文本难度或教师是否正确。支持集外的概率被条件化掉，评分也不是全词表 KL；选高分样本不保证所有能力均匀恢复。

## 5. 固定码之后，只训练哪两个量

KIC 固定原始权重、正负号和内/外档位分配，只训练每行 $m_1,m_2$，用它们重算 $a_1,a_2$。权重重建这一段无需离散重选码，也不需要再次通过权重最近舍入求导。（§3.3、算法 1。）

具体地，若整网计算给出 $\Gamma_{rj}=\partial\mathcal L/\partial\widehat W'_{rj}$，由第 2 节直接求导有

$$
\frac{\partial\mathcal L}{\partial m_{1,r}}=\frac12\sum_j\Gamma_{rj}(S_{1,rj}-S_{2,rj}),\qquad
\frac{\partial\mathcal L}{\partial m_{2,r}}=\frac12\sum_j\Gamma_{rj}(S_{1,rj}+S_{2,rj}).
$$

这是固定符号下的整理者推导，分别汇集内档、外档带符号权重的梯度。它解释幅值怎样接受已取得的权重梯度，不定义整个学生模型怎样产生 $\Gamma$。

算法 1 将 KIC 放在启用目标激活/KV 位宽之后，但主文和训练协议未进一步交代 A4/KV4 恢复时各量化器的具体前向/反向规则，也未给出其 STE 或是否采用不同训练图。因此只能确认所述阶段顺序，不能从“固定权重码”推定激活/KV 的梯度已得到定义。W2A16KV16 不含这两项低位宽求导问题；联合低位宽配置的训练图仍缺可执行材料。

目标为语料真实 next-token 的硬标签 CE，加 $0.1$ 倍教师软标签 CE：

$$\mathcal L=\mathbb E_{(x,y)}[-\log p_s(y\mid x)-0.1\sum_v p_t(v\mid x)\log p_s(v\mid x)].$$

$p_t$ 是缓存后在教师 top-512 上重新归一化、支持集外为零的分布；此处 $p_s$ 使用学生**全词表**归一化后的概率，在相应 ID 取 log。评分阶段则将学生也限制并重新归一化，两个计算不能混用。固定教师后，软标签 CE 与 $\operatorname{KL}(p_t\|p_s)$ 只差教师熵常数。（附录 B，Calibration。）

训练改变同一行所有相同档位的权重值，表达自由度仍受共享幅值约束；它能修正的预测偏差不等于任意整网权重训练能修正的偏差。论文给出 Adam、学习率 $5\times10^{-6}$、3 epoch、每批一条长度 2048 序列的协议。没有可执行实现时，幅值正性/排序如何约束等优化细节不能用猜测补齐。

## 6. 怎样区分表示收益与恢复数据收益

LLaMA-2-7B、W2A16KV16、512 条 WikiText-2 校准序列的组件表中，Base 使用旋转、GPTAQ 和均匀网格，无微调；结果如下。（§4.2，组件消融表。）

| 配置 | WikiText-2 PPL | 七任务平均准确率 |
| --- | ---: | ---: |
| Base | 9.56 | 48.00% |
| Base + IAC | 7.78 | 51.17% |
| Base + KIC | 9.56 | 47.99% |
| Base + IAC + KIC | 7.11 | 58.04% |

表中 IAC 后继续 KIC 的结果支持该协议中的组合改善，不能把最终全部收益归为选数据。单独的 Base + KIC 行虽由作者报告，但论文未说明均匀网格下具体训练哪些参数、是否放开镜像幅值约束；不能擅自解释为与完整组合完全相同的两幅值训练，或据此断言数据选择单独无效。

主结果的 6.62 PPL 来自混合域 4096 条 KIC 序列，13B 主配置用 1024 条；不能与 512 条消融的 7.11 当作同一配置。常见无梯度基线仅用 128 条，而本法另有整网幅值训练，成本不相同。（主结果、附录 B。）

## 7. 规则解码怎样落到实际执行

两个符号平面在代数上允许量化激活后的整数点积，论文实际加速内核采用 W2A16、batch=1：打包符号通过 XOR 作用于 FP16 激活对，FP16 局部累加周期性合入 FP32，再按每个输出行的两个幅值合并两路点积结果。它没有使用原生 INT2×INT4 矩阵乘法；W2A4KV4 的质量结果不能直接配上 W2A16 内核的速度。（§4.3、Discussion，附录 D。）

RTX A6000-48Q vGPU、CUDA 12.1/PyTorch 2.4.0/Triton 3.0.0、关闭 CUDA Graph 时，作者报告 LLaMA-2-7B 线性栈 5.11 ms/token；这个数字不含在线旋转，另需 1.11 ms。完整 HuggingFace eager 生成采用 128-token prompt、256 个贪心输出、三次中位数，包含在线变换，decode 为 47.0 token/s，对照 FP16 为 35.9。（附录 D，协议、latency 与 e2e 表。）

该路径的 prefill 逐层恢复 FP16 权重再 GEMM，用后释放，报告 7.32 ms/prompt-token，对照 FP16 为 0.27；decode 优势不代表 prefill 优势。线性栈时间、完整 decode 速率、整段生成和线性权重占用分别计量，不能相互代替。本项目未复现这些结果，未核可执行作者实现或全部扩展对照。

## 来源身份

- *FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization*，arXiv:2610.14934v1，`https://arxiv.org/abs/2610.14934v1`。
