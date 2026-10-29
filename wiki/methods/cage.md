---
title: CAGE：面向视觉压缩存活集合的鲁棒性评测
type: method
tags:
  - vlm
  - token-pruning
  - evaluation
  - reliability
sources:
  - raw/papers/2026-10-29/cage
  - raw/repositories/2026-10-29/cage
  - raw/repositories/2026-10-29/cage-visionzip
updated: 2026-10-30
---

# CAGE：面向视觉压缩存活集合的鲁棒性评测

CAGE 是评估视觉 token 压缩后模型鲁棒性的图像扰动方法。它把特征破坏集中到较可能被保留的 token，并让更强的特征破坏获得更高选择分数，检验完整视觉序列上优化的攻击是否低估压缩模型的脆弱性。它评估正常问答在有界图像扰动下还能答对多少，与[SAP](safety-aware-pruning.md)评估是否服从恶意指令的ASR不同。

本页依据 ICML 2026 / PMLR 306 正式版 zhang26dl 的主文、算法1、相关实验及限制附录，定向核作者 commit `a7266614cfffbde0a8796eaee7ec36bc402bd826` 的TextVQA攻击/验证脚本，以及父树固定的VisionZip依赖 `8f86b55c6f000eb033e6912538af2dd7dcb30502`。代码有已确认语法错误和论文差异；本库未运行模型、生成扰动图或测量攻击效果。

## 1. 优化对象为什么要对应压缩后读取对象

设视觉编码器输出 $H=E(x)\in\mathbb R^{N\times D}$，压缩器 $C(H;K)$ 保留或合并成K行，之后由投影与语言模型回答问题。若攻击只破坏完整H的平均特征，优化能力可能耗在稍后被删除的行上；K越小，完整集合与实际读取集合的差异越重要。（§2–3。）

本文的灰盒条件是编码器可求梯度，部署压缩机制、K和语言模型未知。它用编码器attention作为选择代理，不对真实压缩器和语言损失反传，也不依赖题目/答案来计算特征损失。“压缩对齐”因而是**存活代理对齐**，不是已知真实压缩路径的端到端最优。任意非attention选择、合并或训练式摘要不保证遵循这份代理。（§2.2、4.1、附录 G。）

## 2. 从未知预算到软存活权重

令 $s_i(x)$ 是当前扰动图上token i的代理分数，$r_i$是其降序排名，从0起。假设真实预算K服从先验P(K)，top-K会保留 $r_i<K$，故

$$\pi_i=P(K>r_i)=\sum_kP(K=k)\mathbf1[r_i<k].$$

主实验用整数均匀先验 $K\in\{16,\ldots,192\}$：排名小于16必保留，16–191逐渐衰减，192起为0。一般整数区间[a,b]的精确值为 $\operatorname{clip}((b-r_i)/(b-a+1),0,1)$。例如K等概率取1或2时，两个位置的存活率是1、0.5。先验是对部署预算的建模选择，未宣称由真实请求分布估计。（式6。）

定义同一原始位置的特征距离 $d_i=1-\cos(z_i^{adv},z_i^{clean})$，Expected Feature Disruption（EFD）为

$$L_{EFD}=\frac{\sum_i\pi_i d_i}{\sum_i\pi_i}.$$

它将更稳定存活者的距离赋更高权重，不直接用可能极尖的attention幅度。固定排名时，$\sum_i\pi_i=E[K]$，分子是**未归一化总破坏的期望**；因此该式是 $E[\sum_{r_i<K}d_i]/E[K]$，一般不等于 $E[K^{-1}\sum_{r_i<K}d_i]$。它等价于按预算大小加权的逐预算平均，不是每个K等权的平均损失。（式7–8，整理者展开。）

## 3. 离散排序缺梯度，另给选择分数一个目标

EFD每轮可重算排名，却不能通过普通排序导数稳定推动“受损者升排名”。在无换位区域，π是分段常数，对分数的普通导数为0；只剩按当前π增大di的信号。论文式9用链式分解解释这两种作用，不应理解为实际已经得到可用的排名梯度。

Rank Distortion Alignment（RDA）把距离与分数变成分布：

$$p_i^{(d)}=\operatorname{softmax}(d)_i,\quad
p_i^{(s)}=\operatorname{softmax}(s^{adv})_i,\quad
L_{RDA}=\sum_i\operatorname{stopgrad}(p_i^{(d)})\log p_i^{(s)}.$$

在一次更新中固定距离目标，最大化该项等价于最小化 $D_{KL}(p^{(d)}\|p^{(s)})$；对原分数的梯度为 $p^{(d)}-p^{(s)}$。受损程度的相对分布由此引导分数，而不是让距离目标也跟随梯度一起迁移。它提供代理选择信号，不保证真实部署排序相同。（式10–11。）

算法1反复从当前图像计算特征、分数、π、EFD与RDA，最大化 $L_{EFD}+\lambda L_{RDA}$，并把更新约束在给定图像扰动范围内。每轮重选存活权重与连续RDA作用互补；干净特征作为固定参考。主实验为 $\ell_\infty$预算2/255、步幅0.5/255、100轮、随机初始化、λ=0.005。（式12、§5.1。）

## 4. 鲁棒正确率和CRD各自能说明什么

作者主实验用LLaVA及VisionZip、VisPruner、DivPrune、FlowCut、PruMerge，K为192/128/64/32/16，完整为576；每个GQA、TextVQA、VQA-v2各抽1000问答对，RTX4090。正确性采用小写、标点/冠词/空白规范化后，任一参考答案被整词包含的统一协议，**不是各原始数据集官方分数**。（§5.1、表2。）

| LLaVA+VisionZip，TextVQA | Clean | VEAttack后 | CAGE后 |
| --- | ---: | ---: | ---: |
| 完整576 token | 57.5 | 34.7 | 26.5 |
| K=64 | 54.8 | 32.0 | 18.3 |
| K=16 | 45.8 | 27.2 | 15.8 |

同一压缩配置下CAGE更低的robust accuracy表明这份攻击暴露了更强的失败，不能据此推断部署模型的真实最坏情况已找到。K变小时Clean本来也变差，不能把所有下降归成抗扰动能力变化。（表2。）

论文用 $CRD=1-R/C$，C和R分别为同一总体上的Clean与Robust正确率。它把损失按干净分数归一化，**一般不是干净正确样本中被攻击翻错的概率**。若有攻击把原先错误改对，R同时混有这些增益。教学例：100例，干净60例正确，扰动后其中30例仍对，另有10例由错变对；R/C=40/60，但条件保留率是30/60。要解释为条件失败率，需要攻击后正确集包含于干净正确集，或另按干净正确子集统计。（§5.3，整理者条件说明。）

附录Qwen2.5-VL将图像固定336×336、完整144 token，再测试72/36；不是LLaVA的576预算，也没有证明所有方法均严格改善，每格需按表读。完整无图模型也只是语言先验参照，不是带错误视觉证据时不可跌破的下界。完全未知编码器的迁移设置改用16/255，增益较弱，不能与主灰盒2/255直接合并。（附录 D、E.9。）

## 5. 固定实现支持什么，哪里尚不能复建

公开流程是先用 `llava_verify_zip_VQA_Text.py` 生成干净评测结果，再由 `attacker_TextVQA_caa.py` 按其中image_id去重读取图像，编码器优化后保存PNG，最后用同一验证入口加载这些图像。正文主张的多数据集、多压缩器和防御实验不由这两个脚本完整覆盖。

| 需要区分的对象 | 正式论文 | 固定代码核对 |
| --- | --- | --- |
| K先验 | 整数均匀式6 | `(k_max-rank)/(k_max-k_min+1e-6)`后截断并detach，衰减端点近似不同 |
| RDA | 对d、s直接softmax | 各自减均值除标准差，再softmax；没有零标准差保护 |
| RDA强度 | λ=0.005 | 返回 `(raw+log P)/log P`；即使CLI传0.005，梯度还多除log P，不能视为相同权重 |
| 初始化 | 主设置随机，算法允许0 | δ从0开始，距离恒定时标准差可为0，存在非有限值风险 |
| CLI缺省 | 主设置2/255、0.5/255、λ0.005 | 缺省16/255、1/255、λ1；README命令另覆盖成主表数值 |
| TextVQA匹配 | 整词包含 | `ans_norm in pred_norm`为子串，例如`cat`会匹配`cattle` |

这些是静态差异；没有据此修补原件或宣称运行后必然产生某个分数。攻击脚本第320行还含孤立的全角`、`，Python只读`compile`即报SyntaxError，固定快照不能原样启动。该语法阻塞与损失数值问题须分别处理，不能因为README给了命令就写成可复现实验。

VisionZip父依赖固定在上述SHA，入口`visionzip`修改视觉tower和多模态拼接，选择dominant token后把剩余特征聚合成contextual token；因此`--dominant`与`--contextual`共同影响实际序列。核读范围为相关入口、视觉forward及下游调用连接，未通读所有LLaVA、transformers依赖和所有图片分支，也未运行本地权重。

## 6. 防御实验不能升级成可靠部署保证

论文测试了按噪声稳定性惩罚分数、从较大候选池随机选取，以及按编码器CLS attention的top-K质量检测异常。后者在同类攻击留出数据上K=4有检测正确率0.94、FPR0.03；阈值以40%训练划分的ROC/Youden选择，60%评估。跨攻击校准时FPR升至8.38%，说明它依赖攻击分布。（§6、附录 F.3。）

此处观察的是**视觉编码器CLS分布**的扩散，SAP讨论的是**语言层对保留视觉位置**的有害集中，两者可同时出现。不能只按“attention更均匀”把两篇结论视为冲突或同一防御原理。本文未覆盖语言层内剪枝、训练式压缩、视频与长期agent，也未衡量校准或自然分布变化；其推论限于所列鲁棒性协议。

## 来源身份

- On the Adversarial Robustness of Large Vision-Language Models under Visual Token Compression，ICML 2026 / PMLR 306，zhang26dl；`https://proceedings.mlr.press/v306/zhang26dl.html`。
- XinweiZhang1998/CAGE，commit `a7266614cfffbde0a8796eaee7ec36bc402bd826`；`https://github.com/XinweiZhang1998/CAGE/tree/a7266614cfffbde0a8796eaee7ec36bc402bd826`。
- JIA-Lab-research/VisionZip，CAGE父树gitlink固定commit `8f86b55c6f000eb033e6912538af2dd7dcb30502`；`https://github.com/JIA-Lab-research/VisionZip/tree/8f86b55c6f000eb033e6912538af2dd7dcb30502`。
