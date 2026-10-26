---
title: Right On Q：在量化学生自生轨迹上恢复推理能力
type: method
tags:
  - qat
  - distillation
  - reasoning
  - calibration
sources:
  - raw/papers/2026-10-26/onq
updated: 2026-10-26
---

# Right On Q：在量化学生自生轨迹上恢复推理能力

Right On Q（论文简称OnQ）先用分块重构得到可工作的低比特学生，再让当前学生生成回复，由冻结的原生教师在同一批学生前缀上提供概率监督。训练同时更新潜权重和尺度，配合候选相关Dynamic KL及逐步增加的回复长度，修复低比特推理中的分布失配与重复生成。

本页依据 arXiv:2610.29378v1，核正文、训练/数据/损失实现附录、主表与关键消融，回查PDF第4页公式。本地未取得匹配作者源码，未运行训练、模型或低比特推理。

## 1. 为什么让学生决定训练前缀

固定参考回复 $y^{\rm ref}$ 让模型在 $(x,y^{\rm ref}_{<t})$ 上受监督；部署时量化学生却可能生成不同的 $y_{<t}$。早期偏差改变后续条件分布，固定答案上的高质量拟合并不覆盖这些状态。OnQ从当前量化学生 $Q_{\theta_k}$ 采样回复，让教师 $P$ 和待更新学生在相同 $h_t=(x,y_{<t})$ 上比较下一token分布。

**教学例：**参考路径写“中间结果是5”，学生却写“中间结果是6”。教师收到的也是后者，给出这段实际历史下的条件分布；它没有将6当作正确标签，也没有替换成自己生成的另一段历史。历史已经包含的错误不能被下一token监督自动撤销，教师也未必能从任何错误状态恢复。方法改变的是覆盖到哪些前缀，不是给每条轨迹增加正确性证明。

这种输入状态选择与[校准前缀分布](../theory/calibration-and-range-selection.md)相连；和 [LLM-QAT](llm-qat.md) 的一次性生成文本不同，OnQ在学生更新后持续生成新轨迹。on-policy也不等于强化学习：主流程不需要可验证奖励或对采样步骤求策略梯度。

## 2. 初始化与在线训练修改不同变量

权重量化采用group128非对称均匀网格：

$$q=\operatorname{clamp}(\operatorname{round}(w/s)+z,0,2^N-1),\qquad\widehat w=s(q-z),\qquad s>0.$$

$w$ 是浮点潜权重，$q$ 是当前前向的整数码。论文采用[EfficientQAT](efficientqat.md)的Block-AP初始化：逐block更新 $W_l,s_l,z_l$，量化分支输入来自已校准前缀，目标是浮点block在浮点前缀输入上的输出。校准使用4096条×2048 token、每块2 epochs，初始min/max裁到各组原范围的0.7倍。

之后OPD仅训练 $\theta=(W,s)$，零点 $z$ 固定。每次量化前向重新计算 $q$，所以**固定零点不等于固定整数码**；潜权重跨过舍入边界就可换码。round使用STE，本文未给出匹配实现足以核全部尺度正约束、饱和区和优化器数值分支。它是包含权重训练的恢复流程，不能叫作固定主干的纯PTQ校准，也不同于 [Beyond 4 bits](beyond-4-bits.md) 的固定索引码本恢复。

尺度同时参与 $w/s$ 和 $s(q-z)$。按常见round STE、固定零点且编码未饱和，整理者链式展开为 $\widetilde\partial\widehat w/\partial w=1$、$\widetilde\partial\widehat w/\partial s=(q-z)-w/s$，共享尺度梯度对组内位置求和。这不是硬舍入的真实导数，也不把饱和区规则补成已核代码；固定整数码后只乘尺度的导数又是另一个问题。

实验对象为Qwen3-1.7B/4B/8B，W2或W3、BF16激活，量化Transformer块内线性层；不据此声明激活、KV或全部模型张量也被压到2/3位。（§3.1、§4、附录A.1–A.2。）

## 3. Dynamic KL 怎样给每个候选分配方向

在相同前缀，令 $p_v=P(v\mid h)$、$q_v=Q_\theta(v\mid h)$。前向KL偏重教师有概率而学生缺失的部分；反向KL对学生向教师低概率候选分配质量更敏感。本文的候选局部logit更新实验支持这种互补倾向，但不能把它写成每次完整网络更新都让所有候选同时接近教师。

Dynamic KL为每个候选构造系数

$$\alpha_v=\operatorname{sg}\!\left[\frac{p_v}{p_v+q_v}\right],\qquad D_{\rm dyn}(h)=\sum_v\left[\alpha_vp_v\log\frac{p_v}{q_v}+(1-\alpha_v)q_v\log\frac{q_v}{p_v}\right].$$

当 $p_v>q_v$，$\alpha_v>1/2$，偏向前向KL；当 $q_v>p_v$，偏向反向KL。$\operatorname{sg}$ 在当前反向冻结系数，下一次前向仍从新概率计算它。教师概率固定，学生概率保留梯度。（§3.2式3。）

**stop-gradient改变的是更新规则。**数值代入系数后，每项可化为 $(p_v-q_v)\log(p_v/q_v)$，所以同一支持、正概率下的总数值等于前向与反向KL之和；却不能直接把实现替换成对这个化简式求导。把 $\alpha$ 固定时，未考虑归一化耦合的单项概率导数为

$$\left.\frac{\partial D_{\rm dyn}}{\partial q_v}\right|_\alpha=-\frac{\alpha_vp_v}{q_v}+(1-\alpha_v)\left(\log\frac{q_v}{p_v}+1\right).$$

实际还须经学生softmax回传，候选更新彼此耦合。这是由原式与stop-gradient作的整理者推导，不是原文新增的收敛保证。

### top-20并集与尾概率类别

实现描述取教师与学生各top-20的并集 $\mathcal U(h)$，再加残余类别 $\bot$，形成类别集 $\mathcal S(h)=\mathcal U(h)\cup\{\bot\}$：

$$p_\bot=1-\sum_{v\in\mathcal U}p_v,\qquad q_\bot=1-\sum_{v\in\mathcal U}q_v.$$

教师须给出并集中每个token的概率，包括只在学生top-20中的候选。至多40个显式token加一个尾桶，并非只丢弃并集外的质量，也不是对top-20重新归一化后当作完整词表。教师类别用 $\bar p_c=(p_c+10^{-8})/(1+|\mathcal S|10^{-8})$ 平滑；学生不平滑，包括 $q_\bot$ 在内保留梯度，再在这组类别上计算系数和损失。桶只约束尾部总质量，无法区分尾部内部的错误分配，因此不等于完整词表逐候选监督。（附录A.3。）

## 4. 一轮训练的状态和梯度边界

1. 从25,600个多领域提示池抽128个prompt，由当前量化学生各采一条回复。训练采样温度1.0，不作top-k/top-p截断。
2. 冻结这批token IDs、rollout策略与教师目标，让教师处理相同学生前缀；当前学生重算概率。
3. 对所有回复token的近似Dynamic KL求总和，除全批回复token总数，更新潜权重与尺度一次。回复越长，参与损失的位置越多；不是各回复先平均再等权。
4. 更新后的学生生成下一批回复，重新建立前缀与教师监督；不反向穿过上一步的离散采样分布。

数学上是对 $\mathcal L(\theta;\theta_k)$ 的第一个参数求梯度，采样分布属于固定的第二参数。它学习在当前遇到的状态上匹配教师，不包含REINFORCE项。这里的top-20损失近似与生成采样规则是不同环节。

回复上限在步骤1～50为4096 token、51～100为8192、之后16384；早期学生的重复多出现在长回复尾部，长度课程减少将监督预算耗在重复状态。它不删除所有错误轨迹或只训练正确答案，也没有把达到长度上限当作正确结束。（§3.2、附录A.2。）

OPD用AdamW，学习率恒为 $10^{-6}$，weight decay 0.01，无warmup，梯度范数裁剪1.0；1.7B训练400步，4B/8B训练300步。原始BF16同模型作教师，教师推理、学生生成、整网反向与初始化都要计成本。学习变量较少或生成更短不等于实际服务延迟已验证。

## 5. 作者结果和归因边界

主评测为thinking模式、温度0.6、top-p1.0、top-k20，一题一回复；最大生成32768，部分PTQ配置因失败行为用8192。九任务为GSM8K、MATH-500、AIME24–26、HumanEval+、MBPP+、LiveCodeBench-v6、MMLU-Redux、GPQA-Diamond、IFEval，平均分为未加权均值。多数行平均三个评测seed，AutoRound仅seed42；评测seed不是独立训练重复的证明。（§4、附录A.5、主表。）

Qwen3-4B W2的九任务均值，浮点79.93、ReasoningQAT53.31、OnQ64.95；LiveCodeBench分别71.66、28.34、46.64。OnQ提高了所测低比特质量，仍有浮点差距。W3的个别任务由其他方法更高，所以“六组配置平均最高”不能改成“所有任务都最好”。主表分数后括号是截断率，不是标准差，训练/评测重复另看对应附表。

共享初始化、匹配回复token数的1.7B W2对照中，固定回复DKL与on-policy DKL的MATH-500为61.00/69.40、HumanEval+42.07/48.78、MMLU-Redux52.68/55.75。但固定回复使用QAT问答数据、on-policy使用提示池，提示来源仍不同，不能将全部差值唯一归于是否在线刷新。仅数学提示的损失消融又是另一协议，不能把其分数与多领域主表混接。（§5、轨迹与目标消融。）

本次未取得匹配训练代码或运行模型，不能据论文的QAT前向确认物理INT2/INT3打包、推理kernel、容量或服务吞吐。学生自生前缀不保证覆盖部署分布之外的状态，也不能消除教师能力边界。

## 来源身份

- Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories，arXiv:2610.29378v1，`https://arxiv.org/abs/2610.29378v1`；§3–5、附录A的数据/训练/损失/评测、主表与在线/离线及目标消融，PDF第4页公式；Dynamic KL数值与导数关系为整理者展开。
