---
title: ZwZ：把区域问答迁移到整图的细粒度感知训练
type: method
tags:
  - vlm
  - distillation
  - visual-grounding
  - reinforcement-learning
sources:
  - raw/papers/2026-10-29/zooming-without-zooming
  - raw/repositories/2026-10-29/zooming-without-zooming
updated: 2026-10-30
---

# ZwZ：把区域问答迁移到整图的细粒度感知训练

Zooming without Zooming（ZwZ）把推理时裁剪放大图像的帮助，转为训练数据中的区域监督。大教师看微小裁剪生成并核对问答，学生看带目标框的整图训练；测试时学生直接看无框整图回答，不再调用裁剪工具。它改变监督来源和学生的感知能力，没有量化权重或删除视觉 token。

本页依据 ICML 2026 / PMLR 306 正式版 wei26j 的§3–5、算法1、必要附录 A/B/C/F，定向核 commit `518fbce8d5026072f08e20588013dfd1959083c6` 的数据制作、RL配置与覆盖率入口。“single forward pass”在这里表示一次整图观察与一条自回归回答，生成多个回答token仍需逐步decode；不能理解为整段答案只执行一次Transformer。

## 1. 为什么先让教师看小区域，再让学生看整图

整图问答中，细字、小物体或局部材质容易被背景淹没。若教师也直接看整图生成标签，学生可能学到教师在同一条件下的遗漏。R2I（Region-to-Image Distillation）先降低教师的检索难度，再将较可靠的局部知识放回学生需要解决的全图检索任务。（§3.1。）

设原图I、目标框B、裁剪R、问题Q、答案A。论文的完整数据链是：

1. 从高分辨率图像池提出物体候选框，只留 $\operatorname{Area}(B)/\operatorname{Area}(I)<0.1$ 的小区域，裁剪后放大2倍。Qwen3-VL-235B列物体清单，SAM3产生框。
2. Qwen3-VL-235B只依据R提出可从该区域回答的问题；Qwen3-VL-235B和GLM-4.5V各生成4个答案。8个回答中多数答案须获严格 $>6/8$ 的一致性，即至少7票。
3. 在原图上画B，并为Q加上区域约束，形成 $(I',Q',A)$。框用于消除“裁剪里那一个物体”回到整图后指代不清的问题，不是把裁剪图当成学生的唯一输入。
4. 用Qwen3-VL-8B在带框整图上答4次，过滤正确超过2次的过易样本；最终保留约37K。约60%图像来自SA-1B，其余来自LAION、MetaCLIP、Visual Genome、CC12M、STPLS3D等；作者报告与评测图做image-hash去重。

这些标签是多教师共识，不是人工真值。两位教师可能共享错误，8次采样也不是8个独立专家。框保证指代位置，不保证区域包含一切关系信息；若答案需要比较远处两个物体，强行按单crop出题会丢失条件。（附录B.1、A.5。）

## 2. 训练优化奖励，不在线匹配教师 logits

数据制作结束后，大教师不必参与每一步学生更新。论文直接从Qwen3-VL-4B/8B-Instruct或Qwen2.5-VL-7B出发，在37K数据上做RL，不先做额外SFT。目标写为

$$\max_\theta\ E_{(I',Q',A)\sim D_{syn},\;\widehat A\sim\pi_\theta(\cdot\mid I',Q')}
r(\widehat A,A).$$

参考A来自crop教师，rollout来自学生在整图上的当前策略。规则/符号匹配先判断答案，无法确定时再由语言模型判二元0/1；训练judge采用Qwen3-8B，benchmark judge采用Qwen3-30B。它不是GRACE的同前缀词表KL，也没有直接把attention覆盖率加入训练loss。（式1、附录C.3。）

作者使用基于DAPO的EasyR1，rollout组8、1 epoch、AdamW学习率 $10^{-6}$、weight decay 0.01、温度1、梯度norm上限1。（§4.1、附录C.1。）

0/1奖励不需要可微：更新沿学生对**已采样回答的log概率**反传，而不是穿过judge。所核EasyR1先为同一题采样8个回答、分别打分，再以组均值和标准差得到 $A_j=(r_j-\bar r)/(s_r+\epsilon)$，把每条回答的相对优势分配给其有效生成位置。高于组均值的回答提供正信号，低于均值的提供负信号；全组同分时，中心化后的信号为0，该项没有偏好可学。

用8B过滤过易样本，并不保证4B等其他学生能在这些题上采到成功答案；也可能留下大量全错组。论文未给不同学生的全零/全一/混合奖励组比例，因此37K数据量不能直接换算为有效策略学习信号的数量。

未裁剪策略梯度的基本直觉是用 $A_j\nabla\log\pi_\theta(\widehat A_j\mid I',Q')$ 增减该回答的生成概率。实际actor还比较当前策略与采样策略的逐token概率比，使用非对称clip限制目标继续奖励过大的比率变化，再按有效回复位置归约、反向更新。clip不是对最终参数步长的硬上限。由此串起“学生采样→judge评分→组内优势→概率目标→学生更新”，无须教师在每步给词表logits。代码依据为 `core_algos.py::compute_grpo_outcome_advantage/compute_policy_loss` 与 `dp_actor.py::update_policy`；本次只核这条必要更新连接，不称已核全部DAPO组件。相对优势和裁剪基础见[后训练与蒸馏](../fundamentals/model/reasoning-post-training-and-distillation.md)。

框B是训练时的额外提示。学习 $P(A\mid I,Q,B)$ 后，测试改用 $P(A\mid I,Q)$，前者好并不数学保证后者好；框可能成为捷径，Q也可能仍有多义性。本文用无框测试和不同grounding形式的消融，支持所测任务中发生了迁移。训练中的显式定位与测试中的自主检索仍须分开陈述。

## 3. 双视图评测能定位什么，不能证明什么

ZoomBench有845例、621道选择题与224道开放题，涵盖计数、OCR、颜色、结构、材质、物体识别。Gemini-2.5-Pro产生候选，作者人工核对问题和答案在整图与crop两种视图中有效，并报告训练/benchmark图像与QA分开；本库没有复审全部样本。（§3.2、附录B.2。）

同一题分别给整图（Global）与关键crop（Regional）。按表5实际正数约定，定义

$$\operatorname{Gap}=\operatorname{Acc}_{Regional}-\operatorname{Acc}_{Global}.$$

正文称Global–Regional difference，但正数例子与表格按上式计算。Qwen3-VL-8B为37.87/63.08，差25.21个百分点；ZwZ-8B为58.11/73.37，差15.26。整图提高20.24、crop也提高10.29，不能把全部整图收益都归为“只改善定位”。表5各维平均按样本数加权，不是六个类别等权。（§5.1、表5已回看原图。）

Regional只是较容易看见证据的对照，**不是理论上界**：crop会改变分辨率、上下文、图像布局与预处理，某些关系题可能反而丢信息。Gap小也可能因为两边都差。双视图支持“部分错误与全图访问细节有关”，不能单独证明因果机制或所有识别能力不变。

## 4. 相对 attention 覆盖率要保留分母

附录F先取首个回答位置对视觉位置的attention，必要时经connector映回图像网格；再除以同图、固定通用描述问题 $q_0$ 的基线：

$$A_{rel}(I,q)=\frac{A_{image}(I,q)}{A_{image}(I,q_0)+\epsilon},\qquad
\operatorname{Coverage}(B)=\frac{\sum_{(i,j)\in\widetilde B}A_{rel}(i,j)}{\sum_{i,j}A_{rel}(i,j)}.$$

作者固定第24个语言层、$\epsilon$例如 $10^{-6}$。这个比值突出相对通用描述额外增强的位置；分母小时也可能放大噪声，不能把它直接当因果贡献。表6中8B覆盖率17.39%→21.64%，是整张相对attention图归一化后落入框内的比例，不是答对概率。

固定代码 `utils/eval_coverage.py::process_benchmark` 实际取第24层、最后一个输入位置到视觉位置的头均值，直接计算框内比例，**没有再跑通用问题或计算上述相对比值**。因此这份入口的原始attention覆盖率不能当作附录F/表6的完整复建。附录还泛化讨论Q-Former式connector；Qwen2.5/3-VL实际视觉merger并不因此变成有cross-attention的Q-Former，具体网格映射不能从该通用示意补猜。

## 5. 固定代码与论文有哪些影响复建的差别

已沿 `data_synthesis/create_crops.py`、`create_questions.py`、`create_answers.py::process_single_vqa` 核对物体候选、面积筛选、crop、两教师采样、画框与难度过滤；原件没有被修改。当前独立步骤入口包含：

| 环节 | 正式论文 | 所核固定代码 |
| --- | --- | --- |
| 一致性门槛 | $>6/8$，至少7票 | `consistency_score < 0.75`才拒绝，接受6/8；语义归并和计票交给Kimi-K2 |
| 过易过滤 | 4次答对超过2次才过滤 | `correct_count_8b >= 2`即过滤；还先生成选择题干扰项 |
| 回到整图 | 画框与区域约束 | 画框先外扩5%，并加“只看红框内对象”的提示 |
| 训练日程 | 1 epoch | YAML默认5；`single_node.sh`覆盖为3，`multi_node.sh`另有配置，不能把任一默认直接认作主表配方 |
| attention诊断 | 通用问题归一化后的相对图 | 所核覆盖率入口直接用原始attention |

EasyR1配置使用GRPO优势估计、非对称clip等组件；仅论文称DAPO，不能推定完整DAPO组件均开启。上述文件不覆盖所有端到端替代脚本、SAM3外部实现、API实际服务版本、分布式执行或judge可靠性，本库未调用API、合成数据或运行RL。

## 6. 推理节省的是工具循环，离线成本仍存在

表2报告ZwZ-8B较对应Qwen3-VL-8B总平均62.86→68.12，ZoomBench37.87→58.11；不同表中的“总平均”“一般感知平均”和四任务工具对照平均不是同一分数。表4四任务中，Qwen3-VL-8B+官方工具为79.1，ZwZ-8B为81.9；它支持这份配方下单次整图作答能替代部分工具收益，未证明任意场景都应取消工具。

作者图4把速度定义为ZoomBench平均每例端到端时间的倒数，准确率却取表4四项平均；约10倍来自与工具/agentic基线的比较，不是同一基础模型某个decoder kernel加速10倍。附录称比较使用相同硬件和batch，但未列足硬件型号、batch值及各工具服务细节，不能用于独立预测延迟。（§4.2、附录C.4。）

附录C.2报告64×PPU、8B训练约24小时、API制作约60美元/约2M次调用；PPU的具体硬件、价格与完整计费范围未说明，本库不将其换算成A100 GPU小时或可重复预算。应同时计入候选生成、SAM3、教师/语义归并、RL rollout、验证judge与学生反向，而不只计推理少掉几次crop。

三个失败边界继续保留：跨远距离物体关系不一定从单crop监督学好；多教师共识可继承同一幻觉；全图预处理若已抹去微小细节，训练不能恢复输入中不存在的信息。（附录A.5。）

## 来源身份

- Zooming without Zooming: Region-to-Image Distillation for Fine-Grained Multimodal Perception，ICML 2026 / PMLR 306，wei26j；`https://proceedings.mlr.press/v306/wei26j.html`。
- inclusionAI/Zooming-without-Zooming，commit `518fbce8d5026072f08e20588013dfd1959083c6`；`https://github.com/inclusionAI/Zooming-without-Zooming/tree/518fbce8d5026072f08e20588013dfd1959083c6`。
