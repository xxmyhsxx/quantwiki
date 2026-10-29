---
title: Align-TI：按指令加权视觉对齐并学习一步偏离后的转移
type: method
tags:
  - vlm
  - distillation
  - visual-grounding
  - training
sources:
  - raw/papers/2026-10-29/token-interaction-distillation
  - raw/repositories/2026-10-29/align-ti
updated: 2026-10-30
---

# Align-TI：按指令加权视觉对齐并学习一步偏离后的转移

Align-TI 将大MLLM的能力迁移到小学生，分别补充“给定指令应关注哪些视觉位置”和“学生若预测了另一个词，下一步应如何继续”。前者由 Instruction-aware Vision Alignment（IVA）加权视觉位置的对齐，后者由 Transition Probability Alignment（TPA）在数据前缀后插入学生候选词再匹配下一步分布。训练后仍是普通小型自回归MLLM，不保留多候选分支，也没有规定低比特权重。

本页依据 ICML 2026 / PMLR 306 正式版 chen26gr 的§2–4、附录 B/D/E及算法1、图9，定向核 commit `5800f66006eedbd53964095a1f08c8873a8edd23` 的目录、README和Qwen2模型入口。固定树有模型/评测代码，但没有IVA/TPA训练器；训练式与分支契约按论文解释，未运行模型或复现结果。

## 1. 基础蒸馏在哪些前缀上对齐

给定图文输入 $x=(I,q)$、数据回复 $y^D_{1:L}$，Vanilla KD在每个数据前缀上匹配教师与学生的下一词分布：

$$L_{KD}=E_{(x,y^D)\sim D}\sum_{k=1}^{L}
D_{KL}\big(P_T(\cdot\mid x,y^D_{<k})\|P_S(\cdot\mid x,y^D_{<k})\big).$$

它监督完整词表，但训练访问的位置沿数据轨迹。推理时前缀来自学生，某一步选错词后，后续可能落到未充分训练的状态。这是TPA补充局部候选分支的动机；不能把Vanilla KD说成只监督一个目标词，后者是硬标签CE。（式2、§2–3。）

整体目标为 $L_{SFT}+L_{IVA}+L_{KD}+L_{TPA}$。SFT保留数据答案监督，教师冻结；学生微调更新语言模型与视觉连接器，视觉编码器不属于该两阶段配置的可训练组件。教师模型以Qwen2-7B/Qwen3-8B为语言骨干，小学生为同系列0.5/1.5B或0.6/1.7B；全MLLM约1–2B。论文将语言骨干参数与完整多模态参数分开，不能把“Align-TI-2B”直接等同于某个Qwen2-VL-2B。（附录B.1、表11–12。）

## 2. IVA选择指令相关的权重，不删除视觉位置

教师某层的 instruction-to-vision attention 描述文字指令位置如何分配到视觉位置。对不同输入x，将其attention表示记为 $\alpha^{(l)}(x)$，论文定义

$$IRS(l)=1-E_{x_1,x_2\overset{iid}{\sim}D_x}
\cos\big(\alpha^{(l)}(x_1),\alpha^{(l)}(x_2)\big).$$

IRS大表示不同输入的视觉关注差异大。作者以约1K输入对估计，选IRS最大的层 $l^*$；所测Qwen2-7B的最佳候选为第21层附近，不能把21写成所有模型固定层。式3允许不同输入而未严格固定同一图像，因此图像内容变化也可能使IRS增大；该指标不是“仅由改变指令造成的因果响应”或任务正确性的证明。（§3.1、附录B.5、表7。）

在该层提取 $A_{i\to v}\in\mathbb R^{N_i\times N_v}$，沿指令位置平均，得到视觉位置k的权重

$$a_k=\frac1{N_i}\sum_u A_{i\to v}(u,k),\qquad
L_{IVA}=\sum_{k=1}^{N_v}a_k D_{KL}(v_k\mid v_{<k}).$$

KL方向沿教师→学生，a是**loss系数**，不是先乘误差再平方；与 [ImpQuant](impquant.md) 的 $p_k^2$ 不同。a保留视觉attention总量，没有在式4中再除 $\sum_k a_k$，故既改变相对位置权重，也可能改变整项幅度；不能擅自归一成视觉条件分布。全部视觉位置仍在输入中。（式4。）

式4把 $D_{KL}(v_k\mid v_{<k})$ 记作视觉位置的师生分布对齐，但没有完整给出概率头、softmax轴与隐藏维不同情况下的映射，原文又用latent feature alignment描述效果。不能据此改写成hidden MSE、CKA、直接attention KL或假定存在离散视觉tokenizer。式3的向量化attention与附录B.5的视觉importance vector也需要具体聚合/长短对齐规则；缺失训练代码限制精确复建。可确认的是**教师attention给各视觉位置的对齐项加权**，不是已核实某个特征投影实现。

## 3. TPA只把一个候选词换进数据前缀

固定一个数据前缀 $c_k=(x,y^D_{<k})$，学生先给出下一词分布，从中抽d个候选 $z_k^{(u)}$。TPA比较

$$L_{TPA}=E_D\sum_k E_{z\sim P_S(\cdot\mid c_k)}
D_{KL}\big(P_T(\cdot\mid c_k,z)\|P_S(\cdot\mid c_k,z)\big),$$
$$\widehat L_{TPA}=\sum_k\frac1d\sum_{u=1}^d
D_{KL}\big(P_T(\cdot\mid c_k,z_k^{(u)})\|P_S(\cdot\mid c_k,z_k^{(u)})\big).$$

候选z来自学生，**之前的整段前缀仍来自数据**；对齐的是接在z之后的完整下一词分布，不是仅要求它回到数据中的 $y^D_{k+1}$。例如数据回复“a red car”，在前缀“a”后学生可能抽出“blue”；师生都在“a blue”条件下比较下一步，而不是把“blue”后的隐藏状态接进另一分支。（式5–7。）

主设置d=4。论文比较随机nucleus与top-d，前者在小d时更好；精确从 $P_S$ 独立采样时，以上均值才是固定θ下该期望的Monte Carlo估计。top-d或截断nucleus改变候选分布，也不自动给出关于θ的无偏梯度；离散采样求导方式尚未核到实现。

这与 [VGS](decomposed-opd-vlm.md) 的整条多模态学生rollout不同。TPA是“数据前缀上的一步学生偏离”，并非递归展开全部自生成历史。论文的 $|V|\times|V|$ 转移矩阵用于说明可能的前驱词与后继词空间；实际每个位置只取d行，不是计算或保存完整词表平方矩阵。它扩大局部监督覆盖，没有证明完整序列分布KL必然下降，也不把约 $O(dL|V|)$ 的实际loss规模写成覆盖了全部 $|V|^L$ 路径。（附录D.1/D.3。）

## 4. ribbon mask怎样让多条分支共用一次前向

直接对每个前缀、每个z分别前向会很贵。算法1先做一次普通学生前向取得各位置候选；然后将数据token与其候选插槽打包，师生各做一次带ribbon mask的扩展前向。（图9已回看原图。）

mask的核心规则是：数据主干只能读更早的数据主干；候选分支只读共同图文、对应数据前缀和自身，不能读兄弟候选、其他位置的候选或未来数据。以候选A/B插在同一数据前缀之后为例：

```text
主干前缀 c ── 数据下一个词 yD ── 后续数据主干
          ├── 候选 A → 比较在 c,A 下的下一词分布
          └── 候选 B → 比较在 c,B 下的下一词分布
```

即使B在物理存储中排在A后面，也必须屏蔽A。否则算到的是 $P(\cdot\mid c,A,B)$，目标已经变了。更深层中也不能让数据主干先读取候选、再被后续分支间接读回；图9主干不读候选正是为了避免这类泄漏。

候选还须使用与所代表语义位置一致的position IDs，普通连续物理位置未必等价。论文提供mask图，但没有完整position/cache、padding/EOS及展开长度契约；算法1候选下标与式7还有一位记号不一致，本文以上述“数据前缀→候选→下一词”的语义解释，不把伪码直接当可运行实现。

每epoch按样本数N计，论文是学生2N次、教师N次前向；第二次前向的回复部分约扩成 $L(d+1)$，attention和logits仍会增加计算/显存。“单次并行前向”减少串行调用，不等于与普通长度前向同成本。（附录D.2、表13。）

## 5. 作者的质量、训练预算与推理收益

教师以LLaVA-558K预训练连接器、LLaVA-mix-665K微调连接器/LLM；学生用1.2M ShareGPT4V-PT预训练及2.4M混合caption/VQA微调，KD只用于微调。教师训练报告8×A100，学生实验16×H20，两个阶段各1 epoch；这些成本和数据量不能只用教师/学生参数比换算。（附录B.1。）

以Qwen2-0.5B骨干学生为例，六列汇总分SFT64.3、Vanilla KD65.0、Align-TI66.7，即较Vanilla KD提高1.7分、相对约2.6%。表5的“无IVA/TPA”64.3是SFT配置，不能将其误作65.0的Vanilla KD。六列中MME按表内缩放值计入平均，不是所有列均为原始准确率。（表3、5、14–15。）

表4训练时间列标H：Vanilla KD355、IVA359、TPA504、完整509，显存70.6→75.6 GiB；完整约1.43倍。论文未在该表区分墙钟小时与累计设备小时，本页不自行填作GPUh。表18用Vanilla KD1.5 epochs、533 H作近似等时对照，平均65.3，仍低于Align-TI66.7；支持这份配方的增量，不等于计入全部教师训练后的普遍成本最优。

表17比较Align-TI-2B与LLaVA-1.5-7B：峰值4.8对14.0 GiB，TTFT57对90 ms，decode64.8对33.8 token/s。表中TTFT比值90/57约1.58，正文称1.7倍，保留该差异；且该附录未列完整硬件、batch、视觉长度、输出长度和后端。它比较不同架构/规模，不能归因为TPA本身让同一2B学生推理更快，也不能与GRACE的量化或ZwZ的工具循环数字直接排名。（附录E.4。）

曝光偏差诊断 $\%ExAccErr=(R-E)/E\times100\%$ 比较学生前缀与教师前缀上的累计师生KL，E须非零。接近0只说明两种前缀下差距相近，不证明两分布已相同；R和E都很大也可接近0，负值也不自动证明无偏差。这是分布匹配诊断，不是最终任务错误率。（附录B.4、图6。）

## 6. 公开实现范围与尚缺材料

固定树包含 `alignti/model`、数据/评测入口与配置参数；目录和相关loss关键词检索未发现训练器、IRS估计、IVA loss、TPA采样或ribbon mask构造。`llava_qwen2.py` 的forward主要拼接视觉输入并调用语言模型，还导入固定树中未提供的 `alignti.eagle`；没有因存在模型代码就认定训练链完整可运行。README给的是评测与模型入口，训练细节须继续保留论文边界。

附录称SigLIP-B/14，README却指向 `siglip-so400m-patch14-384`。没有取得与作者主表一致的配置/权重时，不选一个版本覆盖另一个。缺失材料主要影响IVA概率空间、attention聚合、采样/梯度、mask与position以及训练复建；不会改变“训练后只运行普通小学生”的方法意图。本库未取得模型包、未编译依赖，也没有测量上述时延和质量。

## 来源身份

- Beyond Next-Token Alignment: Distilling Multimodal Large Language Models via Token Interactions，ICML 2026 / PMLR 306，chen26gr；`https://proceedings.mlr.press/v306/chen26gr.html`。
- lchen1019/Align-TI，commit `5800f66006eedbd53964095a1f08c8873a8edd23`；`https://github.com/lchen1019/Align-TI/tree/5800f66006eedbd53964095a1f08c8873a8edd23`。
