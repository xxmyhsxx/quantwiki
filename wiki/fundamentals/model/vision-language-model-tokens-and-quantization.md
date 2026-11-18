---
title: 视觉语言模型中的 token 与量化对象
type: concept
tags:
  - vlm
  - calibration
  - weight-quantization
  - activation-quantization
sources:
  - raw/papers/2026-10-29/ecovla
  - raw/papers/2026-10-29/ava-vla
  - raw/papers/2026-10-29/specprune-vla
  - raw/papers/2026-10-29/vla-xpu-characterization
  - raw/papers/2026-10-29/v2v-ccm
  - raw/papers/2026-10-29/payn
  - raw/papers/2026-10-29/wetr
  - raw/papers/2026-10-29/detached-skip-links
  - raw/papers/2026-10-29/memocr
  - raw/papers/2026-10-29/sprout
  - raw/papers/2026-10-29/dream-r
  - raw/papers/2026-10-29/hide
  - raw/papers/2026-10-29/imgcot
  - raw/papers/2026-10-29/core-vision-text-compression
  - raw/papers/2026-10-29/rtaf
  - raw/papers/2026-10-29/sivs
  - raw/papers/2026-10-29/lime
  - raw/papers/2026-10-29/skip-it
  - raw/papers/2026-10-29/saisa
  - raw/papers/2026-10-29/omnifit
  - raw/papers/2026-10-29/impquant
  - raw/papers/2026-10-29/grace-vlm
  - raw/papers/2026-10-29/zooming-without-zooming
  - raw/papers/2026-10-29/decomposed-opd-vlm
  - raw/papers/2026-10-29/token-interaction-distillation
  - raw/papers/2026-10-29/rtprune
  - raw/papers/2026-10-29/visionpulse
  - raw/papers/2026-10-29/pruning-induced-vlm-vulnerabilities
  - raw/papers/2026-10-29/cage
  - raw/papers/2026-10-21/hierarchical-query-aware
  - raw/papers/2026-10-21/twinprune
  - raw/papers/2026-10-26/lore
  - raw/papers/2026-10-21/bifocal
  - raw/papers/2026-10-26/varest
  - raw/papers/2026-10-26/sheafprune
  - raw/papers/2026-10-26/foveatree
  - raw/papers/2026-10-26/ttr-compressor
  - raw/papers/2026-10-20/tops
  - raw/papers/2026-10-20/catchup
  - raw/papers/2026-10-20/fastvla
  - raw/papers/2026-10-27/tokengate
  - raw/papers/2026-09-21/qwen3-vl
  - raw/papers/2026-09-21/qwen2-5-vl
  - raw/papers/2026-10-07/saprune
  - raw/papers/2026-09-21/qapruner
  - raw/papers/2026-09-21/akvq-vl
  - raw/papers/2026-09-23/coreprune
  - raw/papers/2026-09-23/layer-aware-position-embeddings
  - raw/papers/2026-09-21/splitq
  - raw/papers/2026-09-21/masquant
  - raw/papers/2026-09-21/q-vlm
  - raw/papers/2026-09-21/mquant
  - raw/papers/2026-09-21/mbq
  - raw/papers/2026-09-21/vlmq
  - raw/repositories/2026-09-21/mbq
  - raw/papers/2026-10-29/protokv
  - raw/papers/2026-10-29/dscache
  - raw/papers/2026-10-29/tgv-kv
  - raw/papers/2026-10-29/eakv
  - raw/papers/2026-10-29/prim
  - raw/papers/2026-10-29/restore-vtr
  - raw/papers/2026-10-29/uhr-bat
  - raw/papers/2026-10-29/grid-sampler
  - raw/papers/2026-10-29/litelvlm
  - raw/papers/2026-10-29/split-vlm
updated: 2026-11-19
---

# 视觉语言模型中的 token 与量化对象

视觉语言模型的量化依然使用共同的数值表示、舍入、裁剪、误差重构和低比特计算基础。新的问题来自图像与文本怎样进入计算图、哪些位置受到什么损失监督，以及最终需要完成什么任务。本页先解释 MBQ v2、VLMQ v2、MQuant v2 所研究的视觉编码器—连接器—语言骨干结构，再以 Qwen2.5-VL v1 和 Qwen3-VL v2 说明动态分辨率、特征合并、多层视觉输入和时间坐标；这些例子不代表所有多模态架构。

Qwen2.5-VL 的 processor、视觉占位、三轴位置与 decode 接续见[固定 transformers 实现](../../implementation/qwen25-vl-visual-input-and-position-execution.md)；Qwen3-VL 的[媒体准备与微调样本](../../implementation/qwen-vl-input-preparation-and-finetuning.md)承接工具、标签、三轴位置和样本边界，外部完整模型仍按版本分别核对。

## 1. 图像如何成为语言骨干的输入

一个简化计算链是：

$$
I\xrightarrow{\text{视觉编码器}}V\in\mathbb R^{N_v\times d_v}
\xrightarrow{\text{连接器}}Z_v\in\mathbb R^{N_v'\times d},
\qquad
(t_1,\ldots,t_{N_t})\xrightarrow{\text{文本嵌入}}Z_t\in\mathbb R^{N_t\times d}.
$$

按模型模板将 $Z_v$ 与 $Z_t$ 组织成序列，再由语言骨干生成回答。连接器负责特征维度或序列组织的转换，可能是线性/MLP，也可能包含重采样等结构；$N_v'$ 不一定等于视觉编码器的原始 token 数。（MBQ 补充 §7；VLMQ 附录 B）

这里的 token 是序列中的一个向量位置。视觉 token 不是词，也不必对应单一、固定大小的原图区域；图像切分、分辨率、裁块与连接器都会影响数量。文字 token 也不等于自然语言的一个字或词。因此实验需同时记录图像预处理与展开后的序列长度。

“模态不同”不等于语言骨干为它们分别使用不同权重。进入共享层后，同一个线性变换会作用于各位置；这里的对象和通道关系见 [线性层与输入通道](../operators/linear-layer-input-channel.md)。经过注意力混合，一个视觉位置的表示也可能包含上下文信息，位置标签不是深层特征语义的严格分解。

### 1.1 动态分辨率、窗口 attention 与四邻特征合并

Qwen2.5-VL v1 用从头训练的 ViT 编码视觉输入，以预训练 Qwen2.5 初始化语言骨干。所谓 native dynamic resolution 让不同尺寸进入不同长度的序列，仍会把输入高度、宽度调整到28的倍数；它不表示原始像素尺寸永不变化，也不表示高分辨率没有额外成本。设调整后的图像为$H\times W$，14像素stride产生$(H/14)\times(W/14)$个patch特征。（§2.1、§2.2，图1。）

ViT先更新这些patch特征，再将空间相邻的四个特征拼接交给两层MLP merger，投影到语言隐藏维。若单patch宽为$d_v$，则拼接向量宽为$4d_v$；合并后语言输入数量的结构计数为

$$N_{\rm patch}=\frac{HW}{14^2},\qquad
N_{\rm visual}=\frac{N_{\rm patch}}4=\frac{HW}{28^2}.$$

计数只针对可整除的空间网格，不含模板特殊token、边界补齐或processor的时间补帧。图1的$28\times224$图像由32个patch合成8个语言视觉token；这是沿论文结构核算，不是8个词或8个原始像素。表1的ViT宽为1280，merger输出分别为2048/3584/8192，与3B/7B/72B语言骨干隐藏维匹配。**减少序列位置与降低数值位宽是不同操作**，merger本身不证明权重、激活或KV已量化。（§2.1、表1；计数与拼接维度为整理者推导。）

这版ViT有32层，四层索引为7/15/23/31的full attention，其余28层使用最大$112\times112$像素、即$8\times8$patch的窗口；同时采用视觉2D-RoPE、RMSNorm和SwiGLU。对一张图的$N$个patch，设第$w$个窗口有$n_w$个patch，窗口attention的打分工作量与$\sum_w n_w^2$成比例，窗口大小固定时随N近似线性；四个full层仍保留$N^2$项。因此不能把**完整视觉编码器或语言骨干**称为全程线性复杂度。小于窗口的区域按报告不再额外padding，实际窗口索引/边界处理留待匹配代码核对。（§2.1.1、图1；复杂度拆分为整理者推导。）

### 1.2 视频采样数量与MRoPE时间坐标

视频先按选定FPS采帧，视觉端把两个连续帧组成时间patch，再做空间编码和merger；改变采样率会改变输入位置数。仅在帧数F为偶数、各帧同为$H\times W$且无边界补齐的教学条件下，语言视觉位置数为$\frac F2\frac{HW}{28^2}$。图1的8秒、$392\times644$视频示例在0.5/1/2 FPS下对应644/1288/2576个视觉token，仍需分别计入语言prefill与KV的序列预算。（§2.1.1–2.1.2、图1；公式为结构计数，不是已核processor行为。）

语言端MRoPE把位置表示分成时间、高度、宽度三个分量。文字的三个position ID相同，退化为普通一维RoPE；图像的时间ID固定，空间ID随网格位置变化；视频的时间ID则依据真实时间间隔。它作用于位置编码，**不把二维图像或视频保持成语言层的多维张量**：语言骨干接收展开后的序列，同时使用这些坐标表示位置。基础旋转作用见[Transformer的Q/K与RoPE](transformer-autoregressive-inference.md#2.%20Q%E3%80%81K%E3%80%81V%20%E7%9A%84%E5%BD%A2%E7%8A%B6%E4%B8%8E%E5%85%B1%E4%BA%AB%E5%85%B3%E7%B3%BB)。（§2.1.3。）

报告将Qwen2-VL的逐帧序号与本版对齐绝对时间的ID区别开：改变FPS会改变相邻采样时刻的实际间隔，不能对不同FPS一律按采样序号加1；相同实际时间间隔则应按一致的时间尺度编码。图1展示不同采样率的时间ID间距，但未给通用时间取整、频段分配和所有processor细节；不能把图示端点写成任意视频的固定算法。序列行号、空间坐标和时间ID也不是同一个量，改物理顺序时需保留相应位置与可见关系，见第4节。

Grounding输出使用实际输入图像尺寸下的点/box坐标，区别于归一化到固定区间的坐标；这与MRoPE的网格ID又是不同对象。报告没有由像素坐标证明真实世界的米制大小；resize前后坐标回映、模板和解析器需匹配具体实现。（§2.1.2、§2.2.1。）

长视频的结论也有采样条件：报告视频评测每视频最多768帧、总video tokens不超过24,576；它处理的是选定采样，不是保留数小时视频的每个原始帧。表8分别报告有/无字幕条件，不能合成同一纯视觉成绩。校准和量化对照应共同记录分辨率、FPS/有效帧数、视觉位置数、时间ID、字幕与提示预算，而非只比较相同原始视频时长。（§3.3.4、表8。）

### 1.3 Qwen3-VL的多层视觉输入与交错频段

Qwen3-VL v2仍是视觉编码器—merger—语言骨干链，语言端沿Qwen3 dense/MoE，参数记账复用[专家容量](mixture-of-experts-and-routing.md#4.%20%E6%80%BB%E5%AE%B9%E9%87%8F%E3%80%81%E5%8D%95%20token%20%E8%AE%A1%E7%AE%97%E4%B8%8E%E6%89%B9%E6%AC%A1%E6%88%90%E6%9C%AC%E4%B8%BA%E4%BD%95%E4%B8%8D%E5%90%8C)。视觉端改为从官方SigLIP-2预训练权重继续动态分辨率训练，使用2D-RoPE和按输入尺寸插值的绝对位置embedding；默认SO-400M，2B/4B模型使用Large-300M。两层MLP仍合并$2\times2$特征，但不能把上一版的14像素patch、32个ViT层、窗口/full索引或时间补帧公式带入本版；报告未给这些完整配置。（§2、图1。）

DeepStack从**三个ViT中间层级**分别取特征，经各自专用merger变到语言维，再直接加到**前三个LLM层的对应hidden states**。它与原DeepStack从多尺度视觉输入堆叠tokens不同。记层级为r，经过merger的特征为$Z^{(r)}$，按对应位置组织成视觉残差$\Delta^{(r)}$，可作结构示意：

$$
V^{(r)}\xrightarrow{M_r}Z^{(r)}\in\mathbb R^{N_{\rm visual}\times D},\qquad
H_\ell'=H_\ell+\Delta^{(r)},\quad H_\ell,\Delta^{(r)}\in\mathbb R^{S\times D}.
$$

$D$为语言隐藏维，$S$为整个图文序列长度。新增的是已对齐的特征贡献，**加法后S不变**；不是再拼接三套长视觉序列。因此只缓存首层hidden而漏掉后续视觉注入，会改变重构所见的执行路径，实际校准条件见[SPHQuant](../../methods/sphquant.md#4.%20%E9%80%90%E5%B1%82%E8%AE%AD%E7%BB%83%E5%88%B0%E5%BA%95%E6%9B%B4%E6%96%B0%E4%BB%80%E4%B9%88)。该式是整理者示意，确切ViT层号、注入mask和block前后时序未给；不增加context length也不表示专用merger、特征保存与计算没有成本。（§2.2、图1。）

DeepStack表12的消融使用内部15B-A2B、200B预训练tokens，直接评validation且无post-training：AVG74.7→76.0、InfoVQA71.9→74.2、DocVQA89.5→91.1，但TVQA80.6→80.5。它支持所测配方的部分及平均增量，不保证每款发布模型、每项任务都提升。表11的视觉增强在共同1.7B Qwen3/1.5T VLM训练的所列任务上改善，CLIP阶段ImageNet-R96.1→95.7、ImageNet-S76.2→74.5又有退化；两阶段和任务不能混成普遍更强结论。（§5.12.1–5.12.2、表11–12。）

Interleaved MRoPE改变的是**坐标轴与旋转频率的分配**。沿旋转坐标对j，可用$\theta_j=\omega_jp_{a(j)}$分开角度$\theta_j$、频率$\omega_j$、轴坐标$p$和轴分配$a(j)\in\{t,h,w\}$。旧方案按轴分连续子空间，本版让三个轴交错覆盖低、高频段。这里仍使用位置坐标；它没有把文字时间戳变成某个旋转频率。精确轴占比、索引排列和新版完整time ID生成规则未给，不能把这条整理者示意冒充已核实现。（§2.1。）

### 1.4 文字时间戳、输出坐标与长视频条件

Qwen3-VL v2将上一版直接用绝对时间对齐位置ID的表达，改为在每个**video temporal patch**前放格式化文字时间戳，如`<3.0 seconds>`；训练同时包含seconds与HMS格式。文字时间戳进入语言输入并增加context长度，不能把它默认当成一个单独特殊token，也不由该描述决定所有三轴ID。频段交错与真实时间的文字表达分别承担位置和时间信息。（§2.3、图1。）

本版2D grounding采用`[0,1000]`归一化坐标，与上节Qwen2.5-VL按实际输入像素尺寸表示不同。输出点/box坐标、MRoPE网格坐标与3D任务的虚拟相机坐标是不同对象；转回原图或作3D解释需保留各自尺度、相机与预处理条件，不能共用一个“位置”数值。（§3.2 Grounding/Spatial Understanding。）

普通视频评测最多2048帧/224K video tokens；VideoMMMU/MMVU每帧至多768 token，其余至多640，Charades-STA为4 FPS、其余2 FPS。API对照分别只输入Gemini512、GPT-5 256、Claude100帧，作者明确不能保证完全公平。Appendix B的instruct/thinking提示与秒时间戳输出条件也不同；这些数字不能全部归因于MRoPE或timestamp单项。（§5视频评测、Appendix B。）

图3的needle测试则使用235B-A22B-Instruct、1 FPS与动态分辨率：30分钟/256K报告100%，约2小时/1M通过YaRN外推报告99.5%。任务是插入关键帧的定位/问答，不证明任意长视频推理。原文说保持constant visual token budget，图横轴却列128K/256K/512K/768K/1024K；具体预算调节未披露，不能解释成所有时长最终序列同长。（§5.12.3、图3。）

## 2. 量化对象不只是一份模型名称

| 部分/张量 | 量化问题 | 本轮证据范围 |
|---|---|---|
| 视觉编码器的权重与激活 | 图像特征与分辨率变化怎样影响误差 | MBQ 表 6 有独立视觉编码器量化消融；不能据此推广全部视觉编码器 |
| 连接器 | 视觉信息如何进入语言隐藏空间，误差如何传入骨干 | MQuant 算法 1 将其纳入量化，但未提供独立连接器收益消融 |
| 语言骨干权重 | 一套共享权重应怎样兼顾不同 token 的输出误差 | [MBQ](../../methods/mbq.md) 与 [VLMQ](../../methods/vlmq.md) 的主要研究对象 |
| 语言骨干激活 | 动态范围、离群值、粒度和运行时量化 | MBQ 有 W4A8，VLMQ 主实验是 weight-only，MQuant 使用分模态静态网格；不能混为同一设置 |
| KV cache | 随序列缓存的键值状态，误差和显存随长度变化 | MBQ 与 VLMQ 未提出专门 KV cache 算法，不能把权重量化成果当作 KV 量化成果 |

缓存的键值差异、粒度选择、流式约束与格式见 [KV cache 量化的对象与粒度](../../theory/kv-cache-quantization-objects-and-granularity.md)。缓存的逻辑组织不决定精度策略；该页也比较 AKVQ-VL 按模态／层模式保护不同位置的方式，具体对象见本页第 8 节。

W3A16 描述权重与激活位宽，不完整描述视觉编码器、连接器、KV cache 和未量化算子。[均匀量化与分组](../quantization/uniform-quantization-and-groups.md) 定义的 scale、zero-point 与 group 仍需在每种对象上明确指定。

[Q-VLM](../../methods/q-vlm.md) §3.3 把视觉端量化作为改变后续语言层分布的一种方式，目标是减轻联合校准负担。这说明视觉端误差不仅影响视觉表示本身，还会影响语言层的校准目标与成本；但论文设计、视觉权重是否更新，以及公开代码是否启用视觉量化，应分别核对。

## 3. 为什么 token 数量会影响校准

假设校准重构对所有 token 累积平方误差：

$$
J=\sum_{n=1}^{N}\|\widehat y_n-y_n\|_2^2
=\sum_{n\in v}\|D_n\|_2^2+\sum_{n\in t}\|D_n\|_2^2.
$$

若视觉位置有 100 个、回答位置只有 10 个，且每个位置的误差大小相同，那么视觉组对这个目标的贡献约是回答组的 10 倍。但这些重构误差未必按相同倍数影响回答质量；目标中 token 的数量优势与任务上的重要性是两件事。

Qwen2.5-VL v1的SFT数据约200万项，文字/多模态样本各50%，报告明确多模态样本消耗更多tokens与计算。因此按样本平衡并不自动平衡序列位置或重构目标；SFT/DPO阶段冻结ViT也不表示离线量化只需校准文字。模型训练配方与当前量化的模块/目标分别登记。（§2.3 Instruction Data、Training Recipe。）

Qwen3-VL v2的S0只训练merger，S1/S2/S3全参数训练，context为8192→32768→262144；普通SFT约1.2M样本、文字占1/3，Long-CoT又约1:1。报告讨论thinking/non-thinking训练分支，不能直接套用Qwen3的同一权重模式开关。它称从per-sample转为square-root-normalized per-token loss，却未给完整归约式、监督token定义或消融；不能自行写成$\sum\mathrm{loss}/\sqrt N$并称论文公式。样本比例、监督位置与loss归约都需分别核对。（§1、§3.1、§4.1–4.2、表1。）

该版Strong-to-Weak阶段以**text-only数据调整LLM**，接续教师输出监督与学生生成前缀上的logits KL；不能当成全部视觉模块的量化训练。Reasoning RL报告采用SAPO、用任务格式提示而非显式format reward，并另罚语言不一致；未给SAPO更新式，不替换成GRPO。工具轨迹初期只按答案/推理奖励会退化成一次调用，之后加入相对专家估计次数的奖励，说明架构本身不保证工具行为。（§4.3–4.5；软监督基础见[后训练与蒸馏](reasoning-post-training-and-distillation.md)。）

由此产生三个不同问题：

- **表示差异：** 两组激活的幅度和方向分布是否不同？它决定量化范围及二阶统计可能怎样变化。
- **数量差异：** 相同归约规则下，哪组被计入更多次？它取决于 mask、序列长度、求和或均值。
- **敏感性差异：** 相同扰动对指定目标造成多大影响？它取决于任务、层、梯度方向和扰动大小。

三者不能互相替代。PCA 中分开不等于对任务不重要；数量多不证明全都冗余；平均梯度小也不意味着可以任意删去这些 token。（MBQ 图 1、§3；VLMQ 图 2–4、§3–4）

[MBQ](../../methods/mbq.md) 用模态组的梯度统计调节缩放搜索目标；[VLMQ](../../methods/vlmq.md) 用局部模块梯度构造 token 加权二阶重构。它们都是修改代理目标的例子，不是视觉 token 剪枝方法。更通用的目标区别见 [层输出重构与二阶误差补偿](../../theory/layer-reconstruction-second-order-compensation.md)。

## 4. 校准序列、回答标签与 mask

图文校准样本可能包含“图像 + 用户提示 + 已知描述/回答”。在教师强制的自回归损失中，用当前位置预测下一个回答 token；提示和图像位置可不直接计入交叉熵，但会通过注意力影响回答，因而仍可能收到梯度。

例如序列为 `[图像位置，提示，回答1，回答2]`：`labels != -100` 标的是被保留的回答标签位置，计算下一 token 损失时还有移位。不能直接认为“loss 的非零位置”“取重构误差的回答位置”“最终影响回答的所有位置”是同一个集合。

MBQ 固定代码 a4d460df 的 Qwen2-VL 接入分别构造 `vision_mask` 和 `caption_mask`，后者来自回答标签；VLMQ 按模型模板构造校准样本，并丢弃视觉段被截断的样本。由此需要区分 padding mask、视觉位置 mask、回答监督 mask；更新图像展开方式后，不能沿用未对齐的 token 下标。（MBQ `qwen2_vl.py` 的标签与 mask 处理；VLMQ 附录 E.1）

[校准数据与量化范围选择](../../theory/calibration-and-range-selection.md) 在这里需额外记录：图文是否配对、描述来自何处、视觉预处理、模板、回答是否参与输入、各 mask、截断规则以及实际有效 token 数。使用回答进行离线校准本身不等于泄漏；关键是回答的来源与测试集是否独立，以及是否根据测试结果反复选择配置。

物理存储位置与语义位置也要区分：[MQuant 的 AIFS](../../methods/mquant.md) 可以把视觉 token 集中到序列前部，但必须携带原 position IDs，并把注意力 mask 的行列同时置换。否则普通下三角 mask 会改变谁能看到谁。该例说明，布局改变可以保持计算等价，条件是因果关系、padding 与 cache 映射一起维护。（MQuant v2，§3.1、附录 A.2/A.4）

## 5. 为什么不能把单算子加速当作多模态端到端收益

一次图像问答通常包含视觉编码、连接器、语言 prefill，以及逐 token 的 decode。prefill 一次处理已有图文上下文；decode 基于历史状态逐步生成。不同阶段的矩阵形状、计算与访存占比不同，低比特内核的相对收益也可能不同。

可用下面的时间分解理解测量口径：

$$
T_{\rm total}=T_{\rm preprocess}+T_{\rm vision}+T_{\rm connector}
+T_{\rm prefill}+\sum_{k=1}^{K}T_{{\rm decode},k}+T_{\rm other}.
$$

若未来引入端云协同，网络传输、排队和云端计算也需要单独计入；MBQ 与 VLMQ 没有提供这些成本的实测结论。只有语言线性层变快时，其余部分不会按同一倍数缩短。低位宽存储、反量化与 kernel 的关系见 [量化矩阵乘法的缩放与执行路径](../../implementation/quantized-matmul-scaling-execution.md)。

模型质量同样需要分任务检查。OCR、文档问答、一般图像描述和纯文本推理可能受不同误差影响；一个汇总平均分不能说明所有能力都保留。关于正负结果和可比条件，可继续阅读 [MBQ 与 VLMQ 的条件化比较](../../research/mbq-vlmq-comparison.md)。

当评测范围扩展到可信度维度时，还需要区分任务精度与社会性指标。已有的 LVLM 压缩基准把静态权重与动态 KV cache 分开、并同时报告识别、推理、幻觉、偏见与毒性等指标，其设计见 [VLM 压缩评测框架](../../implementation/lvlm-compression-benchmark.md)。

## 6. 模态行、特殊通道与被量化模块

设全部 token 的激活是 $X\in\mathbb R^{T\times d}$。[MASQuant](../../methods/masquant.md) v1 §4 按模态选择行、分别使用尺度；[SplitQ](../../methods/splitq.md) v1 §4.2 用模态统计选择列，再把全部 token 的列划为三组。后者有 $XW=\sum_jX[:,C_j]W[C_j,:]$，每个 token 都保留各组贡献；只有其 MAC 分支再选择文字行。模态来源、列统计标签与运行时路径是三层概念。

MASQuant 的主要实验只量化语言部分，Qwen2.5-Omni 限于 Thinker；SplitQ 主实验也以语言部分为中心，附录 A.4 才增加视觉编码器 W4A4 的有限测试。因此“多模态量化”可能指多模态输入进入共享语言层后的量化，不应自动解释为视觉、连接器、语言、音频生成和缓存全部低比特化。比较前应逐模块列出对象，而不只记模型名称。

Thinker之后的文字/语音依赖、音画时间对齐和code→波形的窗口条件，见[多模态感知与流式语音生成](multimodal-perception-and-streaming-speech-generation.md)。该结构说明与本节已核的量化模块范围分别登记。

## 7. 剪枝额外改变序列集合、深度与位置

降低位宽通常保留 token 集合，视觉剪枝则删除序列中的向量。[CoRePrune](../../methods/coreprune.md) 表明，局部删除影响由 attention、Value 与当前输出的偏差、删除集合的方向抵消及重归一化共同决定；单 token 分数不能直接相加，早删与晚删也改变后续表示和传播长度。因此小梯度或小 attention 都不能直接证明可删除。

物理 gather 后还需决定 position IDs。[LayerPos](../../methods/layerpos.md) 区分原编号的稀疏位置与重新连续编号；它们改变幸存 token 的相对 RoPE 距离，并在感知和定位任务上产生不同取舍。位置策略需贯穿每层 prefill 与 decode，不能仅靠保持序列顺序保证计算关系不变。删除数、删除深度、删除集合与位置策略是四个应分别控制的变量。

[TensorRT Edge DART接入](../../implementation/visual-token-pruning-runtime-integration.md)给出同一keep-list如何更新embedding、DeepStack、mRoPE续行与draft输入的实例；共同子序列需要落实到全部消费者。

[MWOP](../../methods/mwop.md)则保留序列位置，分别减少每头的模态交互与共享FFN的模态执行通道。交互数、执行宽度、序列长度和权重存储是不同预算。

### 7.1 attention 总量、集中度与所关注对象是三件事

[SAPrune](../../methods/saprune.md) 用动作 query 的视觉 top-$k$ attention mass 选择剪枝层。对于某个 query，或相同归约规则下跨 query/head 的平均权重，设视觉权重为 $a_i\ge0$、视觉总量为 $M_v=\sum_{i\in V}a_i>0$。令 $p_i=a_i/M_v$，就有下面的直接分解：

$$
S_k=\sum_{i\in\operatorname{Top}_k(a)}a_i
=M_v\sum_{i\in\operatorname{Top}_k(p)}p_i
=M_v C_k.
$$

$M_v$ 描述相对于其他可见位置分给视觉的总 attention，$C_k$ 才是视觉内部 top-$k$ 的条件集中度。若没有固定或归一化 $M_v$，$S_k$ 的变化不能单独归因于视觉内部集中程度。（SAPrune v1，§2.2–3.2，式3–6；上式为整理者代数分解。）

两个教学反例说明其边界。视觉权重从 $(0.2,0.1)$ 变为 $(0.4,0.2)$ 时，top-1 mass 从0.2变0.4，但条件占比始终为 $2/3$；从 $(0.4,0.1)$ 换成 $(0.1,0.4)$ 时，top-1 mass 与总量都不变，受关注的 token 却换了。因而层间标量趋稳不能证明同一视觉对象已经稳定，也不能代替包含 Value 和删除后重归一化的输出误差。

### 7.2 最终 token 数不等于逐层工作量

设模型共 $L$ 层，在零起始层号 $s_1,s_2,s_3$ 的**输出后**逐次剪枝，令 $b_j=s_j+1$。若各段总 token 数为 $n_0,n_1,n_2,n_3$，单层同构计算的代价为 $f(n)$，则骨干的近似总工作量为

$$
F=b_1f(n_0)+(b_2-b_1)f(n_1)+(b_3-b_2)f(n_2)
+(L-b_3)f(n_3).
$$

选定层本身仍按剪前长度计算。非视觉位置应包含在 $n_j$ 中；attention 的二次项、线性层的一次项与选取/gather 开销也要分别计入。（SAPrune v1，附录 A.2，式20–24；这里用一般函数 $f$ 表示不同骨干的成本。）

用32层、剪枝点 $[2,16,26]$ 与视觉长度 $256\to128\to64\to32$ 作教学计算：各段层数是3/14/10/5，单看视觉位置的一次项，累计为 $3\times256+14\times128+10\times64+5\times32=3360$，相对 $32\times256=8192$ 为41.0%。这既不是最终12.5%的保留率，也不是完整模型 FLOPs 或实测时延。跨方法即使最后同为32 token，也须核对何层开始缩短、保留哪些非视觉位置及 routing 成本，才能解释实际速度差异。

整层删除则直接缩短语言骨干深度。[医学LLaVA案例](../../methods/medical-llava-prune-sft-quantize.md)按删层前后答案的句向量相似性选择层，再恢复微调与AWQ；这个输出代理与上面的token attention分数、相邻隐藏层变化有不同对象。

### 7.3 成员选择、重新接入与跨动作预算

剪枝还需说明选择作用于哪个集合、哪个时间范围，以及跳过者是否保留状态：

| 方法 | 选择发生在哪里 | 未选 token 及预算的含义 |
| --- | --- | --- |
| [TOPS](../../methods/tops.md) | LLM 前及指定语言层输出后，结合任务相关性、覆盖与多样性 | 后层只能继续缩小存活子集；表头名义 T 不是最终各层长度 |
| [CatchUp](../../methods/catchup.md) | 一次 prefill 的多个路由深度，从原始视觉集合重选 | 未选者冻结，之后可重新接入；以邻居状态变化近似补偿，不回填完整跳层计算；另付状态库/快照内存 |
| [FastVLA](../../methods/fastvla.md) | 每次机器人动作预测的 LLM 入口 | 本次删除不可恢复，下次用新视觉输入重选；历史集中度决定带宽内预算，不保证长期平均等于中心 ρ |

FastVLA 的 U 只度量固定 top 子集内部的均匀度，不保留该子集占全部分数的总质量，也不证明某个被删位置与任务无关。它跨预测保留统计队列，不跨步复用视觉 hidden；动作 chunk 内每个动作不等于一次新预算选择。位置策略也须按具体 adapter 核对，不能由核心模块的 gather 规则推定全部入口。

文本长文档的 [TokenGate](../../methods/tokengate.md) 则学习可删文档的 top-K，并用上层 attention bias 训练评分器及 LoRA。它在门所在层 attention 后、MLP 前缩短序列，默认下层 KV 仍完整，上层才缺少被删 token；另行裁剪下层 KV 的可选优化不混入主实验。它不是视觉专用分数，也不允许将一套固定 token 数直接视为各层同样的预算。四者的评分、状态和成本边界不同，性能比较应沿实际执行路径计量。

### 7.4 删成员、汇总内容与构造新表示

缩短视觉序列还要说明一个输出 token 代表什么。保留原成员、平均剩余区域与学习新的压缩表示，会改变后续语言层实际收到的证据；相同长度并不意味着相同信息或成本。

| 方法 | 输出怎样保留内容 | 预算与执行条件 |
| --- | --- | --- |
| [Bifocal](../../methods/bifocal.md) | 查询/覆盖细点加固定粗块剩余内容摘要，再于中层选子集 | 所核 LLaVA 的层平均 128 对应前半 224、后半 32；粗 token 也计预算，免训练 |
| [Varest](../../methods/varest.md) | 先全格分区合并、附中心/面积标签，再由 `[REL]` 选择晚层区域 | 标准层平均 128 对应 205/51；定位器训练后冻结，选择器与 VLM 适配需训练 |
| [SheafPrune](../../methods/sheafprune.md) | 在两张关系图上形成排名，仅保留原候选子集 | 首层前一次选择；必留结构在候选预算外，冻结 VLM 训练选择器 |
| [FoveaTree](../../methods/foveatree.md) | 浅层空间树指导删/合/留，中层树切割继续汇总存活单位 | 每原生时间单元的最终输出上限，不足不补；免训练，但第一阶段删除不可恢复 |
| [TTR-Compressor](../../methods/ttr-compressor.md) | 每个空间组拟合一个回归系数向量，再经 MLP 送语言模型 | 固定局部合并倍率；外层任务训练、内层每输入求解，推理参数固定 |

“覆盖所有原格”只说明每格曾贡献某个前期摘要，不说明可逆重建，也不保证晚层继续保留这些摘要。相反，top-k 选成员不直接把被删向量的内容转移给保留者；若早期文本状态已吸收视觉证据，那是另一个有条件的传播过程。训练时乘门保留行、推理时物理删除也需要分别说明，不能直接推定两条路径数值等价。

位置接口同样依输出语义变化：原成员可沿用自身 position ID；区域摘要可取质心、最高 attention 成员作锚，或增加中心/面积标签。锚定一个位置不等于编码了整个区域形状。比较成本时须同时记录实际逐层长度、结构 token、区域构造/选择/求解开销和 KV 生命周期；这些方法也都不因减少位置数就自动获得低比特数值表示。

### 7.5 输入选择、后置 KV 驱逐与 Value 放大有不同作用

[高分辨率三级剪枝](../../methods/hierarchical-query-aware.md)在语言层前，先按图像复杂度分样本预算、再按问题分裁块预算，最后选 patch。它需要评测集合的复杂度统计；平均比率固定不保证实际 token 数或 FLOPs 精确固定，截断、取整和有效区域都会影响数量。

[TwinPrune](../../methods/twinprune.md)另外区分 prefill 序列压缩与 prefill 后视觉 KV 驱逐。后者不能节省已经完成的预填；若首个答案 logits 在驱逐前已算出，且评分只读这个首步，分数就看不到之后的驱逐损失。这个条件取决于真实评分规则，不能只看基准名或回答长短；prefill 改动本身仍可影响首步。当前固定版本的合并细节和理论附录缺失，不能据概念主线推定完整执行契约。

[LoRe](../../methods/lore.md)则保留全部视觉位置，由模型生成区域框后，一次性放大对应的 V 缓存。固定当前 Q/K 时，attention 概率不变，被读取内容的向量贡献改变；后续 query 才可能间接变化。它不减少缓存位置，也不恢复视觉编码已丢失的细节。因此“保留什么”“缓存里还有什么”“已有内容怎样参与输出”是不同问题，需要分别验证。

### 7.6 查询依赖与长期状态是另一条边界

视频尚在输入、未来问题未知时，不能用当前问题的attention来决定永久保存什么。[ProtoKV](../../methods/protokv.md)因此维护固定远期统计，查询时生成伪KV；[DSCache](../../methods/dscache.md)则保存近期输入，查询到来时独立重算近期KV。两者的“近期”分别指原KV窗口和语言层输入缓冲，保存对象与重算成本不同。

[TGV-KV](../../methods/tgv-kv.md)用已知文本选择原KV子集，[EAKV](../../methods/eakv.md)按prompt attention熵分容量并合成残集锚点，[PRIM](../../methods/prim.md)用已知指令融合并压缩音视频与语言层token。少量原成员、统计模式、均值锚和频域新网格不能只按输出行数互换；其查询条件、状态生命周期、位置接口与实际成本见[视频压缩比较](../../research/video-compression-query-state-and-cost.md)。上述机制也不等于给所有KV数值降低位宽。

### 7.7 评分、区域覆盖与输出权重需要分别成立

同样输出少量视觉token，评分可以针对原成员、空间区域、连续坐标或摘要的读取权重；这些对象不能只按“重要性”互换。

| 方法 | 评分和分配服务什么 | 输出及适用条件 |
| --- | --- | --- |
| [RESTORE](../../methods/restore-vtr.md) | 基线选原成员，特征代表性选合并锚；簇大小和距离再调attention | 原成员＋平均摘要；免训练，合并仍可能损失OCR细节，特征簇不保证空间均匀 |
| [UHR-BAT](../../methods/uhr-bat.md) | 低分辨率查询attention跨尺度转移，区域内按均值保留/合并 | 多尺度原成员＋区域摘要；需适配训练，区域优先序截断可能清空后部区域 |
| [GridS](../../methods/grid-sampler.md) | 动作损失训练连续采样位置，配置给定每视图点数 | 插值特征＋坐标编码；完整视觉encoder先运行，训练任务相关不等于当前指令直接进入采样器 |
| [LiteLVLM](../../methods/litelvlm.md) | 低图文相似候选与CLS/Value上下文评分共同占预算 | 原成员子集；用于已有像素定位底座，dense像素编码/解码仍在 |
| [SPLIT-VLM](../../methods/split-vlm.md) | 层间变化指导区域预算，全局相似统计指导区内选点 | 原成员子集；免训练，预算守恒、覆盖论证和位置实现的未核条件见方法页 |

预算守恒、空间区域非空、特征误差小和下游任务正确是递进但不同的判断。区域内先产生一个候选，仍可能在最终截断时消失；每区有足够名额，也需实际选点覆盖不同特征簇。连续插值并不创造视觉encoder未提取的信息，高特征余弦也不证明空间位置覆盖或动作成功。

摘要还有独立的读取问题：均值只保留带成员数的一阶统计，后续attention不会自动把它当作多个原key。RESTORE的簇大小偏置只在相同logit/Value等理想条件下精确合并贡献；距离校正的经验改善不能当作内容可逆。对像素定位，还要确认dense图像特征是否另行送入解码器；对VLA，要区分每次模型调用与整个动作任务完成时间。具体实验表的模型、数据、预算、硬件和计时范围须沿方法页读取。

## 8. 难量化、不可删除与值得保护不能互相替代

[QAPruner](../../methods/qapruner.md) 把模拟 INT4 重构误差及通道范围与语义分数融合，用来选择保留视觉 token。这个代理直接测数值可量化性，不直接测删除该 token 后的任务损失；若 scale 在每 token 内独立计算，删掉别的 token 也不会在特征固定时改变它的 scale。它为量化与剪枝的联合选择提供实证，不能把难量化自动当成不可删除的定理。

[AKVQ-VL](../../methods/akvq-vl.md) 则保留 token 集合，按 attention 层模式保护文本或 pivot 的 KV 精度：TSA 层的文本主要 4 bit，PSA 层的 pivot 与 recent 用 16 bit，其余历史主要 2 bit。它的早层文本显著、后层枢纽显著是特定模型观测，原文中也有不出现 TSA 的骨干。模态标签、attention 代理、激活幅值、可删除性和量化敏感度应各自说明证据，不能共用一个“重要性”标签便认为可以直接交换策略。
[SpikeMLLM](../../methods/spikemllm.md)进一步改变激活的执行表示：按模态/层分配时间步，将量化整数分解成带符号的幅度位脉冲。它保留token集合，表示等价、任务质量与专用硬件收益分别核对。

## 9. 视觉encoder输入、LLM长度与特征码率分别计账

| 预算 | 改变什么 | 代表机制 |
| --- | --- | --- |
| 进入视觉encoder的patch数 | 视觉端实际编码的输入集合 | [CoVisco](../../methods/covisco.md)的codec候选选择 |
| 送入LLM的视觉长度 | prefill交互与后续KV的位置数量 | CoVisco的abstract/细节接口，或前述物理子集选择 |
| 每个视觉向量的编码码率 | 保存或传送特征的payload | [RDTok](../../methods/rdtok.md)的有限网格率失真分配 |

CoVisco的短abstract接口经过训练，所选输入patch仍参与视觉encoder；RDTok则保留全部位置，即使零码率重建为均值也不等于删行。减少payload不能直接换算为LLM attention/KV收益，减少送入LLM的视觉长度也不能直接按比例削减先前视觉计算。

### 7.8 选取时点、读取集合与可靠性分别判断

视觉压缩的“保留”至少要说明何时选择、哪些状态还可读取、指标在测什么。[RTPrune](../../methods/rtprune.md)在视觉投影后为整页OCR一次选高范数主体并合并补充信息，之后decoder读取同一压缩序列；[VisionPulse](../../methods/visionpulse.md)则在每个生成步按当前视觉mass限幅分配预算，再从候选视觉集合重选。后者少读某位置不等于永久释放其KV；要允许后续换回成员，仍需保留或恢复其可读状态。两篇的保留率不能直接比较为相同内存节省或同一质量协议。

被删的背景也可能承担任务之外的作用。[SAP](../../methods/safety-aware-pruning.md)研究背景删除后，语言层attention在恶意前景上的相对集中；[CAGE](../../methods/cage.md)则用视觉编码器的选择代理，使强受扰动特征更容易通过压缩。它们分别测越狱ASR与扰动下问答正确率，不能合成一个“安全分”。前者的熵与后者的CLS attention统计属于不同层、不同归一化域；分布扩散或集中本身都不是通用可靠性保证。

因此在固定输入、位置和预算之外，还要声明攻击知识、扰动/越狱协议、干净能力，以及测量的是本步读取、常驻容量还是完整生成时间。更多位宽、校准与OOD的区别见[质量评测](../../implementation/model-quality-evaluation.md)。

## 10. 保护重要信息，还要说明监督对象与成本发生在哪个阶段

“重要性”既可决定量化误差代价，也可决定蒸馏loss权重、训练数据或梯度方向；它们不共享一个可直接互换的分数。下面五项均依据ICML 2026 / PMLR 306正式版，各方法页保留实际代码版本与未闭合的实现条件。

| 方法 | 保护或迁移什么 | 训练/校准多做什么 | 推理收益应从哪里举证 |
| --- | --- | --- | --- |
| [ImpQuant](../../methods/impquant.md) | 关键token的线性输出重构；离群与普通激活的分辨率 | 文字attention、视觉重复/置零探针、加权Gram与权重量化 | 低比特权重/激活与匹配后端；未减少位置数 |
| [GRACE](../../methods/grace-vlm.md) | 可信度加权的词表目标与视觉位置关系 | 冻结大教师前向、小学生权重/尺度QAT、逐图Gram和loss控制 | 较小学生与实际打包低比特权重；fake quant checkpoint不足以证明速度 |
| [ZwZ](../../methods/zooming-without-zooming.md) | crop里可辨细节到整图自主检索的迁移 | crop教师问答/共识、带框整图与学生RL | 少掉工具调用和重复视觉编码；回答仍自回归生成 |
| [VGS](../../methods/decomposed-opd-vlm.md) | 教师看到图后的分布变化，同时保护语言匹配 | 学生rollout上有图/无图四分布与额外loss | 只部署较小学生；该目标本身未给同学生内核加速 |
| [Align-TI](../../methods/token-interaction-distillation.md) | 指令加权视觉对齐与一步学生偏离后的转移 | attention权重、候选词、分支mask和扩展前向 | 普通小学生的规模；训练分支不带到推理 |

ImpQuant把因子乘在误差前，平方目标系数为p²；GRACE的熵门控与Align-TI的attention则直接乘loss。前者的重构Gram、后两者的输出/视觉对齐、VGS的分布比值不是相同“敏感性”。高attention、高置信、低冗余及高视觉依赖分别是不同代理，都可能受错误模型或校准分布影响，不能直接互作正确性证明。（ImpQuant §3.3；GRACE §3.2–3.5；Align-TI §3.1–3.2；VGS §3–4。）

同样，“蒸馏后更快”要区分学生变小、数值位宽下降，以及推理流程减少工具循环。训练需要教师或更多候选不表示推理也执行这些分支；推理不再调用教师也不表示离线成本为零。比较须分别记录数据制作/校准、学生训练与部署的实际模型、长度、硬件和后端；三项时延不能合成一个没有口径的加速倍数。不同监督与前缀的关系见[后训练与蒸馏](reasoning-post-training-and-distillation.md#4.2%20%E5%A4%9A%E6%A8%A1%E6%80%81%E8%92%B8%E9%A6%8F%E8%A6%81%E5%8C%BA%E5%88%86%E8%A7%82%E5%AF%9F%E3%80%81%E7%9B%AE%E6%A0%87%E5%92%8C%E5%89%8D%E7%BC%80)。

## 11. 多模态模型的计算预算落在哪里

沿训练适配器、编码媒体、预填充每层和解码每步查看一项改动，可以找到它实际省掉的工作。

| 方法 | 改在哪一步 | 什么工作减少 | 计量收益还要看什么 |
| --- | --- | --- | --- |
| [SIVS](../../methods/sivs.md) | 解码每隔若干步，用下一词候选方向刷新视觉选集 | 刷新间少读一部分视觉 K/V | 每次刷新需要视觉探针和候选，活动读取量与候选存储量分别计量 |
| [LiME](../../methods/lime.md) | 目标层把输入相关的缩放向量乘在共享 PEFT 增量上 | 独立适配器参数和重复的适配器计算 | 冻结底座照常执行，路由和混合仍在线，作者训练效率使用特定 GLUE 设置 |
| [Skip-It?](../../theory/vision-language-layer-skipping-conditions.md) | 视觉行跳过语言骨干的连续头部或尾部区间 | 选定层少更新视觉行 | 文字与视觉的依赖决定是否可跳，尾层冻结仍可留有视觉读取 |
| [SAISA](../../methods/saisa.md) | 各层从同一视觉特征得到自己的视觉 K/V | 免算视觉 query、attention 输出投影和语言 FFN | 各层投影及视觉 K/V 保留，首轮 FLOPs、首 token 延迟和逐步读取的成本各有口径 |
| [OmniFit](../../methods/omnifit.md) | 输入经过语言骨干时逐层缩短音画序列 | 后继层处理较少的媒体行 | 核文本下限、每种模态的存活 token 数、锚点和合并成本，再检查分层缓存与位置 |

例如想减轻长图像 prompt 的首轮负担，要看各层实际执行的视觉行和算子。只在生成期切换活动选集，首轮的视觉计算仍然存在。想减轻持续解码的设备负担，则要看每个 query 实际读取的 K/V 字节。即使某层只对文本发出 query，它仍可读到全部视觉 K/V。逐层缩短输入能同时改变两项成本，前提是实际执行短序列并按层建立缓存。若权重、位置或缓存布局也随方法改变，需在同一设备上固定对照条件后分别计时。

## 12. 读入、取证与推理生成的成本

[CoRe](../../methods/core-vision-text-compression.md)把要读入的长文档排成图，用同一模型的文本视图指导图像视图后训练。推理时仍要编码文字图，再生成文本答案。[ImgCoT](../../methods/imgcot.md)则用参考推理的版面图训练码本，任务输入为文本问题，语言模型在回答前自回归地生成少量码本向量。两者的 token 数分别对应读入的提示和生成的中间推理，不能拿一个输入压缩比去估计另一个方法的生成延迟。

对原生图像，[HiDe](../../methods/hide.md)先从图文 attention 提取区域并重组，再把原图和紧凑图一起给模型回答。[RTAF](../../methods/rtaf.md)从更小的整图开始，让模型选择直接答、回原图取局部或提高所见分辨率。HiDe 在重组图上保留框间左右、上下次序，RTAF 在多次交互中按需要加入新视图。两者需要原图像素可取。固定原图时，问题的变化仍可改变要看的局部。计量整次问答要纳入定位、图像处理、工具轮次、视觉编码和新增上下文。

两篇都列出 Qwen2.5-VL 7B 在 HRBench 4K 上直接答题，但 HiDe 表 1 的基线为 71.8%，RTAF 表 3 则为 68.2%。阅读论文中的准确率变化时，应各自对照同一篇的基线。

当瓶颈是长推理的串行生成，[DREAM-R](../../methods/dream-r.md)让两个模型读取题目和图像，由目标验证并在必要时替换草稿写的一段文字。端到端耗时取决于每步的草稿、验证、备选生成、提交和回滚，额外候选工作即使被并行隐藏也可能占用设备。步骤接受率要结合有效提交的文本长度和完整轮次成本解读。

ImgCoT 用码本限制中间推理表征。这里的输入、取证或推理步数指标描述需要处理多少位置或步骤。估算权重、激活和 KV cache 的字节，要分别看张量的形状、数值精度和布局。权重的形状由模型参数决定，激活和缓存还随处理与保留的位置数变化。

## 13. 任务输出决定要保留哪类证据

视觉向量进入下一阶段时，先问输出需要从中读到什么。相同的保留率可以覆盖不同区域，进而影响输出。要判断省下多少成本，还要看哪条路径实际少处理了位置、像素或训练梯度。下表的 SPROUT 直接给视觉分割模型准备点提示，可与经 LLM 生成分割指引的路径对照。

| 任务和方法 | 证据怎样到达输出端 | 质量和成本看哪里 |
| --- | --- | --- |
| 指代表达分割 [PAYN](../../methods/payn.md) | 给 LLM 均匀分散的视觉行，保留原位置间隔。分割端仍可读取原图或密集特征 | 用像素掩码 cIoU 评估。压缩主要作用于语言侧序列，整图视觉编码和掩码细化仍有成本 |
| 视频–文本情感识别 [WETR](../../methods/wetr.md) | 在触发层按两条查询选证据，再缩放幸存者的隐藏向量 | 用对应情感分类或极性指标评估。计时还需包含打分和跨模态重构 |
| 文字识别 [Detached Skip-Links 与 R-Probe](../../methods/detached-skip-links.md) | 正向融合浅层笔画特征，训练时切掉浅层的直接反传。探针另测哪些像素细节可重建 | 下游识别分数与探针像素 MSE 各有含义。停止梯度改变的是训练路径 |
| 长历史问答 [MemOCR](../../methods/memocr.md) | 逐块重写 Markdown，最终靠缩图后仍可辨认的标题和正文答题 | 预算约束最终记忆图的视觉 token。总开销包括逐块写稿、渲染、读图和生成 |
| 病理细胞核实例分割 [SPROUT](../../methods/sprout.md) | 在当前图内找核与背景原型，给同一张图的 SAM 生成正负点 | 每个核需要独立掩码。点提示生成和 SAM 分割需分别计时 |

例如文本问答可能只需读出一个词，实例分割还需保留相邻对象的分界。MemOCR 在写稿时控制字形大小，以便缩图后仍能读关键证据。原图 OCR 则需要把已有的笔画信号保留到识别端。

## 14. 动作预测和协同感知的预算

视觉语言动作策略（VLA）把相机、语言、机器人状态等输入转化为动作。一次预测可以给出多步动作供控制器执行，下一次查询再读取新观测。采集新画面与执行当前动作可以重叠。剪枝、早退和缓存改动的是这条链上的不同环节。车辆间协同问答也消费感知特征，还要先通过链路收集其他车辆的证据。

| 方法 | 改变的工作 | 需要保存或传递的信息 |
| --- | --- | --- |
| [EcoVLA](../../methods/ecovla.md) | 降低骨干的通道宽度，画面变化时做稠密查询并重选 | 相似度历史、全通道能量历史和下次可用的通道索引 |
| [AVA-VLA](../../methods/ava-vla.md) | 缩短同一观测下的潜更新循环，再交给连续动作头 | 当次编码观测、每步潜状态与退出分数 |
| [SpecPrune-VLA](../../methods/specprune-vla.md) | 缩短骨干的视觉序列，并按动作阶段调节选择 | 上次的选点索引、本次新图证据和查询内跨层累计分数 |
| [跨设备 VLA 部署](../../implementation/vla-xpu-characterization.md) | DP-Cache 复用中段去噪计算，V-AEFusion 重叠新观测编码和动作专家早期去噪 | 本轮去噪中间结果，或上一观测的 K/V 及新旧条件的交接 |
| [V2V-CCM](../../methods/v2v-ccm.md) | 先交换请求，再筛掉部分要发往融合端的 LiDAR 特征 | 问题意图、覆盖摘要和入选视觉载荷 |

通道宽度和序列长度可以同时缩小，但需要把选择、稠密刷新、布局和设备争用计入时间。早退与去噪缓存要看实际执行的步数及每步代价。用上一观测的 K/V 可让动作专家提前启动，代价是早期动作状态基于旧画面。跨车传输则先看省下多少载荷，再看一轮请求交换是否抵消这笔节省。

比较时从输出倒推计时边界。模型完成一次动作块的时间能估计[动作供给](../../implementation/vla-cpu-action-chunk-execution.md)，而新观测多久能改变动作还受块内执行窗口、采集和排队约束。固定观测下的误差和离线路点碰撞指标各衡量局部输出。闭环模拟会把动作结果反馈为下一次观测，实机任务还会遇到传感、控制和通信延迟。设备推理、模拟闭环与实机的耗时和质量应各自对照原实验。

## 来源身份

- EcoVLA: Environment-Aware Adaptive Pruning with Interleaved Inference Orchestration for Vision-Language-Action Models，ICML 2026 / PMLR 306，huang26h，§3–4、图 2。`https://proceedings.mlr.press/v306/huang26h.html`。
- Think Less, Act Early: Reinforced Latent Reasoning with Early Exit in Vision-Language-Action Models，ICML 2026 / PMLR 306，lei26e，§3、表 2。`https://proceedings.mlr.press/v306/lei26e.html`。
- SpecPrune-VLA: Accelerating Vision-Language-Action Models via Action-Aware Self-Speculative Pruning，ICML 2026 / PMLR 306，wang26jj，§4–6。`https://proceedings.mlr.press/v306/wang26jj.html`。
- Characterizing Vision-Language-Action Models across XPUs: Constraints and Acceleration for On-Robot Deployment，ICML 2026 / PMLR 306，zhou26e，§3–5。`https://proceedings.mlr.press/v306/zhou26e.html`。
- Ask Less, See More: Communication-Conditioned Token Pruning for Vehicle-to-Vehicle Cooperative Autonomous Driving with Multimodal Large Language Models，ICML 2026 / PMLR 306，sun26y，§4、表 1–2。`https://proceedings.mlr.press/v306/sun26y.html`。

- PAYN，ICML 2026 / PMLR 306，liu26gt，§3–5。`https://proceedings.mlr.press/v306/liu26gt.html`。
- WETR，ICML 2026 / PMLR 306，liu26o，§3–4。`https://proceedings.mlr.press/v306/liu26o.html`。
- Detached Skip-Links and R-Probe，ICML 2026 / PMLR 306，yuan26n，§3、§5–6。`https://proceedings.mlr.press/v306/yuan26n.html`。
- MemOCR，ICML 2026 / PMLR 306，shi26l，§3–4。`https://proceedings.mlr.press/v306/shi26l.html`。
- SPROUT，ICML 2026 / PMLR 306，zhang26ey，§3–4。`https://proceedings.mlr.press/v306/zhang26ey.html`。

- DREAM-R，ICML 2026 / PMLR 306，hu26ai，§3–4。`https://proceedings.mlr.press/v306/hu26ai.html`。
- HiDe，ICML 2026 / PMLR 306，liu26bc，§4–5。`https://proceedings.mlr.press/v306/liu26bc.html`。
- ImgCoT，ICML 2026 / PMLR 306，chen26gy，§3–4。`https://proceedings.mlr.press/v306/chen26gy.html`。
- Awakening Visual Reasoning / CoRe，ICML 2026 / PMLR 306，xi26c，§2–3。`https://proceedings.mlr.press/v306/xi26c.html`。
- Reason with Thumbnails, Answer with Focus，ICML 2026 / PMLR 306，wang26hh，§3–4。`https://proceedings.mlr.press/v306/wang26hh.html`。

- SIVS，ICML 2026 / PMLR 306，wang26ej，算法 1。`https://proceedings.mlr.press/v306/wang26ej.html`。
- LiME，ICML 2026 / PMLR 306，kowsher26a，§3。`https://proceedings.mlr.press/v306/kowsher26a.html`。
- Skip-It?，ICML 2026 / PMLR 306，hartman26a，§4。`https://proceedings.mlr.press/v306/hartman26a.html`。
- SAISA，ICML 2026 / PMLR 306，yuan26c，§4。`https://proceedings.mlr.press/v306/yuan26c.html`。
- OmniFit，ICML 2026 / PMLR 306，wang26kd，§5 和附录 D。`https://proceedings.mlr.press/v306/wang26kd.html`。

- ImpQuant，ICML 2026 / PMLR 306，zhou26c；`https://proceedings.mlr.press/v306/zhou26c.html`。
- GRACE，ICML 2026 / PMLR 306，chen26am；`https://proceedings.mlr.press/v306/chen26am.html`。
- Zooming without Zooming，ICML 2026 / PMLR 306，wei26j；`https://proceedings.mlr.press/v306/wei26j.html`。
- Decomposed On-Policy Distillation for Vision-Language Reasoning，ICML 2026 / PMLR 306，yoon26f；`https://proceedings.mlr.press/v306/yoon26f.html`。
- Beyond Next-Token Alignment，ICML 2026 / PMLR 306，chen26gr；`https://proceedings.mlr.press/v306/chen26gr.html`。

- RTPrune，ICML 2026 / PMLR 306，wan26d；`https://proceedings.mlr.press/v306/wan26d.html`。
- VisionPulse，ICML 2026 / PMLR 306，xu26w；`https://proceedings.mlr.press/v306/xu26w.html`。
- Understanding and Mitigating Token-Pruning-Induced Vulnerabilities in VLMs，ICML 2026 / PMLR 306，wang26fm；`https://proceedings.mlr.press/v306/wang26fm.html`。
- On the Adversarial Robustness of Large Vision-Language Models under Visual Token Compression，ICML 2026 / PMLR 306，zhang26dl；`https://proceedings.mlr.press/v306/zhang26dl.html`。

- 本页第7.7节：RESTORE（cho26b）、UHR-BAT（dang26a）、GridS（feng26x）、LiteLVLM（lee26e）、SPLIT-VLM（lee26ap），均为ICML 2026／PMLR 306正式版；`https://proceedings.mlr.press/v306/cho26b.html`、`https://proceedings.mlr.press/v306/dang26a.html`、`https://proceedings.mlr.press/v306/feng26x.html`、`https://proceedings.mlr.press/v306/lee26e.html`、`https://proceedings.mlr.press/v306/lee26ap.html`。具体算法、证据和未核边界见相应方法页。

- 本页第7.6节：ProtoKV（`minh26a`）、DSCache（`pang26a`）、TGV-KV（`liu26ar`）、EAKV（`hu26ab`）、PRIM（`li26hv`），均为ICML 2026 / PMLR 306正式版；对应登记为 `https://proceedings.mlr.press/v306/minh26a.html`、`https://proceedings.mlr.press/v306/pang26a.html`、`https://proceedings.mlr.press/v306/liu26ar.html`、`https://proceedings.mlr.press/v306/hu26ab.html`、`https://proceedings.mlr.press/v306/li26hv.html`，具体范围与未核边界见各方法页。

- Hierarchical and Query-Aware Visual Token Pruning for High-Resolution LVLMs，arXiv:2610.24102v1，`https://arxiv.org/abs/2610.24102v1`；三级预算与首层前选择。
- TwinPrune: Density-Aware Two-Phase Token Pruning for Vision-Language Models，arXiv:2610.17530v2，`https://arxiv.org/abs/2610.17530v2`；阶段分工与首步评分条件，缺失附录另列于方法页。
- Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning，arXiv:2610.27341v1，`https://arxiv.org/abs/2610.27341v1`；区域映射与 value-only 干预。

- Bifocal，arXiv:2610.18399v2，`https://arxiv.org/abs/2610.18399v2`；粗细表示与两阶段预算。
- Varest / Just Respect the Semantics，arXiv:2610.18690v2，`https://arxiv.org/abs/2610.18690v2`；语义分区、区域标签与中层选择。
- SheafPrune，arXiv:2610.13263v1，`https://arxiv.org/abs/2610.13263v1`；传播排名、候选与结构预算。
- FoveaTree，arXiv:2610.16744v1，`https://arxiv.org/abs/2610.16744v1`；存活空间树与时间单元输出上限。
- Rethinking Sequence Compression with Test-time Regression，arXiv:2610.31574v1，`https://arxiv.org/abs/2610.31574v1`；局部回归压缩与外层任务训练。

- Qwen3-VL Technical Report（`https://arxiv.org/abs/2511.21631v2`），`arXiv:2511.21631v2`；架构/DeepStack/位置/时间、必要训练与数据、视频及表11–12/图1/3条件，42页PDF关键原件回查。结构式为整理者示意；未核全部任务表、匹配processor/model、mask/频段/patch与运行。

- Qwen2.5-VL Technical Report（`https://arxiv.org/abs/2502.13923v1`），`arXiv:2502.13923v1`；Approach架构/数据/训练、图1/表1与必要视频条件/表8，23页PDF关键页回查。计数/复杂度为结构推导；未核匹配processor、完整位置/窗口/补帧、全部任务表或模型/量化/性能运行。

| 来源 | 版本或快照 |
| --- | --- |
| Breaking Modality Heterogeneity in Low-Bit Quantization for Large Vision-Language Models（`https://arxiv.org/abs/2605.19929v1`） | `arXiv:2605.19929v1` |
| MASQuant: Modality-Aware Smoothing Quantization for Multimodal Large Language Models（`https://arxiv.org/abs/2603.04800v1`） | `arXiv:2603.04800v1` |
| Q-VLM: Post-training Quantization for Large Vision-Language Models（`https://arxiv.org/abs/2410.08119v3`） | `arXiv:2410.08119v3` |
| MQuant: Unleashing the Inference Potential of Multimodal Large Language Models via Full Static Quantization（`https://arxiv.org/abs/2502.00425v2`） | `arXiv:2502.00425v2` |
| MBQ: Modality-Balanced Quantization for Large Vision-Language Models（`https://arxiv.org/abs/2412.19509v2`） | `arXiv:2412.19509v2` |
| VLMQ: Token Saliency-Driven Post-Training Quantization for Vision-language Models（`https://arxiv.org/abs/2508.03351v2`） | `arXiv:2508.03351v2` |
| thu-nics/MBQ（`https://github.com/thu-nics/MBQ/tree/a4d460dfb4b1c07b5d1f3ddda6e86d1c90d6e7f1`） | `a4d460dfb4b1c07b5d1f3ddda6e86d1c90d6e7f1` |

- CoRePrune（`https://arxiv.org/abs/2609.26484v1`），v1；删除集合与深度条件。
- Layer-Aware Position Embeddings（`https://arxiv.org/abs/2609.23715v1`），v1；剪枝后的位置策略。
- QAPruner（`https://arxiv.org/abs/2604.02816v1`），v1；§3–4，剪枝与数值敏感度评分。
- AKVQ-VL（`https://arxiv.org/abs/2501.15021v1`），v1；§III、图 2、表 I，按模式保护 KV。
- SAPrune（`https://arxiv.org/abs/2610.05273v1`），v1；§2.2–3.2、附录 A.2，attention 标量与分阶段 token 成本。
