---
title: UHR-BAT：多尺度遥感 token 的区域保留、合并与硬预算
type: method
tags:
  - vlm
  - token-pruning
  - token-merging
sources:
  - raw/papers/2026-10-29/uhr-bat
  - raw/repositories/2026-10-29/uhr-bat
updated: 2026-10-30
---

# UHR-BAT：多尺度遥感 token 的区域保留、合并与硬预算

UHR-BAT 针对超高分辨率遥感图像：小目标需要局部细节，土地布局和相对位置又需要全局上下文。它从多尺度视图提取特征，用低分辨率视图的查询 attention 给各尺度评分，在语义区域内保留高分 token、合并低分 token，最后截断到每尺度的硬预算。它使用适配训练，不能作为任意 VLM 的免训练插件理解。

本页依据 ICML 2026／PMLR 306 正式版 §3–4、附录 A–C，核读 commit `e40a792cbde051d0fd3ef98a4f0f223b9324609c` 的 K-means LongVA 分支 `llava_arch.py`、`language_model/llava_qwen.py` 及推理入口。SAM分支、外部权重 remote code 和真实模型运行未全核；论文的覆盖主张与实际截断限制分别保留。

## 1. 共享评分怎样跨尺度使用

论文从672、1344、2688、4032边长的视图取得视觉特征，将 patch 投影到语言宽度。式5在视觉表示上加入插值的二维位置嵌入及学习的尺度嵌入：$h_i^{(s)}=e_i^{(s)}+p_i^{(s)}+q^{(s)}$。位置说明同尺度的空间关系，尺度项区分相同归一化坐标下不同细节等级。

最低分辨率作为 anchor。论文式2把固定接口层的 text-to-vision attention 跨head、跨文本 token平均为 $a_i$。再把低分辨率分数重排成二维图，按 cell-center 坐标双线性插值到其他尺度，得到 $a_i^{(s)}$。这是转移一个评分场，不是运行高分辨率 attention 发现了更多小目标：若小目标在 anchor 上没有可分辨信号，插值本身不能创造它。

每尺度预算 $B_s$ 由配置给定，总视觉数满足 $\sum_s|\bar E^{(s)}|\le\sum_sB_s\le B$。论文要求高分辨率分更多名额，但没有给出根据输入自动求解 $B_s$ 的通用优化器。文本及生成 token另计，也不由视觉预算自动保证整请求不超上下文。

固定 `compute_multiscale_image_attention` 的真实主链为：编码各尺度→用base视图运行一次语言骨干→取末层输入，手工构造末文本 query与图像key的attention→插值评分图。其配置默认base为672；函数注释仍提1344，不能只按注释判实际值。**末文本 query不同于论文的全文本平均。** 它还需要一次低分辨率语言前向，不能把压缩前成本写成只有ViT和插值。

## 2. 区域内保留和合并

各尺度分别形成不相交区域 $S_m$。论文附录 C.2 的 K-means 输入为归一化特征与加权二维坐标拼接；SAM方案则把像素标签按patch多数票映射到token。分组用于减少在同一类地物或局部结构上的冗余，不表示取得物体真值分割。

论文式9–11定义

$$\mu_m=\frac1{|S_m|}\sum_{i\in S_m}a_i,\quad
K_m=\{i\in S_m:a_i\ge\mu_m\},\quad R_m=S_m\setminus K_m,$$

$$\widetilde e_m=\frac1{|R_m|}\sum_{i\in R_m}h_i\quad(|R_m|>0).$$

均值以上的原成员保留局部细节，均值以下的成员以一个摘要保留粗上下文。有限非空区域的最大分数不小于均值，所以截断前 $K_m\ne\varnothing$；所有分数相同时论文会全部保留，没有低分摘要。

区域均值只能判断同一区域内部的相对高低。一个整体低分的小区域也会产生候选，正是它区别于全局top-k的地方；但这一步不保证候选最终存活。

高分辨率分组因此能在一定条件下补救anchor评分的漏检。按论文规则作教学例：小目标独立成区、唯一分数为0.1，另一区有两个背景token，分数均为0.3。目标仍因等于自身区域均值而进入候选；但背景区先输出两行，最终预算为2时目标被截掉，预算为3时才保住。若目标与背景混在同一区域，四个分数为“目标0.1、背景0.1/0.3/0.3”，区域均值0.2，目标会和低分背景一起平均成摘要，局部内容可能被稀释。可见独立分区、区域内保留/合并和最终预算是三道不同条件：插值没有创造目标分数，分组仍可能让目标贡献表示，但不能无条件挽救细节和最终覆盖。

## 3. 硬预算会再次改变覆盖

论文式12–13与算法1先按区域均值降序排列区域，再在区域内按分数排列保留成员，最后附上该区域的摘要；拼接后取前 $B_s$ 行。这里的top-$B_s$是**已排序候选序列的前缀截断**，不是把所有原成员和摘要再按同一个全局分数排序。

因此，§3.3提出的 $B_s\ge R_s$ 并不足以保证每个区域至少有一个输出。教学反例：两区域、$B_s=2$；高均值区域先产生三个保留成员，低均值区域只产生一个。取前两行会耗尽预算，第二个区域为空，即使预算等于区域数。正文和附录 C.4 的非空证明只覆盖**区域内候选构造**，不能越过这次截断推成最终全区域覆盖保证。

平均合并的重构误差为

$$\epsilon_m=\sum_{i\in R_m}\|h_i-\widetilde e_m\|_2^2=|R_m|\operatorname{Var}(R_m).$$

这是均值的平方误差恒等式。按子集方差分解，还可得到 $\epsilon_m\le |S_m|\operatorname{Var}(S_m)$；但数值小需要区域内特征确实紧凑，不能直接推出语言输出或小目标识别误差小。式19的“矩保持”是带原成员数的 $\sum_{i\in R_m}h_i=|R_m|\widetilde e_m$，不表示给每个输出行等权后总和、attention或下游任务都不变。

固定 K-means代码 `select_tokens_with_masks` 用严格 `a_i > mean`，等均值者进入摘要；所有分数相等时只产生一个均值摘要。它按簇顺序逐个消费 `remaining`，仍可能让后面的区域没有输出。聚类坐标在每个tile内归一化后重复使用，不能把这条代码路径描述成全图绝对二维坐标聚类；代码还使用学习的尺度/位置 residual，并在输出后经过 `multiscale_token_mlp`。这些差异影响论文与快照的对应，未测其质量后果。

## 4. 输出怎样进入语言模型

所核 `llava_qwen.py` 多尺度分支在选择前可计算base attention，再编码多尺度特征、调用选择器，把输出通过 `image_features_override` 插入原图像占位位置。`prepare_inputs_labels_for_multimodal` 为插入后的序列构造连续position ID；原图位置由特征中的视觉/尺度表示承接，没有对每个原patch继续保留完整一维序号。区域优先顺序也不是原raster顺序。

缩短的是后续生成骨干收到的视觉序列。低分辨率评分前向、各尺度编码、聚类和映射仍支付成本；所读分支可在评分与最终选择阶段再次编码特征，不能只按最终token数估计端到端时间。公开 `lmms_eval_model.py` 还可加载checkpoint remote code，本页没有取得该外部代码并据此确认所有评测入口相同。

## 5. 作者结果须对应具体预算和计时范围

附录 B以 LLaVA-NeXT架构、CLIP ViT-L/14-336和LongVA-7B初始化，用10K遥感图文对微调两轮。XLRS-Bench的四尺度预算为180/1320/1600/8000，共11100；MME-RealWorld-RS与RSHR-Bench为80/320/1600/4000，共6000。附录 A另给80/320/600/2000的资源示例，共3000，不能当作所有主表共同配置。

表1在XLRS-Bench的3080个样本上报告按子任务样本数加权的44.0，GeoLLaVA-8K为43.3；这些baseline按附录 B来自原基准论文，不是本项目同环境重跑。MME-RealWorld-RS表3的33.33为Position/Color/Count三项均值，Count仅14.00，不能由均值概括每项能力。

表4以压缩前131328视觉token为参照，4k/12k预算的Generation time为4.34/5.99秒，Total time为20.93/22.79秒。4k不是“整张图4秒”；总耗时也不随预算严格单调。附录 A报告RTX A6000 48GB的训练/推理资源示例，表4没有独立写清全部计时硬件与生成长度，不能据此比较其他论文的单请求速度。本项目未训练或运行模型。

与 [SPLIT-VLM](split-vlm.md) 相比，两者都关注区域分配，但UHR-BAT在区域内构造均值摘要且最终按优先序截断；SPLIT按区域配额选原成员。与 [RESTORE](restore-vtr.md) 相比，本方法没有提供同样的簇大小attention校正，矩恒等式不能代替该接口。

## 来源身份

- UHR-BAT: Budget-Aware Token Compression Vision-Language Model for Ultra-High-Resolution Remote Sensing，ICML 2026／PMLR 306，dang26a；`https://proceedings.mlr.press/v306/dang26a.html`。
- Yunkaidang/UHR-BAT，commit `e40a792cbde051d0fd3ef98a4f0f223b9324609c`；`https://github.com/Yunkaidang/UHR-BAT/tree/e40a792cbde051d0fd3ef98a4f0f223b9324609c`。论文另列RL-MIND入口，不假定两个地址的历史相同。
