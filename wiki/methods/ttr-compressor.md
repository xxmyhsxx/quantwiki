---
title: TTR-Compressor：以输入相关的回归系数压缩序列
type: method
tags:
  - vlm
  - token-merging
  - sparse-attention
  - reconstruction
sources:
  - raw/papers/2026-10-26/ttr-compressor
  - raw/repositories/2026-10-26/ttr-compressor
updated: 2026-10-28
---

# TTR-Compressor：以输入相关的回归系数压缩序列

TTR-Compressor 把一组 token 构造成回归观测，用拟合系数作为一个新 token。输入之间的相关性共同决定系数，因此它不同于独立评分后的加权池化。它既可生成稀疏 attention 的块路由摘要，也可替代视觉 spatial merger；前者帮助选择要读取的原 KV，后者直接缩短语言模型的视觉输入。

“Test-time”指训练和推理都为每个当前输入求一次系数，推理期间学习参数固定，不做梯度更新。其外层压缩目标需要随任务训练，不是免训练的视觉剪枝插件。

本页依据 arXiv:2610.31574v1 的方法、理解/应用、对偶/冗余/数值附录和代表结果，并定向核 commit `29f643f1348a4b3893f4740433b1fc8b8c39b2e7` 的 `FlashHyDen/compressor.py`、语言摘要/路由接入、`topk_head_softmax.py` 的分组与因果选择局部，以及 `Qwen3VLVisionPatchMerger`。未完整核验稀疏 attention kernel、全部训练配置/模型路径或设备运行。

## 1. 回归的观测、参数和输出

设一组 $X\in\mathbb R^{T\times d}$，每个 token 产生 d 维 key 和标量 target：

$$k_t=x_t/\|x_t\|_2,\qquad v_t=a^\top x_t,\qquad
h^*=\arg\min_h\tfrac12\|Kh-v\|_2^2+\tfrac12h^\top Dh.$$

$K\in\mathbb R^{T\times d}$、$v\in\mathbb R^T$，输出 $h\in\mathbb R^d$。实际实现用稳定的 normalize 处理零向量。$a$ 是跨输入共享的可学习投影，$D=\operatorname{diag}(\operatorname{softplus}(\rho))$ 为正对角正则；每次输入改变的是 $K,v,h$，不是推理时的 $a,\rho$。所有观测权重为 1，target 不是答案标签或显式 token 重要性，而是经外层任务损失学出的测量。

keys 归一化而 targets 保留本地输入幅值，使方向几何与测量响应分工。若 keys 直接用 X、targets 用 Xa，静态 a 能精确拟合**残差项**；若两者都使用归一 K，亦有 Ka 可由 a 精确拟合。但正则最优解仍是

$$h^*=(K^\top K+D)^{-1}K^\top Ka,$$

一般不恒等于 a，仍可随 Gram 改变。论文的“趋向静态向量”动机不应改写成所有正则强度下严格输入无关，也不保证不对称归一化必保任务质量。（Constructing the Regression Problem；Key Normalization 消融。）

可选卷积只改变 target 构造：$v_t=a^\top[\operatorname{DWConv}(X)]_t$；key 仍由未卷积的当前本地 $x_t$ 归一化。先做 d 通道 depthwise 卷积，再投成标量，不是对标量 target 再卷积。

## 2. 为什么解小型对偶系统

正 D 令目标严格凸，正规方程为

$$ (K^\top K+D)h^*=K^\top v.$$

直接求解要处理 $d\times d$ 系统。令 $\widetilde K=KD^{-1/2}$，作变量代换 $g=D^{1/2}h$，得到单位正则的 ridge，再用 push-through 恒等式转换：

$$A_T=I_T+\widetilde K\widetilde K^\top,\quad
A_T\alpha=v,\qquad h^*=D^{-1/2}\widetilde K^\top\alpha=D^{-1}K^\top\alpha.$$

外面的 $D^{-1/2}$ 是恢复原系数坐标，不可漏掉。实现用 Cholesky 加三角求解，没有显式形成逆。复杂度为 $O(T^2d+T^3)$；T 取 4、9 或 64 且远小于 d 时才适合把主项简写成 $O(T^2d)$，不能将它当作任意长度的线性压缩器。

外层任务梯度经可微解更新投影与正则，而非只最小化内部拟合残差。对无卷积、$v=Xa$ 的基本形式，若 $A_d=K^\top K+D$、$g_h=\nabla_h\mathcal L$、$s=A_d^{-1}g_h$，固定 X 时：

$$\nabla_a\mathcal L=X^\top Ks,\qquad
\nabla_\rho\mathcal L=-\sigma(\rho)\odot h^*\odot s.$$

外层也可按任务配置更新产生 X 和消费 h 的网络。数学解唯一不代表有限精度求解无误差。（Efficient Dual-form Solution；Understanding TTR-Compressor；Dual-form 附录。）

## 3. 冗余为何不是简单相加

先取各向同性正则 $D=\lambda I$，有 $h=K^\top\alpha$、$\alpha=(KK^\top+\lambda I)^{-1}v$。每个权重受全部 key 相关性影响，还满足 $\alpha=(v-Kh)/\lambda$；它不是非负、和为 1 的 attention 权重，h 也不必处于输入凸包。

附录在**组内 key 相同、组间方向正交**的假设下给出：第 c 组有 $m_c$ 个 token、target 和为 $S_c$，则

$$h^*=\sum_c\frac{S_c}{\lambda+m_c}u_c.$$

例如 $\lambda=1$，三个同方向 u 与一个正交方向 w、targets 都为 1，得到 $0.75u+0.5w$。重复与独特方向比例为 1.5，而独立加和为 3；新增重复证据的影响递减。更一般地，两个系数是 $3/(3+\lambda)$ 和 $1/(1+\lambda)$，具体比例不能脱离正则强度。

这不是“所有稀有 token 都保留”的证明：target 可能不支持该内容，keys 也未必正交。可学习 D 把相关几何改为 $KD^{-1}K^\top$，对角权重既控制系数惩罚，也决定哪些通道的相似关系更重要。（Redundancy-Aware Weighting 附录。）

## 4. 语言摘要只负责路由，不替换原 KV

论文以 HiLS 为框架，345M 模型在 FineWeb 约 30B token、8K context 上训练，64-token 一块，每次选择最多 32 个远块，另保留 512-token 局部窗口。所核代码先压缩 **attention 输入 hidden states**，每块得到完整 hidden 宽度的 h，再共享正常 $W_k$、K normalization 和块尾 RoPE，得到块路由 key；不是先给每个 KV head 各解一次回归。

当前 token 的 routing query 用 $W_q$ 加配置中的 rank-64 校准投影，做 query 归一化及该 token 位置的 RoPE。所核 GQA 配置有 16 query heads、2 KV heads；每个 KV head 对应 8 个 query heads。选择并非全模型共用一份，也非 16 个头完全各自选索引：

1. 每个 query head 与所属 KV head 的块摘要 key 计算 scaled dot product。
2. 用该 head 的局部 attention LSE 与全部有效远摘要 LSE 的 `logaddexp` 作归一常数；对每块得到归一后的 log 权重。
3. 在同一 KV 组的 query heads 上取最大值，为每个 query token、每个 KV head 选最多 32 块，索引 shape 为 B×L×2×32；后续仍保留各 query head 的分数。
4. 稀疏 attention 读取这些块的**原始 K/V**，按框架的层级权重与局部输出汇合。

对零起始 query 位置 i，所核候选块编号 b 需满足 $b<\lfloor(i-512+1)/64\rfloor$，排除未来块及与局部窗口交叠的块。完整块可预先生成摘要，但较早 query 仍不能读取未来信息。kernel-5 双向 depthwise 卷积只在本块 target 支路内运行，不跨块；因果安全还依赖上述路由可见边界，不能单凭“块内卷积”保证。

decode 缓存完整块的投影后摘要，保留至多 63 个未满块输入，凑满后再解。原 K/V 仍由实际 attention 使用，不能把“一块一个摘要”计成所有原 KV 的容量缩减。（Block-wise Sparse Attention；`_compute_x_chunk_summaries`、`online_softmax_topk_head` 的 GQA 和 masked 选择局部。）

## 5. 视觉 merger 与实际数值顺序

视觉路径每 $2\times2$ 或 $3\times3$ 邻域回归成一向量，再由两层 MLP 投到语言宽度。`Qwen3VLVisionPatchMerger` 的主流程为：输入 LN → key 稳定归一化；target 支路用 LN 后输入做可选整空间平面的 $3\times3$ depthwise 卷积 → 标量投影；按合并组构造 Gram/求解 → 输出 LN/MLP。

卷积恢复完整 spatial plane 后运行，可跨合并组，但不跨不同图像或时间平面。跨组信息只进入 targets，Gram 仍由本组合并前的 keys 构造。主 merger 与 DeepStack merger 的输入 LN 分别遵循 per-patch / post-shuffle 宽度配置，不能把所有调用都写成同一个逐 patch LN。这里“target 保留幅值”是对该本地 LN 后输入而言，不是保留原始像素亮度。

固定代码补了两项论文公式未展示的数值条件：

- 正则实际为 $D_{jj}=0.01+\operatorname{softplus}(\rho_j)$，默认初始化为 0.1；语言配置和视觉默认均有此下限。
- key 先 FP32 normalize，再转输入 dtype 舍入，之后转回 FP32；target 的卷积/投影使用输入 dtype，再转 FP32。Gram、正则和 Cholesky 在 FP32，输出再转回输入 dtype。视觉求解块还显式关闭 autocast，因此不能把局部 FP32 solve 描述成整个压缩链无低精度舍入。

基础回归模块 2d 参数只计 a 与正则；本次语言实际调用一个完整宽度的 compressor。语言 kernel-5 卷积另加 5d，视觉 kernel-9 另加 9d，不含 LN、输出 MLP 或骨干参数。

作者用 Qwen3-VL ViT 与 Qwen3-4B-Instruct：先在 LLaVA-558K 只训 merger 一 epoch，再在约 1.3M 图像/多图/视频 instruction 样本上联合训 merger 与语言模型一 epoch。2×2 的十指标均值为 MLP 54.93、TTR 55.92、TTR-Conv 56.03；3×3 Conv 为 54.85，同网格无额外边界时 token 数为 2×2 的 4/9。这不是每项都改善，也不能与 [Varest](varest.md) 或 [Bifocal](bifocal.md) 的相对保留率直接排名。

语言 RULER 检索评测用于观察摘要路由质量；部分 commonsense benchmark 上下文过短而没有激活稀疏路径，不能用其成绩证明远块选择有效。训练 wall-clock 与短组理论复杂度也不能代替任意部署的推理加速结论。本项目未训练、导入执行上游模型或测量设备结果。

## 来源身份

- Rethinking Sequence Compression with Test-time Regression，arXiv:2610.31574v1，`https://arxiv.org/abs/2610.31574v1`。
- Sphere-AI-Lab/ttr-compressor，commit `29f643f1348a4b3893f4740433b1fc8b8c39b2e7`，`https://github.com/Sphere-AI-Lab/ttr-compressor/tree/29f643f1348a4b3893f4740433b1fc8b8c39b2e7`。
