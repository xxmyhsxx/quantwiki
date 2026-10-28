---
title: Varest：语义变分辨率合并与中层视觉选择
type: method
tags:
  - vlm
  - token-merging
  - token-pruning
sources:
  - raw/papers/2026-10-26/varest
updated: 2026-10-28
---

# Varest：语义变分辨率合并与中层视觉选择

Varest 先按物体边界和文字区域把视觉 patch 合并成不同大小的区域，让早期语言层读取全图的粗细表示；在 decoder 中点，再由学习的相关性寄存 token 选择后半段继续保留的区域。它压缩的是视觉序列，不是权重或激活位宽。

与 [Bifocal](bifocal.md) 的固定粗块加原始细点相比，Varest 的区域边界和区域大小由语义线索控制，且需要训练定位器、选择器并适配 VLM。本页依据 arXiv:2610.18690v2 的 Method、主要结果、详细合并/训练/预算/缓存/效率附录；没有核读配套代码的完整执行链，也未运行训练或模型。

## 1. 从边界场形成预算内的区域

两个轻量定位器分别从像素预测邻格边界 $B_{ij}$ 和格子的文字概率 $T_i$。物体定位器以 DINOv3 特征余弦距离作监督，文字定位器以 EasyOCR 框接触哪些格子作监督；两者先单独训练，VLM 适配与推理期间冻结，教师不在线运行。

融合边界为

$$B^*_{ij}=\max\{B_{ij},0.25|T_i-T_j|\}.$$

后项保护文字与非文字的过渡，避免物体内部边界弱时把文字一并抹平。对 $N$ 格、合并预算 $K_m$，LLaVA-1.5 取 $r_m=K_m/576$，按

$$T_i>\tau(r_m),\qquad \tau(r_m)=1-\tfrac12\operatorname{clip}(r_m,0,1)$$

划分文字/非文字组。预算越紧，阈值越高，优先保护的文字格越少；“保留文字原分辨率”受检测结果和配额限制，不是无条件保证。

在单个视图上令总预算为 $M$，有 letterbox padding 时先预留一个 padding token，内容预算 $C=M-1$，否则 $C=M$。非文字 reserve 的计算不是直接把每个物体当作一个名额：先在完整对齐网格按最弱平均边界合并；以每格右/下边界较大值的 0.75 分位数为参考，记录第一次合并代价严格越过此值后的区域数 $k_0$，没有越过则取 1。然后

$$k_{\min}=\max\{1,\min(k_0,\operatorname{round}(M/2))\}.$$

两组均非空时，若文字格数 $n_t$ 满足 $C-n_t\ge k_{\min}$，文字逐格保留，其余配额给非文字；否则先给非文字 $\min(k_{\min},C-1)$，剩下给文字，再按各组实际格数截断，将空余依次回给非文字、文字。某组为空则由另一组使用可用容量。附录使用 ties-to-even 取整。这保证预算紧时文字也能合并，不会挤掉全部非文字上下文。（Method and Training Details，Token-Budget Allocation。）

例如无 padding、$C=10$、$k_{\min}=3$、文字 6 格时，给文字 6、非文字 4；若文字 9 格，则先给非文字 3、文字 7，文字组必须压缩。此为教学配额例，不是模型实验。

## 2. 区域合并、位置与覆盖

每组从一格一区开始，优先合并共享边界均值最小的一对：

$$d(R,S)=\frac{\sum_{(i,j)\in E(R,S)}B^*_{ij}}{|E(R,S)|}.$$

合并后对邻区维护边界权重之和与边数之和，重新相除；不能把两个旧均值不加权平均，否则长短边界的贡献会改变。文字与非文字不跨组混合。

分组会形成不连通分量。如果分量数多于配额，仅允许相邻格合并就无法达到目标。附录因此预先按质心最近连接分量，添加 $10^3+$距离的高代价桥。桥进入同样的 sum/count 更新，较晚才可能被合并；最终一个区域**可能空间不连通**。物体边界是合并偏好，不是永远禁止跨越的硬约束。

每格恰属于一个输出区域，区域表示为

$$z_R=\frac1{|R|}\sum_{i\in R}x_i+\operatorname{MLP}\!\left(c_x(R),c_y(R),\sqrt{|R|/N}\right).$$

$x_i$ 为 projector 后的格向量；中心按格中心坐标归一化，第三项为面积占比的平方根。MLP 是 3→256→LLM 宽度。位置标签提供中心和范围提示，不能恢复不规则区域的完整形状，平均也会损失细节。区域按第一成员的 raster 索引排序，初始序列使用连续 decoder position ID；额外的二维区域标签与一维位置 ID 职责不同。合并位置与 [VLM 的原生四邻 merger](../fundamentals/model/vision-language-model-tokens-and-quantization.md)不同，不能直接套用其几何或位宽结论。

NeXT 对 base view 和拼接去 padding 的高分辨率 view 分别分配、构造区域，坐标在各自视图内归一化；预算按 cell 数分配，native 长度还计入 newline，实际不输出 newline。容量与整数约束可能使实际层平均偏离请求值，不能将单视图 $N=576$ 公式直接套用所有图像。

## 3. 四个 [REL] 怎样选择后半段视觉输入

四个学习的 `[REL]` 向量放在用户 prompt 后、assistant-turn prefix 前。它们可因果读取图像与问题，不能访问训练目标答案。完成 $L/2$ 层后，分别对 register 状态 LayerNorm，再平均投影为 query；视觉状态归一化后投影为 key：

$$q=W_q\left[\tfrac14\sum_{a=1}^4\operatorname{LN}(h_a^{rel})\right],\qquad
s_j=\frac{q^\top W_k\operatorname{LN}(h_j)}{\sqrt{256}}.$$

推理取最高 $K_p$ 个视觉 token、恢复序列原顺序，物理删除其余视觉 token 和四个 registers。保留者沿用已有 position ID；选择只在 prefill 发生一次。前半层 KV 仍含完整合并后的 prompt，后半层 KV 只含保留视觉与文本，不能把晚层删除说成早层缓存也被释放。

训练保留全部行和 registers，在后续层对视觉 **key** 的指数 attention 权重乘二值选择 mask，再重新归一化。若原始 logit 为 $e_{ij}$：

$$\alpha_{ij}=\frac{w_j e^{e_{ij}}}{\sum_{k\le i}w_k e^{e_{ik}}},\quad j\le i,$$

其中视觉 $w_j=\widetilde m_j$、文本/register 的 $w_j=1$。因果 mask 始终存在。分数按当前视觉集合的样本标准差标准化，阈值取第 $K_p$ 与第 $K_p+1$ 项中点并停梯度；取 $u_j=\sigma((\bar s_j-\theta)/0.1)$，令 $\widetilde m_j=m_j+u_j-\operatorname{sg}(u_j)$。前向是 hard top-k，反向借 sigmoid 传梯度，端点 $K_p=0,n_v$ 另设阈值保护。（Decoder-Stage Selection。）

这条训练路径与物理删除的推理路径不同，尤其 registers 训练时继续可被后层文本读取，推理时删除；不能据此声称两路数值等价，也未验证这项差异对质量的影响。答案 CE 训练 `[REL]`、评分 head、projector、区域 tag，以及视觉/语言/词表 head 的 LoRA；定位器冻结。主适配使用各 backbone 自身 tuning 数据，不等于定位器无需教师监督或整个方法无需训练。

论文观察所测 `[REL]` 选择近似 prompt-blind，甚至点名区域被删时仍能答对。它提示早层文本状态可能已吸收所需视觉信息，不能证明问题条件化普遍无用，也不能据此保证任何被删证据都已转移。

## 4. 深度预算与可选退出

不启用 halting 且在正中点选择时，视觉层平均为

$$K=\frac1L\sum_{\ell=1}^L K_\ell=\frac{K_m+K_p}{2},\qquad
K_m=\operatorname{round}(8K/5),\quad K_p=2K-K_m.$$

理想比例 $K_m=4K_p$ 经取整只是近似。$K=128$ 对应 205/51，$K=64$ 对应 102/26。文本与四个 registers 不计入这项指标，所以同层平均视觉数不代表相同总 FLOPs 或延迟。

可选 adaptive halting 在完成层 $\ell$ 后，用**最后 prompt 位置，包括 assistant-turn prefix**的状态作 logit lens，经过最终归一化和绕开 LoRA 的冻结 base 词表 head。满足 $\ell\ge8$、连续三层首回答 top-1 相同、当前分布熵不超过 1 nat，就在下一层前删除全部视觉与 registers。它优先于中点选择，因此早触发会跳过 `[REL]`。

退出的是后续层的视觉直接访问；语言层仍全部执行，正式回答仍使用适配后的词表 head。早层 KV 保留视觉，decode 不重复判断，生成位置从原 prompt 长度续接。首词稳定是启发式信号，不能推出长回答所有后续 token 都不需要视觉证据。

## 5. 证据与开销口径

主表关闭 halting，在 LLaVA-1.5-7B、层平均 $K=64$ 下报告 13 benchmark/15 指标的逐项相对基线均值 97.08%，$K=128$ 为 100.37%。相对均值超过 100% 不意味着每项均提高，也不能和 [Bifocal](bifocal.md) 的另一组 11 指标直接排名；训练、数据与适配条件也不同。

效率附录的 VarestBench 为 180 个短答 VQA case，单 H100、batch 1、FP16、贪心最多 64 个新 token；FLOP 与内存分别测量。CPU 区域构造不计入矩阵/卷积 FLOP，定位器和选择也有成本。内存报告为每 1 ms 采样的 allocated CUDA 内存**时间加权均值**，不是峰值。理论视觉 prefill FLOP 不包含完整视觉编码、文本、decode 和全部压缩成本，不应作为端到端延迟的替代。

## 来源身份

- Just Respect the Semantics: Image-Token Compression via Pre-LLM Semantic Variable-Resolution Tokenization and In-LLM Relevance Pruning，arXiv:2610.18690v2，`https://arxiv.org/abs/2610.18690v2`。
