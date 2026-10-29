---
title: RTPrune：高范数选择与最优传输合并的 OCR 压缩
type: method
tags:
  - vlm
  - token-pruning
  - prefill
sources:
  - raw/papers/2026-10-29/rtprune
  - raw/repositories/2026-10-29/rtprune
updated: 2026-10-30
---

# RTPrune：高范数选择与最优传输合并的 OCR 压缩

RTPrune 在 DeepSeek-OCR 的视觉编码与投影之后、语言模型 prefill 之前缩短视觉序列。它先保留范数最大的 token，再将待删 token 的部分信息融入保留者；剪枝比例还可随图像边缘密度和特征相似度变化。它不重训模型，也不让语言模型实际读图两遍。“Reading Twice”是对不同语言层关注集合变化的设计类比。

本页依据 ICML 2026 / PMLR 306 正式版 wan26d 的主文、附录 A–G，以及作者 commit `78fc559f3eff4c4b59feb12326ec5319d7ef3a0c` 的 Hugging Face 入口、OCR 选择/合并与 decoder 计时路径。以下实验为作者报告；本库只做静态代码核对和教学计算，未运行 OCR 模型。

## 1. 为什么 OCR 不能照搬问题相关剪枝

VQA 常只需回答某个局部问题，整页 OCR 则要恢复文字、公式、表格和阅读顺序。固定的“转成 Markdown”提示不能像具体问题那样区分哪些文字可以丢弃；多样性选择还可能偏爱背景和版式，遗漏形状相似但内容不同的字。DeepSeek-OCR 重训过视觉编码器，也不能直接沿用预训练 CLIP 的图文相关性假设。（§3.1、附录 A。）

论文在 DeepSeek-OCR-Base、OmniDocBench 的 10% 子集上比较高范数 top-K 与逐层高 attention 集合。逐层重合率先升后降，累积并集重合率继续增加，支持“浅层先用一部分高范数 token，深层再补其他证据”的观察。累积并集随层扩张，本身也会使重合率非减；这不是严格两阶段阅读或范数代表文字重要性的证明。附录单删 token 常不变，也不能推出同时删除这些 token 仍不变。（§3.2、图4、附录 A.1。）

## 2. 先选主体，再允许补充信息进入或弃置

设投影后的视觉特征为 $T\in\mathbb R^{N\times D}$，目标剪枝率为 $r$，保留数为 $M=N(1-r)$。按 $\|T_i\|_2$ 选 top-M，得到 $T_k$；其余为 $T_p\in\mathbb R^{(N-M)\times D}$。范数是本模型的经验重要性信号，合并用于补回仅靠该信号会漏掉的信息。（式1。）

先计算保留者与待删者的余弦矩阵 $S\in\mathbb R^{M\times(N-M)}$。直接强迫每个待删者合并可能污染文字特征，因此为 S 增加一行、一列，分数固定为 $z=0.2$，代表不匹配的 dustbin（弃置桶）。扩展传输矩阵 $\bar P$ 的边际质量是

$$\bar P\mathbf1=a=(\mathbf1_M,N-M),\qquad
\bar P^T\mathbf1=b=(\mathbf1_{N-M},M).$$

两边总质量均为 N：真实 token 各提供一单位质量，弃置桶吸收另一侧未匹配的质量。去掉桶的行列后，真实块 $P$ 的行、列和可小于1，因而待删特征不必全部进入输出。正文式2在未加桶的矩形矩阵上同时要求所有行和、列和为1，只有 $M=N-M$ 才可能成立；本页以式5和附录 C 的平衡扩展问题解释实际过程，不将式2直接作为一般可解约束。

附录 C 用 log-space Sinkhorn 交替调整两侧边际，100次迭代后提取真实块，执行

$$T'_k=T_k+\alpha PT_p,\qquad\alpha=0.1.$$

这里是**加权残差相加**，没有除以簇大小，也不增加 token 数。若边际恰满足、P非负且范数top-M关系保持，三角不等式给出 $\|\alpha\sum_jP_{ij}T_{p,j}\|\le\alpha\max_j\|T_{p,j}\|\le\alpha\|T_{k,i}\|$。这是解释“小量补入主体”的教学界，不是有限迭代下的严格设备数值保证，也不约束OCR语义损失。

余弦分数在代码中直接作为 log-kernel 输入，经过指数化得到软传输；不是对可能为负的余弦值取对数。有限次 Sinkhorn 是熵正则化的软匹配近似，不是离散的一对一最优配对。提高 z 更容易把质量交给桶，提高 α 则增强补入特征；两者都不能保证文字可逆。（§3.3.2、式3–6、附录 C、F.1–2；`utils.py::log_optimal_transport/aggregate_ot`。）

## 3. 动态比例的正式公式与公开代码不同

论文定义平均两两余弦 $\varphi$，并以 Sobel 梯度超过阈值 $\tau=0.2$ 的像素比例估计每个 patch 的边缘密度，平均得到 $\rho$。正式版式9给出剪枝率

$$r_{dyn}=f_{normalize}(\varphi)(1-\rho).$$

相似度高而边缘少时可多删；密集文字也可能相似，因此边缘密度起保护作用。但边缘也来自图案、表格线和背景，不能称为文字检测器；全局比例只调删除数量，不保证最终删除集合只含背景。正式版未具体定义 $f_{normalize}$。（§3.3.3、附录 B、D。）

固定代码 `dynamic_ratio_by_similarity` 实际计算去对角的**平方余弦**平均 $q$ 并返回 $1-q$；`dynamic_ratio_by_info` 返回边缘密度 $\rho$。OCR forward 再组合

$$k_{ratio}=(1-q)+\rho-\rho(1-q)=1-q(1-\rho),$$

随后 `rank_prune_simple` 按 $\lfloor Nk_{ratio}\rfloor$ **保留** token。因此代码的实际剪枝率近似为 $q(1-\rho)$，不是把同名 `dynamic_ratio` 直接当删除率。方向大体吻合，但平方余弦把反平行也算高重合，与论文平均余弦不等价；不能据此替作者补定 $f_{normalize}$。例如余弦为−1和+1的两对，在平方后贡献相同，这是数学例子，不是 OCR 测量。

## 4. 序列与位置怎样接入语言模型

`run_dpsk_ocr.py` 从本地 checkpoint 以 BF16、FlashAttention2 加载模型，示例采用 Base 1024×1024、关闭裁块。`DeepseekOCRModel.forward` 把投影特征写入图像位置后，分开可剪 patch 与行分隔/图像结束 token；只给可剪集合算范数、比例和 OT，写回合并特征，再把保留视觉位置与全部文本位置合成排序索引。

最终同一索引裁取 `inputs_embeds`、`attention_mask` 和 `position_ids` 后才调用 decoder；保留的是原 position ID，未把剩余位置重新连续编号。相邻行分隔符还会经 `merge_consecutive_branch_indices` 去重，因此“保留分隔符”不表示它们全部原样留到输出。OT 改的是保留位置的内容，不创建新的空间坐标。（`modeling_deepseekocr.py` 的 `[modified]` 分支；`utils.py`。）

这条静态路径不覆盖全部裁块、batch、生成缓存和 vLLM 分支。代码在 decoder 内以 `time.time()` 取终点后才 `torch.cuda.synchronize()`，且视觉编码、剪枝与 OT 在 decoder 调用之前；该计时段不能直接当作包含全部预处理且同步完整的端到端时延，也不能凭其存在证明论文数字已复现。

## 5. 质量与效率要按各自分母阅读

DeepSeek-OCR 的 Tiny/Small/Base/Large 是同一模型的输入模式，视觉 token 数分别64/100/256/400，不能把 Large 当成更大的语言参数规模。OmniDocBench v1.5 分别用文字/阅读顺序 edit distance、公式 CDM、表格 TEDS/TEDS-S；其 Overall 是综合分，不是逐字准确率。olmOCR-Bench 是内容提取单元测试，Ocean-OCR 另含场景文字和手写任务，指标不可互换。（附录 E、表2–4。）

| 作者实验 | 完整基线 | RTPrune 动态比例 | 读法 |
| --- | --- | --- | --- |
| OmniDocBench，Large，Overall | 85.55 | 85.10，平均337/400 token | 相对保留 $85.10/85.55=99.47\%$；不表示绝对准确率99.47% |
| olmOCR-Bench，Large，Overall | 75.5±1.0 | 73.9±1.1，平均336/400 token | 相对保留97.88%，仍存在类别退化 |
| 同一 olmOCR 设置，prefill | 96.3 ms | 78.1 ms，1.23倍 | 约18.9%时延下降，不是整段生成快1.23倍 |
| 同一设置，decode | 20.9 ms/token | 20.7 ms/token | 每 token 改善很小 |
| 同一设置，语言骨干 GFLOPs | 363.0 | 307.5 | 约15.29%下降；不是全管线实际执行计数 |

后面三行来自**olmOCR 表4**，不能与 OmniDocBench 的质量数合成同一次评测；摘要/图1把相近效率表述用于 OmniDocBench，未提供足以逐项闭合的对应计时表。表4还把平均336视觉 token 对应到367总 token，需保留文本及分隔开销。已读论文未明确这些毫秒数的 GPU、batch、完整输入/输出长度和预处理计时范围，因此这里只比较作者同表工作点。（§4.3、表4、附录 F.5。）

表2的 Tiny 在固定删25%时 Overall 从68.59降到47.60，Base 动态从84.83降到81.48；这些反例说明“适合 OCR”不等于所有分辨率均可无损。附录和新模型表支持有限泛化，不能推出所有 OCR 架构均有相同范数规律。与[逐步重选](visionpulse.md)的区别是，本方法一次压缩后由整个 decoder 读取该序列；与[RESTORE](restore-vtr.md)共同涉及合并，但本方法没有按簇大小校正后续 attention。

## 来源身份

- RTPrune: Reading-Twice Inspired Token Pruning for Efficient DeepSeek-OCR Inference，ICML 2026 / PMLR 306，wan26d；`https://proceedings.mlr.press/v306/wan26d.html`。
- BurnWan/RTPrune，固定 commit `78fc559f3eff4c4b59feb12326ec5319d7ef3a0c`；`https://github.com/BurnWan/RTPrune/tree/78fc559f3eff4c4b59feb12326ec5319d7ef3a0c`。
