---
title: Low-Bit N-Gram Embeddings：用码本压缩查表参数与重新分配容量
type: method
tags:
  - weight-quantization
  - embeddings
  - codebook
  - mixed-precision
sources:
  - raw/papers/2026-10-26/lowbit-ngram
  - raw/repositories/2026-10-26/lowbit-ngram
paper_version: arXiv:2610.31646v1
code_commit: a1d5f4d5ecc7e1a82d86de5f355e5e9c4831506d
updated: 2026-10-26
---

# Low-Bit N-Gram Embeddings：用码本压缩查表参数与重新分配容量

这篇工作压缩语言模型按短 token 组合检索的 embedding 表。它保留哈希和模型接入，把表中每个分量换成低比特码本索引，每行另存尺度；再比较怎样分配不同 n-gram 阶数的位宽，以及把节省的容量用于更大表是否更划算。

它量化的是学习得到的固定参数，不是请求生成的 KV cache。与 [DeepInfer Engram 执行](../implementation/deepinfer-engram-execution.md)的联系是“按局部历史查参数表”；小模型的接入位置、哈希与大型 Engram 的逐层投影门控并不相同，不能把本方法直接当作那条设备路径的替换实现。

本页依据 v1 的方法、结果、详细算法与评测附录，另核固定代码的标量量化、打包、部分模型接入及 Qwen 行读取 kernel。没有训练、加载大模型 checkpoint 或运行 GPU；性能与质量数字均保留作者条件。

## 1. 先分清查表结构和数值表示

小模型实验使用两张 bigram 表和两张 trigram 表。对位置 $t$，每表取一行宽 $d/4$ 的向量，四行拼接成 $d$ 维，再加到原 token embedding：

$$
u_t=E[x_t]+\operatorname{Concat}_{j=1}^4
T_j[h_j(x_{t-n_j+1},\ldots,x_t)],
\qquad (n_1,n_2,n_3,n_4)=(2,2,3,3).
$$

表与主干一起训练，哈希有碰撞，不是为每个可能的 n-gram 保存独立行。作者的小模型令词表 $V=8192$，基数 $B=8193$，用
$k_t^{(2)}=x_t+Bx_{t-1}$、
$k_t^{(3)}=x_t+Bx_{t-1}+B^2x_{t-2}$，
分别对 $m,m+2,m+4,m+6$ 取模，缺失历史填 $V$。这只是该组实验的固定哈希，不能外推到所有 Engram。（Method；Detailed methods 的 hashing。）

压缩后的每个表项分量为

$$
\widehat w_{ri}=s_r c_{q_{ri}},\qquad
q_{ri}\in\{0,\ldots,2^b-1\}.
$$

$r$ 是行，$i$ 是行内分量；每张表共享最多 $2^b$ 个标量码字 $c_k$，每行共享一个 16 bit 尺度 $s_r$。这是标量码本，不是一个索引代表整个向量的向量量化；两者的码率与解码区别见[码本与预算](../theory/codebook-quantization-and-bit-budget.md)。

例如给定码本 $(-1,-1/3,1/3,1)$、尺度 $s_r=3$，码 $q=(0,1,2,3)$ 恢复为 $(-3,-1,1,3)$。同码本的另一行可以有不同尺度。这个教学例说明索引、码本与行尺度的分工，没有声称这些值是学习出的最优码本。

## 2. 码本与尺度分别怎样拟合

论文比较均匀、正态分位数和 Lloyd–Max 三类码本。Lloyd–Max 的顺序是：

1. 先用各行 RMS 归一化表项，避免大幅度行主导共享码本。
2. 每表最多抽取 400 万个归一化分量，按分位数初始化最多 $2^b$ 个码字。
3. 交替分配到最近码字、把码字更新为已分配分量的均值；空簇保留原值，共做 60 轮。
4. 把码本存为 BF16，然后为每一行单独选最终尺度。

拟合码本用的初始 RMS 与最终存储尺度不是同一个优化步骤。最终尺度可选 absmax 或 RMS；默认 error-fitted 方法在 RMS 与 $\alpha s_r^{\max}$ 中挑重构平方误差最小者，其中 $\alpha=1,0.95,\ldots,0.30$。每个候选先将尺度舍入为 BF16，再选码、以 BF16 重构后评分，所以不是在无限精度下求一个连续最优尺度。（Detailed methods 的 Codebook construction、Embedding scales。）

这一步只需要已训练表项，不用校准文本拟合码本。但“压缩不需要校准文本”不能扩大成训练、微调、位宽选择和评价都不使用数据。

作者在 31M Llama-family、2 bit 表上报告：拟合尺度时三类码本保留增益约 86.36%–86.52%；均匀码本配 absmax 则为 58.04%。在该设置中，尺度选择的影响大于这几类码本之间的差别；不能据此说任何模型都不必选择码本。（Experiments 的 Codebook choices。）

## 3. 保存了多少，以及“保留收益”是什么意思

一张 $R\times p$ 表、BF16 码字与行尺度的理想存储为

$$
B_{\rm table}=Rpb+16R+16K,\qquad K\le2^b.
$$

三个部分分别是索引、行尺度、共享码本，实际还需打包对齐。$p=128,b=2$ 时，一行从 BF16 的 2048 bit 变为 272 bit，忽略摊薄的码本后节省约 86.7%；4 bit 时为 528 bit，节省约 74.2%。所以 2 bit 不意味着精确压到原来的八分之一。

设无表模型的验证损失为 $L_0$，BF16 表为 $L_{16}$，低比特表为 $L_b$，作者的改善保留率是

$$
R_b=100\%\frac{L_0-L_b}{L_0-L_{16}}.
$$

例如三者为 3.0、2.8、2.802，则保留率是 99%。它只度量原来加表带来的 0.2 改善中还剩多少，不是总损失保留 99%，也不是 99% 任务能力。比较微调时，作者使用相同训练预算的参考，不能继续用未微调参考混算。（Evaluation；训练附录。）

五个从头训练模型为 nanochat 26M/50M、GPT-2-family 30M、Llama-family 31M/322M，参数标签不含 n-gram 表；使用 ClimbMix、三随机种子。作者报告 4 bit 表节省 74%–75% 表容量，并保留超过 99% 的验证损失改善；2 bit 保留约 85.9%–91.0%。这些是小模型 BF16 表基线，不能把同样节省比例直接套到原来就是 FP8 的大模型。

## 4. 哪些表多给一位，以及省下容量后能做什么

小模型两张 bigram 和两张 trigram 表大小接近，比较相同总位数的组合时，多给 bigram 一位通常更好；4/3 bit 分配保留约 98.9%–99.4% 改善，节省约 77%–78% 表容量。

大模型的结果却有差异：DeepSeek-V4.1-Flash 有 2/3/4-gram 表，给 trigram 或 four-gram 更多位更有利；Qwen3.8-Flash-Next 有 2/3-gram 表，4/3 比 3/4 更好。阶数本身不决定敏感性，不能把小模型排序当作通用分配规则。（Uniform and mixed precision。）

压缩后增大表有另一种取舍：更多行改变碰撞和学习容量，低比特增加数值误差。作者先训练较大表，再压缩，比较 $m\approx262$k 的 BF16 表和 $m\approx1$M 的低比特表；2 bit 大表用原基线约 52%–54% 容量，获得原加表改善的 122%–126%。这是不同表规模训练后的比较，不是给已训练小表加空行就自动变好。

后续低比特微调还会改变模型。论文保留 BF16 参数副本，前向量化查到的向量，用 STE 传梯度；主干和表都可训练，码本也按计划重新拟合。262k 表的短微调为 381 个更新，使用新训练序列；1M 表中 322M 模型的微调复用了预训练序列。不能将这些恢复收益归给纯静态压缩，或把压缩后的推理容量当成训练显存。（Low-bit training 与 Reinvesting memory；附录训练设置。）

## 5. 大模型证据为什么要单独看

大模型原表是 FP8，作者只压缩表、保持其余模型不变，在四张 H200、TP=4 上评价。WikiText-2 validation 用来选择分配，再以每语料 64 个窗口、32768 个目标 token 的 held-out WikiText-2／PTB／C4 评估。

| 作者所选配置 | 表容量节省 | held-out WikiText-2 PPL：原 → 低比特 |
| --- | ---: | ---: |
| DeepSeek-V4.1-Flash，2/3/4-gram 为 4/5/4 bit | 46.7% | 2.7564 → 2.7870（+1.110%） |
| Qwen3.8-Flash-Next，2/3-gram 为 4/3 bit | 55.0% | 4.2270 → 4.2671（+0.949%） |

这些点估计不等于误差上界。例如 WikiText-2 变化的配对 bootstrap 95% 区间上端分别为 1.540%、1.479%，不能把“所列点估计小于 1.2%”写成保证。三任务下游均分下降约 0.93 和 0.27 **个百分点**；任务是 HellaSwag、ARC-Challenge 的长度归一化准确率及 WinoGrande 准确率，没有检验完整的长输出生成能力。（大模型评测附录及 large PPL/downstream 表。）

## 6. 固定实现与实际内存的区别

`quantization.py:compress` 保存打包的 codes、BF16 行尺度、BF16 码本及形状；`pack` 每 8 个索引打成 `bits` 个字节，尾部补齐。`table_bytes` 按该载荷计算容量。`quantize` 比较已舍入尺度与重构误差，`codebook` 实现分位数初始化和 Lloyd–Max。

小模型质量比较在 `experiments.py` 中先 `compress`，再 `decompress` 并复制回浮点 embedding 权重。因此它验证的是这些重构值的模型质量；表容量由低比特载荷计算，不能称该模拟前向已经把常驻浮点表显存降到同样大小。`models.py:NgramLM` 的四表查询、拼接与输入加法对应小模型主线。

大型分支另有按行直接读取的 kernel。所读 `large/qwen_codec.py:_lookup` 对宽度 160 的行，根据输入 ID 判断本分片范围，从每行 `20*bits` 字节读取索引；跨字节码会组合相邻字节，查码本并乘该行尺度，写入给定 head 的输出。它读取所需行，未把全表先展开成浮点；输出浮点缓冲和后续计算仍需存储与时间。

本轮没有核完整大模型加载、DeepSeek 设备路径、checkpoint 自定义代码与所有查表组合，也没有运行 kernel。上述固定代码足以说明数值载荷和所选解码过程，不证明论文质量、设备兼容或端到端速度已复现。

## 来源身份

- Low-Bit N-Gram Embeddings for Language Models，arXiv:2610.31646v1，`https://arxiv.org/abs/2610.31646v1`。
- dualverse-ai/lowbit-ngram，commit `a1d5f4d5ecc7e1a82d86de5f355e5e9c4831506d`，`https://github.com/dualverse-ai/lowbit-ngram/tree/a1d5f4d5ecc7e1a82d86de5f355e5e9c4831506d`。
