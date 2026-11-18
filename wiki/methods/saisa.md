---
title: SAISA 逐层把视觉特征接入语言 attention
type: method
tags:
  - vlm
  - attention
  - inference
sources:
  - raw/papers/2026-10-29/saisa
  - raw/repositories/2026-10-29/saisa
---

# SAISA 逐层把视觉特征接入语言 attention

SAISA 改的是多模态模型的连接方式。视觉编码器产出一份特征，每个语言层从这份特征生成自己的视觉 K/V 输入。语言层只为文本生成 query、attention 输出和 FFN 输出，文本仍能在原有 self-attention 里同时读文字与图像。这样可以降低长视觉输入的首轮计算，又能沿用语言模型已有的 attention 权重作为训练起点。模型需要按新结构训练，视觉 key/value 仍参与读取。（§2–4，图 2。）

## 先去掉视觉 query，再用投影器代替视觉行的逐层更新

LLaVA 式结构把 $v$ 个视觉向量与 $t$ 个文本向量排成同一序列。每层为 $v+t$ 行计算 Q、K、V、输出投影和 FFN。在论文的探针中，作者保持单个 attention block 的视觉行残差不变，测量下一词输出分布的 KL 变化。所测 LLaVA-1.5 和 LLaVA-NeXT 中，取消视觉行的 attention 更新带来的变化通常比取消文本行小。这支持先尝试减掉视觉 query，探针本身只干预一个 block。（§3.2，图 3。）

NAEViT（No Attention from Visual Tokens）在 attention 内令

$$
Q=T W_Q,\qquad K=[V,T]W_K,\qquad U=[V,T]W_V .
$$

$T$ 是本层文本输入，$V$ 是视觉输入，$U$ 为 Value 矩阵。只有文本发出 query，视觉与文本 key 在同一次 softmax 中竞争。因果 mask 还要遵守原图文顺序。若原序列是「文本 A、图像 I、文本 B」，A 的 query 读不到 I，B 的 query 可以读 I 和自己之前的文本。拿掉视觉 query 后，视觉行只经逐位置的归一化、残差与 FFN 更新，下一层仍可读取它，但这条视觉更新链已不再聚合其他位置。每行的更新只依赖自身的初始视觉表示，因而可以尝试用较浅的逐行投影学习代替整段变换。（§3.3、图 4–5、附录 B。）

SAISA 进一步取消语言 FFN 的视觉行工作。设视觉编码结果 $Z=\operatorname{VE}(I)\in\mathbb R^{v\times d}$、语言隐藏宽度为 $h$，第 $i$ 层的两层投影器给出 $V_i=\operatorname{MLP}_i(Z)\in\mathbb R^{v\times h}$。本层用 $V_i$ 和文本 $T_i$ 计算 K/V，只对文本计算 attention 输出与 FFN，得到下一层 $T_{i+1}$。下一层的视觉输入直接从 $Z$ 重新投影，取代一条跨层传播的视觉隐藏状态链。这是学出的替代映射。对比[视觉 token 晚进入与早退出](../theory/vision-language-layer-skipping-conditions.md)，SAISA 每层都供给视觉 K/V，改变的是视觉状态的来源与执行的算子。对比 Flamingo 式额外 cross-attention，SAISA 在同一个预训练 attention 块中让文本读取两种 K/V。（式 4–9，图 2。）

沿用「文本 A、图像 I、文本 B」的顺序。替换等长的 A，原自注意力架构的视觉行可以读取改变后的 A。SAISA 的图像编码与各层视觉投影保持相同，A 与 I 的融合发生在 B 等后续文本的状态里。首词由可见图像的文本位置提供 logits，例如图像后的指令或回答起始标记。若输入结束在图像且没有这样的文本位置，前置文字按因果 mask 看不到图像，模型就需要另外的文本读出位置。（图 5、式 7–8。）

## 先训练共享对齐，再让各层分化

第一阶段冻结视觉编码器和语言模型，只训练一份在所有语言层共享的 MLP，用于把视觉表示接到已有语言 attention 的输入空间。同一个 $Z$ 上的共享 MLP 输出可供多层复用。各层语言计算仍前向，文本损失经语言网络对激活反传，来自各层投影使用点的梯度汇入同一份 MLP。冻结省去底座参数的梯度与更新，共享减少独立投影参数，是否复用输出则取决于训练实现。

第二阶段把共享 MLP 的权重复制到每层的独立投影器作为初始化，再更新语言模型与投影器。第二阶段各层可学出不同的视觉输入。表 6 比较两种 SAISA 初始化，在 LLaVA-1.5-7B 设置下，直接用约 55.8 万样本预训练整个投影器组的对照在 MMMU 上为 34.8，共享初始化为 36.9。（§4.3、§5.3。）

图 1 比较完整训练预算。LLaVA-1.5-7B 基线用 108 GPU 小时，SAISA 用 80 GPU 小时，约少 26%。图中未给两阶段的设备与时间拆分。

## 首轮省计算，解码仍要读视觉 K/V

按 §4.4 和附录 A 分项的矩阵乘 FLOPs 口径，每层 attention 打分和 Value 聚合从 $4(v+t)^2h$ 变为 $4t(v+t)h$。一张图 576 个视觉 token、64 个文本 token 时，矩形打分形状从 $640\times640$ 变为 $64\times640$。这是按矩形计的两次矩阵乘。若内核能跳过遮蔽位置，图像在全部文字之前时有 $vt$ 个可见的文本到视觉配对，图像在全部文字之后时该项为零。实际跳过哪些工作取决于位置和内核。

要算理论净节省，还要加上省下的视觉 Q/O 投影与语言 FFN，再扣除新增投影器的工作。设有 $n$ 层，语言 FFN 的中间宽度为 $m$，K 或 V 各自的投影宽度为 $k$。两种架构的视觉 K/V 均花 $4vhk$ FLOPs/层，逐层抵消。每份两层视觉 MLP 的中间宽度为 $h$，成本 $2vh(d+h)$，基线算一次，SAISA 算 $n$ 次。于是论文口径的总节省为

$$
4nv(v+t)h+4nvh^2+6nvhm-(n-1)\,2vh(d+h).
$$

四项依次对应 attention、Q/O、门控 FFN 的三个矩阵乘，以及新增 projector。附录 A 的基线总式把 attention 项写成 $4(v+t)l^2h$，并漏列基线的入口投影项。这里按分项与 §4.4 的总式计算，排除两个架构共用的视觉编码器。下文核读的生成入口还有一次外层投影以建立图像槽，并保留全长残差布局。这些开销未计入上式。

缓存解码时两种架构通常都只给新文本 token 生成 query。若每层把预填充得到的视觉 K/V 留在因果缓存，后续步只追加新文字 K/V。视觉 K/V 的行数与读取量仍取决于图像长度、可见范围与 KV 头数。这样理解，表 2 的前向 FLOPs 和图 6–7 的首 token 延迟有对应关系，不能直接套成逐输出 token 的倍数。

## 固定源码怎样保留位置和缓存

从 `llava/serve/cli.py` 调 `generate(use_cache=True)`，可以静态追一条单图、单样本、无 padding 的 SDPA 路径。这里取图像前有文本且预填有多个文本 query 的正常输入。`llava_arch.py::encode_images` 同时返回外层 projector 的输出和视觉编码特征。`prepare_inputs_labels_for_multimodal` 用前者把图像占位符展开，在输入序列里建立连续的图像槽。`LlavaLlamaForCausalLM.generate` 对后者逐层运行 `layer.mm_projector`，把逐层输出和图像起点存成模型字段。它们供本次生成访问，函数返回前没有主动清除。每层的 `LlavaLlamaDecoderLayer.forward` 在多行 prefill 时用本层投影覆盖图像槽。代码保留全长的残差布局和归一化，跳过的是主要矩阵计算中的视觉 query、O 投影及 FFN MLP 行。末尾归一化和 `lm_head` 仍接收该全长布局。

`LlavaLlamaSdpaAttention.forward` 在图像区间两侧取文本行构造 Q，K/V 则仍沿原序列布局。`apply_rotary_pos_emb` 对 Q 取原序列中与这些文本行对应的位置，对 K 保留完整位置。`LlavaLlamaModel.forward` 为这一段连续视觉区间构造 $t\times(v+t)$ 的因果 mask。SDPA 前写入本层 cache，再在 GQA 情形扩展 K/V 供 query 头使用。单行 decode 直接为新文字行做 Q/K/V，无需覆盖图像槽。旧视觉 K/V 随缓存与历史文字一起被读取。（`llava/model/language_model/llava_llama.py` 中上述函数。）

同图换一个 prompt 时，图像编码与 $V_i$ 取决于媒体和权重。在媒体预处理相同、权重固定的条件下，它们可独立于文本计算。若图像槽的位置变了，已过 RoPE 的视觉 K 就要匹配新位置，因果 mask 也要按新图文顺序构造。以上是从数据流推导的复用条件。固定 `generate` 入口会为当前图像请求计算并保存逐层投影，源码静态核对覆盖的是本次生成内的缓存消耗。

该路径的稀疏 query mask 由一对区间边界构造，论文图 5 的多段图文交错、异形 batch、调试 attention 回退与发布检查点仍需分别核查。代码在 decode 仍沿原图像区间回写 attention 输出。若图像从索引 0 开始，单行的 attention 更新会被该区间清零。无图的 `generate` 分支也仍读取只在有图分支赋值的 `encoded_image.shape[0]`。这两点是静态代码边界。README 将训练管线列为待发布。源码含通用 LLaVA 训练入口，但此处没有核实一条能按论文完成共享预训练、逐层复制和微调的训练链。版本声明为 PyTorch 2.1.2、Transformers 4.37.2。（`README.md`、`pyproject.toml`、`llava_llama.py` 的 decoder layer 与 `generate`。）

## 三种证据各有计量范围

作者在相同的 LLaVA-1.5-7B 数据设置下，报告单图加 64 个文字 token 的理论开销为 8.53 TFLOPs，换成 NAEViT 为 7.10，SAISA 为 2.86。两次减少分别约占完整基线的 17% 和 50 个百分点。后一项体现省去视觉 FFN 与增加投影器后的净差额。表 8 的多任务聚合分是 57.4、58.1、58.3，SAISA 的 TextVQA 为 56.8，低于原基线 58.2。表 4 对多图和视频给出 Mantis-CLIP 对照，多数指标提高，LVBench 从 35.5 到 35.1。

作者另外在单张 A100 测量 TTFT。图 6 改变单图请求中的文本 token 数，图 7 改变输入图像数并以 Mantis 为对照。图中首 token 延迟随视觉输入增长的优势属于该测试，训练 GPU 小时、理论 FLOPs 和实际时延不能互换。固定代码没有在本库运行，完整训练复现、逐 token 时延、峰值显存和通用多图接入仍缺匹配证据。（§5.1–5.3、表 2/4/8、附录 A–B。）

## 来源身份

- Towards Multimodal Large Language Models with Both Training and Inference Efficiency，ICML 2026 / PMLR 306，yuan26c，`https://proceedings.mlr.press/v306/yuan26c.html`。
- icip-cas/SAISA，固定 commit `53a3670ab4c0ca92f57cf9c3bfce66a67b1089ef`，`https://github.com/icip-cas/SAISA/tree/53a3670ab4c0ca92f57cf9c3bfce66a67b1089ef`。
