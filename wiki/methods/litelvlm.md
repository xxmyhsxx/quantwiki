---
title: LiteLVLM：低相似局部证据与上下文恢复的像素定位剪枝
type: method
tags:
  - vlm
  - token-pruning
  - segmentation
sources:
  - raw/papers/2026-10-29/litelvlm
  - raw/repositories/2026-10-29/litelvlm
updated: 2026-10-30
---

# LiteLVLM：低相似局部证据与上下文恢复的像素定位剪枝

LiteLVLM 在像素定位模型的CLIP视觉编码器之后、语言模型之前选取原视觉token：先取与CLIP文本全局表示相似度低的局部候选，再补高上下文贡献的token。语言模型生成的 `<SEG>` 隐状态作为SAM式像素解码器的提示，解码器仍读取另一条dense图像特征。因此少量LLM视觉token不等于像素解码器也只看这些patch。

本页依据 ICML 2026／PMLR 306 正式版 §3–5、附录相关数据/CLIP分析，核读 commit `a7a5f9ee0d13a18598bd728b605052231525fdda` 的 `model/llava/model/multimodal_encoder/clip_encoder.py`、`llava_with_region_arch.py`、`GLaMM.py`主接口及README/图像评测入口。未运行模型、视频完整路径或CUDA双流调度；论文与代码的多提示选择规则不同，不能混成单一算法。

## 1. 为什么不直接保留最高图文相似度

CLIP的对比训练主要对齐图像 `[CLS]` 和文本 `[EOS]` 两个全局表示，不保证每个patch都与指代表达按同一方向排列。论文 §3在RefCOCO-val中，用真值mask覆盖超过50%的patch定义 `[REF]`，发现这些指代区域patch在全局图文相似排名中偏低；`[EOS]` 对文本 `[SOS]` 的末层平均attention为0.68，对指代表达组为0.14。

式3的核心近似是：若全局表示写成 $g=\sum_j\alpha_{0j}V(v_j)$，暂时固定attention权重，只保留Value分支，则由链式法则有

$$\frac{\partial\mathcal L}{\partial v_j}\approx
\alpha_{0j}J_V(v_j)^\top\frac{\partial\mathcal L}{\partial g}.$$

这里 $J_V$ 为Value投影对patch特征的雅可比；这是把论文省略的局部投影写出的教学展开。低attention成员从这条全局对齐分支获得的梯度较弱，说明它们未必被充分训练成适合全局图文打分的局部表示；**不能推出训练必然把其相似度压低**。原近似还忽略attention权重对patch的导数和其他层路径。因此反向选低分的直接依据仍是RefCOCO上的排名观察，而不是这条梯度式的必然结论。

`[EOS]` 对 `[SOS]`/指代表达组的0.68/0.14是另一项经验旁证，不是上述链式法则成立的必要条件；它说明文本全局向量可能未充分概括当前指代语义。`[SOS]` sink没有在LiteLVLM主算法中被删除或重新训练。这些特定CLIP和数据上的观察，不能证明“所有低相似patch就是目标”。

## 2. 两类token怎样占用同一预算

对每条文本 $t$ 取得CLIP文本投影后的 `[EOS]` 向量 $e_t$；对patch取得CLIP视觉投影后的 $v_j$。论文式4按点积

$$s_{tj}=e_t^\top v_j$$

选择最低分候选。此处使用CLIP自身的投影空间，不是LLM projector后的文本/图像嵌入。代码也没有在这个点积前显式做向量归一化；不能无条件把它称为余弦分数。被送入LLM的是选中的原视觉hidden state，经LLM projector变换，不是把这些用于评分的CLIP投影向量当作最终token。

仅取局部候选会丢失背景与参照物，故从尚未选择的集合 $U$ 恢复上下文token。论文式5为

$$c_i=\left\|\frac{\exp(q_{CLS}^\top k_i/\sqrt d)}{\sum_{j\in U}\exp(q_{CLS}^\top k_j/\sqrt d)}v_i^{Value}\right\|_2.$$

它结合 `[CLS]` 对patch的读取权重与Value幅度，然后取最高分者填满剩余名额。这里的 $v_i^{Value}$ 是attention的Value，不是上一式的CLIP投影特征。对一个固定候选集合，共同softmax分母不改变排序，$c_i$等价于按 $q^\top k_i/\sqrt d+\log\|v_i^{Value}\|_2$ 排名；仅凭attention或Value任一项都不是同一个分数。

论文 §4.4 对同图 $N$ 条提示分别取最多 $B$ 个低相似候选 $S_t$，采用**交集** $S=\bigcap_tS_t$，然后从其余token恢复 $B-|S|$ 个上下文token。$N=1$时另规定低相似部分占50%。交集意味着对全部提示共同低相似才进入局部集合；提示互不重叠时交集可为空，预算全部交给上下文恢复。这条规则本身不保证每个目标都被覆盖。

## 3. 固定代码的并集规则与输出顺序

`sim_aware_pruning` 实际令每条提示先取 $\lfloor B/N\rfloor$ 个低分token，再把索引展平、`torch.unique`：即**并集**。因此去重后 $|S|\le N\lfloor B/N\rfloor\le B$，剩余名额交给上下文排序；预算上限成立不表示与论文交集相同。

例如两提示、$B=4$，各自低分前四名为 $[a,b,c,d]$ 与 $[e,f,g,h]$。论文两组前四名的交集为空，四名全由上下文选；代码各取前两名再并成 $\{a,b,e,f\}$，没有上下文名额。单提示时，代码取满 $B$ 个低分token，也没有执行论文的50/50规则。这些是规则差异的教学例，未测其质量影响。

`ctx_aware_pruning` 在最后一层CLIP hook取得Q/K/V后，先归一化整宽Q/K再点积，softmax范围为全部patch，随后按attention乘Value的L2范数排序。除共同分母不会改变固定候选的排序外，**Q/K归一化**确实改变了相对logit，与论文未显式归一化的式5不能直接等同；它也不是逐head attention权重再平均。

代码先输出恢复的上下文索引，再输出低相似索引，并未对最终集合恢复raster顺序。`llava_with_region_arch.py` 将短序列投影并替换图像占位符，所读接口没有传递原patch position ID；内部CLIP空间信息和压缩后语言序列顺序不能混为一谈。list输入分支走另一条特征提取路径，本文的具体选择链限定于tensor输入、batch1分支。

## 4. 从短LLM输入到dense像素mask

GLaMM的语言骨干根据视觉子集和文字产生 `<SEG>`；`_process_hidden_states` 将对应末层隐状态经 `text_hidden_fcs` 投影成prompt embedding。`_generate_and_postprocess_masks` 再调用grounding encoder的prompt encoder和mask decoder，结合dense image embedding生成mask并恢复图像尺寸。它没有从稀疏patch直接插值整个mask，也没有承诺删除LLM视觉token会同比削减SAM成本。

“training-free”要放在底座已有像素定位能力之后理解。论文 §5.2说明对GLaMM做指代表达分割微调、在相同设置下重实现基线；公开README的Model Zoo/Evaluation给出更具体的使用顺序：下载已经任务适配的官方 `GLaMM-RefSeg` → `single_evaluation.sh`以 `--pretrained` 加载 → 推理时传入保留数并执行选择 → 输出mask。`infer_and_evaluate.py` 的主调用在 `model.eval()`、`torch.no_grad()`下评测，没有反向传播或参数更新。虽然创建了DeepSpeed/optimizer对象，这条评测链不执行优化步骤。

因此已核发布用法无需插入剪枝后的额外适配训练，与GridS必须学习采样器的方式不同。README另允许从 `GLaMM-GranD-Pretrained`自行微调，这不是上述评测的必经阶段。本页没有取得发布权重或每行实验训练记录，不能确认论文全部表行和公开checkpoint的精确同一性；也不能理解成任意未适配VLM直接获得同样像素能力。

## 5. 质量与速度各自对应什么

表1以RefCOCO、RefCOCO+、RefCOCOg八个split的cIoU为质量口径。完整576 token的平均75.5；保留192/128/64时，LiteLVLM平均为68.1/65.5/59.8，相对保留率90.3/86.8/79.2%。这些是相对原底座质量，不是token覆盖率或目标命中率。

表2–3在VideoGLaMM上另测Jaccard $\mathcal J$、边界 $\mathcal F$及均值。196/576 token时，Ref-DAVIS-17的 $\mathcal J\&\mathcal F$ 为69.2，完整为69.5；Refer-YouTube-VOS为66.5，完整66.8。这些视频报告不能证明图像代码的所有多帧状态和位置接入已经核实。

表6在RefCOCO-val、单A100 40GB端到端计时，576→64时prefill为166.25→54.02 ms，CUDA time为340.89→237.35 ms，下降约30.4%；activation存储0.81→0.21 GB。不能把activation称为纯KV cache，或把prefill倍率当作整请求倍率。表头将FLOPs单位印成TB，本页只引用表中4.66→1.27的计算量数值，不把TB解释成字节存储。选择前还需视觉/文本编码和上下文评分，设备并发正确性未由静态阅读确认。

与 [RESTORE](restore-vtr.md) 相比，本方法选原成员并补上下文，不合并簇，也不校正attention mass；与 [Bifocal](bifocal.md) 相比，两者都保留局部/全局信息，但评分空间、剩余内容的表示和下游像素接口不同。全局图文对齐、局部语义和像素解码三者不能共用一个“重要性”定义。

## 来源身份

- CLIP Tricks You: Training-free Token Pruning for Efficient Pixel Grounding in Large Vision-Language Models，ICML 2026／PMLR 306，lee26e；`https://proceedings.mlr.press/v306/lee26e.html`。
- sejong-rcv/LiteLVLM，commit `a7a5f9ee0d13a18598bd728b605052231525fdda`；`https://github.com/sejong-rcv/LiteLVLM/tree/a7a5f9ee0d13a18598bd728b605052231525fdda`。
