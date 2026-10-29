---
title: TGV-KV：用文本引导层预算与视觉 KV 驱逐
type: method
tags:
  - vlm
  - kv-cache
  - token-pruning
  - attention
sources:
  - raw/papers/2026-10-29/tgv-kv
  - raw/repositories/2026-10-29/tgv-kv
  - raw/repositories/2026-10-30/transformers-4-57-3-generation
updated: 2026-10-30
---

# TGV-KV：用文本引导层预算与视觉 KV 驱逐

TGV-KV 在输入问题已经可见时，用文本与视觉之间的 attention 决定各层留多少 KV，再用重要文本关注的视觉位置给 KV 排序，并优先保护文本。它主要缩小供后续生成读取的缓存，保留的是原位置的 KV 子集，没有把所有被删内容合并成新摘要，也没有给 KV 数值统一降位宽。

本页依据 ICML 2026 / PMLR 306 正式版 `liu26ar`，核读方法、主表与相关附录；配套代码固定为 `228ce29fdd54f5f73e7f101623867eea8ce3dc28`。静态核对 `kv_caches`、LLaMA attention/model patch、生成循环和 LLaVA 评测接入，区分论文规则与实际启发式，未运行模型或核全部适配器。

## 1. 为什么视觉和文本不直接共用一个 attention 排名

视觉位置多，同模态之间又可能相似。把所有 query 对所有 key 的累计 attention 混为一个重要性分数，会使视觉内部交互与文本任务需求相互掩盖；删掉少量关键文字还可能破坏问题本身。论文在 LLaVA 的对照中观察到，文本→视觉加文本→文本的引导，比视觉自注意力等候选更稳健，且删文本通常更敏感。（§3.2、表1。）

这些是特定模型、任务和删除配置下的观察，不是“视觉可随意删除、文本永远不可删除”的定理。TGV-KV 由此设计三个配合步骤：TVB 分层预算，TWR 形成层内排序，TPR 决定先留哪种模态。它显式依赖已知问题，不能直接作为未知未来查询的长期视频记忆；比较条件见[查询、状态和成本](../research/video-compression-query-state-and-cost.md)。

## 2. TVB 读取完整 attention 中的跨模态质量

令 $A_l$ 是第 $l$ 层完整因果 attention 在 head 间平均后的矩阵；$T,V$ 表示文本、视觉位置。取出文本 query 读视觉 key 的子块 $A_l^{TV}$，计算

$$m_l=\sum_{i\in T,j\in V}A_l[i,j],\qquad p_l=\frac{m_l}{\sum_{l'}m_{l'}}.$$

较大的 $m_l$ 表示该层把更多 attention 分给跨模态读取，作者用它代理视觉语义融合需求。$p_l$ 是**总量中该层的份额**；若总预算为 $B_{total}$，理想的行数配额为 $b_l=B_{total}p_l$，之后还需处理整数、层容量和必留位置。论文式5把份额与式10中的行数都写成 $b_l$，这里拆开记号以避免把0.2行直接传给 TopK。

子块必须来自**完整 softmax 之后的切片**。论文式6简写为只对 $Q_TK_V^T$ 作 softmax，文字又称从 $A_l$ 切片；若真的仅在视觉列内重新归一化，每行和都为1，$m_l$ 就只剩文本行数，失去跨层模态质量差异。固定代码从完整 attention 切片，与上述解释一致。代码只用视觉块后的文本后缀作 query，前置 system/prefix另行保护；不宜把这条布局假设推广为任意交错图文输入。（§3.3、式5–6、`collect_online_prefill_attention`/`_prefill`。）

## 3. TWR 先确定哪些文字更能引导视觉

在视觉块后的一段 $N_t$ 个文本位置中，因果 mask 使靠前文本能被更多后续文本读取。用收到的 attention 总量除以可读次数，得到文本引导权重：

$$w_{l,j}=\frac{\sum_{i=j}^{N_t}A_l^{TT}[i,j]}{N_t-j+1},\qquad j=1,\ldots,N_t.$$

分母修正“出现得早所以被读的机会更多”，并非给序号大的 token 简单加分。随后把重要文本作为 query 的整行视觉 attention 加权：

$$s^V_{l,j}=\sum_{i=1}^{N_t}\tilde w_{l,i}A_l^{TV}[i,j].$$

这一步把“哪些文本被依赖”转成“这些文本从哪些视觉位置取信息”。它隐含一个具体假设：**一个文本位置被其他文本依赖得越多，它自身的query读图行为也越值得用作引导**。列统计衡量它作为key/value被读，行加权使用它作为query读别人，两种角色没有代数等价保证。例如最后一个文本query大量读取视觉、自attention很小时，它的 $w$ 只含该位置自attention，反而可能偏低。问题中的对象词获得较大权重时，其视觉读取可以被加强；上述反例则说明不能保证每个有效读图query都被强调。（式7–8及其设计动机；角色区分与例子为整理者解释。）

这仍是attention代理，不是框标注或答案因果贡献。式8用归一化的 $\tilde w$；固定代码直接用 $w$，在同层所有视觉分数只差共同正比例因子时，视觉内部排序不变，但跨模态的数值比较还取决于保护策略。

论文对待删文本另用未除分母的累计文本 attention

$$s^T_{l,j}=\sum_{i=j}^{N_t}A_l^{TT}[i,j].$$

所以“引导视觉的文本权重”与“极端预算下选择保留文本的分数”不是同一个量。（式7–9。）

## 4. TPR 的论文规则与固定代码分开看

论文式10的规则很明确。若该层预算 $b_l>N_t$，保留全部文本，再按 $s^V$ 选择 $b_l-N_t$ 个视觉 KV；若 $b_l\le N_t$，只保留分数最高的 $b_l$ 个文本 KV。这个选择按层独立，同一视觉位置可能只在某些层留下。它不要求各 head 各自选不同位置；论文明确不做 head-wise 分析，以保留 attention 的并行方式。

固定代码有三个影响预算和生命周期的具体实现：

1. **文本是加分保护。** 前置和后置文本的累计分数加100，视觉分数用 TWR；再在共同候选中排序，外加必留前4和最后1个位置。它没有逐项执行“先全部文本，再视觉”的硬分支，也不是式9那种只取文本→文本分数。加100通常提升文本优先级，但没有对任意长度证明它总压过视觉分数。
2. **层配额不做完整再分配。** 设输入长度为 $n$、删除率为 $r$，代码计算保留目标近似为 $Ln(1-r)p_l$，再把删除量四舍五入并截断负值；超过层容量的富余预算未重新分给其他层。候选还排除了必留位置，所以实际总量可偏离名义比例，不能把浮点配额当成精确物理字节预算。
3. **decode 还会删。** 预填后保存每层比例和初始文本后缀保留数；新 token 追加后，超出随未压缩长度增长的目标时，在非保护区按当前 decode attention 删一个最低分位置。每层每次至多删一个；保护的是固定长度的当前尾段，生成推进后它不总等于原始文本的固定索引集合。这既不是无限流下的恒定总缓存上限，也不保证整段生成期间所有文本都永久受保护。

以上对应 `tgv_kv.py::_prefill`、`_prefill_from_online_stats`、`_decode`。`ratio` 的语义是**删除率**：`PRUNE_RATIO=0.95` 对应名义保留5%。README叙述和批处理脚本支持这一含义，但 quick-start 示范写成0.05，不能直接照抄成保留5%。

接口假设也需保留：方法以单样本、一段连续视觉块定位 `image_start` 和 `text_start`；模型类型映射给出视觉 token ID 与层数。代码存在不表示已支持任意交错多图布局。requirements 固定 transformers 4.57.3、torch 2.8.0、qwen-vl-utils 0.0.14，README还要求修改库内 masking/vision 工具；当前未安装或核对修改后的外部依赖体。生成循环捕获KV选择异常后打印错误并继续，未要求停止或证明缓存已按名义比例缩小；因此一次生成完成本身也不证明压缩路径成功。

## 5. 压缩发生在首步 logits 已产生之后

固定 `generate_patches.py` 的顺序是：前向得到 logits 与 attention，更新生成状态，调用 KV 选择器替换后续缓存，随后从**已算出的** logits 选择下一个 token。LLaMA的“online prefill”分支只逐层收集所需统计，前向结束后才统一驱逐，不在本轮前向中删除 hidden token。K/V以同一索引 gather，幸存 K 使用已旋转的值；这里没有像 DSCache 那样改为保存无位置 K。

幸存key保留原旋转位置，后续query也必须沿逻辑序列续接，不能按短缓存行数重编号。本轮为闭合这条接口，补取requirements指定的transformers 4.57.3两个官方文件，固定commit为 `47b0e478f324b54f177ea7998a0791870fdd0324`。生成循环先调用依赖的 `_update_model_kwargs_for_generation`，它延长原attention mask，并令已有 `cache_position` 的末值加1；TGV选择器随后只替换 `past_key_values`，不把该计数改成压缩长度。`LlavaForConditionalGeneration.prepare_inputs_for_generation`转发父类，默认由完整mask累计生成position IDs，或将已有cache_position传入被patch的LLaMA。对所核单样本、无padding、默认use_cache且无手工位置覆盖的路径，原前缀为0–99、只留0/50/99三行时，下一次处理生成token的query位置仍为100，不是3。（上游 `generation/utils.py` 三个生成辅助方法与 `models/llava/modeling_llava.py` 的输入准备。）

这次补读只核两个文件的指定函数和TGV调用，不覆盖全部模型的多轴位置、mask内部手工修改或其他生成模式。绕过生成包装直接forward并缺少计数时，LLaMA patch还有按物理cache长度初始化的fallback，不能把已核默认续接推广到所有调用。

因此它减少后续读取和缓存，不节省已经完成的完整 prefill。若评测只读原始首步 logits，驱逐不会影响该分数；完整字符串、多 token答案和后续生成才可能暴露损失。这个时序条件由[TwinPrune 的评分分析](twinprune.md)解释，不能因为表上写 VQA 就自动判断其协议是否敏感。本轮没有逐题重跑提取器。

统计逐层释放可以降低保存所有层 attention 的需求，但当前 eager attention 仍先生成单层完整矩阵。不能将压缩后 KV 大小当成整个 prefill 峰值，也不能从支持 FA2 的其他模型推定该统计路径完全免去 attention 物化。

## 6. 质量和速度数字各自对应什么条件

表2在 LLaVA-NeXT-Mistral-7B、名义保留5%时，VizWiz为63.2对完整KV的63.7，比例约99.2%；TextVQA为64.0对65.7，约97.4%。这不是accuracy为99.2%，也不是所有模型/任务在5%下几乎无损：同表 LLaVA-1.5-7B 的 VizWiz从54.4降到31.2。Qwen3-VL-8B DocVQA 的ANLS为88.0对95.1，约92.5%；ANLS也不等同于正确题目百分比。

表4的速度实验是 LLaVA-1.5-7B、单 A800。16k输入下，完整 eager KV为7.81 GB、decode每步57.3 ms、含prefill和decode的吞吐21.1 token/s；5%配置为0.39 GB、27.9 ms、32.2 token/s。52.6%来自 $32.2/21.1-1$，是对eager基线的吞吐增幅；不是内存减95%就快20倍，也不是相对FA2基线的同一百分数。8k配置为23.6→31.0 token/s，增幅31.4%。

质量实验使用 LMMs-Eval，图像任务在4张RTX5090上、视频任务在4张A800上评测；附录 A.2限制最大生成32 token，保护首4/末1位置，Qwen3视觉输入最多1024 token，Video-TT用关闭thinking的DeepSeek-V3.2作judge。这些设置与表4的单卡效率口径分开。5%的主表预算覆盖文本加视觉 KV；附录 B.3与AirCache比较则**保留全部文本，仅按视觉KV分母**报告比例，二者不能互换。

TGV-KV 提供的是任务文本驱动的分层保留方法。它与 [EAKV](eakv.md) 的分布熵分配不同：跨模态attention总量、分布集中度、层内token排序各有对象，不能用“高attention重要”概括为同一种分数。当前论文和局部代码能支持这些机制区分，不能替代真实服务中的质量、峰值显存或长期解码验证。

## 来源身份

- TGV-KV: Text-Grounded KV Eviction for Vision-Language Models，ICML 2026 / PMLR 306，`liu26ar`，16页，`https://proceedings.mlr.press/v306/liu26ar.html`。
- Danielement321/TGV-KV，commit `228ce29fdd54f5f73e7f101623867eea8ce3dc28`，`https://github.com/Danielement321/TGV-KV/tree/228ce29fdd54f5f73e7f101623867eea8ce3dc28`；静态范围为KV选择、LLaMA统计/生成主链及相关评测配置。
- huggingface/transformers，v4.57.3 / commit `47b0e478f324b54f177ea7998a0791870fdd0324`，`https://github.com/huggingface/transformers/tree/47b0e478f324b54f177ea7998a0791870fdd0324`；只补取完整generation/utils.py与LLaVA模型文件，定向核生成位置辅助函数，非完整仓库或运行验证。
