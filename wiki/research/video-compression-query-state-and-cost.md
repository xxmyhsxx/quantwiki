---
title: 视频压缩：查询依赖、历史状态与推理成本
type: comparison
tags:
  - vlm
  - kv-cache
  - streaming
  - token-pruning
sources:
  - raw/papers/2026-10-29/protokv
  - raw/papers/2026-10-29/dscache
  - raw/papers/2026-10-29/tgv-kv
  - raw/papers/2026-10-29/eakv
  - raw/papers/2026-10-29/prim
  - raw/papers/2026-10-29/omnisift
  - raw/papers/2026-10-29/echoingpixels
  - raw/papers/2026-10-29/neural-knowledge-representations
  - raw/papers/2026-10-29/vidlada
  - raw/papers/2026-10-29/videobrain
  - raw/repositories/2026-10-29/omnisift
updated: 2026-11-19
---

# 视频压缩：查询依赖、历史状态与推理成本

做视频压缩时，先看**何时能看到问题、保留什么表示、在哪个阶段付出构造和读取成本**。例如选出的原 KV 可保留少数位置的细节，固定统计可概括一段历史，逐视频权重则从教师描述和问答学习可复用的内容。前六节从视频 KV 与局部音画融合讲起。第 7 节进一步比较语言输入前筛选、逐视频建模、扩散刷新和按问题取帧。本文以 ICML 2026 / PMLR 306 正式版为主，另核 OmniSIFT 的内部计时，其他实现细节见相应方法页。

## 1. 查询时序决定哪些信息能够参与选择

| 方法 | 查询依赖 | 压缩或改造的对象 | 状态怎样持续 |
| --- | --- | --- | --- |
| [ProtoKV](../methods/protokv.md) | 维护不读未来问题，查询时消费已建状态 | 近期原KV加远期原型中心/残差直方图；查询合成伪KV | 近期窗口滚动，远期固定槽更新/合并/回收；不保留远期逐token实例 |
| [DSCache](../methods/dscache.md) | 历史维护不依赖未来问题，问题触发近期重算 | 近期语言层输入与累积历史KV分开保存 | 输入离开缓冲后才构造历史KV；即时KV从近期输入重建，独立VQA回答不写回视频状态 |
| [TGV-KV](../methods/tgv-kv.md) | 已知文本产生层预算与视觉排序 | 各层原KV子集，文本优先；无内容合并 | 完整prefill后驱逐，decode继续删；不是未知未来问题下的恒定流式状态 |
| [EAKV](../methods/eakv.md) | 算法用prompt query统计，未知问题维护未闭合 | 每层/head原KV高分子集加一个混合锚点 | 平滑显著性及分块压缩；伪码追加与全局固定预算之间有缺口 |
| [PRIM](../methods/prim.md) | 指令参与提前融合与语言层剪枝 | 音视频表示、频域新网格及语言层token集合 | 片段内时间窗与逐层存活子集；论文明确当前面向离线输入 |

“training-free”不等于“query-agnostic”。前者问参数是否需要训练，后者问维护决策是否能看见将来的问题；PRIM新增融合块的权重来源也未完整说明。不能把已知问题时找到的少量证据，直接当成未来任意问题都可用的长期摘要。

## 2. 留下内容不等于留下事件边界或原始配对

原KV子集保留了被选位置的具体内容，但其他位置无法再直接读取。ProtoKV则放弃远期实例，用分布模式表达多种残差；PQ子空间因子化、K/V模式独立配对及EMA中心都会损失联合关系。EAKV的一个残集锚点丢掉源KV的多种匹配模式，多行变一行还会改变它与保留位置竞争的softmax质量。ProtoKV尝试用log-mass补多重性，EAKV的锚点式中未列这项修正，均不证明一般情况下精确等价。PRIM低频网格丢掉高频信息，融合文本还依赖当前指令。DSCache保留近期输入供重算，但没有恢复已经离开其存储范围的原视频。

这些方法有共同的容量压力，信息损失方式却不同。大量重复视觉token可能支持“某事件出现过”，却不足以区分“出现过几次、按什么顺序”；ProtoKV的mass是支持质量，并非独立episode计数。一个均值锚或近期位置也不能编码全部时间关系。若任务需要精确计数或顺序，应把边界保留纳入判断，而不只看模型还能否描述整体场景。（ProtoKV §4.6、附录 E；EAKV §3.5、附录 D；PRIM §3。）

## 3. attention 总量、分布形状和内容构造有不同角色

TGV-KV用文本读视觉的总质量分层，再用重要文本加权视觉位置；EAKV用头内attention熵竞争容量，再用位置显著性挑成员。PRIM的MAV也测最后指令对音视频的总质量，用于筛评分head和决定进一步压缩。总质量高不证明分布分散，分布熵高不证明都是有用证据；两者都不直接测删除后的输出误差。

DSCache指出另一维：即使留下相同的近期位置，在旧历史条件下构造的高层KV与从近期输入重算的KV也可能不同。ProtoKV再把对象从“哪条旧记录幸存”改成“哪些统计持续更新”，但其接收新帧时的KV构造上下文尚未完整说明，不能据摘要维护就判断它消除了上述累积依赖。因此比较压缩方法应同时说清**分配容量、选择成员、构造表示**各由什么信号决定，不能共用一个“重要性”名词就互换规则。

## 4. 位置锚只是接口，等价性必须另证

对相同内容向量和可见集合，普通RoPE的共同平移可保留相对距离，因此可保持attention；DSCache的严格命题限于这一条件。压紧sink与远期片段之间的空隙则改变距离。ProtoKV让同一原型的所有伪KV共用近期位置，EAKV给锚点一个加权重心，PRIM生成较小空间网格；这些选择都不能由“用了位置编号”直接推导精确保留原时间/空间几何。

位置规则还需落实到存储阶段：缓存的是旋转前还是旋转后K，合并在什么坐标系中进行，后续query从哪里续接，mask是否仍只读过去。TGV-KV的已旋转K子集与DSCache的无位置K属于不同契约；相关基础见[视觉成员与位置](../fundamentals/model/vision-language-model-tokens-and-quantization.md#7.%20%E5%89%AA%E6%9E%9D%E9%A2%9D%E5%A4%96%E6%94%B9%E5%8F%98%E5%BA%8F%E5%88%97%E9%9B%86%E5%90%88%E3%80%81%E6%B7%B1%E5%BA%A6%E4%B8%8E%E4%BD%8D%E7%BD%AE)。

## 5. 有限缓存把成本移到了哪里

比较流式系统时，可用下面的整理者计账式说明工作发生的时机：

$$\text{每秒平均计算}\approx f_{frame}C_{ingest}+f_{query}(C_{prepare}+C_{prefill}+R\,C_{decode}).$$

$f$ 分别是每秒到达帧数和查询数，$R$ 为每次生成长度；这是成本分解，不是并行系统时延可直接相加的定理。排队、重叠与争用会改变TTFT和完成时间，框架还可能重复分配或复制状态。

- ProtoKV把持续关联、EMA/直方图和维护放在接收阶段，查询时还需生成伪KV；上下文上限并不消除更新工作。作者所测每帧33.8 ms发生于接收阶段，严格查询延迟不能替代该开销。
- DSCache把小窗口语言层重算放在查询阶段；固定显存可以比uniform更慢，同时比offline整窗口重算快。查询越密集，重算的持续成本越明显。
- TGV-KV主要减少后续decode读取；已完成的prefill不被追回。首个logits在驱逐前已确定时，首步评分也看不到这次删除，完整生成质量应另核。
- EAKV的熵、预算与锚点构造有额外成本；不同head长度需要匹配布局。PRIM省掉部分语言层token计算，但MCF、音视频编码、DCT和选择也需计入。论文FLOPs比不能直接当成GPU时延比。

物理内存同样包括权重、持久状态、码本/分数/位置元数据、未压缩或重算输入、attention矩阵及临时输出；逻辑KV行数只是其中一项。分页分配与内核约束见[KV对象和系统预算](../theory/kv-cache-quantization-objects-and-granularity.md)。本组不改变已有位宽讨论，而是补上“存什么状态、在何时付费”的维度。

## 6. 比较结论的有效范围

前五项使用各自的输入、模型、视频采样、问题类型、生成长度和硬件口径。ProtoKV 延迟扫描筛掉了答案会变化的实时题，DSCache 主实验重视实时近期信息。TGV-KV 包括图像 VQA 和长生成，PRIM 含音视频融合，EAKV 最终配置增加输入帧数。质量与速度的比较需保留这些任务条件。

前五项的实现仍有边界。ProtoKV 实现为占位，K/PQ 旋转坐标未闭合。DSCache 和 TGV-KV 已核所选静态路径，和论文有细节差异。EAKV 的评分 key 域、历史预算、跨块索引与最优性主张未闭合。PRIM 的融合权重、时间轴、部分选择与预算、位置接口未报告。复建时要保留各方法形成有限容量与实际加速的条件。

## 7. 从读入视频到完成回答，节省落在哪一步

| 方法 | 当前问题何时参与 | 保留或复用的表示 | 主要成本 |
| --- | --- | --- | --- |
| [OmniSIFT](../methods/omnisift.md) | 问题进入语言骨干。两个筛选器使用局部音画特征 | 幸存位置的原编码特征，生成时用短语言序列的缓存 | 编码已采样媒体、局部筛选、短序列预填充与生成 |
| [EchoingPixels](../methods/echoingpixels.md) | 筛选前，问题与全片音画一起做双向编码 | 幸存的上下文化状态及原位置 ID，因果解码器建立短缓存 | 全长输入的浅层融合、联合筛选、短序列预填充与生成 |
| [NKR](../methods/neural-knowledge-representations.md) | 逐视频适配器先训练好，在线输入用户问题 | 每部视频一份低秩权重，可供多个问题加载或复用 | 一次性的教师数据合成与训练，在线切换权重及生成文本 |
| [VidLaDA](../methods/vidlada.md) | 问题参与双向状态构造，回答内容在降噪中更新 | 同一回答内按层和模态刷新上下文状态，复用全局锚索引 | 首轮全局前向、后续扩散步数、刷新轮的局部与锚注意力 |
| [VideoBrain](../methods/videobrain.md) | 问题和已读证据决定下一次工具调用 | 本题逐轮累积实取图像与文字，原视频供随机访问 | 候选帧解码与检索、选中帧编码、工具交互及多轮生成 |

OmniSIFT、EchoingPixels 和前面提到的 PRIM 都处理同请求的音画特征。OmniSIFT 让视频幸存位置参与局部音频评分，音画名额分别给定。EchoingPixels 让全片音画共同竞争名额，问题也能改变选集。PRIM 还会在片段融合后用 DCT 构造新网格。即使交给语言骨干的行数相同，三者留下的媒体证据、时间几何和前置计算仍可能差很多。原帧号、秒、媒体位置 ID 和语言缓存槽分别由采样、位置编码与运行时使用。

同一段视频换一个问题时，若媒体采样、位置布局和档位一致，OmniSIFT 可以留下相同媒体行，跨问复用 K/V 仍取决于前缀、位置、mask 和缓存接口。EchoingPixels 即使选出同一组行，行里的上下文也可能随问题变化。NKR 可以直接复用该视频的适配器，每个独立问题仍建立自己的文本上下文。VidLaDA 的状态按同一次回答内的扩散步管理。前文的 ProtoKV 则在问题到来前持续更新远期统计。

若最初均匀取帧漏了一个短暂事件，VideoBrain 可以回原视频重找，成功取决于候选间隔、检索词和帧区间。VidLaDA 的双向注意力在已输入帧之间传播信息，刷新也在这批帧上进行。NKR 能否回答取决于教师是否把事件线索写进训练文本，以及适配器能否在回答时用到这些线索。

性能要从计时起点读起。EchoingPixels 报带选择器的语言前向。OmniSIFT 表 3 另列预填充与端到端，固定 `modeling_qwen2_5_omni.py` 的 Thinker `forward` 内部时钟覆盖媒体编码到语言骨干返回。VidLaDA 的约 12 倍对应同模型 CoT 扩散生成吞吐，准确率由 59.8% 到 59.7%，首 token 则有独立的模型侧计时。NKR 每问 0.33 秒依赖逐视频准备已经完成。VideoBrain 在 LVBench 报告平均 21.6 帧，端到端 30.5 秒。32 帧和 256 帧直答分别为 5.1 和 90.4 秒，各自质量见方法页。比较全过程时，保留原始时长和采样上限，核语言骨干接收的媒体行和检索候选，按具体方法核扩散前向与刷新轮数，或逐轮文本生成和工具用时。一次性准备还要按查询次数摊销，再和逐问墙钟对应。

## 来源身份

- ProtoKV，ICML 2026 / PMLR 306，`minh26a`，`https://proceedings.mlr.press/v306/minh26a.html`。
- Decouple and Cache，ICML 2026 / PMLR 306，`pang26a`，`https://proceedings.mlr.press/v306/pang26a.html`。
- TGV-KV，ICML 2026 / PMLR 306，`liu26ar`，`https://proceedings.mlr.press/v306/liu26ar.html`。
- EAKV，ICML 2026 / PMLR 306，`hu26ab`，`https://proceedings.mlr.press/v306/hu26ab.html`。
- PRIM，ICML 2026 / PMLR 306，`li26hv`，`https://proceedings.mlr.press/v306/li26hv.html`。
- OmniSIFT，ICML 2026 / PMLR 306，`ding26e`，`https://proceedings.mlr.press/v306/ding26e.html`。
- EchoingPixels，ICML 2026 / PMLR 306，`gong26g`，`https://proceedings.mlr.press/v306/gong26g.html`。
- From Content to Knowledge，ICML 2026 / PMLR 306，`guan26c`，`https://proceedings.mlr.press/v306/guan26c.html`。
- VidLaDA，ICML 2026 / PMLR 306，`he26c`，`https://proceedings.mlr.press/v306/he26c.html`。
- VideoBrain，ICML 2026 / PMLR 306，`zou26h`，`https://proceedings.mlr.press/v306/zou26h.html`。
- dingyue772/OmniSIFT，固定 commit `055fdd272657caad7859d5238dc8a244fa9876e3`，`https://github.com/dingyue772/OmniSIFT/tree/055fdd272657caad7859d5238dc8a244fa9876e3`。引用范围为 Thinker 内部时钟。
