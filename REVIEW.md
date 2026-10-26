# Wiki 分批审核清单

范围：2026-10-15 的 213 个知识页，分为 54 批。覆盖基础 21 页、理论 16 页、方法 97 页、综合研究 3 页、实现 76 页；不包含管理页、Skill 和 raw 原件。原件只在核验相应主张时读取。

当前进度：01–54批已完成内容审核、必要正文改善和改后阅读复核，共213/213页、54/54批；这213页也已全部完成独立子代理的表达与结构复核。2026-10-15清单已收尾，不将清单外新增页计入分母，也不据此宣称新增页全部经过同轮审核。01–07批原定的统一推送尚未完成，本轮不推送。勾选表示已改善并复核，或确认正文已充分、无需修改；仅有阅读记录或待修建议不计完成。

## 53–54批内容审核与独立表达复核（2026-10-26）

本轮10页均全文阅读并改善，按固定来源定向回查核心定义、公式、代表数字和重要实现分支。内容审核后交换三个子代理的负责范围，独立逐页检查整体作用、前后过程、局部解释与用词；表达轮再改8页，LongBench v2与RULER两页确认已充分而保留。改稿均由复核代理全文复读，主代理检查全部差异及必要上下文。

- **53批4页：质量、可靠性与排序。** 补全质量评测的选择主线、PPL/失败计分定义，接通离线校准与部署判别。明确Selector只读信号、不修复激活；补语言模型噪声命题的联合密度条件，修复LVLM逐token优势遗漏的K/V位宽条件，并区分LLM压缩范围与完整模型评测。
- **54批6页：具体协议与服务指标。** 串清题目、请求、生成、解析与聚合；明确MMLU-Pro删选项的对象，区分RULER答案前缀与计分器的作用。服务页按客户端等待、起计时、响应片段和汇总解释，并限定成功集合、Completion/Chat事件及SLO口径。

本轮原件核验覆盖PPL固定文档、可靠性论文、检索稳定性与Decision Flips必要理论/结果、LVLM主体及代表表，HELM/MMLU-Pro/LongBench/RULER核心协议、所选harness执行链，以及服务论文关键条件与vLLM两个流式端点。其他有效来源证据复用，未重新逐表全文审计全部引用。来源登记仍320条，本轮更新16条既有记录；未运行模型、服务或性能实验，未修改raw。原文冲突、匹配代码缺失和未核运行继续保留。

统一验证覆盖10页及READING、LOG，共12个Wiki文件、1,471处本地链接与静态锚点，0错误、0警告；新增或变更关系已按上下文检查，差异空白检查通过。这些检查不替代全文表达判断。

## 43–52批内容审核与独立表达复核（2026-10-24）

本轮44页均全文阅读，按固定来源主动回查核心机制、公式、代表数字和实现行为。内容审核先改7页正文；随后交换三个子代理的负责范围，独立逐页检查表达与解释结构，再改22页。两轮有4页重合，最终共改善25页正文；另1页仅同步入链，18页保留原文。范围外DeepSeek-V3 FP8页只修MTP入链，不计入本轮全文覆盖。

| 大批 | 全文阅读 | 独立表达轮修改 / 保留 | 主要改善 |
| --- | ---: | ---: | --- |
| 43–45：模型、视觉输入与多模态目标 | 12页 | 4 / 8 | 自回归主流程连贯展开；后训练、VLMQ和Q-VLM先交代整体步骤；补回VLMQ的L2特例，明确跨页指代 |
| 46–48：平滑、缓存与视觉剪枝 | 16页 | 6 / 10 | MASQuant与CoRePrune先讲完整方法，再给分析证据；QSLAW说明产物如何接续；将attention权重之和与任务质量分清 |
| 49–52：视觉压缩、语音、动作与部署 | 16页 | 12 / 4 | 补齐变量、指标和时间方向；拆开媒体采样分支；正常执行先于接口例外；修正直译、百分比口径和平台边界 |

所有改稿均由复核子代理全文复读，主代理检查全部差异与必要上下文。主代理发现复核报告对DQ和RAMP的主线概括有误，退回重读，并另交一位子代理对该组5页额外全文复核；错误在报告概括，相关正文未沿错误理解改写。最终按正文复述确认：DQ区分prefill/decode的格式、权重和ODP；RAMP按簇中心阈值生成候选，再实测质量与延迟。

来源采用页面登记的固定版本；iCloud未落盘原件需要补取时使用同版官方材料，下载只存临时目录，未改raw。核验范围是核心主张和所列关键分支，不等于重新逐格检查全部实验表、全文引用或完整仓库。原有作者实现、更新配置、统计与运行缺口继续保留；未运行模型、训练、GPU或性能实验。统一验证覆盖44页、范围外1个入链页及READING、LOG，共47个Wiki文件、1,509处本地链接与静态锚点，0错误、0警告；差异空白检查通过。这些检查不作为表达质量的替代。

## 01–28 批独立表达复核（2026-10-23）

按原有三个大批分别交给独立子代理，93页均全文阅读；修正22页、保留71页。所有改稿经子代理全文复读，主代理另查全部改动及必要上下文。此次补审与下方29–42批的66页共同覆盖已完成内容审核的159页，不将表达复核计为新的科学审计。

| 大批 | 全文阅读 | 修改 / 保留 | 主要修正 |
| --- | ---: | ---: | --- |
| 01–07：部署、量化执行与低比特表示 | 29页 | 5 / 24 | 部署总览先讲通用流程；表示设计先讲全部选择再讨论组合；SqueezeLLM明确提取例外与拟合顺序；SharQ和StagQ拆清尺度、编码、残差与两层拟合 |
| 08–19：推理引擎、MoE、MLA、分布式与KV cache | 36页 | 14 / 22 | 解释HT/LL、P/F及首次出现的变量；配置按作用拆开；MLA/DCP先接通正常流程，再解释兼容缺口和边界例子；KV页面明确整数码、归一化权重和缓存分区 |
| 20–28：GPU基础、算子实现与性能解释 | 28页 | 3 / 25 | AWQ先讲当前调用再对照旧版；Marlin说明条带坐标、部分和及同步；FA2先讲累计与工作分工，再集中保留原件公式差异 |

Marlin的解释定向回查固定TeX 487–501行，另纠正两处已有不准确：每份任务上限为 $\lceil\#tiles/\#SMs\rceil$，以及虚拟复制对应论文的batch远大于64，而非不小于64。其余科学依据沿用既有审核；没有运行GPU、模型或性能实验，原有实现与验证边界继续保留。

部署页的初始化小节移入vLLM节，表示设计页的因子宽度与多精度前缀前移；READING两处入链及正文内部章节号已同步。三个大批分别通过250、330、245处本地链接检查；统一复查01–42批159页及READING、LOG，共161个文件、2686处链接和静态锚点，全部通过。表达判断来自全文阅读和改后复述，不由机械检查代替。

## 29–42 批独立表达复核（2026-10-23）

本轮在上述内容审核之后，另由三个独立子代理逐页全文阅读66页，检查语言是否自然、用词是否准确，以及正文能否先讲整体作用与主要过程，再展开局部机制。修正17页、保留49页，不改变此前批次的审核覆盖计数。子代理改后复读，主代理检查全部改稿及必要上下文；既有事实依据、公式条件、原文差异和未验证部分继续保留。

- **29–33批：20页，修改5页。** 校准页区分专家之间与专家内部的加权；层重构页先接通单步补偿与逐列更新，再讨论向量码本；ZeroQuant说清教师副本与训练内存；Atom实现沿编码、整数部分和、分组恢复和浮点输出展开；QServe分开逐通道零点校正与分组字节运算。其余15页的目标、流程与边界已能连贯复述。
- **34–38批：25页，修改6页。** OSTQuant与ResQ先解释变换如何构造，再交代原文证明问题；ResQ实现拆开初始化与每次前向的数据流；AdaRound解释辅助变量如何控制舍入；LC-QAT明确硬前向与反向代理的分工；BRECQ提前说明块内变量和重构过程。其余19页保留。
- **39–42批：21页，修改6页。** LRQ接通除数、选码与推理产物；AQLM的PV实现先交代教师目标、连续更新和离散选码；QuantForge解释系数缩放、阈值收缩、幅度限制与矩阵重建；混合精度公共页、CoopQ和Quantization Price接通评分、预算选择和实际使用。其余15页保留。

层重构页的向量扩展由§3.1–3.3移至§4.1–4.3，GPTVQ、VPTQ与READING共5处入链同步；这三个文件只修引用，不计入本轮全文审核。66页及三个关联文件共69页、1601处链接和静态锚点检查通过。正文复述与差异检查另行完成，链接检查不作为表达质量的证据。

本轮没有运行模型或GPU，没有全面重做科学审计；仅在解释涉及具体计算顺序时定向回看已有原件。原有实现缺口和实验边界不因文字修改而关闭。后续大批内容完成后，由独立子代理做同类复核的要求已写入AGENTS.md。

## 审核要求

按 [Wiki 正文规范](wiki/README.md#正文与解释深度) 和 [wiki-review](.agents/skills/wiki-review/SKILL.md) 执行，重点检查：

- 对象在所属任务中解决什么问题、承担什么作用；整体怎样工作，各部分为何存在、怎样配合。
- 必要前置、公式定义、推理、事实依据、版本及适用条件是否充分；方法收益与系统收益是否混淆。
- 段落和链接是否提供必要信息；重复、晦涩、无用内容，以及跨页冲突、解释断点和真正缺失的知识。

每页完整阅读正文，再按主张和疑点查相关页与原件；在授权范围内直接修正事实、补充解释、重组和去重。改后只依据正文与必要链接复述用途、整体过程和取舍，仍有理解断点就继续修改。结构和链接检查不能代替内容判断；不开展实验、不改 raw。

## 如何使用清单

每次读取当前批次及必要关联页，不把整个清单或 INDEX 作为必读输入。每页只分配一个主审核批次；跨批引用可提前查阅，不因此将目标页标为已审核。长页按章节分段读，整页完成后再勾选。

完成一批后，简记正文变化、必要依据、验证与遗留问题，更新勾选和进度。保留此前有效审核记录，但区分审核与改善验收；未处理的解释问题不能与完成勾选并存。已有清楚内容不为凑数改写。新增、合并或删除页面时同步清单。

批次按主题关系和篇幅划分，不是缺陷排名。优先检查已出现问题及内容较密集的解释链；必要前置可定向先读。

| 批次 | 范围 |
| --- | --- |
| 01–07 | 部署、量化执行与低比特表示 |
| 08–19 | 推理引擎、MoE、MLA、分布式与 KV cache |
| 20–28 | GPU 基础、算子实现与性能解释 |
| 29–42 | 量化基础、算法、训练与误差分析 |
| 43–52 | 模型、多模态、语音、动作与其他应用 |
| 53–54 | 质量与性能评测协议 |

## 01 · 部署产物与后端接入（3 页）

重点：从已训练模型到可运行产物的职责、依赖与兼容条件；优先处理 ModelOpt 已发现的段落混杂。

- [x] [ModelOpt PTQ：配置、校准与部署 checkpoint](wiki/implementation/modelopt-ptq-calibration-and-checkpoint.md)
- [x] [量化模型的部署框架与后端支持](wiki/implementation/quantized-llm-deployment-backends.md)
- [x] [GGUF 与块量化存储格式](wiki/implementation/gguf-block-quantization-formats.md)

改善与复核（2026-10-15）：三页均完成正文阅读、必要修改和改后阅读检查。

- ModelOpt 保留开头，按“选择模块/表示→确定尺度或搜索→导出→后端准备→追溯”重写正文。模型命名、视觉前向、内存/分布式、源格式转换等条件回到对应环节；拆清搜索恢复文件、部署 checkpoint 和运行记录的用途，保留全部尺度公式与关键版本限制。
- GGUF 修正 IQ2_XS 为每 16 权重一个 4-bit 尺度（每 32 权重合存一字节），区分 IQ1/2/3 向量网格与 IQ4 标量表，修正 `--pure` 的适用范围。补清 HF→GGUF→量化的输入关系；部署页同步说明模型架构、后端和多模态 mmproj 的配套条件。
- 改后沿三条阅读问题复核：recipe 怎样变成部署参数、块位宽怎样计费、量化文件交给谁执行。正文可直接接通这些关系，既有清楚的格式表和后端章节保留。

核验依据沿用本批原件检查：ModelOpt `f2f0d695` 量化/导出、input_scale1/headroom、KV 搜索与 export-only；vLLM `568afb3a` 静态 FP8 加载；TensorRT-LLM `a6f41514` 正文/支持矩阵；MLC `6474f7db` 参数计费/JIT；llama.cpp `b820cc8e` 容器、块结构、解码、量化工具与 imatrix。IQ2_XS 定位 `ggml-quants.c:dequantize_row_iq2_xs` 2444–2470 行，`--pure` 定位 `llama-quant.cpp:llama_tensor_get_type`。无运行验证；未全面重核其他算法分派、历史后端流程、全部设备 kernel、外链或 release 声明。改后链接检查 3 页、46 项通过，差异空白检查通过；保留 ModelOpt §2 既有锚点，其他改名标题未发现入链。

提交：`docs: clarify batch 01 quantization deployment flow`，仅三篇正文与本记录；01–07 完成后统一推送。此前审核提交 `088b03a` 的有效证据已纳入本记录。

## 02 · 量化矩阵乘的公共解释（3 页）

重点：逻辑计算、缩放、表示与实际执行怎样衔接，公共页与具体实现如何分工。

- [x] [线性层与输入通道](wiki/fundamentals/operators/linear-layer-input-channel.md)
- [x] [量化矩阵乘法的缩放与执行路径](wiki/implementation/quantized-matmul-scaling-execution.md)
- [x] [块缩放矩阵乘：FP4/FP8 编码、尺度布局与执行接口](wiki/implementation/block-scaled-matmul-execution.md)

改善与复核（2026-10-15）：三页已按解释目标复核。线性层页的通道、矩阵方向与误差例子，块缩放页的数值→字节→布局→点积主线已充分，保留正文。

量化矩阵乘页重组为尺度/零点、执行方式、输出网格、额外计算、瓶颈与证据。原 §15 的分组恢复移到首次解释归约维之后，原 §16 位平面移到执行方式下，原 §17 共同权重误差归入补偿分支；保留独有公式、反例、预算及舍入条件。在线变换、低秩、稀疏残差和图融合按作用归类，移除已由 OmniQuant/FlatQuant/SplitQ 方法页承接的重复性能数字。同步 15 个入链文件的标题锚点，仅改变链接，不将这些页面计入内容审核。

核验复用 AWQ v6、SmoothQuant v7、整数推理 v1 的尺度/零点/再量化/NEON 条件及独立算术；Triton `81a46fa0` 的初始化、scale 排列、FP32 参考与 descriptor，FlashInfer 0.6.14 所选 BF16×FP4/FP8 接口。第06批固定 FlexQ 源码核验支持位平面与分组恢复说明。改后重新核对分组式的 X/W 维度与上下文、整数输出单位、补偿成本和证据归属；链接检查覆盖三页及入链共 18 页、1050 项，通过；差异空白检查通过。其他方法原件、硬件 lowering 与设备执行仍按此前范围保留未核状态，无实验。

提交：`docs: organize batch 02 matmul execution explanations`。此前审核提交 `ce82b5f` 的有效证据已纳入本记录。

## 03 · SharQ、SpQR 与表示综合（5 页）

重点：复核已局部修正的用途、整体流程、公式定义和跨页去重，再检查其余正文。

- [x] [SharQ：动态稀疏 FP4 主干与量化残差](wiki/methods/sharq.md)
- [x] [SharQ 的稀疏残差、共享尺度与所选接口](wiki/implementation/sharq-sparse-residual-and-shared-scales.md)
- [x] [SpQR：敏感权重保留与两级量化元数据](wiki/methods/spqr.md)
- [x] [SpQR 的两级尺度、稀疏保护值与所选 CUDA 格式](wiki/implementation/spqr-metadata-outliers-and-cuda-format.md)
- [x] [低比特表示的设计空间：坐标、码本与例外预算](wiki/research/low-bit-representation-design.md)

改善与复核（2026-10-15）：五页均按用途、整体流程与取舍复核。

SpQR 方法页就地定义 m/n，说明每行指针如何摊销；将末尾堆叠的实现字段改为物理预算和覆盖/相加两个关键部署条件。实现页重写开头，先说明小组主体、两级元数据和保护值如何配合，再沿校准→保存→打包→消费解释；组内预测与最终保护分开，明确 QQ 的含义，并拆清数值恢复、批量接口和测试边界。改后能由正文判断例外究竟保存绝对值还是残差、各载荷怎样计费。SharQ 两页和表示综合页已有完整解释主线，保留有效正文，不重复改写。

**撤回此前断言阻断判断：** 原审核提交 `2a5b7c2` 将两个变量误读为同一对象。固定 `spqr_engine.py:315` 断言检查原始 `group_diag_hessian_inv_cho.ndim == 1`，不是索引后的 `loo_group_diag_hessian_inv_cho`；二维索引结果不违反该断言。已从待修清单撤除，未向正文加入错误结论，也未执行或改动 raw。

其余证据复用 SharQ v1/`3cc584fe` 的残差、共同权重、共享尺度与代表结果，SpQR v1/`543d10e5` 的敏感性、两级统计、保护值与 CSR 转换。重核上述断言及真实变量名；既有 3.625/4.75/7.25 bpw、误差恒等式与非整数零点算例成立。未全面重审 CUDA 同步/边界、模拟舍入/vendor 或服务加载，无运行实验。改后五页链接 25 项和差异空白检查通过。

提交：`docs: clarify batch 03 sparse quantization flow`；除撤回项外沿用此前审核证据。

## 04 · 码本与表示预算（4 页）

重点：主体、元数据、例外、解码成本是否使用同一口径；理论页是否变成方法摘录。

- [x] [码本量化：标量、向量、加性表示与位宽预算](wiki/theory/codebook-quantization-and-bit-budget.md)
- [x] [SqueezeLLM：敏感性加权的非均匀量化与稠密稀疏分解](wiki/methods/squeezellm.md)
- [x] [GPTVQ：多输入列向量、数据感知码本与移动 CPU 解码](wiki/methods/gptvq.md)
- [x] [VPTQ：同列向量量化、二阶反馈与码本成本](wiki/methods/vptq.md)

改善与复核（2026-10-15）：四页已按用途、表示、选码、预算和解码复核。SqueezeLLM、GPTVQ、VPTQ 方法页已经解释目标、步骤、独有配置及实现边界，保留正文。

公共码本页将 Lloyd–Max 推导移到距离之后，固定码率、熵与高分辨率近似归入预算章节；§4 改为结构约束总节，让 E8P 与仿射网格并列。保留推导条件、反例和非负预算限制。VPTQ 的重复表大小交给方法页，GPTVQ 公共算例保留索引/中心精度/附加尺度的区别，删去重复字节展开；同步四个入链文件的锚点，不将其计为内容审核。

改后按“代表值怎样选、结构省了什么、全部存储怎样计费、执行需做什么”重读，相关解释已接通。链接检查覆盖四页与四个入链文件，共 8 页、941 项，通过；差异空白检查通过。

原件核验：SqueezeLLM v4 Methodology 的 Fisher 对角代理、标量聚类及例外动机，固定 `a5fd71f3` 的 `pack2` 零映射扣除与 FP32 稀疏值；GPTVQ v2 方法正文的多输入列/对角距离、伪逆中心更新与位预算、附录 A 的固定索引凸二次目标、配置表和移动吞吐表；VPTQ v2 方法/优化正文的同列欧氏选码、跨列加权初始化、残差/微调，表10三阶段微调及附录 D 的恢复/GEMV 两路径。独立复算带权中心例子、条件二阶解、各码本字节数、覆盖加权预算、Lloyd–Max 例子、Gaussian 信息下界和高分辨率预算的非负截断；这些为数学核对，未执行模型或实验。第03批综合页对 SqueezeLLM 目标的归因得到支持。未逐格核所有实验附表，未核 GPTVQ/VPTQ 匹配作者实现；公共页 LQ-Nets/LC-QAT/KV 的特定原件归因未全面复查，E8P/路径/球面表示分别在05/07批续核。链接检查：4 页、49 项通过；本批互链和二阶目标关系已核，其他存量链接目标全文未逐一阅读。

提交：`docs: organize batch 04 codebook fundamentals`；此前审核提交 `bea2042` 的有效证据已纳入本记录。

## 05 · 码本方法与实现对应（6 页）

重点：方法目标如何对应校准、坐标恢复、打包和推理消费，避免将浮点恢复当成低位执行。

- [x] [QuIP：非相干处理与 LDLQ 二阶量化](wiki/methods/quip.md)
- [x] [QuIP#：Hadamard 非相干处理与 E8P 格码本](wiki/methods/quip-sharp.md)
- [x] [AQLM：加性码本与激活感知的联合编码](wiki/methods/aqlm.md)
- [x] [QuIP 的逆序 LDLQ、坐标恢复与浮点保存路径](wiki/implementation/quip-ldlq-and-coordinate-restoration.md)
- [x] [QuIP# 的 E8P 打包、解码与所选 Llama 路径](wiki/implementation/quip-sharp-e8p-packing-and-inference.md)
- [x] [AQLM 的原始校准、模型转换与 2×8 推理读取](wiki/implementation/aqlm-calibration-export-and-inference.md)

改善与复核（2026-10-15）：六页完成解释复核。三篇方法页和 AQLM 实现页已能独立接通表示、优化、保存与执行，保留正文。两篇 QuIP 实现页重写开头，先交代整体过程和最终产物，再说明核读范围；原 QuIP 页补定义 W/H/A/U/V，拆开网格、逆序反馈、贪心和分块；QuIP# 页拆开逻辑码、物理打包、存储预算与测速范围。独有公式、代码差异与限制全部保留。

改后依据正文复述了三种路径：原 QuIP 默认还原浮点权重，QuIP# 保存压缩码并按输入行数分派，AQLM 分开校准/转换/读取。各自的优化目标、载荷和运行条件已能对应。

- QuIP 的上三角正序说明与源码下三角逆序约定分别自洽；实现页已说明预处理、浮点恢复和默认保存不构成物理 W2 压缩。已有 meta flag 字段差异、贪心裁剪后残差失配和 LDLQ_RG/lazy 位置参数错位均能对应源码，不再当作本次新发现。
- QuIP# 已区分 16 bit 逻辑码、重排的 int64 载荷、1 KiB 底表与 Python 完整参考表，也区分单行融合解码、多行展开及训练缓存。有限 E8P 与统一二阶矩定理条件、实数变换向量与初始正交条件的差别已写明。
- AQLM 已保留全部码本的预算，区分原始激活相关选码、PV 的 L2 选码、块 MSE 与整网 KL；有符号码容器、转换入口条件和大输入稠密恢复没有被写成任意位宽紧密打包或已验收部署。

原件核验：QuIP v2 的线性反馈最优性条件和代表 OPT/PPL/时延表；固定 `ac92cfc7` 的逆序递推、贪心残差、lazy 参数、meta flag、postproc/error_compute 顺序及默认保存。QuIP# v2 的 BlockLDLQ 条件、E8P 模式/符号/平移构造与残差码本、4096 上下文消融表；固定 `1d8f873e` 的 maybe_pack_idxs、单/多行 forward、cache_WH 及 None 变换矩阵访问。AQLM v4 的加性表示、MRF 展开、交替优化/块微调、主表与微调/生成表；固定 `e79a896e` 的 token 加权 XTX、Adam/早停、HF 有符号转换及 args.pt 依赖、PV 条件分支、输入数分发和所选 CUDA 2×8 低精度运算。独立复核坐标恢复、误差展开、贪心教学例和主体/码本/尺度计费。第04批公共页的 E8P 与加性预算得到交叉支持。

未重核全部 Hadamard 常量/概率证明、离线统计及微调调用链、各 CUDA host/同步/归约、beam search 全实现、模型适配器或历史实验协议；页面原有“已核”描述不等于本轮全部重新审计。未运行上游或实验。改后链接检查：6 页、32 项和差异空白检查通过；本批互链与相关公共表示已核，其余目标全文未逐条阅读。

提交：`docs: explain batch 05 quantization artifact flow`；此前审核提交 `ce9f404` 的有效证据已纳入本记录。

## 06 · 因子、多精度与其他编码（4 页）

重点：各编码解决的部署需求、表示约束和真实成本，检查与综合页的一致性。

- [x] [DBW：在 SVD 分量上联合学习秩与位宽](wiki/methods/dbw.md)
- [x] [StagQ：共享元数据的前缀权重流与稀疏保护](wiki/methods/stagq.md)
- [x] [FlexQ：INT6 分组量化与二值 Tensor Core 执行](wiki/methods/flexq.md)
- [x] [FlexQ 的位平面、组恢复与所选调用接口](wiki/implementation/flexq-bitplanes-and-group-restoration.md)

改善与复核（2026-10-15）：四页全文与主要机制已核。FlexQ 方法页补清 T/d/o 与 M/K/N 的对应关系，避免把 M 仅当 batch；实现页先说明离线权重、在线激活、位平面点积和分组恢复，再定义逻辑矩阵、存储转置、K 方向分组与 M 方向 chunk。保留模拟和原生执行的差异、式6缺位权与代码补全、浮点舍入次序和加载链未贯通的边界。改后可从正文解释输入怎样成为位载荷、整数结果怎样回到输出。

DBW 的成对因子、零位删除、原权重/因子预算、训练分配和实际两次浮点 Linear 已接通；StagQ 的前缀位、派生 affine 参数、共享元数据和稀疏保护已有公式与算例。两页独立阅读可复述流程与取舍，不为形式统一改写。

依据：DBW v1 与 `a45f26e1` 的分量配额、训练目标、word packing 和两次浮点 Linear；StagQ v1 的前缀、保护重建、元数据目标及代表质量/decoder 对照；FlexQ v2 位展开/式6、代表 PPL/消融，`a42424d8` 的 signed 位权、组尺度与归约。独立算术复核因子预算、3/5位 word 空位、前缀重建与 FlexQ signed 例子；未全面审计训练/内核、所有实验表或完整模型加载，未运行上游和实验。

改后链接检查 4 页、21 项与差异空白检查通过；本批互链和公共表示关系已核，其余目标全文不计本批覆盖。提交：`docs: clarify batch 06 FlexQ dimensions and execution`。

## 07 · 高维与二值表示（4 页）

重点：表示对象、选码和解码的整体思路；数学表示与硬件收益之间是否缺少解释。

- [x] [QTIP：trellis 高维量化、并行解码与尾咬合](wiki/methods/qtip.md)
- [x] [XOR-Trellis：局部候选集合、曲率加权路径与轻量解码](wiki/methods/xor-trellis.md)
- [x] [FluxBin：行列二值分解、显著列残差与输入查表](wiki/methods/fluxbin.md)
- [x] [SPHQuant：符号、球面方向与半径的独立编码](wiki/methods/sphquant.md)

改善与复核（2026-10-15）：四页全文已读并按表示→选码/训练→存储→解码→证据复核。QTIP 增加整体流程，将路径算例移到 bitshift 机制之后，用同一位流展开六个窗口，解释离线全路径搜索与在线独立解码的区别。XOR-Trellis 补充离线反馈/选路与在线值/尺度恢复的总流程。FluxBin 将质量、吞吐、能耗和消融拆为子节，把等效 TFLOPS 放回吞吐解释。SPHQuant 已有投影半径、完整位预算、训练变量和 GEMV 的完整主线，保留正文。既有原文差异和条件没有删去；本轮未发现需新增修正的核心事实错误。

原件核验：QTIP v4 的状态/位窗口、两遍尾咬合、计算/HYB 码、代表质量与速度表及融合/校准条件；XOR-Trellis v1 的候选组、四个 parity 掩码与 listing、局部最优条件、LDL 恒等式和实际对角目标、代表质量表、N3P 综合与解码范围；FluxBin v1 的行列分解、显著列残差、伪代码、LUT 计数/共享内存与完整预算、Llama-2 和 μ 消融表；SPHQuant v1 的球面分解、投影半径、位分配、角度/半径训练、W2 打包/GEMV 与代表消融和内存结果。只读取本地固定原件，没有改 raw 或运行作者程序。

独立复算：QTIP 的 128 条开放路径枚举与动态规划均得到 0.0307；开放边界 2.046875 和 XOR 加尺度 2.3046875 bpw；XOR 两个历史的四候选；SPHQuant 投影误差、2.25 bpw 和 1/128 KiB 表；FluxBin 3/17 KiB 每 token 共享内存与含残差的预算/操作数。它们是数学和表示核对，不是模型或硬件实验。未逐项重核所有附表/证明、完整打包/加载、作者 kernel 或设备表现；代码缺失处继续保留论文描述边界。

改后按正文重读编码和解码流程、最优性所针对的目标、全部预算及收益条件；四页链接 15 项与差异空白检查通过。提交：`docs: clarify batch 07 coding and decoding explanations`。

01–07 阶段结果：29 页内容审核与解释复核完成，其中 14 页修改正文，15 页确认已有解释充分；必要入链随标题调整同步，不将入链文件自动计入内容审核。全库机械检查（`check_wiki.py --root . --require-raw`）通过：213 个知识页、752 项来源（745 项本地、7 项固定外部）、241 个 Markdown 文件的 3112 项本地链接，错误和警告均为零；检查不验证论文结论、原件完整性或运行表现。保留第03批已撤回的误判说明。剩余 184 页、47 批未完成内容审核，下一批为08，本轮不扩展。

## 08 · 请求到模型执行（4 页）

重点：请求、调度、缓存、前向和返回之间的关系；区分各框架的版本与职责。

- [x] [nano-vllm 离线推理：token 进度、分页缓存与模型执行](wiki/implementation/nano-vllm-inference-execution.md)
- [x] [vLLM 推理执行：从 token 调度到变长批次](wiki/implementation/vllm-inference-execution.md)
- [x] [SGLang 推理执行：Radix 缓存、批次调度与重叠执行](wiki/implementation/sglang-inference-execution.md)
- [x] [结构化语言模型程序：依赖、前缀共享与约束解码](wiki/implementation/structured-language-model-program-execution.md)

改善与复核（2026-10-23）：四页全文完成阅读。vLLM 页补清调度输出保留的输入起点与调度器提前推进的进度，区分 GPU 写入和结果接收；按检查顺序解释完整输入预检查、本轮分配及命中块对空闲容量的占用。SGLang 页重写重叠执行段，沿连续轮次解释设备端 token 转交、当前前向与上一批 CPU 结果处理的重叠，以及依赖 grammar 更新的延迟采样。nano-vllm 的状态→块池→输入→模型主线和论文页的程序依赖→前缀复用→约束解码主线已充分，保留正文。

原件核验：nano-vllm `bb823b3e` 的调度/postprocess、块分配/哈希/释放、runner 输入与 Graph 分支、采样；vLLM `568afb3a` 的调度输出及进度更新、watermark/完整输入与本轮容量检查、前缀命中上限、块池引用与空闲队列、runner 位置和分段采样丢弃；SGLang `2f730e29` 的 prefill/decode 选择、PrefillAdder 预算及锁后复查、Radix 分裂/保护/淘汰/请求缓存、overlap 循环与 FutureMap。论文 v2 核对非阻塞解释器、Radix 共享与淘汰、DFS 最优性的容量条件与边下界、compressed FSM 和全历史重分词，以及代表缓存命中与维护开销报告。部分本地原件为云端占位文件，改用同 commit 的 nano-vllm 本地归档、上游固定 commit 源码和 arXiv v2 HTML 核验；临时材料未写入 raw。

改后依据正文复核请求进度、KV 生命周期与采样依赖，保留普通自回归主线及各版本边界。定向阅读两篇 Attention 设计页的元数据/槽位章节，与本批例子一致，不将其计入完整内容审核。四页链接检查 39 项通过，差异空白检查通过。没有运行框架、模型或性能实验；未全面重核所有模型层/TP/初始化、进程部署分支、历史文档图示、论文全部附表和其他存量链接目标。

提交：`docs: clarify batch 08 scheduling and overlap execution`，仅两篇正文与本记录。累计 33 页中，16 页修改正文，17 页确认解释充分。

## 09 · 服务内存与 Attention 接口（4 页）

重点：缓存管理与数值计算的交接；接口字段是否服务于清楚的执行过程。

- [x] [推理服务的内存管理与批处理](wiki/implementation/serving-memory-and-batching.md)
- [x] [vLLM 算子设计：Attention 后端、分页计算与图执行](wiki/implementation/vllm-attention-operator-design.md)
- [x] [SGLang 算子设计：索引化 KV、Extend 与 Decode 归约](wiki/implementation/sglang-attention-operator-design.md)
- [x] [FlashInfer KV 接口：分页写入、单请求 attention 与 NVFP4 尺度](wiki/implementation/flashinfer-paged-kv-write-and-nvfp4.md)

改善与复核（2026-10-23）：四页全文完成阅读。内存管理页先解释物理池、逻辑块和块表，再引入公式；补齐 query/位置定义，用原论文的 7-token、4-token 块例子说明填满尾块后才申请新块，并沿两个采样分支解释尾块复制、块表更新和引用释放。FlashInfer 页按调用方准备、接口工作与结果组织开头，补清分页 writer、paged wrapper、single reader 和 NVFP4 转换之间的关系。vLLM/SGLang 算子页已能接通模型输入、KV 写读、在线归一化与分段归约，保留正文。

原件核验：PagedAttention v1 的块公式、按需分配、并行采样 COW、块大小取舍与 20–26% kernel 延迟报告；DistServe v3 的 M/D/1 与 TP/PP 公式、配置搜索和 KV pull；Sarathi-Serve v3 的 decode 优先混合轮次、剩余 token 预算及历史 KV 重读。vLLM `568afb3a` 核 KV 更新的编译依赖、FlashAttention 缓存形状/stride 与写入、Triton GQA 行映射、在线 softmax、分段条件和归约；SGLang `2f730e29` 核 prefix/extend 元数据、两段读取共享累计、decode 的局部 O/LSE 和最终 value scale。FlashInfer 固定快照核页表/布局、single decode 输入返回及文档差异、NVFP4 两套尺度与全局倒数。FlashAttention 文件的本地副本为占位文件，改读同 commit 上游源码，未写入 raw。

事实复核限制：FlashInfer append、single prefill、recursive attention 的历史快照为云端占位文件，本轮未能重读，保留已有证据和未核接口边界，未以当前网页替代历史版本。未重核全部历史性能表、来源配图、量化方法归因、模型/图执行分支或所有链接目标；SGLang 前缀生命周期复用第08批核验。未运行框架、模型、GPU 或性能实验。

改后沿“谁分配、谁写入、谁读取、如何归一化”复述正文；本批互链与第08批的槽位/请求说明相符。独立算术核对分页边界、7.5/6.5 两个分段加权例子、NVFP4 的 144 B 记录预算和尾部对齐因果范围；这是教学核对，不是设备验证。四页链接检查 47 项通过，本轮三文件差异空白检查通过。

提交：`docs: clarify batch 09 paged cache and attention interfaces`，仅两篇正文与本记录。累计 37 页中，18 页修改正文，19 页确认解释充分。

## 10 · MoE 路由与单设备执行（2 页）

重点：先解释稀疏专家计算的用途，再跟清路由、重排、量化与输出合并。

- [x] [MoE 与专家路由：稀疏计算、容量与量化对象](wiki/fundamentals/model/mixture-of-experts-and-routing.md)
- [x] [MoE 路由与量化专家执行：SGLang/vLLM 的单设备 FP8 主线](wiki/implementation/moe-routing-and-quantized-expert-execution.md)

改善与复核（2026-10-23）：两页全文完成阅读。基础页已区分专家容量、单 token 激活、批次专家负载及量化影响；修正 V3 段指向 V2 dropping 的“上文”为下文第3节。实现页已沿路由→配对索引→两次量化 GEMM→共享输出解释完整链路，保留正文，不为增加改动重写。

原件核验：DeepSeek-V2 v5 的式20–25、设备限制、训练 dropping 与模型配置；V3 v2 的 sigmoid/选择 bias/原 affinity gate、sequence-wise loss、node 限制、配置与 bias 更新条件；Qwen3 v1 的128选8、无共享专家、global-batch loss和表2。SGLang `2f730e29` 核 biased grouped top-k、配对间接读取、K组尺度恢复、gate 乘法与存储转换、routed 汇合缩放及 inplace 前的 shared 计算；vLLM `568afb3a` 核 grouped top-k、模型调用端的 scale 选择、runner 的 BF16 routed 缩放与 shared 相加、小批次免排序条件、第二次 GEMM 配对回读，以及 SiLU/量化融合条件和 CUDA FP32 中间值。对云端占位文件使用同版本 arXiv HTML 或同 commit 上游文件，原件未改动。

独立核对配对索引 `[1,5]/[2,4]/[0,3]`、补齐后12行、固定选集的 gate/专家误差展开和8/128选择比例。按正文复述时，论文版本与实现配置、选择分数与输出 gate、配对行与 token 行、scale 与 rho 的作用位置均可接通；本批互链关系已核。两页链接检查23项与本轮差异空白检查通过。

本次未加载模型或执行 CUDA，未重核全部 loader、factory、调优配置、CUDA 分派/归约变体、发布说明与其 PR、其他并行分支或全部存量链接目标。来源表的历史核读范围不代表本轮逐文件复审。提交：`docs: record batch 10 MoE review and correct reading pointer`，仅基础页与本记录。累计39页中，19页修改正文（含本批一处阅读指向修正），20页确认已有解释充分。

## 11 · MoE 专家并行（1 页）

重点：并行分工、通信与回传的完整关系；长页中通用逻辑和框架特例是否混杂。

- [x] [MoE 专家并行执行：SGLang/vLLM 的映射、通信与回传](wiki/implementation/moe-expert-parallel-execution.md)

改善与复核（2026-10-23）：完整阅读长页，保留已清楚的框架分支、布局和生命周期解释。在开头补入同一个源 token 选择两个 rank、四个专家的完整往返例子，把 global/local ID、一个接收行对应多个专家配对、normal/HT 本地加权与 LL 回源加权接到同一输出公式。第12节直接从该例推广计数，避免读者到文末才理解行数差异。改后沿“送给谁、算几次、在哪里乘 gate、如何回原行、何时加 shared”重新阅读，数值例与两条实现链相符；明确数学和相同不承诺量化/舍入后逐位一致。

本轮重核 SGLang `2f730e29` 的 normal/LL dispatcher、expected_m、handle/event/hook 状态机、DeepGEMM contiguous 与 EP pre/post、scatter 原子分配及逆索引、FP32 gather；vLLM `568afb3a` 的专家均分/余数/round-robin 映射、HT receiver/global ID 与无权重 combine、LL 原 ID/gate 保存及 Delegate combine、量化复用条件和 AG/RS manager 的 group/变长行归约。复用第10批实际模型调用端与 runner 的 rho/shared 核验。匹配 DeepEP 默认 pin 的 Buffer 接口重核 normal 对齐计数与 LL 的容量、scale shape、返程权重/handle 契约；设备内部去重、传输与舍入的全面复审留给第12批。部分本地源码是占位文件，改读同 commit 上游文件至临时目录，未改 raw。

单页23项链接检查通过；用精确分数核对两 rank 局部和2.5/6、回源和8.5、rho/shared 后18，另核 owner/local 编号、唯一行/专家配对/远端副本计数、expected_m 整除特例及 FP8 scale 载荷。差异空白检查通过。没有运行框架、模型、CUDA 或通信实验；未逐文件重审全部构造/分组选项、masked 设备调度、故障/重叠分支、FlashInfer 历史发布声明及其 PR。来源表的既有核读记录不表示本轮已复审每一项。

提交：`docs: connect batch 11 expert routing and return semantics`，仅本页与本记录。累计40页中，20页修改正文，20页确认已有解释充分。

## 12 · MoE 通信与矩阵乘实现（3 页）

重点：通信产物怎样成为专家计算输入；布局细节和性能边界是否有必要且相互一致。

- [x] [DeepEP 的 MoE 通信执行：去重、FP8 布局与输出回传](wiki/implementation/deepep-moe-communication-execution.md)
- [x] [DeepGEMM 的 MoE 专家执行：行布局、块尺度与 SM90 计算](wiki/implementation/deepgemm-moe-expert-execution.md)
- [x] [vLLM W4A16 MoE：AWQ 专家格式、配对读取与低精度加权](wiki/implementation/w4a16-moe-expert-execution.md)

审核与复核（2026-10-23）：三页完整阅读，确认现有正文已接通通信产物、专家行选择、量化恢复及输出汇合，保留正文。DeepEP 区分 rank 行/专家配对、消息长度/预留容量、普通与 LL 回传加权；DeepGEMM 将行布局、有效任务、尺度恢复和 padding 写回分别解释；W4A16 用配对索引、专家 stride 和 BF16 反例说明两次 GEMM 及 gate 的真实执行次序。三页与第11批框架页的分工、输入输出和 gate/rho/shared 归属一致，没有发现需补写或重组的解释断点。

本轮回查固定原件的重点：

- DeepEP S `9af0e0d0` 的 layout 逐槽专家计数与 rank presence、normal notify 的 prefix/alignment、LL 每 token 量化后按专家发送、接收 segment/scale strides、源端逐 top-k FP32 加权及 BF16 写回；C++ 的容量、scale 分配、SEND/RECV hook 与 stream 依赖；S launcher 的 rank/hidden 特化。另核 V `73b6ea4a` 的 LowLatencyLayout 消息容量与 odd/even 区域、hierarchical 两段 combine 及 helper 的 FP32 sum→BF16。默认 pin 与 Buffer 接口证据复用第11批及 raw 身份记录。
- SGLang 定制 DeepGEMM `b4296edc` 的 init/host masked API、contiguous tile 首行专家选择、masked_m 调度与 warp-group 起始行条件、无逐行有效前缀保护的 TMA store；SM90 核中的 B scale 装载、每128通道 WGMMA 局部点积、两侧尺度乘积、FP32 final_accum 与 BF16 转换。框架的 scatter/gather 与两次 GEMM 之间的数据转换沿用第11批核验。
- vLLM `568afb3a` 的 AWQ oracle repack/scale/zero-point 调用与 w13 的 size_k 条件、Marlin block 选择、配对 p 的两次读取、FP32 reduce 参数、workspace 与实际 moe_sum callback；设备模板的专家基址、有效配对计数、gate 转 T、结果转 T 后 __hmul2，以及普通 SiLU 的 T 中间舍入。已由正文保留的单组边界和其他分支限制不扩大为普遍支持。

三页18项链接检查通过。独立算术核对 BF16 gate 反例、配对表与16行 padding/20行容量、专家/组 stride、65有效行的 masked 尾 tile、分组尺度恢复、rank/专家计数、normal/internode/LL 载荷公式与 LL 预留容量、QP depth 边界，均通过。部分占位原件改从同 commit 上游读取到临时目录，未修改 raw。无 GPU、模型、JIT、网络或性能实验；没有重做 wheel/子模块逐文件身份比较，也未全面复审全部 kernel、heuristic、同步竞争、故障处理、外部 NVSHMEM/IBGDA 或未选分支。正文既有核读表与本轮回查范围分别保留。

提交：`docs: record batch 12 communication and expert kernel review`，仅本记录。累计43页中，20页修改正文，23页确认已有解释充分。

## 13 · MLA 基础与缓存执行（2 页）

重点：压缩缓存的目的、位置分支和执行路径之间的关系，避免读者在多个框架间自行拼接。

- [x] [MLA：联合潜变量、位置分支与缓存表示](wiki/fundamentals/model/multi-head-latent-attention.md)
- [x] [MLA 缓存与 Attention 执行：SGLang、FlashInfer 与 vLLM](wiki/implementation/mla-cache-and-attention-execution.md)

改善与复核（2026-10-23）：完整阅读两页。基础页已充分解释联合潜变量、吸收矩阵、位置分支、缓存容量与双重误差影响，保留正文。实现页保留三来源各自的调用链和版本边界，在 vLLM 历史前缀展开处补足量化层的参数接口限制：代码先以 params_dtype 兼容无 `.weight` 的层，随后仍访问 `.weight.dtype`；普通 BF16/FP16 条件会进入该分支。继续核对 AutoAWQ→Marlin 的 qweight/scales/qzeros 准备及通用反量化 helper，确认这些步骤不补出 `.weight`。正文将其限定为静态属性访问缺口，未宣称所有 AWQ 模型都运行失败，也未将吸收 BMM 准备推广为完整前缀 prefill 支持。改后重读前后文及来源表，缓存/工作 dtype、投影与量化层接口的职责已分清。

依据：V2 v5 同版本原文式9–19、模型维度/RMSNorm/缩放、V2-Lite、D.1/D.2 的训练与比较条件、部署 FP8/平均6bit cache/8×H800/5.76倍吞吐。SGLang `2f730e29` 回查展开/吸收分派、普通 query/value BMM、联合池/view/cast 写入、paged 读取前整池转型和 page_size=1 的索引；FlashInfer `a0a6b019` 核标准 plan/run 的 dtype/FP8限制及尺度验证、fa2 右对齐 mask/base-2 LSE/cooperative 合并、Hopper tile FP8→BF16 与尺度乘法；vLLM `568afb3a` 核吸收 BMM/工作权重、一次性 latent absmax scale、联合 writer、Triton latent/RoPE 反量化与 latent 复用作 V、自然 LSE 两阶段合并、scratch/输出 dtype，以及历史 chunk 展开调用。部分占位源码改从同 commit 上游读取到临时目录，未改 raw。

两页21项链接检查通过；精确分数核对 key/value 吸收，独立核算576元素/1152字节、物理页映射、右对齐可见范围与 base-2/自然 LSE 等价合并，均通过。差异空白检查通过。Git 中目标原始 blob 为占位文件，按修改前备份重算并匹配原 SHA-1 后恢复相同对象，再做差异核验；未改变历史。没有运行量化模型、GPU、编译或性能实验；未重核全部投影加载分支、planner/设备同步与寄存器细节、SGLang 声明依赖的 FlashInfer 0.6.12 底层、FlashAttention 设备核、FlashInfer 历史发布声明/PR 或分布式/稀疏分支。来源表的历史范围与本轮回查范围分开保留。

提交：`docs: qualify batch 13 quantized MLA prefix execution`，仅实现页与本记录。累计45页中，21页修改正文，24页确认已有解释充分。

## 14 · MLA 上下文并行（1 页）

重点：缓存分片、局部结果和跨 rank 合并是否组成完整解释。

- [x] [vLLM MLA 的 DCP 执行：缓存分片、局部 Attention 与跨 rank 合并](wiki/implementation/vllm-mla-context-parallel-execution.md)


改善与复核（2026-10-23）：完整阅读本页，确认已有解释充分，保留正文。页面已接通 TP head 分区与 DCP token 分区、owner/本地槽位、有效长度与分配容量、局部 attention、LSE 加权及 head owner 回收；也已区分 decode 的 query/O/LSE 通信与 prefix prefill 的联合历史 gather。空分片、chunk 对齐和工作 dtype 的限制均就近说明，没有将通信次数当作实测性能。

依据：固定 vLLM `568afb3a` 回查 block_table 的虚拟块与负 slot、get_dcp_local_seq_lens、公共 MLA 的 query head gather/value 上投影、默认 AG+RS 与 A2A 的实际分派、LSE 位打包与等待、两种合并对 NaN O 的处理，以及 DCP prefix metadata、workspace 分配、gather/reorg 与容量/长度断言。复用第13批 Triton 局部 attention 和普通 writer 核验。确认页面既有 A2A 空分片静态风险和 prefix chunk 容量反例，未发现需要新增的正文修正；未把这些算式检查写成设备复现。占位源码从同 commit 读取至临时目录，raw 未改。

独立整数核对不同 P/D/I 下的 owner、连续本地地址、虚拟页等价式、长度守恒与上界；复算 slot 50、35行的19/16分片、1152字节联合行、完整块命中，以及 C=16/D=4/I=8 的更早容量断言。另核 7.5 的 softmax 加权示例与 FP32 LSE 拆分重组，均通过。1页5处链接与差异空白检查通过；已读的 MLA 基础/单设备执行和缓存生命周期可承接必要前置。未重新核读全部配置/调度/投影调用链、外部 FlashAttention/NCCL 设备实现、历史发布声明与 PR；未运行上游、模型、GPU 或分布式性能实验。

提交：`docs: record batch 14 MLA context parallel review`，仅本记录。累计46页中，21页修改正文，25页确认已有解释充分。

## 15 · MLA packed 缓存与 DSA（2 页）

重点：缓存字段、候选索引、稀疏读取和设备计算的衔接，核对边界及重复说明。

- [x] [vLLM MLA packed 缓存与 DSA：字段、选择索引和稀疏读取](wiki/implementation/vllm-mla-packed-cache-and-dsa-execution.md)
- [x] [DSA 的设备执行：DeepGEMM logits 与 FlashMLA sparse attention](wiki/implementation/dsa-sparse-device-execution.md)


改善与复核（2026-10-23）：完整阅读两页，确认已有解释充分，保留正文。框架页已从两种独立缓存接通 indexer 量化、合法候选、共享 top-k buffer、主 cache/workspace 地址与 sparse prefill/decode；设备页补足 logits、主 QK/PV、读取恢复、在线 softmax 和 split 合并。两页分工明确，重复的公式用于核对框架与设备契约；没有把选择 logits 当作主 attention 概率，也没有把 top-k 等同于删除历史或仅恢复 S 行。

依据：vLLM `568afb3a` 回查 packed CUDA writer 的四组 FP32 scale/BF16 RoPE、indexer 的页内 key/scale 平面、融合 query RoPE/scale 入 weights、两个 clean_logits=False caller、短行 top-k 与非 compact 索引转换、separate prefill 的完整历史恢复与 topk_length 传递。DeepGEMM `a6b593d2` 核 API 的 FP8/FP4 判别、二维 context lens、page stride/view、padded logits 和 clean 条件，以及两种 SM90 logits kernel 的 WGMMA→ReLU→head weight→K scale 归约。FlashMLA `a8f794d1` 核 sparse Python 分派、prefill head gate/有效列前缀与索引 mask、V32 decode 的656字节/无动态 length限制、FP32 scale 先转 BF16、dummy读取/无效 payload 清零，以及 prefill/直接 decode/split combine 的 LSE 单位与空行 sentinel。占位外部库从同 commit 归档读取到临时目录，未改 raw 或运行源码。

独立复算656/132字节布局、page与双池预算、逻辑65→slot129、因果区间、正尺度移出ReLU和有内部空洞的 count/前缀反例，均通过。另用明确舍入算术核对 scale=FP32(450/448)、FP8值1.5 时两种恢复式分别得1.5078125与1.515625，支持正文“不同舍入位置不保证逐位一致”，不作为设备误差实测。两页17处链接与差异空白检查通过；本批互链及前两批 MLA 前置关系已读，其他存量链接目标全文未逐一重读。

没有安装、编译、JIT、GPU/模型或性能实验；未重新核读全部模型 registry/加载、全部 top-k 算法、scheduler 分配与同步细节、CMake 构建过程、其他架构/格式或分布式分支。没有发现需要新增的正文修正。

提交：`docs: record batch 15 packed MLA and sparse device review`，仅本记录。累计48页中，21页修改正文，27页确认已有解释充分。

## 16 · 分布式与训练状态（5 页）

重点：区分训练分片、推理并行和服务编排，解释各产物和通信的实际用途。

- [x] [多 GPU 集合通信：归约、分片与 ring 成本](wiki/fundamentals/hardware/gpu-collectives-and-communication-cost.md)
- [x] [张量并行与量化：分片、通信和元数据](wiki/implementation/tensor-parallel-quantization.md)
- [x] [分布式 LLM 服务编排：路由、副本与 KV 交接](wiki/implementation/distributed-llm-serving-orchestration.md)
- [x] [FSDP2：参数分片、计算期聚合与checkpoint](wiki/implementation/fsdp2-parameter-lifecycle-and-checkpoint.md)
- [x] [DeepSeek-V3的FP8训练：GEMM、缓存与通信](wiki/implementation/deepseek-v3-fp8-training.md)

改善与复核（2026-10-23）：完整阅读五页，确认已有解释充分，保留正文。集合通信页已分清归约/拼接/交换及每rank/全组字节口径；TP页将数学切片、bias、GQA复制和量化元数据接通；FSDP2页追踪持久分片、临时参数、梯度和保存；服务页区分路由、容量、缓存状态与传输完成；V3页分别说明计算输入、局部累加、激活缓存、通信和优化器状态。跨页前置能承接这些不同职责，未发现需要新增的正文修正。

本轮依据与范围：

- 集合通信：IIT第6讲第15–24页及第8讲第31–44页，回看第36页原图，确认2p−1原语步骤与2(p−1)传输的区别。复算发送/接收/全组字节与延迟式的假设；未重新核读全部RDMA/rail讲义页或NCCL实现。
- TP：固定vLLM `568afb3a`、SGLang `2f730e29` 的并行线性层，回查行并行切片、rank0 bias、归约条件、KV head复制与SGLang受条件控制的量化通信；核SGLang AWQ输入group/输出pack对齐与参数shape，并复用第13批AutoAWQ→Marlin的形状和分组检查。未重核所有Llama调用、加载分支或通信设备实现。
- FSDP2：保存教程的参数组/DTensor、优化器构造、预取、混合精度、state dict与migration段落。两处最终torch.save仍没有单writer guard，与正文已有静态风险一致；不扩大为当前库故障。未重新核原图、外部example或保存恢复运行。
- 服务编排：Dynamo保存的分离路径、xPyD、代际namespace、N−2范围及1.4.2配套表；Ray固定`642b00f8`的模型/副本路由、Po2/10%阈值/KV事件、资源单位、DP gang伸缩与失败、decode发起P/D及预热。KVBM原图确认QPS=2时0.269s/3.223s和约12倍TTFT比；其他两张性能图、Dynamo总体稿和Ray core全文本轮未重新取得/复核，保留正文已有版本与图文差异边界。未核匹配实现、connector同步与故障恢复。
- V3：同版v2 PDF重新取得，SHA-256与归档一致；回查图6/7原页、§3.2–3.3和附录B的精度、128元素/4次WGMMA、FP32主权重/累积梯度、BF16 moments、E5M6特例、FP8 dispatch/BF16 combine、训练并行与loss/发散条件。未重核全部训练/评测表、调度图或HAI-LLM/PTX实现。

独立算术核对TP结果17、GQA的2 query heads/每KV head复制2份、AWQ两种切片与跨group反例、DP组计数、TTFT比，以及按128维分组恢复的精确分数恒等式，均通过。五页31处链接与差异空白检查通过；本批互链与已审MLA/引擎关系已读，其余存量链接目标全文未逐一重读。占位源码与论文使用同版本临时副本，raw未改；没有运行上游、训练、模型、GPU、checkpoint或性能实验。

提交：`docs: record batch 16 distributed execution review`，仅本记录。累计53页中，21页修改正文，32页确认已有解释充分。

## 17 · KV 量化的公共解释（3 页）

重点：缓存对象、误差传播、读取粒度和生成过程的联系；定义与条件是否完整。

- [x] [KV cache 量化的对象与粒度](wiki/theory/kv-cache-quantization-objects-and-granularity.md)
- [x] [Attention 量化误差传播：从 KV 重构到输出与生成](wiki/theory/attention-quantization-error-propagation.md)
- [x] [Attention sink 选头图谱：量化迁移、集合边界与校准](wiki/theory/attention-sink-map-transfer.md)

改善与复核（2026-10-23）：完整阅读三页，修改对象与粒度页、误差传播页；sink 图谱页已有充分的对象、统计定义和证据边界，保留正文。对象页补明 KIVI 数值采用逐元素相对误差的 Frobenius 范数，不是范数之比或百分数；修正 SAW-INT4 预填充增量开销与内核总耗时的混淆。误差传播页将输出投影输入维度改为 Value 维度，明确 Q/K 与 V 维度可以不同。同步修正第18批 SAW-INT4 方法页的同一耗时描述，并保留原文倍率概括与原表数据的差异；这项定向修改不计为该页完整审核。

本轮依据与范围：

- KIVI v2：回查 `method.tex` 的 K/V 相对误差表、Value 输出误差定义、粒度解释与流式算法，核对 13.67/4.55、47.00/9.60、3.55/49.89 及残差窗口条件。SAW-INT4 v1：回查 `section6.tex` 单层预填充剖析表及紧邻说明；写入倍率约1.32–1.59，反量化约2.27–2.83，原文的1.33–1.58不能概括两者。8K 两项新增21.37 μs、占融合配置总时长0.29%，自身合计占0.69%，口径已分别标明。
- NOVA-KV v1：回查源文的查询加权、softmax 范数界与联合误差展开。WUSH-KV v1：同版 PDF 的 SHA-256 与归档一致，核读 §4.2 和附录 C 的不同 head 维度、零残差 Hessian、共享头导数与交叉项，以及便宜代理和位置 Hessian 的区别。未将局部输出重构扩展为任务质量保证。
- BOS-Sink Topology v1：核对同版源文，重新取得的 PDF 与归档 SHA-256 一致；回查首位置定义、Sample/Cal 聚合顺序、Jaccard/JS 口径、三模型表、层内反例、跨域对照、校准子采样及 Jetson 无效图谱条件。现有因果均匀基线和 null 参考限制成立，无需修改。

独立算术复核 SAW 倍率/占比、Jaccard 成员保留与随机集合基线、因果均匀注意力基线；用 Q/K 维度2、V维度3的固定小矩阵核对 GQA 的 K/V 导数及零扰动 Hessian 方向二阶量，均通过。已读的 CPU 教学脚本22项检查通过，覆盖局部误差恒等式、范数界例子、元数据预算及简化缓存轨迹；不作为模型或设备验证。四页56处链接及差异空白检查通过，新增方法页锚点的上下文与目标段已读。

改后沿缓存对象→粒度/格式→局部误差→生成边界重新阅读，解释链可直接接通。复用此前 MLA/DSA、格式与预算的已核证据；本轮未重新核验全部 KV 方法的源码、质量表、CalibQuant 原件或存量链接目标全文，其余方法的完整审核仍按第18–19及后续批次进行。raw 未修改；没有运行上游、模型、GPU 或性能实验。

提交：`docs: correct KV profiling costs and attention dimensions`，仅三篇受影响正文与本记录。累计56页中，23页修改正文，33页确认已有解释充分；跨批同步的 SAW-INT4 尚未计入。

## 18 · KV 量化与服务实现（4 页）

重点：方法改了存储、更新还是 Attention 计算；质量证据与服务代价是否区分。

- [x] [KIVI：键按通道、值按 token 的 2 bit KV cache 量化](wiki/methods/kivi.md)
- [x] [KVQuant：RoPE 前缓存、敏感度码本与稀疏离群值](wiki/methods/kvquant.md)
- [x] [SAW-INT4：面向真实服务约束的 4 bit KV cache 量化](wiki/methods/saw-int4.md)
- [x] [OSCAR 的混合 KV 缓存：INT2 格式、窗口更新与分层 Attention](wiki/implementation/oscar-mixed-kv-cache-execution.md)

改善与复核（2026-10-23）：四页完整阅读并复核，修改 KIVI、SAW-INT4、OSCAR，保留 KVQuant 已充分的正文。

- KIVI：补清普通 decode 先用全精度 K 尾部计算 logits、再保存量化 K，先算 Value 输出、再移出 V 的顺序，避免把调用结束后的缓存格式当成本步读取精度。将跨 token 的影响具体解释为共享尺度改变网格；效率段补上 R=32/128，修正“整机峰值”为含权重的 GPU 峰值显存，并区分已测负载和作者对其他负载/融合的预期。CoQA 指标保留论文自身的标注，未据此声称核过 harness 计分实现。
- SAW-INT4：重写分页和内核限制段，将论文的“唯一兼容”限定在其页池与执行假设内；用已核 OSCAR 混合池承接另一条实现路径。补清 KMeans 对照实际保存质心索引加量化残差；指出论文的整数零点、clip、相邻打包描述与固定代码中的浮点零点及两半通道打包不同。保留第17批已经修正的剖析倍率和增量占比。
- OSCAR：补上调用次数的条件：整个 batch 的两类索引均非空时才有两个 stage1 加一个 stage2；空 tier 跳过相应 stage1。现有格式、窗口和读写精度解释保持。
- KVQuant：pre-RoPE 位置恢复、归一化后的敏感度尺度平方、固定 Key 阈值与在线 Value 参数、稀疏元数据和容量/质量/kernel 分别计量的解释已充分，无需改写。

本轮依据与范围：KIVI v2 的 LM-Eval/LongBench/消融表及效率段，复用第17批分布与误差表核验；固定 `876b4d2d` 普通 `LlamaAttention_KIVI.forward` 的 prefill/decode 和 `new_pack.py` 量化包装。KVQuant v6 源包 SHA-256 与登记一致，核读方法、敏感度/归一化推导、校准与位宽假设、CSC/CSR/kernel/限制附录，并核 PPL、LongBench、RULER、CPU top-k 与16K kernel代表数值；未核全部评测表或百万 token 实际执行。

SAW-INT4 v1 核对系统约束、KMeans残差与Hessian方法、精度对照及服务报告，沿用第17批剖析表复算；固定 fast-rotation `0fcc2419` 回查融合writer、pool分派、GQA恢复、split归约与FA3调用/flatten的坐标和暂存。OSCAR `41ebcdba` 回查独立arena、页几何、普通writer与flush裁剪、plan/apply次序、mixed GQA的元数据类型和分层wrapper、prefill恢复helper。未重新逐行核全部scheduler/allocator、离线旋转、V折叠或其他配置，保留正文已有静态范围与未验证边界。

独立教学算术复核 KVQuant 的归一化敏感度等式、0.32 bit稀疏开销与kernel倍率；枚举INT2四码及INT4两码各256种打包；复算OSCAR排序/二分阈值122/121.046875、32步flush轨迹和KIVI的128步读写/位置守恒，以及6.4/3.56倍完整记录预算、129 KiB scratch和LSE合并，均通过。四页31处链接和差异空白检查通过；新增OSCAR链接的源段与目标全文已读，其他跨批存量目标未逐一重读。修改后沿写入→持久格式→窗口→读取→输出重新阅读，三个方法的精度边界可区分。占位材料以同版本临时副本核验，raw未修改；没有执行上游、模型、GPU或性能实验。

提交：`docs: clarify KV cache update timing and serving constraints`，仅三篇正文与本记录。累计60页中，26页修改正文，34页确认已有解释充分。

## 19 · KV 变换与动态精度（5 页）

重点：查询、缓存统计、编码与动态选择分别起什么作用，检查方法间比较条件。

- [x] [Kitty：动态 K 通道提精度与双层 2-bit 缓存页](wiki/methods/kitty.md)
- [x] [NOVA-KV：查询加权变换与等体积分组向量量化](wiki/methods/nova-kv.md)
- [x] [WUSH-KV：联合缓存统计与读取敏感度的可逆变换](wiki/methods/wush-kv.md)
- [x] [QJL：用二值随机投影直接估计注意力分数](wiki/methods/qjl.md)
- [x] [TurboQuant：随机旋转码本与残差内积修正](wiki/methods/turboquant.md)

审核与复核（2026-10-23）：五页完整阅读，检查从误差目标、变换或动态精度选择，到编码、读取及评测的解释链。QJL 表 1 的 41.52/42.83 属于原表 `MultiQA-en` 列，正文误写为 TriviaQA，已修正并重读上下文。其余四页已有充分解释，保留正文；保留 QJL/TurboQuant 原文理论问题的明确反例，以及各方法名义位宽、完整存储与实际性能的区别。

本轮原件核验重点：Kitty v1 的幅值代理、通道增强与作者评测，固定代码 `dfd2c07b` 的缓存分区、量化时机、位平面、索引与元数据、单 token attention 和包含缓存构造的计时；NOVA-KV v1 的查询加权变换、等体积分组与高分辨率边界、校准/码本、部署 V 路径、sink 偏移、chunked prefill 和批量 profiling；WUSH-KV v1 的阻尼构造、配对变换、trace 目标与裁剪假设，以及不同评测的量化器、保护带、校准和质量数字；QJL v2 的估计器、概率常数、正交化条件、表 1 和单层计时；TurboQuant v1 的球面分布、标量量化/残差修正、球面下界证明问题、混合位宽算术和质量表。部分占位原件按固定版本下载至临时目录并核对归档哈希，未修改 raw；来源身份与仍有效的前批核验复用。

改后仅依据正文复述五种方法的用途、写入/读取过程和代价，未发现其他解释断点。五页28项链接检查通过；复算 QJL 精确失败概率 0.06323（原常数要求不超过 0.05），与已有结果文件一致；TurboQuant 二维反例 MSE 约 0.18943 小于所印下界 0.25、混合位宽为 2.25。用不对易正定矩阵独立核对 WUSH 的成比例变换统计、等对角、总能量与 trace 最优值，以及 NOVA 的加权距离和 Query/Key 配对恒等式。差异空白检查通过。上述为教学算术，无模型、GPU 或服务实验；未独立证明全部集中/裁剪定理、复现全部质量表或性能图，也未核对未归档的作者实现。沿用的 PDF 核读记录不表示本轮重新渲染所有图表。

提交：`docs: correct QJL benchmark label and record KV review`，仅 QJL 正文与本记录。累计65页中，27页修改正文，38页确认已有解释充分。

## 20 · GPU 计算与数值基础（4 页）

重点：概念在算子执行中的作用、必要前置和示例，检查基础页是否被具体实现细节淹没。

- [x] [GPU 的执行模型与存储层次](wiki/fundamentals/hardware/gpu-execution-and-memory-hierarchy.md)
- [x] [算术强度与 roofline 分析](wiki/fundamentals/hardware/arithmetic-intensity-and-roofline.md)
- [x] [浮点表示与累加：范围、精度和舍入顺序](wiki/fundamentals/numeric-formats/floating-point-and-accumulation.md)
- [x] [FP8 与 Microscaling 数值格式](wiki/fundamentals/numeric-formats/fp8-and-mx-data-formats.md)

改善与复核（2026-10-23）：四页完整阅读。GPU 执行与存储页已能接通线程组织、同步、存储访问与量化成本，保留正文。roofline 页保留讲义的运算量/流量算例，补清峰值必须匹配运算和执行单元、Bytes 与带宽必须对应同一级存储；删除仅用 BF16 Tensor Core 峰值即可确认逐元素算子瓶颈的概括，表格改为有条件的模型提示。浮点页限定 FP16/BF16/FP32 的特殊值规则，并为非结合反例明确最近偶数舍入。FP8/MX 页区分共享尺度与元素编码，修正特殊值和末尾比较表对 MXINT8 的过度概括；区分保持原尺度分组的转置与沿新归约维重新量化，限定两份量化权重的需求；说明七个新增 E4M3 幅值属于同一 binade。

核验：CS336 `8b59b507` 的格式、算术强度、峰值与 MFU 算例；MARLIN v1 的 SM/执行单元、异步搬运、布局及 A10 临界批量，QServe v3 的 A100 规格、W4A16/W8A8 交叉点与部分和寄存器开销；Marlin `1f25790b` 的反量化常量及 MMA 类型；CUDA Samples `b7c5481c` 的双屏障和转置 padding；warp 原语归档的成员集合、active mask、共享内存读写和锁步限制。FP8 Formats v2 核编码表、缩放、模拟训练、正文所列质量表及限制，Microscaling v3 核值语义、具体格式、转换和训练流程；Llama 3 v3 核选择性 FP8 与尺度上界，V3 v2 核 FP8 节的分组/累加/状态/缓存/通信，ggml `b820cc8e` 核两种 FP4 块结构。不可直接读取的占位原件未触发下载回填；固定版本源包取到临时目录后核对归档哈希。

CUDA SIMT/编程模型及浮点本地历史正文为占位文件，本轮以官方现行页面补核访存、cluster、统一地址/内存、FMA 与舍入规则；这不证明现行页面与历史快照逐字一致。原页对图注、课程死锁示例、旧 shared 反转示例及源码保存缺口的既有核读记录保留，本轮未重核这些图或全部细节；未复核 MX 全部质量表、完整 OCP 规范或运行硬件。

改后复读三页修改处及相关前后文，格式、运算、计费和执行条件分工一致。四页32项链接检查通过；独立枚举 FP8 有限正值与 binade 数，核 FP16 中点/非结合与16种 INT4 嵌入、32-bank 步长和32-byte事务计数、4.25/4.5 bit预算、32×32 MX 转置重分组反例及50/约74临界批量，均通过。差异空白检查通过；无模型、GPU、编译或性能实验。

提交：`docs: clarify roofline and low-precision format assumptions`，三篇正文与本记录。累计69页中，30页修改正文，39页确认已有解释充分。

## 21 · 算子映射、布局与编译（3 页）

重点：从逻辑计算到线程、地址和编译产物，避免术语与接口罗列。

- [x] [GPU 算子的计算模式：逐元素、归约与分块矩阵乘](wiki/fundamentals/operators/gpu-kernel-computation-patterns.md)
- [x] [张量布局与算子接口：从逻辑下标到内存地址](wiki/fundamentals/operators/tensor-layout-and-kernel-contracts.md)
- [x] [Triton 语言与编译语义：从逻辑张量到 GPU Kernel](wiki/fundamentals/operators/triton-language-and-compilation.md)

改善与复核（2026-10-23）：三页完整阅读。计算模式与布局页已有从数据依赖、工作分配到地址、边界和调用条件的解释，保留正文。Triton 语言页补上运算相关的类型提升：FP16/BF16 的除法与取模有 FP32 分支；BF16 tensor 与整数 tensor 混合加乘也按源码提升到 FP32，与同版文档示例不同。区分 tensor 与字面量，避免把普通加法的规则推广到所有运算；改后重读数值章节，保留先转换再平方、归约和点积精度各自判断的条件。

本轮依据：固定 Triton `81a46fa0` 的向量加法、softmax、矩阵乘与 LayerNorm 前向，语言文档、`semantic.py` 类型检查/提升、descriptor 与 where 接口、JIT 启动缓存及调试文档；Hugging Face kernels `5c2cf07f` 的 CUDA 初始化模板与注册，源包哈希核对后只提取所需文件。回查保存的 Group GEMM 普通/TMA kernel 与包装、CUTLASS Layout/TensorRef/View 和旧 iterator 定义、CUDA Tile 的启动/边界/归约/atomic，以及 softmax worklog 的在线与并行片段、warp 同址聚合。不可读占位原件用固定版本临时副本核验，raw 未修改。

CUTLASS 历史博客与 Efficient GEMM 的本地正文为占位文件，以官方现行页补核 SIMT 外积/寄存器复用与 epilogue 交换，不据此声称与历史快照逐字一致或重核所有配图。复用第20批 CUDA Samples 双屏障、第16批 FlashAttention 的有效核验；定向读 RMSNorm 与门控实现页衔接工作分配，完整实现审核留在第25批。本轮未重核课程全部图示、CuTe 完整代数、两库全部源码及所有存量链接目标全文。

独立复算 stride/容量、CuTe 16 个坐标、向量尾块、1920 组含末组的 grouped 映射、softmax 共同基准与错误填充反例、归一化有效分母、GEMM 流量及同址 atomic 预留；均通过。三页40项链接及差异空白检查通过。改后沿布局→计算模式→语言与启动重新阅读，未发现其他解释断点；这些是静态核读与教学算术，没有执行上游、interpreter、模型、GPU 或性能实验。

提交：`docs: clarify Triton operation-specific type promotion`，仅语言页与本记录。累计72页中，31页修改正文，41页确认已有解释充分。

## 22 · Tensor Core、流水与 CUTLASS（4 页）

重点：各层抽象的职责，异步搬运、计算和缓冲复用怎样配合。

- [x] [Tensor Core 与量化 GEMM：从 Tile 到寄存器和编译产物](wiki/implementation/tensor-core-quantized-gemm.md)
- [x] [GPU 异步拷贝与多级流水：等待完成和缓冲复用](wiki/implementation/gpu-async-copy-pipelines.md)
- [x] [Hopper BF16 GEMM：TMA、WGMMA 与缓冲复用](wiki/implementation/hopper-gemm-tma-wgmma-pipeline.md)
- [x] [CUTLASS GEMM 的组成：类型、运行参数与调度](wiki/implementation/cutlass-gemm-composition-and-dispatch.md)

改善与复核（2026-10-23）：四页完整阅读。Tensor Core 页已从协作片段、解包/缩放、split-K 接到编译检查；异步流水页已区分读前完成与覆盖前释放、组等待距离和排空，均保留正文。CUTLASS 组成页修正 EVT 回调顺序：`reduce` 在 register→shared 之前，`postreduce` 在之后，TMA 后有 `tma_store`；并说明具体节点决定回调是否实际归约。Hopper 页补明固定驱动只以 `diff > 0.1` 判断，NaN 差值会漏过；检测到普通超阈值也只打印并继续计时。改后重读两处前后文，保留既有配置、同步缺口和作者性能边界。

本轮核验：CUDA 11.8 官方归档的 m16n8k16 浮点片段坐标、寄存器和 ldmatrix；Marlin `1f25790b` 的 MMA/ldmatrix、stage 等待和组内反量化缩放；vLLM `568afb3a` AWQ Triton 的索引、mask、元数据、累加及包装，与 SGLang `2f730e29` 对应两个函数作 AST 对照，结构相同。Triton `81a46fa0` 核阶段登记、asm/SASS 与二进制加载资源字段。CUTLASS `e8ecfad7` 核 SM80 copy 包装与 SGEMM 预取/等待/轮换片段；保存的 CUDA async 文档核 LDGSTS、空 commit 与 TMA arrival、proxy fence、发起者等待，Synchronization 文档核四个方法与参与者/状态示例。

fast.cu 按固定 `2dfe5e26` 下载临时源码包并核 PAX commit，核 M11 输入/计算/输出和 wrapper、11→12 全部差异，以及 H100 驱动与 Makefile。新下载包容器字节与旧归档哈希不同，未宣称容器一致，未回填 raw。输入 full/empty、cluster arrival、跨任务 parity 与静态调度得到支持；已记录的输出 proxy、复用协调和末轮等待缺口仍保留。未编译或运行这些路径，不以静态推演证明 GPU 无竞争。

CUTLASS GEMM API、CUDA 9 Tensor Core 博客及 H100 worklog 本地正文为占位文件，以其官方/作者现行页面补核层次/类型/Auto、WMMA 代码与历史库规则、资源/调度及代表报告；不视为历史快照逐字核验，也未重核全部图片。Quickstart 核保存的 Hopper 参数/stride/分配/调用与 Library 选择。Speaking Tensor Cores PDF 哈希与登记一致，核读第42–51页文本，并渲染查看第51页确认 EVT 顺序。既有其他图示、上游 Skill 建议、完整 CuTe/WMMA 实现及全部旧性能记录未全面重核。

独立复算 MMA 坐标全覆盖、32种 split-K 尾部分配、Hopper 累加器/输入/输出空间与寄存器预算、NaN 比较反例、FIFO 组等待和空提交排空关系；四页30项链接及差异空白检查通过。改后沿操作数片段→流水→consumer 输出→主机参数重新阅读，未发现其余解释断点。没有运行上游、模型、GPU 或性能实验；存量链接目标未逐篇重读，静态检查不等于客户端跳转测试。

提交：`docs: correct EVT callback order and GEMM validation limits`，两篇正文与本记录。累计76页中，33页修改正文，43页确认已有解释充分。

## 23 · 低位矩阵乘内核（3 页）

重点：打包、反量化、块尺度和硬件执行之间的关系，公共内容与实现专属条件是否分开。

- [x] [权重量化反量化内核的契约：AWQ 与 marlin 两种实现](wiki/implementation/weight-only-dequant-kernels.md)
- [x] [Marlin：批处理 W4A16 GEMM 内核](wiki/implementation/marlin-batched-w4a16-gemm.md)
- [x] [W8A8 算子：激活量化、整数 GEMM 与输出校正](wiki/implementation/w8a8-quantization-gemm-kernels.md)

改善与复核（2026-10-23）：三页完整阅读，修改 Marlin 与反量化契约页，保留 W8A8 已充分的正文。

- Marlin：以实际参数表替换易混淆的接口摘录，区分逻辑 K×N 权重与 `[K/16,2N]` INT32 存储，补齐尺度置换、Layer 的 G/K/N 限制与锁缓冲要求，指出原尺度注释的 M/K 笔误。明确流量式未含尺度与归约，按图1撤回所有单 token 内核都近理想线的概括，区分四位 PyTorch 对照与 FP16 分母；端到端结果补上64输入/64输出的短序列条件。
- 反量化契约：注册清单只能证明扩展提供入口，不能证明模型调用了融合算子或把加速归因于融合；改为沿实际调用核对，并区分矩阵乘与完整 Linear 的计时。保留已有 AWQ 新旧布局、SGLang GPTQ 与 vLLM 非对称 Marlin 的版本边界。
- W8A8：表示公式、两种舍入与零行处理、SM80 流水和输出校正均可沿正文连接，核对后无需改写。

本轮原件范围：MARLIN v1 PDF 下载副本 SHA-256 与登记一致，目视图1、图6/7，并定向读作者 TeX 的设计、基准条件、质量表及端到端解释；原始 Marlin `1f25790b` 的 `mul/Layer/pack`，位转换和 MMA 复用第20/22批核验。AWQ `d6e797a4` 回查 qmodule、新 GEMV 的局部累加/归约及新 GEMM 主机分派；SGLang `2f730e29` 回查 INT8 quantizer、SM80 shape、SM90 EVT、自定义 epilogue、GPTQ repack 与 Marlin 流水；vLLM `568afb3a` 回查对称/非对称量化、CUTLASS wrapper/校正 visitor 和 Marlin 零点列坐标、共同基底、缩放与输出转换。另定向取得 CUTLASS `57e3cfb4` 的三个模板文件，核对 DefaultGemm→DefaultMma→MmaMultistage 的预热、等待、寄存器轮换与排空。未重核所有上层加载器、iterator、其他模板或架构；既有细节保留原核验范围，不把本轮定向检查表述为全部源码审计。

现有 CPU 教学脚本9项检查全部通过，覆盖舍入、零尺度、整数校正范围、FP32结合次序、repack与部分和；其输出日期字段沿用脚本固定的2026-09-22，本轮未改写固定结果。三页34项链接和差异空白检查通过。改后沿逻辑矩阵→打包/元数据→寄存器恢复→累加/输出与测量条件重新阅读；没有新增链接或移动标题，存量链接目标未逐篇重读。未执行上游、模型、GPU 或性能实验，raw未修改。

提交：`docs: clarify Marlin storage contracts and benchmark scope`，两篇正文与本记录。累计79页中，35页修改正文，44页确认已有解释充分。

## 24 · Blackwell 块缩放执行（2 页）

重点：硬件接口与算法计算的对应，输入尺度、累加与输出的完整流程。

- [x] [GB300 NVFP4 GEMM：输入双环、TMEM 累加与输出复用](wiki/implementation/blackwell-nvfp4-tmem-execution.md)
- [x] [CUTLASS SM100 块缩放 GEMM：指令选择、协作分块与尺度布局](wiki/implementation/cutlass-blackwell-block-scaled-gemm.md)

改善与复核（2026-10-23）：两页完整阅读，现有解释已充分，正文均保留。

CUTLASS 页按低精度元素/尺度→布局和对齐→指令族→整体/每SM tile→尺度物理块→输出表示复核。保存正文SHA-256与登记一致；定向回查块缩放定义、类型表、表3/11及builder例、auto policy、epilogue/SFD、尺度布局与SM120边界。两张尺度图因本地占位另取临时副本，SHA-256均与登记一致并目视核对；图示的16r+4u+v与K组优先块次序支持正文推导，未用现行网页覆盖旧正文。

GB300 页复用第22批已核PAX commit的 fast.cu `2dfe5e26` 临时归档，未声称新归档压缩字节与原包哈希相同。本轮读GB300 README、Makefile和benchmark shell，定向核 `main.cu` 的FP4/尺度编码、pack、cuBLASLt参数、small/user gate、三类计时与slot预算；`gemm9.cuh` 的shared/TMEM几何、K768主循环、producer/MMA/epilogue与teardown、owned分区/验证、auto选择和route上传；以r0完整组及输出等待对照。源码确认跨窗步骤为编号2/5，三个A/B槽最后reader为2/5/7；r9第二band后的wait/free只支持重叠边缘释放，正文对其余band值可用性和128-bit尾store行对齐保留的限制仍成立。小gate只覆盖所列K尾、用户shape依赖vendor对照、fallback不突破4096 tile容量等边界保留。

独立教学算术枚举512个尺度字节并检查多块/非整边缘坐标唯一性，复算36列交集、两端先读64列覆盖、K窗口最后reader、65536/9216传输字节及230400B shared占用，全部通过。两页10项链接和差异空白检查通过；两页相互引用的正文均已读，其他存量目标未逐篇重读。未重新核全部r1–8、r9深层尾分支、L2探测或CUTLASS设备实现，也未编译、执行上游、运行GPU或测量性能；raw未修改。

提交：`docs: record Blackwell block-scaled GEMM review`，仅本记录。累计81页中，35页修改正文，46页确认已有解释充分。

## 25 · 归一化、激活与归约（4 页）

重点：算子在模型中的作用、数值语义及线程分工，区分必要例子和重复基础。

- [x] [LayerNorm、RMSNorm 与部分统计：归一化和不变性的条件](wiki/fundamentals/operators/layernorm-rmsnorm-and-partial-statistics.md)
- [x] [RMSNorm 的 CUDA 与 Triton 实现：行归约、残差与舍入](wiki/implementation/rmsnorm-cuda-triton-kernels.md)
- [x] [CUDA softmax：线程分工、局部统计与两级归约](wiki/implementation/cuda-softmax-row-reductions.md)
- [x] [门控激活的 CUDA 与 Triton 实现：工作映射、向量化与融合](wiki/implementation/gated-activation-cuda-triton-kernels.md)

审核与复核（2026-10-23）：四页完整阅读，现有正文能接通统计定义、线程分工、数值转换与接口边界，均保留。核对 RMSNorm v1 源文的归一化、不变性与梯度、固定前缀部分统计，以及正文所引任务和耗时条件；正尺度、非零范数与 ε 的限制已充分说明。

固定源码核验：vLLM `568afb3a` 的 IR/native、C 实现选择、CUDA norm 与 batch-invariant Triton，SGLang `2f730e29` 的 JIT fused norm、宽度条件与双残差路径，支持正文对低精度残差和、FP32 统计、乘权重前转换的区分。两库门控激活核对输出映射、向量宽度、裁剪顺序与专家过滤；cudacodes `9a459b10` 归档哈希匹配，核对 softmax 0–5、归约 helper、Makefile、测试和计时/绘图数据，确认 float4 行首对齐、版本5缺陷与不可直接比较的计时边界。

独立教学算术复核 RMS 正尺度/Jacobian、ε 与部分统计反例、half 舍入、线程补齐、softmax 分块重缩放、float4 对齐与错误行映射、激活裁剪反例，均通过。四页本地链接检查通过，差异空白检查通过。复用已有模型调用和归档身份核验；未逐一重核所有模型调用、全部 norm/激活后端或基准图片，未运行上游代码、模型、GPU 或性能实验，raw 未修改。

提交：`docs: record normalization activation and reduction review`，仅本记录。累计85页中，35页修改正文，50页确认已有解释充分。

## 26 · FlashAttention 原理与实现（3 页）

重点：IO 问题、分块重计算、并行分工与 CUDA 实现是否连贯，公式与状态是否定义齐全。

- [x] [FlashAttention：精确分块、IO复杂度与反向重计算](wiki/theory/flash-attention-tiling-and-recomputation.md)
- [x] [FlashAttention-2：累计状态、序列并行与warp分工](wiki/theory/flash-attention-2-work-partitioning.md)
- [x] [FlashAttention-2 CUDA：普通前向、精度与反向归约](wiki/implementation/flash-attention-2-cuda-execution.md)

审核与复核（2026-10-23）：三页完整阅读，已有正文能区分 FA1 的 IO 模型、FA2 的累计状态与并行改进、后续固定 CUDA 的实际精度和梯度归约，均保留。FA1 v2 与 FA2 v1 源包 SHA-256 均与归档一致；回查 IO 范围与下界证明、分块状态、dropout 反向、FA2 原式错误和工作分配、所引性能口径。FA2 PDF 哈希与归档一致，重新渲染第6页确认旧累计取逆与因果条件错误，当前正文的校正成立。

固定 `73c992c8` 重点核对 softmax 的重缩放与自然 LSE、无效行 sentinel、d64 前后向分派、反向低精度 P/dS、dQ 原子工作区与 deterministic split 合并、GQA 展开及跨头求和；Triton 保存快照回查两条梯度扫描、log2 统计、K 预缩放和 dQ 换底、预处理 D 与反向布局条件。三页已区分论文时期、独立 CUDA commit 和教程快照，不据一条路径扩大其他接口支持。

独立教学算术核对逆序分块 causal 输出、自然/log2 LSE、同一 dropout mask 下的 D 与 softmax 梯度、FA2 取逆反例、dQ/共享内存预算、主例分派和耗时比例，均通过。三页本地链接及差异空白检查通过；按正文复述状态更新→概率重算→梯度合并无新增断点。复用既有图表编号、其他原件错误和所选接口核验，没有重新渲染全部性能图或重查全部库文件、编译产物及支持路径；无上游执行、GPU、模型或性能实验，raw 未修改。

提交：`docs: record FlashAttention theory and CUDA review`，仅本记录。累计88页中，35页修改正文，53页确认已有解释充分。

## 27 · 算子接入、正确性与评测规范（3 页）

重点：检查文档能否指导判断；区分参考结果、测试覆盖和性能结论，不运行实验。

- [x] [CUDA 算子的编写、编译与 PyTorch 接入](wiki/implementation/cuda-operator-build-and-integration.md)
- [x] [算子正确性与性能测量：参考结果、误差和计时边界](wiki/implementation/kernel-correctness-and-benchmarking.md)
- [x] [模型生成 Kernel 的任务与评测：覆盖率、搜索预算和条件速度](wiki/implementation/llm-generated-kernel-evaluation.md)

审核与复核（2026-10-23）：三页完整阅读，接口示例、验证层次和评测统计的解释已充分，均保留。PyTorch 官方固定快照回查动态库加载、CUDA 注册、FakeTensor 加载顺序与 autograd；教学例的设备 guard、当前 stream、空输入、64位索引与 grid-stride 覆盖相符。完整阅读本地采集器和两个 factory，确认状态恢复、event/墙钟范围、重复均值样本及环境记录与正文一致。

Triton `81a46fa0` 核 `do_bench`/CUDA Graph 的预算、清缓存、同步和汇总；Compute Sanitizer 快照核子工具职责、lineinfo 与先 memcheck 的条件；Softmax worklog 回查原始时间、同步代码与设备名差异。KernelBench v1、FastKernels v1、FlashInfer-Bench v1、KernelBenchX v2 源包哈希匹配，定向回查 fast_p、计时协议、attempted/正确子集分母、MacroEval、匹配比例/TVD、solution/workload 平均及量化阈值；TritonBench v1 和 CudaForge v2 PDF 哈希匹配，回查正文所列条件速度、正确率与成本读数。既有详细图表及其他来源核验保留，不将上述定向回查称为全面复验。

已读 CPU 教学检查9项通过，覆盖样本统计、状态重复约束、语法/CLI、无CUDA拒绝与结果保护、字节预算和重叠/端到端反例；输出中固定的2026-09-22为脚本原有字段，本次执行日期为2026-10-23。另独立复算覆盖分母、输入/任务归约差异、softmax速度与Amdahl、grid-stride索引。三页本地链接及差异空白检查通过；按正文可分清注册正确、数值通过、设备诊断与达速各自证明什么。未编译示例、执行上游/harness、GPU或性能实验，未重新核所有库分支、FlashInfer计时实现或完整任务集，raw 未修改。

提交：`docs: record operator integration and evaluation review`，仅本记录。累计91页中，35页修改正文，56页确认已有解释充分。

## 28 · 性能分析与配置选择（2 页）

重点：瓶颈假设、测量证据与调参选择的关系，清除重复流程或无依据建议。

- [x] [GPU 算子性能分析：从时间线到瓶颈假设](wiki/implementation/gpu-kernel-performance-analysis.md)
- [x] [Kernel 配置选择与自动调优：资源、工作划分和测量](wiki/implementation/kernel-configuration-and-autotuning.md)

审核与复核（2026-10-23）：两页完整阅读，已有正文将时间线、计数器、资源估算和独立计时分开，并能说明配置为何可能改变收益，均保留。Nsight Compute CLI 固定快照回查 NVTX push/pop 过滤、匹配 launch 数、replay/cache/clock 条件；Nsight Systems 快照回查 CUDA/NVTX 采集与报告名。CudaForge v2 回查短状态、正确候选保留、快慢候选选择与相关指标筛选，正文已保留算法2与文字协议的样本粒度差异。

Triton `81a46fa0` 定向核 autotuner 的 key/dtype、计时选择、失败处理和自定义 hook 覆盖关系，以及 persistent descriptor、epilogue subtile 与 Hopper 组合限制；Group GEMM 保存快照核元数据表、group_size key、固定步长任务定位和两种 NUM_SM 条件。CUTLASS grouped scheduler 快照核 device/host 两种定位、任务分配和 K 排序例，原文216/256笔误已被正文正确区分。未把源码循环或相关指标当成实际编译资源、瓶颈或达速证据。

复用第25–27批的 norm/量化接口、采集器完整阅读与9项CPU检查。另独立复算 shared/寄存器驻留上界、尾块面积、persistent唯一覆盖、三角任务枚举、grouped K负载平衡和split-K后处理反例，均通过。两页本地链接及差异空白检查通过；沿观测→候选解释→配置取舍→测量边界重读无新增断点。保留此前 Nsight Profiling Guide、Efficient GEMM、CUDA Tile/shared 等存量核验，本轮未重新核全部工具指标、编译器lowering、库调度实现或执行设备诊断；无GPU、模型、性能实验，raw未修改。

提交：`docs: complete review through batch 28`，仅本记录。累计93页中，35页修改正文，58页确认已有解释充分；01–28批全部完成，第29批及以后保留未审核。 最终核对01–28共93项勾选、后续批次无勾选；本轮25–28批12页共99处本地链接及所含标题锚点全部通过。

## 29 · 量化与校准基础（3 页）

重点：量化解决的问题、训练和校准的职责；公式、例子及方法专属内容的归属。

- [x] [均匀量化与分组](wiki/fundamentals/quantization/uniform-quantization-and-groups.md)
- [x] [PTQ、QAT 与代理梯度](wiki/fundamentals/quantization/post-training-and-quantization-aware-training.md)
- [x] [校准数据与量化范围选择](wiki/theory/calibration-and-range-selection.md)

审核与复核（2026-10-23）：三页完整阅读。量化网格、粒度、代理梯度与校准数据职责的解释已接通；均匀量化和校准页保留。PTQ/QAT页补齐 AdaRound 对照的逐层对称 W4、FP32 激活、top-1 与五次均值条件及来源登记，重读后能区分局部优化观察与普遍结论。

本轮回查量化白皮书 v1 的仿射网格、模拟量化、STE/步长/零点代理、范围选择和 BN 假设，以及表1–2/9的位宽、归约和代表数字；AdaRound v2 §5及表5核对实验配置与66.63/68.60。两份PDF及源包哈希与登记一致，白皮书源包在临时目录解读，raw未修改。公式核对包括零点对齐端点、分组元数据、尺度计算图、二阶加权拟合和分布混合算例。方法专属扩展保留已标注的来源和条件，本批未逐一重核所有方法论文、代码与性能图；第30–42批继续检查对应核心方法。

三页85项本地链接及静态锚点检查通过；改动未新增链接或改变标题。正文复核区分校准、训练、选择和独立测试，未发现其余需要修正的理解断点。未运行上游、模型、GPU或性能实验。

提交：`docs: clarify quantization baseline conditions in batch 29`。累计96页中，36页修改正文，60页确认已有解释充分。

## 30 · 二阶误差与重构（2 页）

重点：精确关系、代理目标与近似假设是否区分；检查长页的必要前置和重复展开。

- [x] [层输出重构与二阶误差补偿](wiki/theory/layer-reconstruction-second-order-compensation.md)
- [x] [曲率加权量化误差：Fisher、双侧度量与量化集合](wiki/theory/curvature-weighted-quantization-error.md)

审核与复核（2026-10-23）：两页完整阅读，精确线性重构、条件补偿、任务曲率代理与量化约束的解释已充分。曲率加权页保留。重构页修正 RMSE 表3列错位：Qwen3.5-9B W3A16 的 Sample/Channel/Token 为73.17/72.79/72.47，表1与默认Channel一致；撤回原来的论文矛盾判断，同步READING和LOG。改后保留默认选择不保证逐配置最优的有效边界。

原件回查：GPTQ v2最终稿的式1–5、阻尼与Cholesky重写；RGSQ v1的Fisher/Kronecker因子顺序、模态融合和白化约束；CASA v1定理3.1的正定、全方向最坏失真量词；RMSE v1的梯度、等组归约、校准协议和表1–5代表结果。两个源包、两份PDF哈希均与登记一致；RMSE PDF第8页目视表3，并核附录表11。正文原有对RGSQ因子顺序的校正成立，不把目标欧氏化当作网格约束也保持不变。

独立算术6项通过，覆盖补偿向量/损失、Cholesky尾块、列向量化、双侧阻尼和激活舍入增量；按正文复述单步到顺序补偿、分组损失与任务代理，未发现其余解释断点。两页及受影响管理记录共4页1223项链接检查通过，差异空白检查通过。其他方法专属扩展及完整实验附表未全面重核，未执行上游、模型、GPU或性能实验，raw未修改。

提交：`docs: correct RMSE table attribution in batch 30`。累计98页中，37页修改正文，61页确认已有解释充分。

## 31 · AWQ、GPTQ 及实现（5 页）

重点：算法选择如何成为校准、导出与消费路径；比较页与方法页不重复维护实现细节。

- [x] [AWQ：激活感知的权重量化](wiki/methods/awq.md)
- [x] [GPTQ：基于二阶补偿的权重量化](wiki/methods/gptq.md)
- [x] [AWQ 的实现核对：从量化脚本到 vLLM 与 SGLang](wiki/implementation/awq-implementation.md)
- [x] [GPTQ 的实现核对：校准、导出协议与服务内核选择](wiki/implementation/gptq-implementation.md)
- [x] [AWQ、GPTQ 与 SmoothQuant：对象、机制与证据比较](wiki/methods/awq-gptq-smoothquant-comparison.md)

审核与复核（2026-10-23）：五页完整阅读，沿统计→搜索/补偿→校准输入推进→保存格式→后端分派复核。AWQ页把表2的“步长变化比例”改为步长发生变化的组占比，明确它与下一行平均步长倍率不同；其余四页已能说明机制、格式与执行边界，保留正文。

原件回查 AWQ v6 的缩放动机、表1–4和INT2组合表9，PDF哈希匹配；GPTQ v2最终稿复用第30批推导核验，补核主表/附录的质量、分组与不同GPU数量下的延迟，12.68/12.86原表差异仍成立。AWQ固定d6e797a4归档哈希匹配，读取缩放/裁剪、量化、校准与entry路径；GPTQ固定2d65066e读取add_batch、fasterquant、Llama子组流程、网格与Quant3Linear保存。确认AWQ修改前缓存输出、GPTQ量化后推进，以及原始3-bit导出不等于通用服务checkpoint。

vLLM 568afb3a与SGLang 2f730e29定向核配置覆盖、Dense格式标准化、普通AWQ反量化/256阈值、GPTQ类型限制与调用参数；所取六个文件的Git blob与固定commit树一致。设备消费、Marlin和TinyChat布局复用第20/22/23批的有效核验，未重新审计全部GPU模板、模型适配、TP/MoE或所有旧性能图。SmoothQuant比较保留已有论文核验，下一批继续检查其主路径；未把跨论文速度拼接成排名。

已读GPTQ CPU教学脚本4项通过；五页51项本地链接与静态锚点检查通过，差异空白检查通过。改后重读表格与因果解释，统计对象明确；未新增链接或改标题。未执行上游、模型、GPU或性能实验，raw未修改。

提交：`docs: clarify AWQ scale-change statistics in batch 31`。累计103页中，38页修改正文，65页确认已有解释充分。

## 32 · 平滑、缩放与 W8A8（4 页）

重点：等价变换解决什么问题，怎样落到表示与算子；比较离线和在线成本。

- [x] [对角缩放与等价变换](wiki/theory/diagonal-scaling-equivalent-transform.md)
- [x] [SmoothQuant：迁移激活量化难度的 W8A8 方法](wiki/methods/smoothquant.md)
- [x] [SmoothQuant 的实现核对：平滑融合、INT8 接口与离线边界](wiki/implementation/smoothquant-implementation.md)
- [x] [SmoothQuant+：全模型平滑搜索与 W4A16 部署](wiki/methods/smoothquant-plus.md)

审核与复核（2026-10-23）：四页完整阅读，正文已区分等价变换、有限精度误差、平滑统计、量化网格和服务接口，均保留。复用第29批白皮书的BN/CLE条件；SmoothQuant v7源包、SmoothQuant+ v1 PDF与登记哈希匹配，回查缩放式、消费者融合、O1–O3粒度、校准与代表质量/延迟条件。SmoothQuant+表3/4及图7回查确认评测输入参与配方选择、较低代理loss不保证更高pass@1、均值/中位和单卡/双卡比较的既有解释。

固定SmoothQuant `c61476d7` 的平滑、两阶段校准、OPT导出与attention路径，以及torch-int `65266db1` 的线性层和LayerNormQ入口，与正文相符；缺失文件按固定commit取到临时目录。Q缩放、INT8 KV、FP32 QK及概率再量化的条件明确，不能外推到任意模型。服务后端W8A8部分复用第23批证据，未重核全部CUDA实现、GLM裁剪分支或未入库的SmoothQuant+作者集成。

已读CPU教学脚本4项通过，四页45项本地链接与静态锚点检查通过。沿共享消费者→离线融合→整数网格→后端消费复核无新增解释断点；无上游、模型、GPU或性能实验，raw未修改。

提交：`docs: record smoothing and W8A8 review in batch 32`，仅本记录。累计107页中，38页修改正文，69页确认已有解释充分。

## 33 · 早期混合精度与系统协同（6 页）

重点：高精度分支、通道重排、量化设置和服务路径是否围绕共同目标解释。

- [x] [LLM.int8()：向量级量化与混合精度分解](wiki/methods/llm-int8.md)
- [x] [ZeroQuant：逐组权重、逐 token 激活与逐层蒸馏](wiki/methods/zeroquant.md)
- [x] [Atom：离群通道重排、分组整数 GEMM 与服务成本](wiki/methods/atom.md)
- [x] [Atom 的混合整数 GEMM 与分页 KV 读取](wiki/implementation/atom-mixed-gemm-and-paged-kv.md)
- [x] [QServe：W4A8KV4 量化与系统协同](wiki/methods/qserve.md)
- [x] [QServe/QoQ 的实现核对：两级编码、离线重排与 SGLang W4A8](wiki/implementation/qserve-implementation.md)

审核与复核（2026-10-23）：六页完整阅读。LLM.int8()速度表的维度改为原表的模型维度，说明前馈输出隐藏维度是其4倍；ZeroQuant删去LKD消除全部三项开销的说法，明确当前块的教师副本、梯度与优化器状态仍在。其余四页已区分模拟、真实编码、内核与服务基准，保留。

LLM.int8() v2、ZeroQuant v1、QServe v3源包及Atom v3 PDF哈希与登记一致。回查向量尺度/离群集合、代表质量与速度表、LKD共同输入/局部状态、成本冲突、QServe保护范围/RoPE约束，以及Atom逐组恢复、消融和不含排队的服务口径。OmniServe `02b2925a`归档哈希匹配，核converter输入、两级编码、119断言和负缩放零点；Atom `7e3618b1`固定归档回查FP16尺度乘积/FP32累加、输出abs范围/低位截取及共享缓存基准。SGLang QoQ设备流水和静态边界复用第23批证据，未重复全部内核核验。

已读QoQ CPU教学脚本5项通过，六页52项本地链接与静态锚点检查通过。改后重读两处上下文，区分矩阵宽度与保留的训练成本；其他历史图表和vendor路径未全部重核，无上游、模型、GPU或性能实验，raw未修改。

提交：`docs: correct dimension and distillation scope in batch 33`。累计113页中，40页修改正文，73页确认已有解释充分。

## 34 · 可学习变换与比较（4 页）

重点：共同问题、变量、训练目标和部署限制是否可比，综合页有无追加摘录。

- [x] [OmniQuant：可学习裁剪与等价变换的块级校准](wiki/methods/omniquant.md)
- [x] [AffineQuant：可学习仿射变换与渐进掩码](wiki/methods/affinequant.md)
- [x] [FlatQuant：结构化可学习变换与低比特执行](wiki/methods/flatquant.md)
- [x] [OmniQuant、AffineQuant 与 FlatQuant：可学习变换路线比较](wiki/research/omniquant-affinequant-flatquant-comparison.md)

审核与复核（2026-10-23）：四页完整阅读，已充分解释学习变量、块参考路径、变换方向、数值条件与部署成本，均保留。三份固定论文源包及AffineQuant/FlatQuant仓库归档哈希与登记匹配；OmniQuant按固定 `feffe8ea` 取得临时源码。回查LWC码值/反量化与STE、两种前缀及aug_loss、gradual mask/head范围/Norm在线矩阵、FlatQuant同教师输入与损失归一化、Cayley因子/无约束对角、RoPE后KV变换和V输出侧裁剪顺序。

代表证据回查AffineQuant的QA与分组反例、FlatQuant的组件/裁剪顺序表；其余历史性能与扩展模型证据保留原版本和已有边界，未重建全部图表或审计全部部署kernel。比较页的统一矩阵方向与三个目标和所读源码相符，不将方法族包含关系当作质量排名。

OmniQuant教学脚本在临时副本执行通过，另独立核对矩阵方向、行展开Kronecker、双参考MSE与裁剪数值例4项，均通过。四页55项本地链接及静态锚点检查通过；沿变量→前向→损失→固化→运行代价重读无新增断点，无上游、模型、GPU或性能实验，raw未修改。

提交：`docs: record learnable transform review in batch 34`，仅本记录。累计117页中，40页修改正文，77页确认已有解释充分。

## 35 · 旋转的数学基础与固定路线（3 页）

重点：变换的作用、等价条件、量化误差及在线成本之间的联系。

- [x] [可逆变换、数值条件与 Kronecker 乘积](wiki/fundamentals/mathematics/invertible-transforms-and-kronecker-products.md)
- [x] [正交旋转与量化：等价条件、离群值和在线代价](wiki/theory/orthogonal-rotation-and-hadamard-quantization.md)
- [x] [QuaRot：固定旋转、全图等价与四位推理](wiki/methods/quarot.md)

审核与复核（2026-10-23）：三页完整阅读，基础证明、图等价条件、量化误差与执行位置已充分，均保留。QuaRot v2及Cayley基础论文v1源包哈希匹配；回查残差/FFN/V与跨头/QK四处旋转、阶段二粒度与代表精度/单块性能表，以及Cayley精确解和定点式。QuaRot `5008669b`归档哈希匹配，定向核Python旋转、Linear4bit和KV初始化/追加/实数偏移，未重审CUDA实现。

三份已读教学脚本在临时副本执行通过，涵盖逆矩阵链式法则、Kronecker方向/条件数/满秩反例、GQA输出恢复、RMS残差/门控/最终head、Cayley近似与峰值反例。基础页的低秩加权和统计恒等式按正文推导复核；第34批变换代码、此前QuIP/SAW/NOVA等已核证据复用，方法专属细节不在本批逐篇重核；第36/39批继续对应方法。

三页60项本地链接及静态锚点检查通过，按可逆→稳定→表达限制→图位置→实际量化重读无新增解释断点。未运行上游、模型、GPU或性能实验，raw未修改。

提交：`docs: record rotation foundations and QuaRot review`，仅本记录。累计120页中，40页修改正文，80页确认已有解释充分。

## 36 · 学习旋转与混合子空间（6 页）

重点：训练目标、变换位置、子空间划分和真实执行边界是否明确。

- [x] [SpinQuant：用最终模型损失学习正交旋转](wiki/methods/spinquant.md)
- [x] [OSTQuant：正交与缩放联合学习、QSUR 与 KL-Top](wiki/methods/ostquant.md)
- [x] [ConQuR：顶点对齐、Procrustes 更新与逐批旋转校准](wiki/methods/conqur.md)
- [x] [ResQ：高精度子空间、组内旋转与混合精度执行](wiki/methods/resq.md)
- [x] [ResQ 实现：未中心化基底、权重融合与浮点模拟量化](wiki/implementation/resq-basis-and-fake-quantization.md)
- [x] [激活引导补偿与正交残差：从误差分解到 L2-SmoothRot](wiki/methods/activation-guided-compensation.md)

审核与复核（2026-10-23）：六页完整阅读，学习目标、旋转位置、统计量与执行边界已充分，均保留。五篇固定版本论文的PDF或源包与登记哈希匹配。回查SpinQuant的训练变量、W16A4后GPTQ流程与Cayley符号，ConQuR的顶点目标、Procrustes方向及逐批校准；OSTQuant的QSUR轴端点问题、KL-Top定义歧义，ResQ的未平方范数问题和能量代理条件均已由正文明确处理。AGC的精确两项分解、含交叉项的上界、符号候选数量作用及筛选成本与原文一致。

代码定向核验SpinQuant `8f47aa3f`的负梯度、五次定点与随机QR，ResQ `cb87`固定归档的未中心化二阶矩、共享归一化、eigh阻尼和示例位宽；没有把浮点模拟当作真实低位部署。OSTQuant已读CPU教学脚本6项通过，复用第35批Cayley与矩阵基础核验。六页39项链接与静态锚点检查通过。按用途、校准过程与代价复述无新增断点；其余历史图表、全部模型路径与kernel未重核，无模型/GPU/性能实验，raw未修改。

提交：`docs: record learned rotation and subspace review`，仅本记录。累计126页中，40页修改正文，86页确认已有解释充分。

## 37 · 裁剪、步长与量化训练（6 页）

重点：目标怎样影响离散表示，代理梯度、初始化和适用范围是否解释充分。

- [x] [PACT：任务驱动的激活裁剪与代理梯度](wiki/methods/pact.md)
- [x] [LSQ：任务驱动的步长学习与梯度缩放](wiki/methods/lsq.md)
- [x] [LSQ+：可学习偏移、初始化与有符号激活](wiki/methods/lsq-plus.md)
- [x] [LQ-Nets：二进制基码值、交替拟合与任务训练](wiki/methods/lq-nets.md)
- [x] [LC-QAT：仿射整数网格的向量量化训练](wiki/methods/lc-qat.md)
- [x] [LLM-QAT：生成数据蒸馏与权重、激活、KV 联合量化](wiki/methods/llm-qat.md)

审核与复核（2026-10-23）：六页完整阅读，任务训练、量化器局部拟合、初始化与硬前向的区别已充分，均保留。六份固定版本PDF或TeX源包哈希与登记匹配；回查PACT上界代理与正则、LSQ舍入残差/梯度缩放及消融、LSQ+偏移代理与初始化定义差异、LQ-Nets算法1的QEM/BP分工和训练耗时。LC-QAT的仿射重排、DGE中点发散与预处理坐标缺口，以及LLM-QAT的生成器/教师、MinMax粒度和软概率监督均与原文核对。

代表质量表回查LSQ缩放、LSQ+初始化统计、LQ-Nets迭代、LC-QAT数据预算与推理、LLM-QAT量化器/蒸馏消融；保留原有版本差异和不可外推条件。沿参数、前向、反向与导出复述无新增断点，六页39项链接与静态锚点检查通过。未重新重建全部曲线或核作者实现，无训练/GPU/性能实验，raw未修改。

提交：`docs: record clipping and quantization training review`，仅本记录。累计132页中，40页修改正文，92页确认已有解释充分。

## 38 · 舍入、块重构与恢复（6 页）

重点：各方法优化的对象和粒度，校准、微调与质量恢复证据的衔接。

- [x] [AdaRound：面向任务损失的自适应舍入](wiki/methods/adaround.md)
- [x] [BRECQ：块级重构与二阶误差的粒度选择](wiki/methods/brecq.md)
- [x] [FlexRound：逐元素除法选码与共同网格学习](wiki/methods/flexround.md)
- [x] [SignRound：舍入偏移、裁剪与符号梯度搜索](wiki/methods/signround.md)
- [x] [Norm Tweaking：量化后仅调整归一化参数](wiki/methods/norm-tweaking.md)
- [x] [PRQuant：连续尾块与静态权重残差补偿](wiki/methods/prquant.md)

审核与复核（2026-10-23）：六页完整阅读。AdaRound补齐表3–5的编号、对称逐层W4/FP32激活、固定网格及5次运行统计条件；BRECQ拆清整套方案与粒度消融的归因，QAT对照保留跨论文协议/硬件条件，并说明零真实图像仍有合成校准成本。其余四页的目标、变量、输入路径与部署边界已充分，保留。

复用第29批AdaRound固定版本材料，重核表3–5及实验设置；其余五篇PDF或源包哈希与登记匹配。回查BRECQ的粒度/主表/QAT对照，FlexRound除法代理及组件消融，SignRound算法1同输入和best候选、联合裁剪反例，Norm Tweaking量化前缀与矩匹配式，PRQuant的变换、残差和代表误差/质量表。没有把离线优化耗时、硬件设计性质或跨协议差值当作部署实测。

改后重读两页上下文，条件与结论相符；六页36项链接与静态锚点检查通过。未逐项重核全部历史附表或作者代码，无模型/GPU/性能实验，raw未修改。Git旧对象读取受iCloud占位影响，已按索引SHA-1核对原内容并恢复同一对象，未改历史。

提交：`docs: qualify rounding ablations and BRECQ comparisons`。累计138页中，42页修改正文，96页确认已有解释充分。

## 39 · 低秩适配与误差补偿（4 页）

重点：任务适配、初始化和量化补偿的作用区别；变量、预算与部署产物是否清楚。

- [x] [LoRA：低秩任务适配、训练目标与参数预算](wiki/methods/lora.md)
- [x] [LoftQ：量化主体与低秩适配器的交替初始化](wiki/methods/loftq.md)
- [x] [QERA：激活二阶矩加权的低秩量化误差修正](wiki/methods/qera.md)
- [x] [LRQ：低秩对数缩放、块重构与参数预算](wiki/methods/lrq.md)

审核与复核（2026-10-23）：四页完整阅读，低秩分别作用于任务增量、权重残差、输出误差补偿与对数选码参数的区别已充分，均保留。四份固定版本PDF或TeX源包哈希匹配；回查LoRA初始化、缩放、合并及参数配置差异，LoftQ算法1的主体更新/残差替换与非精确量化子步，QERA固定主体的未中心化二阶矩与逆平方根，LRQ因子、广播项、离线丢弃和参数/耗时表。代表质量对照保留QERA exact整网PPL不总优于approx的反例。

已读LoftQ与QERA CPU教学脚本共14项通过，涵盖SVD子步、非单调反例、初始化梯度、加权最优尾和、非零均值、奇异统计及预算。四页40项链接与静态锚点检查通过；沿输入、优化变量与推理保存复述无新增断点。未重核全部附表或作者实现，无模型/GPU/性能实验，raw未修改。

提交：`docs: record low-rank adaptation and reconstruction review`，仅本记录。累计142页中，42页修改正文，100页确认已有解释充分。

## 40 · 联合训练与量化搜索（5 页）

重点：离散选码、连续参数和搜索约束的关系；源码事实与论文目标是否混用。

- [x] [EfficientQAT：逐块全参数训练与整网尺度微调](wiki/methods/efficientqat.md)
- [x] [PV-Tuning：连续参数与离散选码的联合微调](wiki/methods/pv-tuning.md)
- [x] [AQLM 的 PV 微调：梯度、选码目标与权重写回](wiki/implementation/aqlm-pv-training-and-code-updates.md)
- [x] [QUASAR：训练中的损失感知重构](wiki/methods/quasar.md)
- [x] [QuantForge 与 HiRes：实验约束的搜索与 MXFP4 分阶段重构](wiki/methods/quantforge.md)

审核与复核（2026-10-23）：五页完整阅读。现有正文已接通逐块训练与整网尺度训练、PV连续参数与离散码更新、QUASAR的候选重构、HiRes按当前模型重新测量再校正的流程；核心结论与固定原件相符，保留正文。

核验 EfficientQAT v3 的 Block-AP/E2E-QP、表4组件对照，以及固定 `39175493` 的 STE/普通裁剪边界；PV v2 的 P/V目标、近似步骤与固定 AQLM `e79a896e` 的梯度传播、绝对权重目标、选码和写回。代码确认 trust ratio 以新中心旧码恢复值为基线，并保留首个越过阈值的组，正文已说明它不是严格变化上限。QUASAR v1 核候选固定码加权拟合、重编码、理论前提与代表质量/单步耗时；QuantForge v1 核双侧坐标、局部A4目标、注意力后重采MLP统计、同输入BF16目标及代表辅助存储/模拟耗时。论文PDF/源包及两份代码包的SHA-256均与登记一致；复用第29–30批公共推导核验。

复核训练目标、前向实际精度、预算与结果归因均可由正文接通。5页38处链接检查通过；未重核所有历史实验表、训练分支、FSDP归约、搜索日志或设备内核，未运行模型/GPU或作者训练。本文中的源码事实仍以固定版本为限。

提交：`docs: record joint quantization training and search review`，仅本记录。累计147页中，42页修改正文，105页确认已有解释充分。

## 41 · 混合精度预算与敏感性（6 页）

重点：选择变量、代价、目标和求解条件是否完整，代理指标是否被误当作最终质量。

- [x] [混合精度分配：选择变量、预算与部署口径](wiki/theory/mixed-precision-allocation.md)
- [x] [HAWQ-V2：平均曲率、扰动能量与混合精度搜索](wiki/methods/hawq-v2.md)
- [x] [CMPQ：按输入通道分配精度与双类离群保护](wiki/methods/cmpq.md)
- [x] [CASA：方向敏感的位宽分配与跨层交换](wiki/methods/casa.md)
- [x] [CoopQ：联合量化的边际贡献、交互代理与预算求解](wiki/methods/coopq.md)
- [x] [LLM-MQ：候选梯度评分、稀疏保护与混合位宽 GEMV](wiki/methods/llm-mq.md)

审核与复核（2026-10-23）：六页完整阅读，保留已有正文。公共页已分开选择变量、参数/完整预算、排序限制和执行成本；五篇方法页均能接通统计、候选评分、预算求解与结果的适用条件，不需为统一形式重写。

回查 HAWQ-V2 v1 的等系数扰动假设、平均trace评分、有序搜索与代表估计成本；CMPQ v4 算法1严格分位比较、两类保护及代表存储/部署表；CoopQ v2 的NLL边际符号、协方差形状、对角项、二元目标与预算，以及代表PPL表。当前Wiki对原件记号问题的澄清成立，不等同作者代码审计。LLM-MQ固定5页PDF核一阶绝对内积、2/3/4位背包、未计稀疏值的名义位宽及表1/速度条件。上述三份PDF与HAWQ源包SHA-256匹配登记；复用第30批CASA固定PDF，补核对角统计、只用cross项筛选、实际一次升降交换、校准损失接受与反例表。

复核公共页的通道计数、Shapley二次代数、全低基线预算和各方法解释链；LoftQ/DBW/StagQ等已核内容沿用前批证据，不逐篇重审全部扩展方法。6页44处链接检查通过。未运行模型、Hessian估计、整数求解或GPU实验；未核作者代码、全部历史图表与性能复现。第42批继续核LUQ及相关代理基础。

提交：`docs: record mixed-precision allocation review`，仅本记录。累计153页中，42页修改正文，111页确认已有解释充分。

## 42 · 校准代理与误差诊断（6 页）

重点：指标为什么有用、不能说明什么；推导、诊断建议和证据是否对得上。

- [x] [熵、条件熵与依赖：量化代理指标的解释边界](wiki/fundamentals/mathematics/entropy-and-dependence.md)
- [x] [积分梯度与量化敏感性：基线、路径和归因边界](wiki/theory/integrated-gradients-and-quantization-sensitivity.md)
- [x] [QIG：以量化误差积分梯度指导 token 加权校准](wiki/methods/qig.md)
- [x] [LUQ：以层激活熵选择超低比特量化层](wiki/methods/luq.md)
- [x] [Quantization Price：用输出分布代价选择 PTQ 配置](wiki/methods/quantization-price-prediction.md)
- [x] [量化误差诊断与验证](wiki/implementation/quantization-error-diagnosis.md)

审核与复核（2026-10-23）：六页完整阅读。修正QIG方法页及积分梯度基础页：固定W/A代码将输出差异乘以1000，实际求导标量和原始归因须保留该因子；归一化在精确算术及分母下限不生效时可抵消它，但不能据此忽略完整性残差的单位或有限精度影响。改后重读定义、后处理与梯度截断段落，四篇其余正文已有充分解释，保留。

MIT讲义与IG原论文PDF、QIG v1/LUQ v3/Quantization Price v1源包SHA-256均与登记一致。核熵/条件熵/互信息定义、IG基线与端点差；QIG核WO零基线、W/A量化基线、token权重、量化粒度及代表主表；LUQ核完整token向量聚类、固定排序、K选择、代表质量和替换GGUF格式后的CPU报告；Price核forward-KL零一阶项、曲率/输入因子分离、白化定理、实际梯度平方trace与MSE评分及代表质量/选择耗时。

QIG本地两个缩放源码为占位文件，整包下载返回404，改从固定 `06fa8813` 的原始文件URL成功取得两份单文件；核32个采样点、全1反传、1000因子、WO裁剪/W/A未裁剪、WO双计数门控。可读本地 `WALinear` 继续确认 `no_grad` 与浮点线性计算。诊断页复用前批白皮书、整数推理及Kitty/NOVA固定路径的核验，并补核白皮书EfficientDet表值；未重新审计所有历史代码、图表及扩展方法。

临时副本运行现有教学脚本10项通过，另验证共同正因子改变原始IG而不改变正常归一化权重的数值例。6页54处链接检查通过；第29–42批全部66页合并检查678处本地链接及所含静态标题锚点通过，无错误/警告。确认01–42批159项均勾选、43–54批54项未勾选，差异空白检查通过。没有运行模型/GPU、作者校准/搜索或性能实验，教学计算不替代这些验证。

提交：`docs: correct QIG attribution scale and complete batch 42 review`，两篇正文与本记录。累计159页中，44页修改正文，115页确认已有解释充分。本次第29–42批66页中，9页有正文修正，57页保留；已完成用户要求的全部范围，未推送。

## 43 · 模型结构与生成基础（4 页）

重点：先解释模型组件与生成任务，再说明量化对象；长基础页的主线和前置是否清楚。

- [x] [Transformer 与自回归推理：从 token 到 KV cache](wiki/fundamentals/model/transformer-autoregressive-inference.md)
- [x] [transformers Qwen3：Q/K 归一化、动态缓存与专家路由](wiki/implementation/transformers-qwen3-cache-and-moe-execution.md)
- [x] [推理模型后训练：GRPO、模式控制与蒸馏](wiki/fundamentals/model/reasoning-post-training-and-distillation.md)
- [x] [推测解码：候选、目标验证与每轮成本](wiki/fundamentals/model/speculative-decoding-proposals-verification-and-cost.md)

改善与复核（2026-10-24）：4页全文审核并经独立表达复核。自回归页先接通前向→QKV→prefill/decode→KV缓存→量化对象，再展开配置、共享KV、训练与历史架构；独有公式与条件保留。后训练页将R1参数/数据流程移到GRPO之前，解释SFT/RL；Qwen3实现只同步入链，推测解码页保留。

定向核Attention v7、Llama 3 v3、Qwen3 v1、DeepSeek-V3 v2、R1 v2，以及GQA/MQA和所选形式化算法、固定transformers与讲义。核模型配置、KV容量、MTP、GRPO、阶段参数/数据关系、候选验证与成本口径；未重审所有历史实验、完整trainer或采样器实现。自回归12个子标题改号，页内节号及Qwen3、DeepSeek-V3 FP8两处入链已同步。

## 44 · 视觉语言输入与模型执行（3 页）

重点：图像、token、位置和缓存怎样进入模型，基础页与具体模型实现如何分工。

- [x] [视觉语言模型中的 token 与量化对象](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md)
- [x] [Qwen-VL 的视觉输入准备与微调样本](wiki/implementation/qwen-vl-input-preparation-and-finetuning.md)
- [x] [Qwen2.5-VL：视觉输入、三轴位置与生成缓存](wiki/implementation/qwen25-vl-visual-input-and-position-execution.md)

改善与复核（2026-10-24）：3页全文审核并经独立表达复核。VLM基础页将模糊的“上述两篇论文”明确为MBQ与VLMQ；两个输入实现页的媒体准备→占位/位置→特征注入→缓存主线已充分，保留正文。

定向核Qwen2.5-VL v1、Qwen3-VL v2及固定代码的patch/merger、DeepStack、MRoPE、采样与标签、样本累计边界、window重排/scatter和时间间隔整数转换。模型版本、外部processor与发布checkpoint边界继续分开；未执行媒体处理、训练或生成，也未重核全部后端和关联方法实验。

## 45 · 多模态量化目标与比较（5 页）

重点：模态差异怎样进入优化目标；比较页是否真正解释共同点和不同条件。

- [x] [MBQ：模态平衡的视觉语言模型量化](wiki/methods/mbq.md)
- [x] [VLMQ：token 重要性加权的二阶量化](wiki/methods/vlmq.md)
- [x] [Q-VLM：熵驱动的联合校准与视觉编码器优化](wiki/methods/q-vlm.md)
- [x] [MBQ 与 VLMQ：重要性怎样进入量化目标](wiki/research/mbq-vlmq-comparison.md)
- [x] [多模态对齐诊断：共同方向、主角谱与任务相关性](wiki/theory/multimodal-alignment-diagnostics.md)

改善与复核（2026-10-24）：5页全文审核并经独立表达复核。VLMQ补回附录E.2中LLaVA-OneVision-7B无分组INT3改用梯度L2范数的例外，比较表同步；VLMQ和Q-VLM把总流程移到局部推导之前。MBQ、对齐诊断及其余比较内容保留，未为整齐改写已有充分解释。

定向核MBQ v2/固定代码的CE梯度、模态归约与20候选，VLMQ v2的局部反向、G²和非对称补偿，Q-VLM v3及所选代码的熵/搜索差异，以及Alignment Illusion v1的干预、主角谱和关键结果。未将加权代理当全局最优保证；VLMQ零梯度启动和作者实现、Q-VLM符号/调度差异仍未解决。比较页延伸方法仅按必要关系核查，不声称全部重做科学审计。

## 46 · 多模态平滑与补偿（5 页）

重点：共享权重、模态分支、变换和补偿的整体关系，区分内部机制与任务作用。

- [x] [MASQuant：分模态平滑与共享权重补偿](wiki/methods/masquant.md)
- [x] [MQuant：模态静态量化、等价重排与旋转幅度抑制](wiki/methods/mquant.md)
- [x] [SplitQ：模态离群通道拆分与权重激活双补偿](wiki/methods/splitq.md)
- [x] [RGSQ：模态曲率、加权重构与稀疏旋转的边界](wiki/methods/rgsq.md)
- [x] [VEQ：模态与专家亲和性加权的 MoE 量化](wiki/methods/veq.md)

改善与复核（2026-10-24）：5页全文审核并经独立表达复核。MASQuant将完整流程提前，SQNR分析移到方法之后，让分模态尺度与共享权重补偿连续展开；MQuant把耗时换算的“吞吐”限定为同一工作量的速度比。SplitQ、RGSQ、VEQ保留。

回查各页固定版本中的MAS/CMC、MSQ/AIFS、MOCD/CWS/MAC、模态双侧度量与专家加权，并核代表结果和必要固定代码。保留白化后的可行集合、vec/Kronecker顺序、激活误差和共享变量条件，以及原文表/文差异；没有把浮点模拟或数学等价当作已验证的低位内核收益。

## 47 · 多模态适配与缓存压缩（6 页）

重点：训练、浮点恢复、缓存保护和脉冲编码分别解决什么问题，避免统称推理加速。

- [x] [QSLAW：多模态适配中的分组尺度学习与数据 warmup](wiki/methods/qslaw.md)
- [x] [QSLAW 的尺度参数、混合数据与浮点恢复路径](wiki/implementation/qslaw-scale-learning-and-float-export.md)
- [x] [AKVQ-VL：按文本与枢纽 token 保护多模态 KV](wiki/methods/akvq-vl.md)
- [x] [CalibQuant：视觉 KV 的逐通道一位量化与分数校准](wiki/methods/calibquant.md)
- [x] [VidKV：视频 KV 的混合位宽、FFT 与三值保护](wiki/methods/vidkv.md)
- [x] [SpikeMLLM：模态时间步分配与量化值的脉冲编码](wiki/methods/spikemllm.md)

改善与复核（2026-10-24）：6页全文审核并经独立表达复核。QSLAW实现页先讲网格初始化、尺度训练、保存和浮点Linear/LoRA消费的关系；CalibQuant将容易误读的“模态质量”改为视觉token的attention权重之和。其余4页保留。

定向核QSLAW论文/固定代码的尺度位置、混合数据索引与恢复，AKVQ-VL的保护集合/位宽，CalibQuant的逐通道编码与logits校准，VidKV的FFT/三值恢复与更新，SpikeMLLM的符号/幅度编码及预算。原文/代码差异、FFT编码和缓存接口缺口继续保留；没有推定完整物理格式、真实训练或设备执行已经验证。

## 48 · 视觉 token 剪枝与运行接入（5 页）

重点：选择依据、层次、位置和缓存怎样共同变化；压缩比例与实际加速是否分开。

- [x] [SAPrune：按层深选择时机与双路径视觉 token 剪枝](wiki/methods/saprune.md)
- [x] [CoRePrune：深度与删除集合条件下的视觉 token 可删除性](wiki/methods/coreprune.md)
- [x] [QAPruner：量化敏感度与视觉 token 选择的耦合](wiki/methods/qapruner.md)
- [x] [LayerPos：剪枝后的位置重编号与逐层取舍](wiki/methods/layerpos.md)
- [x] [视觉token剪枝的运行接入：共同子序列、位置与缓存](wiki/implementation/visual-token-pruning-runtime-integration.md)

改善与复核（2026-10-24）：5页全文审核并经独立表达复核。CoRePrune把深度诊断移到两阶段算法之后，接通局部删除失真→条件恢复→视觉筛选→语言侧恢复；CoRePrune与LayerPos明确attention权重总量。DART修正各4个image/text pivots是可配置的默认值；SAPrune、QAPruner保留。

定向核选层/双路径、删除恒等式与条件边际、量化敏感度评分、位置策略及固定DART选择/压缩代码。DART的共同keep-list、位置续接与草稿输入同步均有依据；默认配置不能扩大成硬上限。CoRePrune章节移位无受影响的外部子标题入链。未运行剪枝模型或机器人，代码支持条件与论文代理边界保留。

## 49 · 视觉压缩的不同对象（4 页）

重点：区分 token、注意力路径、层和表示码率，核对任务收益与实现条件。

- [x] [CoVisco：原生摘要token、分段通信与两层视觉选择](wiki/methods/covisco.md)
- [x] [MWOP：按模态剪注意力路径与FFN执行宽度](wiki/methods/mwop.md)
- [x] [RDTok：不依赖问题的视觉特征码率分配](wiki/methods/rdtok.md)
- [x] [医学LLaVA压缩：输出相似度删层、恢复微调与AWQ](wiki/methods/medical-llava-prune-sft-quantize.md)

改善与复核（2026-10-24）：4页全文审核并经独立表达复核。CoVisco说明摘要向量、两次选择及score乘法如何传梯度；MWOP补query集合/归约与FFN中间量，明确56.8%是保留FLOPs，并记具体282,293条恢复混合数据在论文发布时尚未公开。RDTok和医学LLaVA案例保留。

定向核CoVisco v1/固定代码的摘要通信与原patch选择、MWOP v1的路径门控/重归一化和恢复/计时，RDTok v1的率失真候选与动态规划，以及医学LLaVA v3的生成答案相似度删层、恢复、AWQ和judge口径。原数据与实现缺口、规模/速度冲突和任务局限保留；未将局部压缩等同端到端加速或临床验证。

## 50 · 音视频与语音生成（4 页）

重点：媒体准备、模型状态、流式生成与质量评测的关系，清除多页重复执行描述。

- [x] [多模态感知与流式语音生成：时间对齐和Thinker-Talker](wiki/fundamentals/model/multimodal-perception-and-streaming-speech-generation.md)
- [x] [Qwen2.5-Omni调用链：媒体准备、返回协议与低显存执行](wiki/implementation/qwen25-omni-multimodal-input-and-audio-output.md)
- [x] [Qwen2.5-Omni模型执行：音画输入、Talker状态与完整波形返回](wiki/implementation/qwen25-omni-model-generation-execution.md)
- [x] [TTS 量化评测：组件敏感性、质量判据与真实执行](wiki/implementation/tts-quantization-evaluation.md)

改善与复核（2026-10-24）：4页全文审核并经独立表达复核。补清语音code、WER、NMOS、NFE、UTMOS等使用处的含义；媒体页拆开显式帧数与FPS采样分支；模型执行页把缺mask的接口例外移到正常prefill/cache接续之后。TTS比较明确同NFE，不将任意求解器步数直接当网络评估次数。

定向核Qwen2.5-Omni v1、官方低显存代码与固定transformers的音画占位/时间、Thinker/Talker状态、整段波形返回，以及TTS论文和所选RTN/GPTQ/激活模拟代码。保留块处理与对外流式返回、Euler/RK4、原生精度、质量等价带和实际执行的区别；未运行模型、外部依赖或性能测试。

## 51 · 动作模型与量化（4 页）

重点：明确动作任务、策略误差、在线输入与执行窗口，避免直接套用文本生成解释。

- [x] [FoldQuantVLA：共享坐标一致性与原生整数动作推理](wiki/methods/foldquantvla.md)
- [x] [PIVOT-Q：学生轨迹上的稀疏动作恢复与行为锚点](wiki/methods/pivot-q.md)
- [x] [OnPTQ：量化策略轨迹、决策风险与未来分支校准](wiki/methods/onptq.md)
- [x] [VLA的CPU动作块执行：供给窗口、指令缓存与W8A8](wiki/implementation/vla-cpu-action-chunk-execution.md)

改善与复核（2026-10-24）：4页全文审核并经独立表达复核。FoldQuantVLA补节点变换、方向分布和P2/P3标签；PIVOT-Q定义首动作向量、维数、未来检查与零起始排名；OnPTQ补清2TV与半跨度相乘的证明步骤，并定义状态分布；CPU执行页以实际窗口名称替换悬空C1/C2，解释FiLM/CVAE。

定向核四页固定论文/代码的共享变换、整数GEMM、学生轨迹与锚点、同前缀风险/分支校准、动作窗口和加载/查询量化。OnPTQ原公式正确，修正的是证明文字；风险仍是代理，底层参数更新配置仍缺。没有运行机器人、模型或CPU/GPU算子，数值保真、吞吐与闭环成功率保持分开。

## 52 · 其他应用与分阶段部署（4 页）

重点：生成模型、CPU 图和 prefill/decode 分工的实际目标、条件与收益归因。

- [x] [CentriQ：逐 token 均值旁路与免校准 DiT 量化](wiki/methods/centriq.md)
- [x] [Ideogram 4.0 的 INT8/GGUF PTQ：层保护与生成评测协议](wiki/methods/ideogram-int8-gguf.md)
- [x] [RAMP：输出散度、聚类阈值与 CPU 计算图成本](wiki/methods/ramp.md)
- [x] [Disaggregated Quantization：分阶段格式、权重与流式 prefill](wiki/methods/disaggregated-quantization.md)

改善与复核（2026-10-24）：4页全文审核并经独立表达复核。Ideogram将“JSON电池”改为JSON评测集，解释提示扩写、层脆弱性和NED；RAMP补i9-12900KF默认ONNX Runtime CPU provider中所测模型均出现延迟退化的原文反例。CentriQ与DQ保留。

定向核CentriQ的均值旁路/先中心化后padding和RoDS、Ideogram v2的保护与输入协议、RAMP v1的簇中心阈值/Pareto与图融合，以及DQ v1/固定代码的prefill/decode分离、QADD梯度、共享状态、LUT格式和ODP恢复。额外独立复读确认DQ/RAMP正文主线清楚；不把候选筛选写成全配置约束求解。作者实现、全部表格、运行与完整系统性能仍按各页边界保留。


## 53 · 质量、可靠性与排序（4 页）

重点：指标要回答的问题、判据、统计条件与结论边界；通用页和专题页的解释分工。

- [x] [模型质量评测：PPL、任务协议与选择性预测](wiki/implementation/model-quality-evaluation.md)
- [x] [量化与可靠性：选择性预测评测](wiki/theory/quantization-reliability-and-selective-prediction.md)
- [x] [量化后的排序稳定性：间隔、检索损害与精度分配](wiki/theory/quantization-ranking-stability.md)
- [x] [VLM 压缩评测框架：从任务精度到可信度](wiki/implementation/lvlm-compression-benchmark.md)

改善与复核（2026-10-26）：4页均完成内容审核、必要修正及独立表达复核。质量页补评测目标到判据的主线与关键变量；可靠性页说明生成、评分、阈值的职责，收窄Selector机制解释；排序页接通校准/部署并补齐噪声命题条件；LVLM页补分组维度、FP16残组和位宽条件，避免跨模型归因过强。唯一改名的可靠性结果标题已查无外部锚点入链。

定向回查固定PPL文档、可靠性v1全文、检索v1稳定/校准/分配、Decision Flips v1关键公式和LVLM v1主体/表格，其他专题沿用既有有效证据。改后全文复读与跨页条件核对完成；Selector实现、检索作者代码、LVLM消融模型身份冲突等原有边界保留。

## 54 · 具体评测协议与服务指标（6 页）

重点：输入构造、调用、计分和统计口径是否连贯，避免将不同协议的数字直接比较。

- [x] [HELM：场景、提示协议与多指标评测](wiki/implementation/helm-evaluation-protocol.md)
- [x] [lm-evaluation-harness：请求、答案过滤与聚合](wiki/implementation/lm-evaluation-harness-request-filter-and-aggregation.md)
- [x] [MMLU-Pro：题目构建、选项数与答案解析](wiki/implementation/mmlu-pro-options-and-answer-extraction.md)
- [x] [LongBench v2：实际上下文、推理调用与答案计分](wiki/implementation/longbench-v2-context-and-scoring.md)
- [x] [RULER：任务复杂度、召回与有效上下文](wiki/implementation/ruler-task-complexity-and-effective-context.md)
- [x] [推理服务评测：负载、延迟、吞吐与 SLO](wiki/implementation/serving-performance-evaluation.md)

改善与复核（2026-10-26）：6页均完成内容审核及独立表达复核，首轮全部改善，表达轮再改HELM、harness、MMLU-Pro和服务页4页，另两页保留。先讲输入/调用/计分过程，再解释协议例外；harness区分题目与请求、文本首匹配与响应首项，服务页区分客户端等待、逐片段事件、成功计数与整轮时间。

定向核固定论文协议、harness所选路径和vLLM/SGLang指标分支。vLLM新增核读Completion/Chat流式端点：并发名额等待不入单请求计时却入总时长，Chat尾usage可更新延迟终点。没有启动评测服务；原有parser/数据版本、原文图表差异和历史性能条件继续保留。改稿全文复读，统一链接与差异检查见本轮总记录。
