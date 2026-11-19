# Wiki 的定位、职责与当前画像

本文件说明知识库的目的、范围、工作边界、已有能力与下一步。项目介绍见 [README](README.md)，阅读入口见 [知识地图](wiki/INDEX.md)。

快速查看：[当前知识画像](#5-当前知识画像) · [下一步建设与维护](#6-下一步建设与维护)。

## 1. 定位与核心目的

这是面向大语言模型和多模态模型的量化知识库，当前多模态主线以视觉语言模型为重点。它连接量化原理、模型计算、实现与部署，服务系统学习、研究判断和工程理解，并通过当前画像指导后续建设。

主要成果是能够独立阅读、追溯来源的知识页面。建设价值看内容能否帮助理解和判断问题。

## 2. 知识范围与支持来源

主线包括权重、激活与 KV cache 量化，PTQ/QAT，重构、变换、旋转、码本、补偿、敏感性、混合精度和多模态量化。模型结构、数学、数值格式、GPU、推理系统和评测知识按理解需要建设。经典 CNN、视觉 token 剪枝、TTS/VLA 等相关专题按需补充，不追求通用 AI 百科式覆盖。

| 来源 | 包括什么 | 用来做什么 |
| --- | --- | --- |
| 论文与研究报告 | 量化方法、基础与综述、模型结构、系统与算子、数值格式、评测分析；含正式论文、预印本和技术报告 | 理解核心问题、机制、推导、条件与方法联系 |
| 代码 | 算法与模型实现、量化及导出工具、推理框架、底层算子；如 vLLM、SGLang、TensorRT-LLM、llama.cpp、CUDA、Triton、CUTLASS 等 | 核对实际步骤、数据表示、接口与执行路径 |
| 官方文档、标准、教材与课程 | API、硬件与数值规范、数学和系统基础、教学代码 | 补足定义、前置知识与实现语义 |
| 技术文章与公开讨论 | 工程文章、源码解读、公开评议、作者回应、issue/PR 讨论 | 补充解释线索、版本背景与分歧，保留观点归属 |

来源按相关性、知识增量和可追溯性选择，优先补现有解释缺口。代码围绕具体问题读取，保留版本与核读范围；来源示例不表示全功能覆盖。

## 3. 工作职责与边界

- **资料收录：** 保存可追溯来源，为研读提供材料；保存资料与形成 Wiki 知识分别说明。
- **Ingest 与公共知识建设：** 讲清核心问题、观点、机制、必要推导和条件，将增量整合到已有或合适的新页面，连接可复用知识。
- **源码分析：** 理解实现的职责与整体工作方式，再核对关键变量、流程、格式和接口，解释各部分与方法或系统的关系。
- **Review 与维护：** 检查理解、表达、依据、解释深度和跨页联系，修正已确认问题。
- **查询与研究支持：** 定位知识、解释问题、比较路线，服务明确的研究目标。

一次 ingest 是否完成，取决于读者能否沿正文理解对象的作用、整体思路和关键机制，以及必要依赖、来源条件和知识关联是否落实；源码覆盖与局部细节深度不能单独证明主题已经讲清楚。已有内容充分时，无需新增页面。

**论文研读和 review 聚焦核心观点及我们的整理质量，不为纠正论文数据开展具体实验。** 作者实验按需要引用，保留归属与关键条件。整理者推导、教学例子、源码分析和实际运行分别说明。

Kernel 开发、模型运行、部署验证和性能测量按用户明确提出的具体任务开展。缺少实验复现不构成知识整理未完成。

## 4. 知识组织与文件职责

`raw/` 按来源保存材料，`wiki/` 按知识对象与问题组织解释。一份来源可以更新多页，一页也可以综合多个来源。

- [README](README.md) 介绍项目和阅读入口；SELF 说明职责、边界、画像与方向；[AGENTS](AGENTS.md) 约定 Agent 协作方式。
- [INDEX](wiki/INDEX.md) 提供知识导航；[Wiki 规范](wiki/README.md) 规定页面组织、表达与引用；[raw 规范](raw/README.md) 规定来源保存与版本管理。
- [Skills](.agents/skills/) 承接任务方法，[Wiki LOG](wiki/LOG.md) 与 [raw LOG](raw/LOG.md) 记录实际变动；研究计划、开发代码和运行结果由对应任务工作区承接。

SELF 保留当前判断与少量优先方向，具体知识和详细历史由上述位置承接。

## 5. 当前知识画像

**更新日期：2026-11-19。** 当前知识已连接量化方法、误差分析、模型结构与部分固定实现，覆盖程度见下表。每份来源的版本、实际研读范围和未核分支见[研读目录](wiki/READING.md)，逐批变动见[维护记录](wiki/LOG.md)。

两位权重量化现有一条从校准到补偿的[排查路径](wiki/research/low-bit-representation-design.md#8.%20%E4%B8%A4%E4%BD%8D%E9%87%8D%E5%BB%BA%E8%AF%AF%E5%B7%AE%E9%99%8D%E4%BA%86%E4%BD%86%E4%BB%BB%E5%8A%A1%E6%B2%A1%E6%81%A2%E5%A4%8D%E6%97%B6%E6%80%8E%E6%A0%B7%E6%8E%92%E6%9F%A5)。[FragCal-DC](wiki/methods/fragcal-dc.md)补共同参考与有效样本的控制，[H_Z-PTQ](wiki/methods/hz-ptq.md)补权重和激活共用的输出 Fisher，[CoS-VQ](wiki/methods/cos-vq.md)补共享尺度下固定码本的联合搜索，[ROCOB](wiki/methods/rocob.md)补量化后两种残差方向与参数预算分配。若用在图文模型，优先在同一实际 W2 主体和新增参数预算下，比较目标域保留集、文本控制与真实图文任务。当前纯文本证据和发布实现的范围见各方法页。

| 主线 | 已有知识与入口 | 主要不足或范围 |
| --- | --- | --- |
| 模型与数值基础 | [自回归主干与模型差异](wiki/fundamentals/model/transformer-autoregressive-inference.md)、[MoE 路由](wiki/fundamentals/model/mixture-of-experts-and-routing.md)、[MLA 缓存](wiki/fundamentals/model/multi-head-latent-attention.md)连接结构与量化对象；已有所选框架和设备实现 | 结构说明与固定实现分别保留；其他 sparse、并行和特殊格式分支仍按具体版本核查 |
| 权重/激活 PTQ 与变换 | [经典方法比较](wiki/methods/awq-gptq-smoothquant-comparison.md)、[可学习变换](wiki/research/omniquant-affinequant-flatquant-comparison.md)与[校准和尺度](wiki/theory/calibration-and-range-selection.md)已连接目标、机制与条件；[YAQA](wiki/methods/yaqa.md)补整模型KL曲率的两类估计与双向舍入，[LIRQuant](wiki/methods/lirquant.md)补按敏感性分配局部旋转能力；[DualQuant](wiki/methods/dualquant.md)补权重求双尺度与在线激活，[DRQ](wiki/methods/drq.md)补固定网格鲁棒重构；[Beyond 4 bits](wiki/methods/beyond-4-bits.md)连接表示/数据/恢复，[GSQ](wiki/methods/gsq.md)补标量候选选码及Q/K内部优化与V/O、MLP外层训练的衔接；[误差反馈设计](wiki/methods/error-feedback-quantizer-design.md)补固定误差统计的联合trace最优，[PrismQuant](wiki/methods/prismquant.md)补分组量化器几何与谱对齐；[SpectrumQuant](wiki/methods/spectrumquant.md)补闭式方差均衡，[MPQ](wiki/methods/mpq.md)补软候选/硬化修复，[EoRA](wiki/methods/eora.md)补固定主体的任务加权低秩与实际统计/状态；[DecDEC](wiki/methods/decdec.md)补动态主存残差与原子汇合 | DualQuant论文两侧尺度约束与代码单侧投影有差异，外部格式backend未取得；GSQ位移边界的论文clip与代码mask有差异，导出适配和运行未核；反馈trace与谱能量最优均不保证有限网格/模型质量最优；PrismQuant已核[结构化执行](wiki/implementation/prismquant-structured-rotation-execution.md)的dense主链，参考QDQ与融合打包分开，完整整数服务/设备收益未核；SpectrumQuant尚未取得配套实现，MPQ导出/后端未核，EoRA固定累积非等权且零谱未普遍保护 |
| 极低比特表示与码本 | [码本与预算](wiki/theory/codebook-quantization-and-bit-budget.md)、[表示设计](wiki/research/low-bit-representation-design.md)及 QuIP、QuIP#、SpQR 等所选导出/读取路径已有解释；[Low-Bit N-Gram](wiki/methods/lowbit-ngram.md)补参数表码本、行尺度及容量重新分配；[FidelityQ](wiki/methods/fidelityq.md)补两位镜像码点、双符号解码和预测分歧选序列/幅值恢复；[BiLoCo](wiki/methods/biloco.md)补符号秩预算/两路误差，[ApexQuant](wiki/methods/apexquant.md)补逐级重新旋转与前缀解码；[RoleQ](wiki/methods/roleq.md)补功能尺度、三值GPTQ/refit与Fisher平面 | 算法与部署覆盖仍不均；DBW 论文与代码有差异，StagQ 作者实现未取得；FidelityQ公开快照无可执行实现，A4/KV4恢复图及Base+KIC参数化未报告；逻辑位宽不能替代物理载荷；BiLoCo仅所选小batch核范围，ApexQuant的Haar理论/RHT及压缩/临时dense路径分别说明 |
| 敏感性与混合精度 | [曲率加权误差](wiki/theory/curvature-weighted-quantization-error.md)、[预算与分配](wiki/theory/mixed-precision-allocation.md)连接敏感性、配置交互和表示预算；[QSelect](wiki/methods/qselect.md)补固定位宽/格式的量化器组合与当前模型输出评分；[ProQuant](wiki/methods/proquant.md)补专家剪枝/位宽联合分配和局部路由补偿；[NatScale](wiki/methods/natscale.md)补排序保持下的反差、联合误差与字节预算 | 代理指标须结合层间交互、候选配置、物理格式和系统成本判断 |
| QAT 与可学习量化 | [训练与代理梯度](wiki/fundamentals/quantization/post-training-and-quantization-aware-training.md)连接网格学习、离散选码和恢复；[AQLM PV 实现](wiki/implementation/aqlm-pv-training-and-code-updates.md)已有固定主链；[Right On Q](wiki/methods/right-on-q.md)补学生自生前缀、Dynamic KL与整网恢复 | 精确理论与实际优化器分别说明；部分方法的匹配训练/内核、适配器和分布式组合未核 |
| KV cache 量化 | [对象与粒度](wiki/theory/kv-cache-quantization-objects-and-granularity.md)、[误差传播](wiki/theory/attention-quantization-error-propagation.md)连接生命周期、变换和预算；已有所选 MLA、OSCAR、SAW 实现；[PN-Mix](wiki/methods/pn-mix.md)补Q/K通道对评分、一次prefill选择、3/1位平面和完整K预算；[DropKV](wiki/methods/dropkv.md)补单删/集合界，[AKV](wiki/implementation/akv-cache-operation-history.md)补操作史与恢复 | WUSH-KV 作者改版与一般可逆变换接入尚未匹配；PN-Mix未取得独立可执行实现，评分/长期复用保留经验条件，容量收益不等于同批量加速；DropKV的pooling及AKV的SDK差异单独保留；其他格式、硬件及 backend 组合不由已核分支推定 |
| 递归状态量化 | [PACE](wiki/methods/pace.md)补gated-delta状态递推、周期输出/提交、列内分组、head精度与state/buffer共同预算；[尺度反馈诊断](wiki/methods/recurrent-state-scale-feedback.md)补参考尺度干预、稳定/功能分离与暴露长度，定向核可靠性配置和发布结果 | PACE仅所测Qwen混合模型，平均衰减评分、buffer物理契约和匹配实现未核；尺度反馈为逐步模拟量化，可靠性保护前三层FP32，与INT8/INT2等预算实验不同，所核入口采用快照absmax而非主文所称MSE校准；未据此推定PACE或设备收益 |
| 多模态与生成模型 | [VLM 对象](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md)、[模态目标与方法比较](wiki/research/mbq-vlmq-comparison.md)连接输入、校准及生成后果；VLA、DiT、TTS 有具体案例；[TGQ](wiki/methods/tgq.md)补Mamba超分的扫描前组预测、固定范围表与教师频域校准；[H-SVDQuant](wiki/methods/h-svdquant.md)补低秩消元与W4A4残差度量/目标，并区分代理闭式与完整算子重拟合；[TOPS](wiki/methods/tops.md)、[CatchUp](wiki/methods/catchup.md)与[FastVLA](wiki/methods/fastvla.md)补视觉成员选择、深度重入与跨动作预算，文本[TokenGate](wiki/methods/tokengate.md)补训练式剪枝/分层KV对照；[视觉表示五讲](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md)补粗细/语义区域、图与树选择及回归系数压缩；[RESTORE](wiki/methods/restore-vtr.md)、[UHR-BAT](wiki/methods/uhr-bat.md)、[GridS](wiki/methods/grid-sampler.md)、[LiteLVLM](wiki/methods/litelvlm.md)、[SPLIT-VLM](wiki/methods/split-vlm.md)补attention校正、多尺度区域合并、连续采样、像素接口与区域配额 | OnPTQ 底层更新配置/代码尚缺；SAPrune、CentriQ 作者实现未取得；TGQ固定源码的扫描排列与组ID未同步，质量影响未测；推理入口仍用浮点模拟量化，未接入论文原生部署路径；公开入口/类默认、位置与TokenGate倍率差异分开；CatchUp参考快照与补偿缓存已区分，公开递减预算与论文恒定K未匹配，未核全部运行路径；案例不代表所有模型与任务；SheafPrune补充算法/跨骨干接口与FoveaTree源码未取得；Varest先纸面机制、公开执行链待核，TTR数值与GQA局部不推定完整设备结果；RESTORE锚比较方向、UHR末文本/均值与最终截断、Lite交/并集和单提示配额有论文/代码差异；GridS不直接读指令、两框架边缘约定不同；SPLIT预算守恒、覆盖论证及位置实现未闭合，未运行本组模型 |
| 部署、推理框架与多卡 | [部署产物与后端](wiki/implementation/quantized-llm-deployment-backends.md)、[nano-vllm 组件与状态](wiki/implementation/nano-vllm-inference-execution.md)、[vLLM](wiki/implementation/vllm-inference-execution.md)与[SGLang](wiki/implementation/sglang-inference-execution.md)已有执行主线，连接所选 MoE/MLA 多卡与设备路径；新增 DeepInfer 的[PyTorch 模型与算子](wiki/implementation/deepseek-v41-model-implementation.md)及[异步推理](wiki/implementation/deepinfer-inference-execution.md) | DeepInfer 已贯通模型/调度与所选 Decoder 的双张量流、融合调用；补[mHC 系数与两路例子](wiki/fundamentals/operators/mhc-residual-mixing.md)及 SM100 主干保存/再读局部；补[Attention 执行与数值例子](wiki/implementation/deepinfer-attention-execution.md)，连接 C2 state/因果范围、索引地址与主 Attention/sink/输出投影；补[MoE 路由与回源算例](wiki/implementation/deepinfer-moe-execution.md)，核 Mega gate 和激活加权局部；补[输出、采样与下一轮](wiki/implementation/deepinfer-output-and-sampling.md)，区分输出 ID 与 KV 进度，head 系数设备体仍未读；补[DSpark 候选与 KV 修正](wiki/implementation/deepinfer-dspark-speculative-decoding.md)的完整词表固定候选主线；补[动态候选预算](wiki/implementation/deepinfer-dynamic-draft-budget.md)的累计 confidence、两代 CPU 队列、graph/运行时估时及 ZOS CUDA rank 分配/k 修正和续接算例；补[受约束推测解码](wiki/implementation/deepinfer-constrained-speculative-decoding.md)的 force-topk 词表对齐、SO 预演/回退、q=2/q=4 fresh/拒绝采 EOS、CPU 停止及 KV/payload 截断；补[EPLB 专家迁移](wiki/implementation/deepinfer-eplb-expert-migration.md)的原始计数/窗口、逐步向量放置、P2P/IPC 权重与 scale 搬运和原地映射发布；补[主模型/DFlash CUDA Graph](wiki/implementation/deepinfer-cuda-graph-execution.md)的捕获边界、共享输入存储/stride、ZOS 变长打包、DFlash 控制与 padding，以及 EPLB 原地更新后的重放读取；补[YoCo 与 KV 生命周期](wiki/implementation/deepinfer-yoco-kv-lifecycle.md)的公共特征/私有 SWA、主/index缓存与 top-k 分段、compact完整KV，以及拒绝/EOS/NORMAL重算抢占的有效范围、资源归还和旧输出守卫；补[fork/COW前缀共享](wiki/implementation/deepinfer-fork-cow-prefix-sharing.md)的两类接入/对齐、尾块和完整state克隆、引用转移、CUDA异步复制/event后unpin，以及pin不冻结内容的边界；补[CP行布局与衔接](wiki/implementation/deepinfer-context-parallel-layout.md)的mirror/zigzag、rank拼接反向恢复、每rank可读KV/index、compact贡献与mHC重分布和Decode完整行输入；补[BucketBuffer原生通信](wiki/implementation/deepinfer-bucketbuffer-communication.md)的提交/单次wait、CE信号与复制、RDMA/混合设备体、event/epilogue、输入寿命与session消费者到覆盖依赖；补[CP/DP/EP行衔接](wiki/implementation/deepinfer-parallel-group-handoff.md)的四rank组映射、FFN本地行、source rank/row/slot回源、NORMAL阶段协调/placeholder及Decode副本不相加，核Mega远端pull/写回/归约局部；补[Mega ring与流水](wiki/implementation/deepinfer-mega-moe-pipeline.md)的L1/L2代际释放、部分K块XOR-ready、stage/TMEM握手、warmup/容量界、接收方grid标记与尾部清理，区分槽释放和结果完成；补[Mega shared/FP8资源](wiki/implementation/deepinfer-mega-moe-shared-fp8-resources.md)的一波shared L2排程阈值、三种SF坐标/权重预转换、加权后重算scale和逐字节TMA stage预算；补[Mega FP4权重契约](wiki/implementation/deepinfer-mega-moe-fp4-weight-contract.md)的HF直接加载、逻辑K/压缩stride、16值8B载荷+8B padding、E2M1/SF descriptor及SMEM/expect_tx分账，澄清1B只是平均占用；补[Mega SwiGLU数值](wiki/implementation/deepinfer-mega-moe-swiglu-numerics.md)的BF16先舍入/不对称clamp、FP32近似与显式RN、FP8再量化及后续BF16边界，附同A5与独立中点/scale/双重舍入探针；补[GEMM2与combine数值](wiki/implementation/deepinfer-mega-moe-down-combine-numerics.md)的WΔh与权重交叉项、完整K的FP32 TMEM到BF16 slot、shared/routed固定顺序的FP32 RN与最终BF16，附A5误差抵消和独立slot/归约反例；补[DeepEP与shared out_acc](wiki/implementation/deepinfer-moe-combine-paths.md)的owner/域BF16部分和、最高slot去重与最终bias优先、项目多次归约选项和SM100乘积BF16/TMA加法，区分默认融合、保留入口及BF16 cuBLASLt；补[BF16 shared down后端](wiki/implementation/deepinfer-bf16-shared-down-backends.md)的SM预算/deterministic分派、C/D别名与alpha-beta/列主序；核wrapper的BF16+FAST_TF32未列于CUDA13.0.2支持表、无失败自动回退，A5 BF16续算与晚舍入参考不冒充库输出；续核heuristic数量检查不替代候选state检查，查询/调用成功与设备完成分开；补[Engram执行](wiki/implementation/deepinfer-engram-execution.md)的历史ID/哈希、表分片与逐层wait、BF16投影/gate及post-pre插入和ZOS拒绝尾部修正；续核固定接收区的到达/消费完成、同流跨fetch与串行Graph依赖；补FP8表E8M0恢复/打包、全组聚合与本地组SF分片、对齐列主序和SM100按K32消费、BF16写回及tuple复用，保留任意跨流边界；其余golden/语法触发/CP-EP拓扑与抢占组合、EPLB 跨阶段/跨节点/恢复及完整同步内部、外部 TileKernels 及其余设备分支未全核；MLC-LLM 编译 pass、代码生成与 C++ 执行仍未核；没有据静态分析宣称运行收益 |
| PC 上的 MoE 权重分层 | [Strata 整体执行](wiki/implementation/strata-inference-execution.md)连接启动、聊天服务与两条原生引擎；[Qwen](wiki/implementation/strata-qwen-expert-memory-and-execution.md)和[DeepSeek V4.1](wiki/implementation/strata-deepseek-v41-tiered-execution.md)解释专家副本、CPU/GPU 汇合、两阶段调度与状态；[Q2_0 数值链](wiki/implementation/strata-q2-expert-numerics.md)接通 GGUF 块、两次激活量化、整数部分和及 FP32 汇合；[0.2.7.1 续页](wiki/implementation/strata-unified-memory-and-routing.md)补 Spark ARM/CUDA 与 Mac DeepSeek Metal 的内存/执行，以及驻留偏置、五专家与阶段读取取舍 | 所选 Q2 AVX2/CUDA 源码与构造算术参考、0.2.7.1 默认和平台连接已核；未取得实际 GGUF/量化前权重、编译产物或设备阶段值。专家跳过、选集改变、路径数值与格式差异分别说明；新版完整数值核、发布二进制和依赖体未核，Mac Engram 多线程差异原因未明；其余格式/后端、多卡/并发/故障组合和真实质量、速度、容量未全核或实测 |
| GPU 算子与低精度执行 | [CUDA 接入](wiki/implementation/cuda-operator-build-and-integration.md)、[Triton 语义](wiki/fundamentals/operators/triton-language-and-compilation.md)、[反量化内核](wiki/implementation/weight-only-dequant-kernels.md)与[块缩放执行](wiki/implementation/block-scaled-matmul-execution.md)形成基础阅读链；[2:4与继续降位](wiki/research/structured-sparsity-versus-quantization.md)补索引/尺度预算、强制轴、精度下限和质量恢复取舍 | 格式、组长、设备及分支条件留在实现页；backward 与新架构专属优化尚未系统覆盖 |
| 质量、可靠性与性能 | [模型质量](wiki/implementation/model-quality-evaluation.md)、[服务指标](wiki/implementation/serving-performance-evaluation.md)与诊断已有解释，区分分布、生成行为、计时与资源口径 | 一致性、任务后果与运行成本分别判断；未形成统一实测基准或全部方法排名 |

2026-10-30 新增[高分辨率三级选择](wiki/methods/hierarchical-query-aware.md)、[TwinPrune](wiki/methods/twinprune.md)与[LoRe](wiki/methods/lore.md)，区分集合级预算、prefill压缩、后置KV驱逐和value-only聚焦；[POPE提取审计](wiki/implementation/pope-token-set-audit.md)补候选集合/答案位置与首步评分边界；[DCore受控比较](wiki/research/dcore-acceptance-and-execution-cost.md)连接共享数据、采样前缀与完整成本，定向核训练权重/上下文及以请求时延为分母的token速率实现。TwinPrune缺附录和可执行算法，LoRe/POPE未取得独立固定实现；DCore静态范围不覆盖全部设备核，论文15/24与README18/24分别保留，均未运行模型。

第1组二轮追问补清采样独立性、平滑D-PACE梯度与局部接受的到达概率，避免把结构接口、代理训练与主表排名直接等同；补全局attention相对起伏对排序的影响、平均保留率的二次成本和错误提取器的相对增益偏移。LoRe参考框是否同时替换坐标文本/已生成状态仍缺操作说明，因此只作整体诊断，不据此估计纯区域选集效应。

第2组以ICML 2026 / PMLR 306正式版补[视频压缩的查询、状态与成本](wiki/research/video-compression-query-state-and-cost.md)：[ProtoKV](wiki/methods/protokv.md)把远期实例改成固定统计与伪KV，[DSCache](wiki/methods/dscache.md)隔离近期构造与累积历史，[TGV-KV](wiki/methods/tgv-kv.md)在已知问题后分层保留原KV；[EAKV](wiki/methods/eakv.md)补熵预算/平滑/锚点，[PRIM](wiki/methods/prim.md)补离线音视频融合、频域压缩和语言层选择。已连接信息保留方式、查询时序、位置契约与实际成本，未将逻辑容量直接写成设备加速。

本组仍有影响复建的材料边界：ProtoKV仅占位源码，KV上游构造、K/PQ旋转坐标、残差重定心与时钟未闭合；DSCache外部依赖及全部分支未核；TGV-KV补核所需transformers 4.57.3辅助函数，闭合默认生成位置的逻辑续接，但其保护/预算/异常继续不等于论文硬规则，库内mask手工修改及其他适配器仍未核。EAKV跨块索引、总预算和评分候选域缺实现，附录不证明正文softmax分配全局最优；PRIM融合权重/时间轴、若干选择/预算及位置接口未报告，DCT逆变换尺度按原式与标准小尺寸iDCT分别说明。它们不妨碍理解设计意图和作者所报条件，但限制可执行复建和一般保证；本项目未运行模型或GPU。

第4组以ICML 2026 / PMLR 306正式版补[RTPrune](wiki/methods/rtprune.md)的OCR主体/软合并和[VisionPulse](wiki/methods/visionpulse.md)的逐生成步视觉读取，连接一次压缩与可重选候选的区别；[SAP](wiki/methods/safety-aware-pruning.md)、[CAGE](wiki/methods/cage.md)及[CLIP量化可靠性](wiki/implementation/vlm-quantization-reliability.md)把越狱ASR、对抗扰动正确率、概率校准、OOD、自然/合成变化及伪相关分开。已说明质量保留率、条件风险分母、特征谱与像素频率、模拟与同后端设备成本的边界；不把压缩统一写成可靠性升降。

本组新增缺口是匹配实现与评测契约：RTPrune平方余弦/保留率与论文动态公式不同，OT原矩形约束及计时同步范围需区分；VisionPulse完整候选KV、稀疏执行与取整未给；SAP安全向量池化、锚更新/状态接回和自适应攻击未闭合，熵分析不提供一般KL/安全保证；CAGE脚本有SyntaxError，损失标准化/幅值、先验端点和答案子串匹配也与论文不同；CLIP仓库只有占位说明，没有全量结果或TRT转换管线。未运行本组模型，作者实验不等于本库复现。

第5组以ICML 2026 / PMLR 306正式版补[ImpQuant](wiki/methods/impquant.md)的token因子/全局RMS、加权Gram与离群通道尺度，以及[GRACE](wiki/methods/grace-vlm.md)的门控DKD、视觉关系CKA和权重/尺度QAT；[ZwZ](wiki/methods/zooming-without-zooming.md)连接crop制标、整图RL与无框测试，[VGS](wiki/methods/decomposed-opd-vlm.md)连接学生轨迹上的四分布与视觉目标，[Align-TI](wiki/methods/token-interaction-distillation.md)区分数据前缀上的一步候选与整条学生rollout。[VLM对象](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md)和[后训练与蒸馏](wiki/fundamentals/model/reasoning-post-training-and-distillation.md)已连接监督对象、访问前缀、离线成本与推理收益，未把蒸馏、量化和工具循环节省混作同一机制。

本组新增边界是理论条件与匹配实现：ImpQuant残差方差不直接约束token单独扰动，公开模态归一化/默认与浮点QDQ不等于论文原生部署；GRACE的IB解释不等于普通KL或信息容量保证，论文LLaVA/Qwen2与公开Qwen3分开；ZwZ共识/难度门槛、epochs与相对attention入口有差异，筛难不保证各学生有有效奖励组；VGS只有占位仓库，q*梯度、分位数和位置契约尚缺，原表均值/提升列有差异；Align-TI有模型/评测骨架但缺IVA/TPA训练链，概率空间、mask/position与encoder身份仍需匹配材料。五篇作者训练/设备结果均未由本库复现。

第6组补了[多模态计算预算](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md)。[SIVS](wiki/methods/sivs.md)按生成阶段刷新活动视觉 K/V，[LiME](wiki/methods/lime.md)共享适配器并路由通道缩放，[Skip-It?](wiki/theory/vision-language-layer-skipping-conditions.md)把视觉状态漂移与文本读取变化连接到晚进入和早退出，[SAISA](wiki/methods/saisa.md)逐层投影视觉特征供文本读取，[OmniFit](wiki/methods/omnifit.md)按深度与模态分配音画行数。现在可以沿训练参数、逐层算子和每步读取解释这几项收益的来源。SIVS 的探针缓存、Skip-It? 的实际移除接口、OmniFit 的预算与合并实现仍缺匹配代码。LiME 和 SAISA 已核公开的所选入口，训练与设备数字保留作者设置。

第7组补了[多模态推理与取证的计算路径](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md#12.%20%E8%AF%BB%E5%85%A5%E3%80%81%E5%8F%96%E8%AF%81%E4%B8%8E%E6%8E%A8%E7%90%86%E7%94%9F%E6%88%90%E7%9A%84%E6%88%90%E6%9C%AC)。[DREAM-R](wiki/methods/dream-r.md)用目标模型验证并替换多 token 推理步骤，[HiDe](wiki/methods/hide.md)从逐 token 热图定位并按横纵顺序重组原图区域，[RTAF](wiki/methods/rtaf.md)从缩略图开始按需取回高清证据。[ImgCoT](wiki/methods/imgcot.md)把码本训练用在生成的中间推理，[CoRe](wiki/methods/core-vision-text-compression.md)让同一模型用文本提示指导文字图像下的推理。现在可以沿输入位置、工具轮次、输出步骤的提交和训练监督核算各案例的成本。DREAM-R 三个公开入口与论文主实验有差别，HiDe 已核到固定的 Qwen2.5-VL 分支。其余三篇仍缺匹配源码，在线码本接入、双视图训练归约和图像工具状态分别留在正文。设备结果按作者报告的设置使用。

第8组补了[多模态任务的证据与预算](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md#13.%20%E4%BB%BB%E5%8A%A1%E8%BE%93%E5%87%BA%E5%86%B3%E5%AE%9A%E8%A6%81%E4%BF%9D%E7%95%99%E5%93%AA%E7%B1%BB%E8%AF%81%E6%8D%AE)。[PAYN](wiki/methods/payn.md)连接空间采样、原位置和密集掩码，[WETR](wiki/methods/wetr.md)连接情感查询、跨模态重构和隐藏向量缩放，[Detached Skip-Links 与 R-Probe](wiki/methods/detached-skip-links.md)连接浅层梯度控制和 OCR 像素诊断。[MemOCR](wiki/methods/memocr.md)区分逐段改写的 Markdown 状态与最终读图预算，[SPROUT](wiki/methods/sprout.md)连接图内染色原型、部分匹配和 SAM 实例提示。已核所选公开执行路径，保留论文推导条件、后端预算及能否按现有入口执行的边界。

第9组扩展[视频压缩的查询、状态与成本](wiki/research/video-compression-query-state-and-cost.md)。[OmniSIFT](wiki/methods/omnisift.md)在局部视频筛选后给声音打分，[EchoingPixels](wiki/methods/echoingpixels.md)用问题与全片音画联合筛选并为原时间 ID 增加低频通道。[NKR](wiki/methods/neural-knowledge-representations.md)用逐视频 LoRA 承接离线蒸馏，[VidLaDA](wiki/methods/vidlada.md)区分掩码扩散步、分层状态刷新和锚点，[VideoBrain](wiki/methods/videobrain.md)让模型从预览出发按问题回取原帧。现可沿原视频时长、帧预算、语言行数、扩散步与查询次数解释成本落点。

第10组补了[动作预测和协同感知的预算](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md#14.%20%E5%8A%A8%E4%BD%9C%E9%A2%84%E6%B5%8B%E5%92%8C%E5%8D%8F%E5%90%8C%E6%84%9F%E7%9F%A5%E7%9A%84%E9%A2%84%E7%AE%97)。现在可以沿骨干通道、视觉位置、潜更新、动作专家与车车载荷定位计算和通信成本，再对照查询延迟、反馈时序与任务指标。SpecPrune-VLA 的公开双视角路径已核到位置和计时，仍有论文与源码差异。EcoVLA 的双流交接、AVA-VLA 的退出协议、DP-Cache 的采样器状态和 V2V-CCM 的多车协议保留各自的证据边界。

新增 [TensorFold 执行](wiki/implementation/tensorfold-inference-execution.md)，已沿 Nemotron-H Metal 路径连接多行验证、affine 4-bit 矩阵核、MTP 真隐藏条件续接、Mamba lag/replay 与单路 GPU 循环。续补与 vLLM 的真实/候选行成本、分页共享/快照恢复，以及单路 GPU driver/通用异步调度对照，核 MRv1 设备进度和延后 CPU 校正。能够解释各机制省去的成本及配合条件；尚未测量真实收益或证明全部形状的数值一致，CUDA、其他模型及完整策略组合未全核。

2026-10-15 的定向复核发现：部分页面已经积累较多实现细节，但对象的整体作用、组件分工和跨主题联系仍不够集中。已补 MLC-LLM 部署主线、nano-vllm 状态职责和模型结构对照，并调整写作与审查要求；这轮覆盖不代表全库页面均已按新要求复核。上述画像只保留当前能力与主要边界，逐项实现条件和历史进展由正文、READING 与 LOG 承接。

新增 [TLQ](wiki/methods/tlq.md)、[Quant Experts](wiki/methods/quant-experts.md)、[AGQ](wiki/methods/agq.md)、[TTQ](wiki/methods/ttq.md) 与 [QuAR](wiki/methods/quar.md)，已连接离线 token 统计选择、按输入路由补偿、动作与恢复成本预算、测试时权重编码及冻结网格前的流式激活校正。续核 [TTQ 在线编码契约](wiki/implementation/ttq-online-encoding-contract.md)，已固定 vLLM 0.15.1 的 first-pack/repack、元数据、默认生成配置、输出和缓冲职责；作者源矩阵构造、原网格适配、低秩相加及完整捕获/计时仍未取得。Quant Experts 分支 dtype 与可执行补偿链、QuAR 全局实现与整数部署的原缺口保留。

## 6. 下一步建设与维护

原88条队列与58条历史范围记录均已按实际材料完成处理。各来源的研读范围、承接位置和未核分支见[研读目录](wiki/READING.md)；原历史日期无法还原的，以本轮核读日期建立范围。

后续按实际知识缺口推进：

原 50 篇计划的 10 组均已完成研读、学生试读与独立复核。若回补第 10 组，优先取得与 SpecPrune-VLA 主实验匹配的 OpenVLA-OFT checkpoint 配置和计时脚本。它们决定论文的注意力方向、剪枝预算和动作时钟能否对应到所核路径。EcoVLA 的双流同步及其他匹配实现的缺口见相应页面。

若回补第 9 组，优先取得 VidLaDA 的 MARS-Cache 与计时配置，以核对刷新状态、跨模态掩码、实际步数和吞吐。NKR 的冷装载与权重合并、VideoBrain 的正式评测与检索器、两篇音画方法的生成位置及设备计时按各页范围保留。

若回补第 8 组，优先取得 SPROUT 可闭合的部分传输入口与论文配置，因为固定树缺迭代上限，直接影响提示能否产出。MemOCR 的低清训练及极小预算评测仍需匹配入口和服务端图像网格。WETR 的多轮删减与缩放、R-Probe 的重建标签及训练梯度需作者实现进一步核对。

若回补第 6 组，优先取得 OmniFit 的实验匹配实现与配置。配额超界如何处理、合并代表放在哪个位置、各层如何写 KV 都直接影响同一工作点能否复建。SIVS 的刷新状态和 SAISA 的训练管线也是本组仍需作者材料的部分。

若回补第5组，优先取得VGS可执行trainer与Align-TI的IVA/TPA训练实现：前者决定四分布的梯度与状态衔接，后者决定视觉KL概率空间、采样和ribbon位置契约，均不能从占位或评测骨架补猜；ImpQuant原生W4A8后端、GRACE论文匹配配置和ZwZ协议差异继续按方法页保留。

若回补第4组，优先取得可解析且与论文目标/匹配协议一致的CAGE实现，以及VisionPulse完整候选KV的执行契约；前者直接阻塞复建，后者决定读取稀疏与实际容量/设备成本的对应。若回补第3组，优先取得SPLIT的预算守恒/取整与位置实现，以及RESTORE、LiteLVLM与正式论文匹配的版本或配置，理由是这些差异影响精确复建和方法归属；目前不以教学修正式代替作者算法。若回补第2组，优先取得EAKV与论文实验匹配的实现及配置，因为全局预算与伪码逐块追加、跨块显著性对应，以及2048帧的基线时延/OOM口径直接影响方法复建和成本判断。ProtoKV的旋转/残差更新与PRIM融合/TAA接口也需作者材料，不从概念图补猜；第1组TwinPrune省略附录及匹配实现的原缺口继续保留。

2026-10-28 完成 [Bifocal](wiki/methods/bifocal.md) → [Varest](wiki/methods/varest.md) → [SheafPrune](wiki/methods/sheafprune.md) → [FoveaTree](wiki/methods/foveatree.md) → [TTR-Compressor](wiki/methods/ttr-compressor.md) 五讲。三位新学生只听讲直接提问，全程不读条目；补清粗位置/细选择/剩余池化顺序、文字配额与register生命周期、图支持/候选及分数校正、森林叶cap/不可拆回与输出上限，以及回归主/对偶形式、target卷积和GQA共享选块。五页与公共入口经独立编辑逐页复核，教学算术不作为模型实测。下一项建议沿现有 Varest 公开实现核区域构造→REL训练门控/推理删除→逐层KV与位置接入，理由是论文已明确两条执行路径的register差异，现有源码可继续检验方法到接口的对应；无需先扩展新论文或启动GPU实验。SheafPrune补充实现尚缺、跨骨干接口细节未齐，以及FoveaTree实现未取得的边界保留，不从论文或局部代码推定质量/设备收益。原有量化实现缺口继续保留。

2026-10-28 续以 [RoleQ](wiki/methods/roleq.md) → [TOPS](wiki/methods/tops.md) → [CatchUp](wiki/methods/catchup.md) → [FastVLA](wiki/methods/fastvla.md) → [TokenGate](wiki/methods/tokengate.md) 完成五讲。三位原学生继续只听讲提问，独立编辑另读五页与公共入口。新增功能单元尺度/物理码率、视觉集合选择/深度重入/跨动作预算，以及可训练文档剪枝与分层KV的区别。CatchUp 经 review 修复了参考快照与实际补偿基底的混同，并核清公开三档预算按比例递减，不能直接对应论文恒定K结果。后续优先取得与论文恒定预算实验匹配的CatchUp配置及版本依据，再判断公开轨迹与论文表的对应；TokenGate仍需沿公开benchmark定位query/key倍率实际路径，所读函数对bias使用key位置倍率跨头均值，完整运行路径和质量影响未验证。CatchUp快照保存稀疏轨迹而非同深度真值，FastVLA core与OpenVLA adapter的位置差异也保留。原 DropKV pooling、uGDS LMCache适配、TTQ、DRQ/PACE、TGQ等缺口继续存在，不因本批知识解释完成而视为已验证。

2026-10-28 完成 PrismQuant 实现 → [DecDEC](wiki/methods/decdec.md) → [DropKV](wiki/methods/dropkv.md) → [AKV](wiki/implementation/akv-cache-operation-history.md) → [uGDS](wiki/implementation/ugds-gpu-direct-storage.md) 五讲。三位学生只听讲提问，补入组常数/融合坐标、原子输出、prompt保留预算、操作史/位置和异步失败后消费；另由独立编辑逐页复核。新增动态主存残差、单删扰动/集合条件、可恢复缓存历史与SSD直达GPU解释。PrismQuant参考/融合舍入及scale下溢、DropKV论文max/代码avg、AKV论文/SDK schema和uGDS论文/局部token契约分别保留。后续优先对齐DropKV论文实验的pooling/配置与两份固定代码，并取得uGDS论文匹配的LMCache适配和完整计量定义：前者影响方法比较归属，后者决定局部I/O怎样承接服务结果。没有新材料时保留差异，不由静态阅读推定质量或设备收益。TTQ、DRQ/PACE、TGQ等原缺口保留。

TTQ 的有界公开检索和指定依赖契约核读已完成，下一步需要匹配作者实验的构造、在线 GPU 打包、offset 适配、低秩相加和 benchmark 代码；不能继续把静态加载后 repack 或测试 CPU helper 当作缺失实现。材料取得前保留完整链未闭合的结论，不据此启动 GPU 复现。可继续建设的邻接缺口是 Quant Experts 的共享/路由分支输入格式与导出实现；PrismQuant dense结构化执行已由本轮补接，完整整数后端及EoRA等匹配材料缺口继续保留。

1. **补足整体解释断点。** 后续建设先沿相关入口判断对象的作用、整体工作方式与局部机制是否连接；优先修复影响理解的断点，再决定是否继续下钻。已充分解释的页面不套模板重写。

本轮已按 DualQuant → DRQ → ProQuant → Low-Bit N-Gram Embeddings → PACE 完成五项讲解与入库，连接权重求尺度、鲁棒重构、专家预算、参数查表与递归状态。补入分组归约、DRQ坐标恢复、共享尺度补偿/冲突、BF16尺度候选及递归状态/输入误差算例，连接表示与实际计算顺序。后续优先补匹配的DRQ/PACE实现材料，以核数值方向求解和buffer提交/量化契约；理由是这两项已有论文机制解释，但不能据此认定数值搜索、物理状态或设备执行已匹配。取得材料前保留论文研读边界，不以静态解释代替运行证据。

本轮已完成 Beyond 4 bits → GSQ → NatScale → H-SVDQuant → Right On Q 五篇讲解式入库，连接表示/校准/恢复、标量可微选码、专家敏感性反差、低秩消元与学生自生轨迹。两轮student均只依据老师讲解提问；已补两侧曲率、分支MSE、能量反差/LP取整例，以及代理闭式与确定性完整输出重拟合的区别。材料核读、整理者推导与理解反馈分别记录。

GSQ固定代码的Q/K内部优化、参考输入及与外层训练的衔接已核清，撤回此前“Q/K阶段缺失”及据此优先寻找另一代码版本的判断；位移clip/mask差异、外部导出适配和运行边界仍保留。下一步仍优先补匹配的DRQ/PACE实现材料，Right On Q的匹配训练实现也是本轮新增缺口。其余三篇的匹配执行、设备质量和性能不由论文或教学算术推定。

本轮完成 YAQA → LIRQuant → TGQ → QSelect → 2:4与继续降位 五项讲解式入库，连接整模型曲率估计、局部旋转能力、输入相关组选择、固定格式候选组合及稀疏/降位的共同预算。YAQA从局部补读扩展为完整方法主线；四篇新论文有明确范围记录。student试读补清LIRQuant输入评分与实际局部分组的对应，批量独立编辑另核解释结构。

本轮新student的三个追问已补入YAQA/TGQ：推导因子最小二乘更新、D加权残差与标量/块选码条件，并核TGQ八个量化位置、递推和预测组边界初始化。固定源码在原空间顺序预测ID，扫描及out_proj前重排特征却未同步ID，描述量也直接按位置拼接；当前只能确认同一位置数组的传播，不能宣称同一语义token已对齐。其推理入口为浮点模拟量化与F.linear，未接入论文描述的整数kernel/CUDA Graph部署路径，论文加速结果尚未由本项目实测。下一项建议先确认作者实验所用的对齐版本或匹配实现，理由是这项差异影响联合分组解释，应在部署buffer或性能核验之前厘清；本轮未修改上游代码或测量质量影响。LIRQuant与QSelect的匹配实现仍未取得，2:4的设备收益保留论文版本与条件。DRQ/PACE及Right On Q原实现缺口不因本批论文研读消失。

本轮以三位不读论文的学生完成误差反馈设计 → PrismQuant → FidelityQ → PN-Mix → 递归状态尺度反馈五项讲解。补清误差/度量、组常数/额外仿射方向、固定码梯度、K预算，以及数值稳定/功能和长度的区别。学生追问促成可靠性配置订正：固定作者代码实际保护前三个递归层FP32，其余group-wise INT4，未将其与三层INT8/其余INT2的4-bit方案混用。师生复读补清PrismQuant排列统计与低秩控制目的、仅替换在线R4的性能范围，以及可靠性从文章开头运行的时钟和快照absmax校准；主文MSE描述不能直接套用到该已核入口。FidelityQ联合低位宽恢复图、Base+KIC参数化仍缺材料，PN-Mix可执行实现尚缺。现有TGQ排列与论文版本对齐仍需先取得依据；PrismQuant结构化变换、元数据与在线路径已于2026-10-28补接，保留参考/融合差异与未运行边界。DRQ/PACE及Right On Q的匹配实现缺口继续保留，设备收益由具体应用任务验证。

本轮三学生只根据讲解提问，完成 SpectrumQuant → MPQ → EoRA → BiLoCo → ApexQuant 五讲。已连接坐标选择、离散求解、固定主体补偿、符号秩表示和渐进残差；学生追问补清统计归约、消息精度、block内外输入状态、两路误差和压缩点积。复习后的[组合分析](wiki/research/low-bit-representation-design.md)进一步区分主体前缀、跨精度补偿最优与完整层切换，并给出共享/独立旁路预算和反例；MPQ稳定化选点与原目标接受分别说明，SpectrumQuant两组校准时间的对应口径仍未厘清。PrismQuant结构化在线路径现已补接；若沿本批继续，优先对齐 EoRA 的等权目标与实际Gram递推、零谱处理所用版本，因为它们直接影响解析目标与实现的对应，不对运行或质量后果作未验证推断。MPQ全链导出和BiLoCo/ApexQuant设备收益按具体应用任务验证，原DRQ/PACE、TGQ及其余材料缺口保留。

2. **补齐缺失实现材料。** OnPTQ的参数更新配置、WUSH-KV作者改版及一般可逆变换的接入仍需匹配材料。OSCAR前置实现已有解释，WUSH自身的实现范围继续单独记录；其余方法的匹配代码缺口见对应[研读记录](wiki/READING.md)与正文。
3. **按使用需要加深执行路径。** 优先补表中尚未沿完整链核读的通信、缓存、格式与后端分支。DeepInfer 已串接所选 token 的 mHC/Attention/MoE、最终输出、普通采样和下一轮输入，head系数已补SM100 prenorm的TF32/FP32类型与split归约、独立sigmoid+epsilon、按路序FP32混合及BF16写回；所选完整词表 DSpark 的 proposal、概率接受/修正与 KV 有效范围已有算例；动态预算已补 confidence 估计、CPU 选总额与 ZOS 最新分配、耗时更新及缩短验证后的续接；所选 force-topk/SO/EOS 已补词表对齐、语法预演与 q=2/q=4 的采样/停止/cache/payload 算例；EPLB 已补稳定 Decode 的计数/策略/两条迁移和映射切换算例；主模型/DFlash CUDA Graph 已补两类捕获边界、固定地址/输出视图、变长 q/ZOS 与 DFlash 接受起点和 EPLB 映射续接；YoCo 已补共享特征、私有SWA与主/index/top-k映射、Prefill临时复用/compact完整KV、拒绝回退/EOS归还及NORMAL重算抢占守卫；fork/COW已补稳定来源的CPU账本/前缀pin、两类尾块接入/对齐、完整state与字节复制、来源引用转移/event后unpin及在途/版本边界；CP已补mirror/zigzag与rank拼接坐标、完整KV聚合/本地存储、compact/mHC重分布及Decode广播衔接，并补keep>=窗口+回退约束；BucketBuffer已补原生all-gather三拓扑、NVLink CE与信号、单次wait当前流/跨节点epilogue、输入引用及session消费者到覆盖依赖，附CPU存储/依赖图和跨流反例；CP/DP/EP已补连续CP/列DP/连续EP映射、跨engine专家服务和源三元组回源、NORMAL投票/placeholder及Decode完整行副本，附四rank A/B算例与E8副本分流；Mega已补所选SM100 BF16 warp流水、L1/L2 ring代际/局部SMEM与TMEM、scheduler warmup及host容量、full-pool身份、grid-ready/cleanup/PDL与共享backing的正常跨launch边界，FP8已续核shared/routed发布与shared完整计数依赖、packed UE8M0的primary/shared/ring坐标与重算、权重PyTorch预转换、TMA/UTCCP/MMA的SF消费和host固定/每stage预算，附一波阈值、地址探针与非对称store的5/6级算术；FP4已续核真实HF直接复制、int8打包/同行scale、逻辑K与压缩字节stride、ALIGN16B的16值载荷+padding、E2M1和交换后的operand/SF、K32选择及SMEM/expect_tx分账，官方CUDA13.0.2归档和概念CPU例核存储契约；已补FP32累加器到BF16 gate/up、clamp后扩宽、exp/rcp模板分支与DeepJIT全局fast-math区别、FP32逐次乘法和amax/SF/E4M3、BF16 slot/归约边界；A5给定累加器参考及附近舍入/中点/scale切换/额外BF16反例已核，人工ULP不冒充GPU误差；已续核GEMM2的输入/权重误差分解、完整K累加到专家BF16 slot与固定shared/routed顺序的FP32归约，A5无新增slot/求和误差但独立探针可触发，已续核DeepEP分段owner/域部分和及最高top-k lane去重、最终bias优先与多次归约选项，保留out_acc的初始化可达性、SM100自定义BF16乘积/TMA加法和BF16可选cuBLASLt参数；A5固定贡献三路一致，独立探针可因部分和先舍入而不同，也可因抵消重排改善。BF16 shared后端已补分派与SM预留、C/D/alpha-beta/列主序和cuBLASLt heuristic/workspace，发现pin的BF16+FAST_TF32请求未列于CUDA13.0.2支持表且失败不回退；后续先在目标安装版本分别确认descriptor/查询返回码、候选state、matmul返回与stream完成，再在匹配SM100条件下对齐GEMM1累加器、非线性、q/SF、GEMM2 FP32、BF16 slot和combine的设备基线与编译产物，区分上游量化、累加、近似和再量化；静态继续阅读不能替代该验证；完整量化来源、其他FP4指令族、locality/work-stealing及全部形状/异常/真实并发仍未全核；NCCL/驱动内部、注册拓扑/销毁和错误恢复、任意跨流复用仍未全核；Engram已补BF16查表/主干接入、ZOS历史、正常同流跨fetch/串行Graph依赖及FP8表scale从HF加载、打包/分发到对齐取回与SM100投影消费的全链，区分普通scale表示转换、未知checkpoint量化生产与GEMM/BF16舍入，并核d%256约束及新数据/旧scale错配；任意跨流/销毁/恢复仍待核；head已补固定参数的同token BF16参考与系数/部分和/次序反例，后续静态优先核CP>1时Engram查询/返回行与mirror/zigzag、YoCo compact边界的衔接，避免从CP=1和单独CP页推定组合已覆盖；head具体编译指令、TF32/近似函数及设备误差仍不由教学算术推定。EPLB 强制 Prefill/跨阶段、golden override、SO trigger/bound、CP>1 与抢占时序按使用需要补，不从所选路径推定全部组合已覆盖。编译、模型质量和设备性能由具体应用任务验证，结果与静态分析分别记录。

4. **把 Strata 数值参考接到匹配的设备证据。** 0.2.7.1 已补 Spark/Mac 的容量与执行连接，统一内存的文件页和设备副本、模型路由近似分别保留。新增路径的下一项应固定发布二进制、模型包与驻留/开关，核阶段输出并分测 Prefill、收尾和 Decode；先确认 Spark 的实际副本占用及 Mac 的线程差异，不能仅凭指南推定。 Q2_0 已沿布局样例、AVX2/CUDA 源码和构造块串接到汇合，格式、激活网格、路径舍入与尾部跳过已分开。下一项优先在应用或实验工程取得匹配权重和编译产物，比较相同输入的激活码/尺度、gate/up、SwiGLU、down 与汇合阶段值，确认设备指数近似、乘加收缩及路径差异。继续读静态代码不能代替这项验证；其他格式与后端按具体理解缺口展开。

5. **对齐 TensorFold 的实际策略与计时范围。** 已用与 vLLM 的固定路径对照，补清真实请求行/候选行、有效产出、状态维护及异步计数修正的成本关系。下一项是固定一条 TensorFold 调度配置，把深度/复制候选选择接到每轮计时范围，并核双方是否支持可比的模型、量化和 MTP 组合；取得匹配设备后再测贡献与并发曲线。三位原学生继续只听讲提问，已补权重块复用、局部重放与 GPU 动态参数，学生反馈不代替数值或性能证据。

主线覆盖、缺口或优先方向发生实质变化时，更新本页；资料状态见[研读目录](wiki/READING.md)，实际变动见[维护记录](wiki/LOG.md)。
