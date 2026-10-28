---
title: Strata 的 Qwen 推理：专家副本、CPU/GPU 分工与状态续接
type: implementation
tags:
  - inference
  - moe
  - memory
  - kv-cache
sources:
  - raw/repositories/2026-10-25/strata
updated: 2026-10-25
---

# Strata 的 Qwen 推理：专家副本、CPU/GPU 分工与状态续接

Strata 的 Qwen 主线让 GPU 保存每个 token 都要用的主干权重、请求状态和一部分热点专家。其余被选专家可由 CPU 读取 RAM 权重计算，也可按配额临时交给 GPU；开启末节的专家跳过近似时，还可能省略部分贡献。这样，大模型全部专家的容量可以超过显存；代价是推理速度还受 RAM 带宽、CPU 专家计算、PCIe 传输和专家命中率影响。Prefill（处理提示输入）会把多个 token 按专家分组，更多地在 GPU 上批量计算；decode（逐步生成）则用较小的验证窗口，让 GPU 与 CPU 并行完成同一层的不同专家。

本页依据 Strata `v0.2.4`、commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`，核读根 `src/core/`、`src/program/generate.cpp` 和 `src/prefill/` 中所述路径。示例模型为 Qwen3.8-Flash-Next：48 层、每层 512 个路由专家、每 token 在各层选 10 个；每四层有一层 QSA（本模型的稀疏 Attention），其余为 Gated DeltaNet（GDN）混合器。剪枝模型的专家数等字段由模型元数据另定，不能把这些结构参数套到所有包。（`include/strata/core/geometry.hpp:23–67`。）

框架入口见 [Strata 推理执行](strata-inference-execution.md)。MoE 的路由与加权基础见 [MoE 与路由](../fundamentals/model/mixture-of-experts-and-routing.md)。这里沿模型文件、专家副本、层内计算和请求状态说明实际衔接。

0.2.7.1 的 [统一内存与路由取舍](strata-unified-memory-and-routing.md)补充 Spark 的文件映射/GPU cache、ARM 回退、小显存驻留偏置路由与多卡长 Prefill 入口。以下流程保留 0.2.4 依据，不能把新版改变专家选集的默认归为单纯权重搬运。

## 1. 模型在磁盘、RAM 和 VRAM 中分别保存什么

磁盘上的 GGUF 是模型来源，运行时不会因为某个专家进入 VRAM 就删除对应文件。Strata 准备出的包还保存加载所需的索引和部分权重。对当前 native 包，`tools/iq_pack.py` 保留量化张量原有的 GGUF blocks，生成 `index.txt`、`dense.bin` 和 `native_experts.txt`；`experts.bin` 可以省略，专家的 gate、up、down 三份切片直接从 GGUF 定位。`--compat-bf16` 对部分小投影的转换另有舍入，不能把整个打包过程都叫作无损转换。（`tools/iq_pack.py:1–38`。）

运行时采用哪种 RAM 策略，决定专家副本怎样分布：

| 模式 | RAM 中的专家 | VRAM 中的专家 | 磁盘何时参与专家读取 |
| --- | --- | --- | --- |
| 普通 arena | 启动时读入全部专家；按条件注册部分或全部页，供直接传输 | 再复制一部分热点专家 | 主要在启动读取；之后 CPU 可以直接使用 arena |
| `--mmap-experts` | 建立文件映射，实际驻留由 OS 文件缓存及内存压力决定 | 保留热点副本 | 所需页不在 RAM 时，映射访问或文件读取要取得磁盘字节 |
| mmap 加 resident RAM | 显式保留 GPU 未覆盖的专家；预算不足时优先保留其中热点 | 保留热点副本 | RAM 与 GPU 都未覆盖的专家仍从文件取得 |

普通模式确实会重复保存一部分权重：**磁盘完整来源 + RAM 全专家 + VRAM 热点专家**。CPU 算未命中时使用 RAM 字节，GPU 算命中时使用 VRAM 字节。RAM 注册为 page-locked memory 的作用，是让 GPU 或 DMA 稳定访问这些主机页；“RAM 中有全部专家”和“全部专家页都成功注册”是两个条件。（`src/core/expert_source.cpp:ArenaExpertSource::open`，5680–5702、5795–5815、5880–5925；`include/strata/core/expert_source.hpp:ExpertSource::pinned/device_alias`。）

低 RAM 的 resident 模式尽量避免重复保存 GPU 已有的专家，所以它通常保存 GPU 缓存的补集。Prefill 又可能临时借走一部分 GPU 专家槽，启动规划会在预算允许时额外保留这些槽原专家的 RAM 副本。预算不能覆盖全部补集时，剩余专家仍保留文件回退；不能由“启用 resident”推出生成过程完全不读磁盘。（`src/program/generate.cpp:8175–8247`；`src/core/expert_source.cpp:FileExpertSource::pin_cache_complement`。）

Qwen 这条主线还有一个与专家不同的磁盘对象：PLE 的 n-gram 表。GPU 在特定层执行 PLE 模块，CPU 根据当前 token 和前两个 token 确定所需表行，从 GGUF 读取或从所选 RAM/映射方式取得这些行，再供 GPU 使用。因此，即使全部专家在 RAM，SSD 仍可能参与 PLE 读取。（`docs/DETAILS.md:2286–2309`；`src/core/verify.cpp:2897–2906、3084–3090`。）

## 2. 从 GGUF 到可执行的 Session

加载器先建立权重视图，再为序列建立状态。`WeightTable` 按包的 `index.txt` 把权重定位到设备 arena；`NativeDense` 将由 GGUF 原格式承担的投影接入同一张表。专家布局则由 `expert_layout_load` 先行检查，包括每层格式、blob 大小和 GPU kernel 支持情况。这里的 blob 是一个专家的 gate/up/down 字节集合，native 包的 blob 大小可以逐层不同。（`src/program/generate.cpp:3458–3485、3851–3917`。）

随后，启动代码按上下文上限计算 `session_bytes`，分配设备内存并调用 `session_init` 划分状态。`SessionState` 保存 QSA 的 KV 和 indexer、各 GDN 层的递归与卷积状态、PLE 历史、残差及临时计算空间。权重可以在请求间共用，序列状态则描述“这份历史已经算到哪里”，不能交给另一段无关文本直接沿用。（`include/strata/core/session.hpp:29–108`；`src/core/session.cpp:56–131`。）

专家缓存的容量是在主干权重、序列状态及必要保留空间之外计算的。给定 `--expert-profile` 时，缓存按预先统计的路由热度顺序填入专家；源码逐个调用 `admit → blob_stable → fill_slot_blocking`，再回读一个槽核对字节。profile 提供初始排列，不表示之后的所有请求都只使用这些专家。（`src/program/generate.cpp:4414–4456、6309–6395、6450–6502`。）

源码中的“plan”需要按对象区分：打包索引描述权重在哪里；prefill plan 描述 chunk 大小和临时借用多少槽；decode 的 `GpuPlanSink` 则描述这一层、这个窗口的专家由谁算以及结果放到哪行。它们共同影响执行，但不是一份从 GGUF 生成、此后永远不变的全模型执行计划。

## 3. 同一层的 CPU 和 GPU 怎样接上

先看 decode 验证窗口中的一层。GPU 读取残差，完成 GDN 或 QSA 混合器以及 FFN 前的归一化，再执行 router，得到每个 token 的 10 个专家 ID 和路由权重。router 的结果决定要读哪些专家；缓存表只决定这些专家到哪里计算。（`src/core/layer.cpp:block_layer_pre`，1459–1573；`src/core/verify.cpp:1943–2008`。）

CPU 需要的主要输入是一行归一化激活和专家 ID。`Verifier::init` 分配 GPU 可映射的 pinned host buffers：`h_x_` 保存 FP32 激活，`h_ids_` 保存路由 ID，`h_ymiss_` 保存 CPU 输出。GPU 的 `doorbell_publish_res` 将所需输入写到这些主机页，再发布序号；CPU 看见相应层的序号后才使用输入。它不是让 CPU 直接读取 GPU 私有显存地址。（`src/core/verify.cpp:775–783、1993–2008、2990–3059`。）

`expert_pool_dispatch_multi` 对窗口内的专家去重，并建立本层分工：

1. 查 `host_res[layer, expert]`。有槽号的专家交给 GPU，计划记录槽中权重地址、输入 token 行和目标输出行。
2. 先排除按末节规则跳过的未命中专家，再按 PCIe 配额选择一部分；只有来源页满足 pinned 条件才接入这条分支。仍需计算的其余专家交给 CPU 专家线程池。
3. 先发布 GPU 计划并安排 PCIe 字节传输，再运行 CPU 工作。一个专家若被多个 token 选中，会形成一个多 token job，重复使用同一份专家权重。

GPU 缓存命中直接读 VRAM。PCIe 分支可以把专家复制到临时设备 staging，也可以按 `pcie_mode` 从映射的主机地址读取或用 kernel 取到 staging。CPU 分支在原有 RAM 专家上计算，不必先把这些权重上传。两路专家输出都按 router 的原始位置保存，因此最后仍能和对应路由权重相乘。（`src/core/expert_source.cpp:4827–4961、5076–5125、5175–5179`；`src/core/verify.cpp:2126–2166`。）

CPU 与 GPU 可以重叠工作，但下一步合并必须等两路结果就绪。窗口图先等 GPU 计划，再算命中专家；PCIe 专家另等来源就绪的标志。CPU 算完把向量写入 `h_ymiss_`，主机发布完成标志，GPU 才从映射页取得 CPU 输出行。随后 GPU 把命中与未命中输出放回相应行，按 router 权重求和，并加入 shared expert 的贡献，产出本层 FFN 结果。shared expert 也是 GPU 工作，有独立流时还需等待它的完成事件。（`src/core/verify.cpp:2118–2198、3052–3095`。）

可用教学例理解传输量：在不跳过专家贡献的分派中，假设一个 token 选中 10 个专家，其中 6 个在 GPU 缓存、1 个走 PCIe、3 个由 CPU 计算。GPU 发布一行 FFN 输入和 10 个 ID，CPU 用这行输入分别算 3 个专家；GPU 同时算自己的 7 个专家。CPU 回传 3 行专家输出后，GPU 按各自路由权重合并 10 行。这里的数字只说明分工，不是模型实测命中率。

如果本阶段全部专家都驻留 VRAM，验证器可切到设备侧生成计划的图，省去逐层 CPU doorbell。临时借槽或替换使专家变为未驻留时，代码重新选择需要主机服务的图。因此“全 GPU 图”依赖当前驻留状态，不能只按启动时是否全命中决定。（`src/core/verify.cpp:Verifier::refresh_ar`，2435–2451。）

## 4. Prefill 临时上传的专家会不会留下

Prefill 的目标是把提示文本变成 decode 能继续使用的序列状态。`Prefill::run` 按 chunk 处理 token，每层把选到同一专家的 token 分组，让 GPU 用矩阵乘法完成一组输入。原已驻留的专家直接从缓存取字节，未驻留的专家则经过可复用 ring 上传。部分配置还允许 CPU 分担 streamed 专家，不能把“prefill”理解成所有配置都纯 GPU。（`include/strata/prefill/prefill.hpp:1–8、30–40`。）

短 prompt 片段也可以走验证窗口：输入仍是已知 prompt token，所有输入都提交，输出采样可以关闭。这样不用为几行输入启动 batched 路径并借槽、回填；一份请求可以让长正文走 batched prefill，短新增消息或 assistant header 走窗口。这里的 prefill/decode 是工作目的，`Prefill` 与 `Verifier` 才是具体执行器，两者并不严格一一对应。（`src/program/generate.cpp:13055–13077、13219–13247`。）

ring 的槽是传输和计算的临时空间。`stage_one` 先等该槽上次计算的 `used` 事件，再从 pinned arena 直接 DMA；来源未 pinned 时，先由 stager 放到 pinned buffer。复制完成记录 `copied`，计算流等该事件后使用专家；使用完成再发布槽可复用的事件。于是 GPU 可以算前一个专家，同时复制后面的专家，但不能在计算尚未读完时覆盖同一槽。（`src/prefill/prefill.cpp:4444–4470、4684–4744`。）

**临时 ring 上传不会自动把专家登记到 decode cache。** Prefill 读取 cache 的已有驻留关系，却不把每次 streamed 专家都 `admit` 成长期缓存。一次长 prompt 可能上传很多专家，ring 仍会循环复用，最后的驻留列表也不会因此变成“prompt 最后碰到的专家”。

Prefill 还可能临时借用缓存尾部作为自己的缓冲区，以免为两个阶段同时预留大块显存。借出前，驱动保存 `(expert, slot)` 关系，将这些专家在 `host_res` 标为未驻留，再让 `Prefill::relayout` 使用那片地址。Prompt 读完、或准备回到验证窗口之前，驱动把**原专家复制回原槽**，等待复制完成，再恢复和发布驻留表。这个恢复动作不是依据 prompt 路由重选热点。（`src/program/generate.cpp:13255–13296、13333–13406`。）

有并发 batch slot 在 prompt chunk 之间 decode 时，可能暂时使用借槽后的较小缓存。被借走的专家在表中已经标为 missing，这些窗口便走 CPU 等未驻留分支，不会把 prompt 缓冲区误读为专家权重。（`src/program/generate.cpp:13416–13420`。）

## 5. 长期缓存何时替换专家

长期专家替换由单独的 adaptive tier 完成。Decode 分发会给本层路由专家的 `usage` 加计数；达到配置的窗口间隔后，驱动在每层寻找较热的未驻留专家与较冷的驻留专家。候选计数至少为 2，且收益超过 `adapt_min_gain`，才进入替换列表；列表按收益排序，并受每轮最大替换数限制。计数随后乘 `adapt_decay`，让近期对话逐渐改变热度。（`src/core/expert_source.cpp:4824–4826`；`src/program/generate.cpp:10302–10328、10446–10460`。）

替换权重需要时间，驻留表不能提前承诺它已经可用。通常流程是先把旧专家标为未驻留，将新专家复制到旧槽，登记 pending；等复制事件完成，`apply_pending` 才把新专家的槽号写入主机表并同步设备表。复制期间如果又路由到旧专家，分发按未驻留处理。resident RAM 模式还要把被逐出的专家接回 RAM，使 RAM 与 VRAM 的补集关系继续成立。（`src/program/generate.cpp:10169–10197、10345–10412`。）

可选异步和流水分支会改变替换推进的时机，并增加对在途窗口的等待约束；它们没有改变“权重尚未可读，就不能让窗口使用这个槽”的要求。Prefill 借槽、按热度替换、PCIe 临时 offload 是三件不同的事：前者恢复原槽，第二种改变长期驻留，第三种服务当前窗口而不必改变缓存身份。

## 6. Prefill 留下什么，下一轮请求又复用什么

模型数值状态由 C++ 引擎的 `SessionState` 持有。Prefill 完成的工作包括：推进 GDN 递归和卷积历史、写入 QSA KV 与 indexer 状态、推进 PLE 历史。Decode 使用相同状态继续前向。保存文本或 token ID 只能说明历史内容，不能替代这些已经计算的数值。（`include/strata/core/session.hpp:29–88`；`include/strata/prefill/prefill.hpp:3–8`。）

对于下一轮对话，serve 驱动比较当前 live 序列与已有 checkpoint，选择输入能够匹配的最长前缀。匹配还检查图像身份和 steering/control-vector 模式；没有命中就 `session_zero` 从头计算，有命中则从对应长度继续。批处理的 idle slot 和停放到 RAM 的 conversation 也可提供恢复来源。（`src/program/generate.cpp:12587–12645、12951–13045`；`include/strata/core/conversation_cache.hpp:1–2`。）

同一 live session 内的 checkpoint 主要保存**不能靠退回长度恢复的运行态**：GDN 递归及卷积、PLE 历史、indexer 尾部与块位置；对应前缀的完整 KV 仍在原 session 的池中，所以每个 checkpoint 不复制一次全 KV。恢复时复制这些运行态，并按 checkpoint token 重建 PLE 的前两个 token。（`src/core/conversation_state.cpp:165–215`。）

停放一整段 conversation 则不同：原 session 可能要计算别的文本，所以 `SavedConversation` 还保存 QSA KV、已完成的 indexer rows、运行态和 checkpoints；有 MTP（模型自带的多 token 预测层）时还要保存其草稿 KV。对 KV streaming，快照读取的是主机中权威 KV 池，不是可被替换的 GPU resident slots。恢复有兼容性预检查，传输失败后不能继续使用半恢复状态。（`include/strata/core/conversation_cache.hpp:55–63、158–168`；`include/strata/core/conversation_snapshot.hpp:97–120`。）

因此，专家缓存复用的是**模型权重**，前缀/对话复用的是**某段历史的计算状态**。在不启用专家跳过的分派中，热点专家未命中主要改变本次贡献由谁产生及怎样读取权重；前缀未命中则需要重做对应 token 的模型前向。两者节约的工作不同，也由不同表和对象管理。

## 7. 验证窗口怎样产生输出并推进状态

推测解码把最后一个待处理 token 和若干草稿组成窗口：`window[0]=x`，后面由 MTP、后缀查找等来源给出。`Verifier::run` 一次经过全模型，为每个位置算下一 token 的输出；窗口内共享专家权重读取，CPU 也将同一专家的多个 token 合并成 job。MTP 提高每次主模型遍历可能接受的 token 数，但主模型仍要验证草稿。（`src/program/generate.cpp:16591–16609`；`include/strata/core/verify.hpp:3–18`。）

普通离线调用会先让 batched prefill 处理前 `n_prompt-1` 个 token，留下最后一个 prompt token 作为首个窗口的输入。该窗口用此前留下的 KV、递归状态等处理末 token，产出第一个回答 token。这让 prompt 与 decode 的交界落实到同一条“消费输入，再算下一 token”的链上；serve 的合并 prompt 窗口还有对应的提交分支。（`src/program/generate.cpp:15711、15816、15851–15855、15089–15145、16649–16653`。）

先看未遇 EOS 或输出预算截断的普通匹配路径：从头比较 `window[a+1]` 与 `out[a]`，直到首次不匹配。然后 `commit(a+1)` 固化已处理输入及其接受前缀，输出 `out[0..a]`；最后一个输出成为下一轮输入，尚未计入目标模型已消费的历史。若只统计回答中的 token，累计输出数可以比已作为目标输入消费的回答 token 数多一；本窗口提交的输入数与返回的输出数仍均为 `a+1`，只是位置错开一位。遇停止或长度限制时，实际输出可提前结束，不能继续套用两者数量相等的关系。（`src/program/generate.cpp:15089–15145、16646–16685`。）

窗口可以暂写草稿位置的 KV，但 GDN、PLE 和 indexer 的运行态只按接受长度提交；拒绝部分的 KV 位置会在后续处理时重写。`commit` 可以在同一流异步排队，checkpoint、prefill 或其他流要读取状态之前调用 `wait_commit`。随机采样还可选择基于草稿概率的拒绝采样分支，不能把所有请求都概括成 greedy token 的逐项比较。（`include/strata/core/verify.hpp:13–18、148–157、254–260`；`src/core/verify.cpp:3382–3438`。）

## 8. 哪些速度选择会改变数值

权重放置和计算分工需要分别判断。相同量化专家在 CPU 单 token、多 token kernel 或 GPU kernel 中，舍入可能不同；自适应缓存和 PCIe 配额又会改变本次使用哪条计算路径。上游提供固定某些分派的复现选项，也明确记载多次生成可能因此产生不同答案。因此，早期源码注释中的 `BIT FOR BIT` 不能用作所有默认配置的统一保证。（`docs/DETAILS.md:100–117`。）

本版本 serve 还有明确的近似：CUDA 及所选 HIP 条件下，`STRATA_ROUTE_TAIL_SKIP=7` 默认允许跳过窗口内始终落在较低路由排名的未命中专家，不计算该贡献，也不重新归一化其余权重。高缓存比例、NVFP4 等条件另有默认门控；设为 `0` 可关闭。该近似位于专家分发，验证草稿的主模型本身也使用它，不能用“草稿全部经过验证”推出与关闭近似时输出相同。（`src/program/generate.cpp:9980–10026`；`src/core/expert_source.cpp:4854–4875、5076–5079`。）

[Q2_0 专家数值链](strata-q2-expert-numerics.md)进一步固定一个布局样例和 CPU AVX2 / CUDA 分支，解释 18B 权重块、两侧激活量化、整数部分和、FP32 SwiGLU/down 与路由汇合。它区分固定格式、运行路径和贡献跳过的比较基准；构造块的算术参考不冒充真实模型或设备数值。

本页说明固定版本的静态连接和关键条件，未运行模型或测量性能；没有把多 GPU、SYCL、Metal、全部模型家族或所有可选 kernel 当成已核范围。小显存可执行的原因已经落实到权重和状态分配，但某台 PC 的可用上下文、吞吐和输出差异仍需按其模型包与实际配置测量。

## 来源身份

- Niko1221/Strata，`v0.2.4`，commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`；`https://github.com/Niko1221/Strata/tree/96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`。
