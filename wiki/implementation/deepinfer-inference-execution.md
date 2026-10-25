---
title: DeepInfer 推理执行：请求调度、异步解码与低精度状态
type: implementation
tags:
  - inference
  - serving
  - kv-cache
  - expert-parallelism
  - fp8
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-26
---

# DeepInfer 推理执行：请求调度、异步解码与低精度状态

DeepInfer 将请求调度、DeepSeek 模型前向、历史状态、推测解码和采样组织成一套推理引擎。它的作用是让多条生成请求持续使用设备：CPU 安排本轮工作，设备计算模型，采样结果再推进请求；多卡上的 attention、专家计算和通信也必须按同一轮执行。

本页固定官方 commit `8b16149741a4935e1dec8cea27853f273b374c5b`，贯通离线请求到输出的主线，并核对异步 decode、所选调度分支、缓存格式及 MoE 调用端。先理解模型怎样用 PyTorch 组织权重、decoder 和专用算子，可从[DeepSeek-V4.1 模型实现](deepseek-v41-model-implementation.md)开始。README 列出的支持模型为 DeepSeek-V4.1-Flash，支持硬件为 NVIDIA SM100 与 Huawei Ascend 950；这是该发布版本的声明。本轮未安装、编译或运行模型，也未将附带子模块完整保存当作其设备实现已研读。

开源范围需要先明确：`LLM` 提供离线批量推理，`LLMEngine` 没有随本次发布提供在线服务包装。README 还把完整 KV cache 系统、视觉编码／Prefill／Decode 分离部署及 Prefill/Decode 副本间负载均衡列为服务侧缺项。这与源码已有设备缓存、块管理器和阶段接口并不矛盾：保存一次前向所需的历史，与跨实例管理和交接历史，是不同职责。（根 README；`deepinfer/engine/llm_engine.py:LLMEngine`、`init_pd_split`、缓存保存相关扩展方法。）

Engram可选分支从局部token历史查固定参数表，在mHC post与pre之间门控写入主干；[Engram执行](deepinfer-engram-execution.md)补充跨rank取表、逐层等待与ZOS有效历史，不将其视为Attention KV。

## 1. 一条请求由哪些组件推进

Prefill 处理提示词并建立历史状态，Decode 在已有历史上继续生成；这些阶段与 KV 的基础关系见[自回归推理](../fundamentals/model/transformer-autoregressive-inference.md)。DeepInfer 的离线入口沿下面的职责链工作：

```mermaid
flowchart LR
    A[文本或 token ID] --> B[LLM：加入请求]
    B --> C[LLMEngine：驱动 step]
    C --> D[C++ Scheduler：选请求和 token 工作量]
    D --> E[Worker 与 ModelRunner：构造输入并提交前向]
    E --> F[模型、历史缓存与采样]
    F --> G[后处理：提交 token 和请求状态]
    G --> C
    G --> H[结束请求并返回结果]
```

| 组件 | 自己管理什么 | 交给下一环节什么 |
| --- | --- | --- |
| `LLM` | 调用者输入、每条请求的采样参数、结果顺序 | token ID 与请求参数；最后返回文本或逐 token 输出对象 |
| `LLMEngine` | 引擎配置、请求入口、worker、状态与资源生命周期 | 调度结果、序列元数据，以及 worker 的后处理回调 |
| C++ `Scheduler` | waiting/running 等队列、请求进度、块与状态槽的分配、每轮工作量 | 选中的请求、每条请求的 query 长度、历史长度、块表及本轮阶段 |
| `Worker` | 前向、采样与前后两轮结果之间的时间关系 | 本轮设备任务及已经完成、可交付的输出 |
| `ModelRunner` | 前向输入、采样输入、CUDA Graph 或普通前向入口 | 模型输出及采样结果；不自行决定哪些请求应进入队列 |
| 模型与底层算子 | embedding、decoder 层、attention、MoE 和采样计算 | 隐藏状态、更新后的设备历史、候选与最终采样 token |

`LLM.generate` 逐条加入输入，再循环调用引擎。字符串由 tokenizer 编码，已有 token ID 转为 `np.int32`；每条请求的 `SamplingParams` 会深拷贝，避免共享参数对象时相互修改。默认 `decode_sequence=True` 时返回解码文本；关闭时保留逐 token 的 `RequestOutput`。（`deepinfer/entrypoints/llm.py:generate/_add_request/_run_engine`。）

输入先转成 `Sequence` 并入队，不会在 `add_request` 内直接执行完整生成。引擎初始化则先建立 worker、加载模型、测量内存并分配缓存，再建立调度器。因而“请求已加入”“缓存槽已预留”“模型已计算”“输出已提交”是四种不同进度。（`deepinfer/engine/llm_engine.py:__init__/_init_cache/add_request/step`。）

## 2. 调度器先统一阶段，再决定本轮算多少

该版本有 `NORMAL`、`PROMPT`、`COMPLETION` 三种引擎模式。`PROMPT` 只调度 Prefill，`COMPLETION` 只调度 Decode；`NORMAL` 在两种阶段之间选择。一轮的 `SchedulerOutputs.prompt_run` 为整批指定阶段，不能将它描述成现代引擎中任意混合 Prefill 与 Decode token 的调度。（`csrc/engine/scheduler.hpp:Scheduler::_schedule`。）

`NORMAL` 的阶段选择需要 DP 组内统一。在指定 Decode 间隔，调度器检查本 rank 是否有可调度的 waiting 请求、缓存使用是否允许 Prefill，再以组内归约投票：ALL 尝试点要求所有 rank 都想做 Prefill，ANY 尝试点允许任一 rank 发起。两种尝试点分别减少其他 rank 空跑和避免少数 rank 的新请求一直等待。接着还有一次投票，确认至少一个 rank 真正排出了工作；全组都排不出时转回 Decode，已有 rank 排出时其余 rank 可返回空 Prefill 批次陪跑。这里的 DP 是 attention 请求分工的一部分，并不表示各 rank 完全独立执行。

Prefill 从 waiting 队列取可调度请求，同时检查长度、请求槽、缓存块、总 query token 及历史长度预算。开启 chunked prefill 时，长提示分块推进；图像边界还会约束分块位置。中间 chunk 不意味着已经生成一个可交付 token，后处理会区分提示尚未算完和进入采样的情况。（`scheduler.hpp:_schedule_prefill/_adjust_chunk_size/process_outputs`。）

Decode 从已准备好的请求中接纳工作，预留未来写入空间；空间不足时可抢占请求。普通引擎可将请求重置后重新 Prefill，部分配置或结构化输出状态则会使请求停止。`COMPLETION` 模式没有 Prefill 通道，因此构造时要求开启抢占即停止。调度器随后决定每条请求的 `seqlen_q`；启用推测解码时，一条请求可贡献“一个基础位置加若干候选验证位置”，所以请求数不等于本轮 token 行数。（`scheduler.hpp:_schedule_decode/_preempt`。）

分页、引用计数和批量的通用关系见[服务内存与批处理](serving-memory-and-batching.md)；上面的组内投票和每轮阶段限制是本固定实现的具体选择。

## 3. 异步 Decode 为什么允许 CPU 进度落后一轮

普通逐轮执行容易形成一段等待：设备算完并采样，CPU 收回结果、更新序列，再准备下一轮。DeepInfer 的 Zero-overhead Scheduling（ZOS，异步调度）将 Decode 的 CPU 后处理推迟一轮，让它与下一轮设备前向重叠。“zero-overhead”是实现名称，源码中的 event 等待和 CPU 工作仍然存在，不能解释为任何负载下调度耗时都为零。

`Worker.execute_model_step` 的实际顺序是：

1. 准备并提交当前轮主模型前向。
2. 等待上一轮采样完成，处理上一轮输出。
3. 准备并提交当前轮采样。
4. 若当前是 Prefill 或关闭 ZOS，当轮完成后处理；否则把当前 `WorkerStepState` 保留到下一轮。

这里“提交当前前向”不等于 CPU 等待当前前向结束。`ModelRunner.execute_main_model` 在禁止 CUDA 同步的区段内选择普通前向或 graph replay，随后 CPU 可以进入上一轮后处理。关闭 ZOS 时没有这套跨轮延后；Prefill 也不会沿用 Decode 的延后交付方式。（`deepinfer/worker/worker.py:execute_model_step/_post_process_step`；`model_runner.py:execute_main_model/execute_sample`。）

困难在于：下一轮调度发生时，上一轮哪些候选被接受，可能还没有写回 CPU 的请求对象。实现没有直接信任旧计数，而是保留设备采样结果，并建立跨批次映射：

| 状态 | 为什么需要 | 谁使用它 |
| --- | --- | --- |
| `remap[i]` | 当前第 i 条请求未必仍是上一轮的第 i 条；新请求记为 `-1` | 按 `seq_id` 匹配，再定位上一轮的设备输出 |
| 上一轮 sampled/predict token | CPU token 列表可能尚未更新 | 在 GPU 构造当前输入，避免等待 token 先回到 CPU |
| 上一轮接受数 | 预留的候选位置不一定都有效 | 修正当前历史长度，排除未接受的候选 |
| `seqlens_q/seqlens_k` | 当前实际验证长度与可读历史可能不同于 CPU 的初始计划 | 输入准备、位置计算和 attention 元数据 |

`csrc/engine/zos.cpp:prepare_zos_inputs` 生成映射和 pinned CPU 长度，`Worker._correct_seqlens_qk` 提交设备修正，`input_metadata/prepare_tensor_input_zos.py` 使用 `gather_input_ids_zos` 从上一轮设备结果构造输入。有交集的旧请求与新加入请求分别处理；不能用“批次位置没变”的假设代替映射。

普通单 token Decode 的模型末尾、有效采样行、过滤与选择，以及输出已提交但自身 KV 要到下一轮才生成的数值过程，见[最终输出与采样](deepinfer-output-and-sampling.md)。该页还区分逻辑依赖和 ZOS 下 CPU 提交可延后的执行日程。

[主模型与 DFlash CUDA Graph](deepinfer-cuda-graph-execution.md)进一步沿 A/B 的 `[3,2]→[2,3]` 解释固定地址输入、8 行主图 padding、采样前 q 回传和 DFlash 起点更新。主图捕获前向及 DFlash main KV 写入，主验证采样在图外；DFlash 图包含自己的候选采样/pool 写入。EPLB 在两图外按依赖原地更新，后续 gate 从同一地址读新映射；两图不是整个服务循环的一张图。

这套重叠也改变了资源释放时间。`SequenceMetadata` 和采样状态需要活到下一轮后处理；输出池对象不能在调用者读取前回收。`LLM._run_engine` 会克隆输出，`DeferredRelease` 延后一轮归还相关资源。即使调度器已无未完成请求，离线循环仍调用 `flush_inflight_reqs` 收尾，否则最后一轮可能仍在设备或延后状态中。（`worker/zos_status.py:WorkerStepState`；`engine/llm_engine.py:DeferredRelease/flush_inflight_reqs`；`entrypoints/llm.py:_run_engine`。）

## 4. 推测解码同时改变计算量和状态提交

推测解码先生成候选，再让主模型验证。接受多个候选时，一轮可推进多个输出位置；候选被拒绝时，为它们预留和计算过的位置不能直接成为下一轮有效历史。该版本将 DSpark 接入 `DFlash`/MTP 相关模型与采样接口。已核所选完整词表路径的成块 draft、Markov 校正、proposal pool、P/Q 比值接受、带 penalty 的拒绝修正及连续前缀；具体公式、三候选算例和主模型/DFlash 缓存修正见[DSpark 推测解码](deepinfer-dspark-speculative-decoding.md)。本节继续承接预算与异步调度，不把所选路径推广到全部采样组合。

`MTPVarlen.schedule` 不只按固定 draft 长度运行。存在 Decode 性能曲线时，它枚举验证 token 数量，比较“预计可推进的 token 数／预计本轮耗时”。预计耗时包含启动测得的 graph 曲线、后续前向时间修正和采样时间估计；预计收益由基础位置与候选置信估计组成。因此，多验证一个候选只有在预计收益能抵偿更大计算批次时才值得。（`csrc/engine/mtp_varlen.hpp:MTPVarlen::schedule/update_runtime`。）

实现还区分“决定整个 batch 的总 query 预算”和“把预算分给当前各请求”：CPU 以 t−2 轮置信信息选总预算，逐请求分配则尽量使用 t−1 轮信息；ZOS 下 CPU 结果未处理时，由设备重分各请求长度而保持总额不变。confidence 要先累乘成前缀收益，真实接受仍由 P/Q 验证决定。两请求 `[3,2]→[2,3]` 算例、旧信息的作用、graph 成本、所选 CUDA rank 计数/k 修正设备体和延后 D2H 等待，见[动态候选预算](deepinfer-dynamic-draft-budget.md)；该页不把静态核读称为设备或吞吐实测。（`mtp_varlen.hpp`；`tilelang_ops/cuda/schedule_mtp_varlen.py`；`worker.py:_correct_seqlens_qk/execute_model_step`。）

最终提交由后处理负责：调度器先按工作长度暂时推进缓存计数，再以实际输出和接受数修正，追加已提交 token 并检查停止条件。在途请求若已被抢占并重置，其旧输出会被丢弃，避免旧任务再次推进新一轮请求状态。（`scheduler.hpp:process_outputs`；`llm_engine.py:_process_model_outputs`。）

因此需要同时跟踪三件事：本轮分配了多少验证位置、设备接受了多少候选、请求最终提交了多少输出。只观察某个 `seqlen_q`，不能据此推定生成进度或吞吐。[受约束推测解码](deepinfer-constrained-speculative-decoding.md)进一步核所选 force-topk/SO/EOS 路径：Q 按词表 ID 对齐而不重归一化，SO 在 target 选集前屏蔽，设备 EOS 标记与 CPU 逐 token 停止分开，最终 cache 和 payload 按实际追加数截断。

## 5. 内部缓存已经存在，完整服务缓存仍需另接

引擎内部有两类分配职责：`BlockManager` 管理可用物理 ID，`GPUCacheInterface` 等缓存类提供实际设备张量及每层视图。初始化测量可用内存，再决定块数和状态槽数。缓存也不是每层各自分配一对普通 K/V：当前 V4 实现区分主 attention、稀疏索引、SWA 滑动窗口和压缩状态，还能按跨层映射复用已有缓存。（`engine/llm_engine.py:_init_cache/__init__`；`worker/cache_engine.py:process` 及相关布局类。）

低精度数据还需要尺度。下面只按固定 `cache_common.py` 的格式定义计算一份缓存记录的载荷，属于代码定义上的字节推算：

| 格式对象 | 数据与尺度 | 每记录字节数 |
| --- | --- | ---: |
| `V41_FORMAT`，主/SWA KV | 512 个 E4M3 数值，每 32 个值一个 1 字节 UE8M0 scale | `512 + 512/32 = 528` |
| `V41_FP4_FORMAT`，FP4 主 KV | 512 个 E2M1 数值，每 16 个值一个 1 字节 E4M3 scale | `512/2 + 512/16 = 288` |
| `FP4_INDEX_KV_FORMAT`，索引 KV | 128 个 E2M1 数值，每 32 个值一个 1 字节 UE8M0 scale | `128/2 + 128/32 = 68` |

前两种格式以每 token 的 data+scale 交织存储，index 格式的块级布局另行组织。这些数值不等于一个原始输入 token 在全模型中的缓存成本：还要考虑压缩后的记录数、SWA 窗口、层间共享、状态槽和块内对齐。`cache_engine.py` 的分配会累计这些对象，并处理 32 字节对齐；必须沿实际配置计数，不能只用“KV4”乘元素数。通用预算方法见[KV 对象与粒度](../theory/kv-cache-quantization-objects-and-granularity.md)。（`tilelang_ops/cache_common.py:KVCacheFormat` 及上述三个格式常量；`cache_engine.py:_kv_bytes_per_token/_get_qk_topk_bytes/process`。）

[YoCo 与跨层 KV 生命周期](deepinfer-yoco-kv-lifecycle.md)补充共享特征、私有 SWA 与主/index缓存别名的区别，以及 compact query仍需完整压缩历史的原因。拒绝候选收回有效范围，EOS/所选NORMAL重算抢占再归还request的block/state/MTP槽；跨层alias不产生多份请求所有权，也不要求逐层清空GPU池。

[fork/COW前缀共享](deepinfer-fork-cow-prefix-sharing.md)补稳定来源分叉后的整块引用、尾块/state私有化、两类接入对齐规则、CUDA异步整字节复制与event后unpin；它不提供任意在途时刻的版本快照，pin保护所有权而不冻结内容。

服务级缓存交接保留为扩展点。基础 `LLMEngine` 的 `init_pd_split`、`do_save_kvcache`、`pe_prepare_save_kvcache`、`pe_do_save_kvcache` 等没有实现完整搬运流程；已经存在的 `PROMPT/COMPLETION` 类型也不足以证明具备可直接上线的分离服务。跨实例路由、容量与 KV 传输依赖见[分布式服务编排](distributed-llm-serving-orchestration.md)。

## 6. 多卡与算子库怎样接入同一条前向

attention DP 将不同请求的工作分给不同 rank；CP（上下文并行）协作处理同一提示的上下文工作；EP（专家并行）把专家参数和计算放在多个 rank。这些分组不是独立叠加后就互不影响：本版本 NORMAL 阶段选择需要 DP 组内一致，模型 Prefill 在 CP 大于 1 时准备 mirror-CP 布局，而进入 MoE 后又按专家位置通信。两rank正反映射、完整KV聚合/索引单位、YoCo compact重分布及Decode输入广播见[CP行布局](deepinfer-context-parallel-layout.md)；所选CP主线按query分工，不能直接将KV容量除以CP大小。（`parallel_utils/parallel_state.py:create_process_groups`；`models/deepseek.py:DeepseekModel.forward`；`scheduler.hpp:_schedule`。）

Prefill的KV投影先提交DeepEP通信，再计算query，getter在消费点建立当前流依赖。[BucketBuffer通信与会话复用](deepinfer-bucketbuffer-communication.md)继续核NVLink批量复制/信号、RDMA/混合CUDA路径、event与epilogue，以及消费者读完到下一次覆盖的必要顺序；session退出不隐式等GPU，`num_sms=0`也不代表所有拓扑都不占SM。

[CP、Attention DP与EP衔接](deepinfer-parallel-group-handoff.md)给出DP2/CP2/EP4的rank表：Attention输出沿本地行进入FFN mHC和gate，专家为多个engine服务，按源rank/row/slot写回。NORMAL阶段由DP drivers投票并通过CP指令维持阶段，空请求方可用placeholder陪跑；Decode不切query，CP副本各自回源且不相加。该页另核Mega的远端pull/写回局部，不将分段DeepEP当作同NVLink分支的实际Python调用链。

[Mega ring与设备流水](deepinfer-mega-moe-pipeline.md)沿同一A5区分L1输入释放、L2中间结果释放与最终写回，核部分K块ready、scheduler warmup/容量界、SMEM/TMEM握手、接收方grid标签和尾部清理。流水重叠发生在融合核的warp角色之间，不沿用CP BucketBuffer的通信流getter模型；CPU缩小例子不代表实际ring配置或性能。

MoE gate 先选择模型中的逻辑专家，EPLB（专家负载均衡）的映射再对应到实际存放专家的物理槽；冗余槽可保存同一逻辑专家的副本。`DeepseekMoE` 按物理专家数分配本地 expert 轴，gate 接收 `logical_to_physical_map`。所选周期重排的原始接收计数、历史窗口/放置策略、P2P 或 IPC 权重与 scale 迁移、通过流依赖先搬数据后原地更新三张映射，见[EPLB 专家迁移](deepinfer-eplb-expert-migration.md)。这与引擎外给整个请求选择服务副本的负载均衡是两种职责，迁移也不搬请求 KV。（`models/v4_modules/mlp.py:DeepseekMoE.__init__/gate_forward`；`models/deepseek.py:_init_eplb`；`eplb/__init__.py:_rearrange_experts`。）

| MoE 路径 | 调用端的工作方式 | 本轮核读边界 |
| --- | --- | --- |
| 显式分段 | gate → DeepEP dispatch → 两次 DeepGEMM grouped GEMM 与 SwiGLU → DeepEP combine，另处理 shared 分支 | 核对 `dispatch/routed_experts_forward/combine/forward`，包括数据与 scale、gate 和 handle 的传递 |
| Mega MoE | 调用 `deep_gemm.fp8_fp4_mega_moe` 或 `bf16_mega_moe`，使用对称缓冲区，按配置融合 shared 分支 | 核对调用与路由/激活局部；续页核所选ring/同步、shared排程、FP8 SF和stage预算；其余设备组合未全核 |

Mega MoE 的选择依赖平台、支持的乘法类型和 EP 组是否位于允许的互联域；不能把显式分段路径写成该版本唯一默认路径。当前代码允许的乘法类型是 `fp8xfp4`、`fp8xfp8` 和 `bf16xbf16`，选取由模型配置与权重决定，并不表示整个模型统一使用一个 W/A 位宽。（`mlp.py:__init__/_grouped_gemm/mega_moe_forward`。）

attention 则经 `V4Attention` 和 `attention_backend.py` 接到 FlashMLA，按 Prefill/Decode、稀疏索引、窗口及压缩缓存构造输入；DeepGEMM 负责相关矩阵计算，DeepSelect 等工具服务所选索引路径。已有[MoE 专家并行页](moe-expert-parallel-execution.md)解释映射、分发和汇总的共同问题，但其中 SGLang/vLLM 的旧固定 DeepEP 版本与当前 `EPBuffer` 接口不能混用。当前版本的具体路由公式、分发/回源、SwiGLU 加权位置及同一 token 算例由[DeepInfer MoE 执行](deepinfer-moe-execution.md)承接；该页补读路由与激活设备局部，未声称全部库内部和设备组合均已核验。

## 7. 部署与性能结论保留哪些条件

该版本 README 要求 Linux、GCC ≥13、Python 3.12，以及 NVIDIA 路径 CUDA 13 或 Ascend 路径 CANN 9.2。项目 GPU 参考环境 A100 属于另一代设备，不在该发布版本声明的 NVIDIA SM100 支持面内；不能从“A100 显存足够”推定可运行这套内核。本轮聚焦源码理解，没有尝试移植或用模拟结果替代设备验证。

README 的性能图分别使用同一 scale-up 域内 4 张 SM100 测 Prefill、64 张测 Decode。`examples/README` 进一步说明 benchmark 将两个阶段分开，Decode 复用 Prefill 产生的共享前缀。两个阶段的结果不能拼成完整在线请求的端到端收益，更不能与其他硬件或不同 batch 的单个算子数字直接排名。测量协议的共同要求见[服务性能评测](serving-performance-evaluation.md)。

本轮已贯通请求入口、阶段选择、worker 跨轮执行和输出提交，并核对所选缓存格式及 MoE/FlashMLA 调用接口。所选 DSpark 接受前缀/KV、动态预算/ZOS、force-topk/SO/EOS 的 q=2/q=4、EPLB 周期重排/P2P/IPC、主模型/DFlash Graph，以及YoCo层间映射/缓存别名、compact完整KV、拒绝/EOS/NORMAL重算抢占，以及fork前缀引用/两类尾块接入/state克隆/异步复制和延后unpin，以及CP>1的mirror/反向恢复、完整KV聚合、compact边界与Decode输入主线已有续页与算例。golden override、SO trigger/bound、其余CP/EP拓扑组合及底层NCCL/驱动内部、EPLB跨阶段/跨节点/故障恢复、fork/COW自定义/并发/异常分支及全部停止抢占组合未全核；完整attention/压缩设备体、视觉编码器、外部XGrammar内部和Ascend路径仍未完整核读。没有真实Graph重放、质量、性能或兼容性实测；BucketBuffer原生all-gather/事件流/session复用已有续页，所选CP/DP/EP组映射、逐层回源和Decode副本已有续页，Mega所选BF16 ring/流水和跨launch边界已有续页，[shared/routed与FP8资源预算](deepinfer-mega-moe-shared-fp8-resources.md)已补一波排程阈值、SF布局/重算和host stage算术；所选[FP4存储/TMA/MMA契约](deepinfer-mega-moe-fp4-weight-contract.md)已有续页，[SwiGLU数值边界](deepinfer-mega-moe-swiglu-numerics.md)已补BF16/clamp、fast_math与FP8再量化的源码和给定累加器参考；[GEMM2与combine数值](deepinfer-mega-moe-down-combine-numerics.md)续核down的误差传播、完整K到FP32 TMEM、BF16 slot、shared优先的FP32 RN与最终BF16，附A5和独立舍入/顺序探针；[分段DeepEP与shared out_acc](deepinfer-moe-combine-paths.md)补owner/域BF16部分归约、最高slot去重、最终shared bias优先和SM100 out_acc的乘积BF16/TMA加法，区分默认融合与保留分支及可选cuBLASLt；[BF16 shared down后端](deepinfer-bf16-shared-down-backends.md)续核SM预算与库尝试条件、C/D别名/列主序/alpha-beta、BF16+FAST_TF32的文档支持缺口及失败无回退；真实逐位设备结果、locality及其余约束组合仍可按需要加深。

## 来源身份

- DeepSeek-AI / DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-20 静态核读根 README、离线入口、引擎与 C++ 调度主线、worker/ZOS 输入、所选缓存格式、模型及 MoE/attention 调用端。2026-10-21 的 MoE、模型末尾与普通采样/下一轮输入、所选 DSpark 成块候选/接受修正与 KV 回退、动态预算/confidence/CUDA rank 分配与计时回传，所选 force-topk/SO/EOS 的词表/验证/停止提交，以及 EPLB 计数/策略/两条迁移和映射更新的续读范围由相应实现页登记。子模块版本和完整性由来源条目登记；本次没有借旧版本实现补猜当前设备行为。
