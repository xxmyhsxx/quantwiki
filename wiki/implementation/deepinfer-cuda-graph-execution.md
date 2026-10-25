---
title: DeepInfer CUDA Graph：主模型、DFlash 与固定地址重放
type: implementation
tags:
  - inference
  - cuda
  - speculative-decoding
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-26/pytorch-2.14-cuda-graph-contract
updated: 2026-10-26
---

# DeepInfer CUDA Graph：主模型、DFlash 与固定地址重放

CUDA Graph 把一次执行中的设备操作及其依赖捕获下来，随后通过 replay 再次提交，减少 CPU 逐个启动算子的工作。DeepInfer 分别捕获主模型前向和 DFlash 成块候选生成；请求调度、ZOS 长度修正、主模型验证采样和 EPLB 重排仍在这两张图的外面。捕获时的张量地址、形状和所选执行分支固定，地址中的输入值、KV 内容和专家映射可以按顺序更新。

本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、CP=1、ZOS、动态候选预算和 DFlash 均启用的 Decode。回到请求 A 停止前的[动态预算非 EOS 分支](deepinfer-dynamic-draft-budget.md)：已提交长度 7，KV 有效进度 6，待输入 anchor 为 ID 2，已有候选 `[3,1,4]`。本页不让已 EOS 的另一分支恢复生成。主例复用 A/B 总预算 5、CPU `[3,2]`→GPU `[2,3]`，人工补充 B 的 token 与采样控制。Graph 桶另按源码默认间隔构造，不沿用预算页为解释目标函数给定的合成耗时曲线。

## 1. 两类 Graph 捕获的边界不同

主模型 `CudaGraphRunner.capture` 捕获 `_run_model` 和 `output.copy_(model_output)`。`_run_model` 在非 ZOS 时先复制 CPU 输入到固定 GPU 缓冲；CP>1 时还含 metadata 广播，然后调用 `model(...)`。所选 CP=1/ZOS 路径没有这两个额外步骤，图内主要是 embedding、Decoder、mHC 收尾与输出归一化等前向工作。

`DeepseekModel.forward` 在 Decoder 后调用 `dflash.update_main_cache`，将指定主层特征投影并写入 DFlash 的 main KV，因此这部分也在主图内。主图返回 `CausalLMForwardOutput.hidden_states`，形状为 `[G,H]`。主模型的词表投影由后续 sampler 调用，P/Q 接受或拒绝、SO、最终 token 采样均不在主图内；没有把整个请求循环捕获。（`worker/cuda_graph_runner.py:_run_model/capture`；`models/deepseek.py:DeepseekModel.forward`；`worker/model_runner.py:execute_main_model/execute_sample`。）

| 阶段 | 主模型 Graph | DFlash Graph | 图外工作 |
| --- | --- | --- | --- |
| CPU 选请求、总 query 数和桶 | — | — | 调度器、runner |
| ZOS q/k 修正、主模型输入及 metadata 准备 | — | — | PyTorch 传输/累加与自定义设备核 |
| 主模型前向、写主 KV 与 DFlash main KV | 包含 | — | — |
| 主模型词表投影、验证/修正、golden 与接受数 | — | — | sampler |
| 将本轮 DFlash 控制写入固定缓冲 | — | — | `copy_dflash_decode_input` 自定义核 |
| DFlash metadata、draft 前向、词表投影、采样/pool 写入 | — | 包含 | — |
| EPLB 统计、权重迁移和映射原地更新 | — | — | `model.sample` 尾部 |
| CPU 停止、提交输出、释放资源 | — | — | 当前或下一轮后处理 |

DFlash 的 `run_drafts` 是更大的捕获单元：包含 last-valid/golden 的 CP 广播接口、固定步长 metadata 构造、draft 层、driver 上的 norm/LM head、Markov/confidence、每一深度的采样及 proposal pool 写入；CP=1 广播不产生跨 rank 通信。followers 不执行 driver 采样。本页不将其他并行组合视为已验证。（`worker/dflash_cuda_graph_runner.py:capture`；`models/mtp/dflash.py:run_drafts/forward_drafts/sample_drafts`。）

## 2. 启动时捕获的是哪些形状

主图的桶单位是 **query 行数**，最大值 `max_num_seqs*(N+1)`，其中 N 是最大 draft 数。DFlash 桶单位是 **请求数**，最大值 `max_num_seqs`；每个请求固定展开 N 行。两者不能用同一个 batch 数解释。

`build_graph_batch_sizes` 先列出小于 interval 的 2 的幂，再按 interval 递增，最后纳入最大值。给定教学配置 `max_num_seqs=4,N=3,interval=8`：

```text
主模型最大16行，桶 = [1,2,4,8,16]
DFlash最大4请求，桶 = [1,2,4]
主例总query=5 → 主图8行；真实请求=2 → DFlash图2请求/6行
```

`select` 用 `bisect_left` 选最小的足够大桶。超过最大已捕获桶会报错；不能把它描述成无条件回退 eager。`ENFORCE_EAGER` 关闭主图，PROMPT engine 不建主图，普通 Prefill 前向也走 eager；DFlash 另要求 nextn>0、存在 dflash 配置且未设置其 eager 开关。warmup 的 `capture_max_graph_only` 还可只保留最大桶。（`worker/model_runner.py:__init__/_prepare_input_driver`；`worker/cuda_graph_runner.py:build_graph_batch_sizes/select`；`worker/base.py:warm_up_model`。）

捕获按大桶到小桶进行。runner 先准备最大尺寸的 placeholder 输入和固定输出，再切出各桶的前缀视图；每桶在专用 stream 上 warmup，随后进入 `torch.cuda.graph(...)`，记录前向和输出复制。主图显式实例化并可绑定计时探针。主图各桶共享一个 graph memory pool；DFlash 稍后使用主图的同一 pool 和 capture stream。warmup/capture 会实际调用设备操作，不是只解析 Python。

warmup 已生成的 `kv_swa_index`、`kv_ca_index`、长度和调度缓存等 derived 字段，在主图捕获前清为 None，使捕获过程真正调用生成这些数据的算子。不能将 warmup 的 placeholder 索引直接当作所有请求的索引；replay 时由已捕获节点重算派生缓冲。这里清理发生在捕获阶段，不是每次 replay 重新运行 Python 初始化。（`cuda_graph_runner.py:capture`；`input_metadata/input_metadata.py:get_clean_list/compute_attn_info`。）

## 3. 固定地址怎样装入每轮新值

捕获建立的是两份 metadata 对象 `input_metadata_source/device`。对象分开，是因为模型前向会补派生字段；对象分开不等于所有张量存储也分开。

| 模式 | source/device 输入存储 | replay 怎样获得本轮数据 |
| --- | --- | --- |
| 非 ZOS | CPU 准备缓冲与 GPU 缓冲分开 | 图外填 CPU source；图内 `recursive_copy_` 的传输节点先写 device，再前向 |
| ZOS | source 输入已在 CUDA，`.cuda()` 保留该设备存储，两个对象及各桶前缀视图共享输入底层分配 | 图外 GPU metadata/gather 核直接写 source，也就是图内读取的 device 地址；图内省去递归输入复制 |

`_prepare_input_driver` 把所选桶 `input_metadata_source.to_dict()` 作为 `out_dict` 交给输入准备。`get_or_create` 遇到已有项就返回该缓冲；生产路径填它，而非用新 tensor 替换已经捕获的输入。`num_reqs` 在图外设为真实请求数以配合 sampler，它是 Python 属性，不是能让 replay 重新选择 Python 分支的动态开关。`recursive_copy_` 也只复制张量字段，不复制任意 Python 标量。（`worker/model_runner.py:_prepare_input_driver/_graph_input_metadata`；`input_metadata/prepare_tensor_input_zos.py:get_or_create`；`input_metadata/input_metadata.py:recursive_fn/recursive_copy_`。）

压缩倍率对应的多组 metadata 还有一个地址细节：捕获时可来自 `[倍率数,Gmax,...]` 的统一分配，小桶只切每行前 G 个 query。两倍率行之间的步长仍是 `Gmax*每query元素数`，不是 G。`get_or_create_stacked` 检查共享存储与等间距，再用 `as_strided` 恢复供自定义核写入的视图；重新 `stack` 或按小桶重新计算行距都会破坏已有地址/布局。例如 `[2,16,2]` 切成每倍率 `[8,2]`，相邻倍率仍间隔 32 个元素，不是 16。（`prepare_tensor_input_zos.py:get_or_create_stacked`。）

输出同样固定：主图将临时前向结果 `copy_` 到预分配输出，各桶的输出是最大输出的前缀。DFlash 也复制到自己的固定输出，返回真实请求数的 narrow 视图。下一次重放会覆盖这些位置；返回对象不是每轮独立的历史快照。当前执行顺序先消费本轮前向并采样，再推进下一轮；共享 pool 和重叠视图不能被解释成可任意并发 replay。此处只静态核对该正常执行顺序，不证明所有图内部临时量的跨并发安全性。（两 runner 的 `capture/replay`；`model_output.py:CausalLMForwardOutput`；`sequence.py:MTPPredictInfo`；`worker.py:execute_model_step`。）

## 4. 同一 A/B 请求：变长 q 没有改变主图8行

CPU 已选总 query 5，并初分 A/B 为 `[3,2]`。上一 GPU batch 为 `[B,A]`，当前为 `[A,B]`，所以 `remap=[1,0]`。ZOS 根据最新 confidence 将 q 改为 `[2,3]`，总数不变；选 8 行主图后增加 3 个各占一行的 placeholder。真实请求只有 2 条，参与输入准备的序列有 5 条，捕获计算行数是 8，三个数量不同。

`Worker._correct_seqlens_qk` 先修真实请求的 q/k，placeholder 保持 q=k=1。已有算例中乐观 base 为 `[8,20]`，上一轮接受数按 remap 后为 `[1,2]`，因此：

$$k=base+q-N+accepted_{prev}=[8,22].$$

输入准备在设备上用普通 `torch.cumsum(...,out=...)` 计算 inclusive q 前缀和，TileLang `prepare_v4_decode_metadata` 按 `pos=k-q+j` 填位置、有效掩码、SWA/压缩 KV 地址和 query 映射，再由另一核展开 block tables。`gather_input_ids_zos` 按 remap 取上一轮 sampled anchor 和 predict 前缀，新请求/占位用 fresh 数据。这里的元数据准备在主图外，不因设备执行就自动属于 Graph。（`worker.py:_correct_seqlens_qk`；`prepare_tensor_input_zos.py:prepare_decode_inputs_zos/prepare_decode_v4_zos/prepare_token_ids_zos`；`tilelang_ops/cuda/prepare_decode_metadata.py`；`cuda/gather_input_ids_zos.py`。）

给定 B anchor 为 4、候选为 `[1,0,2]`，写入固定缓冲的前 8 行为：

```text
q（含占位）       [2,3,1,1,1]
inclusive_q      [2,5,6,7,8]
input_ids        [2,3, 4,1,0, 0,0,0]
positions        [6,7,19,20,21,0,0,0]
valid_token_mask [T,T, T,T,T, F,F,F]
query_indices   [0,0, 1,1,1, 998244353,998244353,998244353]
```

占位仍可能消耗设备计算，但不进入真实采样/提交；主模型使用 reserved placeholder 状态，而非让它们占用 A 的有效历史。`query_indices` 的占位标记为源码的哨兵值，不能随手写成额外真实请求索引。变长 q 改变每条请求在固定总行数中的分段和实际 KV 范围，Graph 不会重新执行 Python 决定新 shape。

q 的 D2H 回传与当前主图提交可以重叠。worker 先提交主前向，再后处理上一轮，随后等待 q 回传 event，并调用 `update_metadata_for_sampling_zos` 更新 CPU 采样 metadata，才进行当前主模型验证。由此 sampler 的 q 和 `first_token_positions` 与本轮设备实际分段一致。A/B 的起始行为 `[0,2]`；若沿用 CPU 旧 `[0,3]`，B 会读到 pos20，而它的正确 anchor 是 pos19。（`worker.py:execute_model_step`；`model_runner.py:prepare_sampler_inputs`；`csrc/engine/zos.cpp` 与 `prepare_sample.cpp`。）

## 5. DFlash 怎样承接新的接受结果和主模型 metadata

主模型验证在图外产生本轮 `last_valid_offset`（接受的候选数）与最终 golden token，再组装 `MTPDecodeInput`。DFlash replay 首先按**真实请求数**选桶，调用图外的 `copy_dflash_decode_input`。生产实现是一次 TileLang launch，将 driver 的九项逐请求输入写入捕获缓冲：主行起点、接受数、golden、采样位置、temperature、top-p、top-k、seed、pool 写槽。参考实现逐项调用 PyTorch `copy_`，不能误当生产路径。

填充尾部来自独立 padding template：`first_token_positions=-1`、接受数 0、golden 为 noise ID、temperature/top-p 为 1、top-k 为 -1、seed/采样位置/写槽为 0。pool 写槽 0 表示不写 proposal pool，避免占位覆盖真实候选状态。followers 只复制 first-token 起点，其验证结果经图内广播获得。（`dflash_cuda_graph_runner.py:replay/capture`；`sampling_inputs.py:MTPDecodeInput/MTPDriverInput/MTPSamplingInput.build_padding`；`tilelang_ops/dflash_copy.py`。）

这里有两组固定输入：DFlash 自己的 decode 缓冲，以及主图的 metadata。`capture_dflash_model` 把**最大主图**的 `input_metadata_device` 传给 DFlash 捕获。较小主图输入来自同一底层最大分配的前缀，因此当前选中 8 行图所写的 `positions` 和 SWA slots，DFlash 通过最大主图保存的地址也能读到。不是 replay 时重新把当前 Python metadata 对象传入了图，也不是拿上一轮最大 batch 的旧值来读。（`model_runner.py:capture_dflash_model`；两 runner 的 `capture`。）

`build_dflash_input` 浅复制 metadata，保持未替换的主数据引用，再调用 `get_fused_dflash_get_input` 生成本轮固定步长 draft 输入。它根据设备值计算：

$$ap_s=main\_positions[ftp_s]+last\_valid\_offset_s,$$
$$draft\_pos_{s,j}=ap_s+1+j,\qquad j=0,\ldots,N-1.$$

本例 A 在 q=2 中接受候选3，fresh 采得 golden0；`ftp=0,last_valid_offset=1`，所以 ap=6+1=7，DFlash 新块位置为 `[8,9,10]`，初始 token 为 `[0,noise,noise]`。给定 B 接受数0、golden2，其位置为 `[20,21,22]`。DFlash 仍为每请求生成 N=3 个下一轮候选，当前验证 q=2 不会让它只生成一个；下一轮总预算和 q 再决定验证其中多少。

主例 2 请求恰好选 DFlash 桶2，没有 DFlash padding。另一个独立打包例加入 C，令其主起始行为5、pos30、接受数0，则主图真实6行仍选8行，DFlash 3请求选4请求桶，计算形状变为12行。末请求的 `ftp=-1` 令其 draft pos 为0、valid 为False、store slot/KV index 为-1；设备核用 `max(ftp,0)` 保证 padding 的预读不越界，然后按有效性屏蔽输出。返回的候选 IDs/confidence 去掉第4行请求，但 `narrow` 仍是固定输出的视图。（`input_metadata/dflash.py:build_dflash_input`；`tilelang_ops/cuda/get_kv_index.py:get_fused_dflash_get_input_tl`。）

DFlash 图内 Python 的 `for step_i in range(N)` 在捕获时展开；重放启动对应设备节点，不会再次执行这个 Python 循环。采样 seed、sample position 与变换参数来自刚写入的缓冲，不能把“捕获了采样”理解成每轮必然重放同一随机样本。设备采样仍遵循源码按 seed/位置定义的过程；本页不模拟设备 RNG。（`models/mtp/dflash.py:sample_drafts`；[DSpark 候选与验证](deepinfer-dspark-speculative-decoding.md)。）

## 6. EPLB 改映射后，重放为什么不必重新捕获

两种 Graph 捕获的 MoE gate 接收的是该层 `logical_to_physical_map`、`logical_count` 及专家参数的固定地址。所选 Mega gate 在每次执行时从这些地址加载当前内容，按逻辑选集选择物理副本；没有在捕获时将整个映射固化成 Python 常量。主模型和 DFlash 的 MoE 层各自有对应的 EPLB 视图，不能混成所有层共用同一张内容相同的表。（`models/deepseek.py:_init_eplb`；`models/v4_modules/mlp.py:gate_forward`；所锁 DeepGEMM `epilogue/sm100_mega_gate.cuh:store_topk_token`。）

沿[EPLB 算例](deepinfer-eplb-expert-migration.md)，A 的逻辑选择和权重仍为 `[1,3]`/`[0.5,1]`，物理路由从 `[1,3]` 变成 `[1,0]`。重排先把权重和 scale 搬到正确物理槽，等待所需传输/流依赖，再对三张正式映射 `copy_`。存储地址、物理槽总数与参数布局保持，下一次 gate launch 从原地址读到新值，仍计算 $0.5f_1(x)+f_3(x)$；前例 FP64 输出保持 `[-1.003861,-1.989050,2.358182,0.514663]`。

正常 worker 日程是：主前向→当前主采样与 DFlash→`expert_lb.step`，之后才进入下一步前向。EPLB step 在两图外，既不应与旧路由对应的在途专家计算任意并发，也不是“三次 copy 原子发布”的事务。前页核过通信/计算 stream 的等待与搬迁回写；本页用它解释图重放的先后条件，不额外声称跨节点/故障恢复/全部同步内部已验证。

若只给 Python 属性赋一个新 tensor，旧图中的参数仍指向原来的存储；该赋值不等价于更新已捕获节点。保持地址只能支持同 shape/layout 下更新值；改变 N、桶上限、参数形状、量化布局或静态分支，需要重新审视分配与捕获，不能由 EPLB 的原地重排推定可直接热换任意模型。（`eplb/__init__.py:_rearrange_experts`；`cuda_graph_runner.py:capture/destroy`。）

## 7. PyTorch 与自定义算子怎样分工

| 工作 | 所选实现与位置 |
| --- | --- |
| Graph 对象、pool、stream/event、capture/replay | Python 调 PyTorch CUDA API；底层 CUDA Graph runtime 执行 |
| bucket 选择、对象组装、prefix/narrow/as_strided、固定输出 copy | Python 与普通 PyTorch；捕获区内张量操作对应的设备工作可进入图 |
| ZOS pinned 缓冲与 remap/fresh/block-table 规划 | C++ engine 输入准备，Python 调用 |
| ZOS confidence 分配和 k 修正 | CUDA TileLang 自定义核，主图外 |
| inclusive q 累加、H2D/D2H、event | 普通 PyTorch，所选主图外 |
| ZOS V4 metadata、block-table 展开、旧 token gather | CUDA TileLang 自定义核，主图外；derived attention 索引另在前向捕获 |
| mHC、投影、Attention、MoE 与 KV 存取 | 既有 DeepGEMM/DeepEP/FlashMLA/TileKernels/TileLang 路径与 PyTorch 张量操作，随前向捕获；具体条件见对应实现页 |
| DFlash 九字段拷贝 | CUDA TileLang 自定义核，DFlash 图外 |
| DFlash metadata、采样、proposal pool 写入 | 自定义核为主；embedding/full/切片/stack/arange 等 Python 调 PyTorch，与前向一并捕获 |
| EPLB 权重/scale 与映射更新 | Python/PyTorch/通信接口，图外，按依赖原地写回 |

[CPU 教学脚本](../assets/deepinfer-cuda-graph-execution/small-request-example.py)复用前例预算和 FP64 专家参数，核对桶、q/k/remap、固定输入别名、倍率 stride、DFlash 起点/九字段 padding/采样位置、输出覆盖，以及 EPLB 原地址更新后路由变化和专家算术不变。脚本里的固定引用 Python 函数仅作地址关系类比；真实 replay 不执行该 Python 函数。B/C 控制、noise 占位值及输出覆盖练习是人工给定值，未运行模型或生成真实 logits。

本页是固定源码静态核查加 NumPy CPU 算例，未导入上游或 PyTorch，未捕获/重放真实 Graph，也未测 GPU、DMA、通信、图内内存复用安全性、性能、模型质量或 A100 兼容。CP>1、Ascend、全部停止/抢占/跨阶段组合、外部库完整设备体仍保留原有边界。

[YoCo 与跨层 KV 生命周期](deepinfer-yoco-kv-lifecycle.md)承接这里的缓存地址：跨层 alias 与请求 block/state 所有权不同，拒绝只缩短可读范围，EOS/抢占归还的是 ID，预分配 GPU 池仍可被后续图重放使用。该页补所选 NORMAL/CP=1 的守卫与回收顺序，不将对象池延后释放视为全部 KV 块逐轮 pin。

[fork/COW克隆与来源归还](deepinfer-fork-cow-prefix-sharing.md)进一步解释固定cache池中的block/state ID如何共享与私有化。其clone在模型Graph外调用CUDA异步复制，完成事件保护待unpin来源；该事件早于当前前向，不代表整轮推理结束，也不会为所有在途kernel自动增加block引用。

[CP行布局与Decode衔接](deepinfer-context-parallel-layout.md)进一步核Prefill的mirror/zigzag、KV投影聚合和YoCo边界重分布；Decode不延用该query切分，而由固定metadata广播让各rank执行完整本轮主Attention输入。布局算例不替代真实多卡Graph或通信验证。

[BucketBuffer原生通信](deepinfer-bucketbuffer-communication.md)说明Prefill的NVLink CE序号明确拒绝capture、all-gather提交与wait当前流依赖，以及session退出不自动同步。此路径不等于Decode图内的metadata广播，普通张量引用也不能保护会话缓冲跨流或跨轮覆盖。

[Mega MoE ring与跨launch](deepinfer-mega-moe-pipeline.md)继续核共享SymmBuffer的数据面计数清理、接收方grid ID就绪标记、局部ring/stage释放和PDL入口依赖。固定地址与保留对象不会冻结payload，下一层/DFlash可共享backing；该页说明所选正常顺序，未把它当作任意并发Graph重放证明。[shared排程与FP8资源预算](deepinfer-mega-moe-shared-fp8-resources.md)进一步区分TMA stage、TMEM/task-info槽和全局ring；host容量算式不提供任意跨图并发的资源或数据依赖保证。

[Engram接收区复用](deepinfer-engram-execution.md)补上另一种固定地址：各图桶的fetch都会写入同一模型持有的接收buffer，逐层wait只排空本层GIN取表，不表示后续投影已读完。正常同流串行前向/重放在旧投影消费后才覆盖；跨流并发需另建立消费者到覆盖的依赖，保留view或Graph对象均不冻结payload。Python hook只在捕获时发射wait节点，重放不再调用闭包；请求记录由每次设备fetch重新写入。外部接收区的寿命也不能交给Graph私有pool代管。补充API契约来自PyTorch 2.14公开文档，不表示目标安装版本已确认或已执行真实重放。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-21 静态核读主/DFlash runner、ModelRunner/Worker warmup 与 ZOS 日程、输入/采样 metadata、所选 CUDA metadata/gather/copy/索引核及 DFlash forward/sample；EPLB/专家设备定位承接已有核读。DeepGEMM 随父 pin 固定为 `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，本页不另取其他版本解释所选路径。

- 2026-10-26续核主图capture/replay、ModelRunner固定输入与worker顺序，并接通固定DeepEP Engram fetch/wait的外部接收区；DeepEP及其DeepJIT版本见Engram页。补充PyTorch 2.14官方 `https://docs.pytorch.org/docs/2.14/notes/cuda.html` 和 `https://docs.pytorch.org/docs/2.14/generated/torch.cuda.CUDAGraph.html` 的固定地址、无CPU重执行、pool共享及异步launch契约；没有据此确认目标安装库或其他版本内部行为。
