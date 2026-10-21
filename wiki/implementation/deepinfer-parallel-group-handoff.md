---
title: DeepInfer CP、Attention DP 与 MoE EP：rank 映射和逐层回源
type: implementation
tags:
  - inference
  - moe
  - expert-parallelism
  - routing
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer CP、Attention DP 与 MoE EP：rank 映射和逐层回源

DeepInfer 的 Attention DP 把不同请求交给不同 engine，CP 在同一 engine 的 Prefill 内切分 query 行，MoE EP 再让持有不同专家参数的 ranks 为这些行计算专家贡献。三者不是相乘得到三个独立设备轴：EP 组覆盖既有 ranks。每次 MoE 结束都回到源 rank 的原本地行，下一层继续使用该行布局；不在每层 MoE 前先将 CP hidden 恢复成完整提示，也不将不同请求或 Decode 的 CP 副本相加。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、随父 pin 的 DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509` 和 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。主例取四 ranks、DP=2、CP=2、EP=4，无额外 Engram replica；沿A六token Prefill和cache6/提交7后的q=2 Decode，另给engine1一条B。维度、B及其他行特征是教学值，不是checkpoint或可启动配置。复用[CP行布局](deepinfer-context-parallel-layout.md)、[单token MoE数学](deepinfer-moe-execution.md)，本页负责跨组行归属与通信顺序。

## 1. 同一个 rank 在三个组里有不同身份

worker以 `global_rank=engine_rank*CP+cp_rank`初始化。所选无额外replica时，把ranks看成 `[DP,CP]`：CP沿行分组，Attention DP沿列分组；EP则直接按连续 `ep_size`切组。（`worker/base.py:_init_distributed_environment`；`parallel_utils/parallel_state.py:create_process_groups`。）

```text
                    CP坐标0      CP坐标1
engine0 / DP坐标0    global0      global1
engine1 / DP坐标1    global2      global3

CP组：           [0,1]、[2,3]
Attention DP组： [0,2]、[1,3]
EP组：           [0,1,2,3]
```

| global rank | engine/DP坐标 | CP组内rank | EP组内rank | 所选4物理专家、每rank1个 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0，driver | 0 | 专家0 |
| 1 | 0 | 1，follower | 1 | 专家1 |
| 2 | 1 | 0，driver | 2 | 专家2 |
| 3 | 1 | 1，follower | 3 | 专家3 |

driver是各CP组的rank0，故全局0和2分别管理各自请求/调度/采样；DP驱动调度的组是 `[0,2]`。follower也有DP组 `[1,3]`，但不因此另建请求调度器。`PG.ep_in_dp`在该源码仍按连续ep_size生成，与EP同成员，不能按名字解释为DP列内子组。（`engine/llm_engine.py:_init_workers/_create_scheduler`；`parallel_state.py`。）

若仅把EP改为2，组变成 `[0,1]`、`[2,3]`，各组分别存完整逻辑专家集合的分片。此时global3的EP组内rank是1。若每EP rank持L个物理专家，专家p的owner是 **EP组内** `p//L`，全局owner还要查组成员，不能永远把owner当global rank。这里的world为DP×CP=4，不是再乘EP得到16。`ParallelConfig`要求DP×CP可整除EP；额外Engram replica和其他拓扑不由本例推定。（`config.py:ParallelConfig`。）

## 2. Attention 输出保持本地行，mHC 不替换其来源

A输入为 `[4,1,0,3,1,4]`；B另给四行。Prefill mirror后：

| 源global rank | Attention及MoE本地行标签 | 有效mask |
| --- | --- | --- |
| 0 | `[A0,A1,pad,pad]` | `[T,T,F,F]` |
| 1 | `[A2,A3,A4,A5]` | 全T |
| 2 | `[B0,B3]` | 全T |
| 3 | `[B1,B2]` | 全T |

Attention的KV投影在各自CP组内聚合，query输出仍是本地 `[M_r,D]`，M_r为本rank行数、D为隐藏宽度。Decoder紧接着调用 `ffn_norm_forward`，完成Attention post、残差混合、FFN pre/norm，产生同样行数的BF16和可选FP8 tuple，再直接传给 `self.mlp`。mHC沿token独立混合残差通道，不把A5换到别的rank，不对DP列做hidden all-reduce；残差主干保留在来源侧，不随每个专家任务一起搬走。（`models/decoder_layer.py:forward`；`v4_modules/hc.py:ffn_norm_forward`。）

因此A5在MoE入口的身份是 `(source_ep_rank=1, local_row=3)`，不是原始位置5直接用作专家缓冲行号。两个相同token ID出现在不同位置/请求，仍是不同源行。`gate_forward`传入本地valid mask；所选Mega gate对pad输出ID=-1、权重0，dispatch跳过负专家ID。pad/shared中间值不必全零，最终输出选择仍以有效行决定。（`mlp.py:gate_forward`；DeepGEMM `impls/sm100_bf16_mega_gate.cuh`的masked分支、`sm100_bf16_mega_moe.cuh:read_topk_idx`。）

## 3. A5 发给哪些专家，怎样回到 rank1/row3

复用前页A位置5的教学Attention与FFN mHC结果，MoE输入约为 `[1.190166,0.360792,1.550959,0.218771]`。给定路由选专家1、3，权重0.5、1.0，已含rho=1.5。主例无冗余、logical到physical identity，EP4中每rank一个专家：

| 源 | top-k slot | physical | owner global / local expert | 返回目的 |
| --- | --- | --- | --- | --- |
| global1 / row3 | 0 | 1 | global1 / local0 | global1 / row3 / slot0 |
| global1 / row3 | 1 | 3 | global3 / local0 | global1 / row3 / slot1 |

global3同时承担B的Attention行和A的专家3任务。它计算A的专家时，只需MoE输入/scale、路由权重和回源元数据，不接管A的SWA/压缩KV、mHC残差或scheduler；这些仍在A的CP组。专家参数预先分片在owner，不随token发送。（`mlp.py:__init__/allocate_userbuffer`；DeepEP `EPHandle`；DeepGEMM `layout/mega_moe.cuh:TokenSrcMetadata`。）

前页的两项已加权专家输出及shared为：

```text
slot0 / expert1：[ 0.731059,-0.134471,0.596588, 0.865529]
slot1 / expert3：[-2.046149,-1.477039,1.761594,-0.284555]
shared：        [ 0.311230,-0.377541,0,       -0.066311]
rank1 row3：    [-1.003861,-1.989050,2.358182,0.514663]
```

专家贡献可以乱序回到两个slot，最后仅在同一源rank/row内归约，再加入该源行的shared一次，不重复乘gate。此行仍处在rank1本地第3行；返回后的MoE输出交给下一层mHC。每层没有“把A所有行先搬到rank0再MoE”的步骤。（`mlp.py:combine/forward`；已有[MoE数学和加权位置](deepinfer-moe-execution.md)。）

教学脚本补A其他行和B特征及固定router，使A的6行均选1/3、B的4行均选2/0。10个有效源token产生20个专家任务，各owner收到 `[4,6,4,6]`；本地行容量却是 `[4,4,2,2]`，不能把padding、源token数、专家任务数混为一谈。这些是教学计数，不是运行负载或速度。

## 4. 分段 DeepEP 与 NVIDIA Mega 的回源契约相同，执行协议不同

分段路径依次为gate→`EPBuffer.dispatch(do_expand=True,defer_epilogue=True)`→当前流wait/epilogue→两次grouped GEMM与SwiGLU→combine→当前流wait/epilogue。handle保留原top-k、接收source metadata、目标slot和专家分段；接收顺序/专家内行号不是原source row。相同源token若多个专家落同rank，通信可按目标rank去重，再在接收侧展开成多份专家计算，不能把教学“一任务一记录”等同于每任务各发一包。（`mlp.py:dispatch/routed_experts_forward/combine/forward`；DeepEP `EPHandle/EPBuffer.dispatch/combine`。）

combine在专家计算后capture event，再于计算流做shared，传 `previous_event`让通信等待专家输出；回源通信可与shared重叠。当前流wait后才提交reduce epilogue，并在该流读取shared作为bias，所以不要求通信流先等shared完成。Prefill非compact分支允许CPU收包计数同步，Decode/compact条件不同，不能套用[BucketBuffer wait](deepinfer-bucketbuffer-communication.md)就断言此处所有host后处理均无等待。（`mlp.py:dispatch/forward`的do_cpu_sync与combine_pre_evt；DeepEP `EPBuffer.dispatch`及`csrc/buffers/ep.hpp:combine`延后epilogue。）

但所选NVIDIA、受支持乘法格式、EP在单NVLink域时，Python通常直接选Mega MoE，不执行这组显式DeepEP阶段。gate写sym_buffer，BF16输入用PyTorch `copy_`放入缓冲，FP8输入/scale由前面的融合norm直接写入，再调用DeepGEMM融合入口。（`mlp.py:use_mega_moe/fused_norm_cast_kwargs/mega_moe_forward`。）

原生wrapper传入 `sym_buffer.group.rank()`，所以source三元组中的rank是EP组内rank，本例恰与global rank相同。为核对真实行归属，本轮沿SM100 BF16设备体读到：

1. 来源rank读取每行top-k，将 `token_topk_idx=row*K+slot`写到专家owner的元数据区，K为每token选中专家数；owner分解expert ID取得本地参数位置。
2. 专家侧按计数读取源rank/row，使用映射的远端输入地址TMA pull输入，并取对应路由权重；记录 `TokenSrcMetadata{rank_idx,token_idx,topk_idx}`。
3. 专家L2 epilogue按该三元组写回源rank的 `combine_token_buffer[slot][row]`。
4. 源侧等待所选专家owner的本次launch就绪标记，按slot读取贡献，在float寄存器累加，写回BF16输出；shared用额外slot参与该源行归约。

这不是host `all_gather`整批hidden，也不是普通PyTorch all-reduce。FP8设备体另核了同一source分解、远端输入/scale读取和三元组写回局部；所选BF16的ring/TMEM资源、代际ready与跨launch清理由[Mega流水](deepinfer-mega-moe-pipeline.md)承接，不把BF16算术与FP8舍入称为逐位相同。（DeepGEMM `mega/__init__.py`；`impls/sm100_bf16_mega_moe.cuh` dispatch/pull/L2 epilogue/combine；`sm100_fp8_fp4_mega_moe.cuh`对应局部；`layout/mega_moe.cuh`。）

## 5. 每层的通信顺序为何要协调

```text
DP drivers投票/调度 → 各CP driver广播本轮方法和输入
  → 本地mHC/Attention；各CP组内部KV投影聚合
  → 本地Attention输出/FFN mHC/gate
  → EP组专家分发、计算、回源
  → 原本地行进入下一层，重复以上设备主线
模型末尾 → CP hidden聚合/reverse → 各自driver采样与提交
```

这是数据依赖和协议参与顺序，不要求各rank同时结束同一算子。不同CP组可以有不同请求数、query长度和本地M；分段/融合EP仍需兼容的专家、top-k、容量/格式及匹配调用顺序。若某rank尚在写回本层专家结果，另一rank不能任意跳过调用或复用其缓冲进入不匹配阶段。（`decoder_layer.py:forward`；`mlp.py:forward`；DeepEP `EPHandle.num_max_tokens_per_rank`约定；所列Mega设备元数据/就绪等待。）

NORMAL scheduler在DP driver组统一Prefill或Decode：ALL尝试点全员想Prefill才做，ANY点任一想做即可；随后第二次投票确认确有请求排入，避免空Prefill反复清步数。无本地请求的一方可执行placeholder前向以陪同EP协议，不能因自己无请求就退出。PROMPT/COMPLETION是固定阶段引擎，分别理解。本例DP组恰覆盖同一EP中的所有drivers，不将此投票直接说成对任意EP/额外replica拓扑的完整正确性证明。（`csrc/engine/scheduler.hpp:_schedule/_dp_allreduce`；`engine/llm_engine.py:_create_scheduler/step`；`worker.py:execute_model_step`；`model_runner.py:_placeholder_seq_metadata`。）

Attention DP此处承担独立请求工作与调度协调，不对A/B的Attention输出求和；CP聚合恢复行序，EP combine求和同一源行的专家贡献，两种操作不能互换。BucketBuffer是CP通信存储；DeepEP EPBuffer或DeepGEMM SymmBuffer是专家路径存储，不能把它们当同一arena。（`userbuffer.py:allocate_cp/allocate_ep/allocate_sym_buffer`。）

## 6. Decode 不再切 query，EP 仍按源 rank 回来

回到A cache6/提交7、anchor2及候选3，下一轮q=2：global0、1都收到 `[2,3]`/positions `[6,7]`。另给B q=1、输入4/位置20，global2、3都收到这一行。CP不重建mirror，Attention使用各rank本地完整KV，末尾也不做Prefill的hidden恢复。组成员不因阶段改变：DP `[0,2]/[1,3]`、CP `[0,1]/[2,3]`、EP4保持。（`model_runner.py:_prepare_input_driver/_prepare_input_follower`；`attn.py:use_cp`；`deepseek.py:forward`。）

此时A位置6在EP中有两个不同来源 `(0,row0)`、`(1,row0)`。MoE并不跨CP去重，两者分别产生专家任务，再分别回到各自row0。教学identity映射、同样输入/权重时两份输出相同，但不相加；相加会把模型输出翻倍。6个有效源行（A两行×两份，B一行×两份）生成12项top-2任务，只有driver global0提交A，global2提交B。followers仍执行模型/DFlash等安排，不能只让driver调用EP。（`mlp.py:forward`没有CP driver跳过分支；`sampler.py:forward`；`worker.py:_post_process_step`。）

存在EPLB副本时，同一logical选择甚至可能被CP副本送往不同physical槽：Mega gate用 `(source_ep_rank+local_row*23333)%logical_count`选副本。教学E8/EP4、logical1对应physical `[1,5]`，Decode源0/row0选1（owner0），源1/row0选5（owner2），两槽保存相同专家函数。没有因此需要跨CP汇总；真实舍入/通信/副本迁移一致性不由CPU数学相等证明。如何先搬参数再切映射见[EPLB](deepinfer-eplb-expert-migration.md)。

## 7. 操作归属和验证范围

| 工作 | 所选实现 |
| --- | --- |
| rank网格、组列表、ProcessGroup建立及初始化collective | Python/einops/PyTorch distributed；组不是GPU数学算子 |
| DP阶段投票与CP方法/metadata广播 | C++ c10d reduce、共享内存消息及PyTorch distributed/NCCL张量广播 |
| 本地FFN mHC、gate/专家数学 | 既有融合mHC、DeepGEMM gate/GEMM与SwiGLU专用路径 |
| 分段expert分发/回源 | DeepEP原生通信与EPHandle；不是CP BucketBuffer all-gather |
| 同NVLink域Mega分发、pull、GEMM和slot归约 | DeepGEMM CUDA融合体及NVLink远端访问/TMA/设备同步 |
| 分配、BF16输入copy、视图及容器 | PyTorch/Python；FP8可由前序融合核直接写对称输入 |
| 模型末尾CP恢复 | BucketBuffer all-gather加自定义row gather；仅Prefill |

[CPU教学脚本](../assets/deepinfer-parallel-group-handoff/small-request-example.py)复用A5的完整精度mHC/专家参数，补固定router的正交分量和其他行，使A5原路由/结果保持；核四rank组、EP2替代组内/全局owner、本地pad、按source三元组乱序回源、A/B计数、逐行数学与CP恢复，以及Decode双来源不相加和E8副本映射。教学记录不是DeepEP线包或Mega workspace布局，FP64不模拟BF16/FP8、TMA/量化或网络。

本轮仅静态源码与CPU算例，未导入上游/PyTorch、执行真实多进程/GPU/EP/Graph或测质量性能。CP/DP/EP所选行衔接已补，额外Engram replica、任意EP边界、全套candidate-block/停止/抢占/异常拓扑与真实流并发仍未全核；Mega所选BF16的ring/流水和跨次launch已有续页，完整FP8及全部形状/调度/异常组合仍分别保留边界。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepEP随父pin为`93eb6eb238127e96c6d7a4a625a6dad158348509`，DeepGEMM为`1fc9c66975ee322d628b3288534ca0e9ce12a64d`。2026-10-21续读parallel config/groups、engine/worker/runner、NORMAL scheduler投票/placeholder、Decoder/MLP、EPHandle与dispatch/combine接口及combine原生延后epilogue局部；Mega group-rank wrapper、gate mask/副本选择、TokenSrcMetadata、SM100 BF16 dispatch/pull/写回/combine及FP8对应输入/scale/写回局部。未把局部源码阅读或CPU例子记为完整内核/并发/多卡运行验证。
