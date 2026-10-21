---
title: DeepInfer EPLB：负载统计、专家迁移与映射切换
type: implementation
tags:
  - inference
  - moe
  - expert-parallel
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer EPLB：负载统计、专家迁移与映射切换

EPLB（expert parallel load balancing，专家并行负载均衡）改变逻辑专家的副本数和物理位置，让多个 EP rank 分摊热点专家计算。它不改变模型的逻辑专家定义，也不让一个选中的专家因有副本就重复贡献多份输出。本版本先统计实际收到的 token–expert 任务，按历史窗口重算副本与放置，再搬运权重，最后原地更新路由映射。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、CP=1、稳定 Decode、周期重排已启用的正常执行路径。上一节的请求 A 已在 EOS 分支结束，本页回到它停止前的一次 MoE 调用，复用[MoE 算例](deepinfer-moe-execution.md)的输入、专家参数、逻辑选择 `[1,3]` 与路由权重 `[0.5,1]`；不让已结束请求再生成 token。EPLB 的历史来自整个 EP 组，本例额外给定两步汇总计数，不由 A 单独产生。迁移不搬 A 的 KV 或请求状态，也不等于服务层给请求选择推理副本。

## 1. 先区分逻辑专家、物理槽和副本数

逻辑专家 e 是模型中的函数 $f_e(x)$；物理槽 p 是某 rank 存放一份专家参数的位置。每 rank 固定持有 C 个槽时，`owner=p//C`、`local=p%C`。运行时维护三个张量：

| 张量 | 单层形状 | 含义 |
| --- | --- | --- |
| `physical_to_logical_map` | `[P]` | 物理槽 p 存哪个逻辑专家 |
| `logical_to_physical_map` | `[E,R+1]` | 逻辑专家各份副本的物理槽，未使用项为 -1 |
| `logical_count` | `[E]` | 每个逻辑专家的有效副本数 |

E 为逻辑专家数，P 为固定物理槽总数，R=P−E 为冗余名额；各层可以有不同布局。初始全局布局为 `[0,…,E−1,0,1,…]`，冗余名额轮流复制逻辑专家。HF 加载的 `_local_expert_ids` 使用相同初始映射选择参数，因此初始冗余槽读取相同逻辑专家的 checkpoint，不是随机初始化一个新专家。（`eplb/__init__.py:get_initial_global_physical_to_logical_map`；`hugging_face/weights.py:_local_expert_ids`。）

主模型和 DFlash 的 MoE 层都加入 EPLB manager；专家数、EP 组及权重 shape/dtype 相同的层分成一个组，复用兼容搬运缓冲，但每层单独统计、决策。`Manager.layer` 返回该层三个运行时视图，供 gate 和计数核读取。（`models/deepseek.py:_init_eplb`；`eplb/__init__.py:ExpertLoadBalancerManager`。）

## 2. 负载来自设备接收计数，不是 CPU 数路由列表

显式 MoE 将 `expert_count[layer]` 传给 DeepEP dispatch 的 `cumulative_local_expert_recv_stats`；Mega MoE 将同一计数张量传给 DeepGEMM。单 rank 的计数形状为 `[层数,C]`，单位是实际收到的 token–expert 任务。一个 top-2 token 通常贡献两项任务，每个逻辑选择只分给一个物理副本；不是同一个 token 对所有副本各计一次。

所锁 DeepEP `dispatch.cuh` 先汇总原始 expert 接收数，再计算对齐长度，计数器用 `atomicAdd(...,sum)` 累加原始数。所读 DeepGEMM BF16/FP8-FP4 Mega MoE 在收尾取 `num_recv_tokens`，清内部计数后用 `ptx::red_add` 累计到 EPLB 计数器。因此不能把对齐后的 GEMM 段长或预留容量当真实负载。（`models/v4_modules/mlp.py:dispatch/mega_moe_forward`；所锁 DeepEP `impls/ep/dispatch.cuh`；DeepGEMM `sm100_bf16_mega_moe.cuh`、`sm100_fp8_fp4_mega_moe.cuh` 的计数局部。）

`DeepseekForCausalLM.sample` 在 sampler 完成主验证及下一串 DFlash 调用之后执行 `expert_lb.step(is_prompt)`，在设备流依赖上排在这些 MoE 工作之后。step 先更新重排窗口、再更新运行负载统计，最后 `expert_count.zero_()`。所以统计覆盖本步真正做过的计算：包括主模型后来被拒绝的候选位置和 DFlash MoE 工作；它不等于已提交输出 token 数。

用于重排的 `_expert_count_window` 保存最近 W 个计入窗口的 step，形状为 `[W,层数,C]`。触发重排后，本 rank 按**旧的**物理到逻辑映射 `scatter_add_`，再在 EP 组 `all_reduce`，得到：

$$H_{t,l,e}=\sum_{r,p\in r}\mathbf1[M^{old}_{l,p}=e]N_{t,l,p}.$$

同一专家各副本收到的任务在这里求和；不能把某副本的计数当成该逻辑专家的全部负载，也不能将各副本的计数重复放大。

周期并非默认始终启用：所读 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` 默认 0，关闭周期搬迁；初始副本映射和运行负载统计仍可使用。示例配置可将它设为 30、窗口设为 3。启用时构造器要求 `0<W<=interval`，首次重排提前到约四分之一周期；普通 NORMAL prefill 默认跳过窗口/重排，另有显式开关使 prefill 后的下一 Decode 立即重排。本页小例选择已进入稳定 Decode 的完整窗口，不模拟这些强制提前时序。EP size≤1 时该 step 直接返回。（`eplb/__init__.py:step/_update_rearrangement`；`environ.py`；`examples/_config.py`。）

在常规周期中，W≤interval 使下次决策前窗口里的旧物理布局计数已被新布局的 step 覆盖；它不是可以永久跨映射解释的逻辑历史。prefill 强制提前等组合仍需按各自时序核对。

## 3. 策略先给热点副本，再把副本放到各 rank

`policy.py:rebalance_experts_global` 接收 H，在每层重新从“每逻辑专家一份”开始分配 R 个冗余名额；物理总数不变，不是在旧布局上无限加副本。它估计拥有 $c_e$ 份副本时，每份承担 $H_{t,e}/c_e$ 的任务。逐个尝试新增副本，以历史各步的最大每副本负载之和作为贪心指标。源码加入 `expert_id*1e-4` 的小偏移处理同分，再用 argmin 选择；这不是模型 gate 的 correction bias。

副本数确定后，`_batch_greedy_indices` 按每副本历史总负载稳定降序处理，保留每个副本的逐步负载向量。对下一副本，分别尝试放入每个未满 rank，选择使下式最小的 rank：

$$\sum_t\max_r\left(\sum_{p\text{ placed on }r}\frac{H_{t,M_p}}{c_{M_p}}\right).$$

每 rank 容量固定为 C，同分优先小 rank ID。最终对物理布局作排列，并用逆排列更新逻辑到物理的槽编号。保留逐步向量，是为了避免只看历史总量而忽略不同专家是否在相同时间达到峰值。

这些策略运算由 Python 循环调普通 PyTorch tensor 操作完成；在本初始化路径 H 位于 GPU，sort/gather/argmin 等也在 GPU，不是一个新的 EPLB TileLang 核。各 rank 对全归约后的相同历史执行同一策略，源码没有只由 rank0 生成新图再 broadcast 的发布步骤。

指标假设副本能近似均分未来任务，不含专家权重搬运成本、拓扑距离或服务延迟目标，也不是全局最优放置证明；gate 的散列副本选择和负载变化都可能使真实结果偏离这个预测。

## 4. 两步小张量：旧 `[0,1,2｜3,0,1]` 变成新 `[3,1,0｜3,1,2]`

设 E=4、P=6、两个 rank 各 C=3。为展示冗余，本例从开始就预留两份名额，使用六槽而非前页无冗余的四槽；重排过程中不扩容。竖线区分 rank，槽号仍为全局 0…5。旧布局是官方初始规则给出的 `[0,1,2｜3,0,1]`，副本数 `[2,2,1,1]`。给定两步原始物理计数：

```text
               rank0槽0..2     rank1槽0..2
step0          [1,6,2]         [8,1,6]
step1          [1,2,2]         [16,1,2]
```

按旧映射聚合后：

```text
H（列为逻辑专家0,1,2,3）=
[[2,12,2, 8],
 [2, 4,2,16]]
```

例如 step0 的专家 1 收到 6+6=12 项，不是 6，也不是 24。每步总计均为 24 项 token–expert 任务。省略微小同分偏移后的副本选择分数为：

| 正在分配的冗余名额 | 给专家0 | 给专家1 | 给专家2 | 给专家3 | 选择 |
| --- | --- | --- | --- | --- | --- |
| 第一份 | 28 | 24 | 28 | 20 | 3 |
| 第二份 | 20 | 14 | 20 | 约17.333 | 1 |

得到副本数 `[1,2,1,2]`。放置阶段先处理专家 3 的两个副本，再处理 1 的两个副本，最后处理 0、2；贪心结果为：

```text
physical_to_logical_new = [3,1,0 | 3,1,2]
logical_count_new       = [1,2,1,2]
logical_to_physical_new = [[2,-1,-1],
                           [1, 4,-1],
                           [5,-1,-1],
                           [0, 3,-1]]
```

旧布局实际给定的 rank 任务数为 step0 `[9,15]`、step1 `[5,19]`，逐步峰值和为 34；按新副本数均分历史任务后，新布局预测两 rank 每步都是 `[12,12]`，峰值和为 24。这是历史负载代理改善，不是 34/24 倍实测加速。

运行统计 `stats_logger` 的 `moe_lb` 用各层各步的“rank 最大任务数总和／rank 平均任务数总和”，本例为 34/24≈1.416667，越近 1 越均衡；重排日志中的 `rank_balance` 则用 mean/peak，方向相反。源码运行统计的默认间隔为 128，与重排窗口/周期是不同计数器。（`ExpertLoadBalancer._update_load_balance_stats/_log_rearrangement_metrics`；`engine/stats_logger.py:_moe_lb_ratio`。）

## 5. 搬的是专家权重及 scale，不是 token 或路由分数

`DeepseekForCausalLM._init_eplb:expert_comm_weights` 将 routed 专家的 gate/up 权重和 down 权重交给 balancer；若权重元素为 1 字节，还加入两组 `.sf` scale。必要的 `.mT` 调整通信视图，仍指向模型参数存储。shared 分支和逻辑 gate 参数不在这份搬运列表里。

因此一个目的槽所需的是同一逻辑专家的完整参数组合；只移动 packed data、不移动对应 scale，会让低比特计算读成另一组数值。教学脚本为 W1/W2 做 FP64 专家计算，为两组 scale 放身份标记并检查随专家一起迁移；没有模拟真实 packed 格式或 scale 解码。

对新旧布局，具体变化是：

| 目的位置 | 旧专家 → 新专家 | 来源 |
| --- | --- | --- |
| rank0/local0，全局p0 | 0 → 3 | 从 rank1/local0 复制专家3 |
| rank0/local1，p1 | 1 → 1 | 不动 |
| rank0/local2，p2 | 2 → 0 | 从本卡旧 local0 复制专家0 |
| rank1/local0，p3 | 3 → 3 | 不动 |
| rank1/local1，p4 | 0 → 1 | 从本卡旧 local2 复制专家1 |
| rank1/local2，p5 | 1 → 2 | 从 rank0/local2 复制专家2 |

新副本可以从任一旧副本取相同参数，不必坚持某个“主副本”。同一逻辑专家的多个新本地槽可以只接收一份，再本地复制。重排并不重新训练专家，也不把冗余副本额外加进 token 的 top-k。

## 6. 两条迁移路径怎样保护尚未读取的旧权重

通用 `expert_model_parallel_shuffle_inplace` 使用 PyTorch distributed 的 batched P2P，NVIDIA 路径由 NCCL 承担通信：

1. 先找本卡能满足的目的槽，把旧权重复制进接收缓冲，暂不覆盖原参数。
2. 对缺失专家，按逻辑 ID 找旧持有 rank 和新需要 rank；双方用相同 `_paired_sender` 规则配对，每 rank 对同一专家只收一次。收发按配置分桶，`batch_isend_irecv` 后逐个 `req.wait()`。
3. 在这些依赖之后，把接收缓冲复制回真正的专家参数槽；未变化槽不写，多份目的槽复用已接收的数据。

本例 rank0 的旧 local2 专家2还要发送给 rank1，不能先用专家0覆盖它；旧 local0 专家0也必须先保存在缓冲里，才能接收专家3。教学脚本同时演示了直接逐槽原地复制会破坏后续源数据的反例。

单机路径仅在所选 GPU EP 组位于允许的 NVLink 域时选择。第一次迁移分配 PyTorch symmetric-memory 镜像并 rendezvous，取得各 rank 的 IPC buffer；镜像只容纳一层参数，逐层复用：

1. `ep.barrier().wait()`，确保上一层镜像已经读完。
2. 每 rank 将本层全部参数复制到自己的镜像，再次 barrier 等所有镜像就绪。
3. 卡内和远端目的槽都从只读镜像读取，覆盖真实参数不会破坏镜像源；同专家多目的槽再本地复制。

它省去逐专家的 NCCL P2P 收发，仍有 barrier、镜像拷贝和 peer 读取。这里没有新写一个 TileLang 迁移核，主要是普通 PyTorch `copy_`、分布式通信和 symmetric-memory/IPC 接口。（`eplb/shuffle.py` 两条 shuffle 及各规划 helper；`ExpertLoadBalancer._initialize_shuffle`。）

## 7. 权重搬运后才发布映射；发布不是并发双版本路由

`ExpertLoadBalancer._rearrange_experts` 的关键顺序是：

```text
旧映射 + 旧计数窗口 → 全归约的逻辑负载 H
H → next_physical_map / next_logical_map / next_count
shuffle(old_map, weights, next_map)
physical_to_logical_map.copy_(next_physical_map)
logical_to_physical_map.copy_(next_logical_map)
logical_count.copy_(next_count)
```

`next_*` 是准备中的目标，不会先交给 gate 使用。三张正式映射通过 `copy_` 更新内容，参数也原地写回，保持 Tensor 存储地址、形状和已有层视图有效；这使后续 CUDA Graph replay 仍能沿既有指针读新内容，而不是重新绑定另一组 Tensor。

一致性依赖所读 worker 的串行提交及设备流次序：

- 显式 MoE 的 DeepEP dispatch/combine 使用 `current_stream_wait()` 把通信完成依赖接回计算流；Mega MoE 也是计算流上排队的专用调用。旧 MoE 的参数读取、路由/handle 消费在本轮既有依赖中完成后，才轮到后面的迁移写入；旧 dispatch handle 用于同轮 combine，不拿新映射重新解释旧路由。
- `expert_lb.step` 位于 `model.sample` 尾部，主模型与 DFlash 已提交相应工作。重排里的统计、拷贝、wait/barrier 和后续 map copy 按源码依赖执行，下一次主模型路由排在它们之后；迁移中不会另起一个同层 gate 去使用“仍旧但参数已变”的映射。
- `_rearrange_experts` 显式允许同步，规划中的 `.tolist()` 需要设备结果，rank0 还有开始/结束的 `torch.cuda.synchronize()` 用于计时。`allow_cuda_sync` 本身只是放宽同步调试限制，不是一个完成等待；正确次序仍来自流依赖、通信 wait/barrier 和拷贝顺序。

所以正式映射的三个 copy 不是跨张量原子指令，也没有“旧路由继续运行、新路由同时接管”的双版本协议。所选单 worker 提交流中，下一次 gate 不插在这些 copy 中间，才会看到匹配的映射、计数和权重。这里只说明正常执行依赖，不覆盖通信失败后的恢复事务或任意外部并发访问。（`models/deepseek.py:sample`；`models/v4_modules/mlp.py:forward`；所锁 DeepEP `utils/event.py:EventOverlap.current_stream_wait`；`worker/model_runner.py:execute_sample`；`eplb/__init__.py:_rearrange_experts`。）

ZOS 重叠的是下一轮 GPU 前向与上一轮 CPU 后处理，不表示两轮 MoE 可以绕过这里的设备顺序同时改读参数。CPU 提交旧采样结果不需要重读专家矩阵；专家重排也不会修改已产生的 token ID、逻辑 KV 进度或请求停止状态。重排有同步和搬运成本，不能从 ZOS 名称推断它没有暂停。

## 8. A 的逻辑选择不变，物理位置和目的 rank 改变

所读 DeepGEMM Mega gate 对每个选中的逻辑专家使用：

$$d=(source\_ep\_rank+token\_row\times23333)\bmod logical\_count[e],\qquad p=logical\_to\_physical[e,d].$$

它只选择其中一份副本，原先按逻辑分数算出的路由权重不再除以副本数。本例 A 为 source rank0/row0，选中逻辑 `[1,3]`：

| 逻辑专家 / 权重 | 旧物理位置 | 新物理位置 |
| --- | --- | --- |
| 1 / 0.5 | p1，rank0/local1 | p1，rank0/local1 |
| 3 / 1 | p3，rank1/local0 | p0，rank0/local0 |

两次都计算 $0.5f_1(x)+f_3(x)$，shared 分支也不变。复用前页 FP64 参数得到同一个四维输出 `[-1.003861,-1.989050,2.358182,0.514663]`。脚本还检查“先发布新图、旧权重尚未搬”会让 A 错读专家0，不能得到原结果。

这是一组精确算术的复制/路由一致性示例，不证明真实低精度 kernel 在不同 batch、物理调度和归约顺序下逐位一致，也不将散列分流视为每步严格平均。（所锁 DeepGEMM `epilogue/sm100_mega_gate.cuh:store_topk_token`。）[DeepEP combine数值路径](deepinfer-moe-combine-paths.md)进一步说明：允许多次归约时，物理owner/域变化可能改变BF16部分和与去重后的读取顺序；该变化不同于权重或映射错配。

主模型和 DFlash 的 Graph 怎样保持这些输入地址、为何较小桶更新也能被 DFlash 读到，以及重放时 gate 怎样取得新映射，见[CUDA Graph 执行](deepinfer-cuda-graph-execution.md)。该页区分捕获的固定指针与每轮写入的张量值，不把地址保持视为迁移可与在途计算任意并发。

## 9. 实现分工与验证范围

| 工作 | 所选实际实现 |
| --- | --- |
| 逻辑 gate、选物理副本、普通/融合专家执行 | 既有 DeepGEMM、DeepEP、TileKernels 路径；本轮加读 Mega gate 映射和接收计数局部 |
| 原始 physical 任务计数 | DeepEP CUDA `atomicAdd` 或 DeepGEMM Mega MoE 的设备累计指令 |
| 环窗口、scatter_add、统计、策略 sort/gather/argmin | Python 循环调普通 PyTorch；运行时张量在 GPU |
| 逻辑负载全归约、统计全收集 | `torch.distributed`，NVIDIA collective 后端 |
| 卡内拷贝、NCCL P2P 缓冲与回写 | Python 列表规划、PyTorch `copy_` / P2POp / batch_isend_irecv / wait |
| 单机镜像迁移 | PyTorch symmetric-memory rendezvous、IPC peer 视图、copy/barrier |
| 正式三映射更新 | 普通 `copy_`，保持地址；不是自定义原子换图核 |

[CPU 教学脚本](../assets/deepinfer-eplb-expert-migration/small-token-example.py)以 NumPy FP64 解释策略和专家算术，检查计数守恒、两次副本选择、逐步向量放置、正反映射、两类迁移的快照/缓冲语义、W1/W2/scale 身份、地址保持及 A 输出不变。未导入或运行上游策略、模型、PyTorch、NCCL/IPC、CUDA Graph 或设备核；策略的真实 FP32 同分边界和流同步没有由这个算例复现。源码自带的策略结构/确定性测试只作核读，没有执行。

尚未完整核验 Prefill 强制提前与跨阶段窗口的全部组合、跨节点通信及故障恢复、全部设备同步内部和外部 TileKernels 分支；没有模型质量、性能或兼容性实测。所选重排主线已补，不再将“完整 EPLB 搬迁”笼统留作同一待办。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮核 EPLB state/manager/window/stat、policy 全文、两条 shuffle 与 helper、模型初始化/通信权重视图/加载初始映射、sample 调用位置和 worker/MoE 等待、所列配置与日志；复用已有 MoE/DSpark/输出日程。未运行上游测试、真实模型或设备。
- 父仓库锁定 DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509` 和 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。补核 DeepEP dispatch 的未对齐计数与 EventOverlap，DeepGEMM BF16/FP8-FP4 Mega MoE 的累计计数及 Mega gate 副本映射局部；不视为完整通信设备流水或第三方 symmetric-memory/NCCL 内部核验。
