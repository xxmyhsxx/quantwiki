---
title: DeepInfer BucketBuffer：原生 all-gather、流依赖与会话复用
type: implementation
tags:
  - inference
  - cuda
  - kernels
  - distributed
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer BucketBuffer：原生 all-gather、流依赖与会话复用

BucketBuffer 为 CP 提供已注册的对称通信存储。DeepInfer 在 Prefill 先提交 KV 投影的 all-gather，让计算流继续投影 query，等到压缩器需要完整输入时才建立消费依赖。结果引用会话中的存储，而非独立快照；正确性同时依赖生产者到通信、通信到消费者、消费者到下一次覆盖的顺序。退出 Python session 不会自动完成这三种同步。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、所锁 NVIDIA DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`。主例是[CP 行布局](deepinfer-context-parallel-layout.md)中 A 的六 token `[4,1,0,3,1,4]`、CP=2、同 NVLink 域 Prefill；RDMA/混合分支单独说明。本文静态核读 Python、C++、CUDA launcher/设备体及驱动调用，不把 NumPy 算例称为真实通信、CUDA 内存模型或硬件复现。

## 1. all-gather 在调用时提交，getter 只延后消费

`V4Attention.forward`进入 `userbuffer.cp_session` 后，先用 `_make_cp_gather_getter(projected_kv, True)` 调用 `CPManager.all_gather`，立即进入 DeepEP session wrapper 和原生 runtime；它不是等 getter 执行时才发通信。随后在当前计算流 C 投影 Q/SWA，SWA norm/RoPE/cast 完成后再提交另一笔 all-gather，然后计算 Q_B/index-Q。压缩器通过 `_store_main_kv` 调 getter 消费第一笔结果，组装 Prefill SWA 时才调第二个 getter。两笔通信在同一通信流 T 中排队，不能推定它们同时传输。（`models/v4_modules/attn.py:_make_cp_gather_getter/forward/_prepare_swa_kv/_store_main_kv`。）

```python
# 简化调用关系，省略形状与其他参数；不是可直接运行的上游接口示例。
with userbuffer.cp_session():
    get_projected = userbuffer.cp.all_gather(projected_kv)  # 已提交
    q_a, swa = project_q_and_swa(...)
    get_swa = prepare_and_launch_swa(swa)                 # 已提交第二笔
    q_b, index_q = project_q_b(q_a)
    compress_and_store(get_projected())                  # 此处建立读取依赖
    gather_swa_into_prefill_work(get_swa())
```

这里的重叠是允许计算与通信并行推进，不是固定时间收益。某次通信可能在 getter 前已完成，也可能让后续消费者等待；CPU 提交顺序不等于 GPU 完成时间。（`attn.py:forward`；`parallel_utils/cp.py:all_gather`。）

## 2. session 怎样把输入放进对称存储

`BucketSession.__enter__`将本会话分配偏移归零，临时包装 collective 方法；`allocate`用 `storage.narrow(...).view(...)`返回视图，按 64 字节向上对齐，容量不足则报错。整个 BucketBuffer 的分配还要求 2 MiB 对齐。创建视图和重置偏移不清零、不复制、不等待 GPU；同一会话只允许一个通信 group，跨 rank 的 collective 顺序、shape 和存储布局必须匹配，局部检查不能代替这种一致性。（DeepEP `buffers/bucket.py:BucketSession`；`common/compiled.cuh`；DeepInfer `userbuffer.py:allocate_cp`。）

本例给定投影行 $z_j=(j+1,10(j+1))$，仅用 FP32 演示字节位置；真实投影/压缩格式仍以模型路径为准：

```text
rank0 外部 projected：[z0,z1,0,0]  shape[4,2]，32字节
rank1 外部 projected：[z2,z3,z4,z5] shape[4,2]，32字节
每rank目的区域P：shape[2,4,2]，64字节，offset=0
```

纯 NVLink 的 all-gather 接受连续的外部源，session 只分配完整目的区域 P，原生 copy engine 直接从源读取，包含必要的本地分片复制。纯 RDMA/混合路径不接受这种外部源，wrapper 先用普通 `torch._foreach_copy_`拷到注册区域的本 rank 分片，再提交原生通信。外部源非连续时，DeepInfer 的 `CPManager`更早分配完整区域、取本 rank 分片并 `copy_`；不能泛称所有输入都零暂存。（DeepEP `BucketSession._collective_func`；DeepInfer `CPManager.get_inplace_tensor/all_gather`。）

SWA 则主动走注册存储：`_prepare_swa_kv`先分配完整区域 S 并取本 rank 分片，将它传作融合 norm/RoPE/cast 算子的输出，再 all-gather。若教学 S 同为64字节，其 offset=64，与 P 不重叠；真实区域大小按实际 shape/dtype 累计。已注册源必须是完整目的区域中的本 rank 连续分片。（`attn.py:_prepare_swa_kv`；DeepEP `BucketBuffer::all_gather`。）

## 3. 计算流到通信流：先等生产完成，再交换分片

C++ `BucketBuffer::all_gather`取 ATen 当前 CUDA 流 C，另从 `getStreamFromPool(true)`取得 DeepEP 通信流 T。`comm::stream_wait(T,C)`在 C 当前提交位置记录 event，再在 T 插入等待；因此早于提交点的投影或暂存复制先完成，T 才读取源。它不会等待 C 将来尚未提交的所有工作，也不把 CPU 阻塞到生产结束。（DeepEP `csrc/buffers/bucket.hpp:all_gather`；`csrc/comm/stream.hpp`。）

同 NVLink 域的 `launch_all_gather`不启动数据搬运 CUDA 核，而构造“源地址、每个 peer 的对称目的地址、字节数”列表，在 T 上顺序提交：

1. **入口信号。** 每 rank 向其他 rank 的信号槽写本次序号，再等其他 rank 达到该序号；各 rank 均已走过自己的生产者 event，才推进复制。
2. **push 分片。** 每 rank 将自己的源写到每个 peer 目的区域的同一 rank 分片；外部源还复制到自己的目的区域。注册分片原地输入不需要再复制本地一份。
3. **出口信号。** 复制后写下一序号并等 peer。每个 rank 走过该出口后，目的区域的各分片均已到位，再记录完成 event E。

底层 `copy_engine_push`调用 `cudaMemcpyBatchAsync`，设置源按 stream 顺序访问、优先与计算重叠；`copy_engine_sync`用 `cuStreamBatchMemOp`提交64位信号写/`GEQ`等待。它们是自定义 C++ 封装的 CUDA runtime/driver 操作，不是 PyTorch 张量拼接，也不是 NCCL host all-gather。（DeepEP `csrc/kernels/bucket/all_gather.hpp`；`csrc/kernels/driver/driver.cpp`。）

本例每个 rank 的 P 最终都是 `[z0,z1,0,0,z2,z3,z4,z5]`，通信只恢复 rank 拼接内容；原始顺序仍需 `reverse=[0,1,4,5,6,7]`的后续 gather。信号序号存在 BucketBuffer 的 context 中，每笔 NVLink all-gather增加两次，不因新 session 将分配偏移归零而重置。`increase_seq_idx`明确拒绝 CUDA Graph capture；这与 Prefill eager、Decode 不启用该 KV all-gather的路径一致，不能将它等同于[Decode Graph 的 metadata 广播](deepinfer-cuda-graph-execution.md)。（`bucket.hpp:seq_indices`；`driver.cpp:increase_seq_idx`。）

## 4. wait 等的是通信 event，还可能提交后处理

`stream_control_epilogue`在 T 上记录 E，Python `BucketBuffer.all_gather`将 E 包成 `EventOverlap`并注册原生 epilogue。`handle.wait()`先调用 `EventHandle.current_stream_wait`，让**调用 wait 的当前流**等待 E；随后执行一次 hook，取得结果并在需要时提交后处理。它不调用 `cudaEventSynchronize`或全设备同步；返回张量时，GPU 仍可能没有执行完，只有后续同流消费者得到先后保证。（DeepEP `utils/event.py:EventOverlap`；`csrc/utils/event.hpp:EventHandle`；`BucketBuffer.all_gather`。）

纯 NVLink 原生 epilogue直接返回存储视图。跨节点路径还在当前流提交出口 barrier；session wrapper若有外部目的张量，再于当前流提交 `_foreach_copy_`。因此 wait 不只是查询 event：跨节点完整可读边界包含 epilogue，外部目的还包含拷出。hook执行后清空，第二次 wait没有再次返回原结果；DeepInfer getter后接 `.view(...).flatten(0,1)`，必须在会话内消费一次，不能把它当可反复求值的函数。（DeepEP `bucket.hpp:all_gather` epilogue；`BucketSession._wrap_handle`；DeepInfer `CPManager.all_gather`。）

本例两笔通信的依赖可写成：

```text
C：投影P ─→ Q/SWA ─→ Q_B ─→ wait(E_P) ─→ 压缩/存KV ─→ wait(E_S) ─→ gather S
T：   等C生产P ─→ AG(P) ─→ E_P ─→ 等C生产S ─→ AG(S) ─→ E_S
```

第二笔通信所用的C生产event记录点早于 C 的 `wait(E_P)`，不会形成“C等T、T又等C后续”的环。Q_B可与 AG(P) 重叠，AG(S)也可能与压缩工作重叠，但同流顺序和资源竞争仍限制实际并行度。CPU教学只核这些先后关系，不给时间或速度。（`attn.py:forward`；`bucket.hpp:all_gather`。）

## 5. session 何时可复用：消费者必须排在下一次覆盖之前

`BucketSession.__exit__`只删除临时包装方法，`CPManager.session`清空 Python 会话指针；没有隐式 wait、barrier、clone 或 GPU drain。进入下一会话前的安全由调用者保证。保留 handle、张量引用或完成通信 E，均不能单独证明消费者已经读完。（DeepEP `BucketSession.__enter__/__exit__`的明确约定；DeepInfer `CPManager.session`。）

所选主线的安全依赖是：getter和消费者在 C 排队，消费者读取 P/S 或将其 gather到独立输出，然后才提交下一会话的写入/通信。下一笔 T 等 C 的生产标记，包含 C 上此前消费者；NVLink入口信号还要求所有 rank 都已走到该位置，避免快 rank先覆盖慢 rank尚在读取的区域。因此 CPU 可以在 GPU 仍工作时重置分配偏移，实际覆盖仍位于读完之后；安全条件是设备依赖，不是 CPU 必须等空 GPU。

具体消费者：压缩核从 P 读取并写 cache/state；SWA row gather写到独立 Prefill工作缓冲；YoCo boundary和模型末尾的 row gather也在会话内先提交独立输出，后续使用的是输出。`with`退出时这些核可能仍在运行，同流排队使下一次复用不越过它们。（`attn.py:_store_main_kv/forward`；`models/v4_modules/yoco.py:yoco_boundary_compact`；`models/deepseek.py:forward`。）

两个反例决定该约束的含义：

- **晚读 alias。** 旧 P 的 Python视图一直存在，下一会话却从 offset0重写。之后再读取旧视图会看到新内容；需要跨会话保存时，应在复用前提交独立复制并建立正确依赖。
- **另一流尚在读取。** C 上 wait/消费不能保护未经衔接的流 D。即使 D已等待通信 E，下一次 C/T覆盖也可能越过 D 的读取；还需要 D消费者完成→下一次覆盖的依赖。只有 C→D 的“数据就绪”依赖不够。

源张量也必须保持内容稳定到通信读完。正常 worker设置 `EP_AVOID_RECORD_STREAM=1`，原生 event持有输入 tensor引用；关闭该选项时走 `tensor.record_stream(T)`。它们用于存储寿命，不能冻结输入数值、保护任意跨流改写或阻止 session arena主动复用。正常同流 wait/消费后再释放的时序仍是前提；这里不声称任意异常退出会自动清理在途通信。（`worker/runtime_config.py:configure_worker_environment`；DeepEP `bucket.hpp:stream_control_epilogue`；`EventHandle.tensors_to_record`。）

## 6. RDMA 和混合路径的完成边界不同

| 拓扑 | 提交到通信流的工作 | wait 后的原生 epilogue |
| --- | --- | --- |
| 纯 NVLink | 入口CE信号、批量复制、出口CE信号 | 返回视图；E前已完成出口协议 |
| 纯 RDMA | cooperative CUDA核，入口barrier后用NCCL GIN发put | 当前流出口barrier，flush所需请求再同步，形成完整可读边界 |
| RDMA+NVLink | CUDA核按peer/QP发分块put并附tail信号；CE等待每块每QP tail，再转发给本域peer | 当前流出口barrier；tail已确认put，所选调用不再flush数据put |

纯 RDMA核返回只说明发出了请求，不应把其后 E单独解释为全体远端写入已完成。混合launcher先复制本地分片，再按chunk等待所有RDMA peer的每QP tail；即使某QP分得零字节也发信号，避免CE永久等不到。随后将到达的远端分片复制给NVLink peer。入口清tail、barrier、tail到达、CE转发和出口barrier共同构成协议。（DeepEP `csrc/kernels/bucket/all_gather.hpp`；`impls/bucket/all_gather/rdma.cuh/hybrid.cuh`；`csrc/buffers/bucket.hpp`；`comm/barrier.cuh`。）

Python接口要求 `num_sms=0`，且理论SM查询返回0，但原生launcher在纯RDMA使用设备SM数的grid，混合路径使用每RDMA peer一个CTA。只有所选纯NVLink数据搬运是CE路径，不能把这个参数或接口注释推广成“所有all-gather不占SM”。GIN使用NCCL设备通信接口和注册window，BucketBuffer构造时还调用host `ncclAllGather`核对context ID；这里只是本轮数据搬运不调用host collective，不能说整个实现与NCCL无关。（同上launcher与设备体；`comm/handle.cuh:NCCLGin`；`bucket.hpp:BucketBuffer`构造函数。）

## 7. 操作分工与教学验证

| 工作 | 实现归属 |
| --- | --- |
| session包装、getter/handle、offset、shape检查 | Python；不产生设备完成保证 |
| narrow/view/flatten、必要的copy/暂存/拷出 | PyTorch/ATen张量操作，复制在当前流排队 |
| C/T取流、event记录及wait | 原生扩展调用ATen CUDA stream/event，底层CUDA流依赖 |
| NVLink CE描述符、批量复制与信号 | DeepEP C++原生封装CUDA runtime/driver；不是TileLang/Triton核 |
| RDMA/混合/出口barrier | DeepEP JIT CUDA核、NCCL GIN设备API，混合路径另用CE |
| 压缩、SWA norm/RoPE/cast、reverse row gather等消费者 | 既有模型专用算子；不由BucketBuffer计算Attention或压缩 |

[CPU教学脚本](../assets/deepinfer-bucketbuffer-communication/small-request-example.py)用A相同token/mirror、人工FP32投影核对分片写入、rank拼接/reverse、两个64字节区域与下一会话覆盖。另用显式依赖图检查生产→通信→消费→复用、允许重叠、跨rank慢消费者保护，并构造缺少wait的旧数据、延后读alias、只保持源引用却修改数值、跨流缺少消费完成依赖等反例。图中的节点是教学先后关系，不是CUDA执行模拟器；断言不能证明真实事件/驱动/GIN内存语义。

本轮未导入上游或PyTorch、编译运行DeepEP/CUDA/NCCL、多进程通信、Graph或测质量性能。已加深所列原生通信/同步主线；[CP、Attention DP与EP衔接](deepinfer-parallel-group-handoff.md)继续核所选rank映射、阶段协调、本地行进入专家与回源及Decode副本。NCCL/驱动内部、注册/拓扑建立与销毁全部细节、错误恢复、任意并发多流及全部设备/网络组合仍未全核。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；所锁DeepEP为`93eb6eb238127e96c6d7a4a625a6dad158348509`。2026-10-21续读CPManager/userbuffer/Attention/YoCo/末尾消费者和worker环境；DeepEP session、EventOverlap/EventHandle、C++BucketBuffer/stream/barrier、all-gather三拓扑launcher、CE驱动封装、RDMA/混合设备体、GIN及barrier相关局部；上游session测试仅静态阅读，未运行。
