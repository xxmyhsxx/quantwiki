---
title: DeepInfer fork/COW：前缀共享、尾块克隆与来源归还
type: implementation
tags:
  - inference
  - kv-cache
  - serving
  - cuda
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer fork/COW：前缀共享、尾块克隆与来源归还

fork 从已有请求的已计算前缀建立新分支，先共享 block ID 并增加引用，避免重算和整段复制；分支接入执行前，再为可能写入的尾部和可变 state 建立私有存储。这里的 COW（copy-on-write，写前复制）由调度器显式规划，不是操作系统页写异常，也不是每次 KV store 自动检查引用计数后复制。只读前缀的长期引用、等待 clone 完成的来源引用，以及设备在途访问的执行顺序，需要分别跟踪。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、CP=1、同一 engine 线程的正常 fork 接入。回到 A 的 EOS 前、已完成来源计算且尚未提交下一步写入的边界：已提交7个 token `[4,1,0,3,1,4,2]`，KV有效长度6，下一anchor2在位置6待算。复用[YoCo算例](deepinfer-yoco-kv-lifecycle.md)的教学缓存与state，给定原token block_size=4、A的block table `[2,5,7]`、state ID=3。物理ID和小载荷为教学值，不是实际模型分配；其余在途问题在第6节单独讨论，不能把来源已稳定的主例推广为任意时刻的并发快照。

## 1. fork 先复制请求账本，暂不复制设备字节

`Scheduler.fork_seq` 要求已计算前缀长度大于0、block table非空，并拒绝cached prefix的prompt logprobs。它复制CPU token向量，创建新 `Sequence`：保留request身份，使用新的 `seq_id/branch_id/arrival_time`；可替换最后一个token。新 `SequenceData` 将当前列表作为新分支的prompt，不能沿用父分支的输出长度解释它。主例把最后anchor2改成4，前6个已计算token仍相同。

新分支的cache进度被设为：

$$K_{child}=\min(K_{parent},L_{child}-1).$$

即使父列表最后token已经算过，新分支仍留下一个anchor位置可重算。这里设置的是账本有效长度，不是立刻裁剪物理table或清零state。新MTP状态不继承父proposal pool槽和draft列表；完成前缀分支另设置一项 `sp_token` golden控制，正式接入时再分配自己的MTP槽。本页不展开golden override的完整概率行为。（`csrc/engine/scheduler.hpp:fork_seq`；`sequence.hpp:SequenceData/Sequence/MtpState`。）

默认 `blocks=None` 时，新分支先复制父的block ID列表，而非复制每块数据；指定blocks的自定义分支不在本例范围。随后对继承的**整个table**调用 `pin_blocks`，对父state调用 `pin_block`。这里pin表示C++引用计数加一，不是PyTorch pinned CPU memory。主例包括尚未有效使用的预留block7：

```text
fork前：A拥有 block2/5/7，state3，各ref=1
fork后：child也持有这些ID，各ref=2
尚无GPU clone，也没有child私有state
```

子分支不会接管父的唯一所有权。父可以继续持有自己的引用，父结束也只能减掉自己的一份；剩余子引用阻止来源被其他请求重新分配。（`scheduler.hpp:fork_seq`；`block_manager.hpp:Blocks.allocate/pin_block/free`。）

## 2. 两条接入路径的尾块规则不同

源码用 `prompt_incomplete = K_parent < L_parent-1` 决定新分支先进入waiting还是prompted。主例6<7−1为False，走完成前缀的Decode接入；将同一已有前缀放到更长列表中，则可走未完成Prefill接入。以下两种情况是独立分支，不是同一个child先后都执行。

| 接入路径 | 保留共享的完整块 | 分离可写尾部的实际规则 |
| --- | --- | --- |
| 完成前缀→Decode | 最后一个已计算块之前的块 | 复制最后一个已计算块，**即使K正好块对齐**；移除更后面的旧预留块 |
| 未完成Prefill，fork branch以`_`开头 | `floor(K/B)`个完整块 | 仅K%B非0时复制半块尾部；为后续工作分配新块，移除其余旧预留块 |

Decode接入在 `_schedule_decode` 中对 `prompted` 的fork条目操作，要求能分配一个新块及一个新state。计算 `n=ceil(K/B)`，复制 `old_table[n-1]` 到新块，并将child table截到n块。它没有检测“对齐末块一定会被写”；这是当前实现明确选择的保守复制规则。随后普通 `_append_slot` 可按本轮需要补充容量。（`scheduler.hpp:_schedule_decode/admit/_append_slot`。）

未完成Prefill在 `_schedule_prefill` 中用branch的前导`_`识别fork，官方benchmark也按这个约定命名；接入后去掉标记。它保留 `floor(K/B)` 个完整块，分配其余需求；只复制存在的半块。不能把此实现描述成任意branch名或任意共享table都自动具备通用COW。资源暂不足时等待，已pin的来源仍须保留；尚未接入就abort/超过限制的分支另走finished/ignored归还，不能凭空释放一组从未分配的clone目的。（`scheduler.hpp:_schedule_prefill`；`examples/benchmark.py:fork_request_batch`。）

主例的Decode克隆计划为：

```text
K=6，B=4，ceil(K/B)=2
共享block2：原位置0–3，之后只读
block5 → 新block9：包含原位置4–7对应的主/index KV区域
旧预留block7 → 0：不复制，只在稍后释放child那份引用
state3 → 新state4

child table：[2,9]，child state：4
A的table：[2,5,7]，A的state：3
```

`(src,0)` 中0是特殊目的，表示跳过数据复制但记录待unpin来源；不是将字节写入保留的dummy block0。若K=8，Decode仍复制block5；相同K的未完成Prefill则保留 `[2,5]`，为后续分配新块，不复制对齐尾块。这一差别在教学脚本中分别断言。

## 3. 为什么尾块和 state 必须在写前分离

以C2为例，B=4意味着一个物理块每个source流有2个压缩记录。K=6时block5已经包含有效组 `(4,5)`，同块第二条记录将来可被分支自己的 `(6,7)` 更新。若两分支继续写同一个block5，一方生成的新KV会改变另一方的历史。复制到block9后，child未来写第二条记录不会改变A的block5；block2则继续只读共享。

block复制按 `blocks[0].nbytes()` 搬整块，包含所有实际存储的主/index source区域、data/scale和对齐字节，不是按原token数切片后只搬有效尾部。带过去的无效/预留字节仍由child的有效长度、索引和后续覆盖约束；整块复制不把它们自动变成有效历史。（`scheduler.hpp:clone_and_zero_states_and_blocks`；[YoCo布局与范围](deepinfer-yoco-kv-lifecycle.md)；`worker/cache_engine.py:KVCacheManager.process`。）

state无法作为只读前缀一直共用：它包含各层SWA环形缓存和source的压缩score/latent等可变状态。两分支追加token时，会更新不同的窗口和半组状态。因此 `_clone_state` 分配新state ID、登记 `(旧,新)`，并马上把child的state句柄改指新ID；复制内容随后由设备完成。K为奇数时，未完成的C2半组尚未发布为主KV，必须从state带走；仅复制主压缩缓存不足以续算。（`scheduler.hpp:_clone_state`；`cache_engine.py:StateBlock`；`cuda/compress.py`。）

这与YoCo同请求的层间alias不同：YoCo决定一个请求内哪些来源层真正占KV空间；fork复制的是整个请求block/state槽。child内部的各层视图仍按相同拓扑指向child槽，不需要为每个consumer独立克隆一次。（`cache_engine.py:GPUCacheInterface/KVCacheManager.process`。）

## 4. 实际搬运通过 C++ 扩展调用 CUDA 异步复制

engine在scheduler返回后立即取 `clone_states/clone_blocks/zero_states`，调用worker的 `clone_and_zero_states_and_blocks_on_default_stream`。此方法最终进入C++扩展：

```cpp
auto stream = get_current_stream();
cuda_copy_async(dst, src, bytes, stream);
```

NVIDIA的 `cuda_copy_async` 实现调用 `cudaMemcpyAsync(...,cudaMemcpyDefault,stream)`；`get_current_stream()` 取得ATen当前CUDA流。虽然worker方法名写default_stream，这个函数体没有另行切换流。所读正常engine日程在当前流提交复制，随后同一worker提交前向；不能仅按名字推定任意调用环境都强制流0。（`worker/base.py:clone_and_zero_states_and_blocks_on_default_stream`；`csrc/engine/scheduler.hpp:clone_and_zero_states_and_blocks`；`csrc/cuda_utils.cpp`。）

这是一条自定义C++扩展入口，但此处的数值搬运由CUDA runtime异步复制完成，没有KV反量化/重新量化，也没有为这次clone调用Triton或TileLang计算核。若 `zero_states` 列表非空，另有ATen张量 `zero_()`；主例正常fork的两张clone计划不要求把新目的先清零。

函数返回两个来源ID列表：state来源和block来源，供稍后unpin。clone计划是scheduler内部vector的借用NumPy视图，下一次schedule会清空重用；返回的unpin数组也借用C++静态vector，不能跨下一次相同clone调用继续持有。engine在本步消费计划，并在下步新clone前完成该批延后unpin；这些CPU列表寿命与GPU复制完成是两个条件。（`pybind_scheduler.cpp:SchedulerOutputs.clone_states/clone_blocks`；`scheduler.hpp:_schedule/clone_and_zero_states_and_blocks`；`llm_engine.py:step/DeferredRelease`。）

## 5. clone 不再加一份 pin，原 fork 引用延后归还

fork已经给每个继承来源加了一个引用。分离尾块/state时，没有再为clone加第三份引用；child不再长期使用的旧来源引用暂时留在待unpin列表中，用来保护异步复制。旧完整共享前缀不进该列表，它仍是child长期拥有的引用。

engine提交复制后，`collect_clone_unpins`记录 `clone_done_evt`。本步 `pre_sampler_sync` 调 `DeferredRelease.release` 时，先等待该event，再将state/block来源交给 `unpin_blocks`。pybind的unpin直接绑定同一个 `BlockManager.free_blocks`，引用归零才进入free队列。复制API返回不表示DMA完成，不能在返回时就提前unpin。（`llm_engine.py:DeferredRelease.collect_clone_unpins/release`；`pybind_scheduler.cpp:BlockManager.unpin_blocks`；`block_manager.hpp:Blocks.free`。）

下表给出一个父已稳定、随后先放掉自己所有权的分支，突出待复制来源的保留。若父仍活跃，它的那一份继续保留，不能照表一并减掉。

| 阶段 | block2 | block5 | block7 | 新block9 | state3 | 新state4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 只有A | 1 | 1 | 1 | 0 | 1 | 0 |
| fork完成pin | 2 | 2 | 2 | 0 | 2 | 0 |
| 目的已分配、复制尚待完成 | 2 | 2 | 2 | 1 | 2 | 1 |
| A放掉自己的引用 | 1 | 1 | 1 | 1 | 1 | 1 |
| clone event完成、尚未unpin | 1 | 1 | 1 | 1 | 1 | 1 |
| 延后unpin旧尾块/预留块/state | 1 | 0 | 0 | 1 | 0 | 1 |
| child结束并归还自己的资源 | 0 | 0 | 0 | 0 | 0 | 0 |

block2在A结束后仍不能给别人，因为child仍读取它。block5/state3在复制完成前也不能归零，即使child的table/state句柄已换成9/4。句柄更新完成、字节复制完成、来源归还完成，不是同一时刻。

教学反例是：在launch返回时提前减child的来源引用，父再结束，旧尾块ref变0，被新请求写入；较晚执行的复制就读取新请求字节。引用计数只知道所有权，不知道某个DMA何时结束，正确等待由engine负责，不能期望 `Blocks.free` 自己发现并阻止这个错误。

## 6. clone 结束与在途推理结束保护不同的访问

所选执行顺序可概括为：

```text
旧来源设备写入 → clone读来源 → clone event
                                 → 当前主前向 → 当前采样 → sample_end event
CPU：提交clone → 提交当前前向 → 后处理上一轮 → 提交当前采样
    → pre_sampler_sync等待clone event、unpin相关来源
```

同一当前流的顺序保证clone先完成、child前向再读新目的；若复制依赖其他流的写入，还必须有匹配流依赖。`clone_done_evt`位于当前前向之前，所以它完成不表示当前前向、采样或所有设备工作均结束。`sample_end_evt`另用于worker后处理所消费结果的完成等待；两者不能互换。（`llm_engine.py:step`；`worker.py:execute_model_step/_post_process_step`；`DeferredRelease`。）

在途推理仍会读取的共享前缀，要由相应活跃请求继续持有；parent还要写自己的旧尾块/state，也必须保有自己的引用。来源不再承担clone后，该次待unpin引用可以释放，剩余owner保护后续访问。即使CPU先归还某ID，真正覆盖它的新设备写入也必须排在最后一次旧访问之后；正常串行worker可通过同流顺序维持这一点，不必把每次CPU free都写成全设备同步。源码没有给每个在途kernel普遍建立一份block pin，也不能据对象池的延后释放推定这种机制存在。

pin还不能冻结生产者。`fork_seq`本身没有等待来源所有在途操作，也不建立cache版本快照；它复制CPU计数、pin ID后排队。如果任意并发调用方让父state从“前缀6”变成“前缀8”，稍后clone可能读到新状态，引用仍为2也不会恢复旧版本。因此本页主例选来源账本与设备字节一致的稳定边界；官方benchmark的用法是先 `prefill_cached_prefix` 到目标checkpoint，再fork。不能将这条用法外推为任意ZOS时刻、多线程、跨流或CP>1 fork都已保证一致。（`scheduler.hpp:fork_seq`；`examples/benchmark.py:prefill_cached_prefix/fork_request_batch`。）

## 7. 操作分工与验证边界

| 工作 | 实际实现 |
| --- | --- |
| CPU token复制、分支身份/cache计数、等待队列与clone计划 | C++ scheduler/Sequence与普通容器 |
| 分配、pin/unpin、引用计数和free队列 | C++ BlockManager，非PyTorch GPU算子 |
| GPU block/state与每层视图 | PyTorch张量/视图及既有cache分配；本页不改变物理布局 |
| clone入口 | Python→pybind自定义C++扩展 |
| clone数据搬运 | 扩展内部调用CUDA `cudaMemcpyAsync`，整块原字节复制 |
| 可选state清零 | ATen/PyTorch `zero_()`；不等于每次fork都清零 |
| clone/sample事件、CPU等待 | PyTorch CUDA event；GPU流依赖与引用所有权分开 |
| child后续Attention/压缩/采样 | 沿既有专用GEMM、TileLang、FlashMLA等路径；非clone本身的计算 |

[CPU教学脚本](../assets/deepinfer-fork-cow-prefix-sharing/small-request-example.py)复用A的token及前页教学KV/state，给定block/state ID，核两类接入、对齐边界、整块载荷/scale身份标记、state与半组、引用转移/待unpin、私有写入与共享前缀寿命，并给出过早unpin及活跃生产者改写两个反例。队列/event只是CPU顺序示意，FP64记录和scale标记不是V41真实packing；未导入上游或PyTorch、运行真实allocator/线程/设备DMA/流/Graph/模型或性能测试。

已核范围为所列NVIDIA/CP=1正常接入、释放与明确分支条件。未完整覆盖SO/golden override概率组合、自定义blocks输入、跨进程/跨节点/CP>1/Ascend、任意时刻的并发fork、全部abort/抢占/资源不足组合及fork后的端到端质量/性能。源码静态理解与教学断言不构成这些组合的运行证明。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-21静态核读 `scheduler.hpp:fork_seq/_schedule_prefill/_schedule_decode/_clone_state/clone_and_zero_states_and_blocks`、Sequence/BlockManager及pybind借用视图与unpin绑定、`cuda_utils.cpp`当前流/复制实现、engine/worker的clone提交/event/后处理顺序和benchmark前缀fork调用。cache数据布局与YoCo/Graph范围承接前页固定版本，不以API命名补猜设备实现。
