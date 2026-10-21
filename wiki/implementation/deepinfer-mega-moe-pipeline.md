---
title: DeepInfer Mega MoE：ring buffer、设备流水与跨次 launch 同步
type: implementation
tags:
  - moe
  - kernels
  - cuda
  - expert-parallelism
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer Mega MoE：ring buffer、设备流水与跨次 launch 同步

Mega MoE 将输入拉取、两次专家GEMM、激活和回源放在同一持久CUDA核中，由不同warp角色协作。routed专家只保留有限数量的L1输入和L2中间结果槽，通过代际计数与ready位决定何时可读、何时可覆盖；输出和回源身份另有存储。槽释放只表示某份输入已被消费，不代表该token的最终输出已经写回。跨次launch则依赖内核尾部清理、跨rank协议、当前流顺序及本次launch标记，不能用一组非零ready信号永久代表完成。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、随父pin的DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，主读SM100 BF16 Mega体、共享scheduler/layout/launcher，另对照FP8体相关信号。沿[四rank CP/DP/EP例子](deepinfer-parallel-group-handoff.md)的A5：源EP rank1/row3，专家1、3的权重0.5、1.0，结果各回slot0、1。L1/L2在本文指第一/第二线性计算及其工作区，不是GPU硬件L1/L2 cache。

## 1. 哪些数据循环用，哪些身份不能跟着回绕

| 存储 | 对象与寿命 |
| --- | --- |
| input token/top-k/weight及可选scale | 各source rank本轮输入，专家从远端拉取 |
| L1 ring | routed输入、route weight及可选scale，按物理ring槽重复使用 |
| L2 ring | SwiGLU及route加权后的中间向量、可选scale，另行判断是否可覆盖 |
| full-pool source metadata | 每个逻辑pool token的rank/row/slot；不按ring容量取模 |
| combine buffer | source rank的每个top-k slot/原始行，shared另占一slot |
| shared工作区 | shared L1直接复用本地input，shared L2按源token分配，不套routed ring代际 |

令B为 `BLOCK_M`，R为ring块数。某专家内第t个token先加各专家按B对齐的pool偏移，得到逻辑pool token u。其块号b、物理槽r、代数g为：

$$b=\lfloor u/B\rfloor,\qquad r=b\bmod R,\qquad g=\lfloor b/R\rfloor.$$

数据访问用 `ring_m_idx=r*B`，metadata仍用 `pool_m_idx=b*B`。否则晚写回的旧任务会把新一代的source身份当作自己的目的地。（DeepGEMM `layout/mega_moe.cuh:MegaMoEBuffer/Workspace/TokenSrcMetadata`；`impls/sm100_bf16_mega_moe.cuh` pull及L2 epilogue。）

真实前例每owner仅6个A任务，通常不足以回绕实际tile/ring。下面人工取B=2、R=2、D=4、专家中间宽度F=2、N tile宽2、K tile宽1，仅演示信号关系，**不满足真实SM100核形状，也不是建议缩小实际ring**。给定一种source顺序：

| 逻辑块 | token标签 | 物理槽/代 |
| --- | --- | --- |
| b0 | A0、A2 | r0/g0 |
| b1 | A1、A3 | r1/g0 |
| b2 | A4、A5 | r0/g1 |

A5的特征写ring token1，但source metadata存逻辑pool token5，其回源仍是rank1/row3。该顺序是教学给定的可解释排列，不断言原子分配一定按它到达。

## 2. warp 分工让拉取、计算和写回同时推进

host为所选BF16核配置2-CTA cluster、128个dispatch线程、128个非epilogue线程和256个epilogue线程。四个非epilogue warp分别承担token TMA load、权重TMA load、UMMA issue、scheduler；epilogue warps处理TMEM结果、SwiGLU/L2写回及最后combine。host提交的是融合CUDA核，不是Python逐块循环，也不是BucketBuffer的独立通信流回调。（`csrc/jit_kernels/heuristics/mega_moe.hpp`；`csrc/jit_kernels/impls/sm100_bf16_mega_moe.hpp`；BF16体的warp角色分支。）

这些角色可同时处理不同任务：dispatch拉后续输入块，GEMM1处理已ready输入，GEMM2读取前面已产出的中间通道，L2 epilogue写更早任务的结果。流水也可沿同一token的不同中间通道推进；每个消费者仍先等自己需要的生产分块，不必把整条向量的各阶段完全串行化。

本核还嵌套三个局部流水：

- TMA的smem A/B stage由 `full_barriers/empty_barriers`保护；load等empty，UMMA等full，异步MMA消费后commit释放stage。
- TMEM有两级accumulator，UMMA等 `tmem_empty`，epilogue等 `tmem_full`，读完后归还。它与全局L1/L2 ring是不同资源。
- 两级task-info槽由scheduler发布，epilogue在拿到对应结果后释放；`release_task_info`先做CTA fence，再arrive，避免scheduler覆盖仍在读取的任务描述。

不能把这些full/empty都称为同一个“块完成flag”。（BF16体初始化、TMA/UMMA/epilogue；`scheduler/mega_moe.cuh:get_next_task/release_task_info/mainloop`。）

## 3. L1 ready 是完整输入到位，L1 empty 是所有GEMM1 N块用完

dispatch通过源metadata确定rank/row，TMA load远端输入到共享暂存，再TMA store到本地L1 ring，同时存route weight及full-pool metadata。最后一次store完成后，用release原子累加 `l1_full_count[r]`。不满B行的专家尾块，最后一个真实token增加剩余padding份额，使该代总数仍增加B；它不把padding变成真实任务。（BF16体pull的 `issue_and_wait_pull_store`及 `red_add_rel(l1_full_count,...)`。）

GEMM1的token loader用acquire等待：

$$l1\_full[r]=(g+1)B.$$

本教学r0的ready计数由0→2→4；g1等待4，看到旧值2不能开始。不同专家尾块/代数均应按逻辑pool块计算，不能只判断非零。

令 $N_1=2F/BLOCK_N$ 为GEMM1的N块数。每个N块的epilogue在激活/路由加权结果store完成并发布L2 ready后，增加一次 `l1_empty_count[r]`。下一代输入拉取要求：

$$l1\_empty[r]\ge gN_1.$$

教学N1=2，b0只完成一个N块时empty=1，b2不能覆盖r0；两个都完成后empty=2，b2可写新输入。此时旧b0的GEMM2可能仍在读L2，二者占不同数组，所以不必等旧token全部算完才拉新输入。（BF16体pull的empty target、L1 epilogue的empty增量。）

## 4. L2 按通道发布 ready，按所有GEMM2 N块释放

GEMM1输出的gate/up经过SwiGLU和route加权，写入L2 ring。每个L1 N块产出 `BLOCK_N/2`个中间通道；store完成后 `L2KBlockDependency::arrive`用release XOR翻转对应bit。GEMM2在读某K块前，只用acquire检查该K块需要的bits，因此不必等整条中间向量全部写完才开始第一个K块。（`scheduler/mega_moe.cuh:L2KBlockDependency`；BF16体token TMA loader和L1 epilogue。）

本教学每个L1 N块产出一个中间通道，mask有两bit：

```text
g0：00 → 01 → 11    期望bit为1
g1：11 → 10 → 00    期望bit为0
```

g0的K0在01时可读，K1尚不可读；g1的K0在10时可读，K1仍不可读。奇数代的全ready可以是0，非零测试会错。位值只表达受容量/调度约束的相邻代，不是可任意追越的无限序号。

令 $N_2=D/BLOCK_N$。GEMM1准备覆盖L2时等待旧代全部GEMM2 N块已消费：

$$l2\_empty[r]=gN_2.$$

GEMM2 epilogue先等 `tmem_full`，说明该N块的输入已被MMA消费、结果在TMEM中，再增加L2 empty；**这个增量发生在最终远端写回之前**。教学N2=2，旧b0仅完成一个输出N块时empty=1，b2仍不能覆盖L2；两个完成后empty=2，b2可写新中间值，即使旧b0还在TMEM→shared→远端combine的写回途中。TMEM自己的empty握手继续保护旧结果。（BF16体L1 epilogue的L2 empty等待、Linear2 epilogue的增量与后续TMEM读/远端写。）

L2 mask的代际正确性与有界在途任务配套。scheduler先发足够的L1 warmup wave，随后交替领取L2/L1任务，发L2前等待对应pool块所需L1任务已从所有队列领取；这保证的是生产任务已发出，数据完成仍由mask判断。task-info槽必须先释放才能继续领取任务，不能提前递增全局队列计数。host按候选BLOCK_M、最大任务量、SM数及保守live-block界分配ring并对齐；不能删除warmup或任意缩ring，指望spin等待自行解决死锁或跨代误判。（`scheduler/mega_moe.cuh:get_num_l1_warmup_waves/get_num_max_live_pool_blocks/get_next_task/mainloop`；`csrc/apis/mega_moe.hpp:get_symm_buffer_size_for_mega_moe`。）

## 5. A5 写回不依赖旧 ring 内容，combine 等待本次 launch

A5的专家1/3任务在各owner重复以上流程。GEMM2 epilogue使用full-pool三元组，把已加权结果写到rank1的slot0/1、row3；slot释放不改变回源目的。两项仍是前页的 `[0.731059,-0.134471,0.596588,0.865529]` 和 `[-2.046149,-1.477039,1.761594,-0.284555]`，加shared后为 `[-1.003861,-1.989050,2.358182,0.514663]`；教学FP64不模拟设备舍入。

所选BF16体在所有本地L2写回经过epilogue grid-sync后，才向peer发布combine就绪。这里是每owner完成该launch全部L2写入后的通知，不是每个A5任务结束就独立通知。source只等待自己选中的专家owner；shared slot在本地，随后以双load stage/单store缓冲分chunk累加，复用不含barrier对象的shared memory区域。（BF16体 `Combine: reduce top-k results`；`comm/barrier.cuh:grid_sync`。）

就绪值带的是**接收方本次grid ID+1**。dispatch时各rank把自己的PTX `%gridid+1`发给所有peer；owner写回完成后，把缓存的接收方标记写进接收方的 `combine_ready_grid_idx[owner]`。教学给rank1期待42、owner3自己的标记901，owner3给rank1发布42；下次另给rank1期待77，旧42不能放行。这里不要求实际grid ID连续，也不能只测非零或假设各GPU的grid ID相同。（BF16体dispatch的peer-grid发布、combine-ready release/acquire；`ptx/utils.cuh:get_grid_idx`；`layout/mega_moe.cuh:MegaMoESignals`。）

## 6. 清理和跨次 launch：清数据面计数，保留协议状态

L2写回grid-sync和ready发布后，epilogue与dispatch warps做一次CTA同步。随后两条尾部工作可重叠：epilogue从combine slots归约source输出；dispatch清workspace、累计EPLB计数。清理不等待所有source已完成最终归约，但它不清combine结果buffer。（BF16体dispatch尾部、epilogue的ready通知和同步点。）

清理包含expert send/recv计数、task领取计数、shared L2 full和触及ring的L1 full/empty、L2 mask/empty；清recv计数前先取真实数量，并将其加到长期expert stats。最后跨rank `nvlink_barrier`确认清理阶段完成。source metadata和数据载荷不要求全量清零，下次按有效计数覆盖；不能将debug整buffer zero写成正常每launch操作。

有些状态有意保留：combine-ready使用grid标签，grid-sync计数用高位翻相，NVLink barrier用双phase及加/减目标轮转。它们不是遗漏清理。初始化 `SymmBuffer`首次分配会zero、group barrier并CUDA同步，后续正常调用依靠上述设备协议，不会每次重新执行初始化。（BF16体cleanup；`comm/barrier.cuh:grid_sync/nvlink_barrier`；`mega/__init__.py:SymmBuffer`。）

host launcher使用ATen当前CUDA流，传2-CTA cluster到DeepJIT原生launch。DeepInfer启用PDL；该BF16核在本地初始化后调用 `cudaGridDependencySynchronize()`，再读取global workspace/input。所读体内没有主动提前触发programmatic launch completion，不能从PDL开关或尾部清理重叠推出两次Mega可任意并发共享arena。正常同流调用/图重放先消费本次输出，再推进下一次；跨流需要调用者另建依赖或隔离存储。（`worker/runtime_config.py`；DeepGEMM `csrc/apis/config.hpp`、BF16体与launcher；随DeepGEMM pin的DeepJIT `backend/cuda/kernel.hpp`。）

DeepInfer的 `allocate_sym_buffer`按spec缓存对象，不同spec可共享最初最大backing storage；“对象构造后不变”不表示底层payload不变。下一层、DFlash或另一个Graph视图仍会重用这块存储，应沿正常顺序理解。[CUDA Graph页](deepinfer-cuda-graph-execution.md)的固定地址也不提供任意并发重放保证。（`parallel_utils/userbuffer.py:allocate_sym_buffer`；`mega/__init__.py:SymmBuffer`。）

## 7. FP8 分支与操作归属

FP8体核对了相同L1 empty/full、L2 XOR/empty、cleanup和combine-ready主线；它还需搬packed scale、按SF_BLOCK_M变换scale行，并在L1 epilogue归约amax/量化后发布L2，不能只等数据字节却忽略scale。BF16的B_N/2通道依赖与该分支同用共享scheduler，但store block尺寸、epilogue预取、量化/权重解包等完整流水不由本例替代。（`sm100_fp8_fp4_mega_moe.cuh` pull/SF、L1 epilogue与cleanup局部；`layout/mega_moe.cuh`。）

| 工作 | 所选执行者 |
| --- | --- |
| SymmBuffer分配、rendezvous/首次zero、输入copy、视图/输出分配 | Python、PyTorch及对称内存接口；FP8前序融合核可直接写输入 |
| 配置/容量估算、TMA descriptor、JIT选择和当前流launch | DeepGEMM C++及随pin DeepJIT，底层CUDA driver |
| ring拉取、计数/位mask、scheduler、GEMM、激活、写回/combine | 同一DeepGEMM CUDA融合核，不是PyTorch操作或TileLang循环 |
| TMA/UMMA、TMEM与barrier、release/acquire、grid/NVLink信号 | 设备指令/原生CUDA协作；不同资源各有依赖 |
| 下一层mHC、Graph和EPLB调用顺序 | DeepInfer组织；不由ring信号自动保护任意外部并发 |

[CPU教学脚本](../assets/deepinfer-mega-moe-pipeline/small-request-example.py)复用前页A/B输入及A5参数，用人工B=2/R=2排程核L1累计ready/两种empty、L2部分K块及奇偶代、TMEM保留旧结果、full-pool身份和跨owner回源；另核旧ready标签拒绝、cleanup与combine独立、scheduler领取/依赖反例。它是算术和先后条件练习，不执行真实scheduler、PTX/CUDA内存模型、TMA、UMMA、BF16/FP8、流/Graph或通信，不测性能/质量。

本轮已核所列SM100 BF16流水协议及相关FP8局部，未运行上游/模型/GPU/多进程。没有据静态阅读证明所有形状、locality/work-stealing、PDL/Graph、设备饥饿或异常恢复都正确；完整FP8量化/解包与真实重叠收益仍未验证。[shared/routed排程、FP8与资源预算](deepinfer-mega-moe-shared-fp8-resources.md)续核shared第二段的一波阈值、primary/shared/ring三种SF坐标、激活加权后重算scale及host逐字节stage预算；所选[FP4权重契约](deepinfer-mega-moe-fp4-weight-contract.md)已补TMA padding/MMA类型与字节账；BF16/fast_math数值、全部形状和真实重叠仍未验证。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepGEMM随父pin为`1fc9c66975ee322d628b3288534ca0e9ce12a64d`，其DeepJIT为`2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`。2026-10-21续读SM100 BF16 Mega warp角色/TMA/UMMA/epilogue/combine/cleanup、共享scheduler/layout及host ring容量/heuristics/launcher、barrier/PTX grid ID、SymmBuffer与DeepInfer调用/PDL设置；FP8体只核所列数据/SF/信号局部。源码、CPU教学与真实设备运行分开登记。
