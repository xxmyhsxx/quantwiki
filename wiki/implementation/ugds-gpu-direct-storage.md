---
title: uGDS：GPU 直连存储的命令、完成与缓冲寿命
type: implementation
tags:
  - kv-cache
  - gpu
  - memory-management
  - serving
sources:
  - raw/papers/2026-10-27/ugds
  - raw/repositories/2026-10-27/ugds
updated: 2026-10-28
---

# uGDS：GPU 直连存储的命令、完成与缓冲寿命

uGDS 是用户态 GPU Direct Storage 开发库：CPU 在用户态管理 NVMe 命令，SSD 通过 PCIe P2P DMA 在磁盘与 GPU 内存之间传载荷，避免 host DRAM 中转。它可承接超出显存容量的 KV 缓存取回，但不决定缓存内容是否等价、哪些 token 应保留，也不直接降低量化误差。

本页依据 arXiv:2610.30868v2 的 Design and Implementation、I/O Modes 与 LMCache 评测；定向核固定源码 `05bada9174eed5055cf886fac385ff191cf86f6a` 的公开 API、异步引用/回调、同步完成与注销必要分支。batch、驱动内部和全部硬件故障组合未全面核读，未接管设备、构建、运行或测性能。

## 1. setup、控制和载荷走三条不同路径

| 路径 | 谁执行 | 建立或传递什么 |
| --- | --- | --- |
| 一次 setup | 特权 helper 与应用 | 接管目标 NVMe、映射 BAR0/队列、注册并 pin GPU 页、可选 MSI-X/eventfd |
| 稳态控制 | CPU 用户态库 | 构造 SQE/PRP、敲 doorbell、检查并退役 CQE |
| 载荷 | SSD DMA 引擎 | 直接在 SSD 与 GPU 内存之间传数据 |

“用户态”没有省去 CPU，也没有消除初始化的内核职责。轮询模式的稳态提交绕开 VFS/块层，interrupt 模式还使用 helper 转发唤醒。目标 NVMe 从原生驱动解绑，接口是 raw block offset，不是普通 POSIX 文件；目录、锁和分配管理由上层另行承担。这是该系统的实际设备模型，不是本轮执行要求。（System Architecture、Device Setup and Queue Ownership。）

注册 GPU buffer 将虚拟分配转换为控制器可读的 DMA 页地址表：NVIDIA 通过 peer-memory 路径，AMD 通过 DMA-buf/SG 映射归一化。I/O 使用注册基址加 buffer offset，注册只保证地址映射和相关寿命，不保证任意两个读写者已同步。它也不同于 [DecDEC](../methods/decdec.md) 的 SM 直接读取映射 host 残差：两者都省某种中转，但发请求者、数据位置和占用资源不同。

## 2. 请求如何变成 DMA 命令

设备块大小为 B 时，device offset 与 size 要按 B 对齐，编码为

$$\mathrm{LBA}=\mathrm{offset}/B,\qquad\mathrm{NLB}=\mathrm{size}/B-1.$$

例如 B=4096、offset=8192、size=12288，起始 LBA 为 2，NLB 为 2，表示从块 2 起传三个块；NLB 是从零开始计数。注册 buffer 的 offset 还须满足控制器页对齐与注册页范围约束。（Request Translation and Command Execution；`ugds_io.cpp`。）

单页载荷用 PRP1，两页用 PRP1/PRP2 的页地址，更多页时 PRP2 指向保存后续 DMA 地址的 host 列表。大请求按 MDTS 与地址列表容量切成子命令。CPU 先发布描述符与列表，再以内存顺序屏障保证设备可见，然后敲 SQ doorbell；不能先通知设备，再补它即将读取的地址。

完成以 CQE 的相位、命令状态和软件归约为准。MSI-X/eventfd 是唤醒提示，不保证每次通知恰好一条完成，更不能单凭通知就复用缓冲。队列在 wraparound 时也靠 phase 区分新旧条目。（Request Translation；Polling and MSI-X Interrupt Completion。）

## 3. 三种接口何时允许消费数据

| 接口 | 返回/提交表示什么 | 完成依据 |
| --- | --- | --- |
| 同步 read/write | 调用线程等待实际 I/O；返回实际字节数或错误 | 全部相关子命令完成并检查状态 |
| batch submit | 批次进入提交流程，不等于每个请求均已完成 | 按 cookie 收集各逻辑请求的完成状态 |
| stream Async | host callback 成功排入 CUDA/HIP stream | 回调执行 I/O、写结果并返回；调用者还要检查实际结果 |

同步成功返回后，本次传输已经结束，但调用前如有 GPU producer，仍需先建立 producer→I/O 依赖。它不会自动等待其他 stream 的任意 kernel。（Synchronous I/O 代码示例。）

batch 使用专用 QP，把多个提交合并敲 doorbell。多页在途命令各自占用 PRP 列表页，直到其 CQE 退役才归还；否则第二个命令可能覆盖第一个尚在 DMA 读取的地址。论文描述独立的 128 页 PRP pool，控制器队列深度、PRP 页数和逻辑 batch 请求数是三个不同限制，不能把“512 个队列槽”理解成任意大小的 512 个请求都可同时完成地址准备。（Batch I/O；本轮未审核全部 batch 实现。）

## 4. stream-ordered 是先后保证，不是自动错误处理

固定 `ugds_async.cpp` 的顺序是：

1. enqueue 时校验基址/指针，立即持有 buffer 和 handle 的在途引用。
2. 把 host callback 排入目标 stream；前序 GPU 任务完成后，CPU runtime 线程才执行它。
3. callback 此时解引用 size、device/buffer offset，执行阻塞 `do_io_internal`，等 CQE 或错误返回。
4. 写 `bytes_done`，释放 enqueue 引用并销毁请求；callback 返回后，同一 stream 的后续任务才能继续。

入队返回的是 `uGDSError_t`，实际完成字节数或负错误码在 callback 写入的 `bytes_done`。库提供执行顺序和引用保护，不保证已排好的后续 kernel 会因 I/O 失败自动取消。一个容易审查的应用控制顺序是：

```text
提交 Async read，检查入队状态
等待该 stream 的 read 完成点
检查 bytes_done == 期望 size
若失败：进入错误路径，不提交依赖数据的计算
若成功：提交消费 kernel
```

这是整理者给出的应用衔接方式，不是库增加的接口。若要提前排消费计算，需应用另设 GPU 可见的成功标志及相应条件执行机制，并保证标志已在数据依赖之前可见；普通 stream 顺序本身不提供这项逻辑。

参数按指针延迟读取，而非入队时复制值。size/offset/结果槽必须 host 可访问并活到回调结束；若由前序 GPU kernel 写参数，头文件要求使用 GPU 可写的 pinned host memory，普通 device-only 指针不满足这一契约。调用者也不能在回调读取前无序改写它们。buffer 引用保护不替调用者延长这些 host 变量寿命。（`ugds.h` Async Stream IO；`async_validate`、`async_io_callback`。）

跨 stream 仍需建立依赖。例如读入缓冲 A 后，消费 stream 等待 read 完成事件；下一次覆盖 A 又需等待本次消费完成。双缓冲可让 SSD 写 B 与 GPU 读 A 重叠，却不能把同一 A 的写与旧内容读取无序并发。独立 stream 也不保证不同回调一定并行，实际并发还受 runtime 线程、QP 和设备资源约束；基础顺序可参照[异步拷贝与缓冲复用](gpu-async-copy-pipelines.md)。

## 5. 注册寿命与故障寿命

enqueue 引用从排队时就持有，避免 callback 尚未执行便把映射注销。`uGDSBufDeregister` 对仍有 in-flight I/O 的 buffer 返回 `UGDS_BUSY`，有 PENDING/ACTIVE/DEREGISTERING RDMA MR 时也拒绝解除映射；库并不能拦截应用绕过它直接 `cudaFree`。正常结束应先等传输与消费、解除外部 DMA 使用，再注销映射和销毁句柄。（`ugds_async.cpp`、`ugds_buf.cpp`。）

论文概括了 generation token 防 ABA 的思路，但固定公开 `uGDSBufDeregister(base)` 没有 token 参数；本轮实际核到的是 RDMA MR 记录按 MR 指针与 token 联合匹配。不能把这一局部机制写成所有 buffer 注销均检查代际。（`ugds.h`；`ugds_rdma.cpp`。）

硬件超时也不等于取消 DMA。论文要求将 handle 标为 wedged、禁止后续提交并隔离资源；固定同步入口具有超时标记和保留引用分支，`uGDSHandleDeregisterEx` 的 force 模式则跳过相应检查。API 明确要求调用者先确保外部 controller reset 等手段已经停止命令。不能把 force 当成普通 retry 或超时后可无条件复用内存的证明；完整驱动/超时清理仍未全面审核。（Resource Lifetime and Failure Handling；`ugds_io.cpp`、`ugds_handle.cpp` 及头文件。）

## 6. LMCache 取回后为什么还有 GPU 搬运

论文的集成路径是 SSD→GPU staging buffer，再将 chunked tensor scatter 到 vLLM paged KV pool。直接 GPU I/O 省的是 host DRAM/bounce 路径，没有承诺消除 GPU 内部的布局整理。该集成以块状缓存传输与分页消费者衔接，论文报告了两阶段耗时。

这不表示 SSD 在原理上不能 DMA 到最终 GPU 页：若上层提供满足对齐、注册与布局要求的目标地址，可以另行设计直接落位。当前材料没有证明 staging 是 uGDS 的普遍必需条件，也未提供本项目已核过的完整 LMCache adapter 来判断能否省去它。因此这里解释已报告的两阶段契约，不把选择的集成流程写成硬件限制。

[AKV](akv-cache-operation-history.md)判断哪些状态可复用及怎样恢复，存储层只负责地址与传输；把不兼容的 KV 更快搬回 GPU 并不能恢复正确语义。

## 7. 局部带宽与服务结果的边界

论文微基准使用 A100-SXM4-40GB、Samsung 990 PRO 1TB、PCIe Gen4、IOMMU disabled、CUDA 12.4/GDS 1.9.0.20。LMCache 案例则为同型 GPU/SSD、cross-root-port P2P、Qwen3-0.6B、vLLM `0.20.1+cu129`、LMCache `0.5.1.dev35`、PyTorch `2.11.0+cu129`、CUDA 12.9。两组环境不能混成同一协议。（Evaluation 配置表。）

LMCache 实验关闭 vLLM 内存 automatic prefix caching，强制从 SSD 命中取回；32768-token prompt 的 median TTFT 从 1915ms 到 715ms，约 2.68 倍或降低 62.7%。并发 256 的分解中，staging→paged scatter 约 0.189/0.193ms，SSD→buffer 中位耗时约 19.98/56.04ms。该分解支持作者在此环境将主要差异归于存储路径，不证明所有负载同样受限于它。（LMCache Integration and End-to-End Evaluation。）

论文还以 1024-token prompt、并发 1–256 报告最高 50.2kTokens/s 与 2.63 倍 goodput；本页所读评测段未给出足以独立核定 goodput 的 SLO/失败过滤细则，保留作者术语，不将它等同于某个明确 SLO 下的成功吞吐。SSD、拓扑、请求大小、命中比例、布局转换和计算占比都会影响端到端结果。

固定仓库的公开 `vllm_lmcache_bench` 示例发送 cold/warm 同前缀请求，并检查外部命中与本地前缀命中指标，能核集成是否被触发；它不是论文全部长 prompt/并发性能协议。示例安装脚本还会取得外部依赖；本轮没有执行它们、取得匹配 adapter 全链或运行 GPU，不据源码和作者报告声称复现。

## 来源身份

- *uGDS: A User-Space Development Kit for High-Performance GPU Direct Storage*，arXiv:2610.30868v2，`https://arxiv.org/abs/2610.30868v2`。
- `ScaleX-IO/uGDS`，commit `05bada9174eed5055cf886fac385ff191cf86f6a`，`https://github.com/ScaleX-IO/uGDS/tree/05bada9174eed5055cf886fac385ff191cf86f6a`。
