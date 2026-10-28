# TensorFold 与 vLLM 的执行差异

日期：2026-10-29
能力包版本：v11
使用能力：wiki-query、wiki-research

## 1. 用户需求与关键讨论

- 用户明确表达：在 TensorFold 讲解式 ingest 后追问“和 vllm 的差异是什么，可以详细说说吗”。
- 关键讨论：此前用户反馈讲解太浅，并要求解释为什么快；本轮据此比较实际工作划分和成本，不用功能名或语言名代替机制。
- 本次据以工作的需求：解释 TensorFold 所读 Nemotron-H Metal 路径与 vLLM V1 的调度、验证、缓存、设备执行及量化差异；不将单路延迟与整体服务吞吐混作一个指标，未要求实现或性能实验。

## 2. 实际查询与结果

### 同样采用推测解码和量化时，两个系统的差异在哪里

- 查询问题：两者如何组织多行工作、推进请求及维护跨轮状态；哪些此前讲过的机制是共同能力。
- 查询范围：[TensorFold 执行](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/tensorfold-inference-execution.md) §2–9；[vLLM 执行](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/vllm-inference-execution.md) §1–6；[vLLM 算子](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/vllm-attention-operator-design.md)；[AWQ 实现](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/awq-implementation.md) 的固定版本和内核入口；[服务内存与批处理](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/serving-memory-and-batching.md) 所读分页/混合批次部分。定向查 TensorFold a881b6fe 的 README；vLLM 568afb3a 的 README、MTP/动态草稿文档、AsyncScheduler、EngineCore batch queue 与 RejectionSampler；另读 vLLM 当前官方推测解码、CUDA Graph、hybrid cache、复现及 vllm-metal 文档。
- 得到的知识或方法：跨请求真实行与单请求候选行共同增大 GEMM 的 M，但后者会付拒绝成本；纯 decode 教学模型将有效推进数与整轮时间相除，能解释并发增大后草稿深度可能需缩小。vLLM 也有 MTP、动态草稿、异步调度、图重放和量化 GEMM；TensorFold 所选路径的独特点是把具体模型/格式内核、MTP、lag/replay 和 GPU round 状态接在一起。普通全注意力的分页共享与 TensorFold 所读完整快照恢复是不同缓存路径；vLLM 同时具备 hybrid/Mamba 支持，不能用分页 KV 代替全部递归状态解释。
- 未解决部分：未取得相同硬件、模型/量化、采样与负载下的两框架实测；未核 vLLM 同一 Nemotron-H/量化/MTP 组合的完整设备路径；官方 latest 文档与本地固定 commit 分开使用，未把新文档的全部能力推给旧分支。

## 3. 对用户的帮助

- 实际贡献：提供机制层面的比较，纠正“TensorFold 的加速功能都是 vLLM 没有”的潜在误解；说明单用户 token 延迟、总吞吐及内存接纳能力的不同来源，并列出公平比较的必要条件。
- 剩余需要：真实速度排序及每项优化贡献仍需匹配配置实验，本轮没有设备实验。
- 用户明确反馈：本轮尚无对比较结果的评价；此前对 TensorFold 讲解的“太浅”和“为什么快”作为深度要求保留。
- 帮助指数：3
- 评分者：Agent 评估
- 评分理由：Wiki 的两条执行主线与定向原始核验足以支持本轮要求的详细机制比较；实测排序不在已完成范围，不将静态分析描述为性能证明。

## 4. 后续深化建议

若继续讲解，可在 TensorFold 页面补一段跨请求真实行与请求内候选行的成本对照，并连接已有 vLLM 执行页；需要具体指出双方都有推测解码、异步/图执行及低位宽核。若用户要求判断实际快慢，先固定同设备、可比 checkpoint/量化、采样和输入输出负载，再比较单路延迟及多并发吞吐。当前原始核验仅覆盖上述固定路径。
