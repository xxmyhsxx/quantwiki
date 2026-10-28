---
title: AKV：操作历史、位置版本与可恢复的 KV 缓存
type: implementation
tags:
  - kv-cache
  - prefix-caching
  - serving
sources:
  - raw/papers/2026-10-27/akv
  - raw/repositories/2026-10-27/akv
updated: 2026-10-28
---

# AKV：操作历史、位置版本与可恢复的 KV 缓存

AKV 是 *Cache Engineering for Agents* 的服务系统：agent 保留完整逻辑消息历史，却可直接移除后续 Attention 不再需要的 KV，并调整保留 K 的位置编码。它省去删文本后重新 prefill 的成本，但保留状态仍带着旧上下文参与计算的影响，因此不能只用当前留下的 token 判定缓存可复用。

本页依据 arXiv:2610.28577v1 的 Cache Engineering、Serving System 与必要系统/评测附录；固定代码 `c567a429a058f1abce3b2879e69978b09e0fda4c` 只定向核客户端策略、请求编码和构建版本，未核完整 radix/Attention 设备实现，未构建或运行服务。下述服务算法是论文描述，不能写成全部固定源码均已验证。

## 1. 文本、可见状态、位置与物理页分别记录

逻辑轨迹是完整 token/消息序列；active cache 是后续 attention 可以读取的 KV 条目，其数量可以小于逻辑长度。某条目被移出 active 集合，并不意味着其物理页已无人使用。位置编码索引也可与逻辑索引分离。

| 操作 | 改变什么 | 保留什么 |
| --- | --- | --- |
| append | 以当前 active cache 计算新 token，追加 KV，递增下一位置 | 既有 KV 的计算结果 |
| drop(P) | P 不再参与该请求后续 attention | 逻辑文本、保留 KV、其位置编码以及下一位置计数 |
| repos | 按逻辑顺序把 r 个保留条目位置改为 0 到 r−1，下一位置设为 r | 已有隐藏态信息与 V 的数值 |

固定 RoPE 配置下，已编码的 $K_p=R(p)k$ 移到 q 时使用

$$K_q=R(q)R(p)^{-1}K_p=R(q)k.$$

它只重编码 K，没有重算产生 k/V 的隐藏态。drop 单独执行不会压紧位置，active cache 很小仍可能触及模型的位置上限；repos 释放可用位置区间，却不保证等价于删除旧文本后重跑模型。（Cache Operations。）

## 2. 相同 BC 为什么可能是不同状态

把 A/B/C 看作消息段，比较三条轨迹，假设共同 token 的原始位置与模型配置匹配：

1. append A、B、C，然后 drop A。
2. append A、B，drop A，然后 append C。
3. 从 B 开始，append C。

三者最终 active token 都是 BC。前两条 B 都在 A 的上下文中计算，可以共享这段原 B；第三条 B 没有同样前缀，通常不同。第一条 C 计算时看 AB；第二条 C 只看 B，但 B 仍可能携带 A 的影响；第三条 C 则看另一份 B。因此 C 通常三者不同，后来把位置压到相同 0/1 也不能消除已产生的计算史差异。（Cache Operation Trajectories、图示三轨迹。）

保留状态可能间接保留被 drop 历史的信息，这不是无损保存全文的保证。与 [DropKV](../methods/dropkv.md) 的联系是：它的当前 query 扰动描述删除的局部影响，而 AKV 进一步说明之后如何表示、复用和恢复已有状态。

## 3. 树中必须保留操作发生的边界

普通 radix cache 按 token 前缀匹配。AKV 在 drop 发生的边界插入操作节点，记录删除对象：前两条轨迹可共享 AB，但因 drop 发生在 C 前还是 C 后而分叉，不能错误共享 C。

repos 还要求 token 节点标记当前存储 K 的位置 $T(x,p)$。相同隐藏内容放在不同 p/q 时，可以复制并用 RoPE 转换；如果 repos 早在后续 token 计算前发生，就可能改变其看到的相对距离和隐藏态。故“最终位置相同”也不足够，还要保留 repos 操作节点。（Drop-aware/Reposition-aware Cache Management；附录 Reposition Scheme。）

论文的 exact matching 同时比较 token、位置与操作；retrigger matching 仅忽略当前存储位置，仍要求操作历史一致，寻找可复制并转换的更长前缀，长度相同优先 exact。它不允许跨已经分叉的计算史使用一次转 K 来补救。该兼容论证假设固定模型/位置配置和精确算术，有限精度重复旋转不保证逐位等同重新计算。

判断时可区分操作发生在 token 计算之前还是之后：B 计算完再 repos，只改变已存 B 的 K 表示；先 repos 再 append C，则 C 可能在不同相对位置下形成隐藏态，不能仅转 C 的 K 代替另一分支。若所有相关位置只是共同平移，相对关系可能保持，因此“先 repos”不是必然产生不同数值的充分条件；系统仍保留操作路径判断兼容，不按碰巧数值相同合并历史。

若请求 1 仍使用原 B，请求 2 对 B repos 时就复制 KV 并只旋转新副本的 K，V 复制不变；不能就地改共享 B。drop 只改变请求 2 的可见集合，物理页直到所有计算与恢复都不再需要它才可回收。回收后树节点可留空占位，使仍有效的后代可以被匹配；这与删除整棵子树不同。

## 4. 缺页时怎样在一次 forward 中恢复

完整逻辑消息与操作史使服务器可以恢复被物理淘汰的状态。仅重跑最终 active 文本 BC 会得到第三条轨迹，不能恢复第一/二条。

segment-batch attention 在**每一层**按 drop/repos 边界划分 query 段，为各段选当时可见的 KV 页和位置版本。早段仍能读后来被 drop 的状态；晚段排除它们。FFN 仍对全序列合批，不在每个操作边界重新跑一次完整模型。（Serving System；附录 Restore with Segment-batch Attention。）

论文的六 token 例子可把这个恢复过程接起来：

| 段 | 先前操作 | 该段计算使用的状态 |
| --- | --- | --- |
| 1 | 无 | 因果计算 A₀、B₁、C₂ |
| 2 | drop B，然后 repos | D₂ 使用 A₀、C₁、D₂ |
| 3 | drop D，无 repos | E₃ 使用 A₀、C₁、E₃ |
| 4 | 再 repos | F₃ 使用 A₀、C₁、E₂、F₃ |

下标表示 RoPE 位置。C₂/C₁ 或 E₃/E₂ 是同一计算内容的不同位置版本；在同一层中复制 V、转换 K，给需要它们的段使用。D/E 在不同段使用不同可见集合，因此不能合成普通全序列三角 attention。一个 forward 可以在层内批处理这些不同视图，不意味着各段全部忽略依赖或共享同一 attention mask。

“一次恢复”仍需要被恢复状态当年的依赖。例如为了重建 B，可能要读完整逻辑 A；物理页回收不会自动删掉客户端原始消息。跨请求共享、临时位置副本和恢复使用也会影响可回收时机，不能仅按最终 active token 数估瞬时峰值。

## 5. 论文接口与固定 SDK 不混用

论文用 `messages` 与 `cache` 中的 drop/reposition 操作史描述接口；消息边界采用 operate-after 语义，同一边界先 drop 再 repos。客户端每轮提交完整历史，服务器管理可复用、可淘汰和需恢复的物理状态，即论文所称 stateless interface、stateful serving。

固定 SDK 的 `CachePolicy.process` 返回新 payload 与 `CacheOperationHistory`，调用者分别为各会话分支持有历史。历史存的是已选指令、处理到的消息数及前缀摘要，不是服务端执行确认或 GPU 数据。`CacheOperation` 将操作绑定到已有消息边界；`prepare_payload` 实际输出顶层 `drop_message` 映射和 `reposition` 列表。它与论文示意 schema 不同，应按匹配 SDK/服务版本使用，不能照抄论文结构当作已经验证的 HTTP 请求。（`agent/policy.py`、`types.py`、`policies/utils/request.py`。）

`system/pyproject.toml` 声明 `sglang==0.5.20+akv`，基础 commit 为 `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`，通过 patch/overlay 构建；`_build.py` 核基础 tree 与生成状态。保存父仓库和 patch 不等于完整依赖已安装或该服务路径已运行。本轮没有将 patch 存在升级为完整系统实现核验。

## 6. 证据、质量与服务成本

论文代表策略保留最近 12 次工具响应的 KV 和推理消息，旧工具响应 rolling drop，达到位置阈值后 repos。与较高/较低阈值的文本总结比较，模型为 MiniMax-M2.7、GPT-OSS-120B、MiroThinker-1.7-Mini，任务覆盖 BCP、GAIA-Text、SWE-Verified 和 xbench-DS；结果不是任意 drop 策略都保质量，部分任务格也不优于 baseline。（Experiment Setup、Performance、Ablations。）

服务实验为八张 A800-80GB，prefill/decode 各四卡 TP4，权重 BF16、SGLang 0.5.20、Triton Attention、1 token/page、8192 prefill chunk、NVLink/Mooncake KV transfer。以 GPT-OSS-120B 的 Top-80 长轨迹 SWE 子集回放，各方法使用各自策略的轨迹；工具响应回放而不重新执行，输出 token 预算按记录恢复。输入 throughput 统计完整逻辑输入，包括 dropped 部分；API cost 则按 active 输入/生成输出与论文价格估算，并对 repos 另收费。这两种口径不能混成同一实际 token 计算量。

作者以各自峰值吞吐并发比较时，AKV C=14、Standard C=12，并非同并发；高并发 Standard 的一小时窗口还含未完成请求。正文结论须保留这些工作负载与测量边界，不套用到全部模型、共享页粒度、量化 KV 或任意故障恢复。（附录 Serving Configuration、Workload Replay and Evaluation Protocol。）

更一般的页共享与引用寿命见[前缀缓存与 fork/COW](deepinfer-fork-cow-prefix-sharing.md)；若状态还下沉 SSD，[uGDS](ugds-gpu-direct-storage.md)解释数据何时真正到达 GPU 以及何时能复用传输缓冲。

## 来源身份

- *Cache Engineering for Agents*，arXiv:2610.28577v1，`https://arxiv.org/abs/2610.28577v1`。
- `thu-nics/AKV`，commit `c567a429a058f1abce3b2879e69978b09e0fda4c`，`https://github.com/thu-nics/AKV/tree/c567a429a058f1abce3b2879e69978b09e0fda4c`。
