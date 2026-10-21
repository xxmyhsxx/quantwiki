---
title: DeepInfer 受约束推测解码：force-topk、SO 与 EOS
type: implementation
tags:
  - inference
  - speculative-decoding
  - kv-cache
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer 受约束推测解码：force-topk、SO 与 EOS

force-topk 将每行 logits 缩成一个带词表 ID 映射的小空间；SO（structured output，结构化输出）按当前语法状态屏蔽主模型的非法 token；EOS 决定请求提交到哪里停止。三者处于不同位置：主模型先施加 SO mask，再做 force-topk 和采样变换，然后用保存的实际 draft 分布验证候选；设备只保留接受前缀和一个最终采样，CPU 再逐 token 追加、遇 EOS 截断并回填逻辑缓存进度。

本文固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，续接[动态候选预算](deepinfer-dynamic-draft-budget.md)的请求 A：位置 6 的已确认 ID 2，已提交长度 7、实际 cache 长度 6，最大候选数 N=3。选择 NVIDIA、CP=1、无 blacklist/golden override、已进入约束状态的 SO；主例仍为动态分得的 q=2，另用 q=4 对照非法候选及停止截断。两个分支从同一起点出发，不顺序追加结果。六词教学词表中设 EOS=5，配置的采样 EOS ID 与 scheduler EOS ID 一致。

本例另给定 force-topk 的 draft 边界 logits、选中列顺序和一个有限状态语法，仍生成 `[3,1,4]`，不声称真实 DFlash 从前页权重产生这些数值，也不将小例语法当成真实 JSON/tokenizer。已有[完整词表 DSpark](deepinfer-dspark-speculative-decoding.md)承接基础 P/Q 验证及 penalty 修正。

## 1. force-topk 改变分布，也引入第二套索引

`sampler_utils.py:process_sampling` 先调用 `deep_select.interface.topk(logits, force_topk, False, indices_type=torch.int32)`，保存 `[行,k_f]` 的 logits 和词表 ID；随后 `fused_sample` 在此小空间内做温度、普通 top-p/top-k、归一化和抽样。本页 `k_f=3`，温度为 1、top-p=1、普通 top-k=0；`k_f` 与候选数 N、验证数 q−1 是不同参数。

force-topk 同时作用于 draft 与主模型 target，各行选集还可以不同。若只保留集合 S，完整词表上的概率等价表示为选集外零概率、选集内重新归一化；因此它会改变不截断时的采样分布，不能把它仅当作无损存储压缩。调用端仍先经 `get_logits` 计算完整词表 logits；这里缩小的是后续采样空间及保存的 proposal 信息宽度，没有把词表投影改成只算三列。

所锁 DeepSelect 的 Python 接口分配对齐张量并调用编译的 `deep_select_cuda` backend，不是普通 `torch.topk`。`sorted=False` 不保证结果按概率递减；下例给定一组有效列顺序，不复现设备对同分项的选择。（`vendor/DeepSelect/deep_select/interface.py:topk`；`layers/sampler_utils.py:process_sampling`。）

第一候选的原六词正权重为 `[.04,.12,.07,.50,.20,.07]`，对应 logits 是这些数的对数。选中 ID 顺序给定为 `[4,3,1]`：

```text
draft 局部列             0            1            2
词表 ID                 4            3            1
保存的 Q₁               0.20/0.82    0.50/0.82    0.12/0.82
                        0.243902     0.609756     0.146341
抽中局部列 1 → 真正候选 ID 3
```

`DFlash.sample_drafts` 用 token-index gather 把局部列还原成词表 ID，再把候选 ID、实际处理后的 logprobs 和对应 ID 表写入 MTP pool。后续不能拿“局部列 1”直接当作词表 ID 1，也不能拿主模型的第 1 列直接对齐 draft 的第 1 列。（`models/mtp/dflash.py:sample_drafts`；`layers/mtp_info_pool.py:store`。）

## 2. SO 先按假设候选前缀准备每一步 mask，再回退语法状态

SO 的 CPU matcher 表示当前已确认 token 历史允许哪些下一 token。本页先假定已确认历史（含 anchor ID 2）已被送入 matcher，状态为 S0；小语法定义为：

```text
S0：允许 {2,3}；3 转到 S1，2 转到 S2
S1：允许 {4,5}；4 转到 S2，5(EOS) 转到 END
S2：只允许 {5}；5 转到 END
END：为了模拟该仓库 EOS 后的 wrapper，后续 mask 放全
```

这不是训练得到的模型模块。`Sampler._get_so_mask` 在 CPU 上调用 XGrammar wrapper：当 `so_status=2`，先把上轮实际接受 token 和最终输出送入 matcher；`so_status=1` 则切换到 2，避免按常规状态重复消费起始输出。随后记录当前 mask，并临时尝试各 draft token。ZOS 下，worker 在当前采样前已经后处理上一轮、刷新采样 metadata；这里从刷新后的历史准备 SO mask，不直接沿用最早调度时的旧前缀。（`worker.py:execute_model_step`；`zos.cpp:update_metadata_for_sampling_zos`。）

对 `[3,1,4]`：

| 主模型预测行 step | 该行的条件前缀 | mask / 操作 |
| --- | --- | --- |
| 0 | 已确认历史 | S0，允许 `{2,3}` |
| 1 | 假设候选 3 已接受 | S1，允许 `{4,5}` |
| 2 及以后 | 必须先接受候选 1 才能到达 | 1 在 S1 非法，停止向后预演，不生成这些行的约束 mask |

临时接纳的候选 3 最后会 `rollback(1)`，matcher 回到本轮已确认的 S0。预演不等于概率验证通过，也不提前把候选永久写入语法历史。等实际输出产生，下一轮再消费真实接受前缀与最终 token。

mask 是 `[请求数,ceil(V/32)]` 的 int32 位图，一个 bit 对应一个词表 ID。六词例子中 `{2,3}` 为十进制 12，`{4,5}` 为 48。CPU 生成 mask 时与 logits 计算重叠，通过专用 copy stream 异步 H2D；消费流在使用前等待 event。实际置 `-inf` 由本仓库 CUDA TileLang `apply_token_bitmask_by_step_inplace_tl` 完成，不是 Python 对词表逐项循环。

变长 q 下还要检查行边界：mask 写入位置是 `ftp[request]+step`，达到下一请求起始行（或 logits 末尾）就返回。即使 CPU 为最大 N 预演出更多 mask，也不能在 A 的 q=2 时把 step=2 写到下一个请求的首行。（`layers/sampler.py:_get_so_mask/_verification`；`structure_output/matcher.py:accept_token/rollback`；`tilelang_ops/cuda/structure_output.py`。）

## 3. 主模型先屏蔽再选 top-k，draft Q 不按 SO 重写

Decode 的实际顺序为：完整词表 logits → SO mask → force-topk → 温度及普通 top-p/top-k → target 分布 P。若同时启用 blacklist，它在 SO 之前屏蔽；本例不启用。不能先从完整词表选三项、再屏蔽非法项，否则可能丢失原本合法但排名较低的词。

例如主模型 step1 的原权重为 `[.4,.12,.1,.08,.2,.1]`，原 top3 是 `{0,4,1}`，不含 EOS=5。SO 允许 `{4,5}` 后，只有 ID4 的 .2、ID5 的 .1 保留；此时再选三列，得到两个有限值和一列 `-inf`，归一化后 EOS 概率为 1/3。填充列的 ID 不影响它的零概率。

DFlash 的 `sample_drafts` 没有施加这套逐步 SO mask，因此它可能提出非法 ID1。保存的 Q 必须仍是实际产生该候选的分布；不能在验证时把 Q 按 SO 屏蔽、重新归一化后冒充原 proposal。

force-topk 下，`remap_draft_topk` 将 Q 按词表 ID 对齐到当前 target 的列空间。Q 没有的 ID 对应 logprob=`-inf`、概率 0；原候选 ID 不在 target 选集则返回 `draft_local_id=-1`，fused sampler 强制拒绝。非法 ID 也可能碰巧作为 `-inf` 填充列保留，此时 P[d]=0，接受率仍为零；下例用缺失分支演示。对齐后 Q 的质量和可能小于 1，**不能再次归一化**，否则改变接受比值和拒绝修正。（`sampler_utils.py:process_sampling`；`tilelang_ops/cuda/sampler.py:remap_draft_topk_tl`；`cuda/fused_sample.py`。）

第一行 target 的 SO 允许 `{2,3}`，给定原权重 ID2=.35、ID3=.30，选择列 `[2,3,0]`：

```text
target 词表 ID           [2,          3,          0]
P₁                      [0.538462,   0.461538,   0]
按 ID 对齐的 Q₁         [0,          0.609756,   0]
候选 ID3 的 target 局部列为 1
接受率 = 0.461538 / 0.609756 = 0.756923
```

若给定随机数 0.6，接受候选 3。接受率来自截断/约束后 P 与原采样 Q 的比值，不来自 SO 的真假判定或 confidence；SO 通过 P 的支持集和归一化间接改变它。

所选 remap 设备体用分段共享表按 ID 写入/读取 logprob，并单独查找候选在 target 中的位置。Python reference 的 dense scatter/gather 是解释语义，不是生产实现。

## 4. 主例 q=2：接受 3 后，从 SO 限定的 fresh 行采 EOS

主模型输入只有 `[anchor2,candidate3]`，位置 `[6,7]`。step0 验证候选 3 并接受；step1 已是本轮最终 fresh 行，**不会验证候选 1**。它在前缀 `[3]` 下使用 S1 mask。

给定该行的 target 小空间：

```text
target 词表 ID         [5(EOS),  4,       0]
P₂                    [1/3,     2/3,     0]
fresh 随机数 0.2 → 局部列0 → EOS=5
```

GPU 产生待提交 `[3,5]`。CPU 接受 3、追加 EOS 后结束请求。主模型本轮只计算至位置 7，因此 cache 的计算长度和最终记账长度均为 8；提交长度由 7 到 9。EOS 位于位置 8，本身没有主模型 KV，也无需再算下一轮才能宣布结束。

如果 step0 拒绝候选 3，则 step0 就变成最终修正采样位置，只从该行合法支持集抽 token；step1 不再贡献输出。若某候选 SO 非法、或被 force-topk/普通过滤排除，使 P[d]=0，则不能接受它。

## 5. q=4 对照：候选 1 非法，第二行从修正分布采 EOS

保持同一起点，改为主模型输入 `[2,3,1,4]`，位置 `[6,7,8,9]`。step0 仍接受 3，step1 现在是验证候选 1 的行。该候选在 S1 非法，target 仍只允许 `{4,5}`。

本例保存的第二行 draft 信息来自原权重 `[.13,.50,.10,.07,.12,.08]`，选中 ID `[0,4,1]`，归一化质量 .75：

```text
draft 词表 ID          [0,          4,        1]
Q₂                    [0.173333,   0.16,     0.666667]
target 词表 ID         [5,          4,        0]
P₂                    [0.333333,   0.666667, 0]
对齐的 Q₂             [0,          0.16,     0.173333]
原候选 ID1 不在 target 表中 → local_id=-1 → 拒绝
```

拒绝后，设备使用与完整词表路径相同的 penalty 修正，只是运算在 target 的小空间中：

$$R_j=\max(P_j-\exp(-5\times10^{-5})Q_j,0).$$

本行 R 约为 `[0.333333,0.506675,0]`，归一化后 EOS 概率约为 **0.396822**，给定随机数 0.2 仍选 EOS。主例 q=2 的同一行是 fresh sampling，EOS 概率是 **1/3**；两个分支恰好得到同样 ID，不代表抽样分布相同。上述 penalty 与理想 `(P-Q)+` 的差异继续保留，不能称严格无损。

step2 因语法预演遇到非法 1，没有 SO mask；设备仍可能计算并原始接受候选 4。本例给定随机数使原始接受结果为 `[真,假,真]`，`get_accept_result` 最终只保留第一项和 step1 的最终采样，后面的未约束行不会提交。不能因为一个死行算出了 token，就认为 SO 输出被绕过。

本轮曾计算 cache 长度 10，最终只提交 `[3,5]`、逻辑 cache 记为 8、提交长度 9；无效尾不属于请求下一轮的有效历史。物理缓存字节不会因此逐项清零。（`sampler.py:_verification`；`cuda/fused_sample.py`；`cuda/sampler.py:get_accept_result_tl`；`scheduler.hpp:process_outputs`。）

## 6. GPU 的 EOS 标记不负责截断输出

`prepare_sample.cpp` 为所选 speculative 路径准备两个 stop 槽位：`[eos_id,-1]`；`ignore_eos=True` 时是 `[-1,-1]`。这不是任意 stop 字符串或任意数量 stop ID 的通用实现。

`finalize_verification_tl` 按首拒绝或全接受决定 `last_valid_offset`，打包接受前缀和最终采样；若有 confidence，再扫描这段待提交 token 是否命中 stop ID，产生 `emitted_stop_token`。它**不会**按第一个 EOS 缩短 `last_valid_offset`，也不将 EOS 后已接受项改成拒绝。首拒绝之后的死行不属于扫描范围，即使含 EOS 也不触发该标记。

`Sampler.forward` 仍调用 `mtp_module.decode_forward` 生成下一串候选，随后用普通 PyTorch `masked_fill_` 将命中请求返回的下一轮 confidence 置零。因此 EOS 标记可以抑制下一轮预算收益，但不是取消已经提交的 GPU 工作，也不保证零 confidence 的请求一定只分到一行。没有 confidence 时不生成该标记，CPU 的 EOS 停止逻辑仍存在。（`tilelang_ops/cuda/sampler.py:finalize_verification_tl`；`layers/sampler.py:forward`。）

再给一个合法候选分支 `[3,5(EOS),4]`，假设 GPU 三项均通过，最终 fresh token 是 0：

```text
GPU 接受前缀           [3,5,4]
GPU 最终采样           0
GPU last_valid_offset  3
GPU 待提交序列         [3,5,4,0]
emitted_stop_token     True
CPU 实际提交           [3,5]
```

该仓库的 XGrammar wrapper 在接纳 EOS 后，后续 `accept_token` 返回真、mask 放全，配有自己的回退计数；这样可以支撑尚未提交完的候选预演，不能把 EOS 后的设备尾部解释成新的用户输出。DFlash 也可能已经围绕 GPU 最终 token 0 做了工作；CPU 结束该请求后不再提交这些结果。（`structure_output/matcher.py:finished/accept_token/fill_vocab_mask/rollback`。）

## 7. CPU 按实际追加数停止、回填 cache，并限制输出 payload

`Scheduler::process_outputs` 先 `advance_optimistically(q)`，收集设备接受前缀，再接最终 sample，逐 token 执行：追加 ID → 增加 `token_cnt` → `_check_stop`。遇到 EOS 或长度限制即跳出，后续 token 不追加。Decode 最后执行：

$$cache.num\_tokens=previous\_num\_tokens+token\_cnt.$$

这里 `token_cnt` 是**实际追加数**，不是 GPU 接受数加一。停止在接受前缀内部时，即使 EOS 自身已经被主模型计算，源码也按实际追加数统一回填，不把“计算过的最大有效物理位置”直接当逻辑 cache 长度。

| 从同一 cache6/提交7 起点出发 | q / 曾计算长度 | CPU 追加 | 最终逻辑 cache | 提交长度 |
| --- | --- | --- | --- | --- |
| 主例：接受 3，fresh EOS | 2 / 8 | `[3,5]` | 8 | 9 |
| q=4：接受 3，拒绝 1 后抽 EOS | 4 / 10 | `[3,5]` | 8 | 9 |
| q=4：GPU 全接受 `[3,5,4]`，bonus0 | 4 / 10 | `[3,5]` | 8 | 9 |
| 仅剩一个输出名额，先追加 3 | 2 / 8 | `[3]`，长度停止 | 7 | 8 |

第三行中 EOS 在位置 8，虽已计算，它也不在记账后的有效范围 `[0,8)` 内。这是结束时该代码的统一计数方式，不表示必须补算 EOS，也不需要为了结束请求保留它的 KV。SWA、压缩和 state 的物理留存、回退余量及最终资源释放由各自缓存协议处理，不是用一条清零操作实现。

后续 `build_request_outputs` 读取 `pushed_tokens_before_finish`，只构造真正追加的输出 payload。因此设备的 `[3,5,4,0]` 不会整个返回给调用者，最后一个实际输出带结束状态；此处讨论内部 token ID，未分析 tokenizer 对 EOS 文本的展示。原始按深度接受统计仍可能包含 EOS 后的设备接受项，不能当作真实交付 token 数。（`csrc/engine/scheduler.hpp:process_outputs/_check_stop`；`sequence.hpp:KvCacheState`；`outputs.hpp:build_request_outputs`。）

ZOS 下当前 forward 可能早于 CPU 发现上一轮 EOS。若 EOS 在设备接受前缀内部，下一步设备长度修正仍以 GPU 的 `last_valid_offset` 为输入，不是 CPU 停止位置；这些额外计算不再成为合法输出。CPU 后处理后续在途结果时，已经结束的请求走 `seq.is_finished()` 跳过追加和 cache 推进；MTP slot、缓存和延后持有对象分别经释放流程处理。不能由“发现 EOS 后不再调度”推断系统从未多算过一轮。

## 8. 开关和错误路径保留哪些边界

`ignore_eos=True` 不把 EOS logit 设为 `-inf`：它允许 EOS 作为 token 出现，但不因 EOS 结束，也关闭所选 GPU stop 检测；SO mask 仍由 matcher 决定。`first_n_token_no_eos` 在所读入口只对值等于 1、且为最后一个 prefill chunk 的首次输出施加抑制，不能按名字推定任意前 n 个 Decode 输出都会屏蔽 EOS。普通 Decode 中的停止检查另由 scheduler 处理。

SO 的 matcher 编译/运行失败会标记该请求失败；`process_outputs` 检查账本中的 `structured_output.status==-1`，设置 `FINISHED_SO_FAILED`，有内部占位记账，不能退回无约束自由生成。所读 `_preempt` 对非零 SO 状态也选择结束而非普通重算。这些是已核代码条件，不代表本页覆盖所有错误/抢占时序。SO 语法合法、matcher 完成与 scheduler 请求停止也不是同一个条件；本页的终止依据为 EOS 或长度限制。

## 9. PyTorch、自定义算子和 CPU 的分工

| 工作 | 所选实际实现 |
| --- | --- |
| 模块/参数容器、张量分配、切片/stack、draft 局部 ID gather | PyTorch/Python |
| SO 当前历史更新、候选预演与 rollback、语法生成 mask | Python wrapper 调外部 XGrammar CPU matcher；不是模型 GPU 算子 |
| SO 位图传输、流/event、confidence 置零 | PyTorch CUDA 接口与普通 `masked_fill_` |
| 完整词表 logits 投影 | 既有 DeepGEMM 路径；force-topk 不缩短该 GEMM |
| force-topk 选择值/词表 ID | 所锁 DeepSelect 编译 CUDA backend，非 `torch.topk` |
| 按请求/step 将非法 logits 设为 `-inf` | 本仓库 CUDA TileLang SO mask 核 |
| draft/target ID 对齐、局部列/词表 ID lookup | 本仓库 CUDA TileLang `remap_draft_topk` / `map_lookup` |
| P/Q 接受、拒绝或 fresh sampling、连续前缀、EOS 标记 | 本仓库 CUDA TileLang；reference 的 PyTorch 实现不在生产路径 |
| 逐 token 停止、cache 回填、payload 截断与结束状态 | C++ scheduler / outputs，Python 引擎串接 |

[CPU FP64 教学算例](../assets/deepinfer-constrained-speculative-decoding/small-request-example.py)续接同一请求起点，给定新边界 logits、显式 top-k 列映射和小语法，核对 mask 预演/回退、词表对齐不重归一化、非法候选拒绝、q=2 fresh/q=4 修正、EOS/长度截断、逻辑 cache 和 payload，以及接受前缀内部/死行 EOS 的区别。未导入或运行真实模型、DeepSelect、XGrammar、C++ scheduler、GPU/流、定点 RNG 或 KV 存储；小词表也不满足真实核尺寸契约。

已核范围限于上述路径；golden override、trigger/bound 的全部语法状态、CP>1、完整 XGrammar 编译/匹配内部、DeepSelect 设备选择体及全部停止/抢占组合没有由本例覆盖。没有质量、性能或设备兼容性结论。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮补读 sampler 的 SO 准备/验证/停止反馈、DFlash draft 抽样、force-topk remap 与所选 CUDA mask/接受/前缀/EOS 局部、C++ 采样准备/逐 token 停止/cache/payload、matcher wrapper 与所列失败/抢占条件；基本模型、预算和缓存协议复用前页。外部 XGrammar 实现未取得/运行，本页只核本仓库的接口与状态 wrapper。
- 父仓库锁定的 DeepSelect，commit `bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18`，`https://github.com/deepseek-ai/DeepSelect/tree/bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18`。本轮核 `deep_select/interface.py` 的对齐分配、索引返回和编译 backend 调用，不称完整 top-k 设备实现核验。
