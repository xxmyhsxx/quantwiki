---
title: DeepInfer YoCo：共享特征、跨层 KV 与请求生命周期
type: implementation
tags:
  - inference
  - kv-cache
  - speculative-decoding
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer YoCo：共享特征、跨层 KV 与请求生命周期

本版本的 YoCo 将主模型分成前面的 producer 层和后面的 consumer 层，让 consumer 的 KV 投影可复用同一份特征。它还有独立的跨层共享配置，决定哪些层复用压缩 KV、index-K 或已选 top-k。共享特征不等于共享所有缓存：默认 YoCo consumer 的 SWA 从公共特征生成，但仍使用各层自己的投影和各层独立的窗口存储；压缩 KV 才可按 `layer_kv_map` 直接引用来源层的同一缓存。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、CP=1、C2/KProject 稀疏 Attention、默认 `yoco_swa_share_hidden=True`，沿请求 A 的 EOS 前状态解释。主例承接[Graph 算例](deepinfer-cuda-graph-execution.md)：已提交7个 token、KV 有效长度6、anchor2，已有候选 `[3,1,4]`，q=2 时输入位置6、7的 `[2,3]`。另用同一起点的 q=4 分支说明拒绝后的无效尾部；EOS 与抢占也作为分支，不能让已结束的 A 继续生成。本页给定合法六层拓扑和二维特征，不声称它们是未取得 checkpoint 的真实层配置或网络输出。

## 1. 哪些层共享什么，由两类规则决定

`n_prefill_layer < num_hidden_layers` 时启用 YoCo，主模型层号 `[n_prefill_layer,num_hidden_layers)` 为 consumer。名称中的 prefill 不表示这些层在 Decode 消失：所选 Decode 仍依次执行这些层。第一 consumer 的 `attn_norm_forward` 产生 BF16 特征，源码 `clone()` 保存为 `CrossLayerRuntime.shared_hidden`，避免 Attention 内部原地处理破坏它。后续 consumer 的 query 仍从各层当前 hidden 计算，SWA 和作为 KV source 的压缩投影则可从这份公共 hidden 计算。（`models/v4_modules/yoco.py:yoco_enabled/is_yoco_consumer_layer/yoco_shared_hidden_required`；`decoder_layer.py:forward`；`attn.py:_project_q_and_swa/_init_compressor_and_indexer`。）

三张独立的层映射以 `map[layer]=source` 定义缓存/结果复用：

| 配置 | 来源层做什么 | consumer 复用什么 |
| --- | --- | --- |
| `layer_kv_map` | 投影、压缩、写 `ca_cache`；C2 source 保存 `ca_state` | 同一个主压缩 KV tensor；不重复配置 compressor/state |
| `layer_index_k_map` | KProject、index-K norm/RoPE/量化并写 `ica_cache` | 同一个索引 K tensor；仍可自行算 index query/打分 |
| `layer_index_module_map` | 完成本层 index query/打分/top-k | 本轮 `topk_indices`；自身不再执行完整 indexer |

没有共享配置时，层默认自指；index-K map 还可默认跟随 index-module map。映射必须形成连续分段，consumer 只能取最近的前方 source。top-k 分段须落在一个 index-K 分段内，index-K 分段须落在一个 KV 分段内；来源/使用层相关倍率、top-k 配置必须兼容，参与层都须携带一致共享配置。KV 共享不能跨过 YoCo compaction 边界，MTP 扩展层的这些映射要求自指。（`cross_layer.py:SharedLayerTopology._validate/_validate_segmented_map/_validate_index_kv_compatibility`。）

给定六层、`n_prefill_layer=2` 的教学拓扑：

| 层 | YoCo 身份 | 压缩 KV source | index-K source | top-k source | SWA 写入 |
| --- | --- | ---: | ---: | ---: | --- |
| L0 | producer | 0 | 0 | 0 | 自己的 hidden→自己的 ring |
| L1 | producer | 1 | 1 | 1 | 自己的 hidden→自己的 ring |
| L2 | 第一 consumer | 2 | 2 | 2 | 公共 S→L2 ring |
| L3 | consumer | 2 | 2 | 3 | 公共 S→L3 ring |
| L4 | consumer | 2 | 4 | 4 | 公共 S→L4 ring |
| L5 | consumer | 2 | 4 | 4 | 公共 S→L5 ring |

L2 写供 L2–L5 读取的压缩 KV。L3 读 L2 的 index-K，但用自己的 query/权重重新打分；L4 使用 L2 的 pre-RoPE 压缩特征生成另一份 index-K，再算自己的 top-k；L5 直接复用 L4 的 top-k。所有层仍有自己的主 query、Attention 输出投影和 FFN，不能从共享 KV 推定层输出相同。

## 2. SWA 共享输入，压缩 KV 可以共享存储

设本轮第一 consumer 的 attn-norm BF16 输入为 S，各 consumer 当前特征为 $H_l$。所选默认分支的数学输入关系为：

$$Q_l\leftarrow H_lW^Q_l,\qquad K^{raw}_{swa,l}=SW^{swa}_l.$$

各层 $W^{swa}_l$ 不同，因此 S 相同仍可得到不同 KV。源码为此拆开 Q 与 SWA 投影，不能沿用同输入时的合并 GEMM。`_prepare_swa_kv` 对每层结果做 norm/RoPE/量化，并在 Decode 写入该层自己的 `swa_cache`。若关闭 `yoco_swa_share_hidden`，SWA 改从本层当前 hidden 投影，不能继续套上述公共输入公式。（`attn.py:_init_q_projections/_project_q_and_swa/_prepare_swa_kv`。）

给定 A 在位置6、7的公共二维特征：

```text
S6=[1,2]，S7=[3,4]
W_swa,L2=diag(3,1)，W_swa,L3=diag(4,1)
位置6的原始 SWA：L2=[3,2]，L3=[4,2]
仅做教学 RMSNorm 后：
L2=[1.176697,0.784465]，L3=[1.264911,0.632456]
```

真实实现另有 norm 参数、RoPE、低精度与 scale；本例设 norm 权重为1、epsilon0、RoPE 为恒等并省略量化，用来说明相同 S 不保证相同 SWA。

缓存分配也直接支持这个区别：`KVCacheManager.process` 的 SWA 部分逐层推进 state 偏移，不使用 `layer_kv_map`；主压缩部分对 L3–L5 直接执行 `ca_cache=cache_list[2].ca_cache`，不再分配各自压缩 state。index-K 则独立按其映射复用 `ica_cache`。这里的复用是 tensor/存储别名，不是每层额外复制一份数据。（`worker/cache_engine.py:KVCacheManager.process`。）

对于 L2 的 C2 source，另给 latent 等于 S、偶/奇位置逐通道 score 为 `[0,log3]` / `[log3,0]`。位置6、7组成一组，两通道权重分别为 `[1/4,3/4]` 和 `[3/4,1/4]`：

$$C_3=[\tfrac14\cdot1+\tfrac34\cdot3,\ \tfrac34\cdot2+\tfrac14\cdot4]=[2.5,2.5].$$

教学 RMSNorm 后为 `[1,1]`。真实 source 随后以压缩位置施加 RoPE、量化、写主缓存；norm 后/RoPE 前的 BF16 `pre_rope_kv` 另供 index-K source 使用。L3–L5 从同一主缓存读此组，不重复做 C2。L4 的 index-K 投影仍有自己的权重，不能把它当作已量化主缓存的简单别名。（`compress.py:Compressor.forward_store_kv_cache`；`attn.py:_compute_kv_ca_index`；[Attention 的 C2 与索引分流](deepinfer-attention-execution.md)。）

## 3. 跨层临时特征与长期缓存有不同寿命

`DeepseekModel.forward` 执行 Python 前向时创建一个 `CrossLayerRuntime`，按层传递同一对象；Graph重放执行已捕获的设备节点，不重新运行这段Python对象创建。连续分段保证一个 slot 就能保存最近 source 的 `pre_rope_kv/topk_indices`，遇到新 source 时更新。公共 hidden、pre-RoPE 特征和 top-k 是本次前向的中间值，不是“下个 token 直接读取的完整历史 KV”。持久历史位于 `GPUCacheInterface` 的主 KV、index-K、逐层 SWA 和压缩 state 视图中。

Prefill 还复用反量化/装载后的临时工作张量：KV source 构造 `[旧SWA | 当前SWA | 压缩历史]`，保存 `loaded_prefill_kv`。后续 share-KV consumer 复用同一张量的压缩区，只重写属于本层的 SWA 区；旧 SWA 也从本层 ring 重新加载。它不是连 SWA 数值一起原样继承。新 KV source 先丢弃上一段临时引用，再分配新工作张量；index-K source 也以相同原则更新自己的已加载 K/scale。（`attn.py:_prepare_prefill_kv/forward`；`index_attn.py:_load_prefill_kv`。）

Prefill 必须先装入旧 SWA，再写当前 SWA，防止长 chunk 环形覆盖旧值。Decode 先写当前值再按有效窗口读，回退容量保证后面所需的历史尚未被破坏。Graph 模式下，前向临时量对应的设备存储可由捕获的 pool 保留、重用；Python runtime 引用结束不等于立即归还整个 GPU allocation，详见[Graph 缓冲与生命周期](deepinfer-cuda-graph-execution.md)。

YoCo consumer SWA 在 state 布局中属于 `dropped` 区，表示所选落盘布局不保存这一部分，不表示运行时不分配、不读写。它和压缩 state 仍占运行/交接所需 state 空间；本页不将布局说明扩展成基础引擎已实现完整落盘恢复或 PD 服务。（`cache_engine.py:_is_dropped_swa_layer/StateBlock/GPUCacheInterface`。）

## 4. compact Prefill 少算 query，但仍写完整压缩 KV

YoCo 的模型规则与 `off/mask/compact` Prefill 截断模式要分开。Decode 本页所选路径不做这种 query compaction。compact 模式在第一 consumer 边界创建较短 metadata，gather hidden 和 mHC lazy 字段，同时保存 full metadata 与第一 consumer 的 full attn-norm hidden。后续 KV source 的 `_store_yoco_full_kv` 用 full hidden 写完整主/index KV；compact 前向只处理保留 query，并跳过重复的 KV 写入。（`deepseek.py:_init_yoco/forward`；`decoder_layer.py:forward`；`yoco.py:compact_yoco_boundary`；`attn.py:_store_yoco_full_kv`。）

截断配置要求 `keep_tokens >= window_size + max_backtracking_tokens`。在W=2、N=3、回退余量4时至少保留6行，因此另给A延长后重算的独立Prefill例：位置0–11、`keep_tokens=6`，consumer query缩到 `[6,…,11]`，但C2主历史仍需六组。只用compact六行生成KV会漏掉前三组。该保留量满足此约束，小窗口/维度仍仅用于教学。consumer的SWA只在保留范围写入；其可见下界由滑窗下界、keep矩形下界和`swa_valid_start`取最大值，前方整chunk不在保留区时还留最后一行占位，其store slot为-1。mask模式保留full行数而收窄SWA可见域；mask/compact的对应不能直接作为它们与未截断模型完全等价的证明。（`input_metadata/yoco.py:get_consumer_view/get_mask_view`；`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:update_yoco_prompt_v4/yoco_swa_visibility`。）

## 5. 拒绝候选：所有复用层共同遵守新的有效范围

主例 q=2，A 在位置6、7计算 `[2,3]`，接受 ID3 后 fresh 采得0，提交 `[3,0]`。统一计数变成 KV有效长度8、已提交长度9；下一轮 anchor0在位置8重算，尚未拥有自己的正确主 KV。L2 已发布 C2组3，L3–L5读同一组；各层 SWA 独立保存到位置7。

为了看到无效尾部，另从相同起点选择 q=4：先计算位置6–9的 `[2,3,1,4]`，接受第一个候选3、拒绝第二个候选1，修正采得0。主例与该分支最终均提交 `[3,0]`，但后者曾写到位置9：

| 状态 | 先计算/写入 | 接受与提交后有效 |
| --- | --- | --- |
| 原 token 范围 | 位置0–9 | 位置0–7；新 anchor0待算位置8 |
| C2 完整组 | 5组，含错误候选组成的 `(8,9)` | 4组，只含 `(0,1)…(6,7)` |
| SWA ring | 各层都可能有8、9旧候选值 | 后续窗口由修正位置决定，不可沿旧长度读尾部 |
| C2 state | source 保存每行 score/latent | 重算覆盖相应位置，并保留必要旧半组 |

逻辑长度回退不会立刻清零末尾字节。稀疏 indexer 使用 `klen=(position+1)//2`，top-k 显式传 `end` 限制有效键数，再转换到物理地址；dense 压缩索引也带有效长度。新的位置8只允许读前4组，且自身未满 C2组，store slot=-1；下一位置9才用修正后的8、9重写第5组。所有主 KV consumer 看到同一覆盖结果，top-k 共享结果也在本次前向重算/传递，不能延用上轮旧 top-k。（`cuda/prepare_decode_metadata.py`；`index_attn.py:_decode`；`attn.py:_compute_kv_ca_index`。）

给定原 token block_size=4、block table为 `[2,5,7]`，每块容纳两个 C2组，有效4组的物理槽为 `[4,5,10,11]`，旧第5组仍在槽14，但不能参与选择。教学脚本把无效尾分数设得很大，检查带 `end=4` 的选择仍排除它；补写位置8不更新槽14，位置9才覆盖它。这里的物理 ID 是人工给定布局，不是实测分配结果。

回退还需要保留足够字节，mask 不能恢复已经覆盖的数据。`MAX_BACKTRACKING_TOKENS` 至少为 `N+1`；窗口W、回退余量B时，推理 SWA ring为 `W+B`，C2 state ring为 `2+B-1`。本例 W=2、N=3，分别为6与5；即使第一候选就拒绝、新 batch 从位置7起写7–10，也保留位置6的半组 state，才能重算 `(6,7)`。CUDA 压缩核先写完整当前 batch 的 score/latent，再计算完整组，因此余量必须覆盖整个写入批次。（`environ.py`；`cache_engine.py:get_inference_swa_block_size/get_inference_compress_block_size`；`cuda/compress.py:compress_and_update_state_decode_tl`。）

上述拒绝只收回有效范围，不要求立即释放所有尾部预留块。`_append_slot` 按已提交长度、inflight 和 draft 余量计算需求，后续有多余块才归还；保留容量与可读历史是两件事。DFlash 自己的 main/draft KV 还遵循先用新 draft keys 覆盖无效尾部、再读有效锚点窗口的协议，不能由主 KV 回退代替，见[DSpark 缓存修正](deepinfer-dspark-speculative-decoding.md)。（`sequence.hpp:Sequence.get_num_blocks`；`scheduler.hpp:_append_slot`。）

## 6. EOS：先确定实际提交数，再完成资源归还

CPU `process_outputs` 先乐观推进本轮 q，再依次追加接受前缀和最终 sampled token，逐个检查停止；最后以实际追加数回填 `cache.num_tokens`。q=2 fresh EOS分支提交 `[3,5]`，由6推进到8、提交长度到9。若 q=4 的设备接受前缀中已有 `[3,5,4]`，CPU也在5处停，只追加两个；不能按设备接受数把 EOS 后的4一起提交。即使 EOS对应KV已计算过，所选实现仍按实际追加数统一回填，不额外补一格。（`scheduler.hpp:process_outputs`；`sequence.hpp:KvCacheState`；[EOS 与提交](deepinfer-constrained-speculative-decoding.md)。）

发现停止时释放 request 的 MTP info slot；已排入设备的工作可能仍多算。后续调度将 finished 请求放进 `finished_seqs`，`pre_sampler_sync` 对 NORMAL/COMPLETION 调用 `finalize_seq→scheduler.free_seq`：归还一个 state ID、该请求 block table中的块，再清空 block table，不是对共享 consumer 逐层重复归还。state ID覆盖该请求所有层的 SWA/compression state区域，block ID覆盖该块各来源层的压缩 KV/index-K区域；跨层别名不产生另一套请求所有权。（`scheduler.hpp:free_finished_seqs/free_seq_nolock`；`llm_engine.py:pre_sampler_sync/finalize_seq`；`cache_engine.py:KVCacheManager.process`。）

底层 `Blocks.free` 递减引用计数，归零才回可用队列；fork/clone pin等持有者可使它暂不归零，这与同请求的层间 alias不同。归还 ID 不调用逐层 KV 清零，也不释放整个预分配 GPU tensor，后续请求按新 metadata 和写入覆盖复用。请求输出和 SequenceMetadata 对象另由 `DeferredRelease` 延后一轮回收；clone源的 unpin会等复制event。不能把这些对象池延迟描述成所有 KV块都有同一套每轮 pin 机制。（`block_manager.hpp:Blocks/BlockManager`；`llm_engine.py:DeferredRelease`。）

## 7. 抢占：可重算分支重建历史，旧在途输出不能推进新状态

所选 NORMAL、无 SO、允许重算的抢占分支执行 `reset_for_recompute`，把 cache进度及前值、SWA有效起点、inflight、draft/收益和MTP配对计数复位；已提交 token列表保留。随后请求进 waiting队头，旧 state/block/MTP槽归还，再由新调度分配资源、从已提交token重新 Prefill。它不是把旧consumer KV指针搬给另一个请求继续读，也不是只重算最后一个anchor。（`scheduler.hpp:_preempt`；`sequence.hpp:Sequence/KvCacheState/MtpState.reset_for_recompute`；`block_manager.hpp:allocate_seq`。）

ZOS旧 Decode可能在抢占时尚未CPU后处理。`process_outputs` 看到 WAITING的旧步便跳过追加和cache记账，`process_MTPInfo`也跳过，防止重置后又被旧候选/计数污染；已 finished的旧结果也不再次提交。所选 worker先提交当前前向、等待并处理前一步、再采样当前；`sample_end_evt`保护后处理所消费的结果，设备写入仍受当前流与算子内部流依赖约束。抢占可在CPU归还资源后、设备旧工作尚未全结束时发生，不能虚构“每次free前全设备同步”或从CPU引用计数独自证明任意并发安全。（`worker.py:execute_model_step/_post_process_step`；`scheduler.hpp:process_outputs/process_MTPInfo`；`llm_engine.py:step/pre_sampler_sync`。）

若开启 `stop_preempted_request`，或 SO状态非0，则走 `FINISHED_PREEMPTED` 并归还，不进入重算；COMPLETION引擎构造要求停止抢占，不能假定它拥有普通 Prefill重算通道。compact Prefill和重算还可能改变截断结果，源码明确允许该类变化；本页不承诺截断模式下重算逐位恢复旧输出，也不覆盖全部fork/跨进程恢复/通信时序。

## 8. 操作分工与算例边界

| 工作 | 所选实现 |
| --- | --- |
| 判断consumer/source、构造拓扑、传递runtime对象 | Python；构造时校验，非设备算子 |
| 公共BF16特征clone、tensor视图/别名、临时分配、部分copy | 普通PyTorch；Graph时设备工作可随前向捕获 |
| Q/SWA/压缩输入、KProject投影 | `ReplicatedLinear` 调DeepGEMM等专用GEMM；共享S不表示使用普通 `nn.Linear` |
| SWA norm/RoPE/cast/store、C2 state与压缩、cache装载/存储 | 本仓库TileLang等自定义设备核；C2 score/latent是FP32 state |
| index logits/top-k、物理索引转换、主Attention | DeepGEMM、专用top-k/TileLang、FlashMLA；对应条件见Attention页 |
| compact metadata与mHC/hidden gather | C++准备映射；Python切视图、调用自定义gather核 |
| 提交/停止/抢占/块引用计数和空闲队列 | C++ scheduler/BlockManager，非PyTorch GPU算子 |
| 延后对象回收、event等待和clone源unpin | Python/C++池管理与PyTorch CUDA event；不是对所有KV逐层清零 |

[CPU教学脚本](../assets/deepinfer-yoco-kv-lifecycle/small-request-example.py)复用A的ID/进度，给定合法六层映射和二维特征，核对共享层段、私有SWA与主/index缓存别名、两token C2、Prefill工作张量复用与先读后写、q=2/q=4及首拒绝的有效范围/覆盖、EOS提交截断、引用计数和WAITING旧输出守卫。纯NumPy FP64算术省略真实norm参数/epsilon、RoPE、量化/packing；BFloat16舍入、真实top-k同分、模型、实际allocator/调度并发、CUDA Graph/流/通信、设备性能与质量均未执行或验证。额外位置/投影/物理ID是教学给定值。

本轮静态核查覆盖所选CP=1正常路径及明确列出的停止/抢占守卫，不代表CP>1、Ascend、完整candidate-block分支、fork/COW各组合、外部恢复与基础引擎扩展点均已验证。共享图与存储规则来自源码，教学脚本不能替代设备或端到端一致性测试。

[fork/COW前缀共享与克隆](deepinfer-fork-cow-prefix-sharing.md)继续区分跨请求所有权：fork先pin继承块/state，接入时私有化尾部，再等clone事件归还不再共享的来源引用。该页核完成前缀Decode与未完成Prefill的不同对齐规则，以及为何pin本身不能冻结活跃生产者，不把层间alias当作跨请求COW。

[CP行布局与compact重分布](deepinfer-context-parallel-layout.md)补CP>1：旧full-mirror贡献经all-gather后重新分配到compact-mirror，mHC字段同步变换，完整KV仍从full特征写入。该页说明非零pad、绝对位置的ks/ke与Decode恢复完整行输入，并区分query分工和每rank本地可读缓存。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-21静态核读 `cross_layer/yoco/decoder_layer/attn/compress/index_attn`、cache布局/分配、compact metadata/C++可见域、所选CUDA C2/长度/存储索引设备局部，以及scheduler/Sequence/BlockManager/worker/DeferredRelease的提交、抢占和归还主线。既有Attention/DSpark/Graph解释复用前页固定版本，不取得新版本或以未运行代码推定性能。
