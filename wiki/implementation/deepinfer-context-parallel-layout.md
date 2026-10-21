---
title: DeepInfer CP：mirror 行切分、KV 索引与 compact 重分布
type: implementation
tags:
  - inference
  - kv-cache
  - cuda
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer CP：mirror 行切分、KV 索引与 compact 重分布

DeepInfer的所选CP（context parallel，上下文并行）在Prefill把同一请求的query行分给多个rank执行，再聚合生成KV所需的投影，供各rank读取完整有效历史。它没有将KV永久按query的zigzag归属切成互不重叠的片段。YoCo compact改变query行数后，要重新分配保留行，并保持完整KV写入；Decode则广播完整本轮输入，不再沿用Prefill的mirror切分。CP组内query协作与MoE的EP专家分工分别理解。

本地Attention输出怎样进入专家分发，见[CP、Attention DP与EP衔接](deepinfer-parallel-group-handoff.md)：EP覆盖既有ranks而非再增加一个设备轴，结果回到原本地行，随后继续下一层。该页区分CP的行恢复、EP同源专家贡献求和，以及Decode的CP副本不相加。

固定DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`及随父pin的DeepEP，选择NVIDIA、CP=2、C2/KProject稀疏Attention、不启用candidate-block的主线。回到A的六token Prefill `[4,1,0,3,1,4]`，其后采出anchor2并进入前例的cache6/提交7、q=2 Decode。另给A延长至12token后重算Prefill的独立分支，演示真正的compact重分布；不把它与主例cache6的Decode混成同一时刻。小特征、投影、选择分数和后续token为教学值，不运行真实模型或多卡通信。

## 1. mirror/zigzag 分的是 query 行

`DeepseekModel.forward`先对原始varlen `input_ids`做embedding；Prefill且CP>1时调用 `prepare_for_mirror_cp`，再gather hidden到本rank的mirror布局。positions、有效掩码、indexer边界等随同变换；input_ids保留原布局，不能按它的长度推断后续本地hidden行数。Prefill使用eager前向，所以这些metadata字段可重新绑定张量。（`models/deepseek.py:forward`；`input_metadata/input_metadata.py:prepare_for_mirror_cp`。）

一条请求有q行、CP大小为R时，定义 $s=\lceil q/(2R)\rceil$，将query切成2R块，每块s行，不足补pad。rank r取得第r块和第 `2R-1-r` 块，按先前半、再镜像后半的顺序排列。因此每请求每rank有2s行，多请求的本地总行数为 $L=\sum_i2s_i$，pad按每条请求分别加入。

给定A的q=6、R=2、s=2：

| rank | 块号 | `mirror_cp_index` | 有效位置 |
| --- | --- | --- | --- |
| 0 | 0和3 | `[0,1,-1,-1]` | 0、1 |
| 1 | 1和2 | `[2,3,4,5]` | 2、3、4、5 |

较早query通常可见较少因果历史，镜像组合旨在平衡前后块的工作；不保证短请求或任意稀疏配置恰好均分。本例rank0仅2行有效，rank1有4行，不能从每rank分配4行推断计算负载相同。（`tilelang_ops/prepare_cp_mirror.py:prepare_cp_mirror_ref`；所选CUDA `prepare_cp_mirror_tl`；`csrc/engine/input_metadata/prepare_tensor_input_base.cpp:prepare_prompt_base`。）

## 2. 反向索引指向 rank 拼接缓冲，不是本地行

`mirror_cp_index[i]=g`表示本rank第i行从原始varlen第g行读取；all-gather按rank顺序拼接，通信行地址为 `rank*L+i`。`mirror_cp_reverse_index[g]`指向这个拼接地址，才能还原原始顺序：

```text
rank0持有：[x0,x1,pad,pad]
rank1持有：[x2,x3,x4,x5]
拼接结果： [x0,x1,pad,pad,x2,x3,x4,x5]
reverse：  [0,1,4,5,6,7]
恢复结果： [x0,x1,x2,x3,x4,x5]
```

这张reverse在各rank相同，但不是各自mirror数组的单卡局部逆。直接取拼接缓冲前6行会错误地包含pad、漏掉4和5。所选CUDA核先做前缀扫描，再按输出行scatter生成正反映射和每倍率的ks/ke；不能把Python reference当作生产执行。（`tilelang_ops/cuda/prepare_cp_mirror.py:prepare_cp_mirror_tl`。）

row gather使用本仓库TileLang算子，-1及其他越界行填零，而不是Python负下标。`valid_token_mask=mirror_cp_index!=-1`标识真实query，MoE据此处理pad，最终reverse排除pad。中间Attention等仍可能计算pad行，不能把所有pad输出都当作零。（`tilelang_ops/gather.py`及`cuda/gather.py`；`input_metadata.py:prepare_for_mirror_cp`。）

## 3. 各 rank 怎样生成并持有 KV

主query/Q_B和index query保留本地mirror行；KV投影需要恢复整条请求的历史顺序，走另一条数据流：

| 对象 | 本地计算 | 跨rank聚合后怎样使用 |
| --- | --- | --- |
| SWA | 从本rank特征投影、norm/RoPE/cast往返 | 聚合SWA行，用reverse恢复原varlen，写各rank本地SWA缓存 |
| C2主KV | 本地生成score/latent投影 | 聚合后压缩核通过reverse读取正确token，生成完整新压缩组并写各rank本地cache/state |
| index-K | 从完整pre-RoPE压缩特征做KProject | 各rank写本地完整index-K，再给本地query打分 |
| top-k | 本地query读取完整有效index-K | 每query一份结果，仍按本rankquery行排列 |

`attn.forward`的 `use_cp`只在Prefill且CP>1时成立。它先提交压缩输入all-gather，重叠Q/SWA计算；SWA聚合后用reverse恢复，压缩器则把reverse传给设备核，在读取聚合score/latent时直接做坐标转换。C2必须按逻辑相邻位置组对，不能把rank拼接相邻行直接配成组。Prefill压缩核先读取可能来自旧chunk的半组并计算，再保存新tail state；这与Decode的先存整batch再算组是不同顺序。（`attn.py:forward/_prepare_swa_kv/_store_main_kv`；`compress.py:Compressor.forward_pre_norm`；`tilelang_ops/compress.py`及`cuda/compress.py:compress_and_update_state_prefill_tl`。）

因此本分支中每rank都有可读取完整历史的本地cache，物理GPU指针各自独立；metadata中的同一block/state ID指向各rank自己的池，不是跨GPU相同地址。复制历史会占本地存储，不能用CP大小直接除KV容量，也不能由CPU算例推定真实设备cache逐位一致。YoCo仍按层图决定哪些层写、哪些层在同一rank内alias，见[YoCo缓存生命周期](deepinfer-yoco-kv-lifecycle.md)。

通信使用 `CPManager→DeepEP BucketBuffer`，不是这里调用普通 `torch.distributed.all_gather`。`all_gather`调用时已提交通信，返回getter延后建立当前流消费依赖；结果将 `[R,L,…]` 视为 `[R*L,…]`，alias会话缓冲。DeepEP可为外部/非连续输入暂存，涉及普通PyTorch复制。原生NVLink CE信号/复制、RDMA及混合路径、event/epilogue与下一session覆盖前的消费者依赖见[BucketBuffer通信与复用](deepinfer-bucketbuffer-communication.md)；session退出不自动等GPU，CPU算例也不证明真实设备流水。（`parallel_utils/cp.py`；`userbuffer.py`；所锁DeepEP `buffers/bucket.py:BucketSession/BucketBuffer.all_gather`。）

## 4. query位置、压缩键编号和物理槽不能混用

对请求i，历史含k行、本轮query为q行、块内query偏移j，绝对位置为 `p=k-q+j`。倍率c的indexer范围是：

$$ks_i=\sum_{h<i}\max(1,\lfloor k_h/c\rfloor),\qquad ke_{i,j}=ks_i+\lfloor(p+1)/c\rfloor.$$

`ks`是多请求压缩工作张量的起点，`ke`是因果可见的exclusive end；pad的ke=ks，不表示pad在位置0有真实键。`max(1,…)`保留短请求的布局占位，不增加其有效压缩键。CP核在本地mirror布局直接生成这些边界，不按本地行号重新计算位置。

A的C2本地ke为：

```text
rank0 query位置 [0,1,pad,pad] → ke [0,1,0,0]
rank1 query位置 [2,3,4,5]     → ke [1,2,2,3]
本例ks全0；加短请求C时，C的ks从A的3个压缩键之后开始。
```

Prefill indexer用DeepGEMM计算本地query logits，top-k限制有效end，并加ks作为压缩工作张量中的全局键行。主Attention再将其加上 `[旧SWA | 当前SWA]` 区域长度，得到最终BF16工作张量索引。Decode则通过block table转换为持久cache物理槽；两者不是同一单位。（`index_attn.py:_topk_prefill/_topk_decode`；`attn.py:_prefill_attention`；`tilelang_ops/kv_index_cat.py`。）

给定W=2、A当前6行，Prefill工作张量为 `[旧SWA2 | 当前SWA6 | 压缩3]`。位置5若教学选中压缩组1，压缩区编号是1，最终工作张量行是 `2+6+1=9`。沿前页B=4、block table `[2,5,7]`，该组的Decode物理槽却是 `2*2+1=5`。当前SWA位置4、5对应工作张量行6、7；它们也不是rank拼接行或state ring槽。

分块Prefill同样使用绝对位置：若先处理4行，rank0持有0、3，rank1持有1、2，C2组会跨rank，因此必须先聚合。若前chunk停在位置4的半组，下一chunk仅处理位置5，则q=1、k=6；rank0有该行，rank1全pad仍参与通信，ke为3而不是按本地行0算成0，压缩器还要读旧state中的位置4。

## 5. YoCo compact 边界必须重新分配保留行

compact不能只在各rank原有行中取后缀，因为保留后的query长度改变了zigzag块大小，新的rank归属也随之改变。`get_consumer_view`执行三步：用compact q边界与原始k边界生成新mirror；建立每rank旧布局的贡献列表并all-gather；从贡献拼接缓冲gather到本rank新mirror布局。保留原始k使新的 `k-q_c` 包含被裁去前缀，ke仍依据原绝对位置。（`input_metadata/yoco.py:get_consumer_view`；`yoco.py:yoco_boundary_compact`；`tilelang_ops/cuda/prepare_cp_mirror.py:yoco_cp_boundary_fused_tl`。）

截断还要求 `keep_tokens>=window_size+max_backtracking_tokens`。沿W=2、N=3、回退余量4，至少保留6行；所以6行A主例不会真正缩短。另给A延长输入后的12行重算Prefill，保留 `[6,…,11]`：

| 布局 | rank0 | rank1 |
| --- | --- | --- |
| 原12行mirror，s=3 | `[0,1,2,9,10,11]` | `[3,4,5,6,7,8]` |
| 旧本地贡献下标 | `[3,4,5]`→位置9、10、11 | `[3,4,5]`→位置6、7、8 |
| 新compact mirror，s=2 | `[6,7,pad,pad]` | `[8,9,10,11]` |

贡献按rank拼接成 `[9,10,11,6,7,8]`；对compact原顺序 `[6,7,8,9,10,11]`，贡献反向索引为 `[3,4,5,0,1,2]`。新mirror在compact坐标中分别为 `[0,1,-1,-1]`、`[2,3,4,5]`；合成boundary索引为 `[3,4,0,0]`、`[5,0,1,2]`。于是位置6、7从旧rank1转到新rank0，位置9–11从旧rank0转到新rank1，不发生重新tokenize或RoPE位置归零。

两次gather有一个pad细节：-1经第一次gather成为整数0，第二次gather可能读贡献缓冲第0行的真实位置9。若用原位置标记hidden数据，其rank0边界标签可能是 `[6,7,9,9]`；这不是positions metadata，后者的pad仍由单次gather填0，后两行有效掩码为False。不能用“非零”判断真实token，反向恢复和sampler只选择有效行。（`input_metadata/yoco.py:get_consumer_view`的boundary索引与valid mask。）

mHC residual和post/pre/comb混合张量也沿token轴做同样重分布，不能只搬主hidden。已有top-k/候选块行同步gather，候选派生长度与调度缓存清空后重建。`decoder_layer`分别保存原full布局的attn-norm hidden和新的compact hidden，前者经 `_store_yoco_full_kv` 写完整6个C2组；后者仅执行保留query。用compact六行生成全部KV会漏掉前三组。新query的ke是rank0 `[3,4,0,0]`、rank1 `[4,5,5,6]`，依然包括裁去的历史。（`yoco.py:gather_hc_lazy/compact_yoco_boundary`；`decoder_layer.py:forward`；`attn.py:_store_yoco_full_kv`。）

## 6. 输出恢复与 Decode 衔接

模型末尾对本地hidden做all-gather，再按当前metadata的reverse恢复原行序。无compact时回到A的6行，compact分支回到6条保留行，不补回裁去的query。sampler使用对应输出布局的selected indices；不能继续按旧rank行号选最后一个token，也不能让各rank重复提交同一请求输出。（`deepseek.py:forward`；`model_runner.py:prepare_sampler_inputs`；`csrc/engine/prepare_sample.cpp`。）

回到主例A6，沿前例给定结果采出anchor2，cache6/提交7。下轮q=2验证 `[2,3]`、位置 `[6,7]` 时，driver准备完整输入并广播metadata；各CP rank的主Attention都接收这两行，不是rank0只算2、rank1只算3。`prepare_for_mirror_cp`和末尾hidden恢复都只在Prefill调用；Decode的 `use_cp=False`省掉上述KV投影all-gather，各rank使用自己已建立的完整cache。Decode Graph在前向前广播固定地址metadata值，eager也广播同一逻辑描述。（`model_runner.py:_prepare_input_driver/_prepare_input_follower`；`cuda_graph_runner.py:_run_model`；`input_metadata.py:broadcast`；`attn.py:forward`。）

driver准备采样控制并承担主采样/输出；followers仍执行源码安排的工作，所选sampler的 `get_logits`在driver分支之前，不能说followers完全不算LM head。followers的 `driver_inputs=None`路径不独立采样提交，仍参与DFlash。driver的接受数/golden经CP广播后，各rank为同一请求建立下一DFlash block；A接受1、golden0时，各rank draft位置均为 `[8,9,10]`。这不表示CP组切成两个独立请求，也不证明整个Decode可不经其他通信。（`sampler.py:forward`；`mtp/dflash.py:run_drafts`；`communication_op.py:cp_broadcast_multi_tensor`。）

DFlash的Prefill main-cache更新也需匹配行布局：本地目标层特征投影后聚合，用当前reverse还原，再按 `positions_cp/slot_mapping_store_swa` 写本地缓存。YoCo compact目标层全部位于同一侧的配置约束仍保留，不能把原full和新compact特征混接。（`mtp/dflash.py:update_main_cache`；`attn.py:DFlashAttention.update_main_cache`；`deepseek.py:_init_yoco`。）

## 7. 操作分工与验证边界

| 工作 | 所选实现 |
| --- | --- |
| per-seq pad长度、compact保留量/贡献pad标量、采样位置 | C++ engine/ATen CPU metadata准备 |
| mirror正反映射、ks/ke、compact贡献/boundary映射 | 本仓库CUDA TileLang核；Python reference不是生产执行 |
| hidden/positions/mHC/索引行gather | 本仓库TileLang bytewise row gather；分配/reshape/视图等用PyTorch |
| 投影、C2、norm/RoPE/cast/cache、index logits/top-k、主Attention | 既有DeepGEMM、TileLang/TileKernels、DeepSelect、FlashMLA路径 |
| Prefill CP all-gather/session/wait | Python CPManager→DeepEP BucketBuffer/native通信，必要时PyTorch暂存复制；输出alias会话缓冲 |
| 控制字典、Decode metadata与golden广播 | 共享内存对象消息及torch.distributed/NCCL张量广播；不是上述CP all-gather |
| valid mask、部分cumsum/scatter、容器/视图 | 普通PyTorch/Python，按源码所在阶段执行 |

[CPU教学脚本](../assets/deepinfer-context-parallel-layout/small-request-example.py)复用A的token和教学特征，核mirror归属/恢复、不同CP大小与多请求pad、C2聚合语义/因果ks-ke、三种索引坐标、chunk已有历史与半组、合法A12保留6的贡献/边界/mHC变换及非零pad、A6 Decode衔接。教学Attention对照只比较给定张量和相同可见域的整行/分行算术，不运行真实网络，不把截断路径与未截断模型宣称等价。

本轮为静态源码与NumPy CPU算例，未导入上游/PyTorch、执行GPU核/DeepEP/NCCL/流/Graph/真实多进程缓存或测模型质量/性能；小W/维度也不满足真实融合核所有形状要求。所选原生通信/同步已有续页；NCCL/驱动内部、CP拓扑/EP交错、candidate-block、视觉/Engram与全部SO/停止/抢占/并发fork组合仍未全核。CP层间布局主线已补，不把剩余设备验证与已解释机制混成同一个待办。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-21静态核读mirror与YoCo boundary wrapper/reference/所选CUDA核、input metadata、模型与Attention/压缩/index/DFlash的CP路径、CPManager/session、控制与采样广播及Prefill/Decode恢复入口。DeepEP随父pin为`93eb6eb238127e96c6d7a4a625a6dad158348509`，加读`buffers/bucket.py`的session暂存/原生all-gather调用接口；不将wrapper阅读写成完整通信内核或设备运行验证。
