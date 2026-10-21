---
title: DeepInfer Attention：从双表示输入到窗口、压缩历史与输出投影
type: implementation
tags:
  - inference
  - kv-cache
  - kernels
  - fp8
  - sparse-attention
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer Attention：从双表示输入到窗口、压缩历史与输出投影

DeepInfer 的 V4.1 Attention 将近期 token 保存在滑动窗口中，将另一份历史表示按 C1/C2 组织为压缩 KV；稀疏层再用较小的索引器挑选压缩条目。主 Attention 对窗口条目和选中条目共同计算权重，随后通过分组 Wv 和输出投影返回隐藏状态。索引器决定读哪些地址，主 Attention 决定这些内容如何影响输出。

本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，沿 NVIDIA、Decode、CP=1、启用 SWA/C2/本地 indexer 的 KV/index source 层解释，排除 YOCO 和跨层复用造成的跳步。实际层配置由 checkpoint 决定，本轮没有取得或运行权重。下文把数学语义与执行融合分开：数学步骤可以逐项计算，生产实现会把其中几项放进同一个专用内核。

输入由[mHC](../fundamentals/operators/mhc-residual-mixing.md)生成；Attention 输出由[Decoder 的下一次 mHC](deepseek-v41-model-implementation.md)接回残差主干。Attention 不在内部更新多路残差。

```mermaid
flowchart TD
    X[mHC 单路输入] -->|FP8 tuple| Q[Query / SWA 投影]
    X -->|BF16| C[Score / latent / 索引头权重投影]
    Q -->|主 query| A[主 Attention：共同归一化并计入 sink]
    Q --> S[SWA 窗口缓存]
    S --> A
    C --> P[C2 汇总与归一化]
    P -->|RoPE / 量化| K[主压缩 KV 缓存]
    K --> A
    P -->|RoPE 前分流| IK[Index-K 投影与缓存]
    Q -->|索引 query| I[索引打分与 top-k]
    C -->|索引头权重| I
    IK --> I
    I -->|压缩 KV 物理地址| A
    A --> O[反向 RoPE / 分组 Wv / 输出投影]
```

## 1. 两份输入各有消费者

令当前批次有 $M$ 行 token，隐藏宽度为 $D$。`V4Attention.forward` 接收 BF16 `hidden_states_bf16[M,D]`，以及 BF16 或 `(X_fp8, scale)` 形式的 `hidden_states`。开启 FP8 时，它们表达同一次 mHC 输出，但量化后的数值会有舍入误差，不能当作完全相同的浮点数组。

| 消费者 | 输入和产物 | 原因与执行方式 |
| --- | --- | --- |
| `current_hidden_proj` | BF16 输入，C2 score/latent 为 FP32；另拆出 BF16 index 权重 | C2 需要带状态的加权汇总；该投影以 BF16 权重调用 DeepGEMM，并请求 FP32 输出 |
| `q_a_kv_swa_proj` | FP8 tuple 或 BF16，产出 query 瓶颈和窗口 KV，通常为 BF16 | FP8 权重路径调用 DeepGEMM `fp8_fp4_gemm_nt`；已有 tuple 时复用量化结果 |
| 索引器和主 Attention | 使用后续投影、变换和缓存得到的 Q/KV | 不把 mHC 的 FP8 数组直接当作 Attention query 或 KV |

`ReplicatedLinear` 是 PyTorch Module，权重按 `[out,in]` 存放，数学上做 $XW^T$。运行时的矩阵乘法由 DeepGEMM 完成；BF16 权重调用 `bf16_gemm_nt`，低精度权重调用 `fp8_fp4_gemm_nt`，必要时先由 TileKernels 量化激活。`torch.empty` 负责输出分配，`.split()`、view 等负责视图。`.bfloat16()` 则是普通 PyTorch 数值转换，可能执行设备工作，不能归类为纯元数据操作。（`layers/linear.py:ReplicatedLinear`；`attn.py:_init_compressor_and_indexer/_project_current_hidden_inputs/forward`。本页 `attn.py`、`compress.py`、`index_attn.py` 均位于 `models/v4_modules/`，另有同名文件时写出目录。）

FP8 scale 的物理布局由 packed UE8M0、列主序和对齐要求决定，不能把它简化成任意可替换的连续浮点 scale 表。本文算例只计算逻辑数值，不模拟这些存储约束。

## 2. Query 分两次投影，窗口 KV 共用第一次 GEMM

令 query 瓶颈宽度为 $r_q$，主 Attention 有 $H$ 个头，每头宽度为 $d$；索引器有 $H_I$ 个头，每头宽度为 $d_I$。所选路径没有共享隐藏输入，因此加载时将 $W_{qA}$ 与 $W_{swa}$ 拼成一个投影：

$$
[q_A,k^{raw}_{swa}]=X[W_{qA};W_{swa}]^T,
\quad q_A\in\mathbb{R}^{M\times r_q},\ k^{raw}_{swa}\in\mathbb{R}^{M\times d}.
$$

随后归一化 $q_A$，再用第二次投影生成主 query 和索引 query：

$$
[q^{raw},q_I^{raw}]=\operatorname{RMSNorm}(q_A)[W_{qB};W_{IB}]^T.
$$

主 query reshape 成 `[M,H,d]`，按配置施加逐头 RMSNorm 和尾部位置维度的 RoPE；索引 query `[M,H_I,d_I]` 走索引器自己的 RoPE/FP4 cast，不能把主 query 的 Q-norm 套到它上面。两组 query 用途不同：前者计算输出，后者挑压缩历史。$r_q$ 改变投影结构，与按 token 压缩 KV 的 C2 不是同一操作。（`attn.py:_init_q_projections/_project_q_and_swa/_project_q_b`；`index_attn.py:_quantize_q`。）

归一化、量化与 RoPE 使用专用算子；拆分和 unflatten 是 PyTorch 视图操作。主 query 的 norm/RoPE 还可能延后：满足 GPU、头数 64/128 及稀疏等融合条件时，`_q_b_norm_rope` 直接返回未变换的 query，由 FlashMLA 融合入口完成。此时加载阶段还会置换 Q_B/Wv 权重以满足内核布局。不能把物理置换后的张量直接按常规 head 顺序解释。所读 FlashMLA 融合接口还限定 SM100/SM103、value 宽度 512、RoPE 宽度 64 及 per-32 量化，不是任意 NVIDIA 设备和任意小尺寸均可执行。（`attn.py:V4AttentionBase.__init__/_permute_q_b_proj_for_fused/_q_b_norm_rope`；父 pin FlashMLA 的 `flash_mla/fused_norm_rope_attn_rope_cast.py`。）

## 3. SWA 保存近期条目，不经过稀疏 top-k

SWA 是 sliding-window attention。`_prepare_swa_kv` 对当前 $k^{raw}_{swa}$ 做 RMSNorm、尾部 RoPE、E4M3/UE8M0 量化，再按 `slot_mapping_store_swa` 写入窗口缓存。Decode 中该函数返回 `None`：后续 FlashMLA 读取缓存，而非再接收一份 BF16 KV。

当前位置为从 0 起的 $p$，窗口宽度为 $W$ 时，有效窗口位置是 $\max(0,p-W+1),\ldots,p$，包括当前 token。metadata 将这些逻辑位置转换成环形缓存的物理索引。窗口分支保留的是近期 token 的投影表示，不是原始隐藏向量，也不等于无损 BF16 历史。（`attn.py:_prepare_swa_kv`；`layers/tilelang_ops/prepare_v4_decode_metadata.py` 的 reference 及对应 CUDA TileLang 实现。）

融合函数名为 `fused_norm_rope_hadamard_cast_store_kvcache`，此处传入 norm、RoPE、cast 和 cache 参数，没有传入 Hadamard 参数；不能只按函数名补出一次 Hadamard 变换。

## 4. C2 按通道汇总两个 token，并保留未完成组的状态

BF16 输入经合并的 `current_hidden_proj` 产生 score、latent 和索引头权重。C2 中前两项为 FP32 `[M,d]`，记位置 $t$、通道 $c$ 的结果为 $s_{t,c}$ 和 $l_{t,c}$。对于组 $B_j=\{2j,2j+1\}$，源码的数学语义为：

$$
\alpha_{t,c}=\frac{\exp(s_{t,c})}{\sum_{u\in B_j}\exp(s_{u,c})},
\qquad \bar{k}_{j,c}=\sum_{t\in B_j}\alpha_{t,c}l_{t,c}.
$$

softmax 沿组内 token 轴计算，每个通道可有不同权重；这不是简单平均，也不是主 Attention 的 softmax。压缩核先将 score/latent 写入 FP32 state，只有在组末才输出新的 BF16 压缩向量。未满组的行输出零，metadata 的 store slot 为 `-1`，不会成为新历史条目。C1 则直接使用投影，不做这次带状态的两 token 汇总。当前实现只接受 C1/C2，拒绝 compression overlap 和 APE。（`compress.py:Compressor.forward_pre_norm`；`layers/tilelang_ops/compress.py:compress_and_update_state_decode_ref`；生产核 `layers/tilelang_ops/cuda/compress.py:compress_and_update_state_decode_tl` 的 token 轴 max/exp/sum 与带权归约。）

压缩向量随后做 RMSNorm。这里分出两个消费者：

- 主 KV：施加压缩位置的 RoPE，量化并写入 `ca_cache`。
- 本地索引器：取得 **norm 后、RoPE 前、缓存量化前** 的 BF16 `pre_rope_kv`，再做独立 KProject 和 index-K norm/RoPE/FP4 cast，写入 `ica_cache`。它不是从主 KV 缓存反量化后再投影。

这次分流由 `KVCacheOutArgs(out_stage="norm")` 指定。主 KV 的格式来自 cache 配置，可为 FP8 或 FP4；固定实现的索引 Q/K 使用 E2M1 FP4 和 UE8M0 scale。主 KV、索引 KV 和压缩 FP32 state 是不同状态，不应合称一份“低比特缓存”。相关物理载荷见[推理执行中的缓存格式](deepinfer-inference-execution.md)。（`compress.py:forward_store_kv_cache`；`index_attn.py:MQA.__init__/store_index_kv`。）

组 $j$ 完成后使用的位置是组起点 $2j$，不是组末 $2j+1$。当前位置 $p$ 可读压缩条目数为 $\lfloor(p+1)/2\rfloor$。这两个 metadata 规则让未完成组和未来条目排除在索引器之外。（`prepare_v4_decode_metadata.py` 的 `positions_c/klen/slot_mapping_store_ca`。）

## 5. 索引器计算排序分数，再把逻辑序号换成缓存地址

每个 query 的索引头权重 $w_h$ 来自 `weights_proj(X_bf16)`，与 query/索引 K 的点积共同给出：

$$
S_j=\sum_{h=1}^{H_I}w_h\operatorname{ReLU}(q_{I,h}\cdot k_{I,j}).
$$

这是输入数据经相应低精度表示后所计算的打分语义。$w_h$ 没有在此做 softmax，不能当作概率，也不能假定总为正；此处也不额外插入主 Attention 的 $1/\sqrt d$。DeepGEMM 的 `fp8_fp4_paged_mqa_logits` 读取分页索引缓存和有效 `klen`，输出 BF16 `p_sum`；DeepSelect `topk` 返回压缩条目序号。另一条 candidate-block 路径可先限制候选范围，本页算例采用扫描全部有效压缩条目的基本路径。（`index_attn.py:_compute_decode_p_sum/_topk_decode`；父 pin DeepGEMM 的 `tests/test_attention.py:ref_paged_mqa_logits` 对照 ReLU、头权重及归约轴。）

`topk` 必须接收有效 end 长度，因为越界 `p_sum` 不保证清零；无效输出以 `-1` 标记。随后 `convert_kv_index` 将逻辑序号原地转成主 KV 的物理 slot。例：每个压缩缓存块可存 2 条，block table 为 `[7,3]`，逻辑序号 1 对应 `7×2+1=15`，而不是读物理 slot 1。索引打分使用的是 index-K，返回的地址最终用于读取对应的**主 KV**。（`index_attn.py:_topk_decode`。）

## 6. 主 Attention 对两类条目共同归一化

`_decode_attention` 将 SWA 缓存/索引作为 primary，将压缩缓存/top-k 作为 extra 交给 FlashMLA。两个集合不是各做一次独立 softmax 后相加；其 logits 共用一个归一化分母。窗口覆盖的 token 也可能参与某个压缩条目，本路径没有按原 token 身份自动去重，不能把两支理解成严格互斥的新旧历史分区。

在本路径中，每条读取的主 KV 同时提供 key 和 value，`head_dim_v=d`。忽略量化误差，用 $\mathcal J$ 表示窗口条目和选中压缩条目的合并序列，对主 query 头 $h$ 有：

$$
L_{h,j}=\frac{q_h\cdot k_j}{\sqrt d},\qquad
o_h=\sum_{j\in\mathcal J}\frac{\exp L_{h,j}}{\exp a_h+\sum_{u\in\mathcal J}\exp L_{h,u}}k_j.
$$

$a_h$ 是 FP32 attention sink logit，由模型参数直接转交内核。它只增加分母，可理解为一个 value 为零的额外槽，不能忽略后再将条目权重强制归一化到 1。固定 FlashMLA 的 `tests/ref.py:ref_sparse_attn_decode` 显式合并两组 KV，再应用 sink 衰减；reference 用于核对语义，不是生产的 PyTorch 执行路径。

非融合入口传入 `causal=False`，因为稀疏核消费已经筛好的索引。因果性仍由窗口范围、压缩条目有效长度及 top-k end 限制保证；这不表示模型可以读取未来 token。无效 `-1` 不贡献分母或输出。（`layers/attention_backend.py:decode_mla_mqa_sparse`；`attn.py:_decode_attention`。）

## 7. Context 先还原位置坐标，再经 Wv 和输出投影

FlashMLA 的逻辑 context 为 `[M,H,d]`。输出路径对尾部 RoPE 维度施加当前位置的 conjugate RoPE，即反向旋转；不是对整个隐藏向量施加任意逆变换。随后按 $G$ 个组将头拼接，每组宽度 $r=(H/G)d$，执行：

$$
z_{m,g,o}=\sum_{r'}context'_{m,g,r'}W^v_{g,o,r'},
\qquad y=\operatorname{flatten}(z)W_O^T.
$$

$z$ 的形状为 `[M,G,r_o]`，flatten 后为 `[M,Gr_o]`，最终得到 BF16 `[M,D]`。Wv 已将各头共享的 latent KV 结果转成输出表示，不必先在缓存中存每头独立 V。（`attn.py:_wv_and_o_proj`。）

非融合路径先显式做 conjugate RoPE，再由 TileKernels `per_token_cast` 将 context 量化，Wv 使用 DeepGEMM `fp8_einsum("bhr,hdr->bhd",...)`，而非 `torch.einsum`。满足条件时 Wv 直接输出 FP8 tuple，供 `out_proj` 复用；否则输出 BF16，后续按权重类型处理。融合 FlashMLA 路径将 query norm/RoPE、Attention、context 的反向 RoPE 和 FP8 cast 接在一起，直接交付 tuple；不是少算了这些数学步骤。可选 clamp 是 PyTorch 操作。（`attn.py:_fused_norm_rope_cast_kwargs/_init_wv_o_proj/_wv_and_o_proj`；`attention_backend.py` 及父 pin FlashMLA 的融合接口。）

## 8. 一个从输入算到输出的小张量

以下为整理者构造的 CPU FP64 教学计算，完整参数和断言见[配套脚本](../assets/deepinfer-attention-execution/small-tensor-example.py)。设 $M=1,D=4,r_q=2,H=2,d=2,H_I=2,d_I=2,G=1,r_o=2$，$p=5$、窗口 2、C2、top-k=1。norm 权重均为 1、eps=0；两维均为 RoPE 维度，教学频率取 $\theta(p)=p\pi/10$。真实频率来自模型配置，真实内核还有宽度、头数、对齐和低精度格式要求；此尺寸不用于调用上游内核，不模拟 BF16/FP8/FP4 舍入。

**Query 与窗口。** 给定 mHC 逻辑输入 `X=[[1,0,1,0]]`，第一次合并投影取单位矩阵，拆得 `q_A=[1,0]` 和 `swa_raw=[1,0]`。归一化后 `q_A=[√2,0]`，第二次投影产生主 query 两头 `[[√2,0],[0,√2]]` 和 index-query 两头 `[[-1,0],[0,1]]`。主 query 再归一化后不变，当前位置旋转 90°，得到：

```text
主 Q      = [[0, 1.414214], [-1.414214, 0]]
索引 Q    = [[0, -1], [-1, 0]]
```

给定位置 4 的旧窗口投影 `[0,1]`，与当前 `[1,0]` 分别 norm/RoPE 后，窗口 KV 为 `[[-1.344997,0.437016],[0,1.414214]]`。二者都参与主 Attention，indexer 不删除窗口条目。

**完成 C2。** 位置 4 的 state 保存 `score=[0,0], latent=[0,2]`；当前 BF16 输入的投影给出 `score=[ln3,-ln3], latent=[4/3,-2]`。两个通道分别得到 token 权重 `[1/4,3/4]` 和 `[3/4,1/4]`，所以新压缩 latent 为 `[1,1]`，norm 后仍为 `[1,1]`。普通平均会得到 `[2/3,0]`，与该结果不同。

给定旧压缩条目 norm 后为 `[√2,0]`、`[0,√2]`，加上新条目 `[1,1]`，按组起点位置 0、2、4 做 RoPE，主压缩 KV 为：

```text
逻辑 0，来自 token 0、1： [ 1.414214, 0       ]
逻辑 1，来自 token 2、3： [-0.831254, 1.144123]
逻辑 2，来自 token 4、5： [-0.642040, 1.260074]
```

**索引选历史。** 算例取 index-K 投影为单位矩阵、norm 权重为 1，因此忽略量化时索引 K 恰好等于这些主 KV；真实参数和格式下无需相同。索引头权重取 `[1,0.5]`，计算 `sum_h(w_h*ReLU(q_Ih·k_Ij))` 得到 `[0,0.415627,0.321020]`，选择逻辑条目 1。若 block table 如第 5 节，则转换成主缓存物理 slot 15。选中的向量是 `[-0.831254,1.144123]`，不是 indexer 的分数 0.415627。

**计算内容权重。** 按“窗口 4、窗口 5、压缩 1”的顺序，两头主 logits 为：

```text
head 0：[0.437016, 1.414214, 1.144123]
head 1：[1.344997, 0,        0.831254]
```

每头 sink logit 取 0，额外贡献分母 `exp(0)=1`。将 sink 放在最后，四项权重为：

```text
head 0：[0.157951, 0.419676, 0.320343, 0.102030]
head 1：[0.471847, 0.122935, 0.282283, 0.122935]
```

前三项乘对应 KV，sink 乘零，context 得到 `[[-0.478730,1.029050],[-0.869281,0.703028]]`。当前位置反向旋转 90°后为 `[[1.029050,0.478730],[0.703028,0.869281]]`。

**投影回隐藏宽度。** 将两头拼成四维，取 `Wv=[[1,0,0,1],[0,1,1,0]]`，得到 `[1.898331,1.181758]`；再取 `Wo=[[1,0],[0,1],[1,1],[1,-1]]`，输出为 `[[1.898331,1.181758,3.080089,0.716574]]`，形状恢复 `[1,4]`。该结果是教学权重下的 Attention 输出；下一次 mHC 才把它按保存的 post 系数接回残差。

脚本已核对逐通道 C2、组末有效范围、逻辑到物理地址、含 sink 的共同归一化及 RoPE 逆变换。这些检查验证教学算术和维度关系，不验证真实模型、GPU 内核、低精度误差或性能。

## 9. PyTorch 与专用算子的边界，以及 Prefill 差异

| 操作 | 此版本的执行者 |
| --- | --- |
| Module/Parameter、分配、split/view/unflatten、字典与状态组织 | PyTorch/Python；部分布局整理会复制 |
| `.bfloat16()`、可选 clamp、必要 copy | 普通 PyTorch 数值操作，可在 GPU 上执行 |
| Q_A/SWA、Q_B/index-Q、压缩输入/index 权重、KProject、输出 GEMM | DeepGEMM，外层为 `ReplicatedLinear` |
| RMSNorm、norm/RoPE/cast/store、C2 state 更新/压缩、缓存索引转换 | DeepInfer 的 TileLang 算子及相应专用调用 |
| context 的独立 FP8 cast | TileKernels |
| index logits | DeepGEMM MQA logits |
| 选择压缩条目 | DeepSelect top-k |
| 主 Attention 及其可选 norm/RoPE/cast 融合 | FlashMLA |
| 分组 Wv | DeepGEMM FP8 einsum |

因此“用 PyTorch 实现模型”说明模块、参数、张量及运行时的组织方式；主要数值工作在这里大量进入专用库，也保留普通 PyTorch 操作。专用调用不等于每个算子都由本仓库从零编写，本页也未完整核读所有库的设备实现。

Prefill 的数学对象相同，但缓存读写时序不同：当前 SWA 先量化往返为 BF16 临时结果，工作张量由“旧 SWA、当前 SWA、压缩历史”组成；`kv_index_cat` 合并窗口与压缩索引，FlashMLA prefill 读取它。旧窗口缓存必须先装入工作张量，再写入本轮 SWA，避免环形 slot 覆盖尚未读出的历史。Decode 则直接写当前窗口，再按物理索引读有效缓存。YOCO、跨层共享和 candidate-block 路径会改变谁生成/复用 KV 与索引，本页基本路径不能代替这些分支核验。（`attn.py:_prepare_swa_kv/_prefill_attention/forward`。）

上述基础路径之外，[YoCo 与跨层 KV 生命周期](deepinfer-yoco-kv-lifecycle.md)解释 consumer 公共特征、各层独立 SWA、主/index缓存别名与 top-k 分段；沿同一 A 核对 q=2/q=4 的有效范围、C2 尾部覆盖，以及 EOS/重算抢占后资源归还。该页使用给定合法拓扑，不将其当作真实 checkpoint 配置。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。复用已保存的父仓库及所锁子模块；本轮补读 Attention/压缩/index/metadata 的所列主线，以及父 pin DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 MQA reference、FlashMLA `2e5429fc5653bab6e081f09477126f731882a6a9` 的 sparse reference/融合接口。静态阅读与 CPU 教学算术分别说明，没有导入上游或运行设备/模型测试。
