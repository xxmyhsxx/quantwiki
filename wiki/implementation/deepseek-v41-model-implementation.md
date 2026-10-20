---
title: DeepSeek-V4.1 模型实现：PyTorch 模块、权重与专用算子
type: implementation
tags:
  - inference
  - moe
  - kv-cache
  - kernels
  - fp8
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-20
---

# DeepSeek-V4.1 模型实现：PyTorch 模块、权重与专用算子

DeepInfer 使用 PyTorch 实现模型。模型、decoder 层、attention 和 MoE 都沿 `torch.nn.Module` 组织，权重是 `nn.Parameter`，中间值是 `torch.Tensor`。DeepInfer 自己编写这些模块的前向流程，在矩阵乘法、attention、量化、缓存写入和通信等位置调用专用算子；张量分配、视图、复制及部分逐元素操作仍使用普通 PyTorch。

本页先解释模型由什么构成、怎样装入权重和完成一次前向，再解释模块如何调用设备算子。依据 DeepInfer commit `8b16149741a4935e1dec8cea27853f273b374c5b`，只讨论该版本支持的 DeepSeek-V4.1-Flash 实现。模型维度、层数和各层 attention 配置来自 checkpoint 的 `config.json`；本轮未取得或运行模型权重，不据类名猜测具体参数规模。请求调度、跨轮状态和生成循环由[DeepInfer 推理执行](deepinfer-inference-execution.md)承接。

## 1. 模型结构先于执行优化

语言主干沿 token embedding、多层 decoder、输出归一化及词表输出头工作。输入 token 先成为向量，每层通过 attention 读取上下文，再经 MoE 变换，最后得到用于预测下一个 token 的隐藏状态。这个固定实现还包含 mHC 残差混合，并按配置启用压缩历史、稀疏索引、跨层共享、Engram 和 DFlash 草稿分支。

```mermaid
flowchart TD
    T[token ID] --> E[token embedding]
    I[图像输入：可选] --> V[视觉编码与投影]
    V --> E
    E --> H[残差主干]
    H --> A[mHC 混合与归一化 → Attention]
    A --> M[mHC 混合与归一化 → MoE]
    M --> N{还有下一层}
    N -->|有| A
    N -->|无| O[残差收尾与输出归一化]
    O --> L[词表投影与采样]
    A -.所选层的特征.-> D[DFlash 草稿分支：启用时]
```

这是职责示意图，省略了缓存读写、跨层共享和通信边。源码中 `DeepseekModel` 保存 `nn.ModuleList` 的 decoder 层，并显式逐层调用；`DeepseekForCausalLM` 再持有主干、`lm_head`、`sampler` 和可选 `MTP_module`。（`models/deepseek.py:DeepseekModel.__init__/forward`、`DeepseekForCausalLM.__init__/sample`。）

实际注册的架构名是 `DeepseekV41ForCausalLM`，注册表将其映射到 `DeepseekVLForCausalLM`。后者继承语言生成模型：Prefill 有图像时，先计算视觉特征并替换相应 embedding 位置，再进入语言主干；纯文本仍可沿这套类结构执行。因此不能只看 `deepseek.py` 就认定实际入口没有视觉模块。（`models/__init__.py:ModelRegistry`；`models/deepseek_vl.py:get_input_embeddings/forward`。）

## 2. 参数容器怎样变成可执行模型

加载 checkpoint 包含结构构建、参数填充和执行适配三个环节。当前入口没有调用 Transformers 的通用 `AutoModelForCausalLM.from_pretrained` 来取得完整前向实现，而是读取 HF 配置和 safetensors，并使用自己的构建器。

1. **从配置选择实现。** `load_model_config` 读取同目录 `config.json`，`ModelRegistry` 选择模型类。层数、隐藏宽度、attention 层配置、专家数、共享关系和草稿配置决定要建立哪些模块。
2. **构造语言参数骨架。** `build_model_on_meta` 在 PyTorch `meta` 设备上调用 `V41Builder`，建立 embedding、`MoeDecoderBlockHC`、输出头和可选预测头。meta 张量先描述 shape/dtype，避免语言权重未加载时就分配全部真实存储。视觉构建器另有设备分配，不能说整个模型都只在 meta 上构造。
3. **分配并装入真实参数。** `materialize_hf_parameter` 创建目标存储，保留低精度 scale 和布局元数据；加载器检查 checkpoint 对参数的覆盖和 shape，再填充 safetensors。FP4 专家目标可直接分配打包后的整型存储；一个 `int8` 存储元素可容纳两个 FP4 值，不能按张量存储 dtype 判定其逻辑量化位宽。
4. **建立运行时模块。** `DeepseekForCausalLM.from_model_cfg` 将已加载容器接到 `DeepseekModel`、`DeepseekDecoderLayer`、运行时 attention/MoE、输出头和采样器，准备共享拓扑、EPLB 及通信缓冲。`get_model` 最后执行 `eval().requires_grad_(False)`，worker 前向使用 `torch.inference_mode()`。

（`model_config_loader.py`；`model_loader.py:_get_model_architecture/build_model_on_meta/load_hf_checkpoint/get_model`；`models/v4_modules/builder.py:V41Builder.build_model`；`containers.py:HFModelParameters/materialize_hf_parameter`；`models/deepseek.py:load_model`。）

构建器里的 `nn.Sequential` 在这里承担参数树的组织职责；实际主干推理由运行时 `DeepseekModel.forward` 的显式循环执行。参数容器的命名便于加载权重，运行时模块则负责选择内核、准备状态和执行计算。这也解释了为什么同一实现里会同时出现“模型容器”和另一套 decoder 类。

## 3. 一个 Decoder 层怎样计算

本节沿 `models/decoder_layer.py:DeepseekDecoderLayer.forward` 的 97–175 行解释张量怎样流动。先选 NVIDIA Decode、CP=1、无 Engram 干预和 DFlash 特征提取、不经过 YoCo compaction 的路径；attention 以有 SWA、压缩历史和本地稀疏 indexer 的 source 层说明。FP8 attention/MoE 按配置开启，具体融合条件分别保留。这里选的是便于贯通的源码分支，不表示已经取得 checkpoint 并确认其每一层都采用这些配置。

### 3.1 入口有一条子层输出流和一条残差主干流

用 $M$ 表示本轮当前 rank 的 query token 行数、$D$ 表示隐藏宽度、$m$ 表示 mHC 的残差路数。每个 token 内有 $m$ 路残差，不是有 $m$ 份请求或专家。普通 Decode 每请求通常贡献一行；推测验证可贡献多行，padding 行也可能进入设备批次。

| 传入对象 | 形状或内容 | 它在这一层的作用 |
| --- | --- | --- |
| `hidden_states` | 通常为 BF16 `[M,D]` | 首层时是 embedding 输出；后续层通常是上一层 MoE 的输出，尚未写回多路主干 |
| `residual` | 首层为 `None`；一般为 `HCLazyPostData` | 保存上一子层的主干和待应用的 post-mix 系数；不是另一个 `[M,D]` 张量 |
| `kv_cache` | 本层的 `KVCache`，含 `swa_cache/ca_cache/ica_cache` 及必要状态 | 提供本层近期、压缩和索引历史的设备存储，跨生成轮次更新 |
| `input_metadata` | positions、query/历史长度、cache slot、索引及 placeholder 标记等 | 说明本轮 token 对应什么位置、读哪里、写哪里 |
| `cross_layer_runtime` | 可跨层保留的 shared hidden、pre-RoPE KV、top-k 等 | 在配置允许时复用 source 层的结果，不能与跨生成轮次的 KV cache 混淆 |

`HCLazyPostData` 内部为适应算子接口多带一维 batch=1：主干 `[1,M,m,D]`，post 系数 `[1,M,m,1]`，残差混合矩阵 `[1,M,m,m]`；shifted mHC 还保存一组 `[1,M,m,1]` 的 pre 系数。下面的数学说明省略最前面的 1。（`v4_modules/hc_lazy.py:HCLazyPostData`。）

第 107 行的 `Movable.move()` 只是取出 Python 包装器持有的对象并清空引用，模拟所有权转移；它不会把 GPU 张量搬到 CPU，也不是 `.to(device)`。随后 `Movable(hidden_states)` 的重新包装同样不做数值计算。（`model_executor/utils.py:Movable`。）

### 3.2 第一次 mHC：先接回上一层输出，再生成 Attention 输入

第 143 行调用：

```python
hidden_states, hidden_states_bf16, residual = self.attn_norm_forward(
    hidden_states, residual, hc_post_intervention
)
```

先按 `hc_shifted=False` 的值语义解释。设待合并的上一子层输出是 $U_t\in\mathbb R^D$，其保存的主干是 $R_{t,i}\in\mathbb R^D$，post 权重是 $b_{t,j}$，残差混合矩阵是 $C_{t,i,j}$。边界处先更新主干：

$$R'_{t,j}=b_{t,j}U_t+\sum_{i=1}^{m}C_{t,i,j}R_{t,i}.$$

$C$ 的第一个残差轴是输入路，第二个是输出路；不能把它当作普通 residual 的一次逐元素相加。再从更新后的 $R'$ 计算本子层的混合系数，并抽取一个输入向量：

$$Z_t=\sum_{j=1}^{m}a_{t,j}R'_{t,j},\qquad X^A_t=\operatorname{RMSNorm}(Z_t).$$

混合系数是随当前 token 状态变化的：`fn` 将展平的 `[M,mD]` 映射到 `[M,m²+2m]`，配合主干 RMS 统计、学习到的 scale/base，生成 pre、post 和残差混合参数。pre/post 经 sigmoid 等变换，残差混合部分经有限次 Sinkhorn 行列归一化；本轮只按源码说明这一计算过程，不把有限次归一化表述为精确满足全部矩阵约束。新 post 系数和混合矩阵保存起来，等 Attention 返回后使用。

上述等式按父仓库指定的 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 `tests/test_mega_mhc.py:mhc_reference` 展开。reference 以 `torch.einsum('tij,tih->tjh', ...)` 表达残差回写，用来核对轴的含义；生产路径不因此变成 PyTorch einsum。reference 还显式将若干中间值转回 BF16，等式省略了这些舍入，不能据此声称任意实现逐位等价。

生产调用根据条件选择：

| 分支 | 实际调用 | 哪些只是 PyTorch 工作 |
| --- | --- | --- |
| 首层还没有 lazy post 数据 | `expand_to_mhc` 建立多路主干，再 `_hc_pre` | `.new_empty()`、view/unsqueeze 等分配和视图操作；expand 的数值写入是 TileKernels 内核 |
| 分段 mHC | `hc_post → mhc_pre_big_fuse → RMSNorm` | 包装层分配输出、reshape、保存 Python 数据对象；主干混合、系数生成和 norm 分别进入专用算子 |
| Mega mHC | `deep_gemm.mega_mhc(...)` 融合上一 post、本次 pre、RMSNorm 及可选 FP8 输出 | 分配输出缓冲、构造和清理 `HCLazyPostData` |

`mhc_pre_big_fuse` 本身也不是一个普通 PyTorch 表达式：先由 DeepGEMM `tf32_hc_prenorm_gemm` 生成投影和平方和的分片，再由 TileKernels epilogue 归约、生成混合系数、应用 pre-mix。`RMSNorm.forward` 最终调用本仓库 `tilelang_ops.norm`。Mega 路径还要求 NVIDIA、`m=4`、fn 宽度满足对齐，并已有二维子层输出和完整 lazy post 数据；Engram 干预不能插入该融合核，因此会走分段路径。（`hc.py:_hc_fused_post_pre/_mega_mhc/_hc_pre`；`mhc_modeling.py:mhc_pre_big_fuse`；`mhc_ops.py`；`layers/layernorm.py`。）

若 `hc_shifted=True`，post 回写仍按保存的系数完成，但本次输入使用**上一子层生成的 pre 系数**；本次新算的 pre 系数留给下一子层。首层用 one-hot pre 初始化。因此上式中的 $a$ 不能在 shifted 路径解释成“本次现算现用”。这是配置分支，不把非 shifted 讲解当作实际 checkpoint 的默认值。

返回的两个输入表示各有消费者：`hidden_states_bf16` 是 BF16 `[M,D]`；`hidden_states` 在开启 FP8 时为 `(X_fp8, scale)`，数值张量逻辑上仍是 `[M,D]`。gate 和部分 KV 投影使用 BF16，低精度 GEMM 使用 FP8 tuple；开启 FP8 时，两者不是同一块存储的两种任意视图。scale 的物理 shape 取决于 packed UE8M0、列主序或 Mega MoE 布局，不能一律写成一个连续 `[M,D/32]` 浮点矩阵。

### 3.3 Attention：投影、更新历史、读历史、投影回隐藏宽度

第 155–161 行把上述两种输入、cache 和 metadata 交给 `V4Attention.forward`。主干及混合系数仍保存在新的 lazy 数据中，Attention 此时只处理单路输入。令 $r_q$ 为 query 瓶颈宽度、$H$ 为 attention 头数、$d$ 为每头宽度。

| 顺序 | 当前路径的张量与操作 | 执行者 |
| --- | --- | --- |
| 准备压缩 KV 和索引权重 | `current_hidden_proj(X_bf16)` 后按投影布局 `.split()`；C2 路径可输出 FP32 score/latent，不能把所有中间值都标为 FP8 | 投影进入 DeepGEMM；拆分、字典整理及 `.bfloat16()` 是 PyTorch 操作 |
| 生成 query 瓶颈和 SWA KV | `q_a_kv_swa_proj(X)` 产生 `[M,r_q+d]`，拆为 `q_a[M,r_q]` 与 `kv_swa[M,d]` | `ReplicatedLinear` 进入 DeepGEMM；`.split()` 是 PyTorch 视图操作 |
| 更新近期窗口 | 对 `kv_swa` 做 norm/RoPE/FP8 cast，按 `slot_mapping_store_swa` 写入窗口缓存 | 本仓库融合 TileLang 算子；Decode 不返回一份新的 BF16 KV 给后续使用 |
| 展开 query | `q_b_proj(q_a_norm(q_a))`，本地 indexer 存在时再拆出 index-query；主 query unflatten 为 `[M,H,d]` | norm 和投影进入专用内核；split/unflatten 由 PyTorch 组织视图 |
| 更新压缩历史与索引 | `Compressor` 更新主 KV 与必要状态，`MQA` 更新/读取 index-K 并选历史位置 | 压缩、融合写缓存、索引打分和 DeepSelect top-k 等专用调用 |
| 读取历史 | `_decode_attention` 将 SWA、压缩缓存及各自索引交给 `decode_mla_mqa_sparse` | `attention_backend.py` 包装后调用 FlashMLA |
| 投影回主干宽度 | `_wv_and_o_proj(context)`，最终返回 BF16 `[M,D]` | DeepGEMM grouped einsum 与输出投影；另有 PyTorch 分配、flatten 和可选 clamp |

这些是数据依赖顺序；实际 `V4Attention.forward` 将部分准备工作交错安排，不意味着每一行一定对应单独一次 kernel 发射。（`attn.py:_project_current_hidden_inputs/_project_q_and_swa/_prepare_swa_kv/_project_q_b/_compute_kv_ca_index/forward`。）

query 的 norm/RoPE 有一个重要融合条件：`_q_b_norm_rope` 在 `use_fused_norm_rope_attn_rope_cast=True` 时直接返回尚未执行这些变换的 query；随后 FlashMLA 的融合入口接收 norm、位置和 sin/cos 参数，完成 query 处理、attention 及输出相关变换/量化。否则才先由本仓库融合变换内核处理 query，再调用非该融合入口。不能根据 `_project_q_b` 已返回，就断言 query 已完成 RoPE。非融合输出路径还会对 context 的位置分支施加 conjugate RoPE。（`attn.py:_q_b_norm_rope/_fused_norm_rope_cast_kwargs/_wv_and_o_proj`；`attention_backend.py:decode_mla_mqa_sparse`。）

FlashMLA 的 context 逻辑上是 `[M,H,d]`；融合接口也可直接交付 FP8 数值及 scale。`_wv_and_o_proj` 按 $G$ 个组组织 context，每组输入宽度为 $(H/G)d$，调用 `deep_gemm.fp8_einsum('bhr,hdr->bhd', ...)` 得到 `[M,G,r_o]`，其中 $r_o$ 是 `o_lora_rank`；flatten 成 `[M,Gr_o]` 后再经 `out_proj` 得到 `[M,D]`。这里虽然函数名含 einsum，真正调用的是 DeepGEMM，而非 `torch.einsum`。context 若尚为 BF16，会先由 TileKernels 做分组量化。

KV 的几种压缩仍需区分：query 低秩投影改变投影结构；C1/C2 改变历史记录的组织；FP8/FP4 改变每条记录的表示。当前 `Compressor` 只接受 ratio=1/2，C2 将 score 与 latent 交给带状态的压缩内核，并非任意两向量求平均。主 KV、index-K 及 top-k 又有独立跨层共享映射；consumer 会跳过对应 source 工作或复用其结果。本节选择 source 层来贯通这些计算，不代表每层都重新计算所有历史。（`compress.py:Compressor`；`cross_layer.py:SharedLayerTopology`。）

Prefill 则可先准备包含历史 SWA、当前 SWA 和压缩历史的工作张量，再进入 `_prefill_attention`，不能把本节的 Decode 直接读缓存路径照搬过去。（`attn.py:forward/_prepare_prefill_kv`。）基础注意力和潜变量缓存的含义见[MLA 对象](../fundamentals/model/multi-head-latent-attention.md)，其 V2 来源与本页 V4.1 实现分别保留条件。

### 3.4 第二次 mHC：接回 Attention 输出，生成 MoE 输入

第 162 行调用 `ffn_norm_forward(hidden_states, residual)`。此时 `hidden_states` 已是 Attention 的输出 $A[M,D]$，`residual` 则保存本次 attention pre 产生的主干 $R'$ 及 post/残差混合系数。

这次边界先计算 $R''_j=b^A_j A+\sum_i C^A_{i,j}R'_i$，再按 FFN 对应的 mHC 参数生成 MoE 输入及下一份 lazy 数据。得到的是 `X_moe_bf16[M,D]` 和可选 `(X_moe_fp8, scale)`，不是将 Attention 输出直接送进专家。下一份 lazy 数据中的 post 系数对应即将执行的 **MoE**。

MoE 还会反过来约束这一步的输出位置：`ffn_norm_forward` 先问 `self.mlp.fused_norm_cast_kwargs(M)`。启用 FP8 Mega MoE 且已分配 `sym_buffer` 时，参数把输出地址指定为 `sym_buffer.x[:M]`、`x_sf[:M]` 等；norm 或 Mega mHC 直接将量化结果写到后续消费者的缓冲区。BF16 表示另供 gate 使用。这里省掉的是一次中间量化结果的额外搬运，不能说这一步没有输出。（`hc.py:ffn_norm_forward/_mega_mhc`；`mlp.py:fused_norm_cast_kwargs/mega_moe_forward`。）

### 3.5 MoE：BF16 路由，低精度专家计算，再还原 token 行

第 169–173 行 `self.mlp(hidden_states, hidden_states_bf16, input_metadata)` 再次传入两种表示。gate 读取 BF16 `[M,D]`，输出选中专家 ID 与权重 `[M,K]`，$K$ 为每 token 的 routed top-k；expert GEMM 可消费 FP8 tuple 和 FP4/FP8 权重。当前路由配置断言为 `sqrtsoftplus`、`noaux_tc` 且归一化选中权重，不能套用其他模型的 softmax/sigmoid 路由公式。

NVIDIA 的 `use_mega_gate` 路径直接调用 `deep_gemm.bf16_mega_gate`，融合 gate 投影与路由；否则才 `self.gate(X_bf16)` 后交给 TileKernels 的 `moe_topk_gate`。EPLB 的逻辑到物理映射也作为路由参数传入。`TopKGate` 参数容器里出现 `nn.Linear` 类结构，并不表示运行时就在这里调用 PyTorch 标准 Linear。（`mlp.py:gate_forward`；`v4_modules/moe.py:TopKGate`。）

**显式分段路径**为 `gate → dispatch → routed_experts_forward → combine`：

- DeepEP `EPBuffer.dispatch` 按专家位置分发输入，返回展开行、相应 gate 权重以及返程 handle。令接收侧展开并对齐后的容量为 $N$，它不是请求数，也不必等于本 rank 的 $M\times K$。
- 第一 grouped GEMM 将 `[N,D]` 变为 BF16 `[N,2F]`，$F$ 是 routed expert 中间宽度。分组前缀确定每段行使用哪个本地专家参数。
- `swiglu_forward_and_per_token_cast` 将两半投影做 gated activation，产生 `[N,F]` 及可选 FP8 scale；调用还传入 clamp 值和 dispatched top-k 权重。本轮确认其参数传递，未将外部 TileKernels 中未读取的精确加权/舍入顺序补猜成公式。
- 第二 grouped GEMM 将专家中间结果变成 BF16 `[N,D]`。DeepEP combine 按 handle 回到原 token 行，合成 shared 分支，最终交付本 rank 的 `[M,D]`。

两次矩阵乘法分别调用 `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` 或 BF16 分组入口；`torch.empty` 只负责给输出分配存储。事件 handle 的 `current_stream_wait` 是等待通信结果对当前计算流可用，不应直接改写成 CPU 同步等待或 `.cpu()`。（`mlp.py:_grouped_gemm/routed_experts_forward/dispatch/combine/forward`。）

**Mega MoE 路径**在允许的 EP 互联域及乘法类型等条件满足时执行：gate 将 `[M,K]` 结果写入对称缓冲，代码核对 FP8 输入/scale 的指针确实是预定的 `sym_buffer`，再调用 `deep_gemm.fp8_fp4_mega_moe` 或 `bf16_mega_moe` 直接写出 `[M,D]`。shared 专家可融合或另算后累加。因此不能把显式 dispatch/GEMM/combine 当作当前 NVIDIA 层唯一执行路线，也不能由融合调用推定其内部等于逐个执行 Python 分段代码。（`mlp.py:__init__/mega_moe_forward`；完整设备体未在本节核验。）

### 3.6 层末返回什么，下一层接着做什么

第 175 行返回 `(hidden_states, residual)`：前者是 MoE 输出 $F[M,D]$，后者仍是保存 $R''$ 和 MoE post 系数的 lazy 数据。**层末没有再把 MoE 输出单独加回完整主干**；下一层的 `attn_norm_forward` 才进行相应 post，或者模型最后做收尾。

```mermaid
flowchart LR
    P[上一层子层输出与 lazy 数据] --> BA[Attention 前 mHC 边界]
    BA --> XA[单路归一化输入]
    XA --> A[Attention 与缓存更新]
    A --> BF[MoE 前 mHC 边界]
    BA -.保存主干与 Attention post 系数.-> BF
    BF --> XF[MoE 输入：BF16 与可选 FP8]
    XF --> F[MoE 输出]
    BF -.保存主干与 MoE post 系数.-> N[下一层 mHC 边界或最终收尾]
    F --> N
```

这里有三种不同状态：残差主干随网络深度推进，KV cache 随生成轮次更新，`Movable` 只管理 Python 引用。它们的更新时机和作用不同。

### 3.7 怎样判断一行代码最终由谁执行

| 源码形式 | 本节例子 | 判断 |
| --- | --- | --- |
| Python 对象和控制流 | `Movable.move`、`HCLazyPostData`、条件分支、函数传参 | 不执行张量数值内核 |
| PyTorch 分配或视图 | `torch.empty`、`.split/.view/.unflatten/.unsqueeze/.flatten` | 分配存储或组织视图；具体 stride 不满足要求时的额外复制须另核 |
| 普通 PyTorch 数值/复制 | `.copy_/.clone/.bfloat16`、可选 `.clamp_` | 会按语义复制或计算，可能发射 PyTorch 自己的设备内核；不是“免费操作” |
| PyTorch 模块包装 | `self.attn_layernorm(...)`、`self.q_b_proj(...)`、`self.mlp(...)` | 必须继续读 forward，不能只凭 `nn.Module` 判断 backend |
| 专用计算或通信 | Mega mHC、TileKernels mHC/RMSNorm、DeepGEMM、FlashMLA、DeepEP | 大部分核心数值与跨设备数据工作在这些调用里完成；PyTorch 张量作为接口 |

本节没有把所有可选路径合并成一条固定执行序列。Engram 可在 post 后、pre 前干预残差，因此阻止相应 Mega mHC 融合；YoCo compaction 可改变 consumer query 行集合，共享 KV/index 可让 consumer 跳过 source 工作；Prefill、CP 与 DFlash 也各有不同准备步骤。上述分支继续保留在模型整体解释中，不由本条 Decode 阅读路径推定已完整核读。

Engram 干预也有具体数据来源：主干根据 token n-gram 哈希提前发起 `EngramRuntime.fetch`，本层 hook 消费检索 embedding，经投影和 gate 加入残差主干。它是附加模型分支，不是 attention 的 KV cache。（`deepseek.py:DeepseekModel.forward`；`v4_modules/engram.py:Engram.forward/EngramRuntime.fetch`。）

## 4. 从模块调用继续进入设备算子

线性投影和缓存写入展示了两种实现方式：前者把主要计算交给独立矩阵乘法库，后者把多项相邻操作融合到一个本仓库设备内核。两者都以 PyTorch 张量作为接口。

### 例一：一个线性模块最终调用谁

`ReplicatedLinear` 是 `torch.nn.Module`，保存 weight、可选 bias 和低精度 scale。它的 `forward` 选择 BF16 或低精度分支，而不是直接调用 `torch.nn.functional.linear` 完成全部计算。

低精度分支接收 BF16 张量或已有 `(quantized_data, scale)`。若输入尚未量化，先调用 `tile_kernels.quant.per_token_cast`；再准备 BF16 输出张量和对齐后的 stride，把输入、权重及两者尺度交给 `deep_gemm.fp8_fp4_gemm_nt`。BF16 分支则调用 DeepGEMM 的 BF16 GEMM。数学上仍在做线性投影，数据格式、分块缩放和具体执行内核由这些接口承接。（`layers/linear.py:ReplicatedLinear.apply_weight_fp8/apply_weight_bf16/forward`。）

这回答了“用了 PyTorch，算子是否还要自己实现”：模块可以沿用 PyTorch 的参数和张量体系，同时调用为特定 dtype、layout 和设备优化的矩阵乘法。这里已沿调用端核对，未将旧 DeepGEMM 版本中的 GEMM 设备细节当作本版本已核结果。

### 例二：归一化到缓存写入怎样合成一个内核

`Compressor.forward_store_kv_cache` 调用 `fused_norm_rope_hadamard_cast_store_kvcache`。函数名列出可融合的功能，具体功能由参数启用；当前调用传入 norm、RoPE、量化和缓存输出参数，不能因函数名含 Hadamard 就认定本次一定执行 Hadamard。

包装层仍接收 PyTorch 张量，检查 shape/stride、准备输出及缓存视图，再调用专门化的 TileLang kernel。NVIDIA 设备体在 `tilelang_ops/cuda/fused_transform.py`，以 `@tilelang.jit` 定义，显式描述线程工作与数据读写：

1. 线程分工读入 token/head 行的一段通道，数值暂存在局部存储。
2. 开启 RMSNorm 时，以 FP32 累加平方和，使用 warp shuffle；一行跨多个 warp 时还用共享内存归约，再求归一化系数。
3. 根据位置读取 sin/cos，执行启用的 RoPE；变换后继续在内核中计算每组量化尺度并转换为目标 FP8/FP4 表示。
4. 读取 `slot_mapping`，将目标槽拆成块号和块内偏移，把数值与尺度直接写入分页缓存；无效槽不写。

（`tilelang_ops/fused_transform.py:fused_norm_rope_hadamard_cast_store_kvcache`；`tilelang_ops/cuda/fused_transform.py` 中同名 `_tl` 构建函数和设备体。）

这些步骤本可拆成多次算子调用，但融合后无需为每个阶段都创建并读写完整的全局中间张量，同时减少设备任务发射次数。代价是 shape、对齐、量化格式和阶段组合需要满足该内核约束。本轮静态阅读了上述归约、量化及 slot 写入主线，没有编译或测量融合收益，也未审核所有可选分支。

## 5. 一次前向怎样变成生成推理

主干 `DeepseekModel.forward` 返回隐藏状态；词表 logits 和采样在单独的 `sample` 路径完成。`Sampler.forward` 先选出需要预测的位置，再将隐藏状态与输出矩阵相乘得到词表分数，应用采样或结构化输出约束，并在启用推测解码时参与候选验证。它不需要为整个已缓存历史重新产生 logits。（`models/deepseek.py:forward/sample`；`layers/sampler.py:Sampler.forward`。）

普通自回归生成的最小过程是：

1. **Prefill。** 对提示中的新位置执行 embedding 和各 decoder 层，用因果可见性计算提示，建立各层后续所需的历史状态；完整提示处理到可采样的位置时产生首个输出。
2. **Decode。** 将最新输出作为输入，计算它的 query 和新状态，读取之前已保存的历史，再得到下一个 token。缓存节省旧位置的重算，但每一步仍需要经过模型层。
3. **提交与重复。** 将采样输出及有效缓存进度提交到请求，直到 EOS、长度限制或其他停止条件。推测解码时，一次可验证并提交多个位置，失败候选则不能成为有效历史。

历史缓存和参数权重是两类状态：权重在推理中保持固定，缓存随各请求的生成进度改变。推理是在用固定权重计算，不是在每生成一个 token 后继续训练；`inference_mode` 和冻结参数关闭了相应的梯度工作。

还要区分“首次用 Python 提交前向”和“之后重放已捕获的设备任务”。当前 NVIDIA Decode 路径可用 `torch.cuda.CUDAGraph`：预热并捕获若干 token 工作量的图，运行时选择足够大的图、填好输入和元数据，再 `graph.replay()`。这样可减少逐算子 Python/CPU 发射开销；Prefill 或未使用图时仍走普通前向。这里核对的是显式 CUDA Graph 路径，不把它等同于 `torch.compile` 自动生成整套模型算子。（`worker/model_runner.py:_prepare_input_driver/execute_main_model`；`worker/cuda_graph_runner.py:capture/select/replay`。）

模型前向说明“一批 token 如何得到结果”，推理引擎还要决定哪些请求组成这批、缓存写到哪里、设备结果何时提交。继续阅读[DeepInfer 推理执行](deepinfer-inference-execution.md)，可沿相同的输入、缓存与输出对象理解调度、异步重叠和多卡协作。

## 来源身份

- DeepSeek-AI / DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-20 核对模型注册、构建/加载、主干及 decoder；加深 `decoder_layer.py:97–175`、mHC lazy post/pre 与双表示、所选 source 层 Decode attention 形状/融合、两条 MoE 路径及消费缓冲契约。mHC 轴语义另对照父树指定 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 `tests/test_mega_mhc.py:mhc_reference`；该文件中的 PyTorch reference 不当作生产执行。既有线性层、融合变换 NVIDIA TileLang 主线、采样与 CUDA Graph 范围保留。未运行模型，未完整核查所有模型分支、DSpark 接受规则、专用库内部和 Ascend 设备实现。
