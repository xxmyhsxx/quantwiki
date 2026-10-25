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
updated: 2026-10-26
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
3. **分配并装入真实参数。** `materialize_hf_parameter` 创建目标存储，保留低精度 scale 和布局元数据；加载器检查 checkpoint 对参数的覆盖和 shape，再填充 safetensors。FP4 专家目标可直接分配打包后的整型存储；一个 `int8` 存储元素可容纳两个 FP4 值，不能按张量存储 dtype 判定其逻辑量化位宽。所选Mega消费者的[FP4权重契约](deepinfer-mega-moe-fp4-weight-contract.md)进一步核TMA按16值插padding、scale同行转换及MMA仍按E2M1解释，区分checkpoint字节、SMEM占用和实际数值。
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

该边界先将上一子层输出按保存的 post/残差混合系数接回多路主干，再从更新后的主干提取单路 Attention 输入并归一化。它同时算出本次 Attention 结束后要用的 post 系数，保存到新的 lazy 数据中；系数不是根据尚未产生的 Attention 输出预测的。

pre/post/残差混合矩阵的完整计算、两次 RMS 的区别，以及一个两路两维的数值过程，见[mHC 多路残差](../fundamentals/operators/mhc-residual-mixing.md)。下面继续核对这些数学操作由哪些固定调用完成。

生产调用根据条件选择：

| 分支 | 实际调用 | 哪些只是 PyTorch 工作 |
| --- | --- | --- |
| 首层还没有 lazy post 数据 | `expand_to_mhc` 建立多路主干，再 `_hc_pre` | `.new_empty()`、view/unsqueeze 等分配和视图操作；expand 的数值写入是 TileKernels 内核 |
| 分段 mHC | `hc_post → mhc_pre_big_fuse → RMSNorm` | 包装层分配输出、reshape、保存 Python 数据对象；主干混合、系数生成和 norm 分别进入专用算子 |
| Mega mHC | `deep_gemm.mega_mhc(...)` 融合上一 post、本次 pre、RMSNorm 及可选 FP8 输出 | 分配输出缓冲、构造和清理 `HCLazyPostData` |

`mhc_pre_big_fuse` 本身也不是一个普通 PyTorch 表达式：先由 DeepGEMM `tf32_hc_prenorm_gemm` 生成投影和平方和的分片，再由 TileKernels epilogue 归约、生成混合系数、应用 pre-mix。`RMSNorm.forward` 最终调用本仓库 `tilelang_ops.norm`。Mega 路径还要求 NVIDIA、`m=4`、fn 宽度满足对齐，并已有二维子层输出和完整 lazy post 数据；Engram 干预不能插入该融合核，因此会走分段路径。（`hc.py:_hc_fused_post_pre/_mega_mhc/_hc_pre`；`mhc_modeling.py:mhc_pre_big_fuse`；`mhc_ops.py`；`layers/layernorm.py`。）

若 `hc_shifted=True`，post 回写仍按保存的系数完成，但本次输入使用**上一子层生成的 pre 系数**；本次新算的 pre 系数留给下一子层。首层用 one-hot pre 初始化。因此 pre 系数不能在 shifted 路径解释成“本次现算现用”。这是配置分支，不把非 shifted 讲解当作实际 checkpoint 的默认值。

返回的两个输入表示各有消费者：`hidden_states_bf16` 是 BF16 `[M,D]`；`hidden_states` 在开启 FP8 时为 `(X_fp8, scale)`，数值张量逻辑上仍是 `[M,D]`。gate 和部分 KV 投影使用 BF16，低精度 GEMM 使用 FP8 tuple；开启 FP8 时，两者不是同一块存储的两种任意视图。scale 的物理 shape 取决于 packed UE8M0、列主序或 Mega MoE 布局，不能一律写成一个连续 `[M,D/32]` 浮点矩阵。

### 3.3 Attention：投影、更新历史、读历史、投影回隐藏宽度

第 155–161 行把两种 mHC 输入、cache 和 metadata 交给 `V4Attention.forward`。主干及混合系数仍保存在 lazy 数据中，Attention 处理单路输入：FP8 tuple 供 query/窗口投影，BF16 供压缩输入与索引权重投影；主要矩阵乘法进入 DeepGEMM，拆分与视图由 PyTorch 组织。

所选 source Decode 路径将近期条目写入 SWA，C2 按通道汇总两 token 并保存未完成组状态，索引器对压缩历史打分选地址；FlashMLA 对窗口和选中压缩条目共同计算 Attention，再由分组 Wv 与输出投影返回 BF16 `[M,D]`。query norm/RoPE 及 context 反向 RoPE/量化可融合进 FlashMLA，函数返回点不一定代表这些变换已经执行。

完整公式、BF16/FP8/FP4 的消费者、组末因果范围、索引地址转换、attention sink、PyTorch/专用算子分工及从输入算到输出的例子，见[DeepInfer Attention 执行](deepinfer-attention-execution.md)。该页还区分 Prefill 的窗口先读后写、共享层跳步和未核设备分支；本节选择 source 层不代表每层都重新计算 KV 与 top-k。基础潜变量缓存的含义见[MLA 对象](../fundamentals/model/multi-head-latent-attention.md)，V2 来源与本页 V4.1 实现分别保留条件。

### 3.4 第二次 mHC：接回 Attention 输出，生成 MoE 输入

第 162 行调用 `ffn_norm_forward(hidden_states, residual)`。此时 `hidden_states` 已是 Attention 的输出 $A[M,D]$，`residual` 则保存本次 attention pre 产生的主干 $R'$ 及 post/残差混合系数。

这次边界先计算 $R''_j=b^A_j A+\sum_i C^A_{i,j}R'_i$，再按 FFN 对应的 mHC 参数生成 MoE 输入及下一份 lazy 数据。得到的是 `X_moe_bf16[M,D]` 和可选 `(X_moe_fp8, scale)`，不是将 Attention 输出直接送进专家。下一份 lazy 数据中的 post 系数对应即将执行的 **MoE**。

MoE 还会反过来约束这一步的输出位置：`ffn_norm_forward` 先问 `self.mlp.fused_norm_cast_kwargs(M)`。启用 FP8 Mega MoE 且已分配 `sym_buffer` 时，参数把输出地址指定为 `sym_buffer.x[:M]`、`x_sf[:M]` 等；norm 或 Mega mHC 直接将量化结果写到后续消费者的缓冲区。BF16 表示另供 gate 使用。这里省掉的是一次中间量化结果的额外搬运，不能说这一步没有输出。（`hc.py:ffn_norm_forward/_mega_mhc`；`mlp.py:fused_norm_cast_kwargs/mega_moe_forward`。）

### 3.5 MoE：BF16 路由，低精度专家计算，再还原 token 行

第 169–173 行将两种 FFN 输入交给 `self.mlp`。gate 读取 BF16 `[M,D]`，用 sqrtsoftplus 分数加 correction bias 选择 routed 专家；输出权重则取未加 bias 的分数，在选集中归一化并乘 routed scaling。NVIDIA 的 DeepGEMM Mega gate 还将逻辑专家映射到物理槽；不能套用其他模型的 softmax/sigmoid 路由公式。

分段路径通过 DeepEP 分发输入、scale 和权重，两次 DeepGEMM grouped GEMM 之间执行 SwiGLU/加权/量化；combine 根据 handle 回到原 token 行，合成 shared 输出。路由权重已在专家中应用，combine 不再重复乘 gate。满足 NVL 域等条件时，改由 DeepGEMM Mega MoE 在融合入口内组织通信与专家计算，不能把显式分段路径当作唯一执行路线。

完整路由公式、correction bias 与输出权重的区别、rank/local 参数位置、clamp 的不对称规则、加权位置、shared 分支和同一 token 的数值过程，见[DeepInfer MoE 执行](deepinfer-moe-execution.md)。该页区分生产调用、所锁子模块的设备局部与 baseline、CPU 教学算术及未读的外部 TileKernels 设备体，保留低精度舍入和完整通信流水的核验边界。（`mlp.py:gate_forward/routed_experts_forward/dispatch/combine/mega_moe_forward`。）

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

Engram 干预也有具体数据来源：主干根据 token n-gram 哈希提前发起 `EngramRuntime.fetch`，本层 hook 消费检索 embedding，经投影和 gate 加入残差主干。它是附加模型分支，不是 attention 的 KV cache。完整的历史ID、哈希/表分片、逐层wait、key/value投影与gate、ZOS拒绝尾部修正，以及PyTorch/专用算子的分工，见[Engram执行](deepinfer-engram-execution.md)。（`deepseek.py:DeepseekModel.forward`；`v4_modules/engram.py:Engram.forward/EngramRuntime.fetch`。）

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

主干在最后一个 MoE 之后完成尚未执行的 mHC post，再按 nonshifted HCHead 或 shifted 的保存 pre 系数汇成单路，经过输出 RMSNorm 后返回隐藏状态。词表 logits 和采样在单独的 `sample` 路径完成：先选有效预测行，再由 DeepGEMM BF16 GEMM 生成 FP32 词表分数，进入专用采样核。`ParallelLMHead` 只在此提供权重，不通过其 forward 计算 logits。末尾收尾、温度/top-p/top-k、随机选择及接回下一轮的同一 token 算例见[最终输出与采样](deepinfer-output-and-sampling.md)，该页已补head的全主干RMS投影、逐路sigmoid系数、FP32按路混合与BF16写回，区分源码确认、CPU参考与尚未取得的编译/设备结果。（`models/deepseek.py:forward/sample`；`layers/sampler.py:Sampler.forward`；`sampler_utils.py:get_logits`。）

普通自回归生成的最小过程是：

1. **Prefill。** 对提示中的新位置执行 embedding 和各 decoder 层，用因果可见性计算提示，建立各层后续所需的历史状态；完整提示处理到可采样的位置时产生首个输出。
2. **Decode。** 将最新输出作为输入，计算它的 query 和新状态，读取之前已保存的历史，再得到下一个 token。缓存节省旧位置的重算，但每一步仍需要经过模型层。
3. **提交与重复。** 将采样输出及有效缓存进度提交到请求，直到 EOS、长度限制或其他停止条件。推测解码时，一次可验证并提交多个位置，失败候选则不能成为有效历史。

启用 DSpark 时，DFlash 先成块生成候选隐藏状态并逐步做 Markov 校正/抽样，主模型一次处理 anchor 加候选。只提交连续接受前缀和一个最终样本，按实际接受数修正缓存进度；所选完整词表的源码、带 penalty 修正和数值过程见[DSpark 推测解码](deepinfer-dspark-speculative-decoding.md)。

历史缓存和参数权重是两类状态：权重在推理中保持固定，缓存随各请求的生成进度改变。推理是在用固定权重计算，不是在每生成一个 token 后继续训练；`inference_mode` 和冻结参数关闭了相应的梯度工作。

还要区分“首次用 Python 提交前向”和“之后重放已捕获的设备任务”。当前 NVIDIA Decode 路径可用 `torch.cuda.CUDAGraph`：预热并捕获若干 token 工作量的图，运行时选择足够大的图、填好输入和元数据，再 `graph.replay()`。这样可减少逐算子 Python/CPU 发射开销；Prefill 或未使用图时仍走普通前向。这里核对的是显式 CUDA Graph 路径，不把它等同于 `torch.compile` 自动生成整套模型算子。（`worker/model_runner.py:_prepare_input_driver/execute_main_model`；`worker/cuda_graph_runner.py:capture/select/replay`。）

模型前向说明“一批 token 如何得到结果”，推理引擎还要决定哪些请求组成这批、缓存写到哪里、设备结果何时提交。继续阅读[DeepInfer 推理执行](deepinfer-inference-execution.md)，可沿相同的输入、缓存与输出对象理解调度、异步重叠和多卡协作。

## 来源身份

- DeepSeek-AI / DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-20 核对模型注册、构建/加载、主干及 decoder；加深 `decoder_layer.py:97–175`、mHC lazy post/pre 与双表示、所选 source 层 Decode attention 形状/融合、两条 MoE 路径及消费缓冲契约。mHC 轴语义另对照父树指定 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 `tests/test_mega_mhc.py:mhc_reference`；该文件中的 PyTorch reference 不当作生产执行。既有线性层、融合变换 NVIDIA TileLang 主线、采样与 CUDA Graph 范围保留。未运行模型，未完整核查所有模型分支、DSpark 的其余采样组合/完整设备边界、专用库内部和 Ascend 设备实现。
