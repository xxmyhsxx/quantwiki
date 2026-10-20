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

设本轮有 $M$ 个待计算 token 位置，隐藏宽度为 $D$。通常子层接收的隐藏状态形如 $[M,D]$；开启 mHC 时，持久残差主干还带有多路维度，形如 $[M,m,D]$，$m$ 是配置的残差路数。$M$ 表示本轮工作位置，不是整个历史长度：Prefill 可一次有很多位置，普通 Decode 每请求通常只有一个，推测验证则可有多个。

`DeepseekDecoderLayer.forward` 的主顺序是：

1. `attn_norm_forward` 完成残差收尾、进入 attention 前的 mHC 混合及归一化；同时保留子层所需的 BF16 视图，并可准备低精度表示。
2. `V4Attention` 计算 query，更新或复用历史 KV，选择当前可读的上下文并计算 attention 输出。
3. `ffn_norm_forward` 将 attention 结果接回残差主干，准备 MoE 输入及所需的量化表示。
4. `DeepseekMoE` 路由到所选专家，计算专家变换并汇总，返回子层输出和待后续处理的残差状态。

mHC 不能简单替换成普通 Transformer 的一次 `x + sublayer(x)`。它围绕 attention 与 FFN 做多路残差混合；`HCLayerMixin` 将部分 post-mix 延后，并可与下一次 pre-mix/归一化融合。最终主干还要将多路表示收拢，再做输出归一化。本轮核对其职责、形状和调用关系，没有展开全部 mixing 公式及各个融合分支。（`decoder_layer.py:DeepseekDecoderLayer.forward`；`v4_modules/hc.py:HCLayerMixin/HCHead`；`deepseek.py:DeepseekModel.forward`。）

启用 Engram 的指定层还会根据 token n-gram 的哈希检索 embedding，再通过投影和 gate 将检索信息加入残差主干。它是模型的附加计算分支，不能当作普通 attention KV cache；主干提前发起 `EngramRuntime.fetch`，在相应层通过 hook 消费结果。（`deepseek.py:DeepseekModel.forward`；`v4_modules/engram.py:Engram.forward/EngramRuntime.fetch`。）

### Attention：当前 query 读取哪些历史

attention 的任务是让当前 token 从允许的上下文取信息。当前实现把几种不同的“压缩”分开处理：query 可经过低秩投影；历史记录可按 token 维度压缩；FP8/FP4 则减少每个记录的存储位数。它们改变的轴不同，不能统称为同一项 KV 量化。

`V4Attention.forward` 先计算 query 与当前窗口 KV，再按配置产生压缩历史和索引。SWA（滑动窗口注意力）保存近期 token；压缩缓存提供更远历史的记录；稀疏 indexer 为各 query 挑选要读取的历史位置。Prefill 可准备包含历史窗口、当前窗口和压缩历史的工作张量，Decode 则依据索引直接读取所需缓存，之后再做输出投影。（`v4_modules/attn.py:_project_q_and_swa/_compute_kv_ca_index/_prefill_attention/_decode_attention/forward`。）

`Compressor` 当前只接受 C1/C2 两种 ratio 配置。ratio 为 1 时可直接传递投影结果；另一分支把投影拆为 score 与 latent，调用压缩及状态更新算子，随后归一化、位置变换、量化并写缓存。它有跨步状态，不能把“压缩两个 token”理解为任意两个向量直接平均。（`v4_modules/compress.py:Compressor.forward_pre_norm/forward_store_kv_cache`。）

indexer 的 `MQA.forward` 用 query、每头权重和由压缩 KV 投影得到的 index-K 来选 top-k；它调用 DeepSelect 等接口。跨层共享又分别规定哪些层复用 KV、index-K 或选出的索引集合；这些是独立的映射关系。对应 consumer 可以读取 source 的结果，避免每层重新创建全部状态。（`v4_modules/index_attn.py:MQA.forward`；`cross_layer.py:SharedLayerTopology`。）

本轮没有逐项审计所有稀疏候选、YoCo、位置变换和缓存回退的设备分支。基础注意力与缓存概念可结合[MLA 对象](../fundamentals/model/multi-head-latent-attention.md)理解；本页的 C1/C2、SWA 和共享关系仍以当前 V4.1 实现为准。

### MoE：把 token 送到所选专家计算

MoE 让每个 token 只经过选中的 routed 专家，而非所有专家都计算一遍。gate 产生专家选择及权重，EPLB 映射到实际存放专家的物理位置，专家计算完成后再把结果汇总回原 token。shared 专家按配置另算或融合。

显式路径的核心是两次 grouped GEMM：先做 gate/up 投影，再做 gated activation 与所需的再次量化，最后做 down 投影。不同专家接收的 token 数量不同，grouped GEMM 按专家的行区间组织工作；跨设备的数据先由 DeepEP dispatch 送到目标位置，再由 combine 汇总。gate 权重也会作为参数传入所选激活/汇总流程，不能假定任何后端都在同一处加权。（`v4_modules/mlp.py:routed_experts_forward/dispatch/combine/forward`。）

同一互联域等条件满足时，还有 `mega_moe_forward` 的融合路径，把更多通信与专家计算交给 Mega MoE。当前支持的乘法组合包括 `fp8xfp4`、`fp8xfp8` 和 `bf16xbf16`；“模型采用 FP4 专家”不表示 residual、gate、所有投影和缓存都采用 FP4。具体分支条件及多卡衔接见[DeepInfer 推理执行](deepinfer-inference-execution.md)。

## 4. 模块怎样调用设备算子

`nn.Module` 允许开发者组织参数、子模块和 `forward`，不要求其内部必须使用 `nn.Linear`、PyTorch 标准 attention 或某一个固定内核。DeepInfer 的 Python 前向在 CPU 上组织调用，传递的张量通常已经驻留设备；专用算子读取这些张量的设备存储，通常无需把数值搬回 CPU。

| 层次 | 本固定实现的例子 | 谁完成工作 |
| --- | --- | --- |
| 模型语义与控制 | 逐 decoder 层调用、选择 Prefill/Decode、是否共享 KV | DeepInfer 的 Python/C++ 逻辑 |
| 参数、张量与设备资源 | `nn.Parameter`、`torch.empty`、slice/view、copy、CUDA stream/event | PyTorch 及设备运行时 |
| 主要计算 | 投影/grouped GEMM、稀疏 attention、top-k | DeepGEMM、FlashMLA、DeepSelect 等专用库 |
| 细粒度融合 | 归一化、RoPE、量化、按 slot 写缓存 | TileLang、自定义 CUDA 或平台对应实现 |
| 跨设备通信 | token dispatch/combine、部分上下文通信 | DeepEP 等通信组件与底层运行时 |

这里的“专用库”也不表示每条设备指令都由 DeepInfer 仓库独立重写。当前源码有普通 PyTorch 操作、外部算子库和本仓库融合内核。各层边界由调用和张量契约决定。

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

- DeepSeek-AI / DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；2026-10-20 核对模型注册、构建/加载、主干及 decoder、所选 mHC/Engram/attention/压缩/index/MoE 调用，线性层、融合变换的 NVIDIA TileLang 设备主线、采样入口及 CUDA Graph 捕获/重放。未运行模型，未完整核查所有模型分支、DSpark 接受规则、专用库内部和 Ascend 设备实现。
