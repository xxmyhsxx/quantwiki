---
title: GGUF 与块量化存储格式
type: implementation
tags:
  - weight-quantization
  - data-format
  - granularity
  - mixed-precision
sources:
  - raw/repositories/2026-09-21/llama-cpp
  - raw/repositories/2026-10-25/strata
updated: 2026-10-25
---

# GGUF 与块量化存储格式

论文里的量化方案要落到文件，还需要回答一组工程问题：权重怎么分块、每块保存哪些元数据、文件如何描述张量与模型、量化工具怎样按张量选择格式、以及校准统计在哪里参与。GGUF 与它的 k-quant／i-quant 家族是这些问题的一套完整答案，也是 llama.cpp 生态的存储与执行入口。

本页主要依据 llama.cpp 固定快照 `b820cc8e6f94843d32f92c8ebd7db837dae2bd8b` 的容器读取代码、块结构定义、量化与反量化实现、量化工具与 imatrix 工具文档和实现；另补 Strata `v0.2.4` 固定分支的 Q2_0 契约，不将其推为前一快照的通用支持。以下区分代码事实、按代码推导的位宽计算与作者文档报告；本轮没有构建或运行 llama.cpp，也没有产出任何 gguf 文件。

## 1. GGUF 容器

GGUF 是「元数据 + 张量表 + 张量数据」的单文件容器。读取顺序（`gguf-py/gguf/gguf_reader.py`）为：

1. 魔数 `GGUF`（`0x46554747`）；
2. 版本号，当前为 3，读取器兼容 2 与 3；字节序可由版本字段判断，默认小端并支持大端文件；
3. 张量数量（uint64）与元数据键值对数量（uint64）；
4. 元数据键值对，带类型标记，支持字符串、数组与各类标量；`general.alignment` 属于其中之一；
5. 每个张量的信息：名称、维度数、各维大小、量化类型编号、相对数据段偏移；
6. 张量数据段，起始偏移按 `general.alignment` 对齐。

对齐值默认为 32，且必须是 2 的幂，否则读取器报错。单个张量的字节数不由元素数乘类型宽度得出，而按块计数：

$$n_{bytes}=n_{elems}\times \frac{type\_size}{block\_size}.$$

这两个常量来自类型表（`ggml/src/ggml.c`），例如 `q4_0` 的 `blck_size = QK4_0 = 32`、`type_size = sizeof(block_q4_0)`；`q4_K` 的 `blck_size = QK_K = 256`、`type_size = sizeof(block_q4_K)`。同一张表还登记了对应的反量化与参考量化函数。

这意味着 GGUF 的存储粒度是块，任何格式的位宽都必须按「块字节数除以块元素数」计算，不能只看名义位宽。张量数据的布局、量化的数学形式与容器本身相互独立：容器负责定位与描述，格式负责数值。

## 2. 32 元素块：早期格式

最早的 ggml 量化格式以 32 个权重为一块，块内共享一个或两个浮点参数（`ggml-common.h`）：

| 类型 | 块结构 | 字节数 | 每权重位宽 |
|---|---|---:|---:|
| q4_0 | fp16 尺度 + 16 字节半字节 | $2+16=18$ | 4.5 |
| q4_1 | fp16 尺度 + fp16 最小值 + 16 字节 | $4+16=20$ | 5.0 |
| q5_0 | fp16 尺度 + 4 字节高位 + 16 字节 | $2+4+16=22$ | 5.5 |
| q5_1 | 两个 fp16 + 4 字节高位 + 16 字节 | $4+4+16=24$ | 6.0 |
| q8_0 | fp16 尺度 + 32 个 int8 | $2+32=34$ | 8.5 |
| q8_1 | 两个 fp16 + 32 个 int8 | $4+32=36$ | 9.0 |

q4_0 的 4.5 位中，有 0.5 位用于 fp16 尺度：$16/32=0.5$。这是块量化的一般代价结构，也是 k-quant 要解决的问题——块越小越能适配局部分布，但元数据占比越高。

Strata `v0.2.4` 的固定分支还定义 Q2_0（类型 42）：每 64 个权重保存 FP16 尺度及 16 字节两位码，共18B、2.25 bit/weight，恢复值为 $d(c-1)$。这是另一来源版本中的块契约，不是下节 Q2_K；不能根据“2 bit”名称互换解码方式。[Strata Q2_0 专家数值链](strata-q2-expert-numerics.md)把块地址、CPU/GPU 激活量化和点积串接起来，说明同一权重字节也不保证相同运行输出。（Strata `third_party/ggml/ggml-common.h`、`include/strata/artifact/dequant.hpp`；未取得实际模型权重。）

## 3. 二级尺度：K-quant 超块

k-quant 把块扩大为超块（super-block，$QK\_K = 256$），并在超块内再分 8 或 16 个子块，形成两级尺度。各格式的参数不同：q2_K 用4 bit子块尺度/最小值，q3_K 用6 bit尺度，q6_K 用 int8尺度；q4_K/q5_K 用6 bit尺度/最小值，并用两个 fp16保存超块级基准。以 q4_K 为例（`ggml-common.h`）：

```c
#define QK_K 256
#define K_SCALE_SIZE 12

typedef struct {
    ggml_half d;                  // super-block scale for quantized scales
    ggml_half dmin;               // super-block scale for quantized mins
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4-bit quants
} block_q4_K;
```

共 $4+12+128=144$ 字节对应 256 个权重，即 4.5 bit/weight。反量化实现给出确切的数值关系（`ggml-quants.c` 的 `dequantize_row_q4_K`）：

$$\widehat w = d_1 q - m_1,\qquad d_1 = d\cdot sc,\quad m_1 = d_{\min}\cdot m,\quad q\in\{0,\dots,15\},$$

其中 $sc$ 与 $m$ 是 6 bit 的子块尺度与最小值，按 `get_scale_min_k4` 的打包规则从 12 字节中解出，每 32 个权重一组。也就是「超块级浮点尺度乘以子块级整数尺度」再乘整数码，减掉同构的偏置项。子块数量 8、每子块 32 个权重，是 256 与 4 bit 半字节打包共同决定的布局。

同一文件里的其他超块格式：

| 类型 | 结构要点 | 字节数 | 每权重位宽 |
|---|---|---:|---:|
| q2_K | 16 个子块，尺度与最小值各 4 bit | $4+16+64=84$ | 2.625 |
| q3_K | 高位掩码 + 低 2 bit + 12 字节 6 bit 尺度 | $2+64+32+12=110$ | 3.4375 |
| q4_K | 二级尺度 + 128 字节半字节 | $4+12+128=144$ | 4.5 |
| q5_K | 在 q4_K 基础上加高位 | $4+12+128+32=176$ | 5.5 |
| q6_K | 低 4 bit + 高 2 bit + 每子块 int8 尺度 | $2+128+64+16=210$ | 6.5625 |

这些位宽与源码注释一致（例如 q6_K 注释写明 6.5625 bpw）。q8_K 只有 $4+256+32=292$ 字节，源码注明它只用于中间量化与点积，不是存储格式。

**为什么用两级尺度。** 若每 32 个权重各自使用 fp16 尺度与 fp16 最小值，需 4 字节元数据，加 16 字节 INT4 码值，共 20 字节；元数据代价为 $4\times8/32=1$ bit/weight。把子块尺度再量化到 6 bit、再用超块级 fp16 兜底，就把元数据压到每 256 个权重 16 字节，同时保留子块级自适应。代价是多一次整数乘与偏置修正，以及打包解包的控制流——这正是 [执行路径](quantized-matmul-scaling-execution.md) 里「低比特存储不等于低比特计算」的具体来源。

## 4. 码本路线：i-quant

i-quant 用非均匀码本改善低位宽表示，但包含两种不同机制：IQ1/2/3 用网格索引表示多个权重，再配合符号、尺度或位移恢复数值；IQ4_NL/IQ4_XS 则让每个 4-bit 码单独查非均匀标量表。后者的 `dequantize_row_iq4_nl/iq4_xs` 逐个半字节读取 `kvalues_iq4nl`，并非一个索引同时决定多个权重。

[码本量化与位宽预算](../theory/codebook-quantization-and-bit-budget.md)解释标量表与向量码本为何具有不同的表示能力。这些通用原理不意味着 i-quant 与 QuIP# 或 AQLM 共享码本或布局。以下按整个块的结构计算有效位宽：

| 类型 | 注释与结构要点 | 每权重位宽 |
|---|---|---:|
| iq1_s | fp16 尺度 + 索引 + 高位 | 1.5625 |
| iq1_m | 网格索引低 8 位 + 高 3 位与移位位 + 3 bit 子块尺度与分散编码的 fp16 超块尺度 | 1.75 |
| iq2_xxs | 注释称「几乎真正的 2 bit」，因每 256 权重一个 16 bit 尺度而到 2.0625 | 2.0625 |
| iq2_xs | 每 32 权重另存一字节，内含两个各服务 16 权重的 4-bit 尺度 | 2.3125 |
| iq2_s | 索引 + 高位 + 尺度 | 2.5625 |
| iq3_xxs | 注释称「几乎真正的 3 bit」，同样含 16 bit 超块尺度 | 3.0625 |
| iq3_s | 索引 + 高位 + 符号 + 尺度 | 3.4375 |
| iq4_nl | 32 元素块，非线性码本 | 4.5 |
| iq4_xs | fp16 尺度 + 打包的高位尺度 + 128 字节 | 4.25 |

两个可以直接从源码读出的认识：

第一，iq1_m 没有名为 `d` 的独立 fp16 字段，但仍有 fp16 超块尺度。`dequantize_row_iq1_m` 将 `scales` 视为四个 uint16，再拼出该尺度的 16 位编码：

```c
scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0)
          | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
const float d = GGML_FP16_TO_FP32(scale.f16);
```

每个 uint16 的高 4 位共同保存这个 fp16，其他位保存 3 bit 子块参数；解码后的子块尺度为 $d(2s+1)$，$s\in\{0,\ldots,7\}$。所以“没有独立字段”不等于“没有总量级基准”。结构大小仍为 56 字节，对应 $56\times8/256=1.75$ bit/weight；这个数来自整个块的存储组织。

第二，iq2_xxs 与 iq3_xxs 的位宽高于名义位数，原因是「按 ggml 的块设计要求」每 256 个权重必须配一个 16 bit 尺度。这说明有效位宽由数据结构决定，名义位宽与实际存储之间可以有稳定差额；引用某格式的 bpw 时应注明是名义值还是该实现的实际块尺寸。

码本类格式的解码涉及网格表与索引运算，需与后端内核一起评估；不能仅凭表示形式推定速度。imatrix 可参与量化拟合，但是否必需取决于格式与张量（`src/llama-quant.cpp:tensor_requires_imatrix`）。网格表的全部解码细节及 CUDA/Metal/Vulkan 对应内核未逐一核对。

## 5. 混合格式与量化工具

`llama-quantize` 读取已有 GGUF。HF 模型需要先转换为 GGUF，再选择量化类型；多模态模型还可能依赖独立的 mmproj 组件。量化输出保存了实际张量类型和块数据，能否运行仍取决于运行时是否支持模型架构、这些类型及目标设备。（`tools/quantize/README.md`：Overview、multimodal。）

`Q4_K_M` 这类名称中的 M／S／L 表示层间混合：对敏感张量使用更高位宽，其余使用基础格式，从而在总大小与质量之间取舍。工具支持显式控制（`tools/quantize/README.md`）：

```bash
# 纯格式：对可量化且未被专门覆盖的张量使用默认类型
./llama-quantize --pure input-f32.gguf output-Q4_K.gguf q4_k_m 8
# 按张量指定，或对输出层/词嵌入单独指定
./llama-quantize --output-tensor-type q5_k --token-embedding-type q3_k input.gguf out.gguf q4_k_m 8
# 用正则按层号分别指定位宽
./llama-quantize --tensor-type "\.(\d*[13579])\.attn_k=q5_k" input.gguf out.gguf q4_k_m 8
```

`--pure` 跳过默认混合、正则覆盖及相应的类型 fallback。它仍遵守 `tensor_allows_quantization`：norm、router 等被排除的张量不会因此量化，显式的输出层/词嵌入类型也先于 `pure` 判断。故它不保证整个模型采用同一类型，也不能保证不兼容形状自动回退。（`src/llama-quant.cpp:llama_tensor_get_type`。）

相关参数与语义：`--allow-requantize` 允许对已量化的张量再次量化，文档警告这会显著劣于从 16/32 bit 量化；`--leave-output-tensor` 保持输出层不量化以提升质量；`--keep-split` 保持分片；`--prune-layers` 直接剪层。文档还给出默认实践：多模态组件（mmproj）通常保留 bf16 或 q8，因为其质量直接影响生成结果，而压缩带来的速度与内存收益可以忽略。

这一步是「格式选择」与「模型结构」的交界：哪些张量重要、哪些层可承受更低精度，是模型相关的工程判断；工具的作用是把判断表达为配置。与逐层混合精度的系统化方法对照见 [混合精度分配](../theory/mixed-precision-allocation.md)。

## 6. imatrix：把校准统计带进量化

量化工具有一个可选输入：重要性矩阵（imatrix）。生成方式为 `llama-imatrix -m model.gguf -f calib.txt -o imatrix.gguf`（`tools/imatrix/README.md`），其统计量在 `imatrix.cpp` 中为

$$\mathrm{values}[j]\mathrel{+}=x[j]^{2},$$

即按输入通道累积激活平方（对校准数据求和，使用时按计数取平均）。这与 [层输出重构](../theory/layer-reconstruction-second-order-compensation.md) 中 $G=XX^{\mathsf T}$ 的对角元素 $G_{jj}=\sum_t X_{jt}^2$ 是同一个量，只是此处只保留对角、不保留通道间相关。

量化侧消费这些统计的方式（`quantize_row_q4_K_impl`）是把每个元素的拟合权重改为

$$w_{l}=qw_{l}\cdot\sqrt{\sigma^{2}+x_{l}^{2}},\qquad \sigma^{2}=\frac{2}{256}\sum_{l}x_{l}^{2},$$

此式的 $x_l$ 是待量化权重，$qw_l$ 是 imatrix 提供的通道重要性，与前文累积统计时的激活 x 区分。块内拟合同时考虑权重幅度与输入通道的激活统计。文档说明 `--process-output` 默认关闭，即通常不使用 imatrix 量化 `output.weight`。

imatrix 的定位是「校准统计改善量化拟合」，与 GPTQ 的二阶补偿有共同的信息来源（激活二阶统计），但机制不同：这里只改变参考量化器的加权最小二乘目标，不做逐列误差补偿，也不更新未量化权重。两者的差别见 [GPTQ](../methods/gptq.md) 与 [层重构页](../theory/layer-reconstruction-second-order-compensation.md)。

## 7. 作者报告的位宽与吞吐

量化工具文档给出 Llama-3.1-8B 的一组测量（原文表格，未注明所用硬件、线程与后端版本）：

| 格式 | 位宽 | 文件大小 (GiB) | 生成速度 (t/s @128) |
|---|---:|---:|---:|
| IQ1_S | 2.0042 | 1.87 | 79.73 |
| IQ1_M | 2.1460 | 2.01 | 72.92 |
| IQ2_XXS | 2.3824 | 2.23 | 79.86 |
| Q2_K | 3.1593 | 2.95 | 79.85 |
| IQ3_XXS | 3.2548 | 3.04 | 73.95 |
| Q3_K_M | 3.9960 | 3.74 | 71.68 |
| IQ4_XS | 4.4597 | 4.17 | 77.51 |
| Q4_K_M | 4.8944 | 4.58 | 71.93 |
| Q5_K_M | 5.7036 | 5.33 | 67.23 |
| Q6_K | 6.5633 | 6.14 | 58.67 |
| Q8_0 | 8.5008 | 7.95 | 50.93 |
| F16 | 16.0005 | 14.96 | 29.17 |

生成速度并不随位宽单调变化，例如 IQ1_M 的72.92低于位宽更高的 IQ2_XXS 的79.86。原表未说明硬件与后端，不能将它标为CPU结果，也不足以确定瓶颈或外推其他负载。文档另给出内存与磁盘需求表（例如 8B 模型 F32 为32.1 GB、Q4_K_M 为4.9 GB），并说明量化过程需要把模型载入内存。

## 8. 与论文格式的差别和适用条件

- **目的不同。** 这些格式服务于本地推理运行时的存储与内核，设计时同时考虑解码成本与内存带宽；研究论文提出的量化方案常以精度为第一目标，导出时需要映射或重新实现。例如 BiLLM 的 1.08 bit 参数位宽与 IQ1_M 的 1.75 bpw 不是同一口径，前者是参数位宽、后者是包含尺度的实际块尺寸（对照见 [LUQ](../methods/luq.md) 的部署讨论与 [混合精度分配](../theory/mixed-precision-allocation.md)）。
- **口径必须写清。** 名义位宽、块尺寸算出的位宽、包含元数据的文件大小、运行时常驻内存是四个不同量。
- **质量依赖配置。** imatrix、张量级别覆盖、输出层是否量化都影响结果；同一格式名在不同配置下不是一个质量点。
- **跨模型不通用。** 混合格式的层选择与 imatrix 都依赖具体模型与校准数据，不能直接套用另一模型的最优配置。

## 来源身份

| 来源 | 版本或快照 |
| --- | --- |
| ggml-org/llama.cpp（`https://github.com/ggml-org/llama.cpp/tree/b820cc8e6f94843d32f92c8ebd7db837dae2bd8b`） | `b820cc8e6f94843d32f92c8ebd7db837dae2bd8b` |
| Niko1221/Strata（`https://github.com/Niko1221/Strata/tree/96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`） | `v0.2.4`，commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`；仅补该分支 Q2_0 块与数值续页 |
