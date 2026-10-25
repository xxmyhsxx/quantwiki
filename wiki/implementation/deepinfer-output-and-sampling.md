---
title: DeepInfer 最终输出与采样：mHC 收尾、词表分数和下一轮 Decode
type: implementation
tags:
  - inference
  - sampling
  - kv-cache
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-26
---

# DeepInfer 最终输出与采样：mHC 收尾、词表分数和下一轮 Decode

最后一层 MoE 只返回子层输出和待回写的残差数据。模型先完成最后一次 mHC post，将多路主干汇成单路隐藏状态并归一化；sampler 再挑出预测行，投影到词表、处理采样分布并选择下一个 token。选中的 token 进入请求和下一轮输入，它自己的 KV 要到下一轮前向才生成。

本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、普通单 token Decode、CP=1、mHC 开启且 nonshifted、MTP=0、无结构化输出/blacklist/golden override/force-topk 的路径。数学例子续接[MoE 执行](deepinfer-moe-execution.md)，将其视为最后一层；不代表该 token 已实际跑过真实全模型。设备代码阅读、CPU FP64 算术和模型运行分别说明。

```mermaid
flowchart TD
    U[最后一个 MoE 输出与 lazy 残差] --> P[最后一次 mHC post]
    P --> H[Head mixing：多路汇为单路]
    H --> N[输出 RMSNorm]
    N --> G[选取有效预测行]
    G --> L[BF16 词表 GEMM：产生 FP32 logits]
    L --> S[温度 / top-p / top-k / 随机选择]
    S --> T[输出 token ID]
    T --> C[检查停止条件并提交请求]
    T --> I[下一轮输入：embedding / Decoder]
    I --> K[更新这个新输入位置的 KV]
```

## 1. 先完成 MoE 的 post，再做 head mixing

`models/deepseek.py:DeepseekModel.forward` 在层循环之后检查 `hidden_states.dim()==2`。若仍是子层输出 `[M,D]`，调用 `HCLayerMixin.hc_post`，按 lazy 数据得到 `[M,m,D]` 主干。若某个分支已提前完成 post 并返回主干，则不重复回写。令最后 MoE 输出为 $U$，之前保存的主干、post 系数和混合矩阵为 $R,b,C$：

$$R^+_j=\sum_i C_{i,j}R_i+b_jU.$$

这里还没有做最终的单路汇总。nonshifted 路径随后调用 `HCHead`，其整体职责是从 `[M,m,D]` 生成 `[M,D]`，不是再执行一次 MoE 或 Attention。（`models/v4_modules/hc.py:hc_post/HCHead`；[mHC 系数与轴语义](../fundamentals/operators/mhc-residual-mixing.md)。）

`models/v4_modules/mhc_modeling.py:mhc_head` 的实际过程为：

1. 使用 head 的 `fn[m,mD]` 对多路主干投影；调用端将行数补齐，以复用已有 pre-norm GEMM。`mhc_pre_norm_fn` 由 DeepGEMM 生成投影和平方和分片，再经 TileKernels 归约/RMS 缩放。HF 已把 norm weight 折入 fn，此处传 `norm_weight=None`。
2. 将前 $m$ 个投影结果、head scale/base 和 pre epsilon 交给外部 `mhc_head_compute_mix_fwd`，产生混合系数 $a^{head}$。
3. `mhc_pre_apply_mix_fwd` 计算 $z=\sum_j a^{head}_jR^+_j$，返回 BF16 单路隐藏状态。

fn/scale/base 是模型参数，生成混合系数时仍使用当前 token 的状态。这里按已核调用保留参数关系；此前未取得外部 TileKernels 的head设备源码；2026-10-26已补存依赖指定的2.1.0发行包，但本页尚未核head设备表达式、舍入与融合细节，不能只凭 Sigmoid 类名补写成已验证公式。下面给定该边界输出的教学系数，不宣称重现这一步的生产内核。

shifted 路径则没有单独 HCHead 参数：完成最后 post 后，直接用 lazy 数据中保存的 `pre_layer_mix` 调用 `mhc_pre_apply_mix`，再做输出 norm。两种路径在源码中分开，不应重复执行 head。（`deepseek.py:forward`；`hc.py:HCHead.__init__`。）

## 2. 同一个 token 的残差收尾与输出归一化

复用上一算例的完整精度值，显示到六位为：

```text
MoE 输出 U = [-1.003861,-1.989050,2.358182,0.514663]
MoE 之前的每路主干 R_i = [1.949166,0.590879,2.540044,0.358287]
```

此前例子没有指定 MoE 执行后要用的 post 系数；本例补 `b=[0.25,0.5,0.75,1]`、`C` 全为 0.25。最后一次 post 得到：

```text
R+_0 = [1.698200, 0.093616,3.129590,0.486953]
R+_1 = [1.447235,-0.403646,3.719135,0.615618]
R+_2 = [1.196270,-0.900909,4.308681,0.744284]
R+_3 = [0.945304,-1.398172,4.898226,0.872950]
```

给定 head mixing 输出 `a_head=[0.1,0.2,0.3,0.4]`，混合后为：

```text
z = [1.196270,-0.900909,4.308681,0.744284]
```

本例系数和为 1 是教学选择，不从算例推出生产核强制归一化。随后 `self.output_norm(z)` 计算：

$$h_d=w_d\frac{z_d}{\sqrt{D^{-1}\sum_c z_c^2+\epsilon}}\,s_{out}.$$

例子取 norm weight 为 1、epsilon 为 0、输出 scale 为 1，得到：

```text
h = [0.517660,-0.389849,1.864488,0.322073]
```

这里的 RMSNorm 处理混合后的 $D$ 维向量；head 系数生成前的 RMS 涉及整个 $mD$ 元素，两者不能当成同一次统计。`output_norm` 通过 `convert_rmsnorm` 默认关闭 FP8 输出，经 `layers/layernorm.py:RMSNorm` 进入本仓库 TileLang norm，得到 BF16 `[M,D]`。模型返回 `CausalLMForwardOutput(hidden_states=...)`，此时还没有词表 logits。（`deepseek.py:forward`；`v4_modules/utils.py:convert_rmsnorm`；`layers/tilelang_ops/norm.py`。）

## 3. Sampler 先选行，才做词表投影

`DeepseekVLForCausalLM.sample` 将 `lm_head.weight` 和模型隐藏状态交给 `Sampler`。`ParallelLMHead.forward` 本身直接抛出异常，要求在 sampler 中使用其权重；不能按常见模型结构想象这里先调用了一遍 `lm_head(hidden_states)`。（`deepseek.py:sample`；`layers/vocab_parallel_embedding.py:ParallelLMHead`。）

`layers/sampler.py:Sampler.forward` 的关键顺序为：

```python
hidden_states = gather(hidden_states, selected_token_indices)
logits = get_logits(hidden_states, embedding, self.vocab_size)
```

这里 `embedding` 参数实际是输出投影权重，不能由名称推定它与输入 embedding 共享。`get_logits` 分配 FP32 `[S,V]`，调用 DeepGEMM BF16 GEMM：

$$\ell=H_{selected}W_{vocab}^T,\quad
H_{selected}\in\mathbb R^{S\times D},\ W_{vocab}\in\mathbb R^{V\times D}.$$

$V$ 是词表大小，$S$ 是采样所需行数。常规单 token Decode 每请求取一行；Prefill 通常取每个请求当前输出布局的末行，所选 prompt-logprob 另有分支；MTP 则需要多个验证行。CUDA Graph 的模型输出可以保留 padding，gather 按索引裁掉无关行。这个 gather 调用本仓库 TileLang 行复制核，并非普通 `torch.gather`；投影也是 DeepGEMM，PyTorch 在此负责输出分配。（`sampler_utils.py:get_logits`；`tilelang_ops/gather.py`；`csrc/engine/prepare_sample.cpp`。）

本例把有效隐藏行放在四行教学模型输出的第 0 行，`selected_token_indices=[0]`，投影结果只为 `[1,6]`，不为另外三行生成词表分数。六个词表 ID 仅是教学编号，不对应真实 tokenizer。取无 bias 输出矩阵，使：

```text
token ID：  0    1    2    3     4    5
logits：   0   0.5   1   1.5  -0.5  0.25
```

配套脚本定义每行权重为 `logit_v*h/(h·h)`，完整确定了教学矩阵；它不是模型权重。最大 logit 的 token 是 3，但随机采样不必选它。

## 4. 先温度缩放，再按完整分布做 top-p 和 top-k

普通 Decode 仍进入名字为 `_verification` 的函数，但在 `speculative_inputs=None` 时不做草稿拒绝采样。它调用 `process_sampling → fused_sample`，后者进入 `ops.fused_sample_tl`。所读 CUDA 设备体先归约 LSE，再以 radix histogram 找过滤阈值、处理边界并计算过滤后的 logprobs，按配置同时完成随机选择；不是先在 Python 中排序整个词表。（`layers/sampler.py:_verification`；`sampler_utils.py:process_sampling`；`tilelang_ops/cuda/fused_sample.py`。）

调用端可先施加 blacklist 或结构化输出 mask；本例不启用这些约束。普通词表 top-k 参数也不同于 `force_topk`：后者在进入 fused sampler 前用 DeepSelect 缩小 logits 空间，必须另保存索引到词表 ID 的映射；本例 `force_topk=0`。

教学数学对照同文件包装层的 `apply_top_p_top_k_ref`：

1. 按温度 $T>0$ 计算 $\ell/T$ 和完整 softmax 分布。
2. 按概率降序保留 top-p 前缀。reference 使用“当前 token 之前的累计概率大于 p 才删除”的规则，保留跨过阈值的那项。
3. 再用 top-k 限制保留数量，其他 logits 为负无穷，重算归一化分布。reference 对相同分数保持稳定的词表顺序；设备采用自己的阈值和 tie 处理，不把 reference 的浮点算术称为设备逐位复现。

取 `T=0.5, top_p=0.8, top_k=3`：

```text
温度缩放后 logits = [0,1,2,3,-1,0.5]
完整概率          = [0.030112,0.081853,0.222498,0.604813,0.011078,0.049646]
```

降序前两项为 token 3、2，累计概率 `0.604813+0.222498=0.827311`，已经超过 0.8，所以 top-p 保留这两项；top-k=3 不再删它们。重新归一化后：

```text
P(token 2) = 0.268941
P(token 3) = 0.731059
其余为 0
```

`top_p=1` 和 `top_k=-1` 分别关闭相应过滤。API 将 temperature=0 描述为 greedy，固定实现实际将小于 `1e-5` 的温度改为 `1e-5`、top-p 改为 1、top-k 改为 -1，继续使用采样核；不是单独调用 `torch.argmax`。存在明显唯一最大值时分布会集中到它，不能用这个实现细节保证任意极小间隔或并列 logits 都等价于指定 tie-breaking 的 argmax。（`sampling_params.py:SamplingParams.__init__`。）

## 5. 从分布选 ID，而不是把概率向量送进下一层

生产 CUDA sampler 使用请求的 `seq_seed` 和 `sample_positions` 初始化随机流；普通选择使用位置乘 3 的流序号，MTP 的其他用途使用分开的序号或 seed offset。设备将概率编码为定点权重，先按 lane 的累计质量找到粗位置，需要时再细选词表列。此处读取到的是 TileLang `rng_init/rng_rand` 与累计和选择主线，不是 `torch.multinomial`。（`tilelang_ops/cuda/fused_sample.py`；`cuda/random_sampling.py:float_to_fixed/accumulate/sample_offset/sample_select`。）

本例给一个教学随机数 `u=0.2`，按词表 ID 顺序看 CDF：token 2 覆盖 `[0,0.268941)`，token 3 覆盖其余区间，因此选中 **ID 2**。它不是最大 logit 的 ID 3。这个随机数不是某个生产 seed 的复现；Python reference 的 SplitMix64/FP64 CDF 也不作为生产 TileLang RNG/定点扫描的逐位证明。

sampler 随后取得所选 token 的 logprob，包装成 `SampledInfo/SamplerOutput`。最终传给下一轮的是整数 ID 2，而不是 `h`、六维 logits 或其概率加权 embedding。生成文本还需要真实 tokenizer 的 detokenize；本例没有赋予这六个 ID 人造文字含义。

## 6. 已输出的 token，尚未生成自己的 KV

用无 MTP、正常继续的请求说明逻辑位置：

| 时刻 | 输入/输出 | 逻辑已处理位置数 | 已提交 token 数 |
| --- | --- | ---: | ---: |
| 本轮前向前 | 输入位置 5 的 token | 5 | 6 |
| 本轮前向后 | 位置 5 已写本轮 KV/压缩状态 | 6 | 6 |
| 本轮结果提交后 | 新 token ID 2 放在位置 6 | 6 | 7 |
| 下一轮前向后 | ID 2 作为位置 6 的输入被处理 | 7 | 等待下一次输出提交 |

`cache.num_tokens` 表示逻辑已处理进度，不表示物理 SWA 中保留同样数量的未压缩记录。scheduler 的 `process_outputs` 先按本轮 query 长度推进，再追加有效输出、检查停止条件；Decode 用实际输出/接受数量修正进度。普通单 token 情形中，最新输出通常比 KV 计算进度多一个位置。MTP、chunked prefill、停止和抢占另有分支，不能推广成所有中间状态恒差 1。（`csrc/engine/scheduler.hpp:process_outputs`；`sequence.hpp:KvCacheState`。）

下一轮将 ID 2 放到 `input_ids`，由 `VocabParallelEmbedding.forward` 使用本仓库 gather 从输入 embedding 表取行。例子给定 `E_in[2]=[0,1,0,1]`，其 RoPE 位置为 6，再经过各 Decoder。采样随机流的 `sample_positions` 是另一个用途的坐标：本轮 q=1、seqlen_k=6 时为 6，不能将它当作当前输入的 RoPE 位置 5 或 batch 行号。（`deepseek.py:forward`；`layers/vocab_parallel_embedding.py`；`prepare_sample.cpp`。）

新一轮 `DeepseekModel.forward` 在 embedding 后将 `residual=None`，为新输入建立本轮的 mHC 主干和跨层运行时数据；不会把上一 token 的末尾隐藏向量作为新 token 的 embedding 或直接继承其多路残差。跨生成轮次继续保留的是各层 KV、压缩 state 等历史，新的隐藏向量通过 Attention 读取这些历史。

沿前面的窗口/C2 算例，下一轮的位置 6 会将 SWA 有效窗口推进到 5、6；C2 完整组数仍为 `floor(7/2)=3`，位置 6 只留下未完成组状态，直到位置 7 才完成第四组。无需重新计算旧输入位置的全部模型隐藏状态，但每个新输入仍经过模型各层。（[Attention 执行](deepinfer-attention-execution.md)。）

## 7. ZOS 可先在设备上传递 token，再完成 CPU 提交

上表说明依赖关系，不强制 CPU 提交必须先于下一前向。ZOS Decode 的 worker 顺序是“本轮 forward → 上轮后处理 → 本轮 sample”，本轮后处理可延后。下一批旧请求通过 remap 读取上批 `sampled_token_ids_gpu`，新请求另从 fresh 输入读取；batch 行号不能直接充当请求身份。（`worker.py:execute_model_step/_correct_seqlens_qk`。）

例子中上批 row 0 的输出为 2，新批 remap=`[-1,0]`、fresh ID 为 4，则下一批 `input_ids=[4,2]`：同一请求已移动到 row 1。`gather_input_ids_zos` 按 remap 在 GPU 上完成选择，MTP=0 时每条旧请求只读 sampled ID；无 remap 的分支直接将 CPU 准备的 ID 复制到设备。（`input_metadata/prepare_tensor_input_zos.py`；`tilelang_ops/gather_input_ids_zos.py` 及其 reference。）

是否继续由 EOS、max_tokens 等停止条件决定，SO matcher 失败另有结束状态。已终止请求或在途被抢占后复位的请求不能盲目继续提交旧结果；引擎退出时仍需 flush 最后一轮延后状态。整体日程由[DeepInfer 推理执行](deepinfer-inference-execution.md)承接；多候选下 force-topk/SO 怎样改变有效词表，以及接受前缀内遇 EOS 时的实际提交、逻辑 KV 与 payload 截断，见[受约束推测解码](deepinfer-constrained-speculative-decoding.md)。

当下一轮带多个候选时，接受/拒绝会改变一次提交数与有效 KV 前缀。继续沿[DSpark 推测解码](deepinfer-dspark-speculative-decoding.md)查看同一请求的候选生成、概率比值验证、拒绝修正和缓存回退；该页的 proposal/target 分布为教学给定，不是从本页人为输出矩阵运行得到。

## 8. 执行者和核验边界

| 操作 | 本页固定路径的执行者 |
| --- | --- |
| 分支、对象、索引准备、输出分配、flatten/unflatten | Python/PyTorch；部分布局操作会复制 |
| 最后 mHC post、head 系数后处理和应用混合 | 外部 TileKernels；head 投影使用 DeepGEMM，参数流已核，head 系数设备体未读 |
| 最终 RMSNorm | 本仓库 TileLang norm |
| 有效隐藏行选择、下一轮 embedding 查表、ZOS 输入组装 | 本仓库 TileLang gather 等算子 |
| BF16 隐藏状态 × BF16 词表权重 → FP32 logits | DeepGEMM |
| 可选 blacklist 的 index_fill、golden 的 where 等 | 普通 PyTorch 操作；本例关闭 |
| 温度、过滤、logprobs、定点随机选择 | 本仓库 TileLang fused sampler；可选 force-topk 使用 DeepSelect |
| 请求提交、停止与缓存进度记账 | C++ scheduler 与 Python 引擎/worker；不是模型张量算子 |
| Decode CUDA Graph replay | PyTorch CUDA Graph，重放已捕获的设备工作 |

[配套脚本](../assets/deepinfer-output-and-sampling/small-tensor-example.py)复用上一 MoE 算例和其 Attention 依赖，以 CPU FP64 核算最后 post、给定 head 系数后的混合、norm、选行、六词 logits、top-p/top-k/CDF 和 remap/逻辑缓存进度；另查 top-k 生效和并列顺序。没有导入上游、运行真实随机内核、tokenizer、GPU、模型或完整下一轮前向。六词表也不满足所读 fused CUDA sampler 的 `vocab_size>=32` 约束。未核 head 系数设备表达式、完整采样内核边界与设备性能分别保留，不能由教学算术通过推定已验证。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮补读模型末尾/HCHead 调用、RMSNorm/词表权重与 get_logits、普通 Decode sampler/过滤 reference/所列 CUDA 抽样主线、sample 行/随机位置准备、scheduler 提交及 ZOS 输入回接。复用已归档源码与先前 mHC/Attention/MoE 解释；本页尚未研读的外部 TileKernels 设备体不补猜为已核实现，静态阅读和教学计算均不代替模型/设备验证。
