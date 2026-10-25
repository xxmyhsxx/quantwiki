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
  - raw/repositories/2026-10-26/tile-kernels-2.1.0
updated: 2026-10-26
---

# DeepInfer 最终输出与采样：mHC 收尾、词表分数和下一轮 Decode

最后一层 MoE 只返回子层输出和待回写的残差数据。模型先完成最后一次 mHC post，将多路主干汇成单路隐藏状态并归一化；sampler 再挑出预测行，投影到词表、处理采样分布并选择下一个 token。选中的 token 进入请求和下一轮输入，它自己的 KV 要到下一轮前向才生成。

本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、普通单 token Decode、CP=1、mHC 开启且 nonshifted、MTP=0、无结构化输出/blacklist/golden override/force-topk 的路径。数学例子续接[MoE 执行](deepinfer-moe-execution.md)，将其视为最后一层；不代表该 token 已实际跑过真实全模型。head续核使用父requirements指定的TileKernels 2.1.0，投影设备细节选择所锁DeepGEMM的SM100路径；CPU数学/格式参考和模型或设备执行分别说明。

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

### 1.1 用整个主干的 RMS 缩放投影，再逐路生成系数

head参数是FP32的 `fn[m,mD]`、一个标量scale和长度m的base。HF已将训练侧norm weight折入fn列中，`HCHead.forward`传 `norm_weight=None`，不会再乘一次。参数在推理中固定，但投影仍随当前token的主干变化。（`hc_blocks.py:SigmoidHCHeadMixin`；`hc.py:HCHead`。）

令 $r=\operatorname{vec}(R^+)$，以数学式说明：

$$q_j=\sum_{k=0}^{mD-1}\mathrm{fn}_{j,k}r_k,\qquad
Q=\sum_{k=0}^{mD-1}r_k^2,\qquad
g_j=q_j(Q/(mD)+\epsilon_{head})^{-1/2},$$
$$a^{head}_j=\sigma(s_{head}g_j+\beta_j)+\epsilon_{pre}.$$

$\epsilon_{head}$来自head norm配置，用于RMS分母；$\epsilon_{pre}$是sigmoid之后的加数。两者不是同一个操作。所有路共用 $s_{head}$，每路有自己的 $\beta_j$；各 $a_j$独立生成，不做softmax、Sinkhorn或除以系数总和。这里的scale也不是FP8量化尺度。公式给出计算对象，有限精度和归约顺序如下。

`mhc_modeling.py:mhc_head`先把fn的**输出行**补零至 `m(m+2)`，m=4时从4行补到24行，以复用子层prenorm接口；没有补token行或增加残差路。`mhc_prenorm_gemm`展平BF16主干，调用DeepGEMM，返回FP32投影分片与平方和分片。NVIDIA默认 `n_splits=16`，分的是长度mD的归约维，不是16份请求。（`mhc_modeling.py:22–69`；`mhc_ops.py:20–22,102–145`。）

TileKernels `norm_fn_cuda.py:mhc_reduce_partials_and_rmsnorm_fwd_cuda`在FP32中按split索引顺序分别求和Q与q，再乘RMS的倒数。它使用 `rms_group_size=mD`，不是每路各做一次D维RMS。head随后只取前m个有效投影，并调用 `.contiguous()`；`head_compute_mix_cuda.py`按上式生成FP32系数。补零投影行不进入系数或最终混合。

### 1.2 FP32 系数作用于 BF16 主干，混合后再转 BF16

`mhc_pre_apply_mix`分配BF16输出；TileKernels的CUDA实现把BF16主干搬到shared memory，再扩宽到FP32 fragment，系数保持FP32。每个隐藏通道的累加器从0开始，按路序0、1、…、m−1执行乘加：

$$z_d=\operatorname{BF16}\!\left(\sum_{j=0}^{m-1}a^{head}_jR^+_{j,d}\right).$$

核在FP32累加结束后，将结果复制到BF16 shared memory，再写BF16输出。它没有逐路把系数或运行中的部分和转成BF16。（`mhc_ops.py:40–56`；TileKernels `pre_apply_mix_kernel.py`、`pre_apply_mix_cuda.py:mhc_pre_apply_mix_fwd_cuda`。）

| 边界 | 源码已确认的类型与顺序 | 数值含义和未确认部分 |
| --- | --- | --- |
| 最后post → head输入 | 最后post的FP32局部结果存入BF16主干 | head已看不到post写回前丢失的低位；下面的CPU例从给定BF16边界开始 |
| 主干/参数 → prenorm投影 | BF16输入、FP32 fn；SM100使用TF32 MMA，FP32累加并保存split结果 | fn存储为FP32不等于逐乘法保留完整FP32精度；平方和另由BF16扩宽后FP32 FMA及warp归约得到 |
| 分片 → g → a | TileKernels FP32分片归约、rsqrt缩放、仿射与sigmoid，a写FP32 | 分片次序、近似函数、可能的乘加收缩会影响低位；不能从dtype推定理想实数结果 |
| a、主干 → 单路z | FP32系数与扩宽主干按路序累加，最后转BF16 | 转换位置明确；未取得编译产物来确认隐式cast指令/模式或FMA收缩，CPU转换用最近偶数参考 |
| z → output_norm | 对已经BF16的z重新做D维RMSNorm，再输出BF16 | 这是独立统计与写回，不会恢复此前被舍入掉的信息 |

SM100投影的FP32 fn对应 `CU_TENSOR_MAP_DATA_TYPE_TFLOAT32`，MMA类型是 `SM100_MMA_TF32_TS`；BF16主干扩宽写入TMEM，平方和使用 `__ffma2_rn`。本页据这些源码确认操作数/累加类型，没有模拟TF32取值、Tensor Core归约或全部特殊值。（DeepGEMM `csrc/apis/hyperconnection.hpp`；`sm100_tf32_hc_prenorm_gemm.hpp/.cuh`；`runtime_utils.hpp:aten_dtype_to_tensor_map_dtype`。）

shifted 路径则没有单独 HCHead 参数：完成最后 post 后，直接用 lazy 数据中保存的 `pre_layer_mix` 调用 `mhc_pre_apply_mix`，再做输出 norm。两种路径在源码中分开，不应重复执行 head。（`deepseek.py:forward`；`hc.py:HCHead.__init__`。）

## 2. 同一个 token 的残差收尾与输出归一化

本节区分两组教学条件：先用给定head系数的FP64参考连接后续采样；再用BF16主干和完整fn/scale/base计算head。两组参数与精度条件不同，不作设备逐位比较。

### 2.1 给定系数的 FP64 参考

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

### 2.2 从同一 post 边界的 BF16 输入，完整生成 head 系数

先将上面的 $R^+$ 数学值按最近偶数转BF16，作为本例给定的head输入；这一步不声称重现真实post核的完整计算。m=4、D=4，展平长度16。选择固定稀疏fn：每行只有一个非零项，分别为 `fn[0,0]=.5、fn[1,5]=1、fn[2,10]=-.5、fn[3,15]=2`；其余为0。再取 `scale=.5、base=[-1,0,.5,-.5]`，head norm epsilon和pre epsilon均为 `1e-6`。

```text
给定 BF16 R+：
[1.6953125,  .09375,      3.125,   .486328125]
[1.4453125, -.404296875,  3.71875, .6171875  ]
[1.1953125, -.90234375,   4.3125,  .74609375 ]
[ .9453125,-1.3984375,    4.90625, .87109375 ]

Q = 78.424064636，rho_head = sqrt(Q/16 + 1e-6) ≈ 2.213934290
q = [.84765625,-.404296875,-2.15625,1.7421875]
g = [.382873265,-.182614668,-.973944895,.786919245]
scale*g+base = [-.808563368,-.091307334,.013027552,-.106540377]
a（数学sigmoid后转FP32）≈ [.308197707,.477190018,.503257871,.473391086]
```

这次系数和约1.762037，直接说明不应擅自归一化成和为1；否则会改变head定义。fn固定后改变R仍会改变g和a，不能把这些系数当成所有token共用的参数。示例非零fn恰能由TF32表示，但计算仍未模拟设备split-K和rsqrt/sigmoid。

将FP32表示的a与给定BF16主干相乘，未舍入的加权数学参考约为 `[2.261233057,-1.280152339,7.230542795,1.232246495]`。CPU按路序、分别舍入FP32乘/加后，在输出处转BF16，得到：

```text
z_BF16 = [2.265625,-1.28125,7.21875,1.234375]
```

再取output norm weight/scale为1、其epsilon=`1e-6`，用这个已舍入z做D维RMS，BF16数学参考为 `[.58203125,-.330078125,1.859375,.318359375]`。它不替换2.1及后续采样所用的给定系数FP64条件，也没有真实词表或tokenizer含义。生产投影在SM100还要求mD为64的倍数，D=4的本例不能原样启动；本页也没有运行TileKernels或DeepGEMM。

三个独立反例帮助区分混合边界，均从给定系数开始，未重新模拟系数生成：

| 改变什么 | 一个隐藏通道的四路输入与系数 | CPU参考差异 |
| --- | --- | --- |
| 提前将系数转BF16 | 输入 `[1,-1,0,0]`，a=`[.501953125,.5,.5,.5]` | 保留FP32系数得 $2^{-9}$；先将首系数舍为.5则得0 |
| 每次加完都转BF16 | 输入 `[1,2^-9,-1,0]`，a全.5 | FP32累加后转BF16得 $2^{-10}$；中途BF16累加得0 |
| 重排FP32求和 | 输入 `[2^26,2,-2^26,0]`，a全.5 | 路序0/1/2/3得0；先相消两项大数、再加小项得1 |

这些探针的乘积可精确表示，用来隔离系数、部分和与次序的影响。正常混合核并未采用前两项错误改动；第三项说明其明确路序具有数值意义，不证明编译器可任意重排或生产模型必有同样误差。[head教学脚本](../assets/deepinfer-output-and-sampling/head-mixing-example.py)核上述数值；它的CPU数学函数、FP32操作参考和最近偶数转换不冒充编译后设备结果。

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
| fn补零、前m项切片/contiguous、scale reshape | PyTorch；F.pad和必要的contiguous会分配/复制，不做head的数值投影 |
| 最后 mHC post、投影分片归约/RMS、head sigmoid与应用混合 | TileKernels 2.1.0的自定义TileLang CUDA核 |
| head投影和平方和分片 | DeepGEMM自定义prenorm核；本页细读SM100 TF32/FP32与BF16输入路径 |
| 最终 RMSNorm | 本仓库 TileLang norm |
| 有效隐藏行选择、下一轮 embedding 查表、ZOS 输入组装 | 本仓库 TileLang gather 等算子 |
| BF16 隐藏状态 × BF16 词表权重 → FP32 logits | DeepGEMM |
| 可选 blacklist 的 index_fill、golden 的 where 等 | 普通 PyTorch 操作；本例关闭 |
| 温度、过滤、logprobs、定点随机选择 | 本仓库 TileLang fused sampler；可选 force-topk 使用 DeepSelect |
| 请求提交、停止与缓存进度记账 | C++ scheduler 与 Python 引擎/worker；不是模型张量算子 |
| Decode CUDA Graph replay | PyTorch CUDA Graph，重放已捕获的设备工作 |

[配套脚本](../assets/deepinfer-output-and-sampling/small-tensor-example.py)复用上一 MoE 算例和其 Attention 依赖，以 CPU FP64 核算最后 post、给定 head 系数后的混合、norm、选行、六词 logits、top-p/top-k/CDF 和 remap/逻辑缓存进度；另查 top-k 生效和并列顺序。没有导入上游、运行真实随机内核、tokenizer、GPU、模型或完整下一轮前向。六词表也不满足所读 fused CUDA sampler 的 `vocab_size>=32` 约束。head系数、分片归约与应用混合的NVIDIA源码已续核，完整采样内核边界、编译指令与设备结果仍未取得，不能由教学算术通过推定已验证。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮补读模型末尾/HCHead 调用、RMSNorm/词表权重与 get_logits、普通 Decode sampler/过滤 reference/所列 CUDA 抽样主线、sample 行/随机位置准备、scheduler 提交及 ZOS 输入回接。复用已归档源码与先前 mHC/Attention/MoE 解释；本页尚未研读的外部 TileKernels 设备体不补猜为已核实现，静态阅读和教学计算均不代替模型/设备验证。

- 2026-10-26 head续读：DeepInfer的 `HCHead/mhc_head/mhc_ops`、head参数声明和模型末尾调用；固定DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的prenorm API、SM100 host/设备体、tensor-map dtype转换。只核所选路径，未将SM90/Ascend、Tensor Core内部归约或编译指令等同已确认。
- TileKernels 2.1.0源码发行包，`https://pypi.org/project/tile-kernels/2.1.0/`，SHA-256 `7c35ba7d181577f669beb84e7ac763549262923719e96648cea6b0d88b2968ff`；Git commit未提供。核head_compute_mix、norm_fn分片归约与pre_apply_mix的Python入口和NVIDIA前向，以及post的BF16输出边界和torch/mhc.py对应reference；未运行上游、GPU或全部特殊值。
