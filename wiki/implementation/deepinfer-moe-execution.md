---
title: DeepInfer MoE：路由分数、专家分发、SwiGLU 与回源合并
type: implementation
tags:
  - moe
  - routing
  - expert-parallelism
  - fp8
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-24
---

# DeepInfer MoE：路由分数、专家分发、SwiGLU 与回源合并

MoE 接收 FFN 前 mHC 生成的单路输入，为每个 token 选择少数 routed 专家，将输入送到持有专家参数的 rank，计算并回收各专家贡献，再加 shared 专家输出。路由决定“哪些函数以及各占多少权重”，dispatch/combine 保持“这些贡献属于哪个原 token”，专家本身则执行带 SwiGLU 的两次线性投影。

本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，沿 NVIDIA、Decode、CP=1、有效文本 token、非随机路由解释。先展开源码中显式的 DeepEP dispatch/grouped GEMM/combine 路径，再说明满足 NVL 域等条件时的 Mega MoE；不把分段路径说成当前 NVIDIA 唯一执行方式。模型配置和路由参数仍由 checkpoint 决定，本轮未取得或运行权重。

本页 `mlp.py`、`moe.py` 位于 `models/v4_modules/`。路由公式补读父 pin DeepGEMM 的生产 Mega gate，专家激活语义对照其随附 baseline 和 SM100 Mega MoE epilogue；DeepEP 核对固定版本 Python 接口和 handle 主线。外部 TileKernels 的生产设备体未取得，不声称其与示例或 Mega 分支逐位等价。

[CP、Attention DP与EP衔接](deepinfer-parallel-group-handoff.md)将这里的单token数学放回四rank执行：Prefill本地行直接进入FFN mHC/MoE，专家按源EP rank/本地行/slot回源；Decode的CP副本分别返回，不再次相加。该页补NORMAL阶段投票/placeholder及Mega设备体的source metadata、远端pull和写回局部，未宣称完整融合流水已核。

```mermaid
flowchart TD
    A[Attention 输出] --> H[FFN 前 mHC]
    H -->|BF16| R[Router：选择专家并计算权重]
    H -->|FP8 tuple 或 BF16| D[Dispatch：送到专家所在 rank]
    R -->|物理专家 ID 与权重| D
    D --> L1[按专家分组的第一 GEMM]
    L1 --> S[SwiGLU / 乘路由权重 / 可选量化]
    S --> L2[第二 GEMM]
    L2 --> C[Combine：回源求和]
    H --> SH[Shared MLP]
    SH --> C
    C --> Y[MoE 输出交给下一次 mHC]
```

## 1. Attention 输出先经过 mHC，才进入 MoE

[Attention 算例](deepinfer-attention-execution.md)给出的输出是 `[M,D]`，它不是直接送给 gate 的输入。Decoder 先调用 `ffn_norm_forward`：按 Attention 保存的 post/残差混合系数更新多路主干，再按 FFN pre 系数混合并归一化，得到 BF16 `[M,D]` 和可选 FP8 tuple。MoE 不处理整个 `[M,m,D]` 残差，也不因为有多路主干而执行多次路由。（`decoder_layer.py:forward`；`hc.py:ffn_norm_forward`；系数含义见[mHC 多路残差](../fundamentals/operators/mhc-residual-mixing.md)。）

沿同一个教学 token，复用上一节未截断的 Attention 输出，显示到六位为：

```text
A = [1.898331,1.181758,3.080089,0.716574]
```

上一算例未指定残差状态和 FFN 的 mHC 参数，这里补一组教学值：四路旧主干均为 `[1,0,1,0]`，Attention post 系数均为 0.5、残差混合矩阵元素均为 0.25；FFN pre 系数均为 0.25，norm 权重为 1、eps=0。常量系数可由 fn=0、对应 pre/post base=`-ln3`、post multiplier=2、残差 logits=0 和零 epsilon 得到；这些不是 checkpoint 参数。

每路更新成 `[1,0,1,0]+0.5A`，pre 混合后仍为此向量：

```text
归一化前：[1.949166,0.590879,2.540044,0.358287]
MoE 输入 x：[1.190166,0.360792,1.550959,0.218771]
```

gate 读取这份输入的 BF16 表示；专家低精度 GEMM 使用对应 FP8 tuple。教学计算保留 FP64，不模拟 BF16/FP8 舍入。Mega MoE 开启时，前面的 mHC/norm 还可直接把 FP8 输入和 scale 写入 `sym_buffer`，避免再次复制。（`mlp.py:fused_norm_cast_kwargs/mega_moe_forward`。）

## 2. 用修正分数选择，用原分数赋权

设 logical routed 专家数为 $E$，每 token 选 $K$ 个，路由权重矩阵为 $W_R[E,D]$。当前配置断言 `sqrtsoftplus`、`noaux_tc`、`norm_topk_prob=True`。在正常有限值、非随机路由路径中：

$$
z_e=xW_{R,e}^T,\qquad s_e=\sqrt{\operatorname{softplus}(z_e)}
=\sqrt{\log(1+\exp z_e)},
$$

$$
\mathcal J=\operatorname{TopK}_e(s_e+b_e),\qquad
g_e=\rho\frac{s_e}{\sum_{j\in\mathcal J}s_j+10^{-20}},\quad e\in\mathcal J.
$$

$b_e$ 是 correction bias，只改变选集，不进入最终权重的分子/分母；$\rho$ 是 `routed_scaling_factor`，已经折入 `topk_weights`。因此权重和约为 $\rho$，不一定为 1，也不应在合并后再乘一次 $\rho$。`sqrtsoftplus` 不等于 softmax 或 sigmoid，不能套用 V2/V3 的路由分数。所读设备实现对 `z>20` 用 `z` 近似 softplus；本例 logits 均低于此阈值。（`moe.py:TopKGate`；`mlp.py:gate_forward`；父 pin DeepGEMM `csrc/apis/mega_gate.hpp`、`epilogue/sm100_mega_gate.cuh:sqrt_softplus/store_topk_token` 及 `impls/sm100_bf16_mega_gate.cuh` 的 unbiased/biased 分流。）

NVIDIA 路径直接调用 `deep_gemm.bf16_mega_gate(x_bf16,W_R,...)`，融合 BF16 gate GEMM 和路由，输出专家 ID 的 int64 `[M,K]` 与 FP32 权重 `[M,K]`。非 Mega gate 分支才先由 `ReplicatedLinear` 生成 FP32 logits，再调用 TileKernels `moe_topk_gate`。`nn.Module` 包装不表示这里调用普通 `torch.topk`。（`mlp.py:__init__/gate_forward`。）

例子取 $E=4,K=2,\rho=1.5$。令投影产生下列 logits，使原分数恰好为 0.5、1、1.5、2；配套脚本给出完整无 bias 的 $W_R$ 构造。

| 专家 | logit $z$ | 原分数 $s$ | correction bias | 用于选择的 $s+b$ |
| --- | ---: | ---: | ---: | ---: |
| 0 | -1.258692 | 0.5 | 0 | 0.5 |
| 1 | 0.541325 | 1 | 1.25 | 2.25 |
| 2 | 2.138622 | 1.5 | -0.5 | 1 |
| 3 | 3.981515 | 2 | 0 | 2 |

选中专家 1、3；不加 bias 时会选 3、2。最后取原分数 1、2 归一化并缩放：`g_1=1.5×1/3=0.5`，`g_3=1.5×2/3=1`，而不是对 2.25 和 2 再归一化。

此调用还传入 `valid_token_mask`、图像 token 的独立 bias、随机路由控制和 EPLB 映射。图像 mask 选择相应 bias；性能分析用强制随机/不均衡选项会改变路由，不能拿这类模式的输出解释正常模型决策。本例不启用它们。

## 3. 从模型专家到物理位置，再形成专家输入行

gate 先选择模型中的 logical 专家；存在冗余副本时，从 `logical_to_physical_map` 为每个逻辑专家选一个 physical slot。所读 Mega gate 使用 source EP rank、token 行号和副本数选择副本，不把所有副本都加入 top-k。其局部规则为 `duplicate=(ep_rank+token_row*23333)%logical_count[e]`，然后查物理映射。副本数和映射怎样根据历史计数重算、权重与 scale 怎样迁移后再切换，由[EPLB 专家迁移](deepinfer-eplb-expert-migration.md)承接；该页复用本例逻辑选择和专家输出，另给六槽冗余布局。（`sm100_mega_gate.cuh:store_topk_token`。）

物理专家均分到 EP ranks。令每 rank 持有 $L$ 个 physical 专家，则 `owner=physical//L`，`local=physical%L`。例子采用 identity 映射、无冗余，4 专家放在 2 个 rank：

| 源 token | 选中专家 | owner | local 参数位置 | 携带权重 |
| --- | ---: | ---: | ---: | ---: |
| rank 0 / row 0 | 1 | rank 0 | 1 | 0.5 |
| rank 0 / row 0 | 3 | rank 1 | 1 | 1 |

两个 local ID 都是 1，但它们位于不同 rank，对应不同专家参数。源 token 为两个专家各形成一项计算任务；dispatch 发送输入及其 scale、专家/权重和回源信息，不把专家权重矩阵随 token 一起发送。

`mlp.py:dispatch` 调用 DeepEP `EPBuffer.dispatch(...,do_expand=True,expert_alignment=...,defer_epilogue=True)`。接收侧按本地专家展开输入行，并保留对应权重。`handle.psum_num_recv_tokens_per_expert` 给 grouped GEMM 提供专家分段边界，handle 同时保存 source metadata、原 top-k 和其他回源信息。此路径不是在 Python 中逐个 token 发消息或逐个专家循环计算。（父 pin DeepEP `deep_ep/buffers/ep.py:dispatch/finalize_dispatch`。）

例子每个 rank 的两个专家有效行数均为 `[0,1]`。若教学对齐量取 4，物理段长是 `[0,4]`、psum 为 `[0,4]`，其中只有一行是当前有效任务；真实对齐量由库决定。实际接收缓冲容量 $N$ 可以包含 padding、其他源 rank 的任务和容量预留，不能一律写成当前 rank 的 $M K$；padding 也不保证清零。padding 不应成为额外的模型贡献。

`current_stream_wait()` 让结果对当前计算流可用，并执行该接口延后的 epilogue；在本页 Decode 调用中未请求 CPU 收包计数同步。不能把 event 等待一概等同于 `.cpu()`。Prefill 的 `do_cpu_sync` 条件另由调用端控制。

## 4. 专家执行两次 GEMM，中间做 clamped SwiGLU 和一次路由加权

令专家中间宽度为 $F$，第一投影 $W_{1,e}[2F,D]$，第二投影 $W_{2,e}[D,F]$。分段路径的第一 GEMM 输出BF16 `[N,2F]`，拆成激活的 gate 分支 $a$ 和 up 分支 $u$；Mega路径先在TMEM得到FP32累加器，再在融合epilogue寄存器内舍入gate/up为BF16，不先物化完整BF16中间矩阵。**这个 gate 是专家内部非线性分支，和选择专家的 router 是不同对象。**

无 clamp 时 SwiGLU 为 `SiLU(a)*u`，其中 `SiLU(a)=a/(1+exp(-a))`。若 clamp 阈值为 $c$，所读设备体采用不对称限幅：

$$a'=\min(a,c),\qquad u'=\operatorname{clip}(u,-c,c),$$

$$h_e=\operatorname{SiLU}(a')\odot u',\qquad
\tilde h_e=g_e h_e,\qquad v_e=\tilde h_e W_{2,e}^T.$$

gate 分支仅限上界，不能对称裁到 `[-c,c]`。路由权重乘在 SwiGLU 结果上，低精度路径再对这个加权结果量化并进入第二 GEMM。忽略舍入且 down 投影无 bias 时，等价于 $v_e=g_e f_e(x)$；但真实实现中的量化、舍入次序不能任意交换。尤其不能把 $g_e$ 提前乘到专家输入上，因为非线性一般不满足 $f_e(g_ex)=g_ef_e(x)$。

分段生产代码调用 `swiglu_forward_and_per_token_cast(...,topk_weights=dispatched_topk_weights,clamp_value=...)`。上述数值语义与 clamp 对照的是父 pin DeepGEMM 的 `third-party/tilelang_ops/swiglu_apply_weight_to_fp8.py`、`tests/test_mega_moe.py` baseline，以及 `impls/sm100_fp8_fp4_mega_moe.cuh` 的第一 GEMM epilogue：BF16 gate/up、clamp、SiLU/up、乘 top-k 权重，再归约 amax/量化。没有把这份 baseline 冒充未读取的外部 TileKernels 设备体。

两次分组 GEMM 由 DeepGEMM 完成：低精度路径为 `m_grouped_fp8_fp4_gemm_nt_contiguous`，BF16 路径为 `m_grouped_bf16_gemm_nt_contiguous`，使用 psum layout 选中相应专家参数。输入可为 FP8 tuple，权重按配置为 FP4/FP8；第二 GEMM 的输出为 BF16 `[N,D]`。`torch.empty` 只负责分配，`isinstance` 和引用清理不执行专家数学计算。（`mlp.py:_grouped_gemm/routed_experts_forward`。）

### 4.1 两个专家的具体数值

取 $D=4,F=2,c=2$。使用第 1 节的 $x$，选择无 bias 的第一投影，使两个专家分别得到：

| 专家 | raw gate | raw up | clamp 后 gate | clamp 后 up | SwiGLU |
| --- | --- | --- | --- | --- | --- |
| 1 | `[1,-1]` | `[2,1]` | `[1,-1]` | `[2,1]` | `[1.462117,-0.268941]` |
| 3 | `[3,-3]` | `[-1,4]` | `[2,-3]` | `[-1,2]` | `[-1.761594,-0.284555]` |

专家 3 的 `-3` 保留，说明 gate 没有对称裁剪。专家 1 乘 0.5 后中间向量为 `[0.731059,-0.134471]`；专家 3 权重为 1，向量不变。取：

```text
W2_1 = [[1,0], [0,1], [1,1], [1,-1]]
W2_3 = [[1,1], [1,-1], [-1,0], [0,1]]
```

第二 GEMM 输出已经包含路由权重：

```text
专家 1：[ 0.731059,-0.134471,0.596588, 0.865529]
专家 3：[-2.046149,-1.477039,1.761594,-0.284555]
```

这些参数由脚本的 `projection_for(x,target)` 明确定义为 `outer(target,x)/(x·x)`，满足 `x @ W.T = target`；选好后固定。它让读者能核算每步，不表示真实专家会输出这些人为指定的中间值。

## 5. Combine 回源求和，shared 专家独立加入

分段路径调用 `EPBuffer.combine(x=moe_out_hidden,handle=handle,bias=shared_out,...)`，没有再传 `topk_weights`。两个专家的输出已加权，combine 根据 handle 回到源 rank、原 token 行并归约；不能按接收行顺序猜原 token，也不能再次乘 gate 或 routed scaling。（`mlp.py:combine/forward`；父 pin DeepEP `deep_ep/buffers/ep.py:combine`。）

例子两个结果无论先后返回，都属于 rank 0 / row 0，求和为：

```text
routed_sum = [-1.315091,-1.611510,2.358182,0.580974]
```

shared 专家接收同一个原始 MoE 输入 $x$，执行另一组 GEMM/SwiGLU/GEMM，不参加 routed top-k，也不乘 routed gate。`n_shared_experts` 可沿中间宽度拼成一个 shared MLP 参数容器，而非逐个创建 Python 子模块。例子取一个 shared 专家，第一投影 gate=`[0.5,-0.5]`、up=`[1,2]`，第二投影为 `[[1,0],[0,1],[0,0],[1,1]]`，得到：

```text
shared_output = [0.311230,-0.377541,0,-0.066311]
MoE output    = [-1.003861,-1.989050,2.358182,0.514663]
```

输出恢复 `[M,D]`，这里只相加专家贡献，不额外加回 MoE 输入 $x$。Decoder 返回该输出及 lazy 残差数据，下一层 mHC 或模型末尾才按已保存的 MoE post 系数接回主干。若是最后一层，继续沿[最终输出与采样](deepinfer-output-and-sampling.md)完成 head mixing、词表预测与下一轮输入。（`moe.py:ReplicatedSharedExpert`；`mlp.py:shared_forward/forward`；[模型实现中的层末返回](deepseek-v41-model-implementation.md)。）

完整[CPU FP64 教学脚本](../assets/deepinfer-moe-execution/small-tensor-example.py)复用 Attention 脚本的全精度输出，再给定本轮 mHC/专家参数；检查选择偏置与输出权重分离、权重和为 $\rho$、rank/local 编号、乱序回源、不对称 clamp、单次加权和 shared 求和。脚本没有执行真实 collective、checkpoint、量化/packing 或设备内核。[SwiGLU数值边界](deepinfer-mega-moe-swiglu-numerics.md)沿同一A5另核FP32→BF16、clamp、FP32近似/乘法与FP8再量化，并用给定累加器参考区分各阶段；其教学输出不替换这里的FP64参考，也不代表真实模型结果。[GEMM2与combine数值](deepinfer-mega-moe-down-combine-numerics.md)继续核down如何放大/抵消这些误差、专家落BF16 slot、shared/routed固定顺序FP32累加与最终BF16；该顺序限融合shared的Mega分支。[分段DeepEP与shared out_acc](deepinfer-moe-combine-paths.md)另核允许多次归约时的owner/域BF16部分和、shared作为最终bias的顺序，以及保留out_acc分支的初始化限制和后端差异。[BF16 shared down后端](deepinfer-bf16-shared-down-backends.md)续核SM预算/deterministic分派、C/D别名和alpha/beta，并区分库请求、文档未列的BF16/FAST_TF32组合及未验证库结果。

## 6. Mega MoE 将通信和专家计算放入融合入口

`use_mega_moe` 要求所支持的乘法组合和 EP group 位于允许的 NVL 域等条件；当前支持组合为 FP8×FP4、FP8×FP8、BF16×BF16。实际设备还要满足对应库内核条件，不从 Python 分支推导 A100 或任意互联兼容性。（`mlp.py:__init__`。）

满足条件时，`forward` 不执行上面四次显式 Python 阶段调用，而进入：

1. gate 将 physical top-k 和权重直接写到 `sym_buffer`。
2. FP8 路径断言输入/scale 已在预定地址；BF16 路径复制输入至该缓冲。
3. 调用 `deep_gemm.fp8_fp4_mega_moe` 或 `bf16_mega_moe`，直接写出 BF16 `[M,D]`。构造时有 shared 专家则设置融合，并转换参数布局、传入 shared 权重；代码另保留非融合 shared 的累加分支。

这种执行仍需把 token 送到对应专家并回收贡献，只是库内负责通信/计算协作，不经过 Python `EPBuffer.dispatch/combine` 的同一套调用。上面的 SM100 epilogue 局部核对了激活与加权次序；[Mega ring与流水](deepinfer-mega-moe-pipeline.md)进一步核所选BF16体的两种ring释放、部分K块ready、局部stage/TMEM握手、写回grid标记和跨launch清理，FP8信号/scale的对应局部由该页登记；[shared/routed与FP8资源](deepinfer-mega-moe-shared-fp8-resources.md)续核shared提前/尾部发布、packed UE8M0跨布局搬运与重算，以及不同store tile如何影响TMA stage数。[FP4权重契约](deepinfer-mega-moe-fp4-weight-contract.md)继续解释int8容器、TMA的16值/8B padding、E2M1 descriptor和SMEM/完成计数的不同字节账。静态主线不等于全部设备组合或性能验证。（`mlp.py:post_load_weights/fused_norm_cast_kwargs/mega_moe_forward`。）

## 7. PyTorch 与专用算子的实际分工

| 工作 | 此固定版本的执行者 |
| --- | --- |
| 模块/参数容器、配置分支、shape、输出分配、handle 对象和引用管理 | PyTorch/Python |
| 参数加载时 view/transpose/contiguous/clone、必要输入 copy | 普通 PyTorch；复制和布局变换可能执行设备工作 |
| BF16 gate 投影、sqrtsoftplus、bias 选集、原分数归一化和 physical 映射 | NVIDIA 的 DeepGEMM Mega gate；另有 DeepGEMM 投影＋TileKernels gate 分支 |
| 专家输入分发、展开及回源归约 | 分段路径的 DeepEP；Mega 路径在 DeepGEMM 融合入口内部组织 |
| 两次 grouped GEMM | DeepGEMM |
| 分段 SwiGLU、权重应用与量化 | 外部 TileKernels 调用；本页另读随附 baseline 和 Mega 设备局部核对数值语义 |
| shared MLP | DeepGEMM 投影＋SwiGLU 专用调用，或 Mega 内融合 |
| 整体 MoE 融合 | DeepGEMM Mega MoE |

所以“模型用 PyTorch 实现”描述模块、参数和张量组织；主要 MoE 计算与通信由专用库承担，仍保留 PyTorch 的分配、复制及布局操作。其他框架的加权位置可能不同，例如[所选 SGLang/vLLM 专家并行路径](moe-expert-parallel-execution.md)将 routed scaling 留在通信返回后；不能把其顺序照搬到本页已将 scaling 纳入 gate 的实现。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。复用已保存父仓库和所锁子模块：本轮补读 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d` 的 Mega gate/所列 SwiGLU baseline/SM100 Mega MoE epilogue，以及 DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509` 的 EPBuffer/handle 接口主线。静态核读与 CPU 教学算术分别说明；未运行模型、GPU 或通信/性能测试。EPLB 所选周期重排及两条权重迁移路径由续页登记；完整设备同步内部、其余跨阶段组合和外部 TileKernels 设备体仍未全核。
