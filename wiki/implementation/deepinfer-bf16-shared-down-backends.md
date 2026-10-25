---
title: DeepInfer BF16 shared down：自定义核与 cuBLASLt 分派及写回
type: implementation
tags:
  - moe
  - floating-point
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-24/cuda13-cublaslt-contract
  - raw/articles/2026-10-21/cuda13-low-precision-math
  - raw/articles/2026-10-21/cuda13-fp4-tensor-contract
updated: 2026-10-26
---

# DeepInfer BF16 shared down：自定义核与 cuBLASLt 分派及写回

BF16 shared down将SwiGLU输出乘shared权重，恢复模型宽度；传入 `out_acc` 时还要加上已有routed输出。Python入口相同，DeepGEMM却可能走自定义GEMM，也可能尝试cuBLASLt。自定义SM100核明确先将乘积转BF16，再通过TMA加入旧输出；库调用表达 `D=alpha·op(A)op(B)+beta·C`，其中op表示descriptor指定的转置等操作，不能从这一公式推定内部只有一次舍入。

这里有一个兼容性缺口：固定wrapper对BF16 A/B使用 `CUBLAS_COMPUTE_32F_FAST_TF32`，而CUDA13.0.2归档的cuBLASLt类型表未列这一组合，BF16项对应的是 `32F/32F_PEDANTIC`。因此本文区分“源码尝试分派到库”“文档支持的配置”和“已取得的设备结果”；本轮只有前两类证据，没有实际库执行结果。

固定DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、所锁DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，接[分段combine与shared out_acc](deepinfer-moe-combine-paths.md)。A5仍为source EP rank1/row3、logical expert1/3、slot0/1。当前有shared的Mega默认融合；有shared但未融合的out_acc入口仍限正确初始化后的保留分支，本文不声称实际启用了它。

## 分派先检查三个条件，不是先比较两种核的实测耗时

`layers/linear.py:apply_weight_bf16` 调用 `bf16_gemm_nt(a,b,d,c)`，没有显式传alpha或特殊epilogue。DeepGEMM默认解析为Identity，其 `get_alpha()` 返回1。非空M/N/K下，`csrc/apis/gemm.hpp:515–535` 判断：

```text
DeepGEMM deterministic == false
且 runtime.is_cublaslt_available() == true
且 resolved_epilogue.get_alpha() 有值
    → 尝试 cuBLASLt，并直接返回
否则
    → arch 9走SM90自定义核；arch 10走SM100自定义核
```

Identity与普通Alpha epilogue能提供该值，不能表达成简单线性组合的特殊epilogue默认返回空值。当前shared调用使用Identity；其他自定义epilogue可能另有参数限制，不能只按这张分派图认定全部组合合法。

**`is_cublaslt_available` 在这个pin中表示SM预算未缩减。** 实现只有 `get_num_sms()==device.get_num_sms()`，不是驱动支持查询、类型支持查询或heuristic成功检查。（`runtime/runtime.hpp:77–91`。）

DeepGEMM的deterministic布尔量默认false，由 `deep_gemm.use_deterministic_algorithms` 修改，不是自动读取PyTorch同名开关。DeepInfer worker在 `DEEPINFER_BATCH_INVARIANT` 为true时显式将它设true。分段MoE另用 `limit_num_sms` 为通信留出SM；若确实保留正数SM，就使上述可用判断变false，shared GEMM转自定义路径。EPBuffer初始化还会在通信SMS原为0时计算并回填预算，因此不能只按未初始化的0推断后端。（`heuristics/runtime.hpp:15–25`；`worker/runtime_config.py:55–69`；`parallel_utils/userbuffer.py:40–51,85–93`；`mlp.py:601–605`。）

M=0或N=0时直接返回；K=0时按C/D别名决定保留C、复制C或清零D，不发起GEMM。这些空问题不参与后端选择。（`gemm.hpp:17–52`。）

## C/D 相同地址，表示在旧 routed 输出上更新

`ReplicatedLinear.apply_weight_bf16:125–135` 接到out_acc后令 `out=out_acc`，将两者flatten为同地址/stride的二维视图。输入A为BF16 `[M,K]`，权重B为BF16 `[N,K]`，输出D与C为BF16 `[M,N]`。shared没有参数bias，返回后不走一般层的 `out += bias`。

DeepGEMM先核对C/D dtype；同地址时还核对shape与stride，保留原内容。若一般GEMM调用传了不同地址C，host先 `d.copy_(c)`，之后仍让后端读取D中的旧值。cuBLASLt wrapper不直接使用原独立C指针：它把 `d.data_ptr()` 与同一layout同时作为库C和库D。cuBLASLt §3.4.17明确允许这种C/D同地址且descriptor相同的原地形式。

这不是将旧输出清零，也不是从Python逐元素加shared。C/D别名只确定旧数据和结果位置，不确定库在什么时刻把旧C与乘积合并、如何切K或使用多少内部kernel。

## alpha/beta 与列主序参数怎样传入库

当前shared调用的alpha来自Identity，为FP32的1；beta由C是否存在决定：有out_acc取1，没有取0。wrapper没有暴露任意beta参数。它保持默认host pointer mode，将 `&alpha`、`&beta` 传给cuBLASLt，scale type为 `CUDA_R_32F`。这些BLAS系数不等于FP8/FP4量化scale，shared也不重复应用routed权重。（`smxx_cublaslt.hpp:call_cublaslt_api`；cuBLAS13.0 §3.3.9。）

即使没有out_acc，库调用也仍将D地址作为C参数；此时beta=0，旧值不参与接口定义的结果。因此不能只看C/D指针相同就判断启用了累加，还要看C的存在标志如何变成beta。

对通常行主序的 `X[M,K] @ W[N,K].T`，wrapper交换两个数据指针以使用默认列主序：

| 库参数 | 实际地址与解释 |
| --- | --- |
| A | 原W，列主序视作 `[K,N]`，`transA=T` |
| B | 原X，列主序视作 `[K,M]`，`transB=N` |
| C、D | 原输出，同地址，列主序视作 `[N,M]` |
| 结果 | `W @ X.T + C.T`，即所需输出的转置视图 |

行stride作为对应列主序leading dimension传入；这不要求实际转置/复制输入。小例子 `X=[1,2]、W=[[3,4],[5,6]]、C=[10,20]`，乘积 `[11,17]`，alpha=1/beta=1时结果 `[21,37]`。若一般接口指定alpha=2，结果第一维为 `2×11+10=32`，不能算成 `2×(11+10)=42`；alpha只缩放乘积。当前shared入口没有传这个非1的alpha。

## 源码能确认库请求，尚不能确认这个 BF16 请求成功

未使用block scale的调用创建：

```text
computeType = CUBLAS_COMPUTE_32F_FAST_TF32
scaleType   = CUDA_R_32F
A/B/C/D type = CUDA_R_16BF（本shared分支）
alpha/beta = 1/1（有out_acc）
```

CUDA13.0.2归档cuBLAS13.0 §3.4.17的regular-layout表1将BF16列在 `CUBLAS_COMPUTE_32F/32F_PEDANTIC` 下，FAST_TF32对应的是FP32矩阵行；原HTML rowspan已核。文档将普通32F定义为至少32位计算和中间存储。由此不能把pin中的FAST_TF32请求称为文档已支持的BF16 FP32计算配置，也不能仅凭枚举名断言BF16被转为TF32。

这是静态兼容性疑点，不是已测出的失败。实际安装库版本、descriptor创建/heuristic返回和动态行为尚未取得；不能断言在所有版本一定报错，也不能把某个可能接受该请求的实现行为写成公开保证。

wrapper给每个CUDA stream准备16MiB workspace（或测试选项下每次重新分配），设置SM目标数，只请求一个heuristic。reduction mask仅允许 `NONE|COMPUTE_TYPE`；按文档定义，后者是workspace中以compute type保存部分和并另行归约，不代表已经选中了split-K。源码没有读取最终算法的split-K配置或记录内部指令。（`runtime/runtime.hpp:25–74`；`smxx_cublaslt.hpp:77–120`；cuBLAS13.0 §3.3.13/3.3.25/3.4.22。）

查询与执行还要分开检查，不能把“返回一个候选”当作这条库路径已运行成功：

| 检查位置 | 当前wrapper做了什么 | 可以据此确认什么 |
| --- | --- | --- |
| `cublasLtMatmulAlgoGetHeuristic` 返回码 | 要求 `CUBLAS_STATUS_SUCCESS` | 查询API成功；尚未确认每个候选的状态 |
| 返回数量与候选 `state` | 断言数量为1，随后直接使用 `heuristic.algo`；未显式检查 `heuristic.state` | 数量检查不能替代候选状态检查。文档要求 `state==CUBLAS_STATUS_SUCCESS` 后，候选其他字段才有效 |
| `cublasLtMatmul` 返回码 | 同样检查API状态，将工作提交到PyTorch当前CUDA stream | 可检查这次调用报告的错误；wrapper没有显式等待stream完成或读取D，仍缺实际设备完成及数值结果 |

候选的 `state` 是heuristic结果结构体中的字段，不是上一个API调用的返回码。没有显式检查它是本pin的检查缺口，不证明实际返回过无效候选，也不能据此推断已发生错误计算。（`smxx_cublaslt.hpp:88–112`；cuBLAS13.0 §3.3.10/3.4.17/3.4.22。）

**失败后没有自动改走自定义核。** 库API非success通过 `DG_CUBLASLT_CHECK` 抛异常；没有返回一个heuristic则触发 `DG_HOST_ASSERT`。这条host分支没有catch再重试，也没有全算法实测搜索。因此分派条件成立、查询成功、候选有效、调用成功和设备完成要分别记录。

## TMA 路径明确先舍入乘积；库接口没有给出相同边界

自定义SM100 BF16核使用FP32 TMEM，Identity epilogue按最近偶数把乘积z转BF16，随后由 `SM90_TMA_REDUCE_ADD_2D` 加入BF16 C；有C时 `with_accumulation=True`。普通与swap-AB的store epilogue都有这个顺序。（`sm100_bf16_gemm.cuh:355–410`；`sm100_store_cd.cuh:157–182`；`sm100_store_cd_swap_ab.cuh:154–201`。）

下式的z32是给定的shared FP32累加器值，Rb/R32分别表示舍入到BF16/FP32的最近偶数值，T_B表示原生BF16 TMA加法：

```text
已核自定义核：   product_bf16 = Rb(z32)
                D = T_B(C_bf16, product_bf16)
库的接口公式：   D = alpha·op(A)op(B) + beta·C，输出dtype为BF16
教学晚舍入参考： D_ref = Rb(R32(z32 + float(C_bf16)))
```

最后一行只是用来隔离提前舍入的参考，**不是当前pin cuBLASLt的实测或保证**。即使改用文档支持的32F配置，内部归约顺序、C加入时机、部分和、指令舍入也要结合实际算法确认；不能从FP32 compute和BF16 output推导成单个理想FP32点积后只转一次。

独立两通道探针可由BF16输入构成：`A=[1,2^-9]、B=[1,1]、C=-1`，精确点积 `z=1.001953125`，FP32可精确表示。自定义核先Rb(z)=1，最终1+(-1)=0；教学晚舍入参考先相消，得到 `2^-9=.001953125`。该探针的最后TMA相加恰为0，不依赖其最终中点规则；未测试原生TMA的全部特殊值/舍入行为。

## 同一个 A5 改用 BF16 中间表示后怎样续算

这一节让shared和两条routed分支都改用BF16中间输入：分别将同一A5给定的SwiGLU/加权CPU参考直接转BF16，不经过上一轮FP8转换/恢复。其余gate/up、clamp、路由权重与down矩阵不变；给定累加器/CPU exp也仍不是设备MMA读数。

| 分支 | BF16中间输入 | 两通道短点积后转BF16的贡献 |
| --- | --- | --- |
| shared | `[.310546875,-.376953125]` | `[.310546875,-.376953125,0,-.06640625]` |
| expert1 | `[.73046875,-.134765625]` | `[.73046875,-.134765625,.59375,.8671875]` |
| expert3 | `[-1.7578125,-.28515625]` | `[-2.046875,-1.46875,1.7578125,-.28515625]` |

本轮短点积的FP32参考可精确表示，但expert1/3写BF16时已有部分低位丢失。先合routed并转BF16，得到out_acc旧值：

```text
C = [-1.3125,-1.6015625,2.34375,.58203125]
```

shared短点积恰可由BF16表示，所以本A5中，自定义TMA的BF16 RN教学参考与晚舍入FP32参考同为 `[-1,-1.9765625,2.34375,.515625]`，没有在shared乘积转换处触发新差异。融合Mega的教学参考则为 `[-1.0078125,-1.984375,2.34375,.515625]`，此处差异来自routed子和先BF16与shared加入次序；不能把它归因于cuBLASLt。TMA有限正常值参考与原生执行、数学参考与库算法分开记录。

## 执行分工与下一项核验

| 环节 | 已核执行者与限制 |
| --- | --- |
| 参数/张量、flatten/stride、out_acc别名 | Python/PyTorch；本shared没有额外参数bias加法 |
| 分派、descriptor、alpha/beta、heuristic与异常 | DeepGEMM C++ wrapper调用CUDA/cuBLASLt API |
| 自定义BF16点积、转换和TMA写回 | DeepGEMM CUDA核与Tensor Core/TMA硬件；静态核读，未运行 |
| cuBLASLt算法与指令 | NVIDIA库内部；本次未确认请求接受、算法身份或实际设备值 |

[CPU教学脚本](../assets/deepinfer-bf16-shared-down-backends/small-token-example.py)核分派条件真值表、BF16 A5续算、C/D别名/独立C预复制、列主序交换及alpha/beta算术和独立提前舍入探针。不启动PyTorch、DeepGEMM或cuBLASLt，不把接口算术参考命名为库输出。

后续优先在目标安装版本上确认BF16类型组合的descriptor/heuristic状态，分别记录查询返回码、候选数量及 `state`、matmul返回码与stream完成结果，并记录实际SM预算、DeepGEMM deterministic和算法配置；若请求可运行，再采shared乘积、旧C及D，对照自定义核。当前没有GPU/模型/性能验证，A100参考环境也不能替代本页SM100 TMA路径。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepGEMM随pin `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。2026-10-24续核shared调用、BF16 ReplicatedLinear、worker开关/SM预留、GEMM分派与early_return、epilogue解析、runtime/workspace、cuBLASLt wrapper及异常、SM100 BF16 store主线；2026-10-26续核Python调用、分派/异常、单候选未显式检查state及当前stream提交边界。未运行上游或库。
- NVIDIA CUDA13.0.2归档cuBLAS13.0，`https://docs.nvidia.com/cuda/archive/13.0.2/cublas/index.html`；2026-10-24保存完整HTML，定向核compute/类型表原rowspan、C/D原地、pointer mode/布局、reduction preference与heuristic规则，2026-10-26续核§3.3.10候选state与§3.4.22查询成功的区别，以及§3.4.17的stream提交契约；未通读全册或取得库二进制。
- 复用CUDA13.0.2归档Math API13.0 BF16 conversion，`https://docs.nvidia.com/cuda/archive/13.0.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html`；PTX ISA9.0 `https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html`。沿用已保存转换/扩宽与tensor reduce类型契约，未新增原件或声称原生逐位验证。
