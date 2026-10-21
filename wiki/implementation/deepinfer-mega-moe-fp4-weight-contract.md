---
title: DeepInfer Mega MoE：FP4 权重的打包、TMA padding 与 MMA 数值契约
type: implementation
tags:
  - moe
  - fp4
  - kernels
  - data-format
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-21/cuda13-fp4-tensor-contract
updated: 2026-10-21
---

# DeepInfer Mega MoE：FP4 权重的打包、TMA padding 与 MMA 数值契约

所选 SM100 Mega MoE 的 routed 权重在全局内存中沿 K 两个 E2M1 值打包为一个字节。TMA 载入后，每16个 FP4 的8字节载荷后留8字节 padding，满足 `.kind::mxf8f6f4` 的 SMEM 输入布局；MMA 仍按 E2M1 数值和独立的 UE8M0 scale 计算。因此，**1字节/逻辑元素是该 SMEM 布局的平均占用，不是每个 FP4 转成一个 FP8，也不是每字节低四位各放一个 FP4**。TMA 负责这里的格式扩展，内核没有另跑逐元素 CUDA 解包循环。

本文续接[shared/FP8 与 stage 预算](deepinfer-mega-moe-shared-fp8-resources.md)和[MoE 路由执行](deepinfer-moe-execution.md)。固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、随父 pin 的 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，并以 CUDA 13.0.2 归档中的 PTX ISA 9.0/Driver 文档核对指令契约。结论限定这条 mixed FP8×FP4、shared FP8 的 Mega 路径；其他指令族可采用不同 FP4 SMEM 布局。

## 从 checkpoint 到运行时参数：dtype 是容器，FP4 是位解释

沿前例请求 A 的 A5：source EP rank1/row3，routed 专家1、3在 owner1、3计算。权重已在 owner 的本地参数中；dispatch 搬 A5 的激活、scale、路由权重和身份，不为每个 token 传一套专家权重。下面聚焦 owner 的一次 L1 权重 tile，L2 down 权重遵守相同打包和类型规则。

真实 HF loader `_load_experts` 接受已打包的权重及配对的 UE8M0 scale。L1 按专家拼接 w1/w3，L2 使用 w2；权重 `copy_` 到 runtime `int8 [E,N,K/2]`，scale 以 `view(param.sf.dtype)` 重解释后复制，不先反量化再重新量化。`mxfp4=True` 让它跳过普通 FP8 scale 转换。`process_moe_weight` 中调用 TileKernels `per_token_cast(...,"e2m1",32,...)` 的合成参数分支不能当成真实 HF 加载必经步骤。（`hugging_face/weights.py:_load_experts`；`v4_modules/mlp.py:process_moe_weight/__init__`。）

在 DeepGEMM，`kPackedFP4=torch::kInt8`。某字节 b 解出顺序为 `b&0xf`、`(b>>4)&0xf`，即偶数 K 值在低 nibble、奇数在高 nibble；int8 的符号仅改变字节显示方式。E2M1 的非负幅值为 `[0,0.5,1,1.5,2,3,4,6]`，另有符号位，故 `0x72` 表示 `[1,6]`，不表示整数114的乘法。（`csrc/utils/math.hpp`；`deep_gemm/utils/math.py:per_token_cast_to_fp4/cast_back_from_fp4`。）

一处来源细节需要保留：随 pin CUTLASS `float_subbyte.h` 的 E2M1 注释列举值时多写了5。实际 `exmy_base.h` 的4位、2 exponent、1 mantissa、无 NaN/Inf 编码及 DeepGEMM 的数值表均只有上述8个非负幅值，5不是可表示值。code8可携带负零；DeepGEMM 的教学 cast-back helper 将它还原为数值0，本页不据符号位推断设备累加结果的零符号。

每个输出行、每32个 K 元素共享一个 UE8M0 exponent e，scale 为 `2^(e-127)`；四个 exponent 打包成 int32。因此逻辑权重是：

$$\widehat W_{e,n,k}=decode_{E2M1}(code_{e,n,k})\,2^{s^W_{e,n,\lfloor k/32\rfloor}-127}.$$

进入 Mega 前，`transform_weights_for_mega_moe` 对 L1 权重和 SF 同步做 gate8/up8 交错，对 L1/L2 SF 做 UTCCP 的4×32行重排。移动权重行却不移动对应 SF，会把正确 nibble 乘上别的行的 scale。这里使用普通 PyTorch 的 reshape/transpose/stack/copy/clone，不更改四位数值。（`mega/__init__.py:_interleave_weights/_transpose_sf_for_utccp/transform_weights_for_mega_moe`；`mlp.py:_convert_mega_moe_weight`。）

## tensor map 同时描述逻辑元素数和压缩字节步长

host 对 routed int8 权重选择 `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`，并把编译类型选为 `cutlass::detail::float_e2m1_unpacksmem_t`。两者由同一 FP4 分支决定：前者规定搬运布局，后者规定 SMEM/MMA 的类型和寻址。`check_weights_layout_3d` 将最后一个存储维乘2恢复逻辑 K，`make_tma_weights_3d_desc` 也把末维扩为逻辑 K，但传给 Driver 的 outer strides 仍是压缩 GMEM 的字节距离。（`csrc/utils/layout.hpp:get_logical_shape/check_weights_layout_3d`；`csrc/jit_kernels/impls/runtime_utils.hpp:to_string/aten_dtype_to_tensor_map_dtype/make_tma_weights_3d_desc/make_tma_4d_desc`。）

例如一个 owner 的一个专家取 N=256、K=128，参数为 `int8 [1,256,64]`。若 locality domains 为2，非 localized 连续参数可描述为：

| 项目 | 值 | 单位 |
| --- | --- | --- |
| tensor map global dims | `(128,128,2,1)`，即 K/N-per-domain/domains/experts | 逻辑元素或对应轴计数 |
| outer strides | `(64,8192,16384)` | GMEM 字节 |
| tile box | `(128,128,1,1)` | 逻辑元素或轴计数 |
| swizzle | 128B | SMEM bank 布局 |

第 n 行、第 k 个值先定位 `expert*16384+domain*8192+local_n*64+floor(k/2)` 字节，再选高/低 nibble。把 globalDim 的 K 写成64会丢掉一半逻辑元素；把行 stride 写成128则会跳过真实压缩行。localized 参数另有 domain 轴和物理 stride，host 使用实际 Tensor stride，不可强制套用这个连续例子。

CUDA 13.0.2 Driver 规定 ALIGN16B 的 globalAddress 和 outer strides 为32B对齐，globalDim[0] 为128的倍数，boxDim[0] 为128；packed globalDim 以四位值的数量计。DeepGEMM helper 的通用16B断言不放宽 Driver 的32B要求，最终 tensor map 仍须满足对应类型契约。给定例子的64B压缩行 stride 满足要求，但本页未真正调用 Driver 创建描述符。（Driver `cuTensorMapEncodeTiled`；PTX §9.7.9.25.5.1；host `make_tma_4d_desc`。）

## TMA 扩展的是布局，不是数值精度

PTX §5.5.1.1.1 与 Driver 类型定义明确：ALIGN16B 每搬8字节 packed 值，在 SMEM 后面留下8字节间隔；padding 未初始化。PTX §9.7.16.10.4.4 图202给出的 `.kind::mxf8f6f4` FP4 SMEM 输入正是这个布局。

```text
GMEM： [16个FP4：8B][16个FP4：8B][16个FP4：8B] ...
SMEM：[同一组：8B][padding：8B][下一组：8B][padding：8B] ...
```

这与在每个字节低四位放一个值的布局不同。对一行 K=128：GMEM payload 为64B，SMEM 占128B。在 bank swizzle 之前，逻辑 k 的 payload 字节偏移是：

$$offset_{gmem}(k)=\lfloor k/2\rfloor,$$
$$offset_{smem}(k)=16\lfloor k/16\rfloor+\lfloor (k\bmod16)/2\rfloor.$$

二者均以 `4*(k%2)` 选择 nibble。例 k=0/16/32/64：GMEM 字节偏移0/8/16/32，SMEM 偏移0/16/32/64。实际 bank swizzle 继续重排物理地址，由 tensor map 和 MMA SMEM descriptor 保持一致；这些行内公式不冒充完整物理地址模拟。padding 可保留任意旧比特，consumer 不应把它当作0权重或有效数据。

`weight_dtype_t smem_b[stages][LOAD_BLOCK_N*BLOCK_K]` 中，`sizeof(weight_dtype_t)==1`；这个 C++ 对象用于平均分配/寻址，不对应“一对象内必有一个独立 FP4”。CUTLASS 同时给该类型 `sizeof_bits=4` 并将其映射为 E2M1，二者表达不同层次。`get_smem_pack_factor` 对这里的 `float_e2m1_unpacksmem_t` 返回1，另一种紧密 SMEM `float_e2m1_t` 才返回2。不能因为两者都是四位格式就替换类型或修改 pack factor。（FP8/FP4 Mega 体 `SharedStorage`；`common/packing.cuh`；CUTLASS `float_subbyte.h`。）

载入由 `tma::copy_nd` 调用 SM100 2-CTA TMA 指令。kernel 没有再执行“读packed→shift/mask→写另一份完整权重”的软件转换，也没有将所有权重乘 scale 写成 BF16；TMA 的布局扩展不改变 E2M1 code 或 UE8M0 SF。（`common/tma_copy.cuh:LoadOps/copy_nd`；Mega 体 weight TMA warp。）

## MMA 描述符决定如何解释 code 和 scale

`make_instr_desc_block_scaled<weight_dtype_t,a_dtype_t,float,float_ue8m0_t,...>` 为 routed 任务生成 E2M1/E4M3/UE8M0 描述符；shared 使用 E4M3/E4M3。因为该核交换 A/B，最终 `fma(b_desc,a_desc,...,SFB,SFA)` 把模型权重作为硬件 operand A、激活作为 operand B，scale 也同步交换。不能按 Python 的激活/权重命名去反过来填写 descriptor。（Mega 体 MMA issue warp；CUTLASS `mma_sm100_desc.hpp:to_UMMAFormat/make_instr_desc_block_scaled`。）

原生封装发出 `tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale`，输入仍由 SMEM descriptors 引用；SFA/SFB 经 UTCCP 放入 TMEM，输出在 TMEM 用 FP32 累加。每个128逻辑 K tile 分四次 K32 MMA，runtime SF id 选择对应的四个32通道组。`advance_umma_desc_lo` 在此类型下沿 padded K 进0/32/64/96字节，与 GMEM 的0/16/32/48字节不同。（`ptx/tcgen05.cuh:SM100_MMA_MXF8F6F4_2x1SM_SS`；`mma/sm100.cuh`；Mega 体 `UMMA_BLOCK_K/UMMA_K` 及内循环。）

对 A5 的某输出行，数学关系为：

$$z_n=\sum_g\left(2^{s^A_g-127}2^{s^W_{n,g}-127}\sum_{k=32g}^{32g+31}q^A_k\,decode_{E2M1}(code^W_{n,k})\right).$$

各组 scale 乘积可不同，不能先完成整个无尺度点积，再统一乘一对 scale。CPU 探针给定可表示的 FP8 激活和 E2M1 codes，使第0权重行得到8.5；通过打包、TMA padding 的概念布局、权重/SF同行置换，再解码，结果不变。它是确定输入的值语义检查，不声称 FP32 累加顺序、BF16 epilogue 或真实 A5 checkpoint 的误差与原 FP64 模型相同。

## SMEM 容量、完成计数和存储账必须分开

一个 CTA 的 `LOAD_BLOCK_N=128、BLOCK_K=128` 权重 stage 含16,384个逻辑 FP4 值：

| 数量 | routed FP4 | shared/routed FP8 |
| --- | ---: | ---: |
| GMEM 名义权重载荷 | 8,192B | 16,384B |
| SMEM 分配 | 16,384B，含组间 padding | 16,384B |
| SFB | 512B | 512B |
| 2-CTA weight loader 的 expect_tx 贡献，含SFB | 17,408B | 33,792B |

后者不是整个 full barrier 的总额，activation loader 还贡献 A/SFA。具体代码是 `sizeof(smem_b[0])*2/(kIsWeightFP8?1:2) + sizeof(smem_sfb[0])*2`：乘2计 CTA pair，FP4 的除2扣掉不属于载荷的 padding。把 SMEM 分配大小直接套进 FP4 expect_tx，会额外期待16,384字节。该判断来自所选核的计数公式和 PTX copied-bytes 完成机制，未以 CPU 算术证明实际设备活性，也不把名义载荷当成实测 HBM 事务量。（Mega 体 weight TMA warp；PTX §9.7.9.25.5 的完成机制。）

而 host stage 容量必须保留全部 padded SMEM。前页 B=240 的预算仍是每 stage33,296B、固定26,660B、可装6级；若误把权重区从16,384B减为8,192B，会虚算为8级，实际却少分配每级8,192B。FP4 减少全局权重载荷，不因此让这条 mixed 指令路径的 SMEM 权重区减半。

加上32元素共享的1B UE8M0，紧密权重/SF的名义存储为 `0.5+1/32=0.53125B/weight`，即4.25bit；SMEM 中相应为1B/weight再加SF及其他对齐。该账不含模型其他参数、专家副本、运行工作区、分配器或缓存事务。与无需这类 padding 的 `.kind::mxf4`/`.mxf4nvf4` 有关的其他布局由[块缩放指令选择](cutlass-blackwell-block-scaled-gemm.md)承接，不能只换 enum 而保持其余 descriptor/指令不变。

## 操作归属与检查范围

真实 HF 读取、参数/scale 的 view/copy、Mega 前 gate/up/SF 布局转换是 Python/PyTorch；合成参数的量化另外调用 TileKernels。host tensor map/JIT 类型选择由 DeepGEMM C++ 和 Driver API 完成。运行时 TMA 插 padding、scale UTCCP、E2M1 descriptor 的 MMA 均在自定义 CUDA 核与设备指令中执行，不经过 PyTorch 整型 matmul。

[CPU 教学脚本](../assets/deepinfer-mega-moe-fp4-weight-contract/small-weight-example.py)检查16种 code、高/低 nibble、signed int8 视图、权重/SF同行转换、逻辑 dims/压缩 strides、任意 padding 不影响恢复、错误逐字节/SF寻址反例、K组缩放点积及 SMEM/expect_tx/6级预算。它的 SMEM 数组是 swizzle 前的概念布局，不模拟真实 tensor map、TMA、MMA、barrier、GPU 内存模型或性能；未读取实际权重、编译上游或运行 PyTorch/GPU。

[SwiGLU数值边界](deepinfer-mega-moe-swiglu-numerics.md)续核FP32 accumulator先舍入BF16、clamp后扩宽、fast_math的exp/rcp与显式R32、FP8再量化及BF16/FP8分支差别。CPU例保留原给定累加器并区分转换/中点/scale切换；真实MMA与exp/rcp逐位结果、全部形状、locality/work-stealing、异常与真实并发仍未验证。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepGEMM 随父 pin `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，其 CUTLASS pin `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`。2026-10-21 定向核 HF expert loader、`mlp.py` 加载/转换分支，DeepGEMM FP4数学 helpers、Mega转换、layout检查、tensor-map/type helper、SM100 Mega launcher/device weight loader/MMA/SharedStorage、packing/TMA/SMEM descriptor/PTX wrapper，以及 CUTLASS E2M1 编码与类型映射；未宣称完整后端已核。
- NVIDIA CUDA 13.0.2 归档，PTX ISA 9.0 `https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html` 与 Driver Tensor Map Object Management `https://docs.nvidia.com/cuda/archive/13.0.2/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html`，Driver 页头为v13.0.97；2026-10-21 保存两份HTML和图5/202原图，定向读取上述 sub-byte padding、tensor-copy限制/完成、SMEM packing及 `cuTensorMapEncodeTiled` 契约。保存全文不等于通读全文，CPU概念检查与实际设备运行分别记录。
