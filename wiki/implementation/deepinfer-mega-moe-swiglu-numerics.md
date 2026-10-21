---
title: DeepInfer Mega MoE：SwiGLU 的 BF16 舍入、fast_math 与 FP8 再量化
type: implementation
tags:
  - moe
  - fp8
  - floating-point
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-21/cuda13-low-precision-math
  - raw/articles/2026-10-21/cuda13-fp4-tensor-contract
updated: 2026-10-21
---

# DeepInfer Mega MoE：SwiGLU 的 BF16 舍入、fast_math 与 FP8 再量化

所选 Mega MoE 第一段 GEMM 在 TMEM 中得到 FP32 gate/up，但 SwiGLU 不直接使用这些原值：epilogue 先舍入为 BF16，在 BF16 上 clamp，再精确转回 FP32，计算 SiLU、乘 up 和路由权重。FP8 分支随后按每 token/32通道的已加权结果求 scale，再转 E4M3；BF16 分支则在这里再舍入 BF16。`fast_math=False` 仅切换其中 exp/倒数相关计算，不取消其余低精度边界。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，并核 CUDA 13.0.2 Math API 及已保存 PTX ISA9.0 的对应契约。本文接[FP4权重与MMA输入](deepinfer-mega-moe-fp4-weight-contract.md)、[shared/SF与stage](deepinfer-mega-moe-shared-fp8-resources.md)和[MoE数值主线](deepinfer-moe-execution.md)，只解释这条 epilogue 的值语义与误差位置，不把数学算例当真实量化模型复现。

## FP32 累加器先舍入，clamp 后再回 FP32

沿 A5：source EP rank1/row3，专家1/3的 routed weights 为0.5/1.0，shared系数为1。以此前教学投影产生的 gate/up 作为给定的 FP32 累加器切片，取可精确表示的 clamp c=2：

| 分支 | 给定 gate/up | BF16 舍入并 clamp 后 |
| --- | --- | --- |
| expert1 | `[1,-1]` / `[2,1]` | `[1,-1]` / `[2,1]` |
| expert3 | `[3,-3]` / `[-1,4]` | `[2,-3]` / `[-1,2]` |
| shared | `[0.5,-0.5]` / `[1,2]` | `[0.5,-0.5]` / `[1,2]` |

这些值恰好可由 BF16 表示，因此主例在第一次转换处没有数值损失。实际 FP8×FP4 GEMM 的输入/权重量化和 FP32 累加顺序可能已经改变这些值，本例不模拟这部分；不能把这里给定的切片称为真实 GPU 累加器读数。两通道后续放入32通道组，其余补0，仍不是满足全部真实核形状的配置。

`sm100_fp8_fp4_mega_moe.cuh` 的 L1 epilogue 先等 `tmem_full`、读取 FP32 位模式，再执行：

```cpp
bf16_gate = __float22bfloat162_rn(fp32_gate);
bf16_up   = __float22bfloat162_rn(fp32_up);
bf16_gate = __hmin2(bf16_gate, +c);
bf16_up   = __hmin2(__hmax2(bf16_up, -c), +c);
```

这里为省去 packed pair 细节的顺序示意；c在设备BF16比较中按对应类型表示。门分支只裁上界，上例 expert3 的负 gate=-3应保留；对称裁成-2会改变规定的模型函数。clamp本身是模型行为，相对 clamped SwiGLU 的实现误差不应再把这份函数变化算成舍入误差。（FP8/FP4体 L1 epilogue；BF16体对应段；`mlp.py:swiglu_clamp_value/mega_moe_forward`。）

`__float22bfloat162_rn` 使用最近偶数舍入。BF16在[1,2)的间距为1/128；1.00390625是中点，舍入为1，而1.01171875舍入为1.015625。随后 `__bfloat1622float2` 只精确扩宽已舍入值，不会找回丢失低位。（CUDA Math API BF16 conversion。）

分段路径的 `gate_up_proj_out` 本来就分配为BF16，SwiGLU接收这份中间结果。由两条源码对照可推断：融合核保留gate/up转换，继承了这一数值边界；不能因为省掉中间大张量就自动把非线性的输入精度改成FP32。这不证明融合/分段的其余运算逐位相同。（`mlp.py:routed_experts_forward`；随附baseline的BF16 GEMM输出。）

在同一A5切片附近另给定 FP32 探针 `gate=[1.0039,-1.0039]、up=[2.006,1.0039]`，这些不是对真实GEMM误差的估计。舍入后变为原例 `[1,-1] / [2,1]`。以相同 clamp/weight=0.5 的FP64数学参考分离第一次舍入：

| 计算 | 加权 SwiGLU |
| --- | --- |
| 用探针原值，FP64数学参考 | `[0.734678838,-0.135135595]` |
| 先按BF16舍入，再用FP64数学参考 | `[0.731058579,-0.134470711]` |
| 同一舍入输入，CPU逐步FP32参考 | `[0.731058598,-0.134470716]` |

前两行差异来自输入舍入及其经过非线性的传播，后两行差异才来自参考中的有限精度运算。主例恰好无第一次舍入误差，不表示这一步可删。

## fast_math 保留显式 FP32 舍入，只替换部分计算

设g/u为已clamp并扩宽的FP32值，w为FP32 routed weight，`R32`表示一次FP32最近偶数舍入。源码的结构为：

$$d=R32(1+E(-g)),\qquad h=R32(R32(s\,u)\,w).$$

- `kFastMath=true`：E使用 `__expf`；`s=R32(g*rcp_approx_ftz(d))`。
- `kFastMath=false`：E使用 `expf`；s使用 `g/d`。

`__fadd2_rn` 与嵌套 `__fmul2_rn` 分别保留明确的加法、乘up、乘w舍入点；非线性计算并非全程BF16。shared初始化w=1，routed从对应源token读w。路由权重已经含 scaling，之后不再乘一次。（FP8/FP4体 L1 epilogue；`common/math.cuh:fast_rcp`。）

`fast_rcp` 发出 `rcp.approx.ftz.f32`，不是标准精确除法；PTX的`.ftz`还规定subnormal输入/结果归为带符号零。普通有限输入也可能受exp/倒数近似和多次R32影响，极端尾部另有溢出、下溢和FTZ边界。没有从这些关键词推导整条SwiGLU统一相对误差，更没有据此预测模型精度。（CUDA Math API `__expf/__fadd2_rn/__fmul2_rn`；PTX9.0 §9.7.3.13 `rcp`。）

这与NVCC全局 `--use_fast_math` 不同。`mlp.py:mega_moe_forward` 传入 `fast_math=True`，host将其编译为 `kFastMath` 模板值；随pin DeepJIT `CompilerOptions::default_options` 的全局fast_math默认false，只有编译选项为true才追加该NVCC flag。两种开关不能互相代指；这里核的是默认源码设置，没有取得某次实际运行的编译命令或SASS。

CPU脚本使用高精度host exp后转FP32作为参考，不能复现CUDA `expf/__expf`。脚本另外人为将exp和倒数结果向上扰动一个FP32 ULP，主例的FP8 codes没有改变；这仅说明这些点未跨量化边界，不是实测fast误差、误差上界或“开启近似没有影响”的证明。

## FP8 再量化直接使用加权后的 FP32 h

FP8分支在h上做thread、warp及warp-pair的absmax，得到每token/32通道的amax。对有限值，max比较本身不像求和那样累积舍入，但已有h误差可能改变最大值或其范围判断。`get_ue8m0_sf_exp` 选覆盖amax/448的二次幂scale，下限为 `2^-22`；amax=0也采用此下限。scale和倒数均由指数构造，再将 `R32(h*sf_inv)` 直接转E4M3。

这里没有额外一次“h转BF16再转FP8”。`__nv_fp8x4_e4m3(float4)` 使用有限饱和转换，FP8 conversion按最近偶数舍入；E4M3是非均匀浮点网格，最大有限值448、最小正subnormal为 `2^-9`。不能按“除scale后四舍五入到整数”模拟它。（FP8体 SF/cast段；`common/math.cuh:get_ue8m0_sf_exp/get_ue8m0_sf_inv`；CUDA Math API FP8 conversion与E4M3 struct。）

主例各分支的CPU FP32参考与FP8恢复值为：

| 分支 | h，含w | scale | E4M3解码值q | 恢复的q×scale |
| --- | --- | --- | --- | --- |
| expert1 | `[0.7310586,-0.13447072]` | `2^-9` | `[384,-72]` | `[0.75,-0.140625]` |
| expert3 | `[-1.761594,-0.28455523]` | `2^-7` | `[-224,-36]` | `[-1.75,-0.28125]` |
| shared | `[0.31122968,-0.37754068]` | `2^-10` | `[320,-384]` | `[0.3125,-0.375]` |

expert1第一通道的本次再量化偏差约+0.0189414，独立于前述CPU参考的约1.9e-8运算差。只能据此说明本教学点的误差分量，不能把它推广为“FP8始终主导、fast误差总可忽略”。

几种边界需分开理解：

- **FP8中点：**1.0625处在1与1.125之间，最近偶数取1；相邻的上一个/下一个FP32值可分别落到两侧。小数值扰动可能完全不改变q，也可能跨过边界。这是独立转换探针，不是给定A5上观测到的GPU差异。
- **额外BF16转换的双重舍入：**1.0626直接转FP8得1.125；先转BF16为1.0625，再转FP8得到1。自行插入中间BF16转换可能改变结果。
- **amax/scale切换：**amax=0.875时scale为 `2^-9`，向上一个FP32 ULP后scale为 `2^-8`。同组小值 `2^-18` 原可恢复，后落在最小FP8 subnormal的半格而归零；最大恢复值两次仍是0.875。scale翻倍不表示整组恢复误差必翻倍，二次幂缩放在共同正常范围内可能保留相同恢复网格。

路由权重位置同样须保持源码次序。精确线性代数可将w移到无bias的down之后，但跨再量化移动不是普遍的逐位恒等式。A5的0.5恰为二次幂，本例不以它构造反例；脚本用独立w=0.3探针核差异，不改写A5路由。

## GEMM2 和 combine 还有后续舍入边界

FP8数据和新SF完成存储后才发布ready；GEMM2消费新表示，与down权重的量化误差、有限FP32累加共同影响结果。其L2 epilogue用 `cast_into_bf16_and_pack` 把FP32结果舍入BF16，写各自combine slot；source按shared优先、再routed top-k顺序，以FP32累加BF16贡献，最终再舍入BF16输出。（FP8体 L1 ready、L2 epilogue/combine；`common/math.cuh`；`ptx/utils.cuh:accumulate`。）

本教学的down矩阵只含0/±1，恢复后的h是简单二进制分数，因此这些短点积、slot舍入和本次combine恰好没有新增误差。沿同一A5参数做后半段参考得到：

```text
原FP64算术输出：[-1.003861151,-1.989050296, 2.358182024,0.514663047]
教学BF16输出： [-0.968750000,-1.984375000, 2.359375000,0.546875000]
```

第二行使用给定累加器、CPU exp参考和有限格式codec，未模拟真实MMA、上游权重量化或GPU fast分支，因此不能称作原模型的量化质量结果。一般down权重会放大/抵消各通道误差；BF16 slot和最终归约也可能继续损失低位。[GEMM2与combine数值](deepinfer-mega-moe-down-combine-numerics.md)续接同一A5，分解WΔh/权重交叉项，核完整K累加后落slot、shared优先的显式FP32 RN顺序和最终转换，并用独立探针展示本主例未触发的舍入。

BF16 Mega分支共用先舍入gate/up、clamp、FP32 SwiGLU/加权的顺序，但在h处执行 `__float22bfloat162_rn` 并直接存BF16 L2工作区，没有本段FP8 amax/scale/cast。这两种消费者须分别分析。

## 操作归属与检查范围

| 操作 | 所选执行者 |
| --- | --- |
| 模块、参数、输出分配，传入clamp和fast_math | Python/PyTorch组织，`torch.empty`不计算SwiGLU |
| 分段路径SwiGLU/加权/量化 | 外部TileKernels专用调用；本次不冒称已核其设备体 |
| Mega的TMEM读取、BF16转换/clamp、FP32 SiLU/up/w、amax与再量化 | 同一DeepGEMM自定义CUDA核的epilogue warps |
| BF16/FP8转换、exp/乘加/近似倒数 | CUDA intrinsic及原生PTX指令；不是普通PyTorch算子链 |
| 随附TileLang baseline | 源码语义对照，不等同当前生产TileKernels或逐位GPU复现 |

[CPU教学脚本](../assets/deepinfer-mega-moe-swiglu-numerics/small-token-example.py)复用A5数学参数，核有限BF16/E4M3最近偶数转换、clamp不对称、三分支q/SF、给定累加器后的输出；另核附近FP32输入、额外BF16双重舍入、中点和amax切换/小值下溢、非二次幂w位置。人为ULP扰动只作敏感性练习。未运行上游/PyTorch/GPU、原生exp/rcp/MMA/warp归约、PTX/SASS或性能/质量；未验证NaN/Inf、全部subnormal/FTZ、所有形状/并发。

下一步若继续加深，优先核真实输入/权重与设备编译产物如何组成可比较的逐阶段数值基线：GEMM1累加器、非线性、q/SF和GEMM2输出各自对齐，才能把上游量化、累加、近似函数与再量化误差分开。这里的CPU教学不能替代这项设备验证。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepGEMM随父pin `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，其DeepJIT为 `2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`。2026-10-21核 `mlp.py` clamp/fast调用、FP8/FP4与BF16 Mega的L1/L2 epilogue及combine、math/accumulate helpers、随附TileLang baseline语义，以及DeepGEMM JIT初始化、DeepJIT默认编译选项；未运行实际JIT或取得安装环境的编译产物。
- NVIDIA CUDA13.0.2归档，Math API13.0的BF16 conversion `https://docs.nvidia.com/cuda/archive/13.0.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html`、FP8 conversion `https://docs.nvidia.com/cuda/archive/13.0.2/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html`、E4M3 x4 struct与single intrinsics；2026-10-21保存四份HTML，定向核所列转换/近似/RN契约，未通读全部函数或取得SDK headers。
- 复用CUDA13.0.2归档PTX ISA9.0 `https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html`，本轮续核§9.7.3.13的 `rcp.approx/ftz.f32` 语义；不将文档契约当实际硬件测量。
