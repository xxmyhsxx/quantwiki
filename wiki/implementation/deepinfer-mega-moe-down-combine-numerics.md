---
title: DeepInfer Mega MoE：GEMM2 误差传播与 combine 舍入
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

# DeepInfer Mega MoE：GEMM2 误差传播与 combine 舍入

GEMM2 用 down 权重将每个专家的中间通道投影回模型维度。SwiGLU 再量化造成的通道误差，也会经过同一组权重：误差方向与权重相合时放大，符号相反时抵消。所选 Mega MoE 在每个专家 GEMM2 完成后先把 FP32 累加器转 BF16，回源 combine 再按 shared、routed slot 顺序用 FP32 求和，最后转 BF16。两次 BF16 转换与中间的 FP32 加法是不同误差来源。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b` 及所锁 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，接[SwiGLU数值与再量化](deepinfer-mega-moe-swiglu-numerics.md)。主线选择 SM100 FP8 激活、FP4/FP8 routed 权重、shared 融入同一个 Mega 核的分支。BF16 Mega 的后两次转换/归约结构相同，但中间输入格式不同；分段 DeepEP combine、未融合 shared 的 `out_acc` 路径不由本页的求和顺序推定。

## A5 的误差怎样经过 down 权重

沿原请求 A 的 token A5：source EP rank1/row3，routed slot0 为 expert1、权重0.5，slot1 为 expert3、权重1，shared 权重1。路由权重已在 SwiGLU 后乘过，本段 down/combine 不再乘一次。继续使用原教学 down 矩阵，按 `[输出通道,中间通道]` 记为：

```text
W1 = [[1,0],[0,1],[1,1],[1,-1]]
W3 = [[1,1],[1,-1],[-1,0],[0,1]]
Ws = [[1,0],[0,1],[0,0],[1,1]]
```

下标1/3表示专家身份，不是 GEMM 序号。真实模型的中间/输出维度远大于2/4；这里的尺寸不能直接启动真实核。

令 h 为上一轮 CPU FP32 SwiGLU/加权参考，ĥ 为 E4M3 数据乘对应 scale 的恢复值。保持同一 W 时，精确实数计算满足 `Δz=W(ĥ−h)`。A5 的局部再量化误差及其投影为：

| 分支 | Δh，只有本次再量化 | WΔh，四个输出通道 |
| --- | --- | --- |
| shared | `[+.001270324,+.002540678]` | `[+.001270324,+.002540678,0,+.003811002]` |
| expert1 | `[+.018941402,-.006154284]` | `[+.018941402,-.006154284,+.012787119,+.025095686]` |
| expert3 | `[+.011594057,+.003305227]` | `[+.014899284,+.008288831,-.011594057,+.003305227]` |

expert1 第三个输出加两项误差，正负部分抵消；第四个输出减去负误差，两份偏差同向，增至约0.0251。expert3 的第三个输出则把正通道误差翻成负误差，与 expert1 的同通道偏差继续抵消。因此中间层的最大误差或均方误差，不能单独决定 down 后哪一维最差。

独立方向探针更直观：若 `Δh=[1/64,-1/64]`，down 两行分别为 `[8,-8]` 与 `[1,1]`，则输出误差为 `[0.25,0]`。同一份输入误差可以放大16倍，也可以完全抵消；这些是人为给定的教学方向，不是 A5 checkpoint 的实测值。

对输出 j 有绝对误差界 `|Δz_j| ≤ Σ_k |W_jk||Δh_k|`，但它丢掉了抵消信息。当正确输出接近0时，相对误差还可能很大，不能据此断言绝对误差或模型任务损失很大。

## 权重量化与 FP32 累加须另计

设 W 为选定的理想 down 权重、Ŵ=W+ΔW 为设备格式解码并结合 scale 后的权重，h 为选定参考、ĥ=h+Δh 为实际中间输入的数值。把实际 FP32 TMEM 结果记为 z32，定义 `εmma=z32−Ŵĥ`，右边的点积按精确实数理解，则有整理者恒等分解：

$$z32-Wh=W\Delta h+\Delta W h+\Delta W\Delta h+\varepsilon_{mma}.$$

Δh 可以继续分成 gate/up 舍入、非线性近似/FP32算术及 FP8 再量化；不能把它们全部叫作 GEMM2 累加误差。ΔW 包括选定参考到实际 FP4/FP8 权重表示的差异；SF 是权重数值的一部分，不能只比较原始 code。FP4 的表示契约见[压缩权重到MMA](deepinfer-mega-moe-fp4-weight-contract.md)。

脚本另给定理想 down 行 `[1.1,1]`、解码行 `[1,1]`（E2M1、scale=1 可表示），配 A5 expert1 的数学 h 与恢复 ĥ，三项分别约为 `[+.014681274,-.073105858,-.001894142]`，和为−0.060318726。这只核恒等式及交叉项，未假定某个上游量化器一定将1.1量化为1或一定选scale=1。

源码 `impls/sm100_fp8_fp4_mega_moe.cuh:821–927` 用 `float` 输出描述符，按 K block/UMMA 子块依次发起 `SM100_MMA_MXF8F6F4_2x1SM_SS::fma`。L2任务的K是完整中间宽度，shared任务则是拼接shared后的宽度（同文件`:43–44`；`scheduler/mega_moe.cuh:get_next_task/shared_mainloop`）。第一次调用的输入累加器谓词为 false，后续为 true，结果继续累加在同一 FP32 TMEM tile；没有每个 K block 转一次 BF16，也没有在 source 对同一专家的 K 部分和做跨 rank 浮点求和。

`ptx/tcgen05.cuh:67–85` 实际发出 `tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale`；硬件 A/B 与 SF 一同交换。PTX9.0 §9.7.16.10.9.1 说明 false 对应 `D=A*B`、true 对应 `D=A*B+D`，block scaling 纳入输入。这里的谓词不表示“把旧 D 数值乘任意 scale”。

FP32 累加器有有限精度，仍可能丢低位或在抵消后显露误差。源码能确认 MMA 发起顺序与累加器类型，不能据此宣称每个标量乘积按 Python K 循环逐次执行 FP32 RN，也不能把 `np.matmul(float32)` 当作真实 Tensor Core 的逐位 oracle。本页保留 εmma，未用 CPU 教学估计真实设备值、统一误差上界或任务质量。

## 每个专家先落 BF16 slot，再回源

epilogue 等 `tmem_full` 后读取 FP32 位模式；L2 分支调用 `math::cast_into_bf16_and_pack`，helper 内部使用 `__float22bfloat162_rn`，然后写 SMEM，再按 source metadata 复制到目标 rank 的 combine slot。（FP8/FP4体 `:988–1040,1250–1364`；`common/math.cuh:76–84`；CUDA Math API BF16 conversion。）

对 A5，expert1 写 source rank1/row3/slot0，expert3 写同一行/slot1，shared 写本地 slot2=`kNumTopk`。`float4` 在复制处承载的是打包后的 BF16 字节，不是重新产生 FP32 数值。各专家/输出 tile 直接写各自的位置，不通过浮点 atomic 抢加同一输出。槽的身份与同步见[回源与rank映射](deepinfer-parallel-group-handoff.md)和[Mega流水](deepinfer-mega-moe-pipeline.md)。

A5 原例的 W 只有0/±1，ĥ是二进制短分数，因此短点积和本次slot转换都没有新增损失。实际恢复值及down结果为：

| 分支 | ĥ | GEMM2教学结果，也恰为BF16 slot |
| --- | --- | --- |
| shared | `[.3125,-.375]` | `[.3125,-.375,0,-.0625]` |
| expert1 | `[.75,-.140625]` | `[.75,-.140625,.609375,.890625]` |
| expert3 | `[-1.75,-.28125]` | `[-2.03125,-1.46875,1.75,-.28125]` |

用同一 A5 expert1 的 ĥ，另给定 down 行 `[3,.5]`：精确短点积为 `2.1796875`，FP32可精确表示，但位于两个BF16值的中点，最近偶数舍入得到 `2.1875`，新增误差 `+.0078125`。这展示了即使输入和权重都是可表示值、短点积没有FP32误差，slot仍可能丢精度。

更晚的FP32求和不能找回slot低位。独立给定专家FP32结果为shared=0、expert1=1.0039、expert3=−1，slot舍入后成为 `[0,1,-1]`，combine得0。若假设绕过slot舍入、只在最终转换，得到约0.00390625；该假设帮助隔离误差，不是当前核的可用开关。

## combine 的顺序由 slot 决定

FP8/FP4体 `:1405–1490` 先完成本地 L2 写回的 grid 同步，再按所选专家 owner 等待本轮 ready。此后 `move_mask_and_load` 固定先选 shared slot，再通过 `__ffs(mask)-1` 选最小有效 routed slot。负ID对应的无效slot不加载；这里不按专家ID大小排序，也不按远端完成时间相加。

因此 A5 的顺序是 `shared(slot2) → expert1(slot0) → expert3(slot1)`。两级 TMA load 可预取下一个slot，但累计变量仍是同一组 `float2 reduced={}`，每个输出元素沿上述顺序更新；分成hidden chunks只分割输出坐标，不改变单元素的专家顺序。

`ptx/utils.cuh:65–75` 在 SM100 发出 `add.rn.f32.bf16`，把BF16贡献转FP32后相加，结果按FP32最近偶数舍入。BF16到FP32扩宽本身可精确表示；损失发生于此前slot转换及此处可能的FP32加法。它不是“每加一个专家就舍入BF16”。（PTX9.0 §9.7.5.1 mixed-precision add。）

记各BF16 slot为 b_s、b_0、b_1，R32/Rb分别为最近偶数舍入到FP32/BF16。A5逐元素的实际结构为：

$$t_0=0,\quad t_1=R32(t_0+b_s),\quad t_2=R32(t_1+b_0),\quad t_3=R32(t_2+b_1),\quad y=Rb(t_3).$$

最后的 `__float22bfloat162_rn` 位于 `:1493–1517`，转换后才 TMA store 到输出 y；combine 不再计算 absmax/SF，也不再转FP8。BF16 Mega 的对应落slot/求和/最终转换见 `sm100_bf16_mega_moe.cuh:1098–1101,1237–1287`。

用三个独立标量probe区分后果：

| 给定shared/slot0/slot1，均可由BF16表示 | FP32求和与最终输出 | 说明 |
| --- | --- | --- |
| `1, 2^-8, 2^-8` | FP32和/最终BF16均为1.0078125 | 若错误地每步用BF16求和，会得到1 |
| `1, 2^-8, 0` | FP32和1.00390625，最终BF16为1 | 单独隔离最后的中点舍入 |
| `2^24, 1, -2^24` | 按源码顺序为0，换成shared/slot1/slot0则为1 | 单独隔离FP32加法顺序：第一步的大数吞掉1 |

第三个probe刻意使用大动态范围；它证明浮点非结合性在这条明确归约中可能影响最终值，不表示A5实测出现这种幅度。FP32累计也不意味着每种顺序必有差异：本页A5的三条短分数贡献，无论此前表中如何排列，都可在FP32内精确求和。

沿原 A5 的源码顺序，累计值为：

```text
shared后： [ .3125,   -.375,      0,       -.0625 ]
+slot0后： [1.0625,   -.515625,  .609375,  .828125]
+slot1后： [-.96875, -1.984375, 2.359375,  .546875]
最终BF16： [-.96875, -1.984375, 2.359375,  .546875]
```

对原FP64 clamped数学参考，输出差为 `[+.035111151,+.004675296,+.001192976,+.032211953]`。在本教学构造中，它可以分解为上一轮CPU非线性/算术差经W传播，再加FP8再量化差经W传播；没有额外slot/combine舍入损失，也未模拟真实MMA/权重量化。这不能成为一般模型的误差归因结论。

## 操作归属与检查边界

| 操作 | 执行者 |
| --- | --- |
| 参数/张量持有、`torch.empty(...bfloat16)`、传入down weight/SF与输出地址 | Python/PyTorch组织，分配dtype不代表GEMM内部BF16累计 |
| GEMM2的TMA/scale加载、block-scaled MMA、FP32 TMEM | DeepGEMM自定义CUDA核＋Tensor Core指令 |
| FP32→BF16 slot、打包/远端写回、ready等待 | 同一自定义CUDA核epilogue/通信逻辑 |
| 固定slot顺序、FP32归约、最终BF16与store | 同核combine，CUDA intrinsic/显式PTX；没有普通 `torch.sum` |
| 分段路径 | `mlp.py:routed_experts_forward` 调用两次 `_grouped_gemm`，BF16 down输出交给外部DeepEP combine；不能套用Mega归约细节 |

`mlp.py:mega_moe_forward` 若 `fuse_shared=False`，还会在Mega返回后调用 `shared_forward(...out_acc=out)`；本页shared优先结论只适用于融合shared分支。其实际初始化可达性、SM100自定义核的BF16乘积到TMA加法，以及BF16可选cuBLASLt分支，已由[分段DeepEP与shared out_acc](deepinfer-moe-combine-paths.md)续核；该页同时解释owner/域部分和、最终bias优先与最高top-k lane去重顺序。

[CPU教学脚本](../assets/deepinfer-mega-moe-down-combine-numerics/small-token-example.py)复用上一轮给定累加器与有限codec，核A5误差传播/三步结果、权重交叉项和独立BF16/顺序probe。未执行PyTorch、上游JIT/CUDA/GPU、MMA内部、真实远端写回/并发、模型质量或性能；不据此声称融合与分段逐位一致。

后续有意义的核验是匹配SM100设备上同时采集各专家的h/SF、down解码权重、FP32累加器、BF16 slot、combine FP32和最终BF16，对照同一输入与slot顺序；静态源码已给出边界，尚缺设备数据来判断各误差项实际多大。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；随pin DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。2026-10-21定向核 `deepinfer/model_executor/models/v4_modules/mlp.py` 的Mega/分段与shared调用，`impls/sm100_fp8_fp4_mega_moe.cuh` MMA/L2/combine、BF16体对应边界、`ptx/tcgen05.cuh`、`ptx/utils.cuh` 和 `common/math.cuh`；没有运行上游。
- NVIDIA CUDA13.0.2归档 Math API13.0 BF16 conversion，`https://docs.nvidia.com/cuda/archive/13.0.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html`，复用2026-10-21保存原件，核最近偶数转换及扩宽；其余函数不由本页推定全读。
- NVIDIA CUDA13.0.2归档 PTX ISA9.0，`https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html`；复用2026-10-21原件，续核§9.7.5.1 mixed-precision add与§9.7.16.10.9.1的累加谓词/block scaling；未以旧WMMA或其他MMA族的精度措辞代替当前指令的逐位行为。
