---
title: DeepInfer Mega MoE：shared/routed 排程、FP8 scale 与 stage 预算
type: implementation
tags:
  - moe
  - fp8
  - kernels
  - cuda
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-21/cuda13-fp4-tensor-contract
updated: 2026-10-21
---

# DeepInfer Mega MoE：shared/routed 排程、FP8 scale 与 stage 预算

Mega MoE 用同一批持久 CTA 计算 shared 和 routed 专家。shared 第一段不依赖远端 dispatch，因此先发布；第二段只有任务量能装进一波 CTA pair 时才提前发布，否则留在 routed 任务之后。FP8 路径还把数据和 scale 作为共同输入搬运，在两次 GEMM 之间重新量化。能同时预取多少 K tile，则由 shared memory 的逐字节预算决定。这三件事共同影响重叠机会，但不保证通信、shared、routed 总能完全重叠。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、随父 pin 的 DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。本文续接[MoE 数值主线](deepinfer-moe-execution.md)、[四 rank 行归属](deepinfer-parallel-group-handoff.md)及[ring/流水同步](deepinfer-mega-moe-pipeline.md)，主要核 SM100 FP8/FP4 Mega 体、共享 scheduler、权重转换与 host heuristics。L1/L2 指两段线性计算及工作区，不是硬件 cache。

## 同一个 A5 有三个贡献，shared 在来源 rank 计算

A5 位于 source EP rank1/row3；routed 专家1、3分别由 owner1、3计算，权重0.5、1.0已包含 routed scaling。shared 使用 source 本地输入，系数为1，不经过 routed top-k，也不把 A5 广播给全部 shared 副本再求和。每个 source 只计算自己的本地行；FP8 shared L1 的数据直接 alias `sym_buffer.x`，scale 另有布局。（`mlp.py:mega_moe_forward`；DeepGEMM `csrc/apis/mega_moe.hpp:slice_input_buffers`；FP8 体的 `stored_cached_weight=1.0f` 及 `is_shared()` 分支。）

沿用 D=4、专家中间宽 F=2 的 FP64 教学参数：

| A5 的分支 | SwiGLU 后、已含本分支系数的中间向量 | 第二段输出 |
| --- | --- | --- |
| routed 专家1，0.5 | `[0.731059,-0.134471]` | `[0.731059,-0.134471,0.596588,0.865529]` |
| routed 专家3，1.0 | `[-1.761594,-0.284555]` | `[-2.046149,-1.477039,1.761594,-0.284555]` |
| shared，1.0 | `[0.311230,-0.377541]` | `[0.311230,-0.377541,0,-0.066311]` |

最后在 source rank1/row3 合成 `[-1.003861,-1.989050,2.358182,0.514663]`。shared 的最终结果写本地 combine 的额外 slot；routed 按 source rank/row/top-k slot 回源。D=4/F=2 只解释算术，不满足真实核 tile 约束。下面的地址与资源例子单独使用更大维度，不把它们冒充同一个真实 checkpoint。

## shared 第二段何时提前，何时放在尾部

`scheduler/mega_moe.cuh:MegaMoEScheduler::mainloop` 的主线可以缩写为：

```text
发布 SharedLinear1
若 shared2_early：发布 SharedLinear2
等待 dispatch 的 expert recv counts
领取并发布 routed 的 Linear1/Linear2 任务
若非 shared2_early：发布 SharedLinear2
发布结束标记
```

dispatch warps 与 scheduler/计算 warps 是同一融合核中的不同角色。shared L1 输入已在本地，不需要等远端专家输入到齐，所以可利用 dispatch 启动、计数交换及拉取阶段的等待。`shared_mainloop` 动态领取 M 块/N cluster，先等 task-info 槽释放再发布；没有 CPU 按 token 启动一串 shared 小核。

设本 rank 输入行数为 M，tile 行数为 B，输出 tile 宽 `BLOCK_N=128`，隐藏宽为 D，参与核的 SM 数为 S。一个 shared L2 N cluster 使用一对 CTA，覆盖两个 N tile，判定式为：

$$T_{s2}=\left\lceil\frac{M}{B}\right\rceil\frac{D}{2\,BLOCK_N},\qquad shared2\_early=(T_{s2}\le \lfloor S/2\rfloor).$$

它是“一波能否装下”的静态启发式，不是运行时测通信空隙。例取 B=16、D=256、S=8，shared L2 每 M 块只需一对 CTA：A 所在 rank1 的 M=4 得1个任务，走提前分支；M=64 得4个，仍提前；若批次增加其他行至 M=65，得到5个，改走尾部分支。S=8 是教学参数，不是实测设备。增加 shared 专家数会增加合并后的 shared 中间宽 `F_s=F*num_shared_experts` 和计算量，**该阈值本身不直接估算这份 K 方向代价**。

提前发布不等于提前完成。FP8 token loader 对 `SharedLinear2` 等待本 M 块的 `shared_l2_full_count == (F_s/BLOCK_N)*2`，即全部 shared L1 N tile 的中间数据和 scale 都已发布。例取 F_s=256，期望4次完成，只有1次不能启动 shared L2；这也区别于 routed L2 按 K 块等待 XOR-ready 的方式。shared 工作区按 source token 分配，不使用 routed ring 代际。（FP8 体 token TMA loader、L1 epilogue 的 shared count 发布。）

尾部指 scheduler 在结束 routed 领取/发布后再领取 shared L2；不是插入一个“所有 routed 计算和远端写回已完成”的全局栅栏。各 CTA 的领取进度可不同，已发任务仍可在其他 CTA 流水中执行，shared L2 可能与 routed 尾部重叠。不过 source 最终 combine 必须等 shared 与选中 routed owner 的结果，shared L2 仍可能成为最后剩下的工作。提前分支同样可能让 routed 计算等待更久；源码阈值只表达一种取舍，收益需设备时间线验证。

## FP8 输入：四个 UE8M0 scale 打包为一个 int32

`mlp.py:fused_norm_cast_kwargs` 指定 E4M3、每32通道一个 scale、power-of-two scale 及 packed UE8M0，并把 `sym_buffer.x/x_sf` 交给前序 norm/cast。普通归一化分支调用 TileLang 核；所选融合 mHC 分支则在 `hc.py` 调用 `deep_gemm.mega_mhc`，其 norm epilogue 直接写这些地址，同时可写 shared 的 scale。因此不能把 FP8 准备统一描述成 PyTorch 的 `.to(float8)`，也不必再复制一次完整输入。

对某行和第 g 个32通道组，近似恢复关系是：

$$\hat x_{m,32g:32g+32}=q_{m,32g:32g+32}\,2^{e_{m,g}-127}.$$

q 为 E4M3 数据，e 是 UE8M0 的无符号指数编码。每4个 e 占一个32位 word，即128个通道的 scale 共4字节。`x` 的视图为 `[M_max,D]` FP8，`x_sf` 为 `[M_max,D/128]` int32、连续行存储；不是每个 int32 都表示一个普通 FP32 scale。对正常非极端 amax，scale 是覆盖 `amax/448` 的向上二次幂，核还施加指数下限；`common/math.cuh:get_ue8m0_sf_exp` 的 E4M3 最小编码为105，即 `2^-22`。例 amax448→e127/scale1，amax449→e128/scale2，不能只截断指数。

采用独立 D=256 地址探针：给 A5 的 source row3 八个组编码 `[125,126,127,128,129,130,131,132]`。两个 packed word 是 `0x807f7e7d`、`0x84838281`；逻辑 scale 为 `[1/4,1/2,1,2,4,8,16,32]`。组内 q 若分别取1到8这些可表示值，按各组 scale 恢复后，移动到专家工作区不应改变数值。这里给定 q/scale，只核地址，不声称这是 A5 的真实量化结果。

## routed 拉取与 shared 直写使用不同 scale 行坐标

routed dispatch 读取 source row 的 packed scale，写到 owner 的 M-major 工作区。数据 ring 行仍是 `ring_block*B+t`，scale 则把每 B 行 pad 到 `SF_BLOCK_M=align(B,128)`，并在128行内做4×32重排：

$$p(t)=(t\mathbin{\&}\sim127)+4(t\mathbin{\&}31)+((t\gg5)\mathbin{\&}3),$$
$$sfrow=ring\_block*SF\_BLOCK_M+p(t).$$

给定 B=16、两个 ring 块，scale 行容量 R_sf=256。假设 A5 分到 ring block1 内第1行，则数据行是17，scale 行却是 `128+4=132`。第 j 个 packed word 存在 `sf_base[j*256+132]`，不是 `sf_base[17*2+j]`。真实分配位置取决于 dispatch；这个位置是教学给定值。（FP8 体 `transform_sf_token_idx`、pull 的 `remote_sf_ptr/local_sf_ptr`；API `l1_acts_sf` stride 为 `(1,num_sf_ring_tokens)`。）

shared 不走这次远端搬运：前序生产者把同一份 packed word 另写到 shared SF 工作区。它以 source token 行3计算 `p(3)=12`；B=16时下一块的行16映射到128。`extra_sf_out[:num_tokens]` 只是传递带底层 stride 的视图，不表示真实写地址只能落在可见的前 M 个线性行。生产者按 B 和 pad 后块宽计算真实行，分配容量必须覆盖这些地址。（`tilelang_ops/norm.py` 布局契约；DeepGEMM `epilogue/sm100_mega_mhc.cuh` 的 primary/shared SF 双写；`csrc/apis/mega_moe.hpp` shared SF views。）

scale 与数据共同受到 ready 协议保护。routed pull 先复制 packed scale、权重和回源 metadata，等待最后数据 store 完成，再 release 增加 L1 full；消费者不能只看 FP8 字节已到。GEMM loader 将 q/SFA 和权重/SFB 经 TMA 装入对应 smem stage，full barrier 计入数据与 scale 字节。UMMA warp 等 full，UTCCP 将 SF 从 smem 转入 TMEM，再发 block-scaled MMA；不是 Python 显式构造完整反量化矩阵再 matmul。（FP8 体 pull、两个 TMA loader 与 MMA issue warp。）

权重 scale 随权重预先转换，而不是每 token 从 source 搬一份权重。加载阶段 `transform_weights_for_mega_moe` 对 L1 权重与 SF 同步交错 gate/up，对 L1/L2 SF 做 UTCCP 行转置；这些 helper 内部主要是普通 PyTorch 的 reshape/transpose/stack/copy，随后 clone 到参数。运行时 loader 按 shared/routed、local expert、N/K tile 同时选权重和对应 SFB。routed FP4 分支在SMEM中每16个四位值保留8B载荷及8B padding，平均占1B/逻辑元素；不是逐值转成FP8。这个TMA/MMA契约及expect_tx与分配大小的区别见[FP4权重契约](deepinfer-mega-moe-fp4-weight-contract.md)。shared 权重使用 FP8 分支。（`mega/__init__.py` 转换 helpers；`mlp.py:_convert_mega_moe_weight`；host launcher 与 FP8 体类型/TMA 分支。）

## 两次 GEMM 之间必须重新生成 scale

第一段得到 gate/up 后，FP8 epilogue 先转 BF16、按配置 clamp，计算 SwiGLU，再乘 routed weight；shared 保持权重1。随后按 token/32通道求 amax，经 thread、warp、warp-pair 归约，选择 UE8M0 scale，把中间激活转成 E4M3，并将新 SF 写入 L2 的 M-major/padded/transposed 布局。

原始输入 scale 不能直接留给 GEMM2，因为 SwiGLU 和 route 加权改变了幅值。例如一个教学组在加权前 amax600，scale2；乘 route weight0.5后 amax300，scale1。路由权重是独立 FP32 数，不能通过修改输入 exponent 代替乘法。L2 的 scale 是按**已加权**激活重算的，故第二段输出或最后 combine 不再乘一次0.5。

SF store、FP8 数据 TMA store 和同步完成后，epilogue 才发布 shared count 或 routed XOR-ready。GEMM2 读取新的 L2 q/SFA 与 down 权重/SFB，最后写 BF16 combine slot。最终 `[M,D]` BF16 输出没有继续附带 L2 scale，下一层若需要 FP8，由其 norm/cast 重新生成。（FP8 体 L1/L2 epilogue、combine；`mlp.py:mega_moe_forward` 输出分配。）

## stage 数由哪些字节决定

host 先按平均路由量选择 B，并非只按总 M 或任意手工指定。`get_block_config_for_mega_moe` 取预期每专家 token 数 `u=M*ranks*topk/experts`，用 `u+sqrt(u)` 作为覆盖量，结合本 rank 专家数选择 B；FP8 的 `BLOCK_K=128`、`BLOCK_N=128`、2-CTA cluster、4个 dispatch warps、8个 epilogue warps。B=240时，源码选择 L1/L2 store 行数24/8，以减少 BF16 输出暂存占用。

`get_pipeline_config_for_mega_moe` 使用 `SM100ArchSpec::smem_capacity=232448` 字节。记 K=`BLOCK_K`、N=`BLOCK_N`、S_M=`SF_BLOCK_M`、S_N=`SF_BLOCK_N`。对于 FP8，TMA 每 stage 的字节为：

$$P=\frac B2 K+N K+S_M\frac K{32}+S_N\frac K{32}+16.$$

前两项是 A/B 的1字节元素；随后是 SFA/SFB 的指数**字节**，最后是两个8字节 full/empty barriers。scale 的 token 轴 pad 到128，即使 B=16，也不能只分配16行 scale。每 stage 的 token/weight tile、SF 和 barriers 都重复分配。

固定开销 F_fixed 包括：按1024字节对齐的 expert counts 和每 dispatch warp 的 pull 暂存；C/D 输出暂存；跨 warp amax 缓冲；固定 barriers；两份32字节 task-info；4字节 TMEM pointer。输出暂存是 `max(CD_L1,CD_L2)` 后对齐，因为二者在 device struct 中为 union，不能把它们相加。两组 epilogue warpgroups、L1 两级 TMA store 与 L2 单级 BF16 store 的字节分别是：

$$CD_{L1}=2\,M_{store1}\,(N/2)\,2\,1,\qquad CD_{L2}=2\,M_{store2}\,N\,2.$$

最终选择 `stages=floor((232448-F_fixed)/P)`，要求至少2级。这是确定的容量启发式，没有在本函数内测不同 stage 的耗时。（DeepGEMM `csrc/jit_kernels/heuristics/mega_moe.hpp:get_block_config_for_mega_moe/get_pipeline_config_for_mega_moe/get_mega_moe_config`；`heuristics/sm100.hpp`；FP8 体 `SharedStorage`。）

独立预算例取 D=4608、F=2048、256个专家、EP4、top-k2、M=6400；u=200，所选 B=240，store24/8。它是 host 算术例，不是 A5 四维模型或实测 batch：

| 项目 | 字节 |
| --- | ---: |
| A tile，120×128 | 15,360 / stage |
| B tile，128×128 | 16,384 / stage |
| SFA，256×4；SFB，128×4 | 1,024 + 512 / stage |
| stage full/empty | 16 / stage |
| P 合计 | 33,296 / stage |
| dispatch 暂存及专家计数 | 19,456，固定 |
| C/D union | 6,144，固定 |
| amax / 固定 barrier / task-info / pointer | 768 / 224 / 64 / 4，固定 |
| F_fixed | 26,660 |
| 选择6级后的 host 总预算 | 226,436 |

若反事实地把 L2 store 也改成24行，C/D 变成12,288，F_fixed增至32,804，只能装5级。源码的非对称 store 在本例省6,144字节，跨过5→6级的阈值；其他形状可能只省空间而不改变整数 stage 数。L2 更小的 store tile 同时意味着更多 store 迭代，并非无成本节省。

更多 TMA stages 给 loader 更多可提前装入的 K tile，可覆盖加载延迟；代价是每级重复的 smem 数据/SF/barriers 和流水管理。若只有很少 K 块、epilogue或通信是瓶颈，增加 stage 不保证收益。这里 grid 使用所选 SM 数的持久 CTA，不宜机械套用“stage加1，常驻CTA数必减1”；实际受 smem、register、TMEM、cluster 和 grid 共同约束。

stage 还必须分清资源：TMA stage 数可变；TMEM accumulator 固定两级；scheduler task-info 固定两级；L1 store 暂存固定两级；routed ring 容量由另一套 live-block 估算决定。FP8 的 TMEM 另需 SFA/SFB 列，B=240时 accumulator 为480列、SF为8+4列，492列由 helper 向上对齐到512列分配。把 TMA stage 从5增到6不增加 accumulator 或 task-info 槽，也不自动扩大全局 ring。（FP8 体 epilogue/scheduler 常量、TMEM columns、`advance_pipeline`；`common/utils.cuh:get_num_aligned_tmem_cols`；host launcher `grid_dim`；ring 容量见前页。）

## PyTorch 与自定义算子的边界

| 工作 | 所选路径的执行者 |
| --- | --- |
| 模块/参数、输出分配、视图、权重 reshape/transpose/stack/copy/clone | Python/PyTorch；这些布局 helper 的内部是普通 PyTorch 操作 |
| 普通 norm/cast、融合 mHC norm/cast 直写两种 SF 布局 | 分别为 TileLang 自定义核、DeepGEMM Mega mHC CUDA 核 |
| 选择 B/store tiles/stages、tensor map、JIT 和当前流 launch | DeepGEMM C++ host 与随 pin DeepJIT |
| shared/routed 领取/发布、pull、q/SF 传输、MMA、SwiGLU/加权/重算 SF、回源与 combine | DeepGEMM 同一个 Mega CUDA 核；设备 warp 协作 |
| TMA、UTCCP、block-scaled UMMA、TMEM/barrier | 原生设备指令及 CUDA/CUTLASS 封装，无逐 tile Python 调度 |

[CPU 教学脚本](../assets/deepinfer-mega-moe-shared-fp8-resources/small-request-example.py)复用 A5 的原 FP64 贡献，检查提前/尾部阈值、shared 完整计数依赖、两个 packed words 的搬运与错误行反例、scale 指数边界及加权后的变化，并按 host 公式核5/6级预算。它不执行真实 FP8 舍入、BF16 epilogue、FP4 解包、GPU scheduler、TMA/UMMA、内存模型、流/Graph或通信，也没有性能/质量结果。

本轮已连接所列排程、SF 数据流与 host 资源预算，未声称所有形状、locality/work-stealing、PDL/Graph 或异常流水均已验证。所选[FP4权重契约](deepinfer-mega-moe-fp4-weight-contract.md)已连接压缩字节、TMA padding、E2M1 MMA、同行SF和两种字节账，并澄清“1B/元素”只指平均占用。[SwiGLU数值边界](deepinfer-mega-moe-swiglu-numerics.md)已续核BF16舍入/clamp、模板fast_math与编译器全局选项、FP32加权/amax、FP8中点与scale切换及后续BF16边界；给定累加器的CPU参考不代替真实GPU数值验证。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；DeepGEMM 随父 pin 为 `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，DeepJIT 随其 pin 为 `2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`。2026-10-21 续读 `v4_modules/mlp.py` 的权重转换/cast/Mega调用、`hc.py` 融合接口、`tilelang_ops/norm.py` SF布局契约；DeepGEMM 的 `mega/__init__.py` 转换 helpers、`csrc/apis/mega_moe.hpp` 视图、`jit_kernels/heuristics/{mega_moe,sm100}.hpp`、FP8/FP4 Mega launcher、共享 scheduler 及 `sm100_fp8_fp4_mega_moe.cuh` 的 pull/TMA/MMA/epilogues、`common/math.cuh` UE8M0 helper与 Mega mHC norm SF 双写局部。静态核查和 CPU 教学分别登记，未编译/运行上游或测设备性能。FP4 padding的修订另据CUDA 13.0.2归档的PTX ISA9.0 §5.5.1.1.1/§9.7.16.10.4.4与Driver tensor-map类型契约，固定文档身份见FP4续页。
- NVIDIA CUDA 13.0.2归档，PTX ISA9.0 `https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html`、Driver Tensor Map页 `https://docs.nvidia.com/cuda/archive/13.0.2/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html`（页头v13.0.97），2026-10-21保存的原HTML和图5/202；本页仅据所列padding与类型契约澄清1B平均占用，其余核读范围由FP4续页登记。
