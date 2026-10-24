---
title: DeepInfer MoE：分段 DeepEP combine 与 shared out_acc 数值路径
type: implementation
tags:
  - moe
  - expert-parallelism
  - floating-point
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/articles/2026-10-21/cuda13-low-precision-math
  - raw/articles/2026-10-21/cuda13-fp4-tensor-contract
updated: 2026-10-24
---

# DeepInfer MoE：分段 DeepEP combine 与 shared out_acc 数值路径

三条路径都将 routed 专家和 shared MLP 的贡献合成原 token 的输出，但不保证拥有相同的中间舍入。融合 Mega 将 shared 与每个 routed BF16 slot 放进一次 FP32 归约；分段 DeepEP 可以先按 owner、再按通信域归约成 BF16，最终把 shared 作为 bias 加入；保留的未融合 shared 分支则先取得 routed-only BF16 输出，再让 shared down 通过 `out_acc` 加入。额外的中间舍入和归约分组可能改变结果，但不是每个输入都会出现差异。

固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`、DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。接[GEMM2与combine数值](deepinfer-mega-moe-down-combine-numerics.md)，仍沿 A5 的 source rank1/row3、expert1/3与slot0/1；先固定各分支的BF16贡献来隔离combine。实际分段SwiGLU使用外部TileKernels，真实GEMM与Mega也不同；未证明端到端逐位一致。

## 先区分实际入口与保留分支

`mlp.py:DeepseekMoE.__init__` 在支持的dtype组合且EP组位于一个NVL域时选Mega；否则进入显式dispatch/grouped GEMM/combine。对有shared的Mega实例，构造函数直接设置 `self.fuse_shared=self.has_shared`，随后做权重转换和buffer准备。对父源码搜索未发现其他 `fuse_shared` 赋值。

因此 `mega_moe_forward` 中的 `if not self.fuse_shared: shared_forward(...out_acc=out)` 是保留分支。有shared时，当前正常构造不会关闭融合；没有shared时该调用直接返回None。这里分析“以正确未融合权重布局、kwargs和sym_buffer初始化后”的数值契约，不声称现有公开配置已经让A5走过它。只在初始化后改一个bool会留下其他状态不匹配，不能据此构造有效对照。（`mlp.py:180–196,240–272,301–313,529–563`。）

## 分段 DeepEP：shared 是最终 bias，不是再乘一次路由权重

分段路径先对展开后的专家行计算down，输出张量为BF16；另算shared MLP得到BF16 `shared_out`。主调用为：

```python
event_overlap = ep_buffer.combine(
    x=moe_out_hidden, handle=handle, bias=shared_out,
    async_with_compute_stream=True, defer_epilogue=True, ...)
combined, _ = event_overlap.current_stream_wait()
```

这是调用关系示意。`mlp.py:combine/forward` 没有把 `topk_weights` 再传给combine：权重已在SwiGLU后应用。DeepEP `_unpack_bias` 将shared放到 `bias_0`，`bias_1=None`；这里的bias是整份shared输出，不是线性层参数bias。原shared参数容器的两个线性层都设置 `bias=False`。（`mlp.py:417–456,489–526,580–615`；`moe.py:ReplicatedSharedExpert`；DeepEP `buffers/ep.py:760–837`。）

通信主核先将数据回传到接收buffer；最终 `combine_reduce_epilogue` 才分配/产生BF16输出。`defer_epilogue=True` 把最终kernel的启动延到 `current_stream_wait()` 的hook；它不表示CPU用PyTorch求和，也不增加一次数据格式转换。bias张量由闭包保留，wait建立通信完成依赖后再消费。（DeepEP `csrc/buffers/ep.hpp:901–979`；`combine_reduce_epilogue.cuh:55–115`；事件接口背景见[BucketBuffer与wait](deepinfer-bucketbuffer-communication.md)。）

### 允许多次归约时，BF16 部分和会进入通信

DeepInfer创建EPBuffer时传：

```python
allow_multiple_reduction = not (
    DEEPINFER_BATCH_INVARIANT
    and DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL > 0)
```

所以不能只看DeepEP库默认值，也不能把batch invariant单独当作关闭开关。该表达式同时涉及EPLB周期；运行时实际环境值本轮未读取。（`parallel_utils/userbuffer.py:63–85`。）

当前MoE dispatch使用 `do_expand=True`。非hybrid `combine.cuh:114–205` 中：同一源token在owner只有一条贡献时原样复制；若允许多次归约且有多条，则先在owner调用 `combine_reduce`，写回BF16部分和。若禁止多次归约，则将每条专家贡献分别按原top-k slot回传。

`combine_utils.cuh:65–188` 对归约做两种实现：

- **没有bias且最多两条有效贡献：**直接对 `nv_bfloat162` 做 `+=`，输出仍为BF16。这里是两项相加后的一次结果舍入，不是长期保存BF16累计器做任意多项求和。
- **有bias或超过两条：**先用FP32累计 `bias_0`、`bias_1`，再累计所选贡献，最后 `__float22bfloat162_rn`。SM100的 `ptx::accumulate` 是与Mega相同的 `add.rn.f32.bf16`；其他架构的helper为扩宽后FP32加法。

本项目最终归约有shared bias时一定走第二种；owner局部归约没有bias，可能走第一种。即使局部走FP32，写入通信buffer的部分和仍是BF16。

hybrid分支还可能先把同一scale-out域内不同owner的部分和归约成BF16，再通过RDMA回到source，最后加shared bias。`hybrid_combine.cuh:234–290,450–548` 中，禁止多次归约时转发各slot，允许时调用同一 `combine_reduce`。这里只核与数值分组有关的主线，不将其扩成完整网络/异常同步验证。

### 去重保留最后一个 top-k slot，随后按 slot 递增读

局部多条归约先按有效top-k lane递增读取。最终epilogue则根据owner或scale-out域去重；`ptx::deduplicate` 使用 `bfind` 选择匹配mask的最高lane，即**保留同组最后一个top-k slot**，不是第一个，也不是按rank数值排序。之后 `compute_topk_slots` 用 `__ffs` 按保留slot递增建立读取次序。rank layout只改变buffer寻址，不把求和顺序改成rank递增。（DeepEP `common/ptx.cuh:537–546`；`combine_utils.cuh:45–59`；`combine_reduce_epilogue.cuh:62–98`。）

例如独立owner序列 `[0,1,0]`，owner0先合slot0/2，owner1只有slot1；最终代表slot为 `[1,2]`，读取owner1后再读owner0。若对应贡献为 `[0,-2^24,1]`、shared为 `2^24`，该次序的CPU参考得1；误当“保留第一个slot”会得0。这里的大动态范围是教学探针，不是A5观测值。

禁止多次归约且使用expanded layout时，最终不做owner去重，按原有效top-k slot求和。若shared BF16和每个routed BF16与Mega相同，所选SM100最终epilogue就能具有同样的shared优先/slot递增FP32顺序；这只建立局部一致条件，不证明两个框架产生了相同输入。

## 未融合 shared：out_acc 不保证 FP32 乘积与旧输出一次相加

`shared_forward` 做独立gate/up、外部SwiGLU/可选量化，再调用 `shared_down_proj(...out_acc=out)`。`ReplicatedLinear.apply_weight_fp8` 直接令输出 `out=out_acc`，把同一张量同时作为DeepGEMM的D和C传入；没有Python层的 `out += shared`。BF16方法也传C/D，另有一般参数bias分支，但本shared层没有该参数。（`layers/linear.py:116–185`；`mlp.py:513–563`。）

对这里主要追踪的 **SM100 FP8 shared down**，`fp8_fp4_gemm_nt` 的C存在会令 `with_accumulation=True`。C/D同地址时不复制；不同地址时host才先把C复制到D。默认epilogue是Identity，不额外传alpha、随机舍入或FP8输出。（DeepGEMM `csrc/apis/gemm.hpp:17–52,78–130`；`jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp:100–124`；`epilogue_class.hpp:137–155`。）

设备体的普通与swap-AB epilogue都先执行 `cast_bf16`，将shared的FP32乘积转BF16到SMEM；随后 `kWithAccumulation` 选择 `SM90_TMA_REDUCE_ADD_2D`，向BF16 tensor map执行原生加法。它不是先把旧BF16 routed输出加入FP32 shared寄存器、最后才转BF16。（`epilogue/sm100_store_cd.cuh:157–182`；`sm100_store_cd_swap_ab.cuh:154–201`；`operators.cuh:Identity`。）

用Rb/R32表示BF16/FP32最近偶数舍入，T_B表示原生BF16 TMA加法，b_s/b_k表示各分支已落BF16的贡献，z_s为独立shared down的FP32结果。两种结构为：

```text
融合Mega：  y = Rb(FP32按序累计 [b_s, b_0, b_1, ...])
未融合：   r = Rb(FP32按序累计 [b_0, b_1, ...])
           s = Rb(z_s)
           y = T_B(r, s)
```

差别包括shared后加入、routed子和先落BF16，以及shared乘积先落BF16。融合Mega自己也先把shared乘积落BF16；因此后一个边界不是未融合独有，不能把融合解释成“shared保留FP32直达最终输出”。

CUTLASS随pin `copy_sm90_tma.hpp:1304–1321` 直接发出 `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group`，数据类型由tensor map给出。所存PTX9.0 §9.7.9.25.5.3确认BF16元素的inline add；该tensor段未逐项重述舍入/异常规则，本页不把非tensor bulk指令的所有规则直接套入。CPU把T_B按BF16 RN作有限正常值参考；下文A5与out_acc抵消探针的最后两项和恰可表示，不依赖最终中点规则，也不声称测过原生TMA的全部语义。

**BF16 shared down须另分后端。** 若进入DeepGEMM自己的SM100 BF16核，同样使用上述store epilogue；非deterministic、SM预算未缩减且epilogue可表示简单alpha线性组合时，host则尝试cuBLASLt。后续[BF16 shared down分派](deepinfer-bf16-shared-down-backends.md)核出wrapper的BF16矩阵加FAST_TF32配置未列在CUDA13.0.2 cuBLASLt支持表中；源码无失败后自动回退。库请求能否成功、实际算法与内部舍入仍未取得设备证据，不能把TMA边界强加给库，也不能从枚举名推定BF16被换成TF32。（`gemm.hpp:515–535`；`smxx_cublaslt.hpp:call_cublaslt_api`。）

## A5 主例相同，独立抵消探针可以不同

固定上一轮得到的BF16贡献，A5各分支为：

```text
shared：  [ .3125,   -.375,      0,       -.0625  ]
expert1： [ .75,     -.140625,  .609375,  .890625]
expert3： [-2.03125,-1.46875,  1.75,     -.28125 ]
```

原四rank布局中expert1在owner1、expert3在owner3，各owner只有一项；若hybrid域分别为0/1，也没有域内多项合并。固定上述输入时，分段DeepEP最终先加shared，再加两条routed，与Mega的局部求和一致。未融合的routed子和为 `[-1.28125,-1.609375,2.359375,.609375]`，本例又恰好可由BF16精确表示，因此CPU三路径都得：

```text
[-.96875,-1.984375,2.359375,.546875]
```

这是固定输入的教学对照，不表示在原单NVL域配置下实际绕过了自动Mega选择，更不表示真实分段的外部SwiGLU/权重路径已产生相同中间量。

另给定一个输出通道的BF16贡献 `shared=-1、slot0=1、slot1=2^-9`：

| 情况 | 关键过程 | CPU结果 |
| --- | --- | --- |
| 融合Mega；或DeepEP两条在不同owner/域、没有中途合并 | `-1+1+2^-9`，FP32累计后最终转换 | `2^-9=.001953125` |
| DeepEP两条在同一owner，允许多次归约 | routed部分和 `1.001953125` 先落BF16为1，再与shared相消 | 0 |
| DeepEP不同owner但同一hybrid域，允许域内归约 | 域部分和同样先落BF16 | 0 |
| 禁止多次归约，保留两个expanded slot | 最终shared优先的单次归约 | `2^-9` |
| 未融合shared、所选SM100自定义GEMM路径 | routed-only先落BF16为1，再与shared的−1原生相加 | 0 |

同owner探针假设扩大到E8/EP4等允许一rank持有两个不同专家的布局；没有把原E4/EP4的一rank一专家布局偷偷改成不合法放置。域内探针也另给拓扑/放置，不改写A5原归属。

多级归约并非一定更差。独立贡献 `[2^24,1,-2^24]`、shared=0，平坦FP32顺序会丢掉中间1；若两大数在同owner先相消，最后得到1。额外舍入与重排共同作用，不能仅按边界数给质量排序。[EPLB迁移](deepinfer-eplb-expert-migration.md)改变物理owner/域时，也可能改变归约分组；关闭多次归约能移除这里由放置改变的分组，不能保证完整模型跨batch、算法和后端逐位一致。

## 操作归属与剩余范围

| 操作 | 执行者 |
| --- | --- |
| 模块/参数与张量分配、C/D别名、view/stride、选项与handle传递 | Python/PyTorch；不执行专家求和 |
| 分段专家down | DeepGEMM grouped GEMM自定义核，结果BF16；外部TileKernels处理此前SwiGLU |
| DeepEP owner/域部分归约、最终bias优先归约及复制 | DeepEP自定义CUDA核；native通信，BF16 pair加法或FP32 helper |
| `current_stream_wait()` | Python/C++组织等待与hook，设备归约仍由自定义核执行 |
| SM100 FP8 shared `out_acc` | DeepGEMM自定义GEMM、BF16转换与硬件TMA reduce-add，无普通 `torch.add` |
| BF16 shared可选cuBLASLt | DeepGEMM wrapper调用NVIDIA库；不是PyTorch普通matmul，也不是本轮已读的自定义epilogue |

[CPU教学脚本](../assets/deepinfer-moe-combine-paths/small-token-example.py)复用A5的codec/贡献，核固定输入三路径一致、owner/域BF16部分和损失、去重最高lane的顺序、分组也可能改善抵消，以及out_acc没有保留shared FP32的反例。代码是数值与索引教学模型，不模拟真实packet、buffer、PTX执行或所有特殊值。

本轮未运行PyTorch、TileKernels、DeepEP/DeepGEMM、CUDA、多卡/Graph或性能/质量测试。后续优先在实际选中的后端上记录中间输入、owner/域部分和、shared输出、routed-only BF16与最终结果；同时固定物理放置和 `allow_multiple_reduction`，否则无法把GEMM差异与归约差异分开。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`；随pin DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509` 与DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`。2026-10-21定向核mlp/shared初始化、ReplicatedLinear、userbuffer选项，DeepEP Python/C++ combine、非hybrid与hybrid数值归约主线/helper/去重，以及DeepGEMM host/SM100 epilogue/CUTLASS TMA wrapper和cuBLASLt调用参数；未全读网络内部或运行上游。
- NVIDIA CUDA13.0.2归档Math API13.0 BF16 conversion，`https://docs.nvidia.com/cuda/archive/13.0.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html`；复用2026-10-21原件的最近偶数/扩宽契约。
- NVIDIA CUDA13.0.2归档PTX ISA9.0，`https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html`；复用2026-10-21原件，核混合精度add及§9.7.9.25.5.3 tensor reduce-add；另辨别非tensor §9.7.9.25.4.2，不用新版本或非tensor规则填补未明确的原生行为。
