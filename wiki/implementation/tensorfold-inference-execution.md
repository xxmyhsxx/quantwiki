---
title: TensorFold：多行验证、量化矩阵乘法与递归状态续接
type: implementation
tags:
  - inference
  - weight-quantization
  - speculative-decoding
  - kv-cache
  - metal
sources:
  - raw/repositories/2026-10-29/tensorfold
  - raw/repositories/2026-09-21/vllm
updated: 2026-10-29
---

# TensorFold：多行验证、量化矩阵乘法与递归状态续接

TensorFold 是大模型推理引擎：读取模型参数，把请求变成 token，调用设备算子，并管理生成过程中的状态。固定 README 的原生服务面向 Apple Silicon/Metal 和 NVIDIA/CUDA，服务过程无需 Python 或 MLX 安装；“MLX 量化格式”与“调用 MLX 执行”是两回事。模型、格式和设备仍须匹配具体后端。

它可能加速的关键，是让一次昂贵的主模型执行产生更多有效 token，同时降低权重读取、状态保存和 CPU/GPU 往返的成本。本页沿 **Nemotron-H 的 Metal 路径**解释这些机制：MTP 提议、主模型多行验证、4 位矩阵乘法、Mamba 延迟提交和局部重放，以及单路 GPU 主导循环。共享调度与单路专用循环分别说明，不能把其中一条的条件套到另一条。

与 vLLM 的比较见 §11：两个框架都具备合批、推测和量化能力，重点对照输入行的来源、有效产出、状态管理和跨轮执行。该节使用另一个固定版本 `vLLM 568afb3a`，不把本页的模型专用路径推广到 TensorFold 全部后端。

依据 commit `a881b6fe41c345e585733078f822062809e10b90`，下文 Zig 源码路径相对于 `zig/src/`，`kernels/` 路径相对于 `zig/`。这是静态研读与明确标注的教学推导；未编译、运行模型或测量设备性能，也未覆盖全部模型、CUDA、跨机、视觉、语音与 Living Weights 分支。

## 1. 从请求到主模型：哪些工作属于引擎

模型参数是训练得到的数字，GPU 执行用这些数字定义的运算，引擎组织数据与调用。Token 是模型词表中的编号，可能对应一个字、词的一部分或其他片段。每个输入位置经过模型得到一行隐藏向量，即一组表示此前上下文的数字；最终词表投影为每个候选 token 打分，再由贪心选择或采样选出下一 token。更完整的前向定义见[自回归推理](../fundamentals/model/transformer-autoregressive-inference.md)。

Prefill 处理已知输入，最后一行产生首个回答 token 的分数；decode 把新选出的 token 再送入模型，计算后一个。因此，**选出了一个 token 与已经为它形成计算状态，不是同一时刻**。参数通常跨请求共用；K/V、递归状态和生成进度则属于具体请求。

固定原生服务入口是 `server/main.zig:main`，而非用于 token-ID 运行的另一份 `main.zig`。服务入口解析模型目录和模型类型，并行加载 tokenizer/聊天模板与设备引擎，最后交给 HTTP 服务。`server/chat.zig:prepare` 渲染消息、检查上下文容量、解析采样设置，并构造 `engine_api.Request`；`generate` 调用 `Engine.submit`，通过事件接收 token、prefill 与结束信息。

```mermaid
flowchart LR
    A[消息与生成设置] --> B[模板与分词]
    B --> C[请求队列与准入]
    C --> D[恢复前缀并完成prefill]
    D --> E[选出首token]
    E --> F[MTP或复制候选]
    F --> G[主模型验证]
    G --> H[接受路径与状态续接]
    H --> F
    H --> I[输出与停止]
```

在所选 Metal 初始化中，`native/metal.zig:open` 建立模型、后端、轮次配置、`lanes.Engine` 和 `LaneHost`，按状态内存估算可接纳的请求数。`LaneHost` 用一个引擎线程拥有计算核心；HTTP 线程提交任务，队列区分等待、已接纳和仍在 prefill 的请求。`--parallel` 限制活跃请求，不表示全部连接都已在 GPU 上执行；固定 README 的 `auto` 最多请求八路，实际数量受设备和模型容量限制。

## 2. 一次验证怎样得到多个正式输出

### 2.1 先把输入行、输出 token 和状态位置对齐

设主模型已有长度为 $L$ 的有效历史，$P$ 是已选出但尚未输入主模型的 token。草稿提出 $A,B,C$，验证输入为四行：

$$[P,A,B,C].$$

第 0 行输出的是“历史加 $P$ 之后，下一个 token 应选什么”，第 1 行输出的是“历史加 $P,A$ 之后应选什么”。所有输入编号在验证开始前已给定，因此可以成批计算假设前缀；Attention 仍限制每行只能读取对应因果历史，Mamba 仍按前后关系递推，层与层也仍有依赖。“多行验证”不表示所有运算互不依赖。

假设目标选择如下，字母只是教学 token ID：

| 验证行 | 本行输入 | 主模型选出的下一 token | 是否能沿草稿继续 |
| --- | --- | --- | --- |
| 0 | P | A | 能：候选 A 与目标选择相同 |
| 1 | A | X | 不能：候选 B 与 X 不同 |
| 2 | B | 任意值 | 前缀已不成立，不使用 |
| 3 | C | 任意值 | 前缀已不成立，不使用 |

本轮新输出是 **A、X**；接受的输入路径是 **P、A**。$P$ 已在上一轮输出，不再重复输出；$X$ 是主模型在有效前缀后的选择，无需再验证，但要在下一轮输入才能计算它后面的内容。有效 KV 长度变成 $L+2$，而 $X$ 仍是 pending token。

`core/lanes/accept.zig:acceptPath` 从行 0 出发，寻找 token 等于当前行目标选择的子节点，没有匹配子节点就停止。`engine.zig:conclude` 收集路径上对应的目标选择，再追加末行的目标选择；更新 `cache_len` 与 `pending`。树候选也按父子关系匹配，不允许在不同分支之间任意拼接 token。输出预算、EOS 等停止条件可截短实际输出，不能无条件认为每轮都输出完整接受路径。

### 2.2 为什么没有把完整主模型再串行跑四次

对线性层，串行生成四步需要四次读取/调用；给定四行候选后，可以计算 $Y=XW^T$，其中 $X$ 有四行，共用同一份 $W$。在小 batch decode 的权重带宽或启动开销占主导时，四行验证的时间可以小于四个独立单行轮次之和。代价是猜错后的行也已计算，还要付草稿与状态维护成本。

共用权重不等于只算一份点积：每行仍有自己的输入、乘加、非线性和模型状态；因果 Attention 与 Mamba 的依赖也仍在。多行核可减少从慢层存储重复读取同一权重块的流量，以及分开的调用/等待。具体能复用多少由 tile、缓存和设备决定；四行仍可能被补到 16 行计算块，不能把它理解为严格只读一次权重或精确四倍加速。

从权重搬运看，若某层每次从慢层存储读取 $B_W$ 字节，普通单行每个输出约分摊 $B_W$；多行核若能让同一权重块服务整个窗口，而本轮产出 $k$ 个有效 token，权重侧便约分摊 $B_W/k$。这是忽略缓存命中、额外读取与草稿权重的教学近似。算术量并未同时除以 $k$：各候选行仍各有点积，拒绝行也已付费。因此，当瓶颈从权重带宽转到算力、长上下文 Attention 或专家工作时，增加候选行的收益会缩小。

无停止截断时，若接受草稿数为 $A$，新输出数为 $A+1$。长序列平均成本应比较

$$\bar t\approx\frac{\sum_r T_r}{\sum_r(A_r+1)},$$

其中 $T_r$ 包含草稿、验证、接受判断、状态操作和必要等待。不能只用接受率，也不能把平均倍率直接乘到所有请求上。一般成本关系见[推测解码](../fundamentals/model/speculative-decoding-proposals-verification-and-cost.md)。

### 2.3 “exact”需要哪些条件

本实现采用“目标自己选择，再与候选比较”的路径。所读 host sampler 用 `(seed, position, token_id)` 生成 keyed 随机量，过滤后按带 Gumbel 扰动的分数选择；它避免把随机数依次从一个全局流取出，因而候选数或请求交错不必改变另一位置的随机键。（`core/lanes/sampling.zig:choose/chooseOrdered/keyBits`。）

这与常见的按 $\min(1,p/q)$ 接受、拒绝后按修正分布采样的方案不同，不能把该接受公式套到 `acceptPath`。Key 相同仍不充分：目标 logits、允许词集合、采样参数、位置和数值运算也须一致。串行与多行路径若发生舍入差异，接近的两个分数可能交换排名；重复使用同一个 seed 不能修复这一点。

固定 README 把关闭草稿、恢复前缀与并发/单独运行的一致列为引擎契约，并要求固定 checkpoint、后端、设置和 runtime。算法上的保持条件是“有效位置的目标选择与逐 token 基线相同”；实现契约则要求实际计算满足它。这里说明源码怎样服务于该契约，不是本轮对所有形状和设备的逐 bit 证明。相对量化 checkpoint 的一致，也不意味着恢复了原 BF16 模型的输出，更不意味着回答事实正确。

## 3. 4 位权重怎样真正参与矩阵乘法

### 3.1 存储与执行布局

以所选 MLX affine 4-bit、group=64 分支为例，$W\in\mathbb R^{N\times K}$ 每个输出通道沿输入轴分组。每 64 个权重使用 64 个四位码，以及一个 BF16 scale 和一个 BF16 bias：

$$\widehat w_{n,j}=s_{n,g}q_{n,j}+b_{n,g},\quad g=\lfloor j/64\rfloor,\quad q\in\{0,\ldots,15\}.$$

一个 `u32` 存八个码，低四位先放。组内码占 32 字节，scale/bias 共 4 字节，总计 36 字节；同组 64 个 BF16 原权重占 128 字节，因此该局部表示的比例为 $128/36\approx3.56$，不是 4。其他张量、对齐、执行副本和请求状态都未计入这一比例。量化编码与误差的基础见[均匀量化与分组](../fundamentals/quantization/uniform-quantization-and-groups.md)。

`families/nemotron/weights.zig:Builder.linear` 为此分支准备按 64×64 块组织的打包权重，尺度/偏移排为 `[K/64,N,2]`，以便内核按输入组读取各输出通道的元数据。`Builder.quantized/width` 要求实际码、尺度、偏移的 dtype/shape 与配置一致；其他位宽或粒度进入 `rowLinear/rowRefs`。设备没有对应矩阵能力时，也有 row kernel 分支，不能认为所有 Metal 设备执行相同指令。

### 3.2 为什么预先计算输入组内和

对一个输入行 $m$、输出通道 $n$，在实数代数中：

$$Y_{m,n}=\sum_g\left[s_{n,g}\underbrace{\sum_{j\in g}X_{m,j}q_{n,j}}_{P_{m,n,g}}+b_{n,g}\underbrace{\sum_{j\in g}X_{m,j}}_{XS_{g,m}}\right].$$

$XS$ 是**每行、每组 64 个输入**之和，不是整行 $K$ 个数之和。它只依赖输入，与输出通道无关，因而所有输出通道可以共用；每个通道仍使用自己的 $s_{n,g},b_{n,g}$。`xsum_2688.metal` 对每组依次累加 BF16 输入到 FP32，保存为 `[K/64,MP]`，其中 $MP=16\lceil M/16\rceil$，padding 行填零。

以 `kernels/metal/nemotron/coop_qkv_1_0.metal` 为具体设备源码：$K=2688,N=4608$，每组 64，输入为 BF16；`matmul2d` 直接接收 `uint4b_format` 的打包码，产生 FP32 的 $P$，随后执行相当于

```text
C = fma(scale, P, fma(bias, XS, C))
```

的组累加，最终转 BF16 写回。它没有先分配并填充一整块 BF16 反量化权重。上述代数等价不保证与“先逐权重反量化并舍入、再 GEMM”逐 bit 相同；这里的 BF16 边界、FMA 和归约次序是执行定义的一部分。

该具体 kernel 用 16 行×64 输出通道的计算块；K 的 42 组分给四个 slice，slice 范围按整数分界计算，局部 FP32 部分和再按顺序汇合。`Forward.coop` 依实际行数选择 16/32 行块，部分形状还可把 K slice 分到独立 threadgroup，再由 combine 内核归约。小行数仍有填充成本；增加候选行能够利用更多行槽，但不是每增加一行都免费。（`families/nemotron/forward.zig:coop/coopSplit/coopParts`。）

这条优化首先减少权重存储与搬运，并让多行输入复用打包权重；其净收益取决于设备矩阵能力、M/N/K、拆分和额外归约。这里只核了上述具体核与调用，未测得相对某个 BF16/MLX 基线的速度倍率。

## 4. 验证行实际经过什么模型

`Forward.body` 不是重复执行一种标准 Transformer block。它从配置给出的 `mamba/moe/attention` 层序列分派：embedding 得到残差流 `h`，归一化到 `x`，计算输入组内和；每层产生更新，残差相加并衔接下一层归一化，最后得到最终归一化隐藏行。配置和参数决定层类型，本页不从模型名字补猜层数。

| 层 | 所核执行过程 | 跨 token 状态 |
| --- | --- | --- |
| Attention | 合并 QKV 投影；各请求写自己的 KV 区间；按因果范围或树祖先读历史；输出投影 | 各层 K/V 与有效长度 |
| Mamba | 输入投影；短卷积与 SiLU；状态递推及门控；分组归一化；输出投影 | 卷积历史、SSM 状态、重放输入 |
| MoE | Router 算专家分数并选专家；共享专家与路由专家执行上/下投影；按路由权重合并 | 当前行的路由/激活为临时数据 |

该 MoE 路径的共享上投影融合 **ReLU²**，不是凭常见模型经验套成 SwiGLU。多行时 `route_group` 把属于同一专家的 token–expert pair 整理为成员列表；专家核可共用解包后的权重处理多个成员。Router 与共享上投影都只读当前输入，编码器通过 `alongside` 省掉两者之间不必要的 barrier；共享下投影与路由专家上投影也有对应的独立安排。真实并行收益仍受硬件资源限制。（`layers.zig:moe/experts4/upRelu2`；`encoder.zig:Enc.run/alongside`。）

Mamba 的递推是理解拒绝候选的关键。将 `nemotron_tree.metal:tf_tree_scan` 的单 head、单通道分量写成数学关系，略去索引与舍入：

$$\Delta_t=\operatorname{softplus}(r_t+\beta),\quad a_t=\exp[-\exp(A_{\log})\Delta_t],$$
$$S_{t,d,s}=a_tS_{t-1,d,s}+\Delta_t x_{t,d}B_{t,s},\qquad y_{t,d}=\sum_sS_{t,d,s}C_{t,s}+D_dx_{t,d}.$$

$r_t$ 来自输入投影；$x_t,B_t,C_t$ 来自短卷积及激活；$S$ 是 FP32 递归状态。所选 Metal 调用把时间步范围传为 `[0,+∞)`。设备代码还包含 BF16 的卷积输出、门控与输出舍入，不能把上式当作无舍入设备仿真。树分支通过父节点状态读取来隔离不同假设，不能让兄弟节点沿物理行顺序互相污染。

## 5. 为什么保留旧状态、下轮重放，比逐候选快照更合适

### 5.1 Attention 的截断办法不能直接用于 Mamba

Attention 可以把候选 KV 写在旧历史后面，确认后只保留有效长度；树的接受路径若不连续，就把路径行压紧。未接受字节即使留在内存中，也不能进入后续读取范围。

Mamba 的 $S_t$ 是前序状态不断更新的结果。若把 `[P,A,B,C]` 算到最后后只改一个长度，状态仍包含 B/C 的影响。最直接的办法是保存每个候选之后的完整 $S$，再选接受末尾的快照；但状态有 `heads×head_dim×state_dim` 个 FP32 数，且每个 Mamba 层都有一份。候选越多，逐行复制状态越贵。

一个构造的标量递推可以说明区别：$S_t=2S_{t-1}+x_t$、$S_0=0$，输入 P/A/B/C 的数值为 1/2/9/8，则中间状态依次为 1/4/17/42。只接受 P/A 需要状态 4，将长度改为 2 不会把 42 变回 4。这不是实际 Mamba 参数，只是说明“汇总状态”和“逐位置保存的 KV”不同：因果 Attention 中前两行的 KV 不依赖后两行，可以保留前两行、屏蔽后两行；递归计算的末状态则已经混入后缀。

### 5.2 固定实现保存的是“基态＋可重放输入”

所选 `verifyFn` 使用 `.lag`，其持久状态停在当前候选窗口之前。验证中的临时状态在寄存器等工作区推进，但不把当前窗口末尾的状态覆盖到旧基态。它保存本轮每行进入卷积的投影值 `RAW` 与时间步投影 `DTRAW`；两套 parity 缓冲交替读写，使本轮新输入不会覆盖上轮待重放数据。

`Cache.commit(keep)` 把逻辑长度增加 `keep`，记录 `replay=keep`；树路径另保存 `replay_map`。下一次 Mamba 调用先从持久基态重放这些被接受行，再处理新窗口。重放只做局部卷积、时间步/SSM 更新，不重新执行这些旧行的输入大投影、Attention、MoE 和输出投影；设备核也只为新窗口行输出供后续层使用的激活。（`state.zig:Cache.commit`；`layers.zig:Tables.of/mamba`；`tf_tree_conv/tf_tree_scan`。）

令 `len` 为逻辑有效长度，`replay` 为尚未落实到基态的行数。对这一正常 `.lag` 表示，基态对应的长度是 `len-replay`；完整可续接状态由基态、重放输入和路径映射共同构成。

| 时刻 | 逻辑 `len` | 基态代表的位置 | `replay` | 下一次需要先做什么 |
| --- | ---: | ---: | ---: | --- |
| 验证 P/A/B/C 前 | L | L | 0 | 直接处理新窗口 |
| 本轮接受输入 P/A 后 | L+2 | L | 2 | 从旧基态重放 P/A |
| 下一轮又接受三行后 | L+5 | L+2 | 3 | 从新基态重放新接受的三行 |

第二轮先把 P/A 重放完成的状态写到另一槽，再临时计算新候选；新候选末尾又不直接成为基态。这里没有先破坏旧基态再试图“逆转”B/C。代价从“每候选保存完整状态”转为“保存较小局部输入并重放接受部分”，是明确的计算、容量和带宽取舍，不是零成本回滚。

`backend.keepFn` 提交接受长度、更新重放映射，并在非连续树路径时记录 KV compaction；`compactNow` 在后续使用前搬好 KV 行。全部行接受时，共享轮次可能省掉显式 `keep`，由下次 `settle` 提交 pending outcome。逻辑提交与设备搬运发生时刻须一起看，不能从一个 host 字段判断所有设备状态已经写完。

### 5.3 活跃请求的延迟状态不等于可持久化快照

`snapshot.save` 要求 `cache.len==at`、`replay==0`、没有 pending，启用预测头时还要求 `mtp_len==at`。快照复制完整卷积历史、SSM、各 Attention KV 前缀及预测头 KV，不序列化上述未完成的 replay 组合。

因此不能说“回复结束就把最后的延迟状态直接存成前缀快照”。所核接入由 prefill 的保存点调用 `Job.kept`；若某轮结束后仍有 replay，这个状态不满足上述快照接口。恢复与其他保存策略必须按具体路径核对，不能把活跃计算状态、已缓存的 prompt 保存点和完整回答末尾混为一谈。

## 6. MTP 为什么便宜，又怎样修正自己的历史

主模型隐藏向量 $h_i\in\mathbb R^D$ 保留截至位置 $i$ 的上下文表示，已选 token $x_{i+1}$ 只是一个编号。MTP 把二者合用：

$$u_i=W_{eh}[\operatorname{Norm}_e(E(x_{i+1}));\operatorname{Norm}_h(h_i)]\in\mathbb R^D.$$

拼接向量为 $2D$ 维，投影回 $D$；随后经过预测头自己的 Attention、MoE 和归一化，再用 draft 词表投影提出 $x_{i+2}$。与重跑整个主模型相比，它只执行这段较短的网络。更深的草稿没有真实 $h_{i+1}$ 可用，便递用预测头自身的隐藏行和刚猜出的 token，因而会逐步偏离目标模型。（`mtp.zig:Head.prep/stepAt/chain`；`weights.zig:Mtp`。）

这里还有第二套缓存：主模型 KV 与 **MTP 头 KV** 分开。`chain` 在第一步后记录 `kept=mtp_len+1`，后续猜测可以临时写更多头 KV，但结束时将有效长度回到 `kept`。第一步使用真实主模型隐藏行和已确认后继 token；更深行使用预测头自己的中间表示，不能因 token 恰好猜对就认定两种隐藏向量相同。

仍用 P/A/B/C 的例子。上一轮以“真实前文末隐藏行＋已确定 P”为起点生成 A/B/C；其中更深的头缓存只临时使用。验证后得到真 $h_P,h_A$，以及主模型选择的后继 A/X：

1. `absorb(h_P,A)` 补入接受路径中较早一行的头 KV。
2. `chain(h_A,X)` 作为下一轮根，更新最后一行头 KV并提出 X 后面的草稿。
3. 旧的 B/C 猜测所对应的后续头缓存位置被后续写入覆盖，不作为有效历史继续读取。

一般情形中，`backend.draftFn` 按接受路径 gather 真隐藏行，对前 `keep-1` 对调用 `absorb`，最后一对进入 `chain`。`absorb` 只做形成头 KV 所需的 prep/QKV，不为每个旧位置重跑完整预测头 Attention/MoE/词表投影，因此没有“重新预测一个 token 再丢掉”的过程。这样既修正了头的上下文，又避免不必要的旧行计算。

同一对应关系解释了前缀缓存的 `lookahead=1`：保存前 `at` 个位置的主模型/头状态时，最后一行头 KV 已读了第 `at` 个 token。若位置从 0 开始，保存位置 0、1、2，需匹配 token 0、1、2、3，恢复后主模型仍从位置 3 开始处理。多匹配一个 token 是缓存依赖，不是主模型已经处理了四个位置。

## 7. 单路 GPU 循环怎样减少 CPU 往返

### 7.1 不能把共享 host 轮次当作唯一执行路径

共享路径中，`lanes.Engine.roundStreams` 为多个请求构建窗口，一次 `backend.verify` 后分别接受、维护状态和出草稿；设备后端 `verifyFn` 等待目标选择结果供 host 消费。各请求有自己的状态和采样设置，成批计算不合并对话历史。

但 `native/metal.zig` 在有 MTP head 时还注册 `Host.lone`，满足独占条件的贪心请求进入 `gpu_round.run`。该入口明确拒绝随机采样；host 还检查草稿开关、语法/工具约束、logprobs、thinking budget 等是否为 lone driver 支持。源码存在某条优化，不代表每个请求都会走它。

### 7.2 在 GPU 上决定下一轮需要的数据

`gpu_round.zig:Round.round` 的主要依赖顺序是：

```text
GPU根据上一轮state写本轮长度、位置和Mamba/Attention参数
主模型处理本轮窗口，计算每行目标选择
tf_round_accept：找接受路径，写bonus、有效长度和完成记录
整理接受路径的KV与真隐藏行
预测头吸收这些行，生成下一窗口
后续命令读取GPU刚写出的state继续
```

CPU 仍负责编码和提交命令，但无需每轮都先把目标 token 读回，再计算下一轮输入。两个窗口缓冲交替使用；GPU 在 record ring 里记录接受结果，host 按序读已完成记录并发送输出。默认 `ahead=2`，接近输出上限或准备交回调度器时收紧为先读完在途工作，避免继续无界排队。（`gpu_round_api.zig:Options`；`gpu_round.zig:run`。）

预测头还可在 GPU 上提前停止深猜：`tf_round_top1` 累积各层 top-1 概率，按配置 power 变换后与成本阈值比较，不继续时把后续层的 indirect dispatch 工作组数置零。`Round.bars` 的阈值由当前 token/ms 乘新增验证行成本及下一层预测成本得到。这里的置信度是收益代理，不是精确接受概率；置零也不表示 CPU 编码和所有控制核都没有成本。

新请求需要加入时，host 停止继续排轮，读完在途记录并 drain，再用 `handOver` 把逻辑长度、pending、MTP 长度、基态槽、parity 和 replay map 交回 lane core。所谓“减少 host wait”是避免每轮在关键路径上往返，**仍然有设备依赖、结果读取、资源释放和切换边界**。在途额外计算及延迟交回也属于这项优化的代价。

## 8. 草稿长度为什么不能固定得越长越好

共享 lane 规则 `depth.zig` 维护逐深度的条件接受估计 $p_j$：只有更早的草稿已通过，才用当前深度的成功/失败更新它。设草稿深度为 $d$，则其期望推进量模型为

$$E_d=1+\sum_{j=1}^{d}\prod_{i=1}^{j}p_i.$$

规则比较 $E_d/T_d$。有实际轮次计时则用平滑后的时间，否则用加载时测得的窗口成本加预测头逐步成本；首轮包含 prefill/decode 切换，不纳入同样的稳定轮次更新。代码还支持普通轮次收益门槛和周期性更深探测，是否启用由配置决定。`observeDepth` 的更新系数为 0.15，轮次时间的平滑系数为 0.2；这些是实现启发，不是最优性证明。

教学算例：若前三深度条件接受率为 0.8、0.7、0.5，则 $E_1=1.8,E_2=2.36,E_3=2.64$。若三种完整轮次耗时分别为 5、6、8 ms，则速率约为 0.360、0.393、0.330 token/ms，深度 2 胜过深度 3。若普通轮次只需 2 ms/token，则这些草稿配置又都不如普通执行。数字仅用于说明判据，不是 TensorFold 测量。

单路 GPU driver 的上限选择另由 `round_depth.zig` 承担。初始化用条件通过率 0.75 的先验和窗口/预测头成本选深度；随后保存最近八轮的推进量 $k_r$，对较短深度 $s$ 用 $\sum_r\min(k_r,s+1)/T_s$ 比较，必要时估计多一层的收益。连续窗口完全没有通过某个深度时，会标记 missed，避免反复尝试。它不把更多候选当作固定收益，也不是求得真实最优长度。

这套 host 选择给出 GPU 预测头的层数上限；§7 的 confidence stop 又可以在某一轮中提前结束。它与共享 lane 的 `depth.zig` 是不同策略，不能混写参数、采样条件和更新规则。本页未穷尽所有 copy、sibling、tree 和深度策略组合。

## 9. 前缀复用省的是哪段工作

前缀缓存保存中间数字，不是上一段回答的文本。只存 token 能恢复文本历史，但还要重新计算隐藏状态；保存状态才有机会跳过已有前缀的 prefill。若两次输入开头不同、后面仅有相同片段，片段的状态通常不同，不能当作相同前缀直接恢复。复制这段文字作草稿是另一种用法，仍须主模型验证。

`core/prompt_cache_index.zig:find` 按长度找最长可用保存点，检查实际 token 前缀、过期状态、允许的分块边界和按需启用的 decoded intervals。后者记录哪些位置采用 decode 算术；`LaneHost.spans` 仅在后端启用 `decoded_rows` 时传入，不能宣称所有后端都检查非空区间。模板中的角色标记、工具文本和其他输入处理都可能影响最终 token，不能仅按用户可见字符串判断命中。

所选 Nemotron Metal 注册 `planned=true,lookahead=1`：恢复点受当前分块起点约束，额外 token 匹配原因见 §6。分块会影响浮点执行次序，因此这些条件服务于恢复/新算的一致目标。后端在 fresh cache 上恢复 snapshot，再从恢复位置处理后续输入；恢复失败时从头 prefill。snapshot 复制的是卷积历史、SSM、主 KV 和 MTP KV，恢复不是只改一个游标。（`backend.zig:prefillFn`；`snapshot.zig:save/restore`。）

缓存受预算限制，命中也有复制/恢复成本。`Entry.borrowers` 保护已借出的条目，恢复或放弃后再归还引用；`Job.reported` 在后续 keep 可能淘汰旧条目前报告恢复结果。缓存省掉计算，但占用本可接纳更多请求的内存，所以冷启动、重发请求、续聊与并发吞吐必须分开测。

## 10. 怎样判断“快”的依据够不够

本页已从固定源码确认下列机制及其适用路径：

| 机制 | 主要减少什么 | 可能抵消收益的成本或条件 |
| --- | --- | --- |
| 多行目标验证 | 每个有效 token 分摊的主模型调用与权重读取 | 草稿开销、拒绝后缀、增加的 Attention/专家工作 |
| affine 4-bit 专用矩阵核 | 权重流量、整块反量化中间表示 | 元数据、组内和、padding、拆分归约及设备支持 |
| Mamba lag/replay | 每候选完整递归状态快照及复制 | 接受部分的局部卷积/SSM 重放与输入缓冲 |
| GPU 主导的单路循环 | 每轮等待 CPU 决定下一步的往返 | 限定请求类型、控制核、在途计算与交回延迟 |
| 融合与独立算子并行 | 中间访问、启动和不必要 barrier | 寄存器/线程组资源、形状与编译器行为 |
| 前缀状态复用 | 相同前缀的 prefill | 保存/恢复成本、内存预算和命中条件 |

源码能说明“实现试图省什么”，不能单独给出真实加速倍率。判断相对其他框架的优势，需要固定 checkpoint/量化、硬件、输入输出长度、采样、草稿开关、并发和缓存命中条件，分别记录首 token 延迟、生成速率、整请求时间及输出一致性。参见[服务性能评测](serving-performance-evaluation.md)。单请求 token/s、八请求合计吞吐和续聊恢复延迟不是同一指标。

本轮核对源码、P/A/X 状态算例、分组代数与深度成本算例；未运行 Zig、Metal/CUDA、模型、作者测试或 benchmark。尚未验证设备上的数值一致性和真实成本；未覆盖所有 Attention/专家内核、CUDA 和全部策略组合。下一项有价值的静态补读是 **固定一条实际调度配置，把 draft 深度/复制选择与每轮 kernel 计时边界对齐**；取得匹配设备后，才可用同输入的分项测量回答各机制实际贡献多少。

## 11. 与 vLLM 比较：输入行、状态和执行循环

### 11.1 真实请求行与候选行

本节将 TensorFold `a881b6fe` 的所选路径与 vLLM `568afb3a13806beb53bb2e6bd518269357b237c0` 的 V1 实现对照。vLLM 固定 README 与 `docs/features/speculative_decoding/` 已包含 MTP、其他提议器和动态深度；`docs/design/cuda_graphs.md` 说明图执行，量化内核另见 [AWQ 实现](awq-implementation.md)。因此不能把 §2–9 的优化统称为 TensorFold 独有，也不能从所选单路路径推出它只支持单请求。

两个框架的线性层最终都面对 $Y=XW^T$。数学上 $X$ 的行数 $M$ 可以来自不同工作：

| 本轮组成 | 输入行来自哪里 | 有效推进量 |
| --- | --- | --- |
| 四个请求各普通 decode 一步 | 四个已确定、尚未完成前向的 token | 无停止截断时，各请求产生一个新 token |
| 一个请求验证 P/A/B/C | 一个已确定输入 P，加三个候选输入 A/B/C | 只接受 A 时输出 A/X，拒绝后缀的计算已付费 |
| 四个请求各验证四行 | 各请求独立的已确定输入与候选 | 各自沿自己的接受路径推进，不能混合历史 |

跨请求真实行与请求内候选行都能增加权重复用，但后者有草稿与拒绝成本。Attention 还必须按请求和祖先关系隔离历史；输入行数相同不保证 Attention 成本、专家成员数或时间相同。vLLM 普通路径如何生成 `query_start_loc`、`positions`、`seq_lens` 和块表，见 [vLLM 推理执行](vllm-inference-execution.md) §2–5；本页 §2 解释候选输入与新输出的错位。

### 11.2 低并发为什么可能受益，高并发为什么要重新算账

以下是纯 decode、每请求相同草稿深度、没有 EOS/输出预算截断的教学模型。设 $N$ 为本轮安排的请求数，$d$ 为每请求候选数，$A_i\in[0,d]$ 为请求 $i$ 接受的候选数：

$$M=N(d+1),\qquad K_{\rm out}=\sum_{i=1}^{N}(A_i+1).$$

$M$ 是本轮目标验证的逻辑输入行数，$K_{\rm out}$ 是新输出数；两者不能互换。实际调度还可混入 prefill，GPU 还可 padding。普通生成的总速率约为 $N/T_0(N)$；推测生成应使用 $K_{\rm out}/T_1(N,d)$。只有在成本不重叠的简化模型中，才能把 $T_1$ 写成草稿、验证、状态与控制时间之和；异步实现应测整轮或长区间的实际墙钟时间，不能重复相加重叠事件。

低并发时，读权重和提交工作可能主导耗时，新增几行尚未用满设备算力；高并发时，真实请求已提供许多行，继续加候选可能把瓶颈推到计算、长历史 Attention 或 MoE。这个推理沿用 [roofline 的计算/带宽关系](../fundamentals/hardware/arithmetic-intensity-and-roofline.md)，不是某个并发数的通用阈值。

下面完全是构造时间，假设 $d=3$，每请求平均接受两个候选，即每轮平均输出三个 token：

| 本轮请求 N | 普通轮次 T₀ | 推测完整轮次 T₁ | 普通总速率 | 推测总速率 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5 ms | 7 ms | 200 token/s | 约 429 token/s |
| 16 | 8 ms | 30 ms | 2000 token/s | 1600 token/s |

这里接受情况没有变，速度排序却改变了，因为验证成本随工作量变化。这只展示可能性；若接受数或轮次时间不同，高并发下推测也可能获益。对每个请求而言，普通/推测分别平均推进 $1/(T_0/1000)$ 与 $3/(T_1/1000)$ token/s；N=16 的两项分别为 125 与 100。总吞吐不能当作单个用户的速度；排队和流式输出节奏又会改变用户实际感到的延迟。

TensorFold 所读 `depth.zig` 与 `round_depth.zig` 用接受/成本选深度并允许轮内提前停止，见 §7–8。vLLM 固定文档 `dynamic_speculative_decoding.md` 另提供 `num_speculative_tokens_per_batch_size`，可按并发区间配置不同候选数，包括零；文档仅列 EAGLE、EAGLE-3 和 DFlash 的已测范围，并保留 runner/图与 DP 组合限制。配置表不是运行时已经求得最优深度，也不证明全部 MTP/并行组合可用。

### 11.3 物理 KV 共享、快照恢复与递归重放解决不同问题

vLLM 所读普通全 Attention 路径以完整块缓存前缀，块表间接寻址，`BlockPool.touch/free_blocks/get_new_blocks` 管理引用、空闲与覆盖身份。若每块四个 token，甲乙前八个 token 完全相同，且其他缓存身份条件相同，可以共享两个只读前缀块；第九个 token 分歧时，各自为后续位置分配空间。这个例子把分歧放在块边界，未讨论共享尾部半块的写入。

共享前缀减少重复 prefill、KV 写入与物理副本。后续甲乙各自的新 query 仍须读取自己的允许历史，不能从“只存一份 KV”推出“后续 Attention 只计算一次”。页面命中还受父哈希、LoRA/多模态/cache salt 等身份与末 token 重算条件约束，详见 [vLLM 的前缀生命周期](vllm-inference-execution.md#4.%20%E5%89%8D%E7%BC%80%E5%A4%8D%E7%94%A8%E7%9A%84%E8%BA%AB%E4%BB%BD%E4%B8%8E%E7%94%9F%E5%91%BD%E5%91%A8%E6%9C%9F)。

TensorFold 本页 `snapshot.restore` 则给 fresh cache 取得新状态槽，并复制卷积、SSM、主 KV 和 MTP KV。它省掉被恢复前缀的计算，同时仍有复制与状态内存成本。这是所选后端的实际恢复路径，不能据此断言其他模型或后端都没有物理共享。§6 的 `lookahead=1` 还要求多匹配一个 token：上述前八个相同、第九个分歧的例子，不能直接推成两者都能恢复 `at=8` 的 MTP 快照。

§5 的 lag/replay 又在处理活跃请求的递归状态。已经验证过的接受行仍要局部重算，是因为其完整末状态没有逐行保存：保留了旧基态与投影输入，下一次用卷积/SSM 重建正确边界，旧行的大投影、Attention/MoE 和输出投影不重算。Attention 的已接受 KV 则已经逐位置保存，可以截断或压紧后继续读。这个取舍不要求先覆盖旧基态，也没有对错误后缀做逆运算。

vLLM 固定 `mamba_attn.py` 也区分状态块、推测预留与 cache mode，不能把普通 Attention 分页当作其所有状态算法。本轮没有核同一 Nemotron-H、量化和 MTP 组合的完整 vLLM 设备路径，因此不比较两边递归状态维护的真实字节数和时间，也不宣称 vLLM 必须为每个候选复制完整状态。

### 11.4 已提交命令怎样使用尚未产生的结果

TensorFold 的 CPU 提前编码的是命令、缓冲地址和容量等约束，实际数值可以等命令在 GPU 上执行时再读。`gpu_round.zig:Round.round` 先运行 `tf_round_args`；设备核从 `state` 读取已接受后的长度、待重放数和当前有效候选行，写入 `args`。后面的 Mamba、KV/Attention 与目标选择使用这些设备参数；`tf_round_accept` 再写接受路径、下一窗口和新状态，预测头据此续接。

因而“下一轮命令已提交”不表示 CPU 预先知道下一轮 token。它知道读取哪块缓冲；前序命令先写，后序命令依队列/fence 依赖再读。部分 grid 按上限编码、设备用有效行限制，预测头也可用 indirect dispatch 把不再需要的后续层置零；不是每个工作组数量都由接受长度精确收缩。已编码的控制、padding 和在途轮次仍有成本。（`kernels/metal/nemotron_round.metal:tf_round_args/tf_round_accept`；§7。）

vLLM 的异步路径也会让 CPU 在不知道全部结果时准备后续工作。`AsyncScheduler._update_after_schedule` 用输出占位和草稿占位保留进度；`EngineCore.step_with_batch_queue` 非阻塞提交，worker 补入真实 token。占位是资源/进度表示，不能作为词表 ID 直接送入模型。

所核 MRv1 `GPUModelRunner` 还明确处理“先按全部接受估计，实际只接受一部分”：`_update_states` 保存上轮乐观草稿数；`_prepare_inputs` 调用 `vllm/v1/spec_decode/utils.py:update_num_computed_tokens_for_batch_change`，从 GPU 的有效输出计数得到正确进度，再据此生成 `positions`、`seq_lens` 和 `slot_mapping`。设备已按正确位置准备新计算，CPU 账本校正可以延后到本批已提交后；`Scheduler.update_from_output` 也扣除拒绝数并修正占位。某些混合模型 cache mode 还需要同步 CPU 接受计数，不能把这条局部修正概括成所有后端都无等待。

用标量说明计数：上轮按 d=3 候选全接受估计，实际 A=1，需扣掉 d−A=2 个无效候选位置；不是把错误位置当真执行完，再要求整批撤销。在所核正常异步路径，拒绝可以由设备进度/输入修正承接，不必仅因拒绝就把整批退回 CPU 重排。预留的容量和已计算拒绝行仍可能浪费；抢占、停止、结构化输出和其他 runner 组合另有条件，本节没有穷尽。上述机制也说明两边都在移出 host 同步，不能将 vLLM 概括成“每轮必须等 CPU 读回才能继续”。

区别应再落到“谁决定本轮服务哪些请求、每请求安排多少工作”。TensorFold 的共享 `lanes.Engine.roundStreams/conclude` 在 host 上组织请求并运行 `acceptPath`；进入专用 lone driver 后，固定服务一个请求，不必每轮经过这套通用接受/窗口组织，设备状态便可串接多个轮次，直到停止或交回 host。深度上限等配置仍由 host 决定。vLLM 所读 `Scheduler.schedule` 则在 CPU 上按 running/waiting、token 预算、KV 容量等选择批成员和行数，再将部分真实输入及进度更新留给 worker/GPU。因此此处对照的是单请求专用循环与多请求通用调度的组织方式；vLLM 的接受判断也有设备实现，不能说 TensorFold 才把“是否接受候选”放上 GPU。TensorFold 一旦回到共享 host 路径，同样重新面对请求与资源选择。

CUDA Graph 关注另一层开销：捕获并重放设备操作以减少逐算子提交，仍须提供正确的缓冲内容、元数据与执行依赖。vLLM 用 `CudagraphDispatcher` 匹配图规格，必要时 padding 或选择分段/非图路径；详见 [Attention 与图执行](vllm-attention-operator-design.md#7.%20%E5%8A%A8%E6%80%81%E6%89%B9%E6%AC%A1%E6%80%8E%E6%A0%B7%E4%BD%BF%E7%94%A8%20CUDA%20Graph)。图重放、CPU 异步准备和 GPU 跨轮状态计算分别减少不同开销，可以组合，也受具体后端约束。

### 11.5 格式、实现契约与性能口径要一并固定

TensorFold 的 Zig 服务直接组织所选设备调用；vLLM 的 Python 模型/调度也会进入编译代码、CUDA/Triton 与库内核，并非逐元素用 Python 做矩阵乘。源码语言不能替代调用、同步和设备时间分析。量化侧也一样：vLLM 的 AWQ/Marlin 路径已有打包权重与专用 GEMM，不能用“TensorFold 直接消费 INT4”单独证明相对优势。

比较两个 INT4 配置时，仍需核 group、scale/零点、布局、激活/KV 精度、量化层范围与命中内核；§3 的局部存储比没有框架对照含义。两边是否真正支持同一 checkpoint、MTP 和所需采样/约束组合，应先确认；跨硬件测到的时间还混入硬件差异。

输出契约也不能混用。TensorFold 固定 README 明确要求草稿开关、恢复/重算、并发/单独输出一致；本页未证明其所有设备配置均满足。vLLM 固定 `docs/usage/reproducibility.md` 说明默认不保证复现，可用确定性调度或 batch invariance 满足相应条件；固定 `batch_invariance.md` 将后者标为 beta，并写明 NVIDIA compute capability≥8.0 等限制。比较时区分采样分布保持、同 seed 序列一致和不受 batch 组成影响，不把默认差异写成谁的回答质量更好。

判断具体哪边更快，需要在双方可运行的可比配置上，分别测冷/热 prefill、单路逐 token 延迟、并发总吞吐及延迟目标内的完成量。先看真实请求行与候选行怎样分配，再看状态与控制成本，比罗列功能名更能解释结果。静态对照支持上述机制区别，不提供框架速度排名；本节的构造数字也不作作者 benchmark。

## 来源身份

- ashhart/TensorFold，commit `a881b6fe41c345e585733078f822062809e10b90`，`https://github.com/ashhart/TensorFold/tree/a881b6fe41c345e585733078f822062809e10b90`；固定 README、原生服务/LaneHost、接受与采样、prompt cache，以及本页定位的 Nemotron Metal 前向、权重、MTP、快照、lag/replay、GPU round 和所选设备核。raw 已保存同版原件，本文仅声明上述研读范围。
- vllm-project/vllm，commit `568afb3a13806beb53bb2e6bd518269357b237c0`，`https://github.com/vllm-project/vllm/tree/568afb3a13806beb53bb2e6bd518269357b237c0`；§11 定向核 README、MTP/动态草稿/图执行/复现与 batch invariance 文档，以及 V1 EngineCore batch queue、AsyncScheduler、Scheduler 拒绝计数、MRv1 GPUModelRunner 的进度修正与所选 Mamba metadata；普通分页与 AWQ/Marlin 复用所链接页面的固定实现范围。未全核同一 Nemotron 配置或其他 runner 的全部分支，未运行设备程序。本节不用可变 latest 文档替代固定版本依据。
