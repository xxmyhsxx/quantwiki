---
title: DeepInfer 动态候选预算：confidence、CPU 调度与 ZOS 修正
type: implementation
tags:
  - inference
  - speculative-decoding
  - kv-cache
  - kernels
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer 动态候选预算：confidence、CPU 调度与 ZOS 修正

DSpark 可以先生成最多 N 个候选，主模型每轮却只验证其中一个前缀。多验证一个位置会增加预计输出，也会增加主模型计算；本版本用 confidence 预测前者，用 CUDA Graph 性能曲线和运行时反馈估计后者，选择预计吞吐最高的总 query 行数。ZOS 下 CPU 尚未处理上一轮结果，GPU 再用最新 confidence 重分各请求的行数，并用上一轮实际接受数修正 KV 范围。

本文续接[DSpark 推测解码](deepinfer-dspark-speculative-decoding.md)的同一请求和给定概率分布，固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b` 的 NVIDIA、稳定 Decode、CP=1、完整词表、启用 confidence/varlen/ZOS、无 SO/停止截断的路径。选择最大 N=3；它是教学配置。补读 CUDA TileLang 的分配和长度修正设备体，未运行真实模型或 GPU。

## 1. 四个数量决定不同的事情

设当前 batch 有 M 个请求。对请求 s，区分：

| 数量 | 含义 | 本例 A |
| --- | --- | --- |
| N | draft 路径生成的最大候选数 | 3，候选 `[3,1,4]` |
| $q_s$ | 主模型本轮输入 query 行数，含一个已确认 anchor | 动态分配后为 2 |
| $K_s=q_s-1$ | 本轮获准验证的候选前缀长度 | 1，只验证 ID 3 |
| $a_s$ | 真实验证后连续接受的数量，$0\le a_s\le K_s$ | 给定抽样下为 1 |

总 query 预算记为 $B=\sum_s q_s$，候选预算为 $B-M$。CUDA Graph 实际选用的尺寸 $g(B)$ 还可能比 B 大，剩余行是 padding，不能当作额外候选或真实请求。无停止截断时，一条请求本轮提交 $a_s+1$ 个输出，其中最后一个总是重新采样的 token；它不一定等于 $q_s$。

DFlash 的 `for step_i in range(self.max_MTP_value)` 仍生成全部 N 个候选和 proposal 信息；本页讨论动态减少主模型验证工作，不宣称同时把 draft 网络缩短。请求、cache 和位置预算在进入本策略前还受 scheduler 资源约束。（`models/mtp/dflash.py:DFlash.sample_drafts`；`csrc/engine/scheduler.hpp:_schedule_decode/schedule`。）

## 2. confidence 先变成连续前缀的预计收益

`ConfidenceHead.forward` 不调用 `self.proj(hidden)`，而把该模块保存的权重交给 `confidence_head_fused`。所选 CUDA 设备体用 BF16 隐藏向量和 BF16 权重、FP32 乘加/归约，计算：

$$
c_{s,j}=\sigma\!\left(\operatorname{clip}\left(
\frac{w_h^T h_{s,j}+w_m^T m_{s,j}}{\tau_j},-60,60\right)\right).
$$

$h$ 是 draft 的 norm 前隐藏向量；启用 Markov 时，$m$ 是前一 token 的 Markov embedding，不启用时没有该项；$\tau_j$ 来自配置并有正数下限。该值在第 j 个候选抽样前计算，不读取主模型未来验证结果。输出 `confidence_rates` 为 `[M,N]` 的 FP32 张量。（`models/mtp/dflash.py:ConfidenceHead/DFlash.sample_drafts`；`tilelang_ops/cuda/dflash.py:confidence_head_fused_tl`。）

调度器采用累计乘积：

$$
r_{s,j}=\prod_{i=1}^{j}c_{s,i}.
$$

它把 $c_{s,j}$ 当作逐位置的接受率预测，把 $r_{s,j}$ 当作“整个前 j 项都能接受”的估计。这里的乘积是实现采用的估计方式，不证明 confidence 完全校准，也不把各位置真实接受事件当作统计独立。CPU `process_MTPInfo` 保存的是累计 `accept_rates`，GPU 留存的 `confidence_rates_gpu` 仍是逐位置原值，因此 GPU 分配前要再次累乘。

对同一请求 A：

```text
候选 ID          [3,    1,    4]
confidence       [0.8,  0.25, 0.9]
累计前缀收益 r   [0.8,  0.2,  0.18]
```

第三项虽然有 0.9 的 confidence，也必须先通过前两项，新增收益只估计为 0.18。若允许验证 K 项，在忽略停止的条件下，预计提交量采用 $1+\sum_{j=1}^{K}r_{s,j}$。这来自尾和关系 $E[a]=\sum_j\Pr(a\ge j)$，其中真实前缀概率由 r 近似；额外的 1 来自最终采样。

confidence 不参与候选的真实接受判定。真实验证仍用 $\min(1,P_j[d_j]/Q_j[d_j])$ 和抽样；拒绝修正带 penalty 的差别由前页解释。本例第一项的 confidence 是 0.8，而真实条件接受率是 $0.3/0.4=0.75$，两者职责不同。

## 3. CPU 先选整批 B，再给每条请求分行

`csrc/engine/mtp_varlen.hpp:MTPVarlen::schedule` 维护两组候选收益队列。第一组选择 B，第二组决定各请求的 $q_s$。每个请求先保证一行 anchor，再按累计收益从高到低增加候选位置。

对某个 B，把第一组队列中最大的 $B-M$ 项相加，得到实现中的预计进度 $G(B)$；吞吐代理为：

$$
\widehat T(B)=F_0(g(B))+\max(0,\widehat\beta)g(B)+\widehat S(M),
\qquad
B^*=\arg\max_B\frac{G(B)}{\widehat T(B)}.
$$

$F_0$ 是启动时测得或从缓存加载的 Decode graph 曲线；$g(B)$ 是曲线中最小的、能容纳 B 行的 graph size。$\widehat\beta$ 是对前向耗时的运行时修正斜率，$\widehat S$ 是 sampler 阶段估时。源码枚举每个整数 B，并非只枚举 graph size；两个 B 可以使用同一 graph。相同吞吐不会替换已有最优值，因此扫描顺序保留较小 B。

最终用第二组收益队列的前 $B^*-M$ 项给各请求加行。由于 c 在 `[0,1]`，单请求的 r 不递增；同分先选当前 batch 中靠前的请求，GPU 再按候选位置打破同分，所以得到的总是前缀，不能跳过第二项只验证第三项。CPU 对同请求的同分位置没有单独存位置序号，但输出只有长度，同分项对该长度的贡献相同。

这里 G 是用于决策的预测，不是本轮实测输出。CPU 总预算使用较旧 confidence，后续分配又可更新，所以这个代理也不等于最终分配的精确期望，更不是全局调度最优性的证明。（`mtp_varlen.hpp:MTPVarlen::schedule`。）

## 4. 为什么总预算比逐请求分配多滞后一轮

将正在调度的轮次记为 t。源码明确要求：后位置的 confidence 不应影响前面候选是否获准验证，因此用 t−2 的预测决定 B，t−1 的预测分配 $q_s$。原因是：若用同一候选链的所有 confidence 改变 B，后位置的 confidence 可能依赖前面抽中的候选 ID，进而通过扩大/缩小总预算改变前面候选是否被验证。固定较旧信息选出的 B，再按当前链不递增的前缀收益分配，可避免这条反馈路径。它是所读实现的调度设计，不替代完整采样分布证明。

CPU 的“最新已处理结果”在两种日程下处于不同轮次，必须用计数区分：

| CPU 状态 | `accept_rates` | `prev_accept_rates` | CPU 选 B 使用 | CPU 暂定 q 使用 |
| --- | --- | --- | --- | --- |
| `schedule_cnt == process_cnt` | t−1 | t−2 | `prev_accept_rates` | `accept_rates`，即 t−1 |
| `schedule_cnt == process_cnt+1`，典型 ZOS | t−2 | t−3 | `accept_rates` | `accept_rates`，暂为 t−2 |

第二种情况下，t−1 的 confidence 已在 GPU 上产生，CPU 后处理尚未更新。CPU 先确定总 B 和暂定 q，worker 随后在设备上用 t−1 的数据重新分配 q。计数允许的差值只有 0 或 1；抢占重置后旧在途输出会被跳过，不能用旧结果推进计数。（`mtp_varlen.hpp:MTPVarlen::schedule`；`scheduler.hpp:process_MTPInfo`。）

没有性能曲线时，函数直接返回 `1+draft_tokens.size()`，不会运行这套优化；启动未取得 confidence 时，CPU 队列有 draft 则用 1 填补、无 draft 则用 0。不能把“有动态候选相关代码”理解为所有配置都实际动态缩短。

## 5. 两请求小张量：CPU `[3,2]`，GPU 修正为 `[2,3]`

继续请求 A：已提交长度 7，末项位置 6 的 ID 2 尚未进入主模型，实际 cache 长度为 6；draft 已产生 `[3,1,4]`。新增请求 B 只为展示竞争预算，不给它构造真实网络输出。两请求各有最多三候选，总 query 预算 $B$ 的取值范围为 2 到 8。

教学给定 CPU 选总预算的较旧逐位置 confidence：

```text
                 A                     B
c(t−2)           [0.9, 0.8, 0.7]       [0.8, 0.75, 0.5]
r(t−2)           [0.9, 0.72, 0.504]    [0.8, 0.6, 0.3]
全局降序收益     0.9 A1, 0.8 B1, 0.72 A2, 0.6 B2, 0.504 A3, 0.3 B3
```

再给定一条**人工耗时曲线**：`(graph size, baseline ms)=[(2,1.0),(4,1.3),(5,1.4),(8,2.4)]`，运行时斜率为 `0.02 ms/行`，sampler 估时为 `0.1 ms`。这些不是任何 GPU 的测量。

| 总 query B | 使用的 graph | 预计进度 G | 预计毫秒 | 预计 token/ms |
| --- | --- | --- | --- | --- |
| 2 | 2 | 2.000 | 1.14 | 1.754 |
| 3 | 4 | 2.900 | 1.48 | 1.959 |
| 4 | 4 | 3.700 | 1.48 | 2.500 |
| 5 | 5 | 4.420 | 1.60 | 2.763 |
| 6 | 8 | 5.020 | 2.66 | 1.887 |
| 7 | 8 | 5.524 | 2.66 | 2.077 |
| 8，所有候选 | 8 | 5.824 | 2.66 | 2.189 |

CPU 选 B=5，额外候选预算为 3。ZOS 下 CPU 此时只有 t−2 的已处理数据，暂定 A 获得两项候选、B 获得一项，即 `seqlens_q=[3,2]`。

GPU t−1 的最新张量则是：

```text
c(t−1) = [[0.8, 0.25, 0.9],       # A
          [0.9, 0.8,  0.6]]       # B
r(t−1) = [[0.8, 0.2,  0.18],
          [0.9, 0.72, 0.432]]
```

前三项变为 B1=0.9、A1=0.8、B2=0.72，所以 GPU 改成 `seqlens_q=[2,3]`，总 B 仍为 5。A 只验证第一个候选。第三项即使把 confidence 提高到 1，累计收益也只有 0.2，本例分配不变。若 non-ZOS 的 CPU 已处理 t−1，则它会直接算出 `[2,3]`，无需等待 GPU 帮它取得较新预测。

生产 CUDA `compute_seqlens_q_by_confidence_rates_tl` 分两阶段：先按请求 remap 读取原始 confidence 并计算累计乘积；再让每个位置统计“比我大，或同分但 flat index 更小”的位置数，排名小于 `B-M` 就获得一行。它用并行比较与 rank 计数完成分配，Python reference 中的 `torch.argsort` 不是生产排序调用。`remap=-1` 的新请求收益设零；零收益不代表硬性 q=1，预算超过正收益项后仍可能按同分次序分到候选。

## 6. ZOS 不等 CPU 处理完上一轮，先修正 q、k 和输入

如果上一批顺序为 `[B,A]`、当前为 `[A,B]`，CPU `prepare_zos_inputs` 按请求 ID 构造 `remap=[1,0]`；不能拿上批第 0 行 confidence 或接受数直接当 A 的结果。worker 的操作顺序为：

```mermaid
flowchart TD
    CPU[CPU 旧预测：决定总 B 与暂定 q] --> MAP[按请求 ID 构造 remap，异步 H2D]
    PREV[上一轮 GPU confidence / 实际接受数 / 输出 ID] --> Q[TileLang：固定 B 重分 q]
    MAP --> Q
    Q --> K[TileLang：修正 k、回接输入 ID、组装 metadata]
    K --> F[提交当前主模型 forward / graph replay]
    Q --> D[异步 D2H 回传 q，记录 event]
    F --> POST[CPU 后处理上一轮，更新 cache 与 confidence]
    POST --> WAIT[等待 q 的 D2H event，刷新当前采样 metadata]
    D --> WAIT
    WAIT --> SAMPLE[采样并生成下一串 draft / confidence]
```

`Worker._correct_seqlens_qk` 使用 `prev.sampler_output.confidence_rates_gpu` 调用上述分配核；它不在设备上重新选择 B，因此总行数和 graph 选择不变。随后 `compute_seqlens_k_zos_tl` 按上一轮实际接受数修正上下文：

$$
k_s=b_s+q_s-N+a_s^{\mathrm{prev}},
$$

其中 $b_s$ 是 `prepare_zos_inputs` 从 CPU metadata 提取的乐观 base，即原 `seqlen_k-seqlen_q`；不是已经修正后的真实 cache 长度。对上一批没有的请求，省去 $-N+a^{prev}$。减 N 来自 scheduler 对在途 Decode 步预记最大 `N+1` 行的契约，不是按上一轮实际验证的 K 随意替换。（`scheduler.hpp:schedule`；`sequence.hpp:SequenceScheduleState::start_inflight_step`；`csrc/engine/zos.cpp:prepare_zos_inputs`；`tilelang_ops/cuda/compute_seqlens_k_zos.py`。）

为接上 A 的实际 cache=6，教学补一个一致的上一轮状态：CPU 乐观 base=8，上轮实际接受数为 1。CPU 暂定 q=3 对应原 metadata k=11；GPU 改为 q=2 后，得到 `k=8+2−3+1=8`，当前输入起点 `k−q=6`，准确回到 ID 2 的位置。这里上轮接受数修正历史范围，当前 confidence 决定本轮 q，两者不能互相替代。

修正后的 GPU q/k 直接交给主模型和输入 gather 使用；q 还异步回传 pinned CPU 内存。`execute_model_step` 先提交当前 forward，再后处理上一轮，直到准备当前 sampler 才等待 q 的 D2H event。此时 `update_metadata_for_sampling_zos` 用回传 q 更新 `SequenceMetadata` 和 `scheduler_outputs.seqlens_q`，并以已经后处理的 `seq.cache.num_tokens+q` 重建采样侧 k。前向与采样必须解释同一批行，不能 GPU 按 `[2,3]` 前向而 CPU 仍按 `[3,2]` 解释 logits。（`worker/worker.py:_correct_seqlens_qk/execute_model_step`；`csrc/engine/zos.cpp:update_metadata_for_sampling_zos`。）

ZOS 仍有采样完成 event、D2H event 等必要等待；重叠的关键是推迟 CPU 等待，让当前 forward 可以先提交。没有上一轮或没有请求交集时，`_correct_seqlens_qk` 返回空，使用常规 CPU 准备路径。

## 7. A 只验证一个候选后怎样继续

本轮 A 的主模型只吃 `[anchor 2, candidate 3]`，位置 `[6,7]`，输出两行 target 分布：第一行验证 ID 3，第二行作最终 fresh sampling。给定前页同一分布，第一项接受率仍为 0.75，教学随机数 0.6 使它通过。第二行用原 target 分布 `P₂=[0.4,0.1,0.1,0.1,0.2,0.1]`，给定新随机数 0.2 抽出 ID 0。

因此提交 `[3,0]`，有效 cache 从 6 到 8，提交长度从 7 到 9；ID 0 的 KV 留待下一轮计算。与前页验证三候选得到相同 ID 序列只是这组随机数的结果：此处第二行是 fresh sampling，前页第二行是拒绝 ID 1 后的修正分布抽样。没有验证的 `[1,4]` 不能当作接受或拒绝，其旧候选链也不在下一轮直接续接；下一串 draft 围绕本轮实际确认位置和最终输出生成。

若这唯一候选也被拒绝，则仍按原 P/Q 接受和 penalty 修正规则采一个最终 token，只推进一个输出。动态预算改变本轮有资格验证的前缀，不让 confidence 接管采样判定。

## 8. 为什么不总验证全部，以及耗时估计如何更新

如果第一个候选被拒绝，主模型仍已经计算过本轮其他候选的位置；这些尾部工作无法成为本轮接受前缀。confidence 的累乘反映这种收益递减。多一行还可能跨过 CUDA Graph 尺寸边界，像第 5 节 B 从 5 到 6，预计收益只增加 0.6，耗时却从 1.60 增至 2.66 ms。验证全部只有在新增输出抵偿增加的延时、并与其他请求竞争后仍有利时才值得。所选代码目标是 batch 的预计 token/ms，不是为每条请求设置相同阈值，也不保证最佳单请求延时或 fairness。

估时有两个来源。启动 `profile_decode_perf` 对各个已捕获 Decode graph 做 warmup 后测五次 CUDA event 耗时，去掉最高/最低两端各一次取均值，再在 expert-parallel group 内平均；允许加载缓存曲线。它设置有效行和随机 gate 的 profile 输入，不能当作当前上下文、当前路由下的精确耗时。（`worker/base.py:warm_up_model`；`worker/model_runner.py:profile_decode_perf`。）

运行中，worker 对满足条件的真实 Decode 步保存 `device_forward` 与 `device_sample` event。引擎在采样完成并后处理时，把耗时送回 `MTPVarlen.update_runtime`：

- 前向残差为 `(forward_ms-baseline_ms)/graph_size`。最近 5000 步按 graph size 分组，各组至少 10 个样本才贡献组内中位数，再对这些中位数等权取中位数，作为斜率；使用时截到非负，避免外推低于启动曲线。
- sampler 每个请求数及全局各留最近 9 个样本，至少 5 个样本才采用中位数；优先同请求数，缺少时退回全局，再缺少则估为 0。该 event 覆盖 `model.sample`，包含本路径的验证采样和后续 draft 工作，不能只理解为最后一次词表随机选择。

这些反馈帮助修正上下文和运行状态带来的成本变化，但预测仍会受旧数据、profile 条件、graph 粒度和未建模成本影响。本文没有实测动态预算带来的吞吐增益。

## 9. 普通 PyTorch、自定义算子和 CPU 代码的分工

| 操作 | 所选实际实现 |
| --- | --- |
| confidence 权重/模块容器、FP32 输出/临时张量分配、切片与 stack | PyTorch/Python；模块容器不表示执行普通 Linear |
| confidence 点积、归约、clip 与 sigmoid | 本仓库 CUDA TileLang `confidence_head_fused_tl` |
| 计数配对、旧/新收益队列、选择 B/暂定 q、时间窗口/中位数 | C++ `MTPVarlen`；不是 PyTorch GPU sort |
| CPU request remap、pinned q/k、采样 metadata 刷新 | C++/ATen 张量存储与 CPU 循环 |
| H2D/D2H、`copy_(non_blocking=True)`、CUDA events、Graph replay | PyTorch CUDA 接口，仍受流依赖和必要同步约束 |
| 最新 confidence 累乘、rank 比较与设备 q 分配 | 本仓库 CUDA TileLang；reference 的 torch cumprod/argsort 不在生产路径 |
| GPU k 修正、输出 ID 回接、变长输入 metadata | 本仓库 TileLang 专用算子；主模型仍走既有 DeepGEMM/FlashMLA 等路径 |
| 真实接受/修正/前缀提交 | 验证/打包使用 TileLang，逻辑输出/cache 提交使用 C++ scheduler；不由 confidence 直接裁定 |

[CPU FP64 教学算例](../assets/deepinfer-dynamic-draft-budget/small-request-example.py)续用前一请求的 ID、位置和给定分布，检查两代 CPU 状态、预计进度/graph 成本、固定 B 重分 q、batch remap、同分/前缀/新请求零收益边界、k 修正以及缩短验证后的提交。人工耗时和 FP64 算术不复现真实 confidence head、C++ scheduler、TileLang 流同步、低精度、设备 RNG 或真实 KV/模型。所选 force-topk/SO/EOS 与 q=2/q=4 的续接见[受约束推测解码](deepinfer-constrained-speculative-decoding.md)，包括变长 mask 行边界、EOS confidence 反馈和实际提交数；不能由零 confidence 推定没有在途工作，其余语法/拓扑/抢占组合仍未全核。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮补读 `csrc/engine/mtp_varlen.hpp`、`scheduler.hpp:process_MTPInfo/schedule`、`zos.cpp`、worker 的前向/后处理/采样与计时回传、Decode 性能曲线、DFlash confidence 和所选 CUDA 分配/k 修正设备体；概率验证和模型细节复用前页已核范围。上述为静态核读和教学算术，未运行真实模型、设备或性能验证。
