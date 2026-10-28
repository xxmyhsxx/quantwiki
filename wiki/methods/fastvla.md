---
title: FastVLA：按动作预测步骤调整视觉 token 预算
type: method
tags:
  - vlm
  - vla
  - token-pruning
sources:
  - raw/papers/2026-10-20/fastvla
  - raw/repositories/2026-10-20/fastvla
updated: 2026-10-28
---

# FastVLA：按动作预测步骤调整视觉 token 预算

FastVLA 在视觉语言动作模型每次预测动作之前，按当前任务选择视觉 token，并根据重要性分布相对最近历史的集中程度决定保留多少。它不训练新参数，也不复用上一帧的视觉表示；跨步骤保存的是一个很小的集中度历史队列。

本页依据 arXiv:2610.22146v1 的方法、实验和预算配平消融，定向核作者 commit `31644f9c8fd2b51e8dfde89f8baf04fe8dc44e6d` 的 `fastvla/core.py` 与 `integrations/openvla/run_libero_eval_fastvla.py`。未运行机器人或 GPU；没有逐一核验 OpenVLA-OFT、CogACT 的全部接入与部署分支。

## 1. 先决定哪些 token 与任务有关

剪枝位置是 LLM 输入，布局为 `[BOS | N 个视觉 token | 任务 token]`。在所核 OpenVLA 路径中，视觉部分已由视觉骨干投影到语言输入空间，任务部分来自语言输入嵌入。对任务矩阵 T、视觉矩阵 V 做无参数 RMSNorm，再算

$$A=\operatorname{softmax}_{visual}\left(\frac{\widetilde T\widetilde V^\top}{\sqrt d}\right),\qquad
s_i=\operatorname{mean}_{task}A_{task,i}.$$

这里不是取某个 decoder 层已经算出的 attention，也不另用学习到的 Q/K 投影。RMSNorm 调整幅度，不证明两个模态的方向天然具有可比语义；点积能否代表任务相关性依赖已训练的 VLA 输入空间。论文在相应任务上比较 all-to-vision、task-to-vision、vision-to-vision 后，采用 task-to-vision，属于经验选择。（Method，Task-conditioned visual token importance。）

实现排除任务部分范数不超过阈值的占位行（当存在非零行时），避免它们冲淡平均。不能把任意格式的 prompt、空任务或其他模态布局直接视为已经适配。

## 2. 用固定子集测集中度，再决定实际预算

ρ 表示删除比例的中心，τ 表示允许偏移。先固定

$$K_{min}=\max(1,\lceil(1-(\rho+\tau))N\rceil).$$

取前 $K_{min}$ 个重要性分数 v，在这部分内部归一化 $q_j=v_j/\sum v$，定义 inverse-Simpson 有效数与均匀度

$$K_{eff}=\frac1{\sum_jq_j^2},\qquad U=\frac{K_{eff}}{K_{min}}\in[1/K_{min},1].$$

若 q 均匀，U=1；若少数分数占主导，U 较小。比如 $K_{min}=2$，q=(0.5,0.5) 得 1，q=(0.9,0.1) 得约 0.610。这是集中度数例，不是模型准确率测量。

$K_{min}$ 只用于测量，**不是本步实际保留数**。q 也不保留 top 子集在全部注意力中所占的总质量，因此 U 不是保留了多少任务信息的证书。$K_{min}$ 在一次固定配置运行中不变，使不同步骤的测量口径一致。

## 3. 只用过去的范围映射本次删除率

历史 W 保存前 T 次动作预测的 U，不先加入本次值。若历史极值不同，

$$\alpha_t=\operatorname{clip}\left(\frac{U_t-\min W}{\max W-\min W},0,1\right),\qquad
\rho_t=\rho+\tau(1-2\alpha_t).$$

本次比最近过去更均匀，α 较大，删除较少；更集中则删除较多。越过历史极值时 clip 到端点，删除率仍在 $[\rho-\tau,\rho+\tau]$。ρ=0.5、τ=0.1、历史范围 [0.6,0.9] 时，当前 U=0.9 删 40%，U=0.6 删 60%。这是相对最近历史的选择，不是跨所有任务通用的绝对难度标尺。

所核代码前两次预测固定用 ρ−τ，历史范围近乎相等时用 ρ；决定之后才把本次 U 加入队列。实际选择 $\max(1,\operatorname{round}(N(1-\rho_t)))$ 个最高分 token，保留原有顺序。round 及至少一个 token 的保护会使离散预算与连续比例略有差异。（Method，Adaptive Step-aware Compression Rate；代码 `compression_rate`、`select`。）

ρ 是带宽中心，**不保证真实时间平均删除率恰好为 ρ**。论文实验也记录实际平均 token 数，并给固定策略相同的实际预算作对照，避免把多花 token 的收益误归因于时间分配。min–max 映射还会受历史极端值影响；论文另比较 rank 标定，但所核 core 采用 min–max。

## 4. 一步、一个 episode 与接入位置

一步指一次**动作预测调用**。OpenVLA、CogACT 每次输出一个动作；OpenVLA-OFT 一次输出 H=8 个动作的 chunk。队列在每次预测时更新，不是在执行 chunk 内每个动作时重新评分。

核心模块明确面向 batch size 1 的独立 episode 流，保存 U 队列、计数器及最近 mask。episode 开始调用 `reset()`；所核 OpenVLA adapter 挂接 `env.reset()` 清理历史。不同机器人或 episode 不能共享一个队列。它没有跨步骤复用视觉 hidden/KV，但不能因此称为“没有跨步状态”。

位置处理须区分接口：`core.forward` 同步 gather 输入 embeddings、原始 position_ids 与输入 mask；所核 OpenVLA adapter 则直接调用 `select`，随后将 position_ids/cache_position 置空以重建连续位置，并重建兼容 OpenVLA 特殊末尾 token 的 mask。不能将 core 的原始位置保留推广为所有 adapter 的保证。含完整视觉输入的 prefill 才选择，后续单 token cached decode 放行。

## 5. FLOPs、预测延迟与控制频率

论文实验使用单张 RTX 4090，τ=0.1、历史窗口 10；ρ 随 backbone 和任务套件设置。因此不同套件并非统一固定压缩率。以下是 LIBERO 表内的论文结果：

| 配置 | 平均成功率 | LLM FLOPs | 每次动作预测延迟 | CUDA 骨干延迟 |
| --- | ---: | ---: | ---: | ---: |
| OpenVLA | 76.4% | 1.86 T | 186.64 ms | 42.28 ms |
| + FastVLA | 75.8±0.2% | 1.20 T | 161.53 ms | 26.91 ms |
| OpenVLA-OFT | 97.0% | 3.98 T | 118.52 ms | 65.99 ms |
| + FastVLA | 96.5±0.3% | 1.65 T | 81.17 ms | 40.39 ms |

FastVLA 成功率是三随机种子的均值±标准误。OFT 的 1.46× 是总预测延迟比，不等于 FLOPs 降幅；视觉编码、预处理和选择仍有成本。表内标星的其他方法来自各自原论文，作者说明未在统一环境复现，不应将整张表说成同条件重测。

论文控制频率定义为 H/预测延迟：OFT 的 8/0.08117≈98.56 Hz 表示每秒可产出的动作数，不表示新图像闭环观测更新 98.56 次。若 chunk 内没有新观测，闭环刷新仍以预测调用为界。

真实 Franka Research 3 实验每条件 50 次 rollout：pick 成功率 84%→80%，延迟 121.13→96.90 ms；pick-and-place 68%→66%，120.01→97.77 ms。应同时报告速度与成功率变化，不能将“接近”改写成质量完全相同。（Experiments，Evaluation Metrics、LIBERO、Real-world evaluation。）

## 6. 与视觉层间剪枝的区别

[TOPS](tops.md) 在单次图文推理的不同深度逐步选择成员；[CatchUp](catchup.md) 允许跳过者在深层回来；FastVLA 在每次动作预测的 LLM 入口选择，本次丢弃者不再回来，但下次预测会用新视觉输入重新评估。后者的核心是把预算分给不同预测步骤，且需要实际预算配平才能判断这种分配的收益。

## 来源

- *FastVLA: Task-Conditioned and Temporally Adaptive Visual Token Compression for Efficient Vision-Language-Action Models*，arXiv:2610.22146v1，`https://arxiv.org/abs/2610.22146v1`。
- `jiuyixu25/FastVLA`，commit `31644f9c8fd2b51e8dfde89f8baf04fe8dc44e6d`，`https://github.com/jiuyixu25/FastVLA/tree/31644f9c8fd2b51e8dfde89f8baf04fe8dc44e6d`。
