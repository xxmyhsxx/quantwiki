---
title: CatchUp：视觉 token 重新接入与局部过渡校正
type: method
tags:
  - vlm
  - token-pruning
  - prefill
sources:
  - raw/papers/2026-10-20/catchup
  - raw/repositories/2026-10-20/catchup
updated: 2026-10-28
---

# CatchUp：视觉 token 重新接入与局部过渡校正

CatchUp 在一次图文 prefill 的不同深度重新选择视觉 token，使浅层暂时跳过的 token 有机会在深层回来。它保留原始视觉位置及各 token 最近一次更新的隐藏状态，只让本阶段选中的视觉子集穿过下一段 decoder。重新接入者的表示较旧，因此另用持续活跃邻居的状态变化估计一份补偿。

本页依据 arXiv:2610.23324v1 的方法、观测、实验和快照附录，并定向核作者 commit `d07370be5b080bfecb6dcb78c7ec0c48d5956aa6` 的 `router.py`、`patching.py` 中路由、LTC、快照维护与 prefill 重置，以及公开 `run_catchup.sh` → LLaVA 三份预算配置 → `run_eval.py::build_router` 的预算转换和 `catchup_env.sh`。论文设置与固定代码行为分别说明；未运行 GPU，也未完整验证所有骨干与 cache 分支。

## 1. 为什么保留未选 token

视觉 token 对当前问题的作用会随网络深度变化。一次删除后永不恢复，可能过早排除深层才需要的证据。论文在完整 LLaVA-1.5-7B、500 个 RefCOCO 样本的诊断中，观察到 top-64 集合平均变化率 28.85%；这些排名变化支持重新选择的动机，但不直接证明重新接入就能提高答案准确率。

与 [TOPS](tops.md) 的单调缩减不同，CatchUp 保留完整视觉索引集 V。每个 token 记录最新隐藏状态、原始位置和最后活跃深度。到路由层，用当前最后一个文本 token 的 query，对所有视觉 token 的最新状态经**当前层** key 投影后评分，按平均头注意力取 top-K。这里重新计算 key，不是直接复用旧层的 key；但输入状态仍可能陈旧。

首次路由前所有 token 正常计算。之后选中视觉 token 与全部文本 token 一起穿过下一段层，输出 scatter 回状态库；未选 token 冻结。下一路由点再次从原始 V 选择，按原顺序 gather，所以集合可以换成员，而非只能从上次存活者中删减。（Method，Depth-Aware Re-Admission。）

## 2. 先选回来，再估计遗漏的状态变化

设本轮、上轮活跃集合为 $V_s,V_{s-1}$。重入集合是 $R_s=V_s\setminus V_{s-1}$，fresh anchor 集合是 $F_s=V_s\cap V_{s-1}$。第一轮没有重入者。

对重入 token p，令 $h_p^{cached}$ 为它在重入时实际保存的最新缓存向量；$\ell_p$ 是代码记录的最后活跃层索引，用于查找参考快照 $\bar h^{\ell_p}$。缓存向量与快照中的 $\bar h_p^{\ell_p}$ 可能不同，不能互相替代。所核 `semantic_spatial` 分支先用快照中的 p、q 在 fresh anchor 中按

$$a_{pq}=\cos(\bar h_p^{\ell_p},\bar h_q^{\ell_p})-\lambda\|x_p-x_q\|_2$$

选择最多 M 个邻居；x 是归一化的原始 patch 坐标。用 $w_{pq}=\operatorname{softmax}_q(a_{pq}/\tau)$ 加权，再做局部过渡校正（LTC）：

$$\Delta_q=h_q^{current}-\bar h_q^{\ell_p},\qquad
h_p^{corrected}=h_p^{cached}+\gamma\sum_q w_{pq}\Delta_q.$$

这是把邻居的**变化量**加到 p 实际保存的旧状态。固定代码以 `p_ref = ref_snapshot[batch_idx, p_idx]` 计算相似度，却以 `base = h_vis_b[p_idx]` 做残差相加。论文 Local Transition Correction 也将补偿加在 p 自身的 stale cached state 上；它的 $h_p[\ell_p]$ 记号不能直接改写为固定代码快照中的 p。

选择发生在 LTC 之前，因此补偿不能挽救本轮没有选回的 token，也不重新计算本轮 top-K。缺少参考快照或没有 fresh anchor 时，所核代码保持旧状态。公开配置 M=8、λ=0.15、γ=0.8、τ=0.07，不添加 query relevance 项，也不启用校正后的范数重缩放。（Method，Local Transition Correction；代码 `_compute_local_transition_correction_for_batch`。）

## 3. 快照不是完整模型的同深度真值

所核 `compact_route` 路径先在 `_apply_readmitted_correction` 内维护快照与最后活跃层记录，再执行该 decoder 层并将输出 scatter 回状态库。因此快照可以保存 p 的层输入，而它实际冻结的缓存向量已经接收该层更新。参考层索引用于定位快照，不保证快照中的 p 就等于最新缓存。

例如 p 在第 6 层输入快照中为 (1,0)，经过第 6 层后缓存变为 (3,0)，第 7 层起冻结。后来重入，若 anchor 的加权位移是 (0,2)、γ=0.8，则补偿结果为 (3,1.6)，不是从旧快照起算的 (1,1.6)。这是解释两个状态用途的教学例子，不是模型运行结果。

快照中的 anchor q 也可能在保存时未活跃，仍持有更浅层的表示。候选只要求当前和上一轮均活跃，没有额外检查它在 p 的参考时刻是否活跃。因此 $\Delta_q$ 严格表示“从参考快照到当前的实际状态变化”；只有相应轨迹满足条件时，才能进一步解释为连续执行那段层的更新。

这一区别限制了 LTC 的精度：参考和当前状态来自实际稀疏执行轨迹，没有隐含运行完整模型。论文另外设置完整 token oracle 做诊断，不能把 oracle 的改善当作 LTC 的部署结果。路由使用旧状态时，与 oracle 的选集重合及重新接入召回都不完美。

也没有为重入 token 逐层补算其跳过的全部计算或回填所有缺失 KV。重新接入改变之后的执行路径，不会恢复成完整模型路径。

## 4. 状态与内存跨什么范围存在

重新选择发生在**一次 prefill 内的多个路由深度**，不是每生成一个词再路由。所核 hook 在单 token decode 时跳过路由；decode 使用 prefill 实际建立的各层 KV 并追加生成 token。新的含图 prefill 无条件 reset 路由与辅助状态。代码对象可能在 prefill 后仍持有辅助张量，不能仅凭算法流程宣称立刻释放。

公开入口设置 `snapshot_policy=live`：保存当前状态库快照，以及冻结 token 的最后活跃深度仍引用的旧快照；无引用的旧深度才回收。每份快照包含完整视觉状态库，不是只存重入者。内部还有 FIFO 等实验分支，不能把类内缺省 FIFO 当作公开配置。

live 避免无限保留全部历史，但不是固定窗口或恒定内存保证：冻结 token 引用多少不同深度，会影响同时存活的快照数。decoder KV 与辅助状态库、快照必须分开记账。（Supplement，Reference Snapshot Management；代码 `_store_correction_snapshot_and_last_active`。）

## 5. 报告结果及解释范围

**论文设置**在 LLaVA-1.5-7B 的 576 个视觉 token 上分别采用 K=64、128、192 三种独立实验配置，并明确每种配置在路由层 2、7、15、23 使用恒定 K。论文报告 K=64 时六项评测平均保留基线相对表现 92.17%；这不是准确率 92.17%，也不是每个样本都保留同等质量。（Experiments，Experimental Settings、General Multimodal Understanding。）

**公开入口的固定配置不同。** `run_catchup.sh --backbone llava15 --budget B` 选择 `llava15/avgB/llava15_qver_avgB.yaml`；`run_eval.py::build_router` 将其中的 `keep_ratios` 传给 QVERouter，而继承的 PDropRouter 按 $K_s=\max(1,\operatorname{int}(N\cdot ratio_s))$ 取数。N=576 时，所核三份配置得到：

| 入口的 `--budget` | `keep_ratios` | 路由层 2→7→15→23 的实际保留数 |
| --- | --- | --- |
| 64 | 0.1392 / 0.1392 / 0.0696 / 0.0348 | 80→80→40→20 |
| 128 | 0.2655 / 0.2655 / 0.1328 / 0.0664 | 152→152→76→38 |
| 192 | 0.4502 / 0.4502 / 0.2251 / 0.1126 | 259→259→129→64 |

这是对固定 YAML 与正数取整语句的静态核算，不是运行日志。入口标签不能直接当作每层恒定 token 数；目前未取得将这些递减轨迹与论文恒定预算实验逐一匹配的依据，也不将目录名 `avgB` 推断为已验证的平均预算定义。

以下 LTC 消融属于**论文标注的 64-token 配置**，不将其归给上述公开 `--budget 64` 配置，未在本库复现：

| 指标 | 不做 LTC | 加入 LTC |
| --- | ---: | ---: |
| RefCOCO 分数 | 18.96 | 21.26 |
| Prefill 计算量 | 2.131 TFLOPs | 2.194 TFLOPs |
| 端到端延迟 | 1589.28 ms | 1611.17 ms |
| 辅助快照内存 | 0 | 22.50 MB |

补偿提高该消融的 grounding 分数，代价约 2.96% 计算、1.38% 延迟及额外快照内存。所读实验和附录未明确这张表的 GPU 与完整计时协议，因此这里只用于说明论文内的成本变化，不与 [TOPS](tops.md) 的 A800 毫秒数直接比较。（Experiments，Overhead of Local Transition Correction。）

## 6. 与其他预算机制的关系

[TOPS](tops.md) 解决当前存活集合中选谁；CatchUp 允许跨深度重新选回并补偿旧状态；[FastVLA](fastvla.md) 则在不同动作预测步骤决定各步保留多少视觉 token。三者分别涉及集合选择、深度间恢复与控制时间上的预算分配，不能因都缩短视觉序列就混为一种流程。

## 来源

- *CatchUp: Depth-Aware Re-Admission of Visual Tokens for Efficient Large Vision-Language Models*，arXiv:2610.23324v1，`https://arxiv.org/abs/2610.23324v1`。
- `pej0918/CatchUp`，commit `d07370be5b080bfecb6dcb78c7ec0c48d5956aa6`，`https://github.com/pej0918/CatchUp/tree/d07370be5b080bfecb6dcb78c7ec0c48d5956aa6`。
