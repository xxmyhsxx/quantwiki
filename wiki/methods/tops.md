---
title: TOPS：结合相关性、覆盖与多样性的渐进视觉剪枝
type: method
tags:
  - vlm
  - token-pruning
  - attention
sources:
  - raw/papers/2026-10-20/tops
  - raw/repositories/2026-10-20/tops
updated: 2026-10-28
---

# TOPS：结合相关性、覆盖与多样性的渐进视觉剪枝

TOPS 在不训练模型的情况下选择较小的视觉 token 子集，让后续语言层处理更短序列。它将“问题关注什么”“还能代表哪些视觉内容”“是否与已选内容重复”组合为贪心评分，在进入 LLM 前及指定语言层逐步缩减候选。删除不保留用于重新接入的隐藏状态，因此后续层只能在当前存活集合中选择。

本页依据 arXiv:2606.27161v3 的主方法、算法/次模分析/调度附录和代表评测，并定向核作者 commit `af3cde6726c0d5a223641b00f175b5e6c445f4c7` 的 LLaVA image launcher、模型分派与 `modeling_llama_tops.py` 加法 RDC 分支。未运行模型或全面核验所有视觉骨干、cache 和位置分支。主文、附录、入口和类默认配置的差异分别保留。

## 1. 三项分数各自解决什么

设当前视觉候选为 V，已选集合为 S，$F_{ij}=\cos(h_i,h_j)$，当前对位置 j 的代表程度为 $m_j=\max_{s\in S}F_{js}$。对未选候选 i，论文定义

$$r_i=\frac1{|T_r|}\sum_{t\in T_r}\operatorname{Attn}(t\to i),\qquad
c_i=\sum_{j\in V\setminus S}[F_{ij}-m_j]_+,\qquad d_i=1-m_i.$$

r 是任务相关性；c 统计新增候选能为尚未覆盖内容补多少；d 衡量候选自身与已选集合有多不同。覆盖看总体代表收益，多样性看新点距离，两者不等价：一个远点可能只代表孤立区域，而稍近的点可能补充一个尚未充分代表的大簇。（Method，Token Optimal Preservation Set。）

先选择 r 最大者作 seed，再对各项归一化，按 $\widetilde r_i+\lambda\widetilde c_i+\alpha\widetilde d_i$ 逐个加入，更新 $m_j\leftarrow\max(m_j,F_{j,i_{new}})$，到达该阶段预算后按原视觉顺序 gather。没有把被删向量平均合并进保留者。

## 2. 相关性由谁提供，何时才能节省计算

Stage I 在 projector 后、进入 LLM 前选择视觉 token，此时没有语言层 text-to-vision attention，论文用视觉 CLS-to-patch 分数代替 r。这一阶段的相关性不是用户问题条件化的 attention；还须先支付视觉编码和 projector 成本。

Stage II 在指定语言层使用动态 text raters。所核 LLaVA 代码先执行当前层，取得输出 hidden states 与该层 attention，再选择并重建短序列。因此选择成本和当前层 attention 已经发生，收益主要由之后的层取得，不能把剪枝层本身也算作已使用短序列。

该代码令文本输出为 $H_T$、视觉输出为 $H_V$，计算 $B=H_TH_V^\top$，**对文本轴** softmax 后沿视觉轴平均，得到每个文本位置的评分 $u_t$，取 $T_r=\{t:u_t>\operatorname{mean}_tu_t\}$。再对当前层 attention 先平均 heads，取这些 raters 到视觉位置的权重并平均，得到 r。这项筛选与随后的 attention 归约不是同一个 softmax。（`modeling_llama_tops.py`，动态 text rater 与 `cross_attn_weights`。）

严格大于均值在全相等时可能得到空集；所读块未见对此的 fallback。实现还假设所选模板的 system/text/visual 分段，使用第一个样本的保留列表。这里保留 B=1 路径范围，不推定任意模板和批量都可直接复用。

## 3. 论文边际覆盖、类默认 MEAN 与公开入口分开读

代码提供两种覆盖分数。对当前 $U=V\setminus S$、$|U|>1$，未选候选 i 的类默认 MEAN 是

$$c_i^{\rm mean}=\frac{\sum_{j\in U}F_{ij}-1}{|U|-1}.$$

在自身相似为 1 的约定下，它是与其他未选 token 的平均相似；每选一点就从 U 移除它，但不会扣除已选集合对其余位置已经提供的覆盖。它偏向剩余集合的代表点，冗余抑制由另外的 d 项提供。

显式 `COVERAGE=SCOPE` 才使用 $\sum_j[F_{ij}-m_j]_+$。已选位置的 $m_j=1$、普通余弦不超过 1 时，那些项为零，因而与论文只对 U 求和一致。这项分数随 m 更新，测新增覆盖。（所核加法分支；其他 `cover_prune_2` 内加权分支不在本页主链。）

**类内缺省不等于公开入口实际选项。** `run_tops.py` 为公开 image profile 选择 `method=tops`，显式设 `COVERAGE=SCOPE` 和 Stage I 的 `2T` 保留量；不能因为类内 `os.environ.get(...,"MEAN")` 就宣称公开入口走 MEAN。该 launcher 的默认覆盖系数来自 profile，也不能用类内 0.1 替代。

归一化也有三种表述：主文写 min-max，附录算法写各项除均值；所核加法代码先对 r 做 min-max，组合时再对 r/c/d 各除均值。均值归一化的部分分母没有统一 epsilon，不能将所有边界输入视为已保护；本轮未测试后果，也未据此确定全部论文表格对应的历史配置。

## 4. 预算是一条逐层轨迹

论文附录调度中，LLaVA-1.5-7B 名义 T=128 对应 $576\to256\to128\to32$，语言层选择点为 L12/L24；13B 则 L15/L30。NeXT 名义 T=320 对应 $2880\to640\to320\to80$。所以表头 T 不表示最后一层仍有 T 个视觉 token，预算比较还要看各层处理了多少 token。（Pruning Schedule 表。）

逐阶段只在存活候选中选择，早删的内容不会在后层被重新发现；相邻层的重要性变化只是支持重新选择当前候选，不能证明丢弃原候选没有代价。[CatchUp](catchup.md)专门讨论保留并重新接入跳过状态，与此处的不可逆收缩不同。

代码在指定层输出后 gather 隐藏状态，重建 `system–visual–text`，并截短 position_ids。完整 KV 与 RoPE/不同骨干的配套语义本轮未全核；减少 hidden 行数不能单独证明全部部署消费者已经对齐。

## 5. 信息论动机不等于实际评分的最优性证明

论文用 $I(S;V,Q)=I(S;Q)+I(S;V\mid Q)$ 组织任务相关性与覆盖，再用条件信息增益受新颖性限制来解释多样性。这些是随机变量层面的概念与恒等关系；运行时 attention/cosine 是可计算代理，没有直接计算这些互信息，也没有证明贪心分数等价于最小化完整模型输出散度。

附录证明覆盖函数 $F(S)=\sum_{j\in V}\max_{s\in S}F_{js}$ 的边际随集合增大而减小，并说明 d 的递减性。它没有由此证明包含动态归一化和多样性项的整个 TOPS 等价于一个固定单调次模目标，因此不能直接给完整流程套全局最优或 $1-1/e$ 保证。（Motivation；Algorithm and Theoretical Analysis。）

相似矩阵需要 $O(n^2)$ 存储与对应计算，朴素地对全部候选求覆盖每步仍需 $O(n^2)$ 归约；m 的单次更新为 $O(n)$，不代表整个选择步骤只有线性成本。实际收益必须计选择、索引、同步和后续模型执行，不能从 token 减少量推同倍加速。

## 6. 作者证据与实现范围

作者覆盖所选 LLaVA 图像/高分辨率/视频、Qwen2.5-VL 与 InternVL3，代表效率表为 A800-80GB、batch=1、LLaVA-NeXT-7B、POPE：baseline 2880 tokens，41.7T FLOPs、265ms；TOPS 名义320，4.2T、85ms、14.8GB、F1 86.3，baseline 为 16.7GB、86.8。主文称 prefill 3.12倍、decode 1.05倍；表中更快方法的质量也不同，TOPS并非这一表所有延迟的最小值。（Experiments，Computational Efficiency 表。）

“保留100%以上相对表现”是特定模型与任务聚合的比值，不是每个样本无损或普遍消除幻觉。训练 free 也不意味着没有配置选择：论文在小型 held-out 子集选择系数。其他骨干、完整源码分支、计时边界与设备收益不由本轮 LLaVA 局部静态核读推定。

## 来源身份

- *TOPS: First-Principles Visual Token Pruning via Constructing Token Optimal Preservation Sets for Efficient MLLM Inference*，arXiv:2606.27161v3，`https://arxiv.org/abs/2606.27161v3`。
- `MAX-7237/TOPS`，commit `af3cde6726c0d5a223641b00f175b5e6c445f4c7`，`https://github.com/MAX-7237/TOPS/tree/af3cde6726c0d5a223641b00f175b5e6c445f4c7`。
