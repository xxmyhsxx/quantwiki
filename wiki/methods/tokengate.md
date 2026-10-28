---
title: TokenGate：借助注意力偏置训练 prefill 剪枝门
type: method
tags:
  - token-pruning
  - prefill
  - training
sources:
  - raw/papers/2026-10-27/tokengate
  - raw/repositories/2026-10-27/tokengate
updated: 2026-10-28
---

# TokenGate：借助注意力偏置训练 prefill 剪枝门

TokenGate 在 decoder 的浅层读过完整 prompt 后，学习保留少量文档 token，让后续层只处理这个短集合。它把用于选择的分数同时放进上层 attention，使任务损失能够训练评分器；硬 top-K 的索引本身仍不可导。这是一种需要任务训练和主干适配的 prefill 压缩，不是直接删掉任意原模型输入就保证质量。

本页依据 arXiv:2610.26754v1 的方法、preliminaries、主结果及 kernel/decode/评测/混合架构附录，并定向核作者 commit `6e51aac5be1bd84bfd747f43f3f67ed595072bc2` 的 `e2e_gate_module.py`、`gate_forward.py` 与 `qwen3_flex_attention.py` 中评分、选择、分层执行、位置和偏置变换。没有完整核验全部训练分支、CUDA kernel、benchmark 入口或模型运行；论文公式与所核函数的差异单独列出。

## 1. 门放在哪里，K 数什么

普通 decoder 的一层先做 attention 并加回残差，得到 a，再做逐位置 MLP。TokenGate 放在第 L 层 attention 之后、该层 MLP 之前：下层及 L 层 attention 仍支付完整序列成本；选择后 L 层 MLP 与更高层只处理保留集合。

可删集合 P 通常是文档 token；保护集合 N 可以包含问题、训练答案和新生成 token。评分器读归一化的 post-attention residual：

$$\tilde b_j=\operatorname{MLP}_{\theta}(\operatorname{LN}_2(a_j^L)),\qquad
b_j=\frac{\tilde b_j}{\sqrt{|P|^{-1}\sum_{k\in P}\tilde b_k^2+\epsilon}}\quad(j\in P).$$

保护 token 的 b 固定为 0。MLP 初始化输出 0；选择 $S=\operatorname{topK}_{j\in P}b_j\cup N$，保持原始次序。**K 只数可删文档**，总长度还包括 N，不能把 K 当作所有层的总 cache 长度。所核实现将共享标量分数归一化后扩到各层各头并乘正增益，取第一上层槽的 head 均值作选择；这些正系数不改变共享分数的排序。（Method，Gate Module；代码 `E2EGate.forward/aggregate`。）

## 2. 为什么离散选择仍能训练评分器

只取 top-K 索引，任务损失没有连续的“改选另一个 token”导数。TokenGate 额外令保留者的分数影响上层 attention。基本式用 $g_j=\operatorname{softmax}_{S}(b_j)$ 乘 $\exp z_{ij}$ 再重归一化；g 的共同分母消去，等价于在 logit 加 b。论文的完整式是

$$\alpha_{ij}^{\ell h}=\operatorname{softmax}_{j\in S,j\le i}
\left[\tau_i^{\ell h}\left(z_{ij}^{\ell h}+c^{\ell h}b_j\right)\right],\qquad
z_{ij}^{\ell h}=q_i^\top k_j/\sqrt{d_{head}},\quad c^{\ell h}=\operatorname{softplus}(\gamma^{\ell h}).$$

c 学习每头对评分器的依赖程度，始终为正。倍率 τ 同时乘 QK logit 与 gate bias，**不是除以 τ**。论文用

$$\tau_i^{\ell h}=\operatorname{softplus}(\sigma^{\ell h})\,
\frac{\log m_i}{\log\max(2,p_i)},$$

其中 m 是在保留因果序列中的 1-based rank，p 是原始 1-based 位置。原始位置继续用于 RoPE；rank 只用于长度校准，二者不能互换。σ 初始化使正系数为 1，但正文式首个 m=1 会给 log1=0；所核 `_ssmax_ratio` 将 m、p 都限制至少 2，再将比值限制不超过 1，首项需按代码保护说明，不能宣称正文式处处严格为正。

固定选集及 τ 时，论文式局部导数为

$$\frac{\partial\alpha_{ij}}{\partial b_k}
=\tau_i c\,\alpha_{ij}(\mathbf1_{j=k}-\alpha_{ik}),$$

因此任务损失能经保留者的 attention bias 回到评分器。这不是对 top-K 换集合的精确导数，也不是“每个参数一定有非零梯度”：若某 query 仅有一个可见 key，attention 恒为 1，其 bias 路径就退化。分数的序列 RMS 分母依赖全部原始分数，未选的 $\tilde b$ 还可能通过共同分母取得间接梯度，不能将剪枝分支的未选分数一概判成零梯度。（Method，Token-Gated Attention、End-to-end Gate Training；导数为整理者展开。）

## 3. 全长和小预算共同训练

训练采用目标答案的标准 next-token 交叉熵，联合优化评分器、γ/σ 与主干 LoRA。每样本使用全长文档预算 $K_{full}=|P|$，再抽一个小预算 $K_{prune}\sim\operatorname{LogUniform}(1,|P|/2)$，训练时为编译效率使用离散候选列表：

$$\mathcal L=\tfrac12(\mathcal L_{K_{full}}+\mathcal L_{K_{prune}}).$$

全长分支**同样带 gate bias**，不仅维持主干能力，还让小预算没选中的文档也获得直接训练信号。门前完整计算共享一次，门后有全长和剪枝两条计算，额外成本没有消失；训练多预算使同一个模型可评估不同 K，不等于换任何任务都无需适配。

本方法不要求用完整模型 logits 作蒸馏教师。零初始化的 b 令初始 gate bias 为零，但小预算仍执行 top-K 子集，并不是初始剪枝分支与完整模型等价。

## 4. 论文与固定函数的倍率并不完全一致

`qwen3_flex_attention.py::_phase2_q_bias` 中，所核分支用 $\tau_i^h$ 缩 query，却将 per-key/head bias $c_hb_j$ 乘该 **key 位置**倍率的跨头均值 $\bar\tau_j$。其 softmax 输入据此为

$$\tau_i^h z_{ij}^h+\bar\tau_j c_h b_j,$$

而不是论文的 $\tau_i^h(z_{ij}^h+c_hb_j)$。一般 i、j 不同且 head 系数不同，两式不能直接等同。对应梯度仍存在，只是系数不同；没有据此测量质量后果或判断全部入口。源码局部旧注释还有不同倍率表达，本页以实际 `_ssmax_s_eff` 与变换语句为依据，不以注释替代运算。

所核选择辅助路径可对送入 top-K 的分数 detach，同时保留返回 bias 的计算图；没有因此把整个 gate 的梯度切断。仓库还有 threshold/random 等实验分支，本页讲论文的 top-K 方案，不将它们混作主方法。（固定代码上述函数与 `gate_forward.py` 选择辅助逻辑。）

## 5. Decode 与混合架构的状态边界

默认情况下，L 及以下 attention 已在 prefill 处理完整上下文，其 KV 仍完整；L 以上从未为被删 token 生成 KV。decode 新 token 在下层看完整 prompt，在上层只看保留 prompt 和已经生成的 token。prompt 的 gate 分数固定保存，新生成 token 保护且 b=0；其原始位置从原 prompt 末位置继续。

另有裁剪下层 KV 的选项；论文主实验明确关闭该选项，以隔离 prefill 剪枝收益。所核 `prefill_for_decode` 的 `prune_phase1_kv=False` 也将下层裁剪置于条件分支，其返回注释称“所有层都短”不能当作默认执行事实。

Qwen3.5 的上层 Gated DeltaNet 没有 softmax attention 权重，不能直接添加上述 bias。论文让它们在保留子序列上从空递归状态开始运行，仅上层 full-attention 层使用 token-gated attention。下层 DeltaNet 已形成完整 prompt 的固定大小递归状态，无法逐 token 删除其中一部分。这不是从一个已完成的递归状态中精确剔除被删 token 的贡献。（Appendix，Decoding、Hybrid-Attention Architectures。）

## 6. 报告收益依赖训练、任务与执行支持

论文在五项任务分别训练 Qwen3-1.7B：2WikiMultihopQA、RepoBench-P、MultiNews、BioDEX 与 NIAH；比较基线也使用相应 LoRA 微调主干。推理以 bf16、batch size 1、单 A100 计时，主实验 gate 为 L=1，K 在 64–8192 之间扫描。论文报告在各任务匹配完整上下文指标的配置上，TTFT 降低 1.4–11.3 倍、peak prefill GPU memory 降低 1.5–3.4 倍。它们是跨配置范围，不表示每个 K、任意任务或每个样本都质量不变。

上层 attention 需要支持 per-key/head bias。论文实现改造 FlashAttention-2，并结合编译、短长度 CUDA graph 与 padding；这些成本已经属于执行设计，普通框架只 gather token 不会自动得到同等速度。峰值 prefill 内存也不是总模型权重或所有层 KV 一律缩小同倍：前面完整层的工作集仍在。

混合架构结果明确指 Qwen3.5-2B：NIAH-32K、gate L=3 时匹配完整模型准确率的 TTFT 改善 3.8×；更浅 L=1/2 的最高 7.8× 允许约 6% 准确率差异。主文设置段有一次写作“Qwen3-2B”，结果和架构附录则写 Qwen3.5-2B，本页按后者保留身份。以上为论文报告，未复现训练、模型或设备性能。（Results；Appendix，Implementation and timing。）

## 7. 与其他删 token 方法的关系

[TOPS](tops.md) 在视觉子集中用手工分数选择，[CatchUp](catchup.md) 允许跳过者在深层回来，[FastVLA](fastvla.md) 按动作预测历史调预算；TokenGate 学习文档选择及主干对短集合的适应。它同时减少后续 hidden 计算和上层 KV 生成，而单独裁剪已生成 KV（如 [DropKV](dropkv.md)）未必减少此前 prefill 的完整计算。

## 来源

- *TokenGate: Adapting LLMs for Fast and Memory-Efficient Prefill with Learned Token Pruning*，arXiv:2610.26754v1，`https://arxiv.org/abs/2610.26754v1`。
- `token-gate-llms/TokenGate`，commit `6e51aac5be1bd84bfd747f43f3f67ed595072bc2`，`https://github.com/token-gate-llms/TokenGate/tree/6e51aac5be1bd84bfd747f43f3f67ed595072bc2`。
