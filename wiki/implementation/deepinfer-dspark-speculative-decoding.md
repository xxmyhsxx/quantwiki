---
title: DeepInfer DSpark：候选生成、概率验证与 KV 有效范围修正
type: implementation
tags:
  - inference
  - speculative-decoding
  - kv-cache
  - kernels
  - dflash
sources:
  - raw/repositories/2026-10-20/deepinfer
updated: 2026-10-21
---

# DeepInfer DSpark：候选生成、概率验证与 KV 有效范围修正

推测解码让较小的 draft 路径先提出一串候选，再由主模型一次处理多个位置，计算各候选的条件分布。验证只保留从头连续接受的候选；遇到首个拒绝时从修正分布抽一个新 token，全部通过时则从末行再采样一个。这样一轮可提交“接受前缀＋一个最终 token”，同时必须收回无效候选占用的逻辑历史。

本仓库的 DSpark 配置接入 `models/mtp/dflash.py:DFlash` 和 MTP sampler/pool；“MTP”在这里包含 draft 与验证的运行时状态，不意味着每个候选都再跑一次完整主模型。本页固定 DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，选择 NVIDIA、稳定 Decode、CP=1、完整词表 `force_topk=0`、固定最多三候选、无 golden override/SO/blacklist/停止截断的路径。三候选是教学配置，不是该版本默认值。

概率记号统一为 $Q_i$ 表示 draft proposal、$P_i$ 表示主模型 target，均为相应温度/过滤后的归一化分布。所读源码的拒绝修正带 `DRAFT_PROB_PENALTY=5e-5`，不能将本实现无条件称为理想算法的严格分布等价；具体差别见第 4 节。本文不使用尚未取得的 DSpark 论文训练结论或性能报告。

```mermaid
flowchart TD
    H[主模型所选层特征] --> DC[DFlash 历史 key]
    G[上一轮已确认输出 ID] --> D[Seed / noise 的 draft block]
    DC --> D
    D --> Q[基础 logits / 可选 Markov / 候选与 proposal 分布]
    Q --> POOL[MTPInfoPool]
    Q --> M[主模型输入：确认 token 加候选]
    M --> P[各位置的 target 分布]
    POOL --> V[概率比值验证与拒绝修正]
    P --> V
    V --> F[只保留连续接受前缀与一个最终 token]
    F --> C[输出提交 / 修正 KV 有效进度]
    F --> G
```

## 1. 同一请求的起点：已输出 ID 2，自身还未进主模型

[最终输出与采样](deepinfer-output-and-sampling.md)的请求已提交 7 个 token，最后一个是位置 6 的 ID 2；主模型逻辑缓存只处理到位置 5，即 `cache.num_tokens=6`。以下续用这个请求位置，展示已进入稳定 DSpark Decode 的三候选轮。draft/target logits 在小例中给定，不声称用上一节人为构造的 LM 权重运行了真实 DFlash 或整个主模型。

draft 入口的 `golden_tokens` 指本轮已确认的新输出，用来启动下一串候选；它与用户强制输出的 `golden_output` override 不是同一功能。本例 anchor 为 ID 2，将提出位置 7、8、9 的三个候选。

首次进入和 Prefill 另有初始化：所读 Prefill 分支只返回 prompt 最后位置的采样结果，不在该分支直接运行 `decode_forward` 生成候选。`MTPInfoPool` 的 slot 0 保存确定的 padding token/分布供启动与占位，不能读成未初始化显存；本文的数值追踪从已有 proposal 的稳定轮开始。（`layers/sampler.py:forward`；`layers/mtp_info_pool.py:MTPInfoPool.__init__`；`engine/llm_engine.py:_process_model_outputs`。）

## 2. 候选隐藏状态成块计算，Markov 校正和抽样仍有先后

主模型在配置选中的层保存 draft 特征。实际 tap 位于这些层的 `attn_norm_forward` 之后，取 `residual.residual`，`dflash_input_store` 在 mHC 路轴求均值并写入拼接特征。主模型前向末尾调用 `DFlash.update_main_cache`，将拼接特征投影、归一化，再投影为每个 DFlash 层的 main key，经过 norm/RoPE/量化写到该层 SWA cache。它们提供 draft 的历史上下文，来源不是最终词表 logits。（`decoder_layer.py:forward/_store_dflash_input`；`tilelang_ops/dflash.py:dflash_input_store`；`deepseek.py:forward`；`dflash.py:update_main_cache`。）

`DFlash._embed_draft_init_tokens` 建立长度为 $N$ 的 block：第一项是 anchor，其余为配置的 noise token。本例 $N=3$、教学 noise ID=0：

```text
draft 输入 ID： [2,0,0]
draft 输入位置：[6,7,8]
这三行分别预测：[位置7, 位置8, 位置9]
```

这些行一起经过配置的 DFlash decoder 层，其内部仍有 mHC、Attention 和 MLP/MoE，但参数和专家配置可与主模型不同。draft keys 写到本轮 block 的位置；构造的每行索引都包含相同的有效历史窗口及整个新 draft block，因此这里不是逐个候选输入真实采样 ID 后再重跑 Transformer 的普通自回归流程。（`dflash.py:forward_drafts`；`decoder_layer.py:DFlashDecoderLayer`；`attn.py:DFlashAttention.forward_drafts`；`input_metadata/dflash.py`；`cuda/get_kv_index.py:get_fused_dflash_get_input_tl`。本页 `attn.py` 位于 `models/v4_modules/`。）

末尾归一化后，一次词表投影得到每个 draft 位置的基础 logits $B_i$。若启用一阶 Markov 分支，采样循环执行：

$$L_i=B_i+W_{M2}E_{M1}[t_{i-1}],\quad t_0=anchor,\quad t_i\sim Q_i=\operatorname{ProcessSampling}(L_i).$$

Markov embedding 查上一枚已采样 ID，低秩投影将它变成词表校正并加到基础 logits。hidden block 无需逐候选重跑，但 $Q_{i+1}$ 会通过 Markov 项依赖刚采样的 $t_i$；不能将三个候选说成完全独立。未启用 Markov 时跳过校正。（`dflash.py:sample_drafts`。）

教学例给出以下处理后 proposal，取随机数 0.55、0.2、0.6，按 CDF 依次抽到 `[3,1,4]`：

| proposal | ID 0 | ID 1 | ID 2 | ID 3 | ID 4 | ID 5 | 抽到的候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $Q_1$ | .1 | .1 | .1 | .4 | .2 | .1 | 3 |
| $Q_2$ | .1 | .5 | .1 | .1 | .1 | .1 | 1 |
| $Q_3$ | .1 | .1 | .1 | .1 | .5 | .1 | 4 |

脚本以六词、一维 Markov embedding/输出矩阵及三行给定基础 logits 实现上述顺序，并检查换掉上一 ID 会改变下一 proposal；它没有运行 DFlash 神经网络。温度取 1，关闭 top-p/top-k 截断，以免混淆采样策略与接受规则。

confidence head 另用 draft 的 norm 前隐藏状态及可选 Markov embedding，经 `sigmoid(projection/temperature)` 预测接受率。该标量服务预算/调度和误差统计，不代替 $P/Q$ 验证。生产调用为本仓库 TileLang `confidence_head_fused`，不从函数名推断它是普通 Linear。（`dflash.py:ConfidenceHead`；`tilelang_ops/dflash.py:confidence_head_fused`。）

## 3. Proposal 要保存分布，主模型的验证行要向前错一位对齐

`sample_drafts` 将候选 ID、**实际采样时的处理后 logprobs** 和 confidence 写入 `MTPInfoPool`。仅保存 ID 不足以计算 $P_i(t_i)/Q_i(t_i)$。pool 按 scheduler slot 寻址，slot 宽度为最大 $N$，不依赖每轮 batch 行是否移动。完整词表 logprobs 为 FP32；`force_topk` 分支还要保存词表 ID 映射，对齐与 SO 约束后的验证由[受约束推测解码](deepinfer-constrained-speculative-decoding.md)承接。（`layers/mtp_info_pool.py:store`；`tilelang_ops/store_mtp_info.py`。）

例子 proposal 位于 slot 2，$N=3$，所以三行 pool 地址为 6、7、8；下一轮的新 proposal 可写到 slot 3 的 9、10、11 行。slot 0 为保留占位。sampler 先读上一串 proposal，再为下一轮调用 DFlash 写新串；现有实现依赖同一 stream 的顺序，不将旧 proposal 和新 proposal 混用。（`sampler.py` 的 pool 写后读说明与 `forward`；`csrc/engine/prepare_sample.cpp`。）

下一次主模型输入为：

```text
input_ids = [2,3,1,4]
positions = [6,7,8,9]
seqlen_q  = 4
```

主模型一次前向计算四行，每行仍按该输入位置的因果范围读取历史。各行 logits 预测的是其后一个位置：

| 主模型输入行 | 条件前缀截至 | 输出用于 | pool read row | is_verify |
| --- | --- | --- | ---: | --- |
| row 0：位置 6 的 ID 2 | 已确认 anchor | 验证位置 7 的候选 3 | 6 | True |
| row 1：位置 7 的 ID 3 | anchor、候选 3 | 验证位置 8 的候选 1 | 7 | True |
| row 2：位置 8 的 ID 1 | anchor、候选 3、1 | 验证位置 9 的候选 4 | 8 | True |
| row 3：位置 9 的 ID 4 | 包含所有候选 | 全部通过后额外预测位置 10 | 0 | False |

不能将候选 ID 3 与输入它那行的输出比较，那行预测的是再下一个 token。`prepare_verification_metadata` 以每请求首行 `ftp`、`seqlen_q` 生成 request/局部步号/验证 mask；末行固定为 fresh row。即使末行读 pool row 0，也不会对它执行 proposal 接受测试。（`tilelang_ops/sampler.py` 的对应函数；`prepare_sample.cpp:prepare_sample`。）

## 4. 按概率比值接受，首个拒绝行从修正分布采样

对候选 $t_i\sim Q_i$，普通验证的接受概率是：

$$a_i=\min\left(1,\frac{P_i(t_i)}{Q_i(t_i)}\right),\qquad accept_i=(u_i<a_i).$$

实现通过 target/draft 的 logprob 差求这个值；$P_i$ 也已应用本请求的采样处理。当前行读取其生成时保存的 $Q_i$，而不是用最新 draft logits 重算一个分布。接受测试使用独立随机流，不要求候选等于主模型 argmax。（`fused_sample.py:fused_sample_ref`；`cuda/fused_sample.py:fused_sample_tl` 的 `accepted_s` 分支。）

例子的三行 target 为：

| target | ID 0 | ID 1 | ID 2 | ID 3 | ID 4 | ID 5 | 候选及接受率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| $P_1$ | .1 | .1 | .35 | .3 | .1 | .05 | ID 3：.3/.4=.75 |
| $P_2$ | .4 | .1 | .1 | .1 | .2 | .1 | ID 1：.1/.5=.2 |
| $P_3$ | .05 | .1 | .1 | .15 | .5 | .1 | ID 4：.5/.5=1 |

给定接受随机数 `[.6,.7,.1]`，逐行原始决定为 `[True,False,True]`。第一候选 ID 3 不是 $P_1$ 的 argmax ID 2，仍可接受。第三行单独测试通过，却依赖已经被拒绝的第二候选前缀，后面不能据此提交它。

理想拒绝修正通常写为 $(P_i-Q_i)_+$ 并归一化；本版本实际使用：

$$r_i(v)=\max(P_i(v)-\alpha Q_i(v),0),\quad
\alpha=\exp(-5\times10^{-5}),\quad R_i=\frac{r_i}{\sum_v r_i(v)}.$$

第二行得到：

```text
r_2 ≈ [0.300005,0,0.000005,0.000005,0.100005,0.000005]
R_2 ≈ [0.74996563,0,0.00001250,0.00001250,0.24999688,0.00001250]
```

修正抽样的教学随机数为 .2，所以得到 **ID 0**。未经 penalty 的修正只在 ID 0、4 上有质量，这里给原本相等的部分也留下了微小正质量。$P_2$ 的拒绝概率为 .4；在理想实数、无定点舍入下，对“一枚候选加接受/拒绝修正”穷举得到的输出分布相对 $P_2$ 最大绝对差约 `1.37488e-5`。这是整理者对本例的离散求和，不是 GPU/模型质量测量；不能从它推出全部部署误差界，也不能宣称严格保持 target 分布。（`tilelang_ops/common.py:DRAFT_PROB_PENALTY` 及来源注释；脚本穷举。）

CUDA 核将修正质量编码成定点，使用独立的拒绝抽样随机流。负候选 sentinel 强制拒绝；若定点修正总质量为零，生产核回退到第一个最大 logit ID。此回退也不能用 reference 的普通 CDF 替代。完整随机/定点边界未实测。（`cuda/fused_sample.py` 的 reject 分支；随机流与普通采样关系见[最终输出与采样](deepinfer-output-and-sampling.md)。）

## 5. 接受结果必须变成连续前缀，只留下一个最终行

各行的采样可以并行完成，但输出选择依赖第一个失败位置。`get_accept_result` 将原始接受决定变成 `effective_accept` 和 `is_final`；其设备体沿请求此前行检查“仍存活”，第一拒绝或末尾 fresh 行才成为最终行。（`tilelang_ops/sampler.py:get_accept_result_ref`；`cuda/sampler.py:get_accept_result_tl`。）

本例为：

```text
候选                     [3,1,4]
原始接受决定             [T,F,T]
verified_token_ids       [3,-1,-1,-1]
is_final                 [F,T,F,F]
last_valid_offset        1
sampled_token_ids        0
实际输出                 [3,0]
```

`last_valid_offset=1` 是接受的 draft 数 $A$；不是本轮总输出数。最终输出是 $A$ 个已接受候选加一个 correction/fresh token。全部三候选通过时，前三行保留 `[3,1,4]`，再用第 4 行 $P_4$ 正常抽一个 bonus；本例给 $P_4=[.2,.1,.1,.1,.4,.1]$，教学随机数 .8 抽到 ID 4，总输出 `[3,1,4,4]`。

返回的 token logprob 通过主模型处理后的 `logprobs` 查询。第二行从修正分布抽到 ID 0 后，记录的是 `log(P_2(0))=log(.4)`，不是 `log(R_2(0))`；proposal pool 中的 `log Q` 则另供验证使用。（`sampler.py:_verification` 的 `token_logprobs_cur=map_lookup(...)`。）

统计名也需按源码解释：`num_generated_tokens[step]` 累加该深度的有效接受候选，不包含最后单独采样的 token；`num_verified_tokens[step]` 统计验证行，包括在首拒绝之后算过但不能提交的行。本例分别为 `[1,0,0]`、`[1,1,1]`，实际提交仍为 2 枚，不能直接把前者之和当作生成总数。（`finalize_verification_ref`；`cuda/sampler.py:finalize_verification_tl`。）

核还计算 `accept_probs≈1-sum(r)`，用于 confidence 误差/调度统计；它是整体 proposal/target 重叠的估计，与本次已抽候选的条件接受率 $a_i$ 不同。例如本例第二行约为 .599975，而 ID 1 的接受概率为 .2。confidence head 的预测也不能与这两者混成一个标量。

## 6. 输出提交后，KV 有效前缀按 A 而不是 N 推进

验证前 `cache.num_tokens=6`，主模型四行已经计算位置 6–9，所以物理上可能写出 10 个位置范围内的历史。首个拒绝后，只允许保留 anchor 及接受前缀，也就是位置 6、7 的本轮贡献。位置 8、9 虽算过，却对应错误的候选内容。

无 EOS/抢占/长度截断时：

$$C_{valid}=C_{before}+1+A,\qquad
L_{committed}=L_{before}+1+A.$$

本例 $C_{before}=6,L_{before}=7,N=3$：

| 分支 | 接受候选 A | 本轮提交数 | 前向曾计算到的逻辑长度 | 修正后的缓存进度 | 已提交序列长度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首候选拒绝 | 0 | 1 | 10 | 7 | 8 |
| 第一通过、第二拒绝 | 1 | 2 | 10 | 8 | 9 |
| 全部通过 | 3 | 4 | 10 | 10 | 11 |

实际 `scheduler.process_outputs` 先 `advance_optimistically(seqlen_q)`，只收集 `verified_token_ids` 的接受前缀，再追加最终 sample、逐枚检查停止条件，最后 `commit_processed_tokens(token_cnt)`。EOS/长度截断会让真正提交数更少；在途抢占已复位的旧输出会跳过。表格条件不覆盖这些分支。（`csrc/engine/scheduler.hpp:process_outputs`；`sequence.hpp:KvCacheState`。）

“回退”不要求立刻把无效 KV 字节清零。下一轮重算正确的 token 并覆盖相应位置，索引/有效长度排除尚未覆盖的尾部。本例位置 8 原来写的是候选 ID 1 的状态，下轮必须以 correction ID 0 重算；末尾 correction 自身尚未拥有正确的主模型 KV。

这依赖足够的回退存储，不能只缩短计数：SWA ring 按窗口加 backtracking 余量分配；C2 score/latent state ring 也保留回退历史。固定环境保证 backtracking 至少为 `N+1`，compression ring 大小为 `ratio+backtracking-1`。本例窗口 2、N=3 时最小 SWA ring 为 6，C2 state ring 为 5；首候选拒绝、重新从位置 7 开始时，旧位置 6 的半组 state 必须仍在，才能与新位置 7 重新压缩。（`environ.py`；`worker/cache_engine.py:get_inference_swa_block_size/get_inference_compress_block_size`。）

本例拒绝第二候选后，完整 C2 组数从曾写出的 5 组收回到有效 4 组。下一轮位置 8 只允许读前 4 组，并改写当前位置 state；位置 9 才由修正后的 8、9 重新生成第 5 组。SWA 和压缩索引按新的位置/长度构造，不能继续沿乐观长度读取旧候选组。（[Attention 的组末与有效范围](deepinfer-attention-execution.md)；`prepare_v4_decode_metadata.py` 与压缩 state 设备局部。）

## 7. DFlash 缓存覆盖与 ZOS 长度修正分别做什么

主模型 `update_main_cache` 在接受结果产生前，将包括后来被拒绝的所有 query 特征写入各 DFlash 层的 cache。DFlash 下一次生成以 `ap=positions[ftp]+last_valid_offset` 为有效锚点，先写完整新 block 的 draft keys，再读历史窗口与该 block。本例 `ap=6+1=7`，新 anchor 是 correction ID 0，draft 输入位置为 8、9、10。位置 8、9 的无效 main-feature key 因而在任何本轮 draft 读取前被新 draft keys 覆盖；历史窗口只取到有效 ap。这是 DFlash cache 的覆盖协议，不是给主模型 KV 直接换一个长度就完成所有回退。（`dflash.py:update_main_cache` 的说明；`input_metadata/dflash.py:build_dflash_input`；`cuda/get_kv_index.py:get_fused_dflash_get_input_tl`；`attn.py:DFlashAttention.forward_drafts`。）

ZOS 下，下一轮主模型前向可能早于 CPU 对上轮结果的提交。设备保存的 `num_accepted_tokens_gpu` 实际为 $A=last_valid_offset$。旧请求 remap 后使用：

$$seqlen_k\mathrel{+}=seqlen_q^{new}-(N-A).$$

左边初值是该准备阶段去掉当前 q 后的乐观历史基线，不可把一个已经修正的 KV 长度再扣一次。本例乐观历史基线 10、新 q=4，得到 `10+4-(3-1)=12`，对应正确输入位置 8–11；不是继续从位置 10 开始。旧请求的输入首项从上轮 sampled ID 0 读取，后续项从新 DFlash candidates 读取。CPU 后处理再把同一结果落实到请求对象。（`csrc/engine/zos.cpp:prepare_zos_inputs`；`worker.py:_correct_seqlens_qk`；`tilelang_ops/compute_seqlens_k_zos.py`；`gather_input_ids_zos.py`。）

固定最大候选数和本轮验证数也不同。运行时可以生成最大 N 个 proposal，却只调度其前 $q-1$ 项；[动态候选预算](deepinfer-dynamic-draft-budget.md)续用本请求，解释 confidence 累乘、CPU 选总额和 ZOS GPU 重分配，以及缩短验证后的 fresh 行/逻辑 KV。[受约束推测解码](deepinfer-constrained-speculative-decoding.md)再用 q=2/q=4 对照解释 force-topk 词表对齐、SO 预演与非法候选、fresh/拒绝采 EOS，以及接受前缀内部的停止/cache/payload 截断；golden override、trigger/bound、CP>1 及全部抢占组合仍未全核。整体异步日程由[推理执行](deepinfer-inference-execution.md)承接。

## 8. PyTorch 与专用算子分工、算例边界

| 操作 | 固定路径的执行者 |
| --- | --- |
| noise block 的 full/赋值、arange/切片/stack、pool 缓冲分配与对象组织 | 普通 PyTorch/Python；赋值和复制可执行设备工作 |
| 所选层 mHC 特征均值保存、confidence sigmoid、draft metadata、pool 写入 | 本仓库 TileLang 专用算子 |
| 主特征投影、draft/query/输出投影、LM logits、Markov 校正 GEMM | DeepGEMM；embedding 查表使用专用 gather |
| draft Attention、MLP/MoE | FlashMLA、DeepGEMM/TileKernels/DeepEP 等既有专用路径，按配置选择 |
| 验证元数据、P/Q 接受、修正抽样、连续前缀和输出打包 | 本仓库 TileLang；所列 PyTorch reference 只用于解释/核对 |
| 逻辑缓存提交、停止与调度 | C++ scheduler 和 Python worker/引擎 |
| ZOS 回接 ID、长度修正 | 本仓库 TileLang；CPU 准备 request remap |
| 主模型及 DFlash 的 CUDA Graph | PyTorch 图捕获/重放各自的设备工作 |

[CPU FP64 请求算例](../assets/deepinfer-dspark-speculative-decoding/small-request-example.py)续用上一例的 ID 2、已提交长度 7 和逻辑缓存长度 6；给定神经网络输出边界的小分布与随机数，核对 Markov 条件、pool 地址、错位验证、比值接受、带 penalty 修正、接受前缀、首拒绝/中途拒绝/全通过、计数、ZOS 公式和回退 ring 保留。没有运行真实主模型/DFlash、GPU RNG/定点、KV packing、collective 或 scheduler。六词教学分布也不满足真实 CUDA sampler 的尺寸约束。代码核读和教学算术不证明加速收益或全模型质量；head mixing 外部设备体等既有未核范围仍保留。

## 来源身份

- DeepInfer，commit `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。本轮补读 DFlash 的特征/cache、成块 forward/Markov/confidence/采样与 pool，主验证 sampler、所列 CUDA 接受/修正/前缀打包设备主线及 reference，scheduler 提交、ZOS、回退容量与 metadata；复用先前 Attention/MoE/普通采样解释。不将完整材料保存、静态阅读或 FP64 算例称为模型、设备或性能复现。
