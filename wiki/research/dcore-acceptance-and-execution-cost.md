---
title: DCore 受控研究：接受长度何时值得额外执行成本
type: comparison
tags:
  - speculative-decoding
  - inference
  - performance
  - evaluation
sources:
  - raw/papers/2026-10-28/dcore
  - raw/repositories/2026-10-28/dcore
updated: 2026-10-30
---

# DCore 受控研究：接受长度何时值得额外执行成本

When Does Better Acceptance Pay? 比较自回归、块并行和半自回归草稿方法，研究接受更多候选是否值得提议、验证和状态维护的成本。它先区分已发布结果、统一推理下重测已有 checkpoint、统一目标生成数据后重训配方，再比较接受长度、完整轮次成本和吞吐。DCore 是其中选出的低提议延迟基线：DFlash 的五层块并行骨干，加上 DFlare 的逐层目标特征混合与 D-PACE 的位置加权训练。

本页依据 arXiv:2610.24993v3 的主文、关键表图，以及训练、测量、服务、DCore、熵、采样前缀和损失消融等附录；定向核对父仓库 `ae8f2456ec6988c3fe9a5aaf4dccaf5ac6a2d4b3` 的训练入口、配置、模型、损失和 SpecBench，以及其 SGLang 子模块 `33a229fb704bc4937220ce88c2eea3256ee9443a` 的 DFlare 模型与 DFlash worker 必要路径。静态核对不等于已训练、安装、运行或复现吞吐；其余草稿架构、设备采样核和全部服务组合未全核。

## 1. 接受长度要偿还完整轮次成本

[推测解码](../fundamentals/model/speculative-decoding-proposals-verification-and-cost.md)先提议候选，再由目标模型验证并提交连续前缀。论文将 $\tau$ 定义为每个验证步骤提交的 token 数，包含纠正/bonus 的计账；它不是单个候选的接受概率。若 $A$ 是一条链连续接受的候选数，忽略 EOS 和输出上限时，$\tau$ 的期望对应 $\mathbb E[A]+1$。

对相同工作负载和并发，且 token/step 的汇总兼容时，设完整轮次时间为 $\lambda_{\rm step}$、普通目标解码每 token 时间为 $\lambda_{\rm base}$，则

$$\mathcal S=\tau\frac{\lambda_{\rm base}}{\lambda_{\rm step}},\qquad
\mathrm{TPS}_A>\mathrm{TPS}_B\iff
\frac{\tau_A}{\tau_B}>\frac{\lambda_{{\rm step},A}}{\lambda_{{\rm step},B}}.$$

完整轮次包含提议、目标验证、接受处理和其他开销；单看 proposal latency 不够。教学例：每轮 10 ms 提交 4 个 token 为 400 token/s；改成 14 ms 提交 5 个，接受长度增加 25%，成本却增加 40%，速率降至约 357 token/s。这不是论文实测。（§2.3，式 1–2；例子为整理者计算。）

这个关系也不允许将跨任务平均 $\tau$、另一组实验的阶段中位数和不同并发的 baseline 相乘来“复算”吞吐。先对齐对象、分母和负载，才能比较。

## 2. 受控比较保留了哪些差异

作者使用关闭 thinking 的 Qwen3-4B 与 Qwen3-8B。每个目标分别对相同 Open-PerfectBlend prompts 贪心重生成响应，生成上限 4,096、seed 42，为该目标提供一套共享训练语料。比较六种配方：Eagle-3、DFlash、DFlare、D-PACE、Domino、DSpark，随后加入 DCore。（§2.1；训练附录。）

统一数据不等于把全部模型变成同一结构。块并行和半自回归采用五层骨干，DFlare 从其默认七层调整为五层；Eagle-3 保留单层 AR、约 32k 的缩小草稿词表及自己的训练日程。各自关键损失、上下文输入和训练策略也保留。因此主结论属于**完整配方在共同条件下的比较**，不能把剩余差距都归于一个孤立结构。

作者报告 GSM8K 的最高与最低 speedup 差距，从来源论文的 4.60，到统一推理重测的 2.84，再到共享数据重训的 1.53；MT-Bench 相应为 1.36→0.85→0.23。单位是加速倍率之差，已发布结果仍带各自来源条件。这个收窄说明对齐会改变比较图景，不独立量化每一种训练或评测差异的因果贡献。（§3，图 1。）

## 3. 三种温度协议先明确“接受”的含义

记目标温度和草稿温度为 $T_t|T_d$。论文在统一框架中测试：

| 配置 | 候选与接受规则 | 主要检查什么 |
| --- | --- | --- |
| $0|0$ | 双方贪心，候选匹配目标 argmax 才接受 | 贪心路径的一致性 |
| $1|0$ | 目标采样、草稿确定；候选 $\hat x$ 以 $p(\hat x)$ 接受 | 确定候选在目标分布中的概率 |
| $1|1$ | 草稿从 $q$ 采样，以 $\min(1,p(\hat x)/q(\hat x))$ 接受 | 两个分布的重叠与前缀条件 |

采样在首次拒绝后从 $[p-q]_+$ 归一化的残差分布取纠正项；贪心草稿是 $q$ 为点质量的特例，拒绝后从排除 $\hat x$ 的目标分布采样。固定上下文下，采样提议的期望单点接受率为

$$\alpha(p,q)=\sum_v\min(p(v),q(v))=1-\operatorname{TV}(p,q).$$

这不同于独立抽两个 token 后只比较是否相同，后者接受概率为 $\sum_vp(v)q(v)$。损失中的 L1 项又是 $\|p-q\|_1=2\operatorname{TV}(p,q)$，不能混用系数。（测量、来源协议与损失消融附录。）

上述是论文的无损验证规则；无损指保持目标分布，不要求同 seed 逐字相同，也不由若干任务准确率接近来证明。$1|1$ 不含 Eagle-3 的确定性 top-k 树，不能把这类树当成从普通单链 $q$ 独立采样。

### 3.1 验证器必须使用真实的提议条件分布

逐位置公式中的 $q_j$ 应当是实际提议过程在相同历史下的条件分布 $Q(y_j\mid x,y_{<j})$。块并行骨干不读取候选 ID，只说明网络输出不依赖这些 ID；要进一步把各位置固定的边缘分布直接交给单链验证，还需要在给定 context 后按各行分布独立抽样。若抽样本身跨位置相关，就必须提供相应的真实条件概率，不能只提供边缘 logits。（采样草稿附录明确假设 $y_j$ 独立于 $y_{<j}$；此处为条件的展开。）

教学反例：目标的两位置独立且均匀取 A/B，草稿却共享一次硬币，只提议 AA 或 BB。两位置边缘 $q_j$ 都是 $(1/2,1/2)$；误用它们验证会全部接受，输出缺少 AB/BA。真实的第二位置条件分布是“重复第一枚”，接受概率应为 $1/2$，拒绝后由残差选择另一枚，才能恢复目标联合分布。这里的错误是跨位置共享同一次抽样结果；使用同一个随机数生成器产生多次独立抽样，并不等于这个反例。

固定源码 `sample_dflash_draft_tokens` 为 logits 的每个元素准备指数噪声，再按行选 categorical 结果，表达了按行独立抽样的设计。静态调用核对没有验证所有设备 RNG 或 Graph 路径的分布性质。本页 §5 的固定 $q_j$ 前缀下界也以这种分布独立性为前提，不能仅由“不回流候选 ID”推出。

## 4. DCore 一轮怎样产生并行候选

三类草稿的关键区别在**是否读取本轮已经选出的候选 token**。AR 逐 token 调用骨干；半 AR 在并行骨干后增加候选间的因果修正；DCore 属于块并行，先算出各候选位置的分布，再选 token，本轮前一个随机候选不会回流进后一个分布。

DCore 的窗口预算 $B\in\{8,16\}$ 含 context-only anchor。以 $B=16$ 为例，草稿输入是一个已知 anchor 加 15 个 mask 位置，一次五层前向预测 15 个候选；anchor 自身不计草稿预测损失。目标对整窗作因果验证，留下接受前缀，并给出下一枚纠正/bonus，更新有效缓存后再开始下一轮。不能将 $B=16$ 写成 16 个新草稿再额外加 bonus。DSpark 使用 predictive anchor，对齐同一验证窗口时 block size 为 $B-1$；不同方法的 block size 数字不可直接当成相同预算。（服务附录；训练 `anchor_prediction` 分支和 DFlash worker 的 `[anchor,d1,…]` 构造。）

### 4.1 每个草稿层有自己的目标特征混合

目标前向提供九个已选层的特征。固定一个上下文位置，记它在第 $t$ 个已选目标层的特征为 $h_t\in\mathbb R^d$，$t=1,\ldots,9$。草稿第 $i$ 层使用

$$a^{(i)}=\operatorname{softmax}(W_{\rm fuse}[i,:]),\qquad
c^{(i)}=\operatorname{RMSNorm}\left(\sum_{t=1}^{9}a_t^{(i)}h_t\right).$$

各草稿层可以读不同层级的目标表示，不再共享一次统一的特征投影。$W_{\rm fuse}$ 是训练参数，推理中系数不按当前问题重新求解。所核 8B 配置为五个草稿层、隐藏维 4,096、九个 `target_layer_ids=[1,5,9,13,17,21,25,29,33]`；这些是该配置的捕获索引，不泛化成其他目标的固定层号。

训练 `DFlareDraftModel.forward` 将拼接特征重排为 `[batch,sequence,9,d]`，用 softmax 权重混合并归一化；每层对目标 context 和 mask/noise hidden 分别做 K/V 投影。SGLang `models/dflare.py` 的 `project_target_hidden` 接收 `[N,9d]`、输出 `[N,5,d]`，再由对应层准备其 context KV；`kv_proj_only` 使用专用目标投影。草稿层对 mask 位置的交互仍存在，但输入不含之后才抽出的本轮候选 ID，不能因此称为采样前缀条件化。

### 4.2 位置权重把前缀可达与后续机会联系起来

对有效候选位置 $j$，令 $\pi_j=q_j(x_j^\star)$ 为草稿赋给目标重生成 token 的概率。所核 CE/D-PACE 分支计算

$$s_j=(1-a)\pi_j+a,\quad a=0.5,\qquad
P_m=\prod_{i\le m}s_i,\qquad
w_j=\sum_{m\ge j}P_m.$$

前缀乘积把早期不可信对后续到达的影响串起来，后缀求和又计入通过当前位置后可能延续的多个位置；越早的位置影响越多前缀项。它是用于训练的平滑概率代理，不能当作实测链接受概率。（DCore 图、训练与损失附录；代码 `dpace_weight`。）

教学例：三个预测的概率为 $(0.8,0.2,0.8)$，平滑后为 $(0.9,0.6,0.9)$，前缀积为 $(0.9,0.54,0.486)$，权重为 $(1.926,1.026,0.486)$。数值展示“早位置影响后续”的加权方式，没有假定位置的真实接受事件独立。

`OnlineDFlashModel.forward` 在 `no_grad` 中生成这些权重，再乘逐 token CE；梯度经过 CE，不穿过权重计算。无效位置在乘积中按 1 跳过、在后缀和与最终损失中排除；context-only anchor 的权重也为零。该硬标签 D-PACE 分支将加权和除以 batch size，**不是除以权重总和**；因此换成普通加权均值会改变训练尺度。启动脚本虽然仍传 `loss-decay-gamma=7`，选择 `loss-type=dpace` 后不会再叠加静态指数衰减。

目标 embedding 和 LM head 由 `TargetEmbeddingsAndHead.from_pretrained` 冻结，学习的是草稿骨干、混合权重等参数。位置权重只在训练出现，推理没有新增这套计算；目标特征混合与额外投影仍有成本。“低开销”来自所测配置的延迟近似不变，不是结构上没有额外操作。

### 4.3 平滑怎样改变梯度与训练重点

对同一有效候选块，记 $\ell_j=-\log\pi_j$，令 $J=\sum_mP_m$ 为平滑前缀和代理，省略共同 batch 缩放。对前述公式直接微分得到

$$\nabla_\theta(-J)=\sum_j
\frac{(1-a)\pi_j}{a+(1-a)\pi_j}\,w_j\nabla_\theta\ell_j.$$

实际代码对 $w_j$ 停止梯度后，加权 CE 给出 $\sum_jw_j\nabla_\theta\ell_j$。当 $a=0$ 时两者一致；默认 $a=0.5$ 时，精确梯度还包含 $\pi_j/(1+\pi_j)$，代码没有这个因子。因此不能把默认实现说成对 $J$、更不能对真实接受长度的精确梯度优化。$a=1$ 时 $J$ 为常数而代码仍训练加权 CE，也能看出二者区别。（整理者对已核权重与 CE 分支的微分，不是作者额外提供的证明。）

相对 $-J$ 的精确梯度，去掉上述因子会更强地保留低 $\pi_j$ 位置的 CE 信号；这不等于低置信块一定有更大的总梯度，因为它的前缀积和全部 $w_j$ 也可能更小。当前材料能确认的是**每步重算权重、冻结权重、再更新 CE**的训练规则，不能由此补猜作者的设计意图或保证真实 $\tau$ 提升。

它也不同于只按位置衰减的静态权重：固定指数权重仅由偏移 $j$ 决定，当前 $w_j$ 同时取决于该块前缀的可信度与后续延续机会；硬标签分支又按 batch size 归约，块的整体权重大小会保留下来。实际效果仍由消融与吞吐测量支持，不由代理的名字保证。

## 5. 为什么换位置损失仍不能解决所有采样前缀

若同一个已提交 context 后，先采出的 token 可能是 A 或 B，目标对下一 token 的分布也会随之不同。块并行草稿的下一位置只有同一个 $q_j$，它无法同时精确跟随两个不同条件分布；重加权训练可以改善这个固定提议，却没有增加读取实际 A/B 的接口。

论文对此给出条件化的下界。令 $P_j(\cdot\mid Y)$ 为到达位置 $j$ 的随机已接受前缀 $Y$ 后的目标分布，$Y,Y'$ 从这个**已到达条件下的前缀分布**独立取样，则

$$\mathbb E[1-\alpha_j(Y)]\ge\frac12\mathbb E_{Y,Y'}
\operatorname{TV}\big(P_j(\cdot\mid Y),P_j(\cdot\mid Y')\big).$$

理由是三角不等式：两个目标条件分布间的距离，不大于它们各自到同一个 $q_j$ 的距离之和。目标随前缀变化越大，一个不读前缀的固定提议越难全部匹配。这个界约束 prefix-independent 提议；能读取实际前缀的 AR/半 AR 不受相同固定 $q_j$ 限制。草稿贪心且 context 固定时，可达草稿前缀退化为单条路径，此界为零，仍不保证草稿和目标已经匹配。（采样草稿附录，前缀错配界。）

### 5.1 到达概率把局部限制接到整轮推进量

令 $C_j$ 表示前 $j$ 个候选均已接受，$r_j=\Pr(C_j)$，$r_0=1$；在可达的位置定义 $a_j=\Pr(\text{接受位置 }j\mid C_j)$，候选索引为 $j=0,\ldots,K-1$。则

$$r_{j+1}=r_ja_j,\qquad
\tau=1+\sum_{j=0}^{K-1}r_ja_j.$$

上面的条件拒绝下界记为 $b_j$，有 $1-a_j\ge b_j$，因此其无条件对应是

$$\Pr(C_j\text{ 且在 }j\text{ 拒绝})=r_j(1-a_j)\ge r_jb_j.$$

所以局部 $b_j$ 小，不代表整轮推进好：若早期已大量拒绝，$r_j$ 很小，后面的样本还可能只剩更容易的前缀。改变草稿也会改变到达概率和条件前缀分布，不能跨方法只比较 $b_j$ 的大小。零概率到达的位置不定义其条件率，也不贡献这项期望。（按采样草稿附录的 $S_k$ 展开所作的整理者推导。）

作者另用目标熵分层、argmax/非 argmax 前驱分组，报告块并行在非 argmax 前驱后的接受下降比半 AR 更大。这些诊断与固定 $q_j$ 的机制解释一致，但没有把不同方法筛选到的全部前缀变成同一个人群。理论指出能力限制，分层诊断支持该解释，主表再给完整配方的结果；三者合起来仍不能把主表优势全部归因于一个“是否读前驱”的孤立开关。

主表 1 中 DCore 在 24 个单请求设置里最高 TPS 共 **15 个**，包括全部 $1|0$；DSpark 领先全部八个 $1|1$。这里的 24 个是 2 目标×2 预算×3 温度对×2 熵组，不是 24 个任务，也不是统计显著性结论。固定仓库 README 写作 18/24，与 v3 主文及主表不符，本页保留差异并按表计数。

## 6. 熵、并发和预算怎样改变收益

作者用目标在独立贪心轨迹上的原始 $T=1$ 分布测任务熵：先在每条回答内平均，再对每基准最多 500 个 prompts 等权平均；只有 top-64 log probabilities，因此是全词表熵的下界。表 10 按 Qwen3-8B 的任务熵排序，两种目标共用前五项低熵、后五项高熵的分组。这是测得的延续不确定性，不是领域标签，也不是只因实际贪心采样就令分布熵为零。（任务熵附录及表 10。）

较高熵与较短接受长度相关，但还须看 draft–target 匹配。作者提出用草稿熵做自适应预算的代理，当前比较却固定 $B=8/16$，**未实现或验证这项自适应部署策略**。从 8 到 16 的块方法还使用按预算分别训练的 checkpoint，不能全部解释为固定权重下只改运行时窗口。

服务测量使用 H800、SGLang 0.5.14、FlashInfer 0.6.12、PyTorch 2.9.1、CUDA 12.8、BF16 和 CUDA Graph；8 个单卡 replica，每个并发 $C\in\{1,2,4,8,16,32,64\}$，全局在途数为 $8C$。SpecMix 将十项基准共 3,331 个 prompts 固定打乱，生成上限 2,048；采样目标用 seeds 0/1/42 的三次均值，贪心目标单次。$C=1$ 的“单请求”是每 replica 一个，不是整个八卡系统只有一个请求。（测量、服务和并发附录。）

并发图使用以请求时延之和为分母的 token 输出速率 $R=\sum_i n_i/\sum_i\ell_i$，$n_i$ 是每请求输出 token 数，$\ell_i$ 是请求时延；speedup 是相同目标、温度、并发下相对 target-only 的 $R$ 比值。它不同于总 token 除以整段 wall time 的系统聚合吞吐。[服务指标](../implementation/serving-performance-evaluation.md)说明这两种分母为何不能互代。

静态代码也核到这个区别：`specbench/harness/sglang.py::_run_requests` 将前者写入 `tokens_per_second`，另存 `wall_toks_per_s`；优先使用服务端 `e2e_latency`，缺失时用客户端请求时间。warmup/skip 请求在正式计时前完成；$\tau$ 用输出 token 总数除以验证次数汇总，而非逐请求比率的算术均值。服务端时延与客户端计时的完整设备边界没有在本页全链核验。

论文在 8B、$1|0$、$C=64$ 报告：预算 8 的非 AR 方法仍约有 1.43–1.50 倍的该 token 速率收益，预算 16 为 0.98–1.10 倍。较大窗口在低负载多接受一些，不保证高并发仍值得额外验证工作；这些结果不能直接改写成带排队 SLO 的容量曲线。

## 7. 代码核对与性能证据各到哪里

训练入口 `train.sh` 的 DCore 8B/16 路由到 `dcore/5l_bs16_9hs_ce_dpace.sh`，选 DFlare 配置、512 anchors、CE/D-PACE；`scripts/train_dflash.py::build_models` 按 `architectures` 选择 `DFlareDraftModel` 并捕获目标层。服务注册 `specbench/methods.py` 将 DCore 接到 `DFLASH` worker。子模块模型保留逐层混合及专用 context K/V，未另外建立“DCore 专用验证器”。

所核 worker 在 TP=1、无新增词表等支持条件下，对采样草稿保留 logits 并从对应温度分布取 token，把这些 logits 供验证使用；不满足相应分支时有贪心回退。因此不能仅设置 draft temperature 就推定任意并行配置执行了论文 $1|1$。本页读到候选构造和验证输入交接，没有逐行审计设备拒绝采样核、所有 EOS/KV 回退、Graph 内部及多卡组合。

论文的 CUDA-event 阶段中位数仅用于诊断，吞吐另在不加阶段 timer 的运行中测量。例如 8B、$B=16$、$0|0$、每 replica 一请求时，DCore/DFlash 的 proposal total 为 1.78/1.79 ms，完整 device step 为 9.12/9.15 ms；这些值支持所测低延迟，不证明其他硬件或高并发同样几乎无差。（服务阶段表。）

当前证据支持按任务、采样方式和负载共同选择草稿与预算。它覆盖同一 Qwen3 家族两种目标规模，不证明更大模型、量化目标、其他架构或在线调度下的普遍排名；模型权重和训练数据没有下载，全部作者实测仍按其报告归属保留。

## 来源身份

- When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding，arXiv:2610.24993v3，`https://arxiv.org/abs/2610.24993v3`。
- ernie-research/DCore，commit `ae8f2456ec6988c3fe9a5aaf4dccaf5ac6a2d4b3`，`https://github.com/ernie-research/DCore/tree/ae8f2456ec6988c3fe9a5aaf4dccaf5ac6a2d4b3`。
- 父仓库固定 SGLang 子模块，commit `33a229fb704bc4937220ce88c2eea3256ee9443a`，`https://github.com/longyongchao/sglang/tree/33a229fb704bc4937220ce88c2eea3256ee9443a`；原件随父来源保存。
