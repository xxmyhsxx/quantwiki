---
title: ProtoKV：把流式视频远期历史汇成原型状态
type: method
tags:
  - vlm
  - kv-cache
  - streaming
  - compression
sources:
  - raw/papers/2026-10-29/protokv
  - raw/repositories/2026-10-29/protokv
updated: 2026-10-30
---

# ProtoKV：把流式视频远期历史汇成原型状态

ProtoKV 面向**问题尚未到来，视频却持续输入**的场景。近期内容保留原 KV；离开近期窗口的内容不再逐 token 保存，而是汇入固定数量的原型。问题到来时，每个原型生成少量伪 KV，与近期 KV 一起供普通 attention 读取。它用有限状态换取远期证据的持续可用性，不能恢复每次事件的完整细节或发生顺序。

本页依据 ICML 2026 / PMLR 306 正式版 `minh26a`，核读主文及附录 A–E 的算法、配置、延迟协议和代表结果。官方仓库固定 commit `ab568a96b7babe52bbc5a432f5b0609c0fc4fe5e` 只有 README，占位说明为 code release in progress；没有可核对的算法实现。以下算法描述来自论文，代数例子标为整理者解释，没有运行模型。

## 1. 延迟不只让证据变旧，还会让它经历更多更新

设决定答案的证据最后出现在 $t_e$，问题在 $t_q$ 到来，真实证据延迟为 $t_q-t_e$。固定缓存持续接收新帧时，旧证据要反复面对删除、合并和覆盖。因此 ProtoKV 关注的是证据出现后的**更新压力**，而不只是时间距离。（§2.3、图1。）

维护阶段不能使用未来问题来决定保留什么。这个约束与已知问题后的视觉 KV 排序不同；几类方法的查询条件与生命周期见[视频压缩的查询、状态和成本](../research/video-compression-query-state-and-cost.md)。ProtoKV 也不在回答时回放原视频或从外存检索被删 token。

## 2. 近期存实例，远期存中心、质量和残差分布

对每个需要维护的层/head，近期环形缓冲 $B_{near}$ 保存最近 $W$ 个视觉 token 的 KV。远期库最多有 $K_{max}$ 个原型，每个原型保存

$$\Pi_k=(c_k,p_k,n_k,H_k^K,H_k^V,n_k^{res},\mu_k,\Sigma_k,\tau_k).$$

$c_k,p_k$ 是 K/V 中心；$n_k$ 是累计支持质量（mass）；$H_k^K,H_k^V$ 是残差直方图，$n_k^{res}$ 记录残差更新数；$\mu_k,\Sigma_k$ 表示帧内二维位置分布，$\tau_k$ 记录近期支持信息。这里的“原型”是在线关联得到的统计单位，没有独立检测器保证它与真实物体一一对应。（§3.1、附录 A.1。）

残差用 Product Quantization（PQ，乘积量化）划分为 $G$ 个子空间，每个子空间有 $C$ 个码字。直方图大小为 $G\times C$，只累计各码字被选中的次数，**不保存每个历史 token 的码索引**。默认 $G=8,C=16$。码本在最初 $T_{warm}$ 步收集的残差上以 mini-batch k-means 初始化，K/V 分开，各层/head 内跨原型共享，之后固定。它压缩的是远期残差分布，并非把所有 KV 元素统一变成某个位宽。

## 3. 每次溢出都先吸收，再维护原型库

算法1把已经生成的 $(K_i,V_i,s_i)$ 当作输入，没有完整规定新帧各层KV生成时读取近期窗口、远期合成KV还是独立帧上下文。附录 C.3只说沿骨干默认流式管线编码和追加。因此本页解释的是**收到KV后怎样维护记忆**，不能由此断言近期KV没有历史累积依赖，也不能认定接收每一帧都使用了与查询相同的伪token上下文。上游构造条件影响它与DSCache的进一步比较，尚需实现。

新 KV 进入近期窗口；超出 $W$ 时，把最旧 token $(K_e,V_e,s_e)$ 移入远期库。$s_e$ 是归一化的帧内二维坐标。存在空槽时直接以该 token 初始化中心和位置，mass 置1，残差统计清零；库满后选择

$$k^*=\arg\min_k\left[-\cos(K_e,c_k)+\lambda_{sp}d_{Mah}(s_e;\mu_k,\Sigma_k)+\lambda_{idle}\mathbf1(t-\tau_k>T_{idle})\right].$$

第一项把 key 方向相近的 token 放在一起，因为 query 靠 key 匹配；第二项抑制外观相似、空间位置不同的内容反复换槽；第三项惩罚长时间没有更新的原型。三者是关联启发式，空间近不等于同一物体，跨镜头或相似事件仍可能混合。（式1、算法1。）

被选原型按 EMA 更新中心，例如 $c\leftarrow(1-\alpha)c+\alpha K_e$，V 中心用 $\beta$；mass 加1，更新位置均值、协方差和近期元数据。算法1先更新中心，再以 $K_e-c,V_e-p$ 更新残差直方图。中心采用 EMA，mass 采用计数；中心并不是严格按 mass 加权的历史样本均值。

吸收后执行三种维护：空闲原型的 mass 变为 $\lfloor(1-\gamma)n_k\rfloor$；K/V 中心均足够接近的原型合并，累计 mass 和直方图；失活或 mass 归零的槽从近期窗口取 token 重新初始化。默认 $\alpha=\beta=\eta=0.05$、$\lambda_{sp}=0.1$、$\lambda_{idle}=0.01$、$T_{idle}=120$、$\gamma=0.05$，合并阈值为 $(0.20,0.25)$。（算法1–2、表5。）

因此远期状态仍然有遗忘和覆盖：持续获得支持的内容较容易保留，孤立线索可能被后来的更新稀释，空闲后也可能被回收。固定容量本身不保证罕见证据永久存在。吸收要比较固定数量的原型，算法2还遍历原型对；成本不随流长度增长，不等于每步只有很小的计算量。

实现尚缺几项契约。随中心移动、原型合并后，旧残差直方图怎样换到新中心的坐标系，论文未给重编码过程；算法2对合并后的协方差、近期位置等更新也未完整展开。$T_{warm}$ 和平滑常数的精确值指向尚未发布的实现。主文/附录 D 把旋转锚 $\tau_k$ 解释为最后吸收源 token 的原始位置，算法1却赋当前处理时刻 $t$，同时另有被逐出 token 的 $t_e$。本页保留这项位置/时钟差异，不替作者补成可执行版本。

## 4. 查询时从分布生成少量伪 KV

对每个原型、每个子空间，将计数平滑成概率：

$$P_k^K(g,c)=\frac{H_k^K[g,c]+\epsilon}{\sum_{c'}H_k^K[g,c']+C\epsilon}.$$

以 $\sum_g\log P_k^K(g,z_g)$ 为码元组得分，用 beam search 找前 $S$ 个组合，避免穷举 $C^G$。把各子空间码字拼起来得到残差模式 $\bar r_{k,s}^K$，再加中心：

$$\tilde k_{k,s}=c_k+\bar r_{k,s}^K,\qquad \tilde v_{k,s}=p_k+\bar r_{k,s}^V.$$

默认 $S=8$、beam 大小为 $4S=32$。没有残差更新的原型使用零残差；K/V 模式独立解码后按排名配对。因此既近似了子空间之间的联合分布，也近似了 K/V 的配对关系；合成组合未必是历史上真实出现的某个 KV。（附录 A.3、算法3–4。）

同一原型的 $S$ 个伪 token 共用旋转位置锚，近期 token 沿用原位置。这里还有一个未闭合的坐标契约：论文没有明确吸收的 $K_e$、中心和PQ残差处在RoPE前还是RoPE后的空间，也未给不同源位置的key在汇总前如何去旋转、合成后如何施加位置的过程。可以确认作者使用共享位置锚的设计，不能据此补写“对已旋转的混合key再旋转一次”或“必定先去旋转”。这项缺失影响从状态更新到实际attention接口的复建，不影响固定槽/PQ统计的总体作用；上节 $\tau_k$ 的时钟差异是另一项问题。

每个伪 token 的 attention logit 加 $\log n_k$：

$$\ell_{k,s}=q^\top\tilde k_{k,s}/\sqrt d+\log n_k.$$

这个加数使未归一化权重乘 $n_k$，补偿一个原型代表多个 token 的事实。它是**多重性近似**。教学上，只有一个伪 token 且原来的 $n_k$ 个 KV 完全相同时，$e^{q^Tk/\sqrt d+\log n_k}=n_ke^{q^Tk/\sqrt d}$ 才直接等价于重复它们。默认 $S=8$ 且每个模式都加同一 $\log n_k$；若这8个模式恰好相同，总权重是 $8n_ke^{q^Tk/\sqrt d}$，不是原来的 $n_k$。论文没有按模式概率或 $n_k/S$ 分摊质量，不能把式4解释成任意残差分布下的精确 attention 恢复。回收和衰减后的 mass 也不等于历史事件次数。

查询时的**视觉历史接口**长度上界为 $W+K_{max}S$；未填满时可更短，问题文本及后续生成状态另计。默认近期与远期伪 token 配额为 $1:3$，调预算时保持 $S$ 固定并同时缩放 $W,K_{max}$。这个上界约束视频历史的读取长度；物理状态还包括中心、直方图、码本、位置元数据及查询时临时伪 KV，不能只按伪 token 数算显存。

## 5. 证据支持长延迟下更稳健，不支持无损记忆

作者在 LLaVA-OV-7B、Qwen2.5-VL-7B 上比较 SWA 和 InfiniPot-V。表1的 RVS-Ego/RVS-Movie 预算为24k，OVO-Bench/StreamingBench 为4k；例如 LLaVA-OV 的 RVS-Ego accuracy 为58.6%，InfiniPot-V 为57.8%，SWA 为55.7%。RVS 的回答分数为 GPT-3.5-turbo-0125 的0–5评分，不能与 accuracy 混用。

延迟扫描使用 $t_q=t_0+\Delta$，$t_0$ 是数据集原查询时刻，**不是已标注的最后证据时刻**。作者只保留答案不随延后而改变的回溯任务，并取对所有延迟均满足 $t_0+\Delta\le L_{video}$ 的共同题集。RVS 取过去事件/顺序类，OVO 取 backward-tracing；StreamingBench 的实时问题只进主表，不进延迟扫描。最大延迟下作者报告 RVS-Movie 相对 token-retention 最多提高12.5个百分点，相对 SWA 最多20.4个百分点。（§4.1–4.3、图3、附录 C.1。）

两骨干原始输入压力也不同：LLaVA-OV 为0.5 fps、每帧196视觉 token，最长前缀约352,800 token；Qwen2.5-VL 采用压缩前49,920 token 上限。不能把两者的曲线都解释成无限原始前缀上的同一种压缩率。（附录 C.2。）

容量与成本分开看。表4在 LLaVA-OV-7B / RVS-Ego、峰值显存23.0 GB的条件下，ProtoKV/ReKV 的 TTFT 为1.06/1.43秒、完成延迟为2.90/3.92秒，accuracy 为58.0/58.8%。这不是主表的同一结果。另在 RTX 5090、Qwen2.5-VL-7B / RVS-Ego 上，作者测得每帧在线更新33.8 ms，占处理时间约30.8%；它发生于接收阶段，能否被帧间空隙吸收，取决于输入速率及调度，不能从查询 TTFT 中消失就视为没有成本。（§4.7、附录 C.3。）

失败例解释了摘要状态的限制：相似动作的多次出现可能落进同一原型，mass 增长却不保留事件边界；同槽事件的先后也无法仅靠一个近期位置锚恢复。表10在 Qwen2-VL-7B / MLVU、6k预算下 Action Count 为36.9%，附录 E 展示5次 carving pumpkin 被答成1次的例子。这些材料支持局部状态或不同事件线索的保留价值，同时保留计数、顺序和完整实现未核的边界。

## 来源身份

- ProtoKV: Streaming Video Understanding under Delayed Query with Summary-State Memory，ICML 2026 / PMLR 306，`minh26a`，20页，`https://proceedings.mlr.press/v306/minh26a.html`。
- kaist-ina/ProtoKV，commit `ab568a96b7babe52bbc5a432f5b0609c0fc4fe5e`，`https://github.com/kaist-ina/ProtoKV/tree/ab568a96b7babe52bbc5a432f5b0609c0fc4fe5e`；只核README及单文件树，无算法实现。
