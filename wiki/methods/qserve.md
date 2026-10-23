---
title: QServe：W4A8KV4 量化与系统协同
type: method
tags:
  - llm
  - weight-quantization
  - activation-quantization
  - kv-cache
  - serving
sources:
  - raw/papers/2026-09-21/qserve
  - raw/repositories/2026-09-21/omniserve
updated: 2026-10-23
---

# QServe：W4A8KV4 量化与系统协同

QServe 面向多请求批量服务，采用 4 bit 权重、8 bit 激活和 4 bit KV cache。权重在内核中从 INT4 恢复成 INT8，与 INT8 激活相乘；KV 则在读取时恢复为浮点，供注意力计算。它同时减少权重与缓存流量，并利用 INT8 张量核心的计算吞吐。

这套选择针对论文所测系统的瓶颈：批量增加后，权重复用提高，单纯减少权重读取已不够；按组 W4A4 又需要频繁恢复整数部分和的尺度，可能被 CUDA 核心上的转换运算拖慢。QServe 因此把量化网格与反量化步骤一起设计，控制运行时开销。

本页依据 QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving（arXiv:2405.04532，下称论文，全文含 artifact 附录研读），并定向核对官方实现固定快照 02b2925a 的 W4A8 线性层与内核目录。论文中的所有速度与精度数字均为作者在特定硬件与版本下的测量，本轮没有运行任何实验。

**实现层深入入口：** [QServe/QoQ 的实现核对](../implementation/qserve-implementation.md) 连接 converter、打包布局、SGLang 加载与 W4A8 内核，并核对两种零点符号及输入求和近似。SGLang 的 QoQ 线性层支持不能直接当作完整 W4A8KV4 系统支持。

## 1. 研究对象与精度选择问题

论文 §1 把既有整数量化分为三类：W8A8、W4A16、W4A4。前两类被视为几乎无损，W4A4 精度损失明显，但预期能通过 4 bit 张量核心获得更高吞吐。作者指出这一预期在当时的 GPU 上没有兑现：当时最好的 W4A4 服务系统 Atom 在 A100 上跑 Llama-2-7B 时，性能反而比 TensorRT-LLM 的 W4A16／W8A8 低 20%–25%。

作者将差距归因于量化粒度与运行时反量化开销（§1）：所比较的 4 bit 方法在反量化权重或部分和时的开销达 20%–90%。W4A16 在 FP16 张量核心上计算，权重是 INT4，因此需要内核内反量化；作者当时比较的 W4A4 方案为保住精度，对权重与激活都按组量化，而 INT4 张量核心产生 INT32 部分和，按组缩放要求在主循环内把部分和转成浮点，这些运算落在 CUDA 核心上。在 A100 上，一次 CUDA 核心运算的代价约等于 50 次 INT4 张量核心运算，因此降低位宽不一定加速。

这就是本方法要解决的问题：在批量服务场景下，同时保住 4 bit 权重的存储收益与 8 bit 张量核心的计算吞吐，并把反量化开销压到主循环之外或压到可接受的量级。

## 2. Roofline：为什么是 W4A8KV4

论文 §3.1 给出判断依据。对 $m\times n\times k$ 的 GEMM，当 $n,k$ 远大于 $m$ 时计算强度约为 $m$（$m$ 为序列数），这正是解码阶段的形态。A100 的峰值算力为 FP16/INT8/INT4 分别 312/624/1248 TOPS，显存带宽 2 TB/s，于是：

- W4A16 在 $m<78$ 时理论吞吐更高（内存受限，权重流量主导）；
- W8A8 在 $m>78$ 时更好（计算受限，INT8 张量核心更快）；
- W4A8 若能全部在 INT8 张量核心上计算，就在两端都接近最优。

注意力侧的计算强度约为 1 MAC/element，与批量无关，访存由 KV cache 主导，因此 KV4 相对 KV8 提供约 2 倍峰值。论文指出 batch=64 时注意力已占总运行时间的 50% 以上，KV 位宽因此直接影响端到端收益。

**为什么不选 W4A4。** 4 bit 张量核心的峰值是 8 bit 的两倍，理论交叉点在 $m>78$，但论文 §3.2 说明该收益无法在 Ampere 与 Hopper 上实现。按组量化的 W4A4 必须在主循环内做 INT32 到 FP32 的部分和转换：一方面 CUDA 核心峰值仅为 INT4 张量核心的 2%，使主循环被慢速运算支配；另一方面同时保存 FP32 与 INT32 两组部分和寄存器，而输出驻留式数据流下大 GEMM 本就受寄存器限制，寄存器压力压低同时驻留的 warp 数，进一步削弱隐藏延迟的能力。

**与后续同类工作的对照。** 上述判断针对按组 W4A4 的主循环部分和缩放。改变表示与量化粒度会改变这个前提：例如 [FlatQuant](flatquant.md) v4 的主配置采用权重 per-channel、激活 per-token INT4，在线变换另有融合开销，不能直接套用沿归约维分组的代价。对照时要分别核对粒度、主循环缩放和在线变换成本，不把「W4A4 不划算」当作与实现无关的结论。

## 3. 渐进式分组量化

为了让 W4A8 的整数乘加使用 INT8 张量核心，需要让 4 bit 权重的反量化结果落在 INT8 范围内，而不是先反量化成浮点。论文 §4.1 用两级量化实现这一点。

设权重 $W\in\mathbb R^{k\times n}$。第一级为逐输出通道对称 INT8：

$$ \widehat{\mathbf W}={\mathbf Q_{\mathbf W}}^{(0)}_{\mathrm{s8}}\cdot \mathbf s^{(0)}_{\mathrm{fp16}},$$

其中 $ {\mathbf Q_{\mathbf W}}^{(0)}_{\mathrm{s8}}$ 是中间 8 bit 张量，$\mathbf s^{(0)}_{\mathrm{fp16}}$ 是逐通道 fp16 尺度。第二级对这个中间张量做按组非对称 INT4：

$$ \widehat{\mathbf Q}^{(0)}_{\mathrm{s8}}=\left({\mathbf Q_{\mathbf W}}_{\mathrm{u4}}-\mathbf z_{\mathrm{u4}}\right)\cdot \mathbf s^{(1)}_{\mathrm{u8}}\approx {\mathbf Q_{\mathbf W}}^{(0)}_{\mathrm{s8}},$$

$\mathbf z_{\mathrm{u4}}$ 与 $\mathbf s^{(1)}_{\mathrm{u8}}$ 分别是按组的无符号 4 bit 零点与无符号 8 bit 尺度。计算时先把 $ {\mathbf Q_{\mathbf W}}_{\mathrm{u4}}$ 还原为可用 INT8 表示的近似张量，再按 W8A8 的方式做矩阵乘。上式特意区分第二级量化前后的整数：论文复用同一符号写等式，不能据此认为 INT8 到 INT4 没有舍入误差。

**保护范围 [-119, 119] 的由来。** 朴素地做这两级量化不保证中间值仍落在 $[-128,127]$。论文给了一个反例：某组 8 bit 权重位于 $[-113,120]$，那么 4 bit 非对称量化的整数尺度为 $\operatorname{round}((120-(-113))/(15-0))=16$、零点为 7，值 120 编码为 15，反量化得 $(15-7)\times16=128$，越界。作者指出打开算术指令的饱和选项会严重损害吞吐（最多降 67%），于是改为从数学上留出余量。由

$$ \widehat q_{\mathrm{s8}}=\left\lfloor \frac{q_{\mathrm{s8}}}{s_{\mathrm{u8}}}\right\rceil\cdot s_{\mathrm{u8}}\le q_{\mathrm{s8}}+\frac{1}{2}s_{\mathrm{u8}}$$

论文采用的保护范围是 $[-119,119]$，但 v3 §4.1 的中间算术有不一致：它先给出 $s_{\mathrm{u8}}\le17$，再写 $127-\tfrac12s_{\mathrm{u8}}\to119.5$；直接代入 17 实为 118.5，不能照抄为有效推导。

**整理者补充的条件推导：** 若组内整数均已限制在 $[-119,119]$，且整数尺度按该节示例对范围除以 15 后取最近整数，则非退化组有 $s\le\operatorname{round}(238/15)=16$。在整数零点、最近舍入且未发生码值截断的步骤中，误差至多 $s/2\le8$，所以还原值位于 $[-127,127]$。这说明该范围在这些条件下可自洽，但不修复原文的 119.5 算术，也不替代对尺度选取、截断和退化组处理的代码核验。

固定代码 `w4a8_linear.py:from_linear` 接收外部尺度和零点，不能独立证明上游量化器强制了保护范围。第 176 行检查 $[-119,119]$ 的断言已被注释，实际执行的是 $[-128,127]$ 范围检查；“119 magic number”的注释与运行约束必须分开。该入口后续是打包流程，不能把这段检查当作完整校准算法。

**与既有两级量化的区别。** QLoRA 的 Double Quantization 与 VSQuant 也引入两级尺度，但它们的第二级是对分组浮点尺度再量化，目的是减小元数据体积：先按目标位宽分组量化，再压缩尺度。QServe 的两级顺序相反，第二级量化的是中间位宽张量，目的是让反量化输出落在 INT8 可计算范围。DGQ 也限制尺度以满足 INT8 计算，但它把反量化内核与 GEMM 内核分开，导致端到端比 cuBLAS 的 W8A8 还慢；QServe 靠保护范围把反量化融合进 GEMM 内核并做寄存器级并行，作者报告其按组 W4A8 GEMM 相对 cuBLAS W8A8 有 1.5 倍加速。

## 4. SmoothAttention：缓解 KV4 的精度损失

论文 §4.2 的观察是：Value 矩阵没有显著的离群模式，而 Key 矩阵的每个 head 中存在固定的离群通道，幅值约为其余值的 10 倍。KV8 尚能容忍，KV4 的量化级数不足。做法沿用 [SmoothQuant](smoothquant.md) 的通道缩放，把难度从 Key 转移出去：

$$ \mathbf Z=(\mathbf Q\mathbf\Lambda)\cdot(\mathbf K\mathbf\Lambda^{-1})^{\mathsf T},\qquad \mathbf\Lambda=\mathrm{diag}(\lambda).$$

由于查询不量化，无需像 SmoothQuant 那样在激活与权重之间搜索迁移强度，作者直接取

$$ \lambda_i=\max(|\mathbf K_i|)^{\alpha},$$

实践中作者取 $\alpha=0.5$。**位置编码带来的额外约束：** 按行 token、$Q=XW_Q$ 的约定，将前置权重改为 $W_Q\Lambda$ 与 $W_K\Lambda^{-1}$ 可省去额外缩放调用。但 RoPE 在同一 head 内把通道 $i$ 与 $i+D/2$ 配对旋转，因此需满足 $\lambda_i=\lambda_{i+D/2}$，取两个通道最大幅值中的较大者再做 $\alpha$ 次幂。这个条件与 [平移与位置编码的融合边界](../theory/diagonal-scaling-equivalent-transform.md#7.%20%E5%B9%B3%E7%A7%BB%E4%B8%8E%E6%B3%A8%E6%84%8F%E5%8A%9B%E4%BD%8D%E7%BD%AE%E7%BC%96%E7%A0%81%E7%9A%84%E8%9E%8D%E5%90%88%E8%BE%B9%E7%95%8C) 中推导的「缩放需与相对旋转交换」一致。

这一观察与 [KIVI](kivi.md) 的独立结论一致（键有固定通道离群值、值没有），但两者在粒度与布局上给出不同方案：KIVI 对键用逐通道量化并保留全精度残差窗口，QServe 用逐 head 动态量化并把尺度与零点存进分页；[SAW-INT4](saw-int4.md) 则强调混合精度残差和跨 token 分组会增加其目标分页系统的管理与并行成本；这不是对所有分页实现的不可兼容证明。共同结构见 [KV cache 量化的对象与粒度](../theory/kv-cache-quantization-objects-and-granularity.md)。

## 5. 逐层的表示与范围调整

论文 §4.3 针对不同线性层使用不同处理，其中旋转、平滑与同步重排在配对变换下保持浮点等价；裁剪和量化本身会引入误差：

**块输入模块旋转。** 对 QKV 投影、FFN 第一层这类消费块输入的模块，用缩放后的 Hadamard 矩阵旋转激活，权重侧反向旋转。旋转阵是酉矩阵，可吸收进上一块的输出权重，不增加运行时算子。这一思路与 [QuaRot](quarot.md) 相同。

**块输出模块平滑。** 对输出投影与 FFN 第二层，用逐通道因子除激活、乘权重。作者报告了一处与 SmoothQuant 不同的经验：如果对这些模块直接套用与输入模块相同的迁移强度，Llama-2-7B 的 WikiText-2 困惑度会恶化 0.05；实践中迁移强度应接近 0，即平滑因子主要由权重而非激活决定。同一套缩放公式在不同计算图位置给出不同的最优参数，这一点不能从公式本身推出。

**激活感知的通道重排。** 用 $\max(|X|)$ 衡量各输入通道的重要性，把显著程度相近的通道排进同一个量化组，避免离群通道把自己的范围强加给同组其他通道。QServe 只改变分组构成；[Atom](atom.md) 的最终配方另将少量离群通道保留为 INT8，其消融曾先用 FP16 保护。

**权重裁剪。** 对绝大多数线性层最小化层输出误差，对 `q_proj` 与 `k_proj` 改用块输出均方误差：

$$ \arg\min_{\alpha}\left\|\mathrm{Block}(\mathbf X;\mathbf W)-\mathrm{Block}\left(\mathbf X;Q(\mathbf W;\alpha)\right)\right\| .$$

目标函数按层选择，而不是全局统一，这一点与其后 [FlatQuant](flatquant.md) 用统一的块级目标形成对照。

## 6. 系统侧：W4A8 GEMM 与 KV4 注意力

论文 §5 的执行映射是：所有 GEMM 取 W4A8 输入、在 INT8 张量核心上计算、输出 FP16；注意力在 CUDA 核心上以 FP16 计算；整个块输入输出均为 FP16。激活量化被融合进前置 LayerNorm 或激活内核，输出投影前另插入一个量化节点。

**KV cache 管理。** QServe 沿用 vLLM 与 TensorRT-LLM 的分页 KV 布局，但量化粒度不同：那两者对 KV 使用逐张量静态量化，QServe 因位宽更低而要求逐 head 动态量化，于是把每个 head 的 fp16 尺度与零点紧跟在分页中量化后的 KV 特征之后存放，支持运行时更新，并支持 in-flight batching。这解释了 KV4 意味着多少额外元数据这一实现问题：元数据随页存放，而不是集中在一处。

**主循环里的指针算术。** 张量核心的 GEMM 内建函数要求每个线程按跨步方式取数，朴素实现在每 4 个通道就要做一次地址计算，而地址计算在 CUDA 核心上执行，A100 上其吞吐比 INT8 张量核心低 32 倍；跨步访问也无法用 128 bit 打包加载打满带宽。数据与计算类型相同时，`ldmatrix` 可以自动完成分发；但 W4A8 下存储是 4 bit、计算是 8 bit，`ldmatrix` 保证的是每个线程拿到相同的字节数而不是相同的元素数，造成错配，因此无法使用。

作者的解法是**计算感知的权重重排**：把整个 GEMM 划成若干 $32\times32$ tile，按计算时实际使用顺序存储权重，即某线程需要的 32 个通道被拼成一个 128 bit 字，下一个线程的 32 个通道紧随其后。权重静态，重排无运行时开销，效果是地址计算降到与 `ldmatrix` 相当，同时保证每线程 128 bit 的高带宽事务。零点与尺度采用同样重排。

**先拆码，再按粒度恢复。** 每 32 个权重按 $w_0,w_{16},w_1,w_{17},\dots$ 重排，使 UINT4 到 UINT8 的拆包能用三条寄存器逻辑操作完成。零点和尺度怎样应用，则分为以下两条路径。

**逐通道权重：把零点校正移到输出端。** 令输入为 $x_{mk}$，量化激活为 $\widehat x_{mk}=s_{x,m}q_{x,mk}$，权重为 $\widehat w_{kn}=s_{w,n}(u_{kn}-z_n)$。$m$ 是 token 行，$k$ 是输入通道，$n$ 是输出通道；$u$ 是 UINT4 码，$q_x$ 是 INT8 码。按这两种量化值严格计算，应有

$$Y^{\rm quant}_{mn}=s_{x,m}s_{w,n}\sum_k q_{x,mk}u_{kn}
-s_{w,n}z_n\sum_k\widehat x_{mk}.$$

零点 $z_n$ 对全部输入通道相同，所以可以先完成整数点积，再在输出阶段（epilogue）减去输入和乘以缩放零点。论文 §5.2 实际用原始浮点输入和 $t_{x,m}=\sum_k x_{mk}$ 代替量化输入和；忽略浮点舍入，这个近似引入的差为

$$Y^{\rm code}_{mn}-Y^{\rm quant}_{mn}
=s_{w,n}z_n\sum_k(\widehat x_{mk}-x_{mk}).$$

上述是论文矩阵式的逐元素展开。输入和可以复用前置浮点张量，在相邻的访存受限内核中顺带计算；作者据其执行图报告这部分附加延迟可忽略。近似误差仍取决于输入量化误差的和与缩放零点，不能写成严格恒等。

**分组权重：在主循环中先乘整数尺度，再减缩放零点。** 不同输入组有不同的零点，无法用一个全输入和在 epilogue 统一校正。每个权重需先恢复为 $v=(u-z)s=us-zs$，再进入 INT8 矩阵乘。这里的 $s$ 是第3节的第二级整数尺度，逐输出通道的浮点尺度仍留到输出端。

作者采用 $us-zs$ 的顺序，是为了并行处理一个寄存器中的多个字节。GPU 的 `vadd4` 能用一条 INT32 ALU 指令完成四次字节加法；没有对应的四路 INT8 乘法指令，乘法需利用高位补零的打包运算。因此要先保证每个无符号乘积 $us\le255$，不向邻字节进位，再减去预先算好的 $zs$，得到范围内的有符号 INT8。例如 $15\times16=240$ 可以作为 UINT8 中间值，但必须校正后才能按 SINT8 解释。

如果先减零点，会先产生负数，不能直接沿用上述无符号打包乘法，需逐个处理。两级量化的范围约束因而直接决定哪些寄存器运算可用；将所有中间量统称为 INT8，会掩盖这个条件。

其余为常规优化：多级软件流水与异步拷贝、共享内存 swizzle 消除 bank conflict、重排线程块划分以复用权重、在输入 token 数较少时沿 $K$ 维切分并用共享内存做 warp 间归约。

**KV4 注意力。** 缓存位宽降低后，反量化也可能成为瓶颈。以 TensorRT-LLM 的 KV8 内核为基线，把静态逐张量访问替换成动态逐 head 的 4 bit 访问，作者测得 L40S 快 1.7 倍，A100 却慢 1.1–1.2 倍。论文用 A100 的 FP32 CUDA 核心 roofline 拐点（9.8 Ops/Byte）解释后者：每个 INT4 值需要掩码、移位、整型转浮点、乘尺度和减偏移，共 5 次 ALU 操作，足以使融合内核转为计算受限。

针对这项开销，作者将 FP32 运算改为 FP16，用位技巧将单元素反量化减至 2 次操作，并简化控制流、地址计算和预取。最终 A100 内核相对 KV8 基线快 1.5 倍。另一个逐步优化对照以 0.48 ms 为起点：位技巧后 0.44 ms，控制流优化后 0.39 ms；QK 与 SV 转 FP16 各减少 0.03 ms，按增量计算为 0.33 ms；异步预取后为 0.28 ms。后一组约 1.7 倍的改善相对于其 0.48 ms 起点，属于注意力内核，不能当作整模型吞吐。

这段分析回答了 [执行路径页](../implementation/quantized-matmul-scaling-execution.md) 提出的问题：KV 位宽减半为什么不等于延迟减半。这里的带宽收益不足以抵消反量化算术开销，需要同时看 CUDA 核心的 roofline 拐点。

## 7. 精度与性能证据

**设置（论文 §6.1）。** 精度评估覆盖 Llama-1／2／3、Mistral-7B、Mixtral-8x7B、Yi-34B；激活为逐 token 对称 INT8，KV cache 为逐 head 非对称 INT4；W4A8KV4 g128 指权重使用渐进式分组量化、组大小 128，不带 g128 则表示逐通道。基线为 SmoothQuant、GPTQ-R、AWQ，以及 Atom（W4A4）与 QuaRot（W4A4）。两篇 4 bit 基线因不支持渐进式分组量化，用的是普通按组量化。

**精度。** WikiText-2 困惑度相对 W8A8 的 SmoothQuant 与 W4A16 的 AWQ 最多升高 0.16；一致优于 Atom；相对 QuaRot 的 W4A4 最多低 0.49。表3的 g128 五任务均分，7B／13B／70B 分别为 68.98→67.95、71.72→70.83、76.57→76.40，即下降 1.03、0.89、0.17 **个百分点**。§6.2 文字所写70B下降0.40%与该表不符，保留差异；7B的WinoGrande相对QuaRot高4.82个百分点。LongBench 长上下文结果相对 BF16 基线退化很小。

**消融（L40S，64 请求，1024 输入与 512 输出；论文在效率评估一节的算法消融图）。** 从 RTN W8A8 出发：权重降到 4 bit 使困惑度明显恶化，但速度提高到 1.12 倍、省 3.5 GB；块输入旋转改善 0.18；用块输出 MSE 做裁剪再改善 0.16，此时 W4A8 的困惑度已与 W4A16 相当；KV 量化到 4 bit 又恶化 0.14，但同时带来 1.47 倍加速并把显存减半；SmoothAttention 改善 0.05 且无系统开销；渐进式分组量化再改善 0.04，反量化开销增加可忽略；通道重排改善 0.03。这组逐步叠加的消融显示各组件在当时已启用配置上的边际变化，不能排除组件交互或视为独立可加贡献；KV4 在这条路径上以精度支出换取速度。

**吞吐。** 论文在 A100-80G 与 L40S-48G 上以相同显存预算测最大可达吞吐，输入 1024、输出 512。相对 TensorRT-LLM v0.9.0 的最佳精度配置：A100 上 Llama-1-30B 约 2 倍、Llama-2 系列 1.2 到 1.4 倍、Mistral 与 Yi 1.2 倍、Qwen1.5 2.4 倍；L40S 上为 1.47 到 3.47 倍。同批次拆分显示 Llama-2-7B 的 1.88 倍等于 1.45 倍（同批加速）乘 1.3 倍（批量增大）。作者还指出，L40S 上运行七个模型中的五个可达到高于 A100 上 TensorRT-LLM 的吞吐。

**必须保留的条件：** A100 实验使用逐通道权重、L40S 使用按组权重，作者明确原因是 L40S 的 CUDA 核心更强、能承担反量化开销。也就是说同一论文在两块 GPU 上用的是不同量化配置，跨 GPU 直接比较吞吐会把配置差异混入。此外 Atom 只支持 Llama-2-7B、QuaRot 不支持 GQA，对应模型被跳过；QuaRot 没有分页注意力支持。

## 8. 与其他页面的关系

与 [SmoothQuant](smoothquant.md) 共享通道缩放思想：SmoothAttention 是它的注意力变体，块输出平滑则给出「迁移强度应接近 0」的反例，说明同一公式在不同图位置的最优参数不同。与 [QuaRot](quarot.md) 共享旋转抑制离群值的做法，但 QServe 把旋转与平滑作为精度组合的一部分、并把讨论重点放在主循环开销上。与 [FlatQuant](flatquant.md) 的关系最需要区分：两者都研究低比特权重与 KV cache，但 FlatQuant 的主配置是 W4A4KV4，QServe 是 W4A8KV4；FlatQuant 主张用结构化在线变换加融合内核控制 W4A4 的开销，QServe 则论证当时的 W4A4 主循环反量化不可行、转向 W4A8。这类分歧应通过同一硬件、同一批次与同一测量口径的对照实验判断，而不是引用各自论文的排名。

部署侧的格式与后端映射见 [部署框架与后端支持](../implementation/quantized-llm-deployment-backends.md)，W4A16 批量内核的对照见 [Marlin](../implementation/marlin-batched-w4a16-gemm.md)，存储格式与位宽口径见 [GGUF 块量化存储格式](../implementation/gguf-block-quantization-formats.md)。

## 9. 局限与未验证

本方法页的代码核对限于 W4A8 线性层；converter、SGLang QoQ 解码/PTX 与分派见[实现页](../implementation/qserve-implementation.md)。OmniServe 自身全部 CUDA 内核、KV4 与系统调度尚未完整审查。Artifact 的复现要求为 A100 或 L40S、Docker、约512 GB磁盘。

## 来源身份

| 来源 | 版本或快照 |
| --- | --- |
| QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving（`https://arxiv.org/abs/2405.04532v3`） | `arXiv:2405.04532v3` |
| mit-han-lab/omniserve（`https://github.com/mit-han-lab/omniserve/tree/02b2925aa6fa3b92b06316a1524b7f38922cd9c8`） | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` |
