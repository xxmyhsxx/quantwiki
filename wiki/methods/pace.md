---
title: PACE：用周期写回与通道分组量化递归状态
type: method
tags:
  - state-quantization
  - linear-attention
  - mixed-precision
  - memory
sources:
  - raw/papers/2026-10-20/dynamic-scaling-fails
  - raw/papers/2026-10-26/pace
paper_version: arXiv:2610.29545v1
updated: 2026-10-26
---

# PACE：用周期写回与通道分组量化递归状态

PACE（Periodic And Channel-aligned state Encoding）量化 gated-delta 线性 Attention 的递归状态。每个并发序列、每层、每个 head 都要保存一份固定大小的状态；降低精度可减少这部分容量，却会让每次写回的舍入误差被后续递推继续使用。

PACE 用小型 decode buffer 暂存近期 token 的更新信息，每隔若干 token 才把完整状态更新并重新量化；再在状态的每列内分组，对误差保留时间较长的 heads 使用更高精度。它不训练模型权重，但混合精度 head 排序仍使用输入窗口。状态、尺度和 buffer 必须共同计费。

本页依据 v1 正文、代表主表及相关附录。没有取得并核对匹配作者实现，没有执行模型或 Triton kernel；关于周期调度的伪代码是对论文数学过程的说明，不是已核代码。

## 1. 状态保存的是怎样的历史

单 head 的状态 $S_t\in\mathbb R^{d_k\times d_v}$ 用矩阵汇总过去，不像普通 [Attention KV cache](../theory/kv-cache-quantization-objects-and-granularity.md)逐 token 保存历史行。gated delta rule 为

$$
S_t=a_t(I-\beta_t k_tk_t^\top)S_{t-1}
      +\beta_tk_tv_t^\top,\qquad
o_t=S_t^\top q_t.
$$

$a_t\in(0,1)$ 是遗忘衰减，$\beta_t$ 是写入强度；$k_t,q_t$ 为 key 维向量，$v_t,o_t$ 为 value 维向量。先衰减旧状态、沿当前 key 修正旧内容，再写入新 value，最后读取当前输出。等价写成

$$
S_t=a_tS_{t-1}+k_tu_t^\top,\qquad
u_t=\beta_t(v_t-a_tS_{t-1}^\top k_t).
$$

$u_t$ 是 delta value，包含当前 value 与旧状态沿 key 返回值之间的差，不能直接把它当原始 $v_t$。（Background，式 GDR、delta。）

因此状态量化与 KV 量化有不同的时间问题：递归状态每次更新后又被下一步读取，旧舍入误差会继续传播。固定容量不代表误差不会随时间变化。混合模型也仍可能有 full-attention 层的 KV cache；压缩递归状态并未压缩整个模型的所有请求状态。

[尺度—状态反馈诊断](recurrent-state-scale-feedback.md)进一步区分每步写回误差与动态网格反馈：用浮点参考提供尺度可控制所测 GDN 的范数爆涨，但仍留下较大预测损伤。它要求同时报告尺度来源、粒度与量化暴露长度；其逐步量化实验未采用 PACE 的周期 buffer，不能直接视作 PACE 的质量结论。（When Dynamic Scaling Fails v1 §2、§4–7。）

## 2. 怎样减少写回次数而继续生成每个 token

设一个周期开始时保存的量化状态解码为 $S_0$。周期内的衰减积为 $\alpha_i=\prod_{j=1}^ia_j$，则经过 $C$ 个 token，

$$
S_C=\alpha_CS_0+
\sum_{i=1}^{C}\frac{\alpha_C}{\alpha_i}k_iu_i^\top.
$$

这不是把各步彼此独立地相加：$u_i$ 本身依赖之前的状态。chunk kernel 用三角求解得到这些相互依赖的 delta values，并从起点状态和 chunk 输入计算输出，只需要显式写出起点与末尾状态，不必存下所有中间 $S_i$。（Chunk-wise Kernels。）

Prefill 已经按 chunk 执行，论文固定每 256 token 写回一次。普通 decode 每次调用只带一个 token，于是完整状态每 token 写回；PACE 的 decode buffer 保留周期内的 keys、values、衰减等更新信息，让当前输出能从“周期起点状态＋近期输入”计算，只有 flush 时才提交新的完整状态。

~~~text
保存周期起点的低比特状态 S_base，buffer 置空
每个新 token：
    将该步递推所需的近期输入加入 buffer
    从 S_base 和 buffer 计算当前因果输出
    若 buffer 达到 decode period：
        计算周期末状态 S_end
        按指定分组将 S_end 量化为新的 S_base
        清空已提交的 buffer
~~~

buffer 只覆盖近期尚未提交的更新，不是完整历史 KV；未满周期时，旧的量化起点不变，也没有停止产生当前 token 的输出。论文用 $P$ 表示 prefill period，用 $dP$ 表示 decode period；这里 $dP$ 是一个独立的周期记号，不应读成某个 $d$ 乘 $P$。默认 decode period 是 8，不能与 prefill 的 256 混用。

论文未提供本轮可核对的完整 buffer 物理字段和 kernel 实现，尤其写入强度及量化元数据怎样保存、末尾不足周期怎样封装，不能由这份调度示意补猜；这不影响上述“从起点与近期递推求输出、周期末提交”的数学主线。

### 2.1 两个 token 怎样在不保存中间状态时相接

数学递推需要第一步的结果，但第二步未必需要整张 $S_1$。将
$S_1=a_1S_0+k_1u_1^\top$ 代入第二步所需的投影，得到

$$
S_1^\top k_2=a_1S_0^\top k_2+u_1(k_1^\top k_2),
$$
$$
u_2=\beta_2\left[v_2-a_2a_1S_0^\top k_2
-a_2u_1(k_1^\top k_2)\right].
$$

右边只需要起点状态的投影、第一步的 delta value 和两个 key 的内积。随后当前输出也能直接展开：

$$
o_2=a_2a_1S_0^\top q_2
+a_2u_1(k_1^\top q_2)+u_2(k_2^\top q_2).
$$

一般周期中的依赖同样满足

$$
u_i+\beta_i\sum_{j<i}\frac{\alpha_i}{\alpha_j}
(k_j^\top k_i)u_j
=\beta_i(v_i-\alpha_iS_0^\top k_i).
$$

它对 $u_1,\ldots,u_C$ 是下三角关系：当前项只依赖更早的项，这正是前述三角求解的来源。decode时未来token尚未知，只能随当前前缀增长计算；并没有预先拿到未来输入。$u_j$ 是可由近期输入生成的中间量，这里不指定作者实际buffer是否保存它。

取一个周期为2的教学例，$S_0$ 视为已解码的起点，先不加入buffer误差和本轮flush舍入：

$$
S_0=I_2,\quad a_1=a_2=\beta_1=\beta_2=0.5,\quad
k_1=k_2=(1,0)^\top,
$$
$$
v_1=(3,1)^\top,\quad v_2=(1,3)^\top,\quad q_2=(1,1)^\top.
$$

第一步 $u_1=0.5[(3,1)-0.5(1,0)]^\top=(1.25,0.5)^\top$。第二步所需投影直接为
$0.5(1,0)^\top+u_1=(1.75,0.5)^\top$，所以
$u_2=0.5[(1,3)-0.5(1.75,0.5)]^\top=(0.0625,1.375)^\top$。
不写出 $S_1$，也能得到

$$
o_2=0.25(1,1)^\top+0.5u_1+u_2
=(0.9375,1.875)^\top.
$$

周期末要提交时才形成完整
$S_2=\left[\begin{smallmatrix}0.9375&1.625\\0&0.25\end{smallmatrix}\right]$，
再交给状态量化器。上述结果与显式逐步递推相同。不保存完整中间矩阵，并不消除因果依赖、起点状态读取或小型临时计算；它改变的是怎样组织这些依赖以及何时写回全状态。公式与数字均为按论文Background递推展开的教学计算，没有核作者kernel的具体寄存器、缓存或调度。

## 3. 周期怎样影响误差传播

若参考与量化状态使用相同的递推输入，尚未注入下一次舍入时，状态误差满足

$$
\delta S_t=A_t\delta S_{t-1},\qquad
A_t=a_t(I-\beta_tk_tk_t^\top).
$$

单位范数 key 且 $\beta_t\in[0,2]$ 时，$\|I-\beta_tk_tk_t^\top\|_2\le1$，所以逐步的误差范数最多乘 $a_t$。这是按该递推展开的条件说明；若量化改变上游隐藏输入，则还存在输入误差项，不能只用这个齐次递推描述全网络。

在固定衰减 $a_h<1$、每次量化注入能量 $e_h$、各次误差零均值且交叉项可忽略的模型下，周期为 $dP$ 时的累积能量为几何级数：

$$
E_h\lesssim e_h\sum_{r=0}^{\infty}a_h^{2dP r}
=\frac{e_h}{1-a_h^{2dP}}.
$$

例如同样 $e_h$、$a_h=0.99$，每 token 注入的系数约为 50.25，每 8 token 注入时约为 6.73。它解释了减少注入次数的方向；不是实测模型误差倍数，也不表示延长周期后每次注入能量、buffer 误差都相同。

论文用 head 的平均衰减代入上式作保留误差评分。对时变 $a_t$，逐段严格传播涉及实际乘积；仅有全局均值不能无条件替代每段乘积上界。独立误差假设也不是确定性最近舍入自动满足的性质。因此不把该评分当成任意输入下的严格任务误差保证。周期越长虽减少舍入次数，却线性增加 buffer，也不能推到周期无限长最好。（Rounding Period and Error Propagation。）

### 3.1 将 buffer 误差与状态写回误差放进同一递推

前面的齐次传播式只隔离已有状态误差。为加入buffer量化，先固定参考与近似路径的 $a_t,\beta_t,q_t$，令实际从buffer解码并完成必要归一化的输入为 $\widetilde k_t,\widetilde v_t$。定义

$$
A_t=a_t(I-\beta_tk_tk_t^\top),\quad
b_t=\beta_tk_tv_t^\top,\qquad
\widetilde A_t=a_t(I-\beta_t\widetilde k_t\widetilde k_t^\top),\quad
\widetilde b_t=\beta_t\widetilde k_t\widetilde v_t^\top.
$$

参考状态满足 $S_t=A_tS_{t-1}+b_t$。将近似路径区分成“本步递推后、写回舍入前”的 $\widehat S_t^-$，以及计入写回舍入后的 $\widehat S_t^+$：

$$
\widehat S_t^-=\widetilde A_t\widehat S_{t-1}^++\widetilde b_t,
\qquad
\widehat S_t^+=\widehat S_t^-+r_t,
$$

其中非flush时 $r_t=0$，flush时
$r_t=Q_{\rm state}(\widehat S_t^-)-\widehat S_t^-$，
$Q_{\rm state}$ 包含编码后恢复成数值的过程。两种 $\widehat S$ 是分析用的等效状态，不要求在周期内逐步物化或保存全矩阵。

记 $\delta S_t^\pm=\widehat S_t^\pm-S_t$，整理者直接展开得到

$$
\boxed{\delta S_t^+
=\widetilde A_t\delta S_{t-1}^+
+\underbrace{(\widetilde A_t-A_t)S_{t-1}
+(\widetilde b_t-b_t)}_{d_t:\ \text{本步输入误差}}
+\underbrace{r_t}_{\text{flush状态舍入}}.}
$$

第一项传播旧误差；$d_t$ 同时包含key改变状态更新方向和key/value改变新写入的影响。若只有value变为 $v_t+\delta v_t$、key保持相同，就简化为
$d_t=\beta_tk_t\delta v_t^\top$。若key也变，$\widetilde A_t-A_t$ 一般非零，不能只给写入项增加误差。这里的key误差指量化并重新归一化后的差，不能直接用原始舍入差代替。

按照第2节“先算当前输出、再提交状态”的数学调度，
$\widehat o_t=(\widehat S_t^-)^\top q_t$，所以当前输出误差为
$(\delta S_t^-)^\top q_t$。本次flush新增的 $r_t$ 影响后续递推，不能提前加到已经算出的当前输出中。若query也改变，输出还要加上 $(\widehat S_t^-)^\top(\widetilde q_t-q_t)$；若衰减或写入强度改变，也须将相应差异计入 $\widetilde A,\widetilde b$。这不是对全模型所有误差都共享同输入的假设。

沿用第2.1节例子，只人为令buffer中的
$\widetilde v_1=v_1+(0,0.25)^\top$，其他输入相同，并且第一步不flush。第一步状态误差为
$\left[\begin{smallmatrix}0&0.125\\0&0\end{smallmatrix}\right]$。
第二步的传播矩阵为
$A_2=\operatorname{diag}(0.25,0.5)$，没有新的输入误差，于是flush前误差为
$\left[\begin{smallmatrix}0&0.03125\\0&0\end{smallmatrix}\right]$，
当前输出误差为 $(0,0.03125)^\top$。若此时flush，提交状态还要再加实际量化产生的 $r_2$；本例没有指定某个4 bit量化器，因而不猜它的数值。

延长周期减少的是 $r_t$ 非零的次数，并不让每个token的 $d_t$ 自动消失。buffer位宽、key归一化、输入范围和递推收缩共同决定这些输入误差；单次flush的舍入误差本身也可能随周期变化。第3节的几何级数只解释固定条件下的舍入注入，不能当作含buffer误差的完整质量界。（依据论文Background、Error Propagation和Separate Key and Value Buffer Widths展开；计算为教学例，未运行模型或kernel。）

## 4. 为什么沿 key 轴分组，以及哪些 heads 用 8 bit

在 $S\in\mathbb R^{d_k\times d_v}$ 中，一列对应一个 value／delta-value 通道。更新为 $k_tu_t^\top$，若某些 $u_t$ 通道长期较大，就会反复写入同一列。

作者在四个所测 Qwen 混合模型中观察到大值集中成列，并通过逐 token 打乱 $u_t$ 通道使列结构消失。它支持这些模型的通道解释，不证明任意递归模型都有相同结构。论文还区分了尾部 max/RMS 与整体 $\log|S|$ 方差分解，两种统计可能给出不同的轴排序；共享尺度受组内大值影响，不能只按整体方差决定量化方向。（Channel Structure；State Statistics 附录。）

沿 key 轴分组意味着固定一列、取该列相邻的 $g$ 个 key 坐标共享尺度；沿 value 轴则横跨列。教学矩阵 $\left[\begin{smallmatrix}1&100\\2&110\end{smallmatrix}\right]$、每组两项时，前者将 $(1,2)$ 与 $(100,110)$ 分开，后者让 1 与 100 共享步长，容易把小值舍为零。这是对齐方向的示例，不是实际模型状态样本。

两种 PACE 配置为：

| 配置 | 状态表示 | decode buffer |
| --- | --- | --- |
| PACE-4 | 所有 heads 4 bit；key 轴组长64，对称网格，FP16 scale | key/value 均 INT8 |
| PACE-4/8 | 每层四分之一 heads 为8 bit，其余4 bit；key轴组长32，仿射网格、整数zero-point | key INT4，value BF16 |

PACE-4/8 在每 checkpoint 的 8 个、各 2048 token 窗口上测 $e_h$ 与衰减，按保留误差评分挑每层四分之一 heads。它与 DAMP 挑 key 通道的选择单元不同。仿射 zero-point 存成 payload 网格中的整数码，让衰减到零的值能表示为零，避免浮点偏移造成反复写入非零。（Method；Integer Zero Point 附录。）

value buffer 保留 BF16 有实验证据：在所测配置中，只把 value 降到4 bit比只降 key 损伤大。作者指出 kernel 会在舍入后重新 L2 归一化 key，去掉部分幅度误差，value 没有同样处理；不能直接从“key 同时影响读写”推断它必然更敏感。（Separate Key and Value Buffer Widths。）

## 5. buffer 与元数据怎样共同计费

对称状态的理想位预算为 $b+16/g$ bit/value。混合配置仿射组长32，另存 $b$ bit zero-point：

$$
b_{\rm state}=b+(16+b)/32.
$$

4 bit 组为 4.625，8 bit 组为 8.75；四分之一 heads 升位后的平均状态载荷为
$0.75\times4.625+0.25\times8.75=5.65625$ bit/value。它还没算 decode buffer。

论文定义 resident bits/value，把状态与 buffer 总位数除以状态元素数。若 $\gamma$ 个 value heads 共享一个 key head，buffer keys/values 位宽为 $b_k,b_v$，每 token 的附加项写为

$$
c=\frac{b_kd_k/\gamma+b_vd_v+32}{d_kd_v},
\qquad
b_{\rm resident}=b_{\rm state}+c\,dP.
$$

分子计 key 共享、value 与论文预留的高精度标量项；式中没有展开的物理元数据不能自行称为完全测得的内存。实际 kernel scratch、对齐等仍需单独检查。本文主表给出 PACE-4/8 为 6.82、PACE-4 为 5.03 bit/value，DAMP INT8 为 9.90；不能把状态的 4 bit 名称直接拿来作容量比较。（Periodic Rounding with a Decode Buffer；主表。）

另一个吞吐实验实测 Qwen3.5-4B 的周期 INT4 为每序列状态6.75 MiB、buffer1.14 MiB、other0.08 MiB，对应5.32 bit/value，公式为5.28。它的状态分组与基准不同于完整 PACE 主表，不应混成同一个配置。（Throughput Measurement and Memory 附录。）

## 6. 作者结果的条件与未验证部分

质量实验在 Qwen3.5-4B/9B/27B、Qwen3.6-35B-A3B 上进行，都是 gated-delta 与 full attention 交替的混合模型；prefill period 固定256，decode默认8。任务使用 chat template、关闭thinking、greedy；MMLU-Pro只取每学科40题共560题，IFEval为541题严格prompt准确率，另有GSM8K、MATH-500和RULER-32k变量追踪。各表是独立运行，浮点参考行也应使用各自表内版本。（Experimental Setup。）

同一主表中，Qwen3.5-9B 的五任务均分：DAMP INT8 为83.7，PACE-4/8为83.7；它们的resident预算分别9.90、6.82 bit/value，但PACE的IFEval较低、其他任务有增有减。4B的PACE-4/8为79.1，DAMP INT8为80.9，不能写成四个模型都等质量。Q-Mamba DSQ对照是作者重实现的量化器，未包含原方法的微调，不代表已比较完整原始配方。（Main Results；主表。）

吞吐实验只测 Qwen3.5-4B、H100 PCIe、512 token上下文、batch1–128，使用CUDA Graph和15个计时块的中位数。所测周期INT4从batch16起TPOT低于逐token BF16；大部分收益来自decode buffer，INT4再小幅降低TPOT。论文明确没有计时PACE的key轴分组与head混合配置，所以不能把这组速度当作完整PACE-4/8的实测收益。（Throughput；Limitations。）

延长decode周期没有消除所有质量差距，RULER的部分差距在不同decode周期下相似，作者推测与prefill有关；prefill周期变化没有实验。其他模型的列结构、head排序、静态尺度／随机舍入／旋转组合，以及完整服务下的状态提交与恢复，都不由本页所读论文自动覆盖。

## 来源身份

- *When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs*，arXiv:2610.15139v1，`https://arxiv.org/abs/2610.15139v1`。

- PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States，arXiv:2610.29545v1，`https://arxiv.org/abs/2610.29545v1`。
