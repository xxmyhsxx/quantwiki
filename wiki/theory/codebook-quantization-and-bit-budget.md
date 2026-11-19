---
title: 码本量化：标量、向量、加性表示与位宽预算
type: concept
tags:
  - vector-quantization
  - weight-quantization
  - data-format
  - memory
sources:
  - raw/papers/2026-10-20/roleq
  - raw/papers/2026-10-20/apexquant
  - raw/papers/2026-09-22/lq-nets
  - raw/papers/2026-09-21/lc-qat
  - raw/papers/2026-09-22/gptvq
  - raw/papers/2026-09-22/vptq
  - raw/papers/2026-10-03/xor-trellis
  - raw/papers/2026-09-21/turboquant
  - raw/papers/2026-09-21/nova-kv
  - raw/papers/2026-09-21/quip-sharp
  - raw/papers/2026-09-22/qtip
  - raw/papers/2026-09-23/sphquant
  - raw/papers/2026-09-21/aqlm
  - raw/papers/2026-09-21/squeezellm
  - raw/papers/2026-09-21/spqr
  - raw/repositories/2026-09-21/squeezellm
  - raw/papers/2026-09-21/fluxbin
  - raw/repositories/2026-09-21/quip-sharp
  - raw/repositories/2026-09-21/spqr
  - raw/papers/2026-10-26/lowbit-ngram
  - raw/papers/2026-11-19/cos-vq
updated: 2026-11-19
---

# 码本量化：标量、向量、加性表示与位宽预算

码本定义“哪些值可以被表示”，索引定义“这一组权重选哪个值”。低比特并不要求可表示值等间距，也不要求每个标量独立编码。理解 QuIP#、AQLM 和 SqueezeLLM，需要同时说明重构空间、选择目标、码本存储和推理解码。

## 1. 从均匀标量走到向量码本

[均匀量化](../fundamentals/quantization/uniform-quantization-and-groups.md) 的码字可以通过 scale 与 zero-point 生成，不必逐项存表。非均匀标量码本保存 $K$ 个数，$\widehat w=C[z]$；向量码本则保存 $K$ 个 $g$ 维向量，$\widehat v=C[z]\in\mathbb R^g$。若 $K=2^B$，主体码率为 $B/g$ bit/weight。

| 表示 | 一次索引表示什么 | 代表实例 |
| --- | --- | --- |
| 均匀标量 | 一个等间距数值 | GPTQ 等方法的常见网格 |
| 非均匀标量 | 一个可学习代表值 | SqueezeLLM 每输出行 LUT |
| 结构化标量 | 多个二进制标签组合成一个数值 | LQ-Nets 的可学习二进制基 |
| 固定结构向量 | 一组有相关结构的数值 | QuIP# 的 8 维 E8P |
| 可学习加性向量 | 多个码本向量的和 | AQLM |

教学例子：预算为 1 bit/weight、两个数一组。标量方案各选两个值，其四种组合构成矩形；向量方案可把四个码字放在任意四个二维位置，更好覆盖斜向分布。这是更多表示自由度，不是任意任务上的必然优势；向量码本还要付出存储和搜索代价。

[LQ-Nets](../methods/lq-nets.md)提供另一种结构约束：一个标量由$k$个基系数与二进制标签内积生成，最多$2^k$个不同值，不能任意独立设置全部中心；标签组合还可能生成重复值。每输出filter一套基、每filter含$D$个权重、基以$p_v$ bit保存时，理想预算为$k+p_vk/D$ bit/weight，不含未量化层、对齐或运行状态。非均匀值、低码本存储和位运算兼容来自同一表示约束，实际计算仍要按标签域和基系数恢复。（LQ-Nets v1 §3.2–3.3，式5–8；预算为形状展开。）

[Low-Bit N-Gram Embeddings](../methods/lowbit-ngram.md) 将非均匀标量码本用于参数查表：每张表共享码本、每行一个16 bit尺度、每个分量存索引。$R$行、每行$p$维、$K$个BF16码字时，理想容量为$Rpb+16R+16K$ bit；还需计打包对齐。它没有把一整行变成一个向量码字；压缩后扩大表、动态训练副本和真实查表缓冲也要分别计费。（v1 Method、Detailed methods。）

## 2. 选最近码字时，“距离”是什么

普通向量量化选择 $z=\arg\min_k\|v-C[k]\|_2^2$。若目标是层输出重构，输入统计会改变距离。对行误差 $e$，目标为 $eGe^\mathsf T$，$G=XX^\mathsf T$；$G$ 的非对角项使不同坐标误差能够抵消。

教学反例：$G=\begin{bmatrix}1&0.9\\0.9&1\end{bmatrix}$，两个候选误差为 $e_a=(1,0)$、$e_b=(1,-1)$。欧氏平方误差分别为 1 和 2，而输出代理误差分别为 1 和 0.2。选择欧氏最近候选与选择最小输出误差候选可能相反。

[QuIP#](../methods/quip-sharp.md) 用块间二阶反馈后再查固定向量码本；[AQLM](../methods/aqlm.md) 则在码本与索引优化中显式使用整个输入 Gram。它们都使用向量表示，却没有执行完全相同的距离搜索。[SqueezeLLM](../methods/squeezellm.md) 的标量加权聚类又采用任务梯度构造的对角敏感性，不能与上述输入 Gram 混同。

### 2.1 从失真目标推导标量量化器

设标量随机变量 X 的密度为 f，一共有 M 个重构中心 $c_i$，区间为 $[a_{i-1},a_i)$，用平方误差计费：

$$D=\sum_{i=1}^{M}\int_{a_{i-1}}^{a_i}(x-c_i)^2f(x)\,dx.$$

先固定中心。对任意输入，选择距离最近的中心使每个样本误差最小，因此有序中心的内部分界是 $a_i=(c_i+c_{i+1})/2$。再固定区间，对概率质量非零的区间，令关于 $c_i$ 的导数为零，得到

$$c_i=\frac{\int_{a_{i-1}}^{a_i}x f(x)\,dx}{\int_{a_{i-1}}^{a_i}f(x)\,dx}=\mathbb E[X\mid X\text{ 落入第 }i\text{ 区间}].$$

交替这两步就是 Lloyd–Max：分区和中心都不使目标增大，但局部驻点、空区间与初始化使“迭代收敛”不等于“找到全局最优”。经验分布把积分换成样本求和，就连接到标量 K-means。边界中点依赖欧氏平方距离；非对称或码字相关的代价需要重新求分界。

若允许区间外输入，需要明确过载区间怎样映射、是否 clipping。对称码本可减少存储或计算，但也是约束。以 $X\sim U[-1,1]$、一位两中心为例，对称解是边界 0、中心 $\pm1/2$，MSE 为 $1/12$；选端点 $\pm1$ 的 MSE 为 $1/3$。中心应代表区间内样本，而不一定覆盖原始端点。

## 3. 残差量化与加性量化的区别

加性表示为 $\widehat v=\sum_{k=1}^M C_k[z_k]$。残差向量量化从 $r_0=v$ 出发，依次选择 $C_k[z_k]$ 并令 $r_k=r_{k-1}-C_k[z_k]$；前面的决定通常不再回改。它实现简单，但早期选择未必适合后续可用码字。

AQLM 使用残差 K-means 初始化，随后交替更新索引和码本。原文 §3 的目标展开含码本间、输入组间交叉项，因此最终过程超出了单次贪心残差编码。QuIP# 的 3/4 bit 实验则用带尺度的固定格码本顺序量化残差。两者都能写成向量和，优化算法仍然不同。

一个码本有 $2^{MB}$ 项时可以直接表达全部组合；使用 $M$ 个各 $2^B$ 项码本仅需线性数量的存储，但将表示限制为码字之和。它在表示自由度、码本内存和解码加法之间取舍，不是无代价保留任意大码本的全部能力。（AQLM §3；QuIP#“Scaling E8 to Higher Bitrates”。）

[ApexQuant](../methods/apexquant.md)每级重新随机旋转并编码当前残差，保存各级索引和组尺度。令 $P$ 为级数、$\rho^2$ 为单级平均平方误差比例，独立 Haar 旋转下期望平方残差降为原来的 $\rho^{2P}$；实际随机 Hadamard 的经验接近不等于同一定理。前缀不回改，使固定编码条件下读取较少级等同较低级产物；每级新增尺度，设 $b$ 为每级每元素索引位数、$g$ 为组宽，预算为 $P(b+16/g)$。不能仅计索引或推定低级质量足够。（ApexQuant v1，Theory、Elastic inference。）

## 4. 结构约束怎样减少码本存储

结构化码本不逐项学习和保存所有中心，而用少量参数与生成规则决定可表示的集合。这样减少表存储与解码代价，也限制了中心能放在哪里。E8P 利用格的对称性，LC-QAT 则使用共享仿射映射；两者是不同的结构选择。

### 4.1 E8P 的模式、符号与平移

格是由离散规则生成的点集。QuIP# 的 E8P 从 $E_8$ 的平移与符号对称性构造 65,536 个 8 维码字；只存 256 个绝对值模式并紧凑打包，用符号、偶校验和平移位恢复其余结构。其底表为 1 KiB，跨层共享；不是把 65,536 个任意向量压进 1 KiB。

[QuIP# 方法页](../methods/quip-sharp.md) 展开 8+7+1 bit 编码。这里的一般认识是：结构约束同时限制可学习自由度并降低解码成本。论文中“格的球堆积密度高”有助于解释设计，但本身不是任意有限分布、有限码本和神经网络任务损失上的最优证明。

### 4.2 可学习仿射网格如何限制中心与计算

[LC-QAT](../methods/lc-qat.md)对 $W\in\mathbb R^{m\times n}$ 沿输入列每 $d$ 个数分组，将中心限制为 $c=Az+B$，$z\in\{0,\ldots,2^b-1\}^d$，共享 $A\in\mathbb R^{d\times d}$、$B\in\mathbb R^d$。$2^{bd}$ 个候选由 $d^2+d$ 个浮点参数生成；独立任意中心则需 $d\,2^{bd}$ 个数。组内坐标因 $A$ 的非对角项而耦合，但任意中心集合一般不能由同一个仿射网格表示。方阵映射也不必降秩。

例如二维 $b=1$ 的四个中心满足 $c_{00}+c_{11}=c_{01}+c_{10}$，是平行四边形；任意四点未必满足此关系。这个整理者例子说明低存储来自结构约束。FP16 映射与理想紧凑编码的预算为 $b+16(d^2+d)/(mn)$ bit/weight，不包含其他状态和容器。更大的 $d$ 增加局部混合自由度，也增加输入投影成本。

令 $N$ 为输入行数，$X_i\in\mathbb R^{N\times d}$ 为第 $i$ 组输入，$Z_i\in\mathbb Z^{m\times d}$ 为对应整数码块，$\mathbf1_m\in\mathbb R^m$ 为全1列向量。这种结构还允许 $X_i(AZ_i^\mathsf T+B\mathbf1_m^\mathsf T)=(X_iA)Z_i^\mathsf T+(X_iB)\mathbf1_m^\mathsf T$，把查表改为浮点小投影、低比特整数主体和广播偏移；正确的实数重排不保证有限精度或任意 kernel 同速。离散码在 QAT 中仍由硬舍入取得，反向代理另有条件。（LC-QAT v1式3、7–8；平行四边形例与预算为整理者展开。）

### 4.3 逻辑码字与物理打包为什么需要分别核对

一个 16 bit 逻辑索引表达 8D E8P 码字，不决定它在 GPU 上的位置。固定 QuIP# E8P12 把四个逻辑码按 tile 重排到 int64 中，并联合编码符号与平移。因此，同容量的连续 uint16 数组不能直接替代物理载荷；位域、分量与地址排列见 [E8P 打包与解码](../implementation/quip-sharp-e8p-packing-and-inference.md#3.%20%E9%80%BB%E8%BE%9116%E4%BD%8D%E7%B4%A2%E5%BC%95%E5%A6%82%E4%BD%95%E5%8F%98%E6%88%90kernel%E8%BD%BD%E8%8D%B7)。

对于 $m\times n$ 权重，所选格式为 $m\times(n/32)$ 个 int64，主体预算仍为 $64m(n/32)=2mn$ bit。16×64 教学 tile 只占 256 字节，展开 FP16 需 2048 字节；这个 8 倍仅针对理想主体，整模型还要计入其他状态。

单行可在kernel中边解码边乘加，多行可先生成整个FP16矩阵再计算。它们保存相同的packed主体，运行临时内存和数值路径却不同。底表1KiB也不包括参考网格、变换向量、其他参数或临时空间。沿[所选E8P实现](../implementation/quip-sharp-e8p-packing-and-inference.md)的保存、加载和实际消费判断物理格式，避免把码率、文件字节数、GPU驻留与峰值混成一个数字。

## 5. 三类格式怎样计账

下表按单个 $m\times n$ 矩阵、整组无 padding、理想紧凑存储计账；浮点表或尺度按注明的 16 bit 计算。真实文件还需加未量化参数、对齐与容器，运行峰值另加缓存和工作区。

| 表示 | 平均 bit/weight | 含义 |
| --- | --- | --- |
| AQLM，每输出行沿输入分组、组宽 $g$，$M$ 个 $2^B$ 项 FP16 码本 | $MB/g+16gM2^B/(mn)+16/n$ | 索引 + 层码本 + 每行一个 FP16 尺度 |
| SqueezeLLM，逐输出行 $2^b$ 项 FP16 表 | $b+16\cdot2^b/n$ | 主体索引 + 每行 LUT，不含稀疏 |
| SpQR，主体 $b_w$、一级统计 $b_q$、两级组宽 $\beta_1,\beta_2$ | $b_w+2b_q/\beta_1+64/(\beta_1\beta_2)$ | 主体 + 量化 scale/zero + 四个 FP16 二级参数，不含稀疏 |

AQLM 的 $1\times16$ 与 $2\times8$ 在 $g=8$ 时主体都为 2 bit/weight，但 FP16 码本分别为 1 MiB 与 8 KiB。码本开销对小矩阵占比更高，不能只引用大模型平均值。SpQR 主体码保留所有位置时，例外另外保存值和索引，不能用简单的 $(1-p)b+p\cdot16$ 代替整个格式。

这些公式分别依据 AQLM“Estimating model size”、SqueezeLLM 的逐行表设计与 SpQR 表示章节推导。部署核算必须换入真实 dtype；例如 [SqueezeLLM 的固定代码片段](../methods/squeezellm.md) 使用 FP32 表与稀疏值，不能原样套入 FP16 理想公式。[GGUF](../implementation/gguf-block-quantization-formats.md) 展示另一个按实际块字节核算的例子，具体格式不能与论文码本互换。

### 5.1 离群值、残差和分组怎样共同计费

先确定不同表示覆盖的权重是否重叠。设矩阵共有 $P$ 个权重，其中比例 $p$ 单独用离群码本，向量长度 $v_0$、中心数 $k_0$；其余比例 $1-p$ 用长度 $v_1$ 的主体向量，并可叠加同长度残差码本。若三种中心数为二次幂且理想紧凑存索引、没有尾组，主体和离群位置互不重叠，则

$$
b_{\rm index}
=p\frac{\log_2 k_0}{v_0}
+(1-p)\frac{\log_2 k_1+\log_2 k_2}{v_1}.
$$

关闭残差时去掉 $\log_2 k_2$，没有离群路径时去掉第一项。这里残差覆盖同一批主体位置，所以要相加；离群路径替代对应位置的主体，所以按覆盖比例加权。SpQR 一类主体仍覆盖全部位置的例外格式不能套此式。一般非二次幂固定宽索引要使用 $\lceil\log_2 k\rceil$，而不是假定可以逐项存小数位。

FP16 中心表还需逐张相加。若实际有 $G_0$ 张离群表、$G_1$ 组主体/残差表，各自尺寸相同且不跨组共享，则每个权重的理想总成本为

$$
b_{\rm ideal}=b_{\rm index}
+\frac{16\,[G_0v_0k_0+G_1v_1(k_1+k_2)]}{P}.
$$

关闭的表连同其项一起删除。仍需另加列位置/排列、尺度、未量化参数、尾组和容器等实际开销；运行时恢复权重、激活和 workspace 另计。这里是格式计数条件，不是对某作者文件布局的断言。

[VPTQ](../methods/vptq.md#5.%20%E4%B8%A4%E4%BD%8D%E7%B4%A2%E5%BC%95%E4%B8%8D%E7%AD%89%E4%BA%8E%E7%9B%B8%E5%90%8C%E7%9A%84%E6%80%BB%E5%AD%98%E5%82%A8)提供了这类组合实例。它的附录 C.2 离群项误写为 $\log_2(k_0/v_0)$：例如 $k_0=4096,v_0=4$ 应为每个向量12位、每个权重3位，而非10位。1%这类离群权重与99%的2位主体，在不计中心表时为2.01 bit/weight。原表的 $k_2=-1$ 是关闭残差标记，不能代入上述数量公式。

增加向量维度或叠加残差码本时，中心表可能扩大，解码也会多一次查表与相加；若分成多个独立组，表还需重复计费。VPTQ 方法页保留具体表大小与配置的对照，这里用上面的通式判断覆盖和共享关系。

### 5.2 保护值应覆盖还是相加，由保存协议决定

设普通主体在保护位置解码为d、目标保护值为w。若保存绝对值w，恢复应覆盖该位置；若计算时主体与稀疏分支相加，应保存残差r=w−d。保护mask、非零值和残差不是同一对象；没有零点约束时，量化输入0也不表示主体解码为0。

例如采用 $q=\operatorname{clip}(\operatorname{round}(w/s+z),0,7)$、$d=s(q-z)$，s=0.5、z=1.25的3bit网格将0编码为1，再恢复为d=−0.125。目标w=3时，直接相加得到2.875；残差3.125才恢复3。这是说明覆盖与相加差别的教学例子；固定 SpQR 的保存、转换和消费是否遵守同一协议，见[实现页的保护值分析](../implementation/spqr-metadata-outliers-and-cuda-format.md#3.%20%E4%BF%9D%E6%8A%A4%E5%80%BC%E5%9C%A8%E6%97%A7%E6%81%A2%E5%A4%8D%E4%B8%AD%E8%A6%86%E7%9B%96%EF%BC%8C%E5%9C%A8%E4%BC%98%E5%8C%96%E6%8E%A5%E5%8F%A3%E4%B8%AD%E7%9B%B8%E5%8A%A0)。

预算也取决于保存协议：若主体仍覆盖全部位置，保护分支的值、索引和行指针要额外计费；物理布局中的重复元数据、对齐和稀疏填充也占空间。因此理想位宽不等于实际字节数，真实保护比例不等于含填充的条目密度，运行峰值还需另算临时数据。SpQR 的位字段、128/116 字节差异及 CSR/PTCSR 核算集中在[实现页的格式预算](../implementation/spqr-metadata-outliers-and-cuda-format.md#4.%20%E9%80%BB%E8%BE%913.625%E4%BD%8D%E5%A6%82%E4%BD%95%E6%88%90%E4%B8%BA%E5%AE%9E%E9%99%854%E4%BD%8D%E7%A8%A0%E5%AF%86%E8%BD%BD%E8%8D%B7)。

### 5.3 固定码率、熵与率失真下界

M 个可能索引的固定长度至少是 $\lceil\log_2 M\rceil$ bit。若索引分布不均匀，离散熵 $H(I)=-\sum_i p_i\log_2p_i$ 可以更低；无损熵编码利用这种不均匀性减少平均长度，但要另计码流边界、随机访问、并行解码与元数据。没有实际编码时，低熵不等于已经省下缓存字节。

[RoleQ](../methods/roleq.md) 的三值 resident bpw 提供了另一个口径例子：论文按每 trit 的 $\log_2 3\approx1.585$ 加解码元数据计信息率，并明确不计 packing。若五个 trit 打一个字节，码本身为 1.6 bit/value；直接用两位容器则为 2，之后仍须加尺度等开销。论文约 1.590 的单平面信息 bpw 不能直接当作实际设备载荷。第二平面只给选中 reader 行或 writer 列，但其成员标记、第二尺度与实际存储布局也须计入；功能预算与物理字节是两层判断。（RoleQ v1，Bit Accounting。）

率失真函数把问题进一步放宽：

$$R(D)=\inf_{p(\widehat x\mid x):\,\mathbb E d(X,\widehat X)\le D}I(X;\widehat X).$$

给定来源分布与失真函数，它最小化互信息；不是某个有限码本的搜索算法，也不是一条逐样本误差保证。一个使用 B 个固定 bit 的码，满足 $I(X;\widehat X)\le H(I)\le B$，所以 $R(D)\le B$ 是可实现失真的必要条件。共享随机性独立于 X 时，应条件于该随机性计算信息量，而非把免费共享随机数当成数据传输。

**Gaussian 平方误差的简单下界。** 对 $X\sim N(0,\sigma^2)$，用以 2 为底的微分熵，$h(X)=\tfrac12\log_2(2\pi e\sigma^2)$。固定二阶矩的 Gaussian 最大熵给出

$$I(X;\widehat X)=h(X)-h(X\mid\widehat X)\ge\tfrac12\log_2\frac{\sigma^2}{D},\qquad D=\mathbb E(X-\widehat X)^2.$$

于是 $D\ge\sigma^2 2^{-2B}$；互信息非负还需与零下界合并。这里用到残差的条件熵不超过其无条件熵，以及残差方差不超过其 MSE。这个信息论下界并不保证一个 B-bit 标量 Lloyd–Max 码本达到它；允许长块编码的极限与单向量、固定码本的问题不同。

一般连续 d 维来源的同类 Shannon 下界需要相应空间的密度与微分熵。单位球面分布在 $\mathbb R^d$ 中没有这种全维密度，不能把表面积对数直接代入；[TurboQuant 的有限维反例](../methods/turboquant.md#5.%20%E5%8E%9F%E6%96%87%E7%90%83%E9%9D%A2%E4%B8%8B%E7%95%8C%E7%9A%84%E9%80%82%E7%94%A8%E6%80%A7%E9%97%AE%E9%A2%98)说明忽略测度条件会得到错误下界。离散熵、连续微分熵和球面上的表面测度熵是不同对象。

### 5.4 高分辨率近似为何给出不同码率规律

当标量量化区间足够小、密度在区间内变化缓慢，宽度 $\Delta$ 的一个 cell 约贡献 $f(c)\Delta^3/12$。令中心密度为 $\lambda(x)$、$\int\lambda=1$，M 个中心对应局部区间宽度约 $1/(M\lambda(x))$，便得到

$$D\approx\frac1{12M^2}\int\frac{f(x)}{\lambda(x)^2}\,dx.$$

在中心总量约束下求变分，$\lambda(x)\propto f(x)^{1/3}$，从而

$$D\approx\frac1{12M^2}\left(\int f(x)^{1/3}dx\right)^3.$$

$M=2^b$ 时出现 $2^{-2b}$。这依赖高分辨率与足够规则的密度及尾部控制；在两三个码点、重尾或 clipping 明显时，不应把近似等号直接替换成严格上界。固定率 SQ、高维 VQ 和熵约束量化的常数与最优 cell 设计也不相同。

对独立 Gaussian 坐标组成的 g 维组，NOVA-KV 使用高分辨率模型 $D_\ell\approx a_\ell 2^{-2b_\ell}$，$a_\ell=C_g v_\ell^{1/g}$，其中 $v_\ell=\prod_{i\in G_\ell}\sigma_i^2$、$C_g$ 为该高分辨率模型的维度常数，$b_\ell$ 按每坐标计费，各组大小相同。总预算 $\sum b_\ell=L\bar b$ 下，若暂允许任意实数位宽，拉格朗日条件令各组预测失真相等，得到

$$b_\ell=\bar b+\tfrac12\log_2\frac{a_\ell}{(\prod_m a_m)^{1/L}}.$$

加入 $b_\ell\ge0$ 后，代理问题的解应截断为 $b_\ell=\max(0,\tfrac12\log_2(a_\ell/\tau))$，再选择 $\tau$ 满足总预算。例：$a=(16,1)$、总预算 1，未约束解是 $(1.5,-0.5)$，非负解为 $(1,0)$。负 bit 没有实际编码意义；即使非负，这仍是连续代理，零位附近还超出高分辨率模型的可靠范围。

固定每组相同位宽时，$\sum a_\ell$ 决定预测失真。对固定坐标方差乘积，混合坐标使各组体积接近可减少 AM–GM 间隙，但一个具体离散分组未必能完全均衡。

## 6. 从编码走向计算

压缩权重可在使用前分块解码，也可借助输入相关查表。对 AQLM 的一个输入组 $x_j$，定义 $T_{j,k,z}=C_k[:,z]^\mathsf Tx_j$，则

$$y_i=s_i\sum_{j,k}T_{j,k,z_{ijk}}.$$

这是实数算术中的代数改写；实际浮点求和顺序会改变末位误差。临时表需要 $({n}/{g})M2^B$ 项，码本太大时构表和访存会抵消收益。GPU 还可能选择查表恢复向量后乘加，具体路径由实现决定。

小 batch decode 的低权重复用使读取节省更有价值；batch 增大时，计算与解码组织的重要性上升。

### 6.1 索引宽度、中心精度与硬件查表是三个约束

一个 $k$ 项、$d$ 维码本中，$\log_2k$ 是一个向量的索引位数，$b_c$ 是一个中心分量的存储位数，$d$ 是一次重构的分量数。它们都不同于后续乘法的操作数/累加精度。共享 $l$ 个权重时，理想成本为 $\log_2(k)/d+kdb_c/l$，还需另计尺度与实际格式开销。[GPTVQ](../methods/gptvq.md)的移动格式以2D、6位索引和INT8中心展示了这种区分。（v2 §3–4。）

若目标查表指令一次把 $b_I$ 位索引映射为 $b_O$ 位结果，则单次查表所能直接覆盖的中心项数不超过 $2^{b_I}$；一项结果能放多少个重构分量，还受 $b_O$ 限制。按论文所述6位→8位路径，64项2D INT8表需要为两个坐标分别查表；若两个中心分量都压到INT4，可将一对分量装入一字节，但随之产生中心量化误差与解包/尺度处理。更大的表可能需要分表、选择或其他访存指令，不能只以存储压缩比预测解码成本。具体指令与布局取决于已核硬件路径，不将论文描述泛化到所有移动CPU。（GPTVQ v2 §2.3、§3、§5.3；其附录5位TBL路径另有条件。）

以 $d=2,k=64,l=8192$ 为教学配置，主体索引为 3 bit/weight，INT8 中心表增加 0.125 位；仅将中心改为 INT4 时，表摊销减半，总和从 3.125 变成 3.0625。若再假设每 128 个权重新增一个 FP16 尺度，还需加 0.125 位。具体字节展开见 GPTVQ 方法页；这是假设布局的计账，不能替代完整文件或忽略原方案已有的尺度。

在固定每权重索引成本 $b$ 下，$k=2^{bd}$。若还要求中心表摊销 $h$ 固定，需 $l=kdb_c/h$：提高维度或中心精度不只增加搜索与解码成本，也增加共用一张表的权重数量。是否损失局部适配能力，要和实际重构误差一起考察。评价执行收益则需保持引擎、设备与负载条件：同一引擎内换格式的比较，和换引擎再换格式的比较，回答的是不同问题。

### 6.2 二值图案查表怎样摊销输入点积

一组±1权重可以用整段符号模式作为地址，查到当前输入的部分点积。令 $W\in\mathbb R^{M\times N}$，输入 $x\in\mathbb R^N$，第k基底解码为 $a_{i,G(j)}^{(k)}c_j^{(k)}B_{ij}^{(k)}$；G(j)是列组，a为每行/组尺度，c为共享给所有输出行的列尺度。令 $b_n(p)$ 为地址p的第n个0/1位，对每组内μ列小段h，用该段输入和c构建

$$T_{k,h}[p]=\sum_{n=0}^{\mu-1}x_{h,n}c_{h,n}^{(k)}(2b_n(p)-1),\quad 0\le p<2^\mu.$$

输出行i的符号段组成地址 $p_{i,k,h}$，于是 $y_i=\sum_{k,h}a_{i,G(h)}^{(k)}T_{k,h}[p_{i,k,h}]$。这里小段不跨组，行尺度需在跨组相加前恢复；只有各组尺度相同等条件下才可全部后置。教学例：两个段查到1/1、组尺度为1/2，输出为3；若两个部分和改成2/0，未加权总和仍是2，正确输出却为2。因此只保留总和再乘一个共同尺度通常丢失信息。（FluxBin v1（`https://arxiv.org/abs/2608.15602v1`），式3/11/14–15、§4及附录C.2；分组记法为整理者展开。）

它与前面的向量码本输入查表都将点积摊销给多输出行，但地址含义不同：这里每一位对应一个±1符号，列尺度随基底改变；FlexQ的AND-popcount则沿归约维计算整数位平面内积，不构建这张浮点部分和表。每个token和每个不同列尺度基底需重新构表；μ8有256项，主循环省乘法不代表构表、行恢复或整个kernel没有浮点乘法。

若K_b个global基底覆盖N列，K_s个额外残差基底覆盖 $N_{sal}=\rho N$ 列，理想构表/读取项数分别为 $(2^\mu/\mu)(K_bN+K_sN_{sal})$ 与 $(M/\mu)(K_bN+K_sN_{sal})$。忽略构表、映射和归约后，读取项数相对MN的比例为 $(K_b+K_s\rho)/\mu$，其倒数 $\mu/(K_b+K_s\rho)$ 为理想读取项数减少倍数；这是抽象操作计数，不是硬件速度保证。残差覆盖重叠位置，载荷及尺度都应相加，不能只计主体位宽。

将选中权重列映射成连续矩阵可改善残差消费，但当前输入仍需原列索引gather；LUT占用也随每block的token数、基底数和 $2^\mu$ 增长。表示自由度、元数据、构表摊销和共享内存预算需要共同判断。具体行列优化、混合预算及作者测量条件见[FluxBin](../methods/fluxbin.md)；归约尺度原则见[分组恢复](../implementation/quantized-matmul-scaling-execution.md#1.1%20%E5%BD%92%E7%BA%A6%E7%BB%B4%E5%88%86%E7%BB%84%E4%B8%BA%E4%BB%80%E4%B9%88%E8%A6%81%E5%9C%A8%E7%B4%AF%E5%8A%A0%E9%80%94%E4%B8%AD%E6%81%A2%E5%A4%8D%E5%B0%BA%E5%BA%A6)。

## 7. 状态路径可以隐式表示长向量

[QTIP](../methods/qtip.md) 将码字限制为 trellis 图上的合法路径，避免显式保存任意高维码本。$(L,k,V)$ 结构有 $2^L$ 个状态、每步输出 V 个数；长度 T 的序列主体为 kT 位，开放路径另需 $L-kV$ 初始位。tail-biting 用首尾重叠省去这部分，但要求闭环搜索；论文的两遍 Viterbi 是近似闭环选择。

因此“高维”应分清整条路径 T、单节点输出 V 与二阶反馈输入块宽。路径结构牺牲任意码字自由度，换取可加距离下动态规划与局部位窗口并行解码。有效码率还要计入 LUT、变换向量、对齐与未量化参数，不能只看 k。

### 7.1 全局分布、局部候选与路径连接分别决定什么

对有限状态生成器 $g(h,b)$，至少要区分三个对象：全部状态/分支生成值的边际分布；固定历史 $h$ 时各分支同时提供的候选集合；选择分支后进入哪一个新历史。它们分别回答“总体有哪些值”“当前能选什么”“这个选择怎样限制以后”。相同直方图并不能确定后两项。[XOR-Trellis](../methods/xor-trellis.md#2.%20%E4%BB%8E%E5%8E%86%E5%8F%B2%E4%BD%8D%E7%94%9F%E6%88%90%E5%9B%9B%E4%B8%AA%E5%B1%80%E9%83%A8%E5%80%99%E9%80%89)据此设计每个历史下的四个候选和分支重排。（v1 §3、附录 C。）

教学例：把 $\{-3,-1,1,3\}$ 均匀放进两组，$\{-3,-1\}/\{1,3\}$ 与 $\{-3,1\}/\{-1,3\}$ 有相同总体直方图。目标为 $x=-2$，两组等概率时，最近平方误差的平均值却分别为 $(1+9)/2=5$ 和 $(1+1)/2=1$。候选怎样同时出现，已经改变单步质量。

XOR-Trellis 对16个带标签值作四路秩交错，包含数值相同但标签不同的正负零。在**组标号均匀且与目标独立、四个互不重叠的四元组、单步标量平方距离**下，各组最近距离总和至少为四个全局最近标签的距离之和。标量轴上可选连续四秩作为最近四个标签，交错分组让每组恰有一个，于是达到下界。条件去掉后，尤其实际搜索使历史与输入相关时，这个证明不能直接用于完整路径。（附录 C.2 命题1。）

路径连接还会改变未来的选择。例如对一组分支标签作双射，当前候选集合不变，但标签进入移位历史后，后续候选组可能改变。二进制线性映射的满秩检查可以证明均匀设计输入下的组序列支持范围；它既不是对实际 Viterbi 路径分布的证明，也不是压缩误差的排名。相邻输出 Pearson 相关为0同样只排除该统计量反映的线性关系，不能推出独立或最佳长路径质量。（附录 C.3、F。）

## 8. 球面方向与幅值是另一种结构分配

[SPHQuant](../methods/sphquant.md) 将8D向量拆为8个符号位、正单位方向表索引和半径。固定方向 c 后，最佳幅值是投影 $|w|^\top c$，不是原范数；误差分为方向不可达部分与半径量化部分。增加半径位主要改善后者，所以码本方向覆盖仍然重要。

其主体位宽为 $(7B+V)/8$；B2/V4实际2.25位，再加组参数和表。符号分离使B2方向表仅1KiB，但B3按同规则已达128KiB。量化器的名义位宽、完整存储与GPU常驻内存是三个不同口径，不能以相同“W2”标签代替预算核对。

## 9. 在线 KV 码本：分布、度量与固定宽度分组

[TurboQuant](../methods/turboquant.md) 对 Haar 旋转后的单位向量坐标使用由理论分布生成的标量码本，不需用模型数据训练；[NOVA-KV](../methods/nova-kv.md) 根据校准查询二阶矩构造非正交 K 变换，再训练每组的向量码本。前者的“data-oblivious”不等于无预计算，后者的欧氏最近中心也不是忽略 attention：查询度量已通过变换进入坐标。

向量码本的固定宽度分组还影响码率利用。NOVA-KV 在各组相同位宽下混合高低方差坐标，以近似均衡组内方差乘积；这不是按单坐标位宽排序。其动机来自[高分辨率模型](#5.4%20%E9%AB%98%E5%88%86%E8%BE%A8%E7%8E%87%E8%BF%91%E4%BC%BC%E4%B8%BA%E4%BD%95%E7%BB%99%E5%87%BA%E4%B8%8D%E5%90%8C%E7%A0%81%E7%8E%87%E8%A7%84%E5%BE%8B)，要求独立 Gaussian 坐标与高分辨率近似适用；轮流分组只是近似均衡，2-bit 实测也不能替代渐近假设。

$g=4$、每组 256 个中心意味着索引 8 bit，即主体 2 bit/元素；中心表、每 token RMS scale、保护带和共享变换另计。码本随模型固定而缓存随长度/批量增长，两种开销的摊销不同。TurboQuant 的混合位宽示例还存在 2.25 与标称 2.5 的算术差别，不能仅从表格标签推算存储。

## 10. 共享尺度约束与码率怎样分别核对

[CoS-VQ](../methods/cos-vq.md) 展示了三个可以单独改变的量。码字维度 $d$ 和表项数 $K$ 决定紧凑索引的主体成本。每个尺度覆盖的权重个数 $g$ 决定尺度成本。同一组一次允许改动的索引数 $m$ 决定搜索自由度。增大 $m$ 时，各位置依旧从旧码本选一个索引。每组沿用原有尺度字段，数值可以重拟合。即使某位置的索引冻结，更新共享尺度也会改变它解出的值，故重建目标要计入整组。

对真正保存的 $P$ 个原权重，记实际索引数 $I$、尺度数 $S$。紧凑存储的总码率为

$$b_{\rm eff}=\frac{I\lceil\log_2K\rceil+S b_s+B_{\rm tables}+B_{\rm aux}}{P}.$$

$b_s$ 为尺度位数，$B_{\rm tables}$ 按实际共享的码本张数和中心值 dtype 计，$B_{\rm aux}$ 计入行列尺度或其他辅助字段。理想紧凑布局下，$d=6,K=4096,g=128,b_s=16$ 给出索引加尺度 $2+0.125=2.125$ bit/weight。若按行独立铺码或每个尺度组各自补齐向量，要按实际向上取整后的 $I,S$ 计账。例如一行 384 个权重有 3 个尺度。向量连续跨组铺码时 64 个索引，索引加尺度共 816 bit。若组内独立补齐，每组 22 个索引，共 840 bit，即 2.1875 bit/weight。两者是假设布局的计数。

只比较指定量化层时，分母为这些层的原权重数。比较整模型时，分母为同一原模型的权重数，未量化层也需进入存储分子。实际 checkpoint 还要计字段对齐与容器，额外低秩旁路的两侧因子也要加到同一账上。等预算质量对照的做法见[低比特表示设计](../research/low-bit-representation-design.md)。

## 来源身份

- *Coordinated Shared-Scale Vector Quantization for Large Language Models*，arXiv:2610.37336v1，`https://arxiv.org/abs/2610.37336v1`。§3、§5.1、附录 A.4 的存储和共享尺度约束。

- 固定SpQR实现（`https://github.com/Vahe1994/SpQR/tree/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e`），543d10e56f921e5eeb10d5f0aaaccd30b6662d0e；§5.2核绝对保护/相加及64bit物理格式，算例和预算为教学展开。

- 固定QuIP#实现（`https://github.com/Cornell-RelaxML/quip-sharp/tree/1d8f873e9a2a8b86b12bb1064c312c5689b77d98`），1d8f873e9a2a8b86b12bb1064c312c5689b77d98；§4.3核逻辑符号/平移与物理载荷、所选单行/多行消费，位预算为教学展开。

- FluxBin: Flexible LUT-based Ultra-low-bit LLM Inference by Algorithm-Kernel Synergy（`https://arxiv.org/abs/2608.15602v1`），arXiv:2608.15602v1；式3/11/14–15、附录C.1–C.2，第6.2节的分组尺度与操作计数为教学展开。

- LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization（`https://arxiv.org/abs/2606.10531v1`），`arXiv:2606.10531v1`；仿射网格表示与输入侧重排。

- GPTVQ: The Blessing of Dimensionality for LLM Quantization（`https://arxiv.org/abs/2402.15319v2`），arXiv:2402.15319v2；§2.3–5.3、附录 B/C；第6.1节的参数关系与字节/尺度算例为整理者计账，不替代实际打包。

- VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models（`https://arxiv.org/abs/2409.17066v2`），arXiv:2409.17066v2；§3.2.2、附录 C.1–C.2；本页§5.1按覆盖范围、索引和实际码本张数展开理想预算，不代表已核物理布局。

- XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization（`https://arxiv.org/abs/2610.00432v1`），v1；§3、附录 C/F。第7.1节的两组算例为整理者构造。

- QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks（`https://arxiv.org/abs/2402.04396v2`），arXiv:2402.04396v2；BlockLDLQ、E8P 与高位宽残差编码。
- Extreme Compression of Large Language Models via Additive Quantization（`https://arxiv.org/abs/2401.06118v4`），arXiv:2401.06118v4；§3、位宽核算与推理章节。
- SqueezeLLM: Dense-and-Sparse Quantization（`https://arxiv.org/abs/2306.07629v4`），arXiv:2306.07629v4；非均匀量化与逐行 LUT。
- LQ-Nets: Learned Quantization for Highly Accurate and Compact Deep Neural Networks（`https://arxiv.org/abs/1807.10029v1`），arXiv:1807.10029v1；本页§1的结构化标量码值和基共享预算，原文§3.2–3.3式5–8。
- SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression（`https://arxiv.org/abs/2306.03078v1`），arXiv:2306.03078v1；两级元数据与例外存储。
- SqueezeAILab/SqueezeLLM（`https://github.com/SqueezeAILab/SqueezeLLM/tree/a5fd71f353bf569feb7b55737c1c1493e78e8f31`），commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`；`quant.py` 中 LUT、稀疏值和索引的 dtype。

- QTIP（`https://arxiv.org/abs/2406.11235v4`），arXiv:2406.11235v4；§2.3–3.2，路径编码与尾咬合位预算。

- SPHQuant（`https://arxiv.org/abs/2609.24875v1`），arXiv:2609.24875v1；§3与附录§7，球面分解与实际位预算。
- TurboQuant（`https://arxiv.org/abs/2504.19874v1`），v1；§3–4，分布码本、残差分数估计与位宽边界。
- NOVA-KV（`https://arxiv.org/abs/2608.04074v1`），v1；§3–4、附录 B/G/H，查询度量、分组与实际码本成本。

- §2.1、§5.3–5.4 依据 TurboQuant v1 §2–3 的 Lloyd–Max/高分辨率讨论与 NOVA-KV v1 附录 G 的 Gaussian 分组模型展开；条件均值、标量信息下界、中心密度及非负预算例子为整理者推导。

- Low-Bit N-Gram Embeddings for Language Models，arXiv:2610.31646v1，`https://arxiv.org/abs/2610.31646v1`；逐行尺度的标量表量化与容量口径。
