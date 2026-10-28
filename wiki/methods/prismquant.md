---
title: PrismQuant：让主激活方向对齐分组量化器的常数子空间
type: method
tags:
  - ptq
  - rotation
  - activation-quantization
  - granularity
sources:
  - raw/papers/2026-10-20/prismquant
  - raw/repositories/2026-10-20/prismquant
updated: 2026-10-28
---

# PrismQuant：让主激活方向对齐分组量化器的常数子空间

PrismQuant 用校准统计构造正交变换，让激活的主要能量进入“每个量化组内都相同”的方向。非对称分组量化本来就为每组保存一个浮点 offset，这个参数可以承载共同水平；整数码只需分辨组内变化。因此，大幅值未必需要粗网格，关键是它是否扩大组内范围。

方法先估计未中心化二阶矩的主特征方向，再用紧凑 Householder 变换和块 Hadamard 对齐这些方向，最后折叠可离线吸收的变换，并量化权重、激活和 KV。解析最优只针对能量对齐目标，不是实际量化误差、PPL 或运行时间的最优。本文依据 arXiv:2609.32429v2 的方法、算法、几何证明和代表评测；固定作者源码的 dense 主链另见[结构化旋转执行](../implementation/prismquant-structured-rotation-execution.md)，本项目未运行模型或 GPU。

## 1. 仿射分组量化怎样承载共同水平

令单 token 激活为列向量 $x\in\mathbb R^d$，变换后 $y=Rx$。沿特征维分为 $M=d/g$ 个连续组，每组 $g$ 个值，假设 $g$ 整除 $d$。非退化组的理想非对称 INT4 量化为

$$
q^{(j)}=\operatorname{clip}_{[0,15]}\!\left(\operatorname{round}\frac{y^{(j)}-z_j\mathbf1}{s_j}\right),\quad
\widehat y^{(j)}=s_jq^{(j)}+z_j\mathbf1,
$$

其中 $z_j=\min y^{(j)}$、$s_j=(\max y^{(j)}-\min y^{(j)})/15$。这里 $z_j$ 是浮点重构偏移，不能直接当作[均匀量化基础](../fundamentals/quantization/uniform-quantization-and-groups.md)中的整数 zero-point。常数组可以用 $q=0$、非零备用尺度和共同 offset 表示。（§3.1、附录 B.1。）

对任意共同水平 $c$，

$$\operatorname{range}(c\mathbf1+r)=\operatorname{range}(r).$$

因此共同水平改变 $z$，不改变理想步长。它仍留在恢复后的激活里；存储偏移是 $c+\min r$，通常不等于组均值，也无需另算均值并保存主分量系数。

论文的四维示例将主方向 $(1,-1,1,-1)^\top/2$ 对齐到 $(1,1,1,1)^\top/2$。主分量从 $(10,-10,10,-10)$ 变为 $(10,10,10,10)$，能量不变，对范围的贡献由 20 变为 0。加上变换后的残差 $(-0.20,-0.03,0.03,0.20)$，得到 $(9.80,9.97,10.03,10.20)$：offset 为 9.80，理想步长仅为 $0.40/15$。（附录 B.1。）

实际 scale 和 offset 存 FP16，论文描述先舍入元数据再计算整数码。有限精度下，共同平移不再保证码完全不变；很大的共同水平也会增大 offset 的绝对舍入误差。组内范围恒等式与元数据精度须分别判断，不能把 offset 当作无限精度的免费通道。

## 2. 将量化器能表示的方向写成一个子空间

令 $u_j=\mathbf1_{\mathcal I_j}/\sqrt g$，即只在第 $j$ 组有非零元素的单位组指示向量。$U=[u_1,\ldots,u_M]$ 的列正交，组常数子空间及投影为

$$\mathcal S=\operatorname{span}(U),\qquad P_{\mathcal S}=UU^\top.$$

$P_{\mathcal S}y$ 将每组替换成其均值。减去它只改变共同水平，故

$$\operatorname{range}(y^{(j)})=\operatorname{range}([(I-P_{\mathcal S})y]^{(j)}).$$

论文称它为 range-null：在这个子空间里的分量不贡献组内范围。它既未被丢弃，也不是线性层权重的零空间；真实计算仍要保留这部分激活。（§3.1。）

设未中心化二阶矩为 $\Sigma=\mathbb E[xx^\top]$，校准估计为 $\widehat\Sigma=X_{\rm cal}^\top X_{\rm cal}/N$，其中 $X_{\rm cal}\in\mathbb R^{N\times d}$ 按行存 token。不减均值，因为持续的非零激活同样消耗表示能力。将特征值按 $\lambda_1\ge\cdots\ge\lambda_d$ 排列，取主特征向量 $V_k=[v_1,\ldots,v_k]$，$k\le M$。

从 $M$ 个组方向中选 $k$ 个组成 $U_k$。若构造 $RV_k=U_k$，则

$$x=V_ka+r\quad\Longrightarrow\quad Rx=U_ka+Rr,\qquad a=V_k^\top x.$$

每个主系数 $a_i$ 变为某组内的共同水平 $a_i/\sqrt g$。$V_k,R$ 离线固定，$a$ 随 token 变化；推理时直接旋转整个向量并量化，无需单独提取或保存 $a$。（§3.2。）

## 3. 谱对齐的最优究竟指什么

论文最大化送入选定目标方向的平均能量：

$$
\mathcal J_k(R)=\operatorname{tr}(U_k^\top R\Sigma R^\top U_k),\qquad
\max_{R^\top R=I}\mathcal J_k(R)=\sum_{i=1}^k\lambda_i.
$$

令 $B=R^\top U_k$，其列正交。$\mathcal J_k=\sum_i\lambda_i\gamma_i$，其中 $\gamma_i=\|B^\top v_i\|^2$ 满足 $0\le\gamma_i\le1$、$\sum_i\gamma_i=k$。最大值将这 $k$ 份权重分配给最大的特征值，因此由主子空间映射达到。这是 Ky Fan 原理的具体应用，不要求唯一旋转。（命题 1、附录 B.2。）

当 $k=M$ 时，它等价于最小化整个组常数子空间之外的能量；当 $k<M$ 时，只保证选定 $k$ 个目标方向的能量最优。使用估计主子空间时，最优性针对估计的经验统计，不能直接保证未见输入的总体最优。

剩余能量与范围有确定关系：取 $e=(I-P_{\mathcal S})y$，每组有 $\operatorname{range}(e^{(j)})^2\le2\|e^{(j)}\|^2$，故

$$\sum_j\operatorname{range}(y^{(j)})^2\le2\|(I-P_{\mathcal S})y\|^2.$$

这说明减小残差能量会压低一个范围上界；不证明每组范围、平均步长或实际模型损失都按相同比例下降。论文的 $s_{\rm H}(g)\sqrt{1-f_k}$ 步长预测还假定残差形状近似保持，其中 $f_k=\sum_{i\le k}\lambda_i/\operatorname{tr}\Sigma$、$s_{\rm H}$ 为配对 Hadamard 基线的实测平均步长。（§3.5、附录 C。）

[误差反馈联合设计](error-feedback-quantizer-design.md)也有旋转的解析最优，但它优化固定白噪声下的 trace；PrismQuant 优化进入量化器组常数方向的激活能量。两者的“最优”都必须带上各自目标。

## 4. 如何不用稠密在线旋转实现对齐

完整构造写成

$$R=H_gD\Pi G,\qquad G=I-WY^\top,\qquad W,Y\in\mathbb R^{d\times k}.$$

这里 $G$ 是正交对齐变换，与误差反馈页的下三角 $G$ 无关。构造与使用顺序如下。（§3.3、算法 1、附录 B.3–B.4。）

1. 从 $G_0=I$ 开始按主方向逐个处理。第 $i$ 步计算 $b_i=G_{i-1}v_i$，目标为第 $i$ 组首坐标 $e_{t_i}$。若尚未对齐，用 $h_i=(b_i-e_{t_i})/\|b_i-e_{t_i}\|$ 构成反射，并左乘更新 $G_i=(I-2h_ih_i^\top)G_{i-1}$；它将当前方向送到目标，并因正交性保留早先的坐标锚点。已对齐时令 $G_i=G_{i-1}$，最后取 $G=G_k$。
2. 将反射乘积收集成 $G=I-WY^\top$。对行 token 批次执行 $XG^\top=X-(XY)W^\top$，只需两次瘦矩阵乘法；全维激活仍完整保留。
3. 构造完 $G$ 后，在校准激活 $X_G=X_{\rm cal}G^\top$ 上统计每个坐标的平均平方幅值 $\varepsilon_j=N^{-1}\sum_t(X_G)_{tj}^2=[G\widehat\Sigma G^\top]_{jj}$。这是 Householder 后、排列/符号/Hadamard 前的坐标能量，不是原始 $\operatorname{diag}\widehat\Sigma$。$\Pi$ 保持已选锚点；若 $k<M$，先把低 $\varepsilon_j$ 坐标放入尚未使用的组首槽，再将其余坐标按 $\varepsilon_j$ 降序，贪心分配到当前剩余能量最小且尚有非首槽空位的组。$D$ 加固定符号。这是启发式排列，不另有范围最优保证。
4. 每组的归一化 Hadamard 将首坐标变成 $\pm\mathbf1/\sqrt g$，完成组常数对齐，并混合其余变化。这里使用二次幂大小的 Walsh–Hadamard 块，主配置 $g=128$；$g$ 整除 $d$ 只保证可以分组，不足以保证任意 $g$ 都能使用这套快速变换。

未使用首槽的低能量填充用于控制低秩消融的额外对齐收益，并非从范围最小化推出来。首坐标会被 Hadamard 送入常数方向；若把未选中的高能量坐标放进去，它也能被 offset 承载，使低 $k$ 配置额外获得未计入显式对齐方向数的收益。论文因此先用低能量填空，再对非首槽做组间平衡；两条规则服务的考虑不同。以二维 Hadamard 为例，$(a,b)$ 的组内范围平方为 $2b^2$，把高能量放首槽确实可能减小范围；当前规则主动限制这类额外收益，不保证任意输入上范围最佳。（§3.3、附录 B.3；二维式为教学展开。）

$G$ 为满秩正交矩阵；秩至多 $k$ 的是修正 $I-G$。总开销为每 token $O(dk+d\log g)$，因子存储为 $O(dk)$。减小 $k$ 降低在线修正成本，同时减少被显式对齐的方向。宽层用随机子空间迭代估计主方向，再另收集排列所需的坐标能量；校准遍历、特征向量误差和构造误差是不同事项。

## 5. 变换如何接入 Transformer

对消费激活的线性映射 $A$，$Ax=(AR^\top)(Rx)$。能否省去在线 $Rx$，取决于它前面的计算；一般等价条件见[正交旋转与量化](../theory/orthogonal-rotation-and-hadamard-quantization.md)。（§3.4、算法 1。）

| 位置 | 校准与变换 | 在线与量化边界 |
| --- | --- | --- |
| 残差流 $R_1$ | 汇集各层 attention-input RMSNorm 输出的二阶矩，所有层共用一套坐标；归一化增益先折叠，读/写残差的权重、embedding/head 配套修改 | 旋转可离线折叠；优化的是汇集目标，不是每层各自最优 |
| 门控 FFN down 输入 $R_4$ | 每层在 SiLU 与逐元素乘法之后校准 | 正交混合不能穿过门控，保留在线低秩修正与块 Hadamard，转置折入 down 权重 |
| Value $R_2$ | 每层汇集 token/KV head 统计，共享 head 内变换；head=group=128 时对齐一个方向 | Value 投影后变换，逆变换补入输出投影的相应 head 块；参考评测用 hook |
| RoPE 后 Q/K | 不增加额外旋转，$R_3=I$ | K 沿 token 轴每 32 个成组，V 沿 head 特征成组；K 当前残余块及 V 最近 32 token 保留高精度 |

down 输入还可折叠符号与排列：设 $T=D\Pi$，gate 分支仅改为 $\Pi A_{\rm gate}$，up 分支改为 $D\Pi A_{\rm up}$，直接得到 $h_T=Th$；SiLU 不与任意符号翻转交换，所以符号只放 up 分支。在线执行 $H_g(TGT^\top)h_T$。这一步与把整个正交变换强行穿过非线性不同。

固定源码的公开加载器保持浮点权重/cache，按 hook 顺序先 R4 再激活 QDQ；融合 R4 两核则另行输出 packed INT4 与 FP16 元数据，不由加载器自动启用。源码精确 fitter 显式构造 FP64 二阶矩，不能当作论文宽层随机子空间校准的同一入口。因子/符号配对、两核坐标和参考/融合量化边界见[实现页](../implementation/prismquant-structured-rotation-execution.md)。（`model.py`、`runtime.py`、`calibration.py`、`fused.py`。）

## 6. 分组、对齐秩与物理预算

每个激活组使用 4-bit 码、FP16 scale 和 FP16 offset，忽略对齐时平均成本为 $4+32/g$ bit/value。$g=128$ 时为 4.25 bit；减半组长会增加尺度分辨率，也把组常数方向数 $d/g$ 加倍，但元数据更多。增加 $k$ 不改变码与组元数据，却增加旋转因子和在线工作。（§3.5。）

同预算控制另定义扩展表示 $\widehat v=sq+z\mathbf1+B c$：$B$ 为共享、固定的 $m-1$ 个非恒定正交 Walsh 方向，每组额外保存 $m-1$ 个 FP16 系数 $c$，先将这部分单独表示，再量化剩余值。其总方向数为 $m$，预算为 $4+16(m+1)/g$ bit/value。$(g,m)=(128,1)$ 与 $(256,3)$ 因此都为 4.25 bit；后者的额外方向本身会改变范围，是通过新增系数单独表示，不能叫作原仿射量化器的 range-null 方向。

论文所测两个 Llama 的 activation-only 比较均由细组方案占优。这同时改变组长与额外方向数，评价二者的预算取舍，不能隔离证明某一个因素普遍更好。（附录 C，Extended-affine controls。）K/V 的分组轴和高精度残余使其实际平均位数还依赖上下文长度，不能将 W4A4KV4 直接算成所有状态恰好 4 bit。

## 7. 质量证据与性能证据分别支持什么

质量评测覆盖 Llama、Qwen 和 Mistral，旋转与 GPTQ 共用 128 条长度 2048 的 WikiText-2 训练序列；报告三种种子的结果。激活使用 $g=128$ 非对称 INT4，权重用 GPTQ；3B/Qwen/Mistral 权重按组量化，Llama-3.1-8B/70B 权重按输出通道量化。模型以 FP32 容器承载 BF16 checkpoint，质量路径不直接证明物理 INT4 性能。（§4、附录 A.1。）

作者报告 Llama-3.2-3B 全容量配置 WikiText-2 PPL 8.58、八任务平均准确率 61.23%。这里的 $k=\max$ 指各位置使用全部组槽：$k_{R_1}=d/g$、$k_{R_4,\ell}=d_{\rm ff,\ell}/g$，Value 则仍为 head 内的 $k_{R_2}=1$。这些数字依赖该量化配置与评测口径，不宜与采用其他格式、校准集或恢复训练的结果直接排序。（主质量表、算法 1。）

按算法 1 的标准配置，名义 $k=8$ 对应 $k_{R_1}=\min(8,d/g)$、$k_{R_4,\ell}=\min(8,d_{\rm ff,\ell}/g)$，Value 仍为 $k_{R_2}=1$；它不是要求每个位置都能对齐八个方向。

性能附录采用的核替换范围还要单独说明：在共享 QuaRot 整数后端中，只替换 MLP down 输入前的在线 $R_4$，$k=8$ 指这部分修正的秩。其行批次形式为 $U=XA$、$Z=XH_{\rm blk}-UB$，$A\in\mathbb R^{d\times8}$、$B\in\mathbb R^{8\times d}$，输出仍接共享量化器与 INT4 GEMM。该随机权重测速不能用标准配置公式补推为已验证整套 $R_1/R_2/R_4$ 谱校准的实际接入。（附录 D.1–D.2。）

在单张 A40、PyTorch 2.4.1/CUDA 12.4/Triton 3.0.0、2048-token 前缀、batch=1、128 步 decode 的 CUDA Graph 稳态中，8B 为 23.64 ms/token，相对匹配 FP16 的 28.83 得到 1.22 倍；3B 为 16.65，相对 FP16 的 15.04 则较慢。编译/Graph 捕获不计入稳态，重放元数据更新计入；Graph 与 eager 不跨模式算同一加速比。（附录 D，部署表与协议。）

该性能实验支持所测后端的执行成本，随机权重不支持模型质量；高容量质量配置也不能直接配上 $k=8$ 的性能数字。本项目未运行模型、内核或端到端评测，未逐格核验全部消融和扩展结果。

## 来源身份

- *PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers*，arXiv:2609.32429v2，`https://arxiv.org/abs/2609.32429v2`。
- `ForeverBlue816/PrismQuant`，commit `2590eae091dd94de6dd4684d4d5d5d26def22fdd`，`https://github.com/ForeverBlue816/PrismQuant/tree/2590eae091dd94de6dd4684d4d5d5d26def22fdd`。
