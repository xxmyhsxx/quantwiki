---
title: RoleQ：按功能单元分配尺度与三值补偿预算
type: method
tags:
  - weight-quantization
  - granularity
  - mixed-precision
  - reconstruction
sources:
  - raw/papers/2026-10-20/roleq
updated: 2026-10-28
---

# RoleQ：按功能单元分配尺度与三值补偿预算

RoleQ 将权重量化尺度放在 Transformer 的功能单元上：读取残差流的向量按输出单元缩放，写回残差流的向量按输入单元缩放。RoleQ-T 再将这条规则用于三值转换，结合旋转、GPTQ、可选尺度蒸馏和稀疏第二三值平面。它关注极低位表示与知识保留，不能把无需数据的尺度轴规则误读成整套转换无需校准或训练。

本页依据 arXiv:2610.21808v1 的 Method、代表实验、拟合/平面/位预算与旋转附录。未取得本地作者实现，未运行转换、模型或设备性能；论文也明确只报告存储与质量，没有自己的推理速度和能耗测量。

## 1. 读向量和写向量为什么采用不同尺度轴

固定 $W\in\mathbb R^{m\times d}$ 为 `[out,in]` 布局。Q/K/V、gate/up 每一行从共享残差流读出一个单元；O/down 每一列把一个单元的贡献写回残差流。以三值码矩阵 $T$ 表示时，

$$\widehat W_{\rm reader}=\operatorname{diag}(a)T,\qquad
\widehat W_{\rm writer}=T\operatorname{diag}(a).$$

尺度保留每个单元的幅度，码近似其方向。反过来按残差坐标共享尺度，会将不同单元在同一坐标上的值绑在一起。教学 writer 例 $W=\begin{pmatrix}100&1\\100&-1\end{pmatrix}$，每列尺度 100、1 能精确表达两列三值方向；每行共用一个尺度时，大量级与小量级竞争同一网格。例子说明可能的原因，不是所有矩阵按功能轴都更好的证明。（Role-Aligned Scales；例子为整理者构造。）

残差旋转 $R$ 将 reader 改为 $WR^\top$、writer 改为 $RW$，混合残差坐标，却保留每个读行/写列的向量身份与范数。论文的优势证据限于旋转坐标，未旋转对照并不支持同样的普遍排序；R4 还会混合 down 的单元轴，影响优势幅度。因此这是有结构解释和实验条件的规则，不是无条件最优轴定理。（Rotations；附录 Placement Controls、Rotation Details。）

推理时 reader 先算 $Tx$ 再乘输出尺度，writer 先算 $a\odot x$ 再做三值矩阵乘；三值内积可加、减或跳过，但外侧仍有尺度乘法。逻辑缩放轴不要求权重物理转置，实际打包与 kernel 需另核。

## 2. 精确三值拟合解决的是一个向量问题

对非零向量 $w$，将其近似为 $at$，$t_i\in\{-1,0,1\}$。给定非空支持 S，非零码取原值符号，最佳尺度及误差为

$$a^*(S)=\frac{\sum_{i\in S}|w_i|}{|S|},\qquad
\min\|w-at\|^2=\|w\|^2-\frac{(\sum_{i\in S}|w_i|)^2}{|S|}.$$

固定支持大小时选最大的绝对值最有利，所以排序后扫描全部非空前缀，最大化后一项即可。例 $w=(3,1,0.2)$ 的三个前缀收益为 9、8、5.88，故只留 3，尺度 3，误差 1.04；它比“凡非零都保留”更好。该精确性只属于这个欧氏向量问题。（Ternary GPTQ；附录 Derivations。）

## 3. GPTQ 的列扫描为何要分两种处理

令 $H=\mathbb E[xx^\top]$ 为当前层输入的未中心化二阶矩，重构目标为

$$\operatorname{tr}[(W-\widehat W)H(W-\widehat W)^\top].$$

H 由旋转模型的逐层输入收集，前序层可以已经量化；它不是任务损失的完整 Hessian。GPTQ 沿输入坐标量化并将误差补偿到尚未量化的坐标。若 F 是包含当前列的未量化输入集合，writer 当前整列已经接收之前补偿，单步目标是该列欧氏误差除以共同标量 $[H_F^{-1}]_{jj}$，故可对该补偿后向量联合精确拟合尺度和三值码。

reader 的尺度跨整行，而扫描每次只决定该行的一个坐标。中途重新搜整行支持会推翻已定代码，因此先以向量拟合初始化行尺度，固定网格扫描。完成后固定整行代码 t，对**原始待重构的旋转权重行 w**作 H 加权尺度 refit：

$$a^*=\frac{t^\top Hw}{t^\top Ht}.$$

分母为正且允许该尺度时，这是固定码二次目标的最优解；零码或退化方向需单独处理，本文不据公式猜作者实现的保护。w 不是扫描中被反复补偿的工作副本。refit 改变整行恢复值，但不重跑已经结束的 GPTQ 补偿；它是针对最终固定码目标的独立后处理，原扫描尺度仍是同一问题的可行比较点。其误差不增不能推出跨层任务误差不增。（附录 Solver Settings、Derivations。）

精确向量步、固定码精确 refit 与整个 GPTQ 贪心扫描是三个层次。双平面 reader 可将两尺度联求成每行 $2\times2$ 系统；writer 的尺度跨输入列受 H 耦合，不可用逐列独立 refit 代替全局耦合。

## 4. 蒸馏与第二平面分别恢复什么

尺度蒸馏冻结所有代码，只训练 log-scale 与重新引入的 norm gains，以教师 next-token 分布的 KL 为目标。论文使用 RedPajama 的 $400\times8$ 个长度 512 窗口，教师最终隐藏状态预存后用冻结 head 转 logits；轴规则无需数据不代表这个阶段无需数据。旋转目标、校准重构和教师 KL 也不是同一个目标。（Scale Distillation 与附录协议。）

额外精度按完整 reader 行或 writer 列分配第二三值平面：$\widehat w_u=a_1t_1+a_2t_2$，最多九种和，执行为两路三值计算再相加。先对逐权重敏感性求单元总分

$$F_i=\frac1N\sum_n(\partial\mathcal L_n/\partial w_i)^2,\qquad
S_u=\sum_{i\in u}F_i\delta_i^2,$$

其中 $\mathcal L_n$ 是一个 item 目标 token 的平均 NLL，prompt 只作上下文；$\delta$ 是一平面精确向量拟合的残差。梯度先按该 item 的目标 token 平均，再平方和跨 item 平均，不等于逐 token 梯度平方平均，也不是 GPTQ 的输入 Gram。

Fisher 决定哪些单元取得第二平面，残差重构决定其实际代码和尺度。reader 选中行表示只向相应输出单元加第二路；writer 选中列表示第二路消费这些输入通道并写向全部输出。它不是逐元素 top-k，也不是对所有矩阵全部加一份稠密平面。Fisher 分数只是损失敏感代理，不是精确可恢复收益；text/knowledge item 和旋转基底改变排名。完整协议还丢弃选中比例低于 2% 的 `(layer,kind)` 单元格，最终预算可偏离名义目标。（Fisher-Placed Sparse Secondary Planes；附录 Probe Protocol。）

## 5. 1.59 bpw 不等于物理上每个权重占 1.59 bit

论文的 resident bpw 按 $\log_2 3$ 加解码必需的尺度、norm、平面成员等**信息率**计数，但明确不收 packing 开销。d=4096 时单尺度项是 $16/4096\approx0.0039$ bit/value；加其余元数据后一平面约 1.590。五个 trit 打一个字节，码本身已经是 1.6 bit/value；若直接用 2-bit 容器则为 2，二者还要加元数据。不能把论文信息率直接乘参数数当作实际文件或设备载荷。

embedding/head 保持 FP16，另计全模型预算；可折叠或可由 seed 再生的旋转不按稠密矩阵收费，在线 R4/所需符号仍有执行与存储契约。比较整数网格也要同口径，例如 15-level 对称网格的信息码长是 $\log_2 15$，物理 INT4 码仍需 4 bit。（附录 Nomenclature and Bit Accounting；预算原则见[码本与物理位预算](../theory/codebook-quantization-and-bit-budget.md)。）

## 6. 作者结果与未核范围

代表 Qwen3-8B-Base 结果：一平面 PTQ 的 WikiText2 PPL/MMLU 为 22.42/33.32，尺度蒸馏后 11.33/47.59；加 text-Fisher 平面后约 2.157 信息 bpw，蒸馏后为 9.30/62.75，FP16 参考为 6.99/76.82。它同时改变表示预算和恢复阶段，不能只归因于尺度轴。轴比较表另固定随机 Hadamard、solver/数据和阶段，避免把配方收益塞给 placement。（Experiments，Ternary Conversion Recipe 与 Placement 表。）

作者覆盖 Qwen3 0.6B–14B、所选 Llama 8B 和若干 Base/后训练检查点，质量含 PPL、七任务 zero-shot 与五样本 MMLU。2-bpw Llama 比较中 trellis 码仍更强，未评估长推理生成；Fisher 大模型探测还需 H200，不宜将全部配方成本统一写成 A100 小时。附录 Slots 对 R2 的 W_V/W_O 行列描述与主文 `[out,in]` 约定不一致，本页的读写公式使用主文约定，具体 R2 存储接入保留未核。

与 [EoRA](eora.md) 的固定低秩旁路、[DecDEC](decdec.md) 的动态主存残差不同，RoleQ 的额外预算仍留在少数功能单元的三值表示中；这些方法的精确局部目标、选择代理和最终任务效果要分别判断。

## 来源身份

- *RoleQ: Role-Aligned Scales for Converting Language Models to Ternary*，arXiv:2610.21808v1，`https://arxiv.org/abs/2610.21808v1`。
