---
title: 低比特表示的设计空间：坐标、码本与例外预算
type: concept
tags:
  - weight-quantization
  - rotation
  - vector-quantization
  - sparsity
sources:
  - raw/papers/2026-10-20/eora
  - raw/papers/2026-10-20/apexquant
  - raw/papers/2026-10-20/fidelityq
  - raw/papers/2026-09-21/quip
  - raw/papers/2026-09-21/quip-sharp
  - raw/papers/2026-09-21/aqlm
  - raw/papers/2026-09-21/spqr
  - raw/papers/2026-09-21/squeezellm
  - raw/papers/2026-10-07/dbw
  - raw/repositories/2026-10-07/dbw
  - raw/papers/2026-10-07/stagq
  - raw/papers/2026-10-25/gsq
  - raw/papers/2026-11-19/fragcal-dc
  - raw/papers/2026-11-19/hz-ptq
  - raw/papers/2026-11-19/cos-vq
  - raw/papers/2026-11-19/rocob
updated: 2026-11-19
---

# 低比特表示的设计空间：坐标、码本与例外预算

低比特表示要在有限存储下保留模型质量，并让保存的参数能够有效参与推理。可选的手段不只有舍入：QuIP、QuIP#、AQLM、SpQR 和 SqueezeLLM 改变坐标、码本或例外预算；DBW 进一步改变主体因子的宽度；StagQ 则让同一份编码支持多个读取精度。本页比较这些选择改变了什么、付出什么代价，帮助判断哪些设计能够配合，哪些约束不能混用。

## 1. 将可优化变量分开

先考虑直接编码完整权重矩阵的表示。对权重 $W$，一种便于讨论的抽象是

$$\widehat W=\Phi^{-1}\big(\operatorname{Decode}(z;C,s)+R\big).$$

$\Phi$ 表示可能存在的可逆坐标或尺度变换，$z$ 为主体离散编码，$C,s$ 为码本及量化参数，$R$ 是在该表示空间中的稀疏修正。它是对前五种方法的整理，不表示它们都使用全部变量；没有变换时 $\Phi=I$，没有例外时 $R=0$。稀疏性依赖所选坐标：在旋转空间稀疏，不意味着恢复到原坐标后仍稀疏。

这不是覆盖所有表示的统一公式。DBW 编码的是两个因子，需共同选择因子宽度与位宽；StagQ 的各精度重建则必须来自同一编码的前缀，不能把每个精度的码字和尺度当作独立变量。两者分别在第 4、5 节展开。共同的比较顺序是先明确表示对象与共享约束，再计算误差、存储和执行成本：

```mermaid
flowchart LR
  A[原权重与使用需求] --> B[完整矩阵或因子表示]
  B --> C[坐标、宽度与主体编码]
  B --> D[例外与修正预算]
  H[单一精度或共享前缀约束] --> C
  H --> D
  C --> E[完整解码与输出误差]
  D --> E
  E --> F[模型质量与真实存储]
  E --> G[推理访存与计算代价]
```

| 方法 | 主要改变什么 | 随之需要考虑什么 |
| --- | --- | --- |
| [QuIP](../methods/quip.md) | 坐标与二阶反馈 | 变换后的量化误差与还原成本 |
| [QuIP#](../methods/quip-sharp.md) | 快速变换、格码本和微调变量 | 规则码本的表达能力与解码成本 |
| [AQLM](../methods/aqlm.md) | 可学习的加性码本与联合索引 | 主体误差、码本存储与访问成本 |
| [SpQR](../methods/spqr.md) | 小组、两级元数据与稀疏例外 | 局部适配收益及元数据、索引开销 |
| [SqueezeLLM](../methods/squeezellm.md) | 任务敏感性加权的代表值与例外 | 任务代理误差及非均匀解码成本 |
| [DBW](../methods/dbw.md) | 主体因子宽度与成对位宽 | 两侧因子总存储及两次矩阵乘成本 |
| [StagQ](../methods/stagq.md) | 多个精度共享编码与元数据 | 省下多份表示，同时限制各精度独立拟合 |

## 2. 不同目标会把预算投向不同位置

以层输出重构为目标，令 $W,\widehat W\in\mathbb R^{m\times d}$ 为原权重及近似权重，$E=\widehat W-W$，$X\in\mathbb R^{d\times n}$ 的每列为一个固定校准输入，$G=XX^{\mathsf T}$。则输出平方误差总和为

$$\|EX\|_F^2=\operatorname{tr}(EGE^{\mathsf T}).$$

$G$ 是输入的未中心化二阶乘积总和，不是默认取均值或中心化的协方差；非对角项保留通道间误差相互抵消或加强的影响。这是固定输入、线性输出下的恒等式，不能直接当作整个模型的任务损失。

SqueezeLLM 使用的任务敏感性目标则为 $\sum_i f_i e_i^2$：$e_i=\widehat w_i-w_i$ 是第 $i$ 个参数的误差，$f_i$ 是样本任务梯度平方的平均值，即经验 Fisher 矩阵的第 $i$ 个对角元。它忽略任务损失的一阶项，以经验 Fisher 近似 Hessian，再舍去跨参数交互；这些近似不由模型已训练自动保证。两种目标对“重要”的定义不同，不能仅凭都用了二阶信息就合并。（SqueezeLLM v4，Methodology。）

由此得到三个推论：

1. 相同权重 MSE，不保证相同层输出误差或任务质量。
2. 校准集改变后，输入相关性或任务梯度改变，码本与例外选择也可能改变。
3. 单层目标降低不等于整模型误差降低，所以 QuIP#、AQLM 另有块级或全模型微调；这种收益不能全部归功于码本形状。

这些是由各方法目标整理出的分析，不是跨模型实验证明。具体推导见 [层重构](../theory/layer-reconstruction-second-order-compensation.md) 与 [码本距离](../theory/codebook-quantization-and-bit-budget.md)。

[GSQ](../methods/gsq.md)在普通分组标量网格内训练每个权重的候选偏好与尺度，说明表示集合相同也可能因离散优化不同而得到不同质量。其软训练前向、无噪声硬导出和最后的尺度恢复应分别计入效果；[Beyond 4 bits](../methods/beyond-4-bits.md)则比较表示、校准与恢复数据的共同影响。两篇的局部配置不能直接拼成标量/向量表示的普遍优劣定理。（GSQ v2 §3–4。）

[FidelityQ](../methods/fidelityq.md)在两位标量家族内拟合每行四个镜像值，再精确转换成两个符号平面和行幅度。它用表示约束换取规则的两路算术解码，并在固定码后按预测分歧选数据、训练幅值。转换无额外实数表示误差不等于模型无损；表示拟合、顺序补偿、恢复预算与 W2A16 实际内核各自承担不同部分。（FidelityQ v1 §3、附录算法与部署。）

## 3. 例外保留本质上是一次局部预算分配

在第 1 节的直接编码表示中，给定候选例外集合 $S$，应比较“允许保留 $S$ 后重新优化主体”的误差与原误差，而不是只按原始权重大小排序。以存储为预算的问题可写成

$$\min_{S,C,z,\Phi}\mathcal E(\widehat W)
\quad\text{s.t.}\quad
B_{\rm codes}+B_{\rm metadata}+B_{\rm exceptions}+B_{\rm transform}\le B.$$

例外可能带来两重收益：保护自身、释放主体网格或码本的容量。SpQR 排除某权重后重新拟合组统计，SqueezeLLM 将尾部和敏感值移出共享代表值竞争，都体现了后者。

各例外收益通常不独立相加：移走第一个极值后，第二个值对范围的作用可能改变；若主体重新优化，误差也重新分布。因此简单按“单点收益/bit”排序只是启发式，不应冒充全局最优 knapsack 解。分配对象由整层细化到零散权重后，索引和非规则执行成本也增加，见 [混合精度分配](../theory/mixed-precision-allocation.md)。

## 4. 主体也可以改变因子宽度

前面的坐标变换、码本和例外都围绕主体表示工作；[DBW](../methods/dbw.md)增加另一种选择：用两个可训练因子替换整个主权重，每对分量的正位宽控制量化网格，0 bit 减少两次矩阵乘共享的中间宽度。它不是可逆坐标变换，也不是量化主体之外另加一个低秩残差。相同的原矩阵 bpw 可以对应不同因子宽度/位宽组合，必须按两侧因子元素数共同计费。（DBW v1 §2.2–2.3。）

SVD 只初始化因子；训练和量化后的方向不必保持相互正交，保留 $r$ 对分量只保证有效矩阵秩不超过 $r$。因此不能把最佳截断 SVD 的解析结论直接推广到学习后表示。该方法页进一步区分理想载荷、word packing 与每次前向的浮点恢复，避免从“低秩+低 bit”直接推算完整速度。

## 5. 多精度前缀使主体与例外一起承担约束

[StagQ](../methods/stagq.md)保存两位基础码和后续细化位平面，读取更多位平面即可得到更高精度。各精度共用一对组参数，由它推导当前步长与原点，再按“整数码乘步长加原点”恢复权重；新增位平面不新增一份组尺度。这限制了各精度独立拟合网格的自由度，也降低了小组的元数据成本。保存格式与运行时的重打包、逐组查表仍需分别计费。（StagQ v1 §2–3、附录 G。）

该方法先在拟合前保护极值：将这些值向内截断后重拟合主体，让组内其他值获得更细的网格；再在拟合后保护两位重构的残差，补回固定网格留下的损失。保护位置对所有精度固定，后续位平面不再修改这些位置。因此读取更高精度时仍需保留保护记录，并使用方法页定义的固定保护值，不能把同一份两位残差直接加到已细化主体上。这将第 3 节“保护自身与释放主体容量”的区别扩展到一个主体服务多个精度的情况。（StagQ v1 式 (4)、§3.5–3.6。）

## 6. 为什么这些选择不能随意叠加

随机旋转会扩散原坐标中的离群值，也会扩散原有稀疏例外；原坐标选出的稀疏结构未必能在旋转后廉价执行。加性码本可以降低主体误差，但大码本增加缓存压力；稀疏保留可能缩小所需码本，又增加索引、归约和访存。更多连续微调变量提高适配能力，同时可能离开最初正交或固定码本理论的条件。

DBW 与 StagQ 还改变了比较的前提：前者把存储对象换成两侧因子，原矩阵的平均位宽不能直接充当因子位宽；后者让多个精度共享表示，分别优化各精度得到的解不一定满足前缀约束。因此，比较压缩率前要先对齐保存对象，比较质量前要明确是服务一个精度还是多个精度。

因此“把 QuIP#、AQLM、SpQR 的优点全部组合”不是已经验证的方法。一个具体可检验的问题是：在相同总字节预算下，给主体增加一个小码本与增加少量高精度例外，哪种在目标 workload 中更合算？要同时观察模型质量、码本访问、稀疏密度与行分布，不能仅看局部权重误差。

### 6.1 主体可截断，不代表补偿也适合每个精度

[ApexQuant](../methods/apexquant.md)每级保存残差增量、旧级不回改；[EoRA](../methods/eora.md)则针对固定主体和输入统计求低秩补偿。两者可以在代数上组合，但主体前缀、补偿最优性和完整层的切换条件必须分别判断。以下为依据这两种机制整理的教学组合，不是作者实现或模型实验。

设同一编码的一级、二级主体解码为 $W_1,W_2\in\mathbb R^{m\times d}$，且 $W_2=W_1+\Delta_2$。固定原权重 $W$、输入 Gram $G=FF^\top\succeq0$ 和秩预算 $r$，针对二级拟合

$$C_2\in\arg\min_{\operatorname{rank}(C)\le r}\|(W-W_2-C)F\|_F^2.$$

如果一级也使用同一 $C_2$，令 $E_2=W-W_2-C_2$，则

$$E_1=W-W_1-C_2=E_2+\Delta_2,$$
$$\|E_1F\|_F^2=\|E_2F\|_F^2+\|\Delta_2F\|_F^2+2\langle E_2F,\Delta_2F\rangle_F.$$

这里 $\langle A,B\rangle_F=\operatorname{tr}(A^\top B)$。交叉项可能抵消或增强误差，因此二级最佳补偿不保证对一级最佳。一个充分例外是 $\Delta_2F=0$：新增主体增量不影响这份输入度量，两级的补偿目标相同；它不代表未观测输入上也相同。

取二维教学反例 $G=I,r=1$，二级残差 $W-W_2=\operatorname{diag}(0,1)$、新增主体 $\Delta_2=\operatorname{diag}(2,0)$。二级最优 $C_2=\operatorname{diag}(0,1)$，误差为 0；一级沿用它时误差平方为 4，而一级自己的最佳补偿为 $C_1=\operatorname{diag}(2,0)$，误差平方为 1。这些是假设的矩阵，用于否定普遍最优性，不是实际 ApexQuant 码字或收益报告。

共享旁路不改变主体的旧索引和尺度，仍可读取同一 ApexQuant 编码的不同前缀，再加公共 $C_2$。若 $C_2=B_2A_2$，以 $p$ bit 因子保存，旁路载荷约为 $pr(m+d)$ bit，只需存一份，但各请求仍要执行旁路。若每级独立拟合 $C_i$，完整层切换还须同时选择对应的 $A_i,B_i$，记录级别映射、秩、精度与坐标；不能仅截主体码就宣称完整层已切换，也不能无依据按公共一份旁路计费。各级之间的完整权重差包含 $\Delta_2+C_2-C_1$，独立旁路一般没有嵌套保证。

本例刻意固定相同 $G$，仅改变主体就足以改变最优补偿；真实模型切换精度还可能改变上游输入统计、因子舍入和后续非线性。组合后应重新判断受影响的目标与成本，不能从两种方法分别成立的局部性质推出整网质量单调改善。

## 7. 怎样检验一个新组合

先固定模型、校准输入和质量评测协议，再以实际保存字节比较候选。分别关闭坐标变换、额外码本、例外、微调，区分收益来源；各消融如果改变文件大小，应另设相同预算的比较。

执行上先验证完整解码一致性，尤其是尺度、码字和稀疏修正是否重复相加；再区分 batch 1 decode、prefill 和批处理。查表或稀疏分支的微基准不能代替整段生成或服务收益。质量与服务指标由 [模型质量评测](../implementation/model-quality-evaluation.md) 和 [服务性能评测](../implementation/serving-performance-evaluation.md) 承接。

这里给出的是后续研究的可检验设计，不报告已经执行组合实验。

## 8. 两位重建误差降了但任务没恢复时怎样排查

先保存浮点参考、实际打包并还原的 W2 主体和无旁路的任务结果。选三批彼此独立的输入用于拟合、选配置和最终测试。在后两批分别保留通用与目标域样本，样本格式、有效 token 计数、评测模板和打分规则一致。记录浮点正确的题有多少在量化后做错，以及是否同时损害未参与校准的控制任务。若能测部署后端，先确认实际解码、尺度和旁路和参考计算一致；已有的[误差诊断](../implementation/quantization-error-diagnosis.md)给出对应检查点。

沿用第 2 节的列输入约定。对各候选的权重残差 $E=W-Q$，在共同的固定输入 $X_\ast$ 上测 $\|EX_\ast\|_F^2/N_\ast$，用于比较局部权重影响。ROCOB 页的行输入记号把这一乘法转置。再用完整量化模型和教师比较预测 KL，两边给定同一外部输入和参考回答前缀，允许各层内部状态随权重变化。任务分数走真实部署的生成或选项打分流程。逐层评分下降却整模型无收益，有可能是敏感方向被漏计、不同层误差相互作用，或任务预测跨过了决策边界。记录每个实验只改变的变量，沿下列顺序定位。

| 对照 | 怎样解释结果 |
| --- | --- |
| **只换用于量化的校准数据。** 固定量化层范围、W2 表示与存储、量化器、迭代数和成对种子，按有效 token 等量比较通用集与通用＋目标集。两边先测无旁路主体。若码本值随校准学习，这一比较衡量整套配方。要单看输入覆盖，可补一轮锁定码本值的对照，并以同格式的异域题区分题型与任务域。 | 目标域保留集和独立任务都改善时，先处理覆盖。各用各自数据打印的 loss 无法区分产物变化和样本更易重构。[FragCal-DC](../methods/fragcal-dc.md) 给出这种分歧实例，独立划分和过滤后体量的条件见[校准与范围](../theory/calibration-and-range-selection.md)。 |
| **先比较目标，再比较搜索或表示。** 给同一批候选重打分，按层 MSE 和输出敏感目标各选产物，独立测其 KL 和任务分数。另用同一目标、起点和码本比较仅调尺度与索引/尺度联合搜索。换码本时，固定量化范围，按实际总字节配平，计入尺度、码本、未量化层和任何旁路。实耗无法完全配平时，注明共同部署上限和各自实耗。 | 输出敏感目标若改善保留集 KL 和任务，优先改变误差度量。[H_Z-PTQ](../methods/hz-ptq.md) 的相关性和质量来自指定 W4 实验，W2 可用[单层代理检验](../theory/curvature-weighted-quantization-error.md)定位近似在哪一步失效。精修尺度效果弱而联合选码有效，说明同一表示仍有搜索空间。[CoS-VQ](../methods/cos-vq.md) 的单组验收只保证固定输入的重建。 |
| **固定同一已导出的 W2 主体，比较旁路方向。** 用同一校准回放、同一因子精度、同一预算和相同的逐投影总秩，比较权重 SVD、纯激活加权 PAC 与用少量 OGC 代替部分 PAC。换补偿校准集时同样保持主体固定。 | 同一主体下若激活加权只改善拟合域，检查目标保留集的二阶矩和残差能量落在哪些方向。[ROCOB](../methods/rocob.md) 的 OGC 能补 PAC 留下的权重残差，等预算下替换 PAC 是否有益由所运行的输入与任务决定。 |
| **再在层间移动秩。** 先定 PAC/OGC 规则和模块范围，只变 PAC 增量分配。基线统一秩与 GSEM 类分配使用同一新增参数上限，同时报告实际用量、存储和执行成本。 | 每阶成本是 $d_i+d_o$，同总秩可能花不同参数。共同上限回答实际部署选择。若要区别秩的位置和总量带来的效果，用两边都能达到的相同实耗复核。若谱能量提高而任务未改善，按目标回放检查统计与代价。 |

**区分打分和漏解。** 取一个足够小的代表组，固定外组状态与共同输入。对同一有限池和合法尺度枚举，按实际还原值计算该轮的原目标，例如 CoS-VQ 的层输出重建误差 $F$，同时记录代理的最优候选。若求解器给出的候选达不到当前代理最优分数，查区间与尺度舍入。若代理选出的候选实际误差高于同池枚举所得的最低误差，检查上界或曲率近似。若有改善的提议没提交，核对保存格式及接受阈值。扩大池后才见到好码，说明原池限制了搜索。只有在明确列完该小组的可行编码后，才能把这个小组的失败归到相应表示约束。在共同参考上继续验证若干候选。若整模型 KL 降而任务无改善，可看同题正确答案相对最强干扰项的分差和浮点正确转量化错误的题。

**比较新旧主体的恢复难度。** 换成 $Q'$ 后，残差变成 $W-Q'$。用同一套补偿 token 分别让 $Q$、$Q'$ 无旁路回放，收各自的 Gram 并重拟合同预算旁路。两边都报告无旁路和有旁路的结果，以同一 $X_\ast$ 评局部残差，以独立任务评整网。局部验证用载入的因子在相同参考精度组成 $C$，测 $\|(W-Q-C)X_\ast\|_F^2/N_\ast$。设备的中间舍入或累加顺序另用实际旁路输出核对。

若要区分差异来自 $W-Q'$ 还是回放分布，补一个两边都用同一 $H$ 拟合的对照。对同一已定的线性残差 $D=W-Q-C$，从补偿校准到目标域的局部误差变化等于 $\operatorname{tr}(D(H_{\rm target}-H_{\rm cal})D^\top)$，其中两份 $H$ 都是按有效 token 取平均的未中心化 Gram。可用两批输入的固定残差前向分别测量，无需显式存两个 Gram。

**给图文任务保留足够的证据。** 固定视觉塔、投影器、语言层的量化范围、图像预处理和问题模板。对能用转录保留解题证据的题，以原图版本测读字和推理，再用人工转录版本测试推理。转录需保留必要的版面关系且不提供推理结论。两种版本各用自己的浮点模型结果作参照。如果只有原图版本在 W2 明显掉分，接着核对视觉塔、投影或语言层消费视觉 token 的环节。层重建的 mask 可覆盖视觉、提示和回答位置，预测 KL 则按相同的有效回答预测位置归约。回答梯度仍能回到参与预测的视觉位置。H_Z-PTQ 的按位置平均统计未验证如何对齐不同图像网格和变长输入。纯文本校准和 SpinQuant 的两位 PPL 只提供待测假设。

在选择集上按同预算的目标任务增益和可接受的控制任务变化选配置，再用独立测试确认。上述是从局部数学与作者对照整理的诊断，尚无针对该两位图文场景的模型实验。

## 来源身份

- *When Calibration Data Matter in Sub-4-Bit Language Model Quantization*，arXiv:2611.11079v1，`https://arxiv.org/abs/2611.11079v1`。§5–6 的工作点与代理/任务对照。
- *A Unified Hessian-Guided Framework for Post-Training Quantization*，arXiv:2610.40345v1，`https://arxiv.org/abs/2610.40345v1`。§3–4 的输出 Fisher 与量化设置。
- *Coordinated Shared-Scale Vector Quantization for Large Language Models*，arXiv:2610.37336v1，`https://arxiv.org/abs/2610.37336v1`。§3–5 固定码本的联合搜索及同起点消融。
- *ROCOB: Dual-Manifold Alignment with Optimal Budgeting for Training-Free PTQ Recovery*，ACL Anthology 2026.aacl-long.158，`https://aclanthology.org/2026.aacl-long.158/`。§3、附录 B、G–H 的固定主体、移位与秩预算。

- *EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation*，arXiv:2410.21271v6，§2–3 的固定主体/输入加权低秩问题；`https://arxiv.org/abs/2410.21271v6`。
- *ApexQuant: Data-Free Elastic Quantization by Residual Re-Isotropization*，arXiv:2610.07904v1，Theory、Elastic inference 的逐级增量与前缀；`https://arxiv.org/abs/2610.07904v1`。第 6.1 节为组合教学推导，未验证模型或部署收益。

- *FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization*，arXiv:2610.14934v1，`https://arxiv.org/abs/2610.14934v1`。

- QuIP: 2-Bit Quantization of Large Language Models With Guarantees（`https://arxiv.org/abs/2307.13304v2`），arXiv:2307.13304v2；坐标处理、谱界及有限网格边界。
- Differentiable Bit-Widths: Co-optimizing Pruning and Quantization via SVD for Ultra-Efficient LLM Compression（`https://arxiv.org/abs/2610.06026v1`），`arXiv:2610.06026v1`；主体因子宽度、成对位宽与两阶段执行。
- MMAI-Laboratory/DBW（`https://github.com/MMAI-Laboratory/DBW/tree/a45f26e1d153ab6bc64dd27d056a3710a33f2e7a`），`a45f26e1d153ab6bc64dd27d056a3710a33f2e7a`；`real_dbw.py::get_uv/forward` 的因子恢复与方向归一化。
- StagQ: Constraint-Driven Multi-Precision Weight Quantization for LLMs（`https://arxiv.org/abs/2610.05977v1`），`arXiv:2610.05977v1`；共享 pair 的前缀主体、两阶段 guard 与固定 side record。
- QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks（`https://arxiv.org/abs/2402.04396v2`），arXiv:2402.04396v2；RHT、E8P 与微调。
- Extreme Compression of Large Language Models via Additive Quantization（`https://arxiv.org/abs/2401.06118v4`），arXiv:2401.06118v4；联合索引、码本优化和存储。
- SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression（`https://arxiv.org/abs/2306.03078v1`），arXiv:2306.03078v1；小组元数据、动态敏感性与例外。
- SqueezeLLM: Dense-and-Sparse Quantization（`https://arxiv.org/abs/2306.07629v4`），arXiv:2306.07629v4；任务敏感性与主体/例外分工。

- GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling（`https://arxiv.org/abs/2604.18556v2`），arXiv:2604.18556v2；候选选码优化与最终标量表示的区别。
