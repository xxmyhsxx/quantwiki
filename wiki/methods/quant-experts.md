---
title: Quant Experts：共享与按 token 路由的低秩误差补偿
type: method
tags:
  - ptq
  - vlm
  - low-rank
sources:
  - raw/papers/2026-10-20/quant-experts
updated: 2026-10-27
---

# Quant Experts：共享与按 token 路由的低秩误差补偿

Quant Experts 为量化线性层增加两种补偿：所有 token 共用一个低秩分支，每个 token 再按输入选择一个路由低秩分支。离线先分析重要通道的出现频率和共现关系，再为不同通道模式构造补偿；推理时主体量化权重固定，补偿随 token 变化。它把单份固定低秩近似扩展为多份候选近似，代价是保存全部专家并执行路由。

本页依据 arXiv:2602.24059v1 的 Observation、Method、附录 Shared Expert / Refinement 及实验设置。归档还含 CVPR 2026 正式 PDF 和补充材料，但本轮未逐项比较版本差异，不将 arXiv TeX 自动视为正式版实现规范；没有核实完整可执行实现，也未运行模型或硬件实验。

## 1. 从通道出现规律到两类专家

采用列 token $x_t\in\mathbb R^C$、权重 $W\in\mathbb R^{O\times C}$。对每个 token 计算

$$w_c=\frac1O\sum_o|W_{oc}|,\qquad\mathcal A_t=\operatorname{TopK}_c(|x_{tc}|w_c).$$

这衡量的是激活和权重列幅度的组合，不是回答损失梯度。对所有校准 token 的 $\mathcal A_t$ 计数，频率最高的 $k$ 个通道构成共享组；随后 $N_rk$ 个构成候选路由组。论文称前者 token-independent，只表示其在校准集频繁出现，不是统计独立性或所有 token 都激活的证明。

路由组还需划分：建立“token 是否把某通道列入重要集合”的二值表，以归一化点互信息 NPMI 衡量两个通道在同一 token 中共同重要的程度，再用谱聚类分为 $N_r$ 组。分组对象是**输入通道**，不是把视觉和文字 token 各自绑定一个专家；同一模态内也可选择不同专家。（Observation 式 impt1–2、Method 的 Channel Dependence Partitioning / Building Routed Experts。）

整个准备与执行顺序为：统计通道 → 构建共享补偿 → 取得剩余残差 → 构建路由补偿与路由器 → 可选逐层优化 → 固定参数推理。

## 2. 共享分支先承担什么误差

附录 Shared Expert 的伪代码先把共享重要列从主体中移走，再量化：

$$W_q=Q\bigl(W\operatorname{diag}(1-\mathbf1_{\mathcal C_s})\bigr),\qquad E_q=W-W_q.$$

因此 $E_q$ 不只含普通舍入残差，也含被移走列的原始贡献。共享专家 $A_SB_S$ 近似该残差，剩余项为

$$E_S=E_q-A_SB_S.$$

低秩截断不保证把共享列精确恢复。论文同时借助通道缩放平衡激活与权重范围，不能把“免于主体直接量化”理解为仍另存这些列的完整高精度副本。

### 白化 SVD 为什么与输出误差有关

下面用统一坐标说明原理，区别于逐行复述附录。令校准输入 $X\in\mathbb R^{C\times T}$，$XX^\mathsf T=SS^\mathsf T$，则

$$\|(E-AB)X\|_F^2=\|(E-AB)S\|_F^2.$$

若 $S$ 可逆，对 $ES$ 截断 SVD 得 $U_r\Sigma_rV_r^\mathsf T$，可取

$$A=U_r\Sigma_r,\qquad B=V_r^\mathsf TS^{-1}.$$

直接对 $E$ 做 SVD 只优化权重 Frobenius 误差；上述变换让校准输入中的方向和相关性参与目标。奇异统计矩阵需要额外处理，不能默认总能直接求逆。参见 [EoRA 的激活加权近似](eora.md)。

原附录另引入通道缩放 $\Omega$，但正文的 $T\times C$ 输入与伪代码中的通道左乘布局并不统一；路由算法也出现未在其输入中展开的 $S^{-1}$。这些公式足以解释构造意图，尚不足以作为逐行可执行规格，本页不自行补齐后声称已复现。

## 3. 路由专家近似完整残差，重点各有不同

每个专家通过列权重提高某通道组在重建中的影响，再对加权的**完整** $E_S$ 做低秩近似。它不是只保留组内输入列，推理仍接收完整 $x$。记第 $e$ 个近似为 $A_eB_e$，对应剩余残差

$$F_e=E_S-A_eB_e.$$

解析初始化使用残差列的绝对均值：

$$R_{ec}=\frac1O\sum_o|(F_e)_{oc}|,\qquad\ell_e(x)=\sum_cR_{ec}|x_c|,\qquad e^*=\arg\min_e\ell_e(x).$$

本页把路由矩阵统一写成 $N_r\times C$，避免论文不同式子中的转置混用。由三角不等式可得

$$\frac1O\|F_ex\|_1\leq\ell_e(x).$$

这是整理者对代理含义的推导：路由器以廉价的上界估计选择专家，忽略权重和输入符号带来的抵消。上界最小不保证真实误差最小。以 $R_1=[0.1,0.5]$、$R_2=[0.4,0.2]$、$x=[2,-1]$ 为例，分数为 $0.7$ 与 $1.0$，选择专家 1；没有实际残差矩阵便不能推断两者真实输出误差。

理想的同输入权重补偿写成

$$\hat y=W_qx+A_S(B_Sx)+A_{e^*}(B_{e^*}x).$$

共享分支总执行，路由分支只执行一个。若主分支还量化激活，$Q_a(x)-x$ 会产生额外误差，该权重残差等式不能自动消除它。本轮未由完整实现确认补偿分支输入 dtype、是否复用高精度激活以及相关缓存生命周期，不宣称无需保存高精度输入。

## 4. 可选 refinement 会改变路由器

解析构造后可进行逐层优化，只训练路由专家和 router，量化主体与共享专家冻结。按单个 token 写，令 $y_{\rm fp}(x)$ 为浮点参考输出，$\hat y_e(x)$ 为含第 $e$ 个路由专家补偿的候选输出，$d_e(x)=\|\hat y_e(x)-y_{\rm fp}(x)\|_1$ 沿输出通道求和。回归项取 $\min_e d_e$，更新实际最佳专家；分类项用 KL 将路由预测分布对齐到由负重建误差构成的目标分布：

$$P=\operatorname{softmax}\!\left(-\frac{d-\mu(d)}{\sigma(d)\tau}\right),\quad Q=\operatorname{softmax}\!\left(-\frac{\ell-\mu(\ell)}{\tau}\right),$$

$$L=\alpha\min_e d_e+\beta\tau^2D_{\rm KL}(P\|Q).$$

其中 $d,\ell$ 均为长度 $N_r$ 的候选向量，$\mu,\sigma$ 与 softmax 沿专家轴计算。上述式子说明单 token 的目标；附录未在此固定跨 token 的损失汇总及零标准差保护，本轮不据此猜补训练实现。优化后的 router 使用学习参数，不能再把它严格解释成残差绝对均值，也不能继续保证上述解析上界。准备阶段需要评估多个候选专家，以得到目标；推理只算全部候选的路由分数和选中专家的低秩乘法。（附录 Refinement of Routed Experts。）

## 5. 活动秩、存储和速度应分别计算

若共享秩为 $r_s$，各路由专家秩为 $r_r$，则每 token 活动补偿秩为 $r_s+r_r$；保存的专家参数约为

$$r_s(O+C)+N_rr_r(O+C),$$

另有约 $N_rC$ 个路由参数。实验使用 $k=32$、$N_r=8$，将活动秩 64 拆为共享 32 与路由 32。只激活一个路由专家不意味着只存一份路由专家，比较压缩率必须计入全部参数与量化元数据。

路由分数需遍历全部候选；批内 token 选不同专家还涉及分组、索引和调度。论文按 FlightLLM 架构建立分析性能模型，其 prefill、序列长 128 的线性层加速表不能直接当作通用 GPU 端到端实测。质量结果涉及 Qwen2-VL / InternVL2 和 W4A6、W4A8、W3A16 等设置，不能外推到任意激活格式或执行后端。

与 [MASQuant](masquant.md) 的模态补偿相比，此处路由随 token 数值变化；与 [EoRA](eora.md) 的固定低秩修复相比，它增加了多份候选和路由成本。对不同任务是否值得付出这些成本，需要同时核对质量、全部存储、分支输入精度和实测延迟。

## 来源身份

- Quant Experts: Token-aware Adaptive Error Reconstruction with Mixture of Experts for Large Vision-Language Models Quantization，`arXiv:2602.24059v1`，`https://arxiv.org/abs/2602.24059v1`。
