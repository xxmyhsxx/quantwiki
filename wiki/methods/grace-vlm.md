---
title: GRACE：以置信门控和视觉关系蒸馏训练低比特 VLM
type: method
tags:
  - vlm
  - qat
  - distillation
  - weight-quantization
sources:
  - raw/papers/2026-10-29/grace-vlm
  - raw/repositories/2026-10-29/grace-vlm
updated: 2026-10-30
---

# GRACE：以置信门控和视觉关系蒸馏训练低比特 VLM

GRACE 把知识蒸馏与权重 QAT 联合训练：冻结大教师，小学生在量化前向中同时学习任务答案、教师的词表分布和视觉 token 之间的关系。它用教师熵降低不确定监督的权重，并按当前蒸馏误差调整监督强度。部署节省来自较小的学生与低比特权重；门控、关系矩阵和教师前向属于训练成本。

本页依据 ICML 2026 / PMLR 306 正式版 chen26am 的§2–4、附录 A/B/D，定向核 commit `5d692d3c4fa11d78c22ac29106d3137d61718e7e` 的 Qwen3-VL 蒸馏/QAT与AWQ前向。正式论文主实验是 LLaVA-1.5 13B→7B、Qwen2-VL 7B→2B，仓库主发布已改为 Qwen3-VL 8B→2B，不能把版本中的模型与分数拼接。本库未训练或部署模型。

## 1. 学生保留哪些精度，哪些参数参与训练

论文量化语言 decoder 的线性权重，默认连续128个权重共享尺度；视觉编码器冻结并保留BF16，视觉侧及输出相关模块不做这项量化，激活量化没有纳入主方法。因而“INT4模型”指主要语言权重低比特，不代表全部权重、激活或KV均为4 bit。（§3.4、4、限制段。）

每组潜在浮点权重 $W_g$ 与对数尺度 $\theta_g$ 都可更新，前向使用

$$s_g=e^{\theta_g},\qquad
\widehat W_g=s_g\operatorname{clip}(\operatorname{round}(W_g/s_g),-8,7).$$

尺度从 $[0.3,1.2]\max|W_g|/7$ 中20个候选按重构MSE初始化，再通过舍入的STE代理梯度训练。论文给尺度学习率为权重的10倍、尺度不加weight decay。训练仍保留浮点潜变量和优化器状态；QAT不自动降低训练显存。代理梯度与部署网格的关系见[PTQ、QAT与代理梯度](../fundamentals/quantization/post-training-and-quantization-aware-training.md)。（式14、17。）

## 2. 在相同前缀上，把目标词与其余词分开匹配

师生接收相同图文和监督回复。在一个预测位置，已知目标词 y；教师、学生的词表概率分别为 $p_T,p_S$。DKD拆成

$$\ell_{TCKD}=D_{KL}([p_T(y),1-p_T(y)]\|[p_S(y),1-p_S(y)]),$$
$$\ell_{NCKD}=D_{KL}(\bar p_T^{\neg y}\|\bar p_S^{\neg y}),\qquad
\ell_i=\alpha\ell_{TCKD,i}+\beta_{dkd}\ell_{NCKD,i}.$$

$\bar p^{\neg y}$ 是删除目标词后重新归一化的词表分布。第一项约束正确词与其余词的总概率，第二项约束其余词之间的相对偏好；它不是“所有非目标词都应为零”。默认温度2、α=1、$\beta_{dkd}=4$，代码在软分布损失外乘温度平方。（式1–3、附录D表7；`grace_modules.py::decoupled_kd_per_token`。）

普通前向KL满足 $D_{KL}(p_T\|p_S)=\ell_{TCKD}+(1-p_T(y))\ell_{NCKD}$。DKD单独设置第二项系数，避免教师非常确信正确词时，其他词之间的信息被接近零的系数压掉；它因此也**不再等于原始前向KL**。（整理者按概率分组展开。）

教师熵决定软门控：

$$h_i=\frac{-\sum_vp_{T,i}(v)\log p_{T,i}(v)}{\log|V|},\qquad
g_i=e^{-h_i},\qquad L_{GDKD}=\frac{\sum_i g_i\ell_i}{\sum_i g_i}.$$

默认 $g_i\in[e^{-1},1]$，最不确定位置仍有正权重；归一化后也不是统一缩小整个loss。若所有位置熵相同，门控完全抵消。低熵错误仍能获得高权重，故门控不能当作答案正确性检查。代码用温度1的原始教师分布算熵，用温度2算DKD，并且只在移位后 `labels != -100` 的监督位置上计算；论文泛称valid tokens，实际mask需保留这项约定。（式4–7；`confidence_weights`、`gated_dkd_loss`。）

独立保留非目标知识还存在尾部取舍。教学例子：在同一个用于DKD的概率空间中，$p_T=(1-\varepsilon,0.9\varepsilon,0.1\varepsilon)$、$p_S=(1-\varepsilon,0.1\varepsilon,0.9\varepsilon)$，目标词为第一项，则TCKD为0、NCKD为 $0.8\log9$，不随ε缩小；普通KL却为 $\varepsilon\,0.8\log9$。这正是DKD保留尾部相对偏好的能力，也可能放大极小概率中的不可靠差异；整体低熵的门控不验证尾部知识是否正确。例子说明目标的取舍，不是已测得GRACE发生该失败。

## 3. 视觉关系对齐为何不要求相同隐藏维

RCKA从师生倒数第二个语言层取**视觉位置**，排除文字。对同一图像的 n 个对应位置，$V_T\in\mathbb R^{n\times d_T},V_S\in\mathbb R^{n\times d_S}$，先逐行L2归一化，再构造余弦Gram：

$$K_T=\bar V_T\bar V_T^\top,\quad K_S=\bar V_S\bar V_S^\top,\quad
\widetilde K=CKC,\quad C=I-\frac1n\mathbf1\mathbf1^\top,$$
$$L_{RCKA}=1-\frac{\langle\widetilde K_T,\widetilde K_S\rangle_F}
{\|\widetilde K_T\|_F\|\widetilde K_S\|_F}.$$

分子问“师生是否把相同位置对看成相似”，分母消去整体Gram幅度。两者都是 $n\times n$，所以 $d_T\ne d_S$ 不妨碍比较；但**相同 n、位置对应、预处理/视觉网格一致**仍是必要条件。它没有为不同crop/token集合自动建立匹配，也不直接对齐attention权重或逐通道特征。中心化作用于行归一化后的Gram，不能据此声称对原始特征任意平移都不变。（式10–13。）

同方向塌缩会使中心化Gram为零，公式分母无定义。固定代码逐图/视频项按 `grid_thw` 拆分，只对至少4个token、中心化范数足够大的项计算，跳过退化项；不是让零分母的CKA自动等于1。视觉关系矩阵带来约 $O(n^2d)$ 计算与 $O(n^2)$ 保存成本，长视觉序列会增加训练负担。（`rcka_loss`、`_cka_safe`；附录D。）

## 4. 一次更新里，监督、量化与控制器怎样衔接

总目标为

$$L=L_{CE}+\beta L_{GDKD}+\omega L_{RCKA}.$$

教师在冻结前向中提供 logits 和视觉特征；学生用当前 $\widehat W$ 前向，CE学习标签，GDKD匹配可信度加权的输出，RCKA保留视觉关系。三项共同更新学生权重和尺度，教师不更新。训练后只需学生推理，不再计算教师熵与Gram。（图4、式21。）

控制器把 $L_{GDKD}\le\tau$ 当作希望满足的约束，以EMA损失 $\widehat L$ 更新

$$\beta\leftarrow\operatorname{clip}_{[0.1,5]}
\{\beta+0.0015(\widehat L-0.35)\}.$$

误差超过目标时增强教师约束，低于目标时降低它，给CE更多相对影响。τ=0.35是**蒸馏loss阈值**，不是熵阈值；不负责选掉某些置信区间。EMA decay=0.99、β初值1、ω=1。非凸训练、有限β上界与不可达约束都可能使目标无法满足，控制器不保证收敛或保持所有语言能力。（§3.5、表7。）

固定 `GraceTrainer.compute_loss` 在梯度累积周期内收集分离出的GDKD标量，周期末跨rank平均后更新β，并对GDKD/RCKA采用warmup；不是每个token各有一个β。Qwen3的QAT工具未显式指定尺度学习率时沿用base LR，不自动执行论文的10倍。其QAT前向为浮点fake quant，保存/烘焙到网格的BF16权重与真正AWQ打包权重是两类产物。`awq_linear.py` 在输入位于CUDA、扩展可用且展平行数小于1024时调用融合GEMM；相同设备/扩展条件下，行数至少1024时则用扩展反量化后做dense matmul。CPU输入、扩展失败或未安装时回退PyTorch反量化加浮点matmul；仅加载checkpoint不证明已走快速INT4路径。

## 5. 信息瓶颈解释能支持到哪里

论文用信息瓶颈说明有限容量应保留什么。三个论证的强度应分开：

- 门控恒等式 $L_{GDKD}=\bar L+N\operatorname{Cov}(w_i,\ell_i)$（$w_i=g_i/\sum_jg_j$）是精确代数。要由此推出加权loss较小，附录B.2还要求熵与逐位置DKD loss同序；一般正相关、或图2的熵与**答案错误率**相关，不足以代替这个条件。loss数值较小本身也不证明质量更好。
- 附录B.3在确定性表示 $Z=f(X)$、学生输出只依赖Z时给出 $I(Z;Y_T)\ge I(X;Y_T)-E_XD_{KL}(p_T\|p_S)$，其中 $Y_T\sim p_T(\cdot\mid X)$。它是变分下界，减少KL改善这个下界，不证明互信息实际增量完全等于KL降幅；更不能把门控DKD直接代入普通KL后宣称恒等。
- 参数位宽限制可用模型表示，不直接证明任意输入分布下 $I(Z;X)$ 的统一上限。教师预测熵也只有在额外校准/概率模型条件下才能对应真实标签条件熵；Fano不保证低熵教师正确。

这些条件限制理论归因，不否定所报消融，也不把“置信”与“可靠”视为同义词。（§2.1、3.2–3.5、附录B。）

## 6. 作者的收益、训练代价与实现版本

LLaVA-1.5-7B主表同一七项平均：BF16基线66.5、普通4-bit QAT 65.9、GRACE 4-bit 67.2；SQA为66.8→70.1，但GQA 62.0→61.2、POPE 85.9→85.2，并非每项超过浮点。Qwen2-VL表5的八项平均为BF16基线64.0、GRACE BF16 69.2、GRACE4-bit 68.0；这说明额外蒸馏带来增益且低比特保留了大部分增益，不能解释成降位宽本身提高能力。表4三个任务的平均77.2与表5的68.0不是同一聚合口径。（表2、4、5。）

论文使用ShareGPT4V 1.3M样本、3 epochs。正文写8×H100，附录D.1/表8写8×GH200，本页保留硬件表述差异：按附录表8，LLaVA训练从FT的6.5小时/43.2 GB每设备，增至完整12.1小时/70.3 GB；教师前向贡献主要增量，RCKA继续增加时间和保存特征。不能把这张表用于解释另一硬件的绝对成本。

附录A.3在单A100上用TinyChat、组长128，与LLaVA-1.5-7B FP16比较：35.26→106.68 token/s，28.36→9.37 ms/token，峰值14302→6572 MB、参数13535→4401 MB。约3.03倍吞吐和54.0%峰值降低属于**量化产物与融合后端共同作用**；该段未给完整batch/输入/输出长度，不能直接外推整图服务。浮点训练入口与当前Qwen3 AWQ扩展也不等于这套LLaVA/TinyChat实测链。

公开代码足以核对上述Qwen3的loss、QAT和部分打包前向，但没有在本库取得论文对应权重、数据、TinyChat依赖与完整复现配置。不同模型版本、仅BF16网格产物、实际打包，以及快速核/回退路径须分别登记。

## 来源身份

- Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs，ICML 2026 / PMLR 306，chen26am；`https://proceedings.mlr.press/v306/chen26am.html`。
- ForeverBlue816/GRACE，commit `5d692d3c4fa11d78c22ac29106d3137d61718e7e`；`https://github.com/ForeverBlue816/GRACE/tree/5d692d3c4fa11d78c22ac29106d3137d61718e7e`。
