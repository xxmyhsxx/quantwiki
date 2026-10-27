---
title: TTQ：由当前激活在线生成权重量化编码
type: method
tags:
  - ptq
  - weight-only
  - calibration
  - low-rank
sources:
  - raw/papers/2026-10-20/ttq
  - raw/repositories/2026-10-27/vllm-0.15.1
updated: 2026-10-28
---

# TTQ：由当前激活在线生成权重量化编码

TTQ 把激活感知权重量化移到测试时：当前调用的激活决定通道缩放，固定超参数避免在线搜索，再对缩放后的权重重新编码。它适应当前输入的统计，不需要另备离线校准样本；代价是每次生成编码都要访问高精度权重或残差，并承担统计、缩放、量化和打包工作。它不是只更新激活量化步长，也不是训练原权重。

依据 arXiv:2603.19296v1 的 Test-Time Quantization、Low-Rank Decomposition，以及附录 Hyperparameter Selection / Runtime Benchmark。本轮续核论文标注的 vLLM 0.15.1，固定 commit `1892993bc18e243e2c05841314c5e9c06a80c70d`；仍未取得作者完整在线实现，未运行模型、计时或显存实验。论文伪代码、已核消费者和作者结果分别说明。

## 1. 当前输入如何改变权重编码

令 $W\in\mathbb R^{O\times C}$、$X\in\mathbb R^{C\times T}$。为统一论文理论式和伪代码的不同记号，本页将**实际乘在权重列上的向量**记为 $d$：

$$d_c=(\|X_{c,:}\|_p+\lambda)^\alpha,\qquad D=\operatorname{diag}(d).$$

按组量化 $WD$，再以 $D^{-1}X$ 为输入：

$$\hat Y=\operatorname{QDQ}(WD)D^{-1}X.$$

量化前 $WD D^{-1}X=WX$；量化后仅是近似。理论部分另将 $D$ 写作对角相关统计并使用 $D^{1/2}$，伪代码却直接用范数幂作乘子，两处指数不能按同名符号直接混用。上述 $d$ 对应伪代码实际缩放流程，不声称各记号完全一致。

当前激活经统计生成 $d$ → 缩放高精度权重 → 求每组范围与编码 → 预缩放输入 → 低比特投影。这条数据流与 [AWQ](awq.md) 的固定离线尺度相近，但编码生成时机改变。$\alpha,\lambda,p$ 固定，避免每次做参数搜索；$\alpha$ 控制通道尺度差异，$\lambda$ 平缓小幅度通道。零离线校准并不表示这些超参数从未通过作者实验选择。

### “保护某通道”仍有组内取舍

设缩放后一组的步长为 $s_g$，反缩放后第 $c$ 通道的等效步长为 $s_g/d_c$。提高 $d_c$ 可以相对保护该列，但也会改变组内极值和 $s_g$，影响其他列。它是输入加权误差的近似策略，不保证每个通道误差同时降低，也不能将缩放 QDQ 称为任意分组量化约束下已证明的全局最优解。

## 2. 组内编码的 offset 是实数

TTQ 的 RTN 伪代码对组内值 $v_j$ 使用

$$z_g=\min_jv_j,\qquad s_g=\frac{\max_jv_j-z_g}{2^q-1},$$

$$k_j=\operatorname{clip}\!\left(\operatorname{round}\frac{v_j-z_g}{s_g},0,2^q-1\right),\qquad\hat v_j=s_gk_j+z_g.$$

这里 $z_g$ 是**实数偏移**，不是通常仿射整数网格的整数 zero point。教学例：组 $[2,0.3,-3]$，W2 得 $z_g=-3,s_g=5/3$，码为 $[3,2,0]$，恢复为 $[2,1/3,-3]$。若改用整数零点 $z_{\rm int}=\operatorname{round}(-z_g/s_g)=2$，实际偏移会成为 $-s_gz_{\rm int}=-10/3$，已换了网格，不能只改变量名便认为等价。全常数组还需保护零步长，示意代码未充分展开这些数值分支。

## 3. 一份尺度覆盖哪批 token

同次统计的 $T$ 个 token 共用一份 $d$ 和权重编码，prefill 与 decode 可得到不同结果。附录展示的 forward 每次调用 `find_params(x)`；不能自行改写为“prefill 量化一次，随后全部 decode 免费复用”。

论文用二维 $X$ 表达算法，未完整规定多个请求如何分组。若实现把 batch 和序列合并统计，其他样本及序列长度会改变某 token 使用的 $d$；若逐请求独立统计，则需要多份编码或分开执行。两种执行成本不同，本轮未验证调度实现。

与 [动态激活网格](../theory/calibration-and-range-selection.md)相比，此处变化的是权重编码。要精确按新 $D$ 重编码，必须保留或重新读取高精度 $W$：从已经损失信息的低比特权重不能一般地恢复新的原始编码。因此它不能自动当作只保存一份低比特文件的静态模型压缩方案。

## 4. 可选低秩分支固定，主体残差在线量化

取固定 $B\in\mathbb R^{O\times r}$、$A\in\mathbb R^{r\times C}$，定义高精度残差 $M=W-BA$：

$$\hat Y=\operatorname{QDQ}(MD)D^{-1}X+BAX.$$

低秩分支使用原输入 $X$，量化主分支使用缩放输入。论文讨论在线 PCA，但主要实验聚焦固定低秩因子，不能把可选方向说成每次都训练 $A,B$。

$M$ 原则上可以离线生成并保存，避免每次计算 $W-BA$，但它仍有 $OC$ 个高精度元素。实际峰值还可能包含 $MD$、整数码、量化元数据、打包重排缓冲和低秩因子。是否释放原 $W$、复用临时缓冲或从其他层级搬运，取决于实现；本轮没有证明峰值存储低于原模型。它与 [EoRA](eora.md) 一类固定残差修复的关键差别，是主体低比特编码还会随输入变化。

## 5. 大 token 数的复杂度分析不覆盖单 token decode

论文估计通道统计为 $O(CT)$，缩放与编码为 $O(OC)$，相对浮点投影 $O(OCT)$ 的额外算术比例为

$$\rho=O\!\left(\frac1O+\frac3T\right).$$

$O,T$ 都大时可摊薄；decode 的 $T=1$ 不满足这个条件。大 O 表达式也未计完整内存流量、打包重排、kernel 启动和同步，不能据此宣称在线编码在单 token 场景开销可忽略。

附录另报告 NVIDIA 多种 GPU 上的单 token **query 投影**微基准：使用 Marlin、`torch.compile` 与 CUDA graph，声称包括 `find_params`、预缩放和低秩分支，最高约 $4.9\times$ 加速。这个报告不能由前述大 $T$ 渐近式推出，也不是完整 LLM 的端到端加速。

续核固定 vLLM 后，缺口已能具体定位：逐元素 int32 码还需 first-pack、tile 重排及独立元数据转换；论文实数 offset 不能直接取整成常规 Marlin zero 而保留原网格；GEMM 第二参数是输出缓冲，不保证把预填低秩 $y_0$ 加入结果。静态加载时的 repack 也不能冒充每次调用的在线编码。详见 [在线编码与 Marlin 契约](../implementation/ttq-online-encoding-contract.md)，其中给出同一权重元素的坐标追踪和缓冲寿命。

现有结果继续保留为作者报告，不能升级为已经核验了“从高精度源读取到最终输出”的完整路径。取得源矩阵构造、在线 GPU 打包、原网格适配、低秩相加及 capture/计时代码后，才能进一步闭合；也不能仅据示意代码的缺省部分否定作者未展示的实现。

论文质量评测涵盖 OPT、Qwen3、Gemma3 与 WT2/PTB/C4；其 AWQ 对照使用 $\ell_2$ 统计而非原始实现的 $\ell_1$ 路径，部分结果又包含低秩分支。比较时应同时写明统计、活动秩、分组与位宽，不能把差异全部归因于在线校准时机。

## 来源身份

- TTQ: Activation-Aware Test-Time Quantization to Accelerate LLM Inference On The Fly，`arXiv:2603.19296v1`，`https://arxiv.org/abs/2603.19296v1`。
- vllm-project/vllm，`v0.15.1`，commit `1892993bc18e243e2c05841314c5e9c06a80c70d`，`https://github.com/vllm-project/vllm/tree/1892993bc18e243e2c05841314c5e9c06a80c70d`；本轮定向读取其 Marlin 接口、格式、默认生成配置和所选设备路径。
