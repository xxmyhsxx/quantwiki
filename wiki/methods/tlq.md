---
title: TLQ：按梯度筛选校准 token 与量化输入逐层传递
type: method
tags:
  - ptq
  - vlm
  - calibration
sources:
  - raw/papers/2026-10-20/tlq
  - raw/repositories/2026-10-20/tlq
updated: 2026-10-27
---

# TLQ：按梯度筛选校准 token 与量化输入逐层传递

TLQ 改变 VLM 的离线校准过程：先用回答损失的梯度筛选 token，只让这些 token 决定通道平滑统计；再让后续层接收前面已量化层产生的输入，使尺度搜索面对更接近部署时的分布。它还把前向、尺度统计与误差计算分散到多张 GPU，以降低校准的单卡显存峰值。推理仍处理全部 token，不增加在线梯度筛选。

依据 arXiv:2602.07899v1 的 Method、实验设置及相关消融，定向核对官方代码 commit `ad83cfb01c3f1b206a4b800ef244c270b2a4068c`。下文分别标明论文表达、代码路径与教学推导；没有运行模型或测量 GPU。

## 1. 先筛统计输入，再搜索共享尺度

设线性层输入 $X\in\mathbb R^{B\times N\times C}$，权重采用 PyTorch 布局 $W\in\mathbb R^{O\times C}$。$B$ 是校准样本数，$N$ 是序列长度，$C$ 是输入通道数。整个过程依次为：

1. 对带回答标签的校准数据前向和反向传播，记录目标线性层输入梯度，不更新模型参数。
2. 跨样本汇总同一序列位置的梯度，选出一半位置；在这些位置上计算通道激活范围。
3. 搜索通道平滑向量，将输入除以该向量、权重对应列乘以该向量，再评估量化重建误差。
4. 固定当前层的量化配置，将量化输出传给下一层，继续校准。

这与 [MBQ 的模态加权](mbq.md)相关，但筛选发生在计算尺度统计之前。它也不同于推理时 token 裁剪：未选位置仍经过完整模型。

代码中 Qwen2-VL 包装使用移位标签交叉熵，非回答标签设为忽略值。视觉与问题 token 虽不直接承担回答标签损失，仍可能通过注意力影响回答，因此其输入梯度可以非零。`pre_quant.py:run_tlq_per_sample` 中的梯度阶段读取模型返回的 loss 并调用 backward；不是直接对每个 token 的量化误差求梯度。（模型包装 `qmllm/models/qwen2_vl/qwen2_vl.py` 的 forward 与标签构造。）

## 2. 梯度选择影响哪一项

记 $g_{bnc}=\partial L_{\rm answer}/\partial X_{bnc}$。论文的 TopK-Sum 对位置构造

$$h_n=\sum_b\frac1C\sum_c|g_{bnc}|,\qquad I=\operatorname{Top}_{50\%}(h).$$

然后取

$$a_c=\max_{b,n\in I}|X_{bnc}|,\qquad d_c=a_c^r,\qquad D=\operatorname{diag}(d).$$

代码 `pre_quant.py:topk` 与 `auto_scale_wa.py:get_act_scale_by_importance` 对应这两步。搜索代码用 20 个 $r=0,0.05,\ldots,0.95$，对尺度做下界保护及整体归一化。输入与权重的配对关系应写成

$$XW^\mathsf T=(XD^{-1})(WD)^\mathsf T.$$

这里 $d_c$ 是校准后固定的**通道平滑系数**；激活量化器另有随 token 数值确定的**量化步长**。前者试图调整通道间比例，后者把该 token 映射到整数网格。不能把两种 scale 混成一个，也不能从浮点恒等式推出量化后输出不变。配对条件见 [对角缩放](../theory/diagonal-scaling-equivalent-transform.md)。

Top-K 直接限制的是 $a_c$ 的统计范围，不能据此断言损失只计算 $I$。论文写局部浮点/量化输出 MSE；代码支持 MSE、MAE，函数默认 MAE，还支持视觉与回答 mask、模态梯度比例加权。重建单元按模型路径可能是 attention、MLP 子模块或单个 Linear；不是统一把回答 CE 当作尺度搜索目标。（`auto_scale_wa.py:_search_module_scale_wa` 及各模型调用分支。）

### 两通道例子：为什么仍要搜索

以下是教学算例。令 $x=[1,8]$、$W=[1,1]$，浮点输出为 9。取 $D=\operatorname{diag}(1,\sqrt8)$，则 $x'=W'=[1,\sqrt8]$，浮点内积仍为 9。

用正负对称 3-bit 网格、整数最大幅度 3，原始 $x$ 的步长为 $8/3$，量化后为 $[0,8]$；原始权重可精确表示，输出为 8。变换后两边步长均为 $\sqrt8/3$，反量化向量均为 $[\sqrt8/3,\sqrt8]$，输出 $80/9\approx8.889$。该例降低了输出误差，但其他输入、权重或尺度可能变坏：平滑把激活范围压力转移给权重，必须联合评估。

## 3. PassAct2 的两边共享同一个量化路径输入

设 $x_q^{(l)}$ 来自前面已量化层。论文最终使用的 PassAct2 搜索

$$\min_r\|f_{\rm fp}^{(l)}(x_q^{(l)})-f_q^{(l)}(x_q^{(l)};D(r))\|^2,$$

并将 $f_q^{(l)}(x_q^{(l)})$ 传给下一层。浮点参考只把**当前重建单元**恢复为浮点，两边输入相同。它使当前层适应上游量化后的输入分布，不要求本层抵消全部历史误差。

PassAct1 则另留全浮点路径 $x_{\rm fp}^{(l)}$，比较 $f_{\rm fp}^{(l)}(x_{\rm fp}^{(l)})$ 与 $f_q^{(l)}(x_q^{(l)})$。论文认为其目标可能包含当前通道尺度难以修复的累计误差，并在所报消融中选择 PassAct2；这不是一般性的最优性证明。固定代码启用 `pass_quantized_act` 时，在缩放和伪量化当前层后重跑，所得 `inps` 传入下一层。（Method 的 Quantization-Exposed Layer-Wise Calibration；`pre_quant.py` 的逐层循环。）

## 4. 梯度与位置统计的边界

梯度大小衡量当前点附近对回答损失的敏感性。实际一阶变化还依赖扰动方向与大小 $g^\mathsf T\delta x$，所以高梯度不是高实际量化损失的充分条件；低梯度也不排除大扰动和高阶效应。

TopK-Sum 汇总的是序列位置，不是跨样本相同的语义对象。代码 `topk` 要求单次 batch 为 1，并在计数 127 时选位置，具有 128 样本的硬编码依赖。共同形状与一致预处理使统计可执行，却不能保证可比语义：图像 token 数、提示词长度、padding 或模态边界变化都可能混合不同位置角色。使用时需要检查样本构造与梯度 mask；不能把此策略推广为任意可变长度输入的自动对齐。

重要性还依赖校准问答标签。准备代表性问答、反向传播和缓存梯度都属于离线成本；当前任务上的位置统计不保证迁移到其他回答分布。原论文把“令 scale 等于某 token 后步长变为零”作为直观解释，但常数非零向量在对称网格下的步长仍非零；本页仅保留配对变换和实测重建目标，不采用该表述作数学依据。

## 5. 多卡校准与证据范围

TLQ 将层前向、尺度统计及损失中间张量放到不同 GPU，按当前空闲显存调度辅助计算。输出仍需跨卡传递，因此不是只通信一个通道尺度向量。论文报告 7B 模型、128 校准样本可在三张 24GB RTX3090 上完成原先依赖单张 80GB A100 的校准；减少的是**单卡峰值要求**，不能直接推出总显存、校准时间或推理延迟下降。（Distributed Calibration 与 Memory Usage Comparison。）

三卡是离线校准配置，不是部署必须条件。显存充足时同一算法原则上可采用其他调度，但本轮未验证代码的任意设备配置。论文在 LLaVA-onevision、Qwen2-VL 的若干规模及 W4A6/W4A8 设置评测；结果不能外推为任意模型、任意位宽或实际整数内核速度。

后续比较可沿 [多模态校准目标](../research/mbq-vlmq-comparison.md)区分模态加权、token 选择和误差归因；沿 [校准数据与统计](../theory/calibration-and-range-selection.md)检查位置、标签与部署分布是否匹配。

## 来源身份

- Rethinking Practical and Efficient Quantization Calibration for Vision-Language Models，`arXiv:2602.07899v1`，`https://arxiv.org/abs/2602.07899v1`。
- chairman-lu/TLQ，`commit ad83cfb01c3f1b206a4b800ef244c270b2a4068c`，`https://github.com/chairman-lu/TLQ/tree/ad83cfb01c3f1b206a4b800ef244c270b2a4068c`。
