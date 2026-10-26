---
title: GSQ：用 Gumbel-Softmax 学习标量整数选码
type: method
tags:
  - ptq
  - rounding
  - reconstruction
  - weight-quantization
sources:
  - raw/papers/2026-10-25/gsq
  - raw/repositories/2026-10-25/gsq
updated: 2026-10-26
---

# GSQ：用 Gumbel-Softmax 学习标量整数选码

GSQ 在保持普通分组标量表示的前提下，优化每个权重选择哪个整数码。训练时为候选码引入可微的随机软选择，与组尺度共同重构线性层、Attention 或 block 输出；导出时去掉辅助 logit 和随机噪声，只保留整数码及尺度。它说明标量表示内仍有离散优化空间，不要求部署一个可学习向量码本。

本页依据 arXiv:2604.18556v2，静态核对作者仓库 `03fc16484c369e3127225615d5e03e8d3a6043e3` 的 2 bit 主体、局部位移、训练与保存入口。下文说明 Q/K 内部优化与外层训练的衔接、分支条件及论文与代码的位移边界处理差异；未运行作者训练、导出、模型或 kernel。

## 1. 训练候选偏好，而不是浮点潜权重

令原模块为 $f(x;W)$，量化模块为 $f(x;\widehat W)$，目标是给定校准输入上的输出重构。2 bit 情况的整数候选为 $d=(-2,-1,0,1)$，每个权重有四个 logit $\ell_k$，组内共享尺度 $s$。训练前向为

$$g_k\sim\operatorname{Gumbel}(0,1),\quad p_k=\frac{\exp((\kappa\ell_k+g_k)/\tau)}{\sum_j\exp((\kappa\ell_j+g_j)/\tau)},\quad\widetilde w=s\bar d,\quad\bar d=\sum_kp_kd_k.$$

logit 表达候选偏好，$\tau>0$ 控制一次软选择的尖锐程度，$\kappa>0$ 控制学到的偏好相对于 Gumbel 噪声的强度。每次前向重新采噪声；软权重通常不在最终整数网格上。固定本次噪声与尺度，链式法则给出

$$\frac{\partial\widetilde w}{\partial\ell_j}=\frac{s\kappa}{\tau}p_j(d_j-\bar d),\qquad\frac{\partial\widetilde w}{\partial s}=\bar d.$$

它是软前向的导数，不是硬 argmax 的真实导数，也不是硬前向加 STE。共享尺度梯度还要对组内所有使用位置求和。教学例：$s=0.2,p=(0.05,0.1,0.25,0.6)$ 时，$\bar d=0.4$、软权重为 0.08，而选最后一码的硬权重是 0.2；软重构变好不自动保证硬结果相同。（§3、算法1，导数与例子为整理者展开。）

[AdaRound](adaround.md)在固定尺度和相邻两个整数间选择上下舍入；[EfficientQAT](efficientqat.md)的局部阶段训练浮点潜权重及量化参数，使用舍入代理梯度；GSQ 则直接训练候选 logit 与尺度。三者都能用重构目标，却不能据此合并优化变量或训练预算。

## 2. 初始化、退火与硬化各做什么

GSQ 从 GPTQ 的量化权重和尺度初始化。2 bit 实现先恢复归一化整数位置 $q_i^0$，设候选先验 $a_{ik}=-\frac12(q_i^0-d_k)^2$，减去每个权重的候选均值，再加入高斯噪声：$\ell_{ik}=\sigma_{\rm init}(\epsilon_{ik}+\alpha a_{ik})$。先验偏向已有选码，噪声允许探索其他候选；它不要求四个 logit 一开始就有相同值。（附录 A；`gumbel_quantizer_2bit.py::__init__`。）

Llama 主设置把 $\tau$ 从 2 降到 0.05，将 $\kappa$ 从 100 增到 500。低温使带噪声概率接近 one-hot，但固定 $\kappa$ 时仍近似选择 $\arg\max_k(\kappa\ell_k+g_k)$，不会仅因低温变成确定性导出。最终 `get_hard_weights()` 去掉噪声，按 $k_i^*=\arg\max_k\ell_{ik}$ 返回 $s_gd_{k_i^*}$。`validation_step` 分别测软、硬重构；代码最后导出当前参数，不能把观测硬验证损失说成自动选取最佳 epoch。

接近 one-hot 时，softmax 的尾部概率可能指数缩小，即使式中的 $1/\tau$ 增大，logit 梯度仍可消失。作者用 Lion 的符号/动量更新降低对微小梯度幅度的依赖；这不能救回精确为零的梯度，也不是对任意问题优于 AdamW 的定理。梯度累积还能平均独立 Gumbel 样本的噪声。（§3.3、附录 B。）

固定 2 bit 代码将尺度保存为 FP32 可训练参数，前向转为计算 dtype；没有强制正尺度。四级整数范围偏向负侧，允许负尺度可翻转方向。这里的 symmetric 指无独立零点的乘尺度格式，不表示四个恢复值围绕零成正负配对。

## 3. 大模型为何分阶段训练

每个待训权重的四个 logit 是临时浮点状态，不是最终两个存储位。对全模型同时建 logit、梯度和优化器状态会很贵，因此采用分块/分专家训练。高于 2 bit 时只给初始码附近的 $\delta\in\{-2,-1,0,1,2\}$ 五种位移建 logit，不枚举全部 $2^b$ 候选；固定代码对超出整数网格的位移做 mask，而论文式6写边界 clip，两种参数化不应无说明视为相同。初始整数不随每次更新重新设为软权重，故五候选不是可无限走远的随机游走。（§3.2、`gumbel_quantizer_int.py`。）

论文稠密模型的顺序是：独立优化 Q/K 线性输出并冻结，再联合优化 V/O 的 Attention 输出并冻结，最后用完整 block 输出训练 MLP。2 bit Llama 主实验另加固定整数码的整网尺度恢复；主表收益不能全部归给分块选码。Llama 使用 FineWeb-Edu，4,096 条×4,096 token、局部训练20 epochs，整网尺度阶段1 epoch；Kimi 用 OpenThoughts、10 epochs，仅量化非共享专家，不量化 Attention、共享专家或视觉组件。（§4.1、附录 C、G–H。）

### 固定代码的阶段与参考输入

`main.py` 对非 MoE 且启用 `self_attn` 的路径先处理 Attention，再训练 MLP。以下以含独立 `q_proj/k_proj` 的稠密 Attention 和所核 2 bit 路径为准：当 `gptq.skip=false` 时，`BaseModelWrapper.get_layer_initialization` 先调用 `GPTQ.fasterquant()`；Q/K 在这个函数内部完成 GPTQ 初始化和 GSQ 优化，再硬化写回，并非只做初始化。

Q/K 的内部循环创建 Gumbel 量化器，用 Lion 同时更新候选 logits 和组尺度，固定执行 2000 次优化迭代，温度与 logit 倍率按配置调度。损失为代码中的 `torch.linalg.norm((W - W_q) @ self.H, ord='fro')**2`，以原权重 `W` 和当前软权重 `W_q` 比较线性重构；此时 `self.H` 已是加阻尼输入二阶统计矩阵的 Cholesky 因子，而非统计矩阵本身。循环结束后，`get_hard_weights()` 返回无噪声硬权重与尺度，由调用方写入 Q/K。（`src/prior/gptq.py::cholesky/fasterquant`、`src/models/base.py::get_layer_initialization`。）

随后 V/O 进入外层 `setup_layer_training` 联合优化 Attention 输出，完成后硬化写回；训练 MLP 时不再优化 Attention 参数。因此 Q/K 没有进入外层 trainer，是因为它们已在 `fasterquant()` 内部优化。若 `gptq.skip=true`，调用方改走 `rtn_quantize` 并直接写入 Q/K，不进入上述内部循环；这一分支不能与前面的 GPTQ→GSQ 路径混为一谈。

`calculate_mse` 让参考与量化分支接收同一个当前输入 `batch`。Attention阶段，参考恢复临时保存的浮点Q/K，V/O仍用原浮点权重；量化分支使用已硬化冻结的Q/K和正在训练的V/O软权重，比较残差后的Attention输出。MLP阶段，参考分支把Q/K/V/O全部临时恢复成浮点，MLP也用未替换的浮点权重；量化分支则保持已经硬化冻结的Attention，hook仅替换正在训练的MLP，比较完整block输出。因此MLP重构目标也包含本块Attention的量化影响。

这两阶段都是 $\|\widehat F(x_q)-F_{\rm ref}(x_q)\|^2$，不维护单独的浮点前缀输入 $x_{\rm fp}$。GPTQ初始化在克隆权重上计算并返回候选，不覆盖MLP原参数；`update_quantized_weights`保存原Attention权重后才替换，参考hook退出时恢复当前硬权重。每块完成后重新加载硬权重，再推进训练/验证输入到下一块，所以输入已包含量化前缀误差。这与 EfficientQAT 所核的双前缀非对称重构有区别。（补核`src/prior/gptq.py::fasterquant`与`BaseModelWrapper.forward_with_quantized`。）

所核代码的实际损失为 $L=N^{-1}\sum_{a=1}^N(Y_{q,a}-Y_{{\rm ref},a})^2$，$N$ 是被比较输出张量的元素总数；参考分支在 `torch.no_grad()` 下计算。对LLaMA wrapper，Attention阶段比较 `get_mlp_input` 返回的Attention加残差，MLP阶段比较完整block最终输出，不是仅比较MLP线性层或其分支输出。以 $N_1,N_2$ 表示原block的两次归一化，MLP阶段可简写为：

```text
a_ref = x_q + Attention_fp(N1(x_q))
Y_ref = a_ref + MLP_fp(N2(a_ref))
a_q   = x_q + Attention_hard(N1(x_q))
Y_q   = a_q + MLP_soft(N2(a_q))
loss  = mean((Y_q - stopgrad(Y_ref))**2)
```

两支的 $a$ 因Attention量化而不同；冻结Attention只是不再更新其参数，$a_q$ 的偏差仍经MLP输入与残差路径影响最终损失。该调用展开对应 `calculate_mse`、`forward_with_quantized` 与 `LLaMAWrapper.get_mlp_input`，不替代其他模型wrapper的独立核查。

`GumbelSoftmaxFunction.backward` 保存并重放同一次 CUDA RNG 状态，重建前向概率再手写软梯度，避免持有整份概率张量；它没有另采一组独立噪声来代替前向的导数。以上为源码核对，不代表已验证训练随机数、分布式同步或所有模型 wrapper 的运行行为。

## 4. 作者结果支持的范围

表1的五任务均值来自 ARC-C/E、HellaSwag、PIQA、WinoGrande，零样本，评测长度上限4096。所列训练均为作者结果，未由本项目复现。

| 方法 | Llama-3.1-8B-Instruct | Llama-3.1-70B-Instruct |
| --- | ---: | ---: |
| FP16/BF16 | 73.71 | 78.99 |
| EfficientQAT，2.25 bit/param | 63.79 | 71.43 |
| GSQ，2.13 bit/param | 68.55 | 75.57 |
| QTIP，2.00 bit/param | 69.88 | 77.25 |

这些位预算排除未量化张量；GSQ 的组长128，8B另保留第二个block的down投影。GSQ 的理想量化载荷 $2+16/128=2.125$ 约为2.13，但不等于整个文件或常驻显存。不同方法训练预算、零点和表示开销不同，不能由表格证明任意等资源比较都保持这个顺序。

表2用 L40s、vLLM+Humming、ShareGPT 报每 GPU 输出 tok/s，BF16为4卡；2 bit 的 374.0 对 BF16 的60.3约为6.2倍，这是跨配置的每卡吞吐，不是单个 INT GEMM 加速或相同卡数延迟比。Kimi 的原模型约4.5 bpw，不能把其压缩倍数分母当作16；GGUF实验Qwen3-8B的Q2_K三任务均值50.03→56.28属于另一格式与任务协议。MRCR主表写3次重复，附录G.2写5次，保留差异，不把它们合成精确统一协议。

固定代码 `save_to_disc` 将硬恢复权重和尺度交给外部 compressed-tensors 压缩器，保存 `weight_packed/weight_scale/weight_shape`；本轮没有执行外部压缩器或完整GGUF写回。`save_model.py` 的配置构造还按专家模型忽略 Attention，不能默认适用于任意稠密 Attention 产物。格式兼容需要匹配模型、位宽、尺度和后端接口，不能仅从四级网格推出全部部署路径可用。

与 [Beyond 4 bits](beyond-4-bits.md) 的关系是：后者的标量PTQ崩溃有配置范围，GSQ说明训练选码可以改善标量表示；两篇没有控制相同模型、数据、优化预算和指标，不能拼接成对表示能力的普遍证明。

## 来源身份

- GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling，arXiv:2604.18556v2，`https://arxiv.org/abs/2604.18556v2`；正文、算法1–2、附录A–H与代表表，PDF第5页公式回查；其余附表与全部模型分支未逐项重核。
- IST-DASLab/GSQ，commit `03fc16484c369e3127225615d5e03e8d3a6043e3`，`https://github.com/IST-DASLab/GSQ/tree/03fc16484c369e3127225615d5e03e8d3a6043e3`；`src/quantization/gumbel_quantizer_2bit.py`、`gumbel_quantizer_int.py`、`src/trainer.py`、`src/models/base.py`、`llama.py`、`src/prior/gptq.py::cholesky/fasterquant`、`main.py`和`save_model.py`所述路径；未安装或执行上游。
