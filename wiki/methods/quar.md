---
title: QuAR：冻结量化网格前的测试流激活再校准
type: method
tags:
  - ptq
  - activation-quantization
  - calibration
sources:
  - raw/papers/2026-10-20/quar
  - raw/repositories/2026-10-20/quar
updated: 2026-10-27
---

# QuAR：冻结量化网格前的测试流激活再校准

QuAR 面向已经 PTQ 的 ViT 分类模型。权重和量化器的步长、零点固定，测试时只更新通道统计，并在量化器前把激活部分拉回源校准分布；分类头前另有一次 CLS 特征校正。每批只需一次前向，不训练模型、不保存历史图片，但仍有统计、仿射计算、状态和临时激活成本。

依据 arXiv:2610.08358v1 的 Method、实验设置及附录 reproducibility、batch-size sensitivity、cost；定向核对 commit `6e27394d773466c5706722fcd26cb9bce8241ecd` 的 `tta_library/quar/local.py`、源统计构造与累计配置脚本。全局分支的次序依据论文，未完整核读其内部实现；没有模型、GPU 或 Jetson 复现。

## 1. 固定网格为什么还需修正输入

源分布上校准的激活网格写为

$$Q(x)=s\bigl(\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max})-z\bigr).$$

测试域变化后，每通道跨样本、跨 token 的均值和标准差可能偏移。即使 $s,z$ 不变，该通道使用哪些整数码、有效占用多少网格位置仍会改变；per-tensor 的单个 $s,z$ 不能分别跟踪所有通道。

LayerNorm 对每个 token 跨通道归一化，QuAR 则对每个通道跨 token/图片比较统计，二者轴不同。因此“有 LayerNorm”不能保证此类漂移消失。QuAR 保留源网格，改变它所接收的激活，是对网络函数的适配，不是输入与权重成对变换的浮点恒等式。

流程先离线采源统计，再在测试流的普通前向中执行局部校正、更新局部状态，最后执行 CLS 全局校正和分类。

## 2. 源统计对应哪条路径

默认先在已量化、尚未启用适配的冻结模型上，对干净源图像收集接口输入的 $\mu_s,\sigma_s$，不是直接用浮点模型统计替代。`tools/stats/build_qac_stats.py` 支持 PTQ4ViT / AdaLog 路径，另有单列的 FP 对照模式；模型和位宽变更后应匹配相应统计文件。

论文默认使用约 12,800 张干净 ImageNet 图像，即 200 批、每批 64 张。它与 PTQ4ViT 本身的 32 张校准图像不是同一个统计预算。测试时无需标签，不能据此说准备阶段无需源数据。（附录 Experimental and reproducibility details。）

局部接口输入通常为 $X\in\mathbb R^{B\times N\times C}$，代码 reshape 为 $[BN,C]$，沿图片和 token 聚合，每通道一组统计，包括到达该接口的 CLS 与 patch token。全局接口只取最终 post-LN、分类头前的 CLS 向量，形状为 $[B,C]$；不是 logits。

## 3. 局部半强度，全局全强度

对每个通道，定义受限增益

$$r_c=\operatorname{clip}\!\left(\frac{\sigma_{s,c}}{\sigma_{t,c}+\epsilon},1/3,3\right),$$

并修正

$$\hat x=(1-\lambda)x+\lambda\bigl[(x-\mu_t)\odot r+\mu_s\bigr].$$

局部分支在最后四个 Transformer block（默认编号 8–11）的全部 `attn.qkv`、`attn.proj`、`mlp.fc1`、`mlp.fc2` 的量化输入前执行，$\lambda=0.5$，共 16 个接口。半强度指恒等映射与完整修正混合，不是只选择其中一半接口。随后仍由原冻结量化器处理 $\hat x$。

全局分支对最终 CLS 使用同类仿射，强度为 1。论文的动机是局部强行完全回源可能抹掉目标域特征并影响后续块；CLS 已到末端，仅供冻结分类头消费，适合更完整的分布对齐。这是对应协议下的经验设计，不能推出任意任务都应全强度校正 CLS。

教学例：$\mu_s=0,\sigma_s=2,\mu_t=1,\sigma_t=1,x=3$，忽略 $\epsilon$ 得 $r=2$，完整修正为 4，半强度修正为 3.5。量化步长仍未改变，但进入该网格的值改变了。

## 4. 先校正还是先更新，决定第一批行为

局部与全局采用不同次序：

| 分支 | 当前批用什么统计 | 随后做什么 |
| --- | --- | --- |
| Local | 源初始化或之前批次的状态 | 先修正，再用当前 hook 修正前的 $x$ 更新状态 |
| Global CLS | 已纳入当前 CLS 批的状态 | 先更新，再修正并分类 |

局部首批的旧状态等于源统计，修正近似恒等；全局首批即可适应当前图像。局部延后一批避免用本批统计归一化自身，并减小类别偏置/估计噪声向后续层传播；两种顺序的取舍由论文 branch-lag 消融支持，不是一般最优性定理。

“修正前的输入”仅指当前 hook 尚未改写的值，它可能已经受到上游 hook 的影响，不是另跑一条全网络未适配路径。这样不直接对本 hook 的 $\hat x$ 再统计，但也不能说各接口状态完全没有前后依赖。

## 5. 论文的标准差简式与代码的二阶矩要分开

论文 Method 用 $\mu_t\leftarrow(1-\alpha)\mu_t+\alpha\hat\mu$、$\sigma_t\leftarrow(1-\alpha)\sigma_t+\alpha\hat\sigma$ 表示累计。固定代码的 canonical stream 路径则维护

$$m\leftarrow(1-\alpha)m+\alpha\hat\mu,\qquad q\leftarrow(1-\alpha)q+\alpha\widehat{\mathbb E[x^2]},$$

$$\sigma_t=\sqrt{\max(q-m^2,\epsilon)}.$$

源初始化为 $m_0=\mu_s,q_0=\sigma_s^2+\mu_s^2$；source 计作一个伪 batch。累计时 $\alpha=1/(n+1)$，其中 $n$ 为此前包含源伪批的计数，首个测试批权重为 $1/2$。脚本 `run_full50k_table1_seed.sh` 与 `run_cumulative_appendix.sh` 配置 `stream_ema`、`stream_lag`、`nwarm=0` 和 `recal_cumulative`，不能仅按 Python 构造器默认值解释正式配置。

教学例：源均值 0、标准差 2，首批均值 2、标准差 1。二阶矩等权合并得 $m=1,q=(4+5)/2=4.5$，故 $\sigma=\sqrt{3.5}$；直接平均标准差则为 1.5。前者计入跨批均值差，二者不是同一个估计器。代码另有 Welford pooled 方差分支，也不能据其存在就称默认配置使用 Welford。

累计版本对**批次**等权；批大小变化时不等于所有 token/图片等权。持续变域实验改用固定遗忘率 $\alpha=0.1$，以跟踪变化，保留历史与跟随新域之间存在取舍。episodic 协议在 corruption 间 reset，continual 协议则携带状态，二者结果不能混用。

## 6. 单图、误差与稳定性的限制

batch 1 时局部仍有多个图像 token 可估计通道统计；CLS 只有一个向量，单批方差退化，需要源初始化、历史二阶矩和数值保护。论文报告其 batch 1–128 测试准确率变化较小，只是指定 ViT/数据/状态协议下的证据，不保证任意单图流的估计可靠。

增益裁剪限制乘法部分，$\lambda=0.5$ 时有效斜率为 $0.5+0.5r$；它不单独限制任意均值漂移产生的平移，也不保证分类准确率或所有状态在任意流上有界。源统计不适合目标任务时，回源还可能擦掉有用变化。

固定网格的高分辨率均匀噪声近似中，舍入项常写 $\Delta^2/12$，但这不是任意分布下误差严格不变的定理。实际误差还与码占用和裁剪有关。QuAR 的目标是恢复工作分布及后续决策，不能简化成“缩小了量化步长”或“每个激活的量化 MSE 必然下降”。（Method 的 Analysis 及其假设。）

## 7. 单次前向仍有实测成本与部署条件

主实验为 ViT-B、ImageNet-C、严重度 5、15 类 corruption、batch 64；默认在 corruption 间重置状态。量化采用 PTQ4ViT 的 W6A6/W8A8 与 AdaLog 的 W4A4/W3A3。这是视觉分类证据，不能自动推广到 LLM/VLM 自回归状态。

附录 cost 表报告 TITAN RTX、W6A6 ViT-B、batch 64 的每图延迟：No Adapt 为 6.0 ms，QuAR 为 6.6 ms，约 $1.10\times$。分片原地仿射（`quar_local_chunk 2`）下峰值由 1600.91 增至 1601.08 MB；若为整个接口新建校正副本，`fc2` 的宽激活可额外占约 148 MB。约 170 KB 统计状态不能代替全部运行时成本。

这些数字来自作者的浮点 QDQ PyTorch 框架，不是本轮复现，也不是整数内核部署的通用绝对延迟；本轮未核 Jetson 全路径。无需额外 forward 不等于没有额外计算或临时内存。

与 [TTQ](ttq.md) 相比，QuAR 冻结权重编码与网格，只在线改激活；与 [CentriQ](centriq.md) 相比，它不是逐 token 均值分解，而是借源统计和测试流状态恢复通道分布。相关轴与状态选择见 [校准数据与量化范围](../theory/calibration-and-range-selection.md)。

## 来源身份

- Test-Time Adaptation of Quantized ViTs via Single-Pass Quantizer-Aligned Recalibration，`arXiv:2610.08358v1`，`https://arxiv.org/abs/2610.08358v1`。
- chahh9808/QuAR，`commit 6e27394d773466c5706722fcd26cb9bce8241ecd`，`https://github.com/chahh9808/QuAR/tree/6e27394d773466c5706722fcd26cb9bce8241ecd`。
