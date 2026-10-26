---
title: QSelect：固定格式下按最终输出选择量化器组合
type: method
tags:
  - ptq
  - quantizer-selection
  - calibration
  - deployment
sources:
  - raw/papers/2026-10-26/qselect
updated: 2026-10-26
---

# QSelect：固定格式下按最终输出选择量化器组合

QSelect 从同一浮点模型的 AWQ、GPTQ、AutoRound 量化版本中逐模块选择，组合成一个固定的低比特模型。位宽、组长和整数存储格式相同，选择的是量化器家族生成的具体候选。它在当前组合模型中临时替换模块，用最终 next-token 分布相对 BF16 参考的前向 KL 评分，再决定是否提交。

依据 *Compressing Onboard Language Models for Space Robots under a Behavioral-Fidelity Requirement*，arXiv:2610.29302v1。航天场景提出固定产物与参考行为保持的要求，实验仅在地面 GPU 上使用通用文本和推理任务；未验证空间机器人任务、飞行硬件或故障条件。搜索在部署前完成，推理时没有动态选择器或模型集成。

## 1. 候选必须是可独立替换的同接口模块

先用若干量化流程生成完整同质 checkpoint，再从中提取各线性层的候选。因此一个候选还继承原量化流程中的校准前缀和顺序，不能假定它只由该层原权重独立决定。

对 PyTorch 权重 $W[out,in]$，AWQ 的选择阶段有效权重为

$$\widehat W_{AWQ}=Q_b(WD)D^{-1},\qquad D=\operatorname{diag}(d).$$

搜索时用反量化的稠密有效权重；打包时保存 $Q_b(WD)$ 的码与尺度，并在输入执行 $x\mapsto D^{-1}x$。$d$ 是该模块的静态状态，不能在组合或导出时丢掉。GPTQ、AutoRound 则提供各自同格式的候选权重。（Candidate Bank、Ground Cost and Static Export。）

合法候选必须能把变换和状态封装在本模块内，保持相同输入输出语义。全局旋转、跨层变换、激活量化或不兼容格式不在论文范围；例如不能直接把 [LIRQuant](lirquant.md) 的全局残差旋转单层截取后放入本候选池。相同整数主体预算也不表示元数据逐字节完全相同，AWQ 还需输入尺度。

决策单元可以是一条线性投影、Attention/FFN 组件或整个 decoder block。同一单元内统一选一个家族，合法家族为各模块候选集合的交集。粒度越细，可组合空间越大，也需更多整网评分；它不同于[混合位宽分配](../theory/mixed-precision-allocation.md)。

## 2. 最终输出评分怎样反映已有组合

令 $a_l$ 表示模块 $l$ 选择的家族，$F(a)$ 为当前模型。在共同文本前缀的非 padding 预测位置 $\Omega$ 上，评分为

$$K(a)=\frac1{|\Omega|}\sum_{(x,t)\in\Omega}
D_{KL}\bigl(p_{ref,t}(\cdot\mid x)\|p_{a,t}(\cdot\mid x)\bigr).$$

使用完整词表、温度 1。参考 logits 一次计算后以 FP16 缓存在 CPU，评分时转 FP32 并做 log-softmax；候选 logits 与 KL 累加也使用 FP32。缓存约占 $O(|\Omega|V)$ 主机空间，不能只计一次教师前向而忽略整个词表缓存。

评分运行的是包含此前已接受选择的完整模型，不是把独立层误差相加。它能看到该次替换在当前组合中的后果，但仍只测试一个单元，无法保证找到必须多层一起变化才能改善的组合。

这里的分布比较固定共同前缀。平均 KL 为 $K$ 时，Pinsker 与 Jensen 可给平均位置 TV 不超过 $\sqrt{K/2}$ 的界，条件仍是这些前缀；不能据此保证自由生成行为、greedy ID 或答案正确率相同。评测关系见[同前缀分布一致性](../implementation/model-quality-evaluation.md#9.%20%E8%BE%93%E5%87%BA%E5%88%86%E5%B8%83%E4%B8%80%E8%87%B4%E6%80%A7%E8%A6%81%E5%9B%BA%E5%AE%9A%E5%89%8D%E7%BC%80%E5%92%8C%E6%8C%87%E6%A0%87%E5%8F%A3%E5%BE%84)。（Final-Output Fidelity Score、Requirements。）

## 3. 默认保真模式：何时提交替换

主协议从全 AutoRound 开始，按浅到深的 block 顺序，对 Q、K、V、O、gate、up、down 依次扫描一次：

```text
a = 初始的同质家族分配
Kcur = 最终输出KL(a)
for G in 固定顺序的决策单元:
    对每个合法家族r，计算 K(a中仅将G替为r)
    rbest = KL最小者，并列按 AWQ、GPTQ、AutoRound
    if Kbest < Kcur:
        提交 a[G] = rbest
        Kcur = Kbest
return 固定分配a
```

临时评分不修改已经提交的分配；拒绝后继续下一个单元。因此校准集上的已提交 KL 单调不增。一次扫描是预算选择，不是收敛，更不是全局最优；初始化、扫描顺序、候选池和数据都可能改变最终模型。（算法 1、Search Protocol。）

**教学例：**初始分配 AA 的 KL 为 0.20。单改第一模块得到 BA 为 0.18，接受；再改第二模块得到 BB 为 0.19，拒绝。即使第二模块在 AA 上单独替换的 AB 为 0.17，也不能在到达 BA 后继续使用旧的 0.17 评分。另取一组独立数值：AA 为 0.20，BA/AB 为 0.22/0.21，BB 为 0.10；从 AA 单步替换都会变差，故单调搜索无法到达更好的 BB。

## 4. 带标签模式改变了什么约束

Target-adapted 模式额外用目标答案的 teacher-forced、按答案 token 平均 NLL，记为 $T(a)$。它不是自由生成准确率，也不按题目等权平均。

每个单元先保留 $K_r\le1.01\min_{r'}K_{r'}$ 的候选，再从中提出 NLL 最低者。满足以下任一分支才接受：

$$K_{new}\le0.999K_{cur},$$

或

$$K_{new}\le1.002K_{cur}\quad\text{且}\quad T_{new}\le0.997T_{cur}.$$

1% 短名单、0.1% KL 改善、0.2% KL 容忍和 0.3% NLL 改善是预先固定的经验规则，不是理论最优阈值。单步容忍不构成整轮相对初始 KL 的统一上限；多次允许上升可以累积。

附录算法还规定：短名单只有一个候选时不计算它的 NLL，只能经 KL 改善分支接受；如果接受而未算 NLL，当前 NLL 缓存标为失效，下一次使用前补算。提出的最低 NLL 候选被拒后不尝试 runner-up。因此不能把方法改述为“枚举所有候选，找到任意满足分支者”。多数粒度、顺序、导出及 7B/8B 耗时研究使用这个模式，不是默认无阈值模式。（Target-Adapted Mode、附录算法 2。）

## 5. 作者实验怎样解释

研究对象为 DS-R1-Distill-Qwen-7B、Llama-3.1-8B、Llama-3.2-3B，W3/W4 权重、BF16 激活、组长 128，embedding、norm、head 不量化。三家族共享候选校准清单，但 AWQ/GPTQ/AutoRound 的有效 token 数、迭代数和计算预算不同；比较的是该候选池，不能代表各算法最强配方。GPTQModel 为 7.1.0，AutoRound 为 0.13.0。（Experimental Setup。）

候选生成用 128 条 C4、每条 2048 token；选择 KL 使用另外的 64 条、每条 1024 token。三个 calibration-bank replicate 为 17/23/41。留出 PPL/KL 在五语料上分别算，再取语料指标的算术平均和最大值；平均 PPL 不是把所有 token 合并后的 PPL。Code/Math/Wiki 为来源记录不完整的本地稳健性语料，不能写成标准公开 benchmark。

以直接测量的 Llama-3.2-3B W3 三次均值为例：

| 配置 | 五语料平均 PPL | 五语料平均 KL | Micro 准确率（%） |
| --- | ---: | ---: | ---: |
| AutoRound | 15.13 | 0.527 | 36.13 |
| 带标签 QSelect | 12.92 | 0.408 | 40.60 |
| 保真 QSelect | 12.21 | 0.367 | 39.02 |

更低 KL 与更高任务准确率未必同向。Micro 汇集 18255 题，受 MMLU 大样本数主导；Macro 才对六任务等权。带标签模式的 proxy 来自部分被测任务家族的训练/development split，是已知任务适配。自定义无 chat template 的字母答案计分、greedy 256 token 预算也不与标准 harness 数字直接比较。7B/8B 的部分默认模式表值是从配对变化推得，未给标准差；不能把整张主表都写成直接测量且统计显著。（主表、Protocol Details、Limitations。）

## 6. 搜索成本、打包与运行成本

每个单元的每个候选都需整网前向；若有 $U$ 单元、$R$ 家族、$N$ 评分 token，默认模式约为 $UR$ 次相应前向。候选生成和 $O(RP)$ bank 存储另计；固定宽度、无前后缀缓存时，深度增加会同时增加单元数与单次前向计算量，不能只说总成本随深度线性增长。

单 A800-SXM4-80GB 上，作者报告 Llama-3.1-8B W3 模块级带标签搜索 3.12 小时；3B 默认模式平均 83.9 分钟，均不含候选生成。更细粒度并非所有指标都更好，多轮扫描也不保证费用值得。（Ground Time Versus Fidelity。）

导出每组保存低比特码、FP16 scale、固定的对称零点字段，并有 int32 group index；AWQ 另存输入尺度。对称“无数值零点”不意味着打包 layout 中没有该字段。replicate 17 的带标签产物相对 BF16 文件减少约 63%–70%，但 W3 时未量化部分约占剩余产物 43%–46%。同一单次 forward 的峰值 CUDA 内存只减少约 24%–28%；测试为 batch 1、长度 2048、无 KV、含加载，并在执行时反量化权重，不是优化的低比特服务 kernel。文件压缩不能换算成相同运行内存或速度收益。（Deployment Analysis。）

[YAQA](yaqa.md)用最终输出曲率近似指导一次舍入，QSelect 直接测当前完整组合的最终 KL 来选择现成候选。它们分别改变候选生成和候选选择，只有格式、变换封装及数据协议兼容时才能讨论组合。

本次研读正文、两算法、协议和主要质量/开销/导出表，未逐格复算全部附表或核匹配作者实现。模型与 tokenizer 的上游 commit 未 pin、候选成本未匹配、自由生成与实际飞行任务未验证等限制按原论文保留。

## 来源身份

- Compressing Onboard Language Models for Space Robots under a Behavioral-Fidelity Requirement，arXiv:2610.29302v1，`https://arxiv.org/abs/2610.29302v1`；§3–7、算法 1 与附录算法 2、Protocol Details；顺序评分例和单步/累计约束区别为整理者展开。
