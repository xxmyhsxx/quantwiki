---
title: PN-Mix：以查询与键的通道对范数分配 Key cache 精度
type: method
tags:
  - kv-cache
  - mixed-precision
  - sensitivity
  - packing
sources:
  - raw/papers/2026-10-21/pn-mix
updated: 2026-10-26
---

# PN-Mix：以查询与键的通道对范数分配 Key cache 精度

PN-Mix 为 RoPE decoder-only 模型的长输出推理压缩 KV cache。它在每次输入的 prefill 阶段，同时观察 query 与 key 的二维 RoPE 通道对，选出值得高精度保存的 K 通道对；随后整段 decode 复用这份选择。K 的高低位宽、低位修正、开头 sink 和近期浮点缓冲共同构成实际方案。

与按页重选通道的[Kitty](kitty.md)相比，它改变了重要性代理、分配单位和选择生命周期。方法保留 token，不进行缓存淘汰；其主要作用是扩大有限显存内可容纳的长度和批量，同批量延迟未必比 FP16 更好。本文依据 arXiv:2610.19605v1 的分析、方法、代表评测和实现/预算附录，尚未取得独立可执行作者实现，也未运行模型或内核。

## 1. 为什么 K 的精度分配需要看 query

固定一次 attention 调用的 query，只量化 K，则 $\Delta Z=Q\Delta K^\top/\sqrt d$。相同 K 重构误差沿不同 query 方向可能产生不同 logit 误差；还要经过 softmax 与 V 加权，才进入输出。完整区别见[Attention 误差传播](../theory/attention-quantization-error-propagation.md)。（§4.2。）

RoPE 在二维通道对内旋转。以逻辑配对记号 $q_i^t,k_i^s\in\mathbb R^2$ 表示 query 位置 $t$ 与 key 位置 $s\le t$ 的第 $i$ 对；下文均取 RoPE 后数值。论文写作相邻下标，具体张量布局仍须对应模型真实的 RoPE 配对。

暂省去共同因子 $1/\sqrt d$，有

$$q^t(k^s)^\top=\sum_i\|q_i^t\|\|k_i^s\|\cos\phi_i^{t,s}.$$

量化使 key 对范数从 $\|k\|$ 变成 $\|k\|+\epsilon$，夹角余弦从 $\cos\phi$ 变成 $\cos\phi+\delta$。对 $\|k\|>0$ 定义 $\rho=\epsilon/\|k\|$，原值减重构值的 logit 变化为

$$-\sum_i\|q_i^t\|\|k_i^s\|(\delta_i^{t,s}+\rho_i^s\cos\phi_i^{t,s}+\rho_i^s\delta_i^{t,s}).$$

这是保留交叉项的展开。括号中的实际径向/角度误差要先量化才知道；量化前能观察的 $\|q_i^t\|\|k_i^s\|$ 因而被用作敏感性代理。它不是实际 logit 误差本身，也不包含全部 softmax、V 和下游影响；零范数时可直接使用内积差，不能代入未定义的相对误差。（§4.2，logit difference 式。）

两通道分到相同位宽，保留的是 RoPE 对这一分配单位；实际仍逐标量量化，不是把两个数编码成一个向量码字。

## 2. 从因果配对统计简化为 prefill 评分

直接在所有 $s\le t$ 上平均范数乘积，会保留 query 与历史 key 的因果配对，代价也随配对数增加。PN-Mix 分别取 query、key 范数的 token 均值，再相乘；这改变了统计对象，不是把一般联合期望恒等分解。（§4.2–4.3。）

GQA 中，query head $h'$ 通过 $g(h')$ 共享 KV head $h$。每层、每个请求在 prefill 计算

$$
\bar q_{h',i}=\frac1{T_p}\sum_t\|q_{h',i}^t\|,\qquad
\bar k_{h,i}=\frac1{T_p}\sum_s\|k_{h,i}^s\|,
$$
$$\sigma_{h,i}=\frac1{|g^{-1}(h)|}\sum_{h'\in g^{-1}(h)}\bar q_{h',i}\bar k_{h,i}.$$

$T_p$ 为 prefill 长度。按 $\sigma$ 为每个 KV head 取最高比例 $r$ 的通道对，保存二值 mask，大小为 $B\times L\times H^{kv}\times(d/2)$ bit。它随请求内容而变，随后固定到该请求 decode 结束；不依赖额外离线语料校准，也不在每页重新选择。（§5.1。）

作者先用完整序列 oracle 统计比较评分，再用 prefill 估计评价可部署选择。prefill 与完整序列选择接近、长解码重合度未系统下降，属于所测模型/输入的观察，不保证任意后续主题变化仍保持最优。可分离评分与因果联合评分在所测两组输入上排序接近，也不证明二者普遍等价。（§4.2–4.3、附录 C/D/L。）

## 3. 选择固定后，缓存怎样逐步生成

默认配置保留 K/V 开头 $N_s=32$ 个 sink token 和容量 $N=128$ 的 FP16 残余缓冲。缓冲满时，把待提交历史 K 沿 token 轴分为每通道 $G$ 个元素一组；选中通道对用 $b_H$，其余用 $b_L$。V 则按 token 沿特征轴分组，使用统一 $b_V$。sink 与未提交浮点缓冲继续直接参与 attention。（§2、§5.2。）

固定的是高精度通道对身份，不是量化尺度。新历史组仍独立求 min/max 和量化参数，已提交页不因新的 query 再重新量化。论文以逻辑流程说明缓冲与提交，本页没有据此推定未取得实现的页边界、并发调度或空缓冲细节。

对普通 $b$-bit 组，范围为 $[a,b_{\max}]$ 时，用 $s=(b_{\max}-a)/(2^b-1)$、浮点偏移 $z=a$ 恢复 $\widehat x=sq+z$。这里的偏移不是整数 zero-point。低位支路为 1 bit 时，PN-Mix 改用

$$s=\frac{b_{\max}-a}2,\qquad z=\frac{3a+b_{\max}}4.$$

两码点因而是 $a+(b_{\max}-a)/4$ 与 $a+3(b_{\max}-a)/4$，即两个等宽区间的中点。例：$[0,2]$ 的两点为 0.5、1.5，普通 1-bit min–max 则为 0、2。中点修正偏向减小区间内部误差，同时会对端点产生误差，不是对任意分布都更优。（§5.2，1-bit correction 式；例子为教学展开。）

## 4. 三位与一位的整数码如何打包和读取

论文附录 G（Kernel Implementation）描述 $b_H=3,b_L=1,b_V=2$ 的 Triton 路径。K 的所有通道都保存最低一位，按同一通道的 8 个连续 token 打包成一个 byte；高精度通道另存上面两位，每 4 个 token 打包成一个 byte。读取高精度码时重组 $q=q_{\rm low}+2q_{\rm hi}$，低精度码只用 $q_{\rm low}$；各通道仍使用其实际位宽对应的尺度和偏移。

所以最低位流不是一套独立的全通道 1-bit 近似再加数值残差，而是各自整数码的位平面拆分。高精度身份在 prefill 已固定，高位载荷只为选中通道存储；一次性 mask 不再按页复制。V 沿通道每四个 2-bit 值装入一个 byte。

decode 通过两个 Triton kernel 分别计算 QK 和 AV，处理 sink、量化区和残余缓冲；量化区在片上解包、反量化后立即参与点积，不将整份反量化 KV 写回全局内存。该说明不等于在原生 INT1/INT3 Tensor Core 上直接做 attention。本项目只读了论文实现说明，未核独立源文件或编译产物。

## 5. 2.26 bit 算的是什么

取选中比例的实际值 $r_{\rm eff}=2\lfloor rd/2\rfloor/d$，量化 K 区的平均成本为

$$b_{\rm mix}=r_{\rm eff}b_H+(1-r_{\rm eff})b_L+32/G.$$

$32/G$ 来自每通道每历史组一个 FP16 scale 和一个 FP16 偏移。再计 sink 和一次性 mask，论文报告口径为

$$
\bar b_K=\frac{16N_s+T_qb_{\rm mix}}{N_s+T_q}
+\frac1{2(N_s+T_q)}.
$$

$T_q$ 是已量化 token 数；残余缓冲的存储和元素数都从该平均值排除。mask 每 head 有 $d/2$ bit，分母有 $(N_s+T_q)d$ 个 key 元素，得到最后一项。真实显存还须加实际残余、预分配空位、页表、V、模型权重和中间张量。（附录 H，Average Key Bit-Width Calculation and Method Configurations。）

PN-Mix (1) 使用 $b_H=3,b_L=1,r=50\%,G=128$，纯码平均 2 bit，加组元数据为 2.25；在 $N_s=32,T_q=32768$ 的论文口径下约 2.2634，报告为 2.26。PN-Mix (2) 使用 $r=40\%,G=64$，在 $d=128$ 时选 25 对，即 50 个通道，$r_{\rm eff}=50/128$，计 sink 后约 2.29。

这些都是 **K** 的平均位数。标准任务表让 V 保持 FP16；AIME 表另列 V 为 FP16 和 2-bit 两种设置。不能把 2.26 当作整份 KV cache 都是 2.26 bit，也不能从这个排除残余的长期平均直接算短请求显存。

## 6. 质量结果支持哪些设计判断

标准任务覆盖 Llama-3.1-8B-Instruct、Qwen3-8B/32B、Qwen2.5-14B-Instruct 的 GSM8K、MATH-Algebra、HumanEval、GPQA-Diamond，生成上限 4096，报告五次运行；AIME24/25 覆盖 R1-Llama-8B、Qwen3-8B、R1-Qwen-7B，温度 0.6、top-p 0.95、top-k 20、生成上限 32768，每题十条回复。（§6.1、两主结果表。）

标准表 V=FP16 时，PN-Mix (1) 四模型平均准确率均距 FP16 不超过一个百分点。Qwen3-8B 的平均为 77.21%，FP16 为 77.85%，Kitty 为 74.43%。这是固定任务平均，并不保证每个任务都优于每个对照。

主比较让各方法落在约 2.25–2.4 个平均 K bit，但保留各自位宽设计，未严格等字节，也不都是原方法推荐工作点。部分 ChanMix profile 为作者重建；PolarQuant 被压到不同于其原推荐的两位设置。不能将这里的排序写成这些方法在任意预算下的优劣。（§6.2、附录 H。）

Qwen3-8B、PN-Mix (2)、V=FP16 的消融分别移除 sink、1-bit 修正、query 评分或一次性选择。作者报告最终配置较这些变体有更高平均指标，支持组件配合；它不把范数乘积变成精确任务敏感度，也不证明所有在线重选策略都会更差。（§6.3，消融表。）

## 7. 节省容量与同批量加速分开评价

单张 A100-SXM4-40GB、Qwen3-8B、PyTorch 2.4.1/CUDA 12.1/FlashAttention 2.7.4.post1 的效率实验，PN-Mix (1) 使用 3/1-bit K 和 2-bit V；Kitty 对照使用原始 4/2-bit、25% 提升比例。各方法预分配最大长度缓存。（§6.4、附录 E–H。）

batch=1、prompt=141、生成 32K 时，FP16 decode 为 1299 s，Kitty 为 2121 s，PN-Mix 为 2036 s；这说明本配置较 Kitty 改善，但比可装入显存的 FP16 慢。batch=32、同样 prompt/输出长度时，前两者 OOM，PN-Mix 用 37.12 GB 完成。论文的最高吞吐 2.37 倍比较来自 40GB 预算内各自可达到的最大批量，不能解释成相同 batch 的加速。

本页未复现上述质量、容量或速度，未逐格核全部扩展语言/长输入/Pareto 表；一次性选择的稳健性和 kernel 收益均保留模型、长度与后端范围。

## 来源身份

- *PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference*，arXiv:2610.19605v1，`https://arxiv.org/abs/2610.19605v1`。
