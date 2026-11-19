---
title: ROCOB：为固定量化权重选择低秩补偿方向和预算
type: method
tags:
  - ptq
  - low-rank
  - reconstruction
  - calibration
sources:
  - raw/papers/2026-11-19/rocob
  - raw/repositories/2026-11-19/rocob
updated: 2026-11-19
---

# ROCOB：为固定量化权重选择低秩补偿方向和预算

ROCOB 对已经量化的线性层加一个低秩旁路。它从原权重和量化权重的差出发，先沿校准输入最容易放大的方向补偿（PAC），再在第一步留下的权重残差上做一次普通截断 SVD（OGC）。全模型预算先给每个投影基础 PAC 和固定 OGC，再按各投影的收益和成本分配额外 PAC（GSEM）。求旁路需要校准前向和矩阵分解。部署时保留量化主体和低秩因子，在主路输出上加旁路结果。

## PAC 与 OGC 各自控制哪种误差

沿用论文的行输入约定。$W,Q,\Delta W=W-Q\in\mathbb R^{d_i\times d_o}$，$Q$ 是冻结的量化主体解码值。$X\in\mathbb R^{N\times d_i}$ 为补偿阶段实际收集的 $N$ 个输入 token，$H=X^\top X/N$ 是未中心化二阶矩。原文主推导用未归一化的 $X^\top X$，附录 D 用有效 token 平均固定各层能量尺度。

1. **PAC 先匹配校准输出。** 对给定 $r_p$ 求 $\min_{\mathrm{rank}(\Theta)\le r_p}\|X(\Delta W-\Theta)\|_F^2/N$。令 $Y=H^{1/2}\Delta W$，$\Pi_r$ 表示保留最大 $r$ 个奇异分量。截断 $Y$ 后用平方根的逆映回，得到 $\Theta_p=H^{-1/2}\Pi_{r_p}(Y)$。$H$ 奇异时，截断矩阵的列仍在 $H^{1/2}$ 的像空间内，所以用 Moore–Penrose 伪逆就能实现这份截断，校准零空间分量可取零。理论上它与 [EoRA](eora.md) 或 [QERA-Exact](qera.md) 在同一输入度量和残差上的加权解等价。若用 $H+\lambda I$ 计算两侧平方根，所最小化的输出误差还加了 $\lambda\|\Delta W-\Theta\|_F^2$。（§3.2.1、式 (2)–(4)，附录 D–F。）
2. **OGC 在剩下的权重中补强。** 形成 $E=\Delta W-\Theta_p$，再取 $\Theta_g=\Pi_{r_g}(E)$。这里的正交性来自截断 SVD 的保留与舍弃方向。算法对全部 $E$ 截断，保留分量可以来自校准已覆盖的输入方向。算法没有显式做输入零空间投影。（§3.2.2、附录 H.2。）
3. **合成旁路。** 设 $\Theta_p=A_pB_p$、$\Theta_g=A_gB_g$，以两组因子在秩轴上的拼接 $A=[A_p,A_g]$、$B=[B_p;B_g]$ 存成单一旁路，计算 $xQ+(xA)B$。秩至多 $r_p+r_g$，保存因子时用的宽度是这两者之和，逆白化已经并入 PAC 因子。（§3.2.3，式 (6)。）

**固定 PAC 后加 OGC 的保证。** 若 $P$ 是 $E$ 保留的右奇异向量投影（作用在输出侧），$\Theta_g=EP$，最终残差为 $E(I-P)$。对任意输入二阶矩 $S\succeq0$，因为 $P(I-P)=0$，Frobenius 内积中的交叉项经 trace 循环移位为零。因此 $\|S^{1/2}E(I-P)\|_F^2=\|S^{1/2}E\|_F^2-\|S^{1/2}EP\|_F^2$。这个结论假设 PAC 固定、SVD 截断和算术精确，而且输出通道等权。（附录 H，命题 H.5。）

在相同逐投影总秩和同一拟合度量下，精确纯 PAC 已经最小化该局部目标。混合旁路把部分 PAC 秩换成 OGC，PAC 后的 $E$ 会改变，价值需要在目标输入上验证。附录 H 在目标二阶矩形如 $\alpha H+\beta P_{\ker H}$ 时，将目标重建误差拆成校准可见分量与零空间分量，其中 $\alpha,\beta>0$。用两条固定谱收益来分析 PAC/OGC 的秩切分是进一步的模型假设。实际顺序求解中的 OGC 谱会随 PAC 秩改变，GSEM 只调 PAC 增量。

**教学例。** $\Delta W=\operatorname{diag}(4,2,1)$、$H_{\rm cal}=\operatorname{diag}(0.01,4,4)$，总秩为 2。全 PAC 选方向 2、3，留下方向 1，校准误差平方为 0.16。PAC1 先选方向 2，再用 OGC1 按剩余权重选方向 1，留下方向 3，校准误差平方为 4。若目标输入的二阶矩是 $\operatorname{diag}(1,4,4)$，两者的目标误差变为 16 与 4。这说明同一参数预算下的方向选择可以随输入覆盖改变排序，任务准确率还需独立检验。

输出有方向偏好时也可反转。假设 PAC 后 $E=\operatorname{diag}(2,1)$、输入 $x=(1,1)$。加 OGC1 消掉第一方向，平方输出误差从 $5$ 降至 $1$。若任务只读输出方向 $v=(1,-2)^\top$，该方向上的平方误差却从 $(2-2)^2=0$ 升到 $(0-2)^2=4$。这个教学反例给出一个普通输出重建改善却无法推广到敏感方向的原因。

## 在相同新增参数上调秩

每个投影 $\ell$ 增一阶需 $\nu_\ell=d_{i,\ell}+d_{o,\ell}$ 个参数。先为每个投影预留 $(r_0+r_g)\nu_\ell$，此时只记账。剩余容量 $B_{\rm inc}$ 用来分配 PAC 增量 $\delta_\ell\in\{0,\dots,\delta_{\max}\}$，秩还须落在可用谱范围内。已用量为 $\sum_\ell \nu_\ell(r_0+r_g+\delta_\ell)$。分配所用的谱来自白化后的原量化残差 $Y_\ell=H_\ell^{1/2}(W_\ell-Q_\ell)$，使用和随后 PAC 相同的度量。多分 $\delta$ 的收益是从第 $r_0+1$ 起取 $\delta$ 个奇异值的平方和 $E_\ell(\delta)=\sum_{k=1}^{\delta}\sigma_{\ell,r_0+k}^2$。平方来自 Frobenius 能量，能谱按降序，收益边际递减。

不同投影的秩成本不同，简单比较当下收益/参数有可能错过最优组合。例如余额 6，两个各可加一阶的投影成本分别为 6 和 4、收益为 10 和 7，按比率先加后者会留下 2 个花不了的预算。GSEM 用动态规划避免这一点。取所有投影秩成本的最大公约数 $\gamma$，所有可达成本都是它的倍数。令 $b=\lfloor B_{\rm inc}/\gamma\rfloor$ 为压缩后容量。对每个投影枚举其可选增量，在「之前模块的精确成本状态」上加相应收益与 $\delta\nu_\ell/\gamma$ 成本。初始只有成本 0 可达，最后从不超 $b$ 的最佳状态回溯每个模块的增量。向下取整保留原可行集合，允许预算有剩余。拿到增量后，用最终秩 $r_p=r_0+\delta_\ell$ 求对应 PAC，再从该 PAC 留下的 $E$ 求 $r_g$ 阶 OGC。GSEM 精确优化的是这组约束下的 PAC 谱能量，任务分数、推理时延及 OGC 方向由其他步骤决定。（§3.3、式 (7)–(11)、附录 J 算法 1。）

## 固定代码从 GPTQ 主体到可加载旁路

论文主实验是 W4A16 的 GPTQ 与 GPTAQ。所读作者仓库提供另一个范围更窄的端到端入口。它面向稠密 Qwen3、单张可见 CUDA GPU、无填充分组投影，只接受对称 W4A16 G128 GPTQ。代码校验已安装 GPTQModel 的来源 commit `6c3e279867a473e39be0329555215fd6bcffae55`；该依赖的内部执行和设备行为未在本轮运行。

1. **Quantize。** 输入本地原模型快照与校准 token ID。使用 FP16、顺序量化、batch 1、GPU packing，GPTQ 阻尼 0.05、重试增量 0.01。写出 packed 权重和绑定来源、量化输入及模块规格的清单。（`gptq.py::quantize_command`、`gptq_replay.py::quantize`。）
2. **Profile。** 输入同一浮点快照、已保存的 GPTQ 模型和另一份可不同的补偿 token ID。读解包的 `wq` 与 `w_wq_diff`，对无 padding 的输入累计 $X^\top X/N_{\rm valid}$，$N_{\rm valid}$ 由全份补偿输入的 token 数给出。每个已处理的投影回填的是 FP16 解码的 `wq`，以此回放后续子集和下一层。收集发生在任何 PAC/OGC 被加入之前，因此统计对应该快照的稠密量化回放。逐投影写 FP32 权重残差和 Gram 到 cache，另记实际秩成本以及经阻尼度量的未平方 PAC 谱。PAC 阻尼默认单次 $0.05\,\operatorname{mean}(\operatorname{diag} H)$，与主体 GPTQ 的阻尼重试用途不同。（`gptq_replay.py::profile`、`ProfileProcessor.gram_contribution/process`、`compensation.py::_pac_geometry`。）
3. **Allocate 和 Adapter。** 固定秩或 GSEM 两路都从同一 profile 取数据。GSEM 先平方储存的谱，再算前缀收益，平分时优先较小的实际成本。构造时在 PyTorch 的 $d_o\times d_i$ 权重布局下从右乘白化因子，特征分解用 FP64、SVD 和构造用 FP32，按数值谱门槛做伪逆，两个因子最终转 FP16 并沿秩拼接。公开代码对 PAC/OGC 均调用 `torch.linalg.svd(full_matrices=False)` 再取前几项。论文表 7 的低秩 SVD 计时不能套到此调用。导出将 adapter、base 和 profile 按清单哈希绑定，并核对保存张量的真实元素数。（`gptq.py::allocate_command/adapter_command`、`budget.py`、`compensation.py`。）
4. **Load。** 校验 GPTQ 主体与适配器的匹配关系，将其交给 GPTQModel Torch 后端，检查装载后因子的转置形状和 dtype，并关闭已挂载投影的 dequantized weight cache。公开示例是 Qwen3-1.7B W4A16，固定 PAC14+OGC2，或以相同总上限 $16\sum_\ell\nu_\ell$ 从 PAC10+OGC2 分配额外 PAC，每个投影增量限 0–8。README 的 WikiText-2 与 C4+GSM8K 是此例的量化/补偿数据建议，主体、profile 和 rank plan 均由实际输入决定。复建论文各实验的 rank plan 还需匹配的谱、固定秩和增量上限。（`gptq.py::load_adapter` 与 README。）

## 论文表格可用到哪里

作者用 lm-evaluation-harness 比较 BF16、仅量化及同新增参数上限的 LoRC、EoRA、ROCOB，模型为 Qwen3-0.6B/1.7B/4B-Instruct-2507/8B、Llama-3.2 1B/3B Instruct，Qwen3-14B 另测两项。表 1–2 的任务为 ARC-C/E、GSM8K、MathQA、SocialIQA，GSM8K 用 exact match，其他用所述选择题准确率。校准依循作者引用的 EoRA 构造，表 5 另对 16、32、64 条长度 2048 的补偿校准做对照。正文缺逐主表设置的校准样本和设备配置。

- Qwen3-1.7B、GPTQ W4A16 的五任务均分从 47.82（仅量化）到 49.07（EoRA）和 49.80（ROCOB），BF16 为 53.29。Qwen3-8B 的 GPTAQ 平均由 EoRA 64.18 对 ROCOB 64.16，收益有工作点差异。表 6 用 ARC-E 样本替换目标校准后，Qwen3-1.7B 的 GSM8K 为 ROCOB 57.32、EoRA 55.56，高于同表仅量化 53.30，但低于原校准的 ROCOB 62.24。（§4，表 1–3、6。）
- 附录 B 的 SpinQuant 只测试 PAC+OGC 的迁移。Bits 为 2/3，报告 WikiText-2/C4 PPL。八行中七行最低，例外为 Llama-2-7B-chat 的两位 WikiText-2，9.88 对原 SpinQuant 9.84。表 9 没列激活/KV 设置和迁移的任务分数，主表 W4A16 的 GSEM 结果与公开 GPTQ W4A16 入口均无法直接用于解释这八行。
- 表 7 测主导谱构造时间，低秩 PAC+低秩 OGC 一行平均 876.23 ms 对 EoRA 的 874.52 ms，另报 DP 为毫秒级。这些时间是分解子步骤，和加载产物后的旁路算力开销属于不同阶段。FP16 因子实际载荷为 $2\sum_\ell\nu_\ell(r_{p,\ell}+r_g)$ 字节，另计元数据，推理还要做两次低秩乘法与一次累加。公开实现未有已核的匹配设备计时。

上述数学结论针对固定输入的线性重建，数值结果为作者报告。改变主体、校准回放或因子 dtype 后，应使用实际还原路径重测。固定预算下怎样把方向选择和层间分配逐一隔离，见[低比特表示设计](../research/low-bit-representation-design.md)。

## 来源身份

- *ROCOB: Dual-Manifold Alignment with Optimal Budgeting for Training-Free PTQ Recovery*，IJCNLP-AACL 2026 正式版，ACL Anthology 2026.aacl-long.158，pp. 3491–3512，`https://aclanthology.org/2026.aacl-long.158/`。§1–4、附录 A–J 的所列方法、对照及理论。
- brinenick511/ROCOB，commit `b62c99bbc1d06c202298665b9ca3f7577178bd17`，`https://github.com/brinenick511/ROCOB/tree/b62c99bbc1d06c202298665b9ca3f7577178bd17`。README 与 GPTQ 四阶段、因子求解和已发布装载端的静态核对。
