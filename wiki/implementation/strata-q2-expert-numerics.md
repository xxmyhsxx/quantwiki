---
title: Strata 的 Q2_0 专家：GGUF 块、CPU/GPU 数值路径与贡献汇合
type: implementation
tags:
  - moe
  - weight-quantization
  - kernels
  - data-format
sources:
  - raw/repositories/2026-10-25/strata
updated: 2026-10-26
---

# Strata 的 Q2_0 专家：GGUF 块、CPU/GPU 数值路径与贡献汇合

Strata 让同一份量化专家权重在 CPU 或 GPU 上计算，但“字节相同”只固定了权重表示，没有固定激活量化、浮点累加和非线性。要判断两条路径为什么可能不同，需要把一个专家从输入一直跟到 MoE 汇合，而不能只比较解码后的权重矩阵。

一个路由专家先用 gate/up 两个投影产生中间向量，再做 SwiGLU，最后由 down 投影回模型宽度。若输入为 $x\in\mathbb R^D$、专家中间宽度为 $F$，按权重行存储约定：

$$g=W_gx,\qquad u=W_ux,\qquad h=\operatorname{SiLU}(g)\odot u,\qquad p=W_dh.$$

$W_g,W_u$ 的形状为 $F\times D$，$W_d$ 为 $D\times F$。$p$ 是该专家尚未乘路由权重的输出；MoE 随后计算多个专家的加权和并加入 shared 分支。本文沿这条关系解释格式、运算与省略贡献三种影响。框架如何选择 CPU/GPU、传激活和保存状态，见 [Qwen 专家内存与执行](strata-qwen-expert-memory-and-execution.md)。

0.2.7.1 新增 ARM 平台，但本页数值参考仍固定在 0.2.4 的 x86 AVX2/CUDA 分支，未据此验证 ARM 或 Metal。canonical Q2_0 pack 与 native GGUF 类型的支持差别见 [统一内存与路由取舍](strata-unified-memory-and-routing.md)。

## 1. 固定一个有布局依据的专家

来源为 Strata `v0.2.4`、commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`。仓库的 `tests/data/native_experts/q2_0.txt` 保存 Qwen3.8-Flash-Next Q2_0 文件的布局：第 0 层 gate/up 与 down 均为类型 `42`，即本分支的 Q2_0；取 expert 0，$D=2560,F=640$。**布局样例不是完整权重。** 本地没有该 GGUF 的实际块载荷或它量化前的浮点权重，后文数值练习使用人工构造的合法块，不能当成此模型的输出或量化质量测量。

本课固定两个 token 在验证窗口中选中同一专家，各自的输入与结果分别保存；共享的是权重解包工作。窗口保持一个 group，不启用 `--spec-split`，并保持 `STRATA_DEC_BATCH` 开启。比较时固定输入 $x$、量化字节和 router 权重，先不跳过专家，不启用旋转或改变路由的实验选项。CPU 选 Strata 自有 AVX2 Q2 行内核，使用普通 `ActQ`；不使用 AVX-512、bit-plane 或实验性 Q8_0 oracle。CUDA 选 native expert 的 mode 0、sub16 行归约，分开计算 gate/up 与 SwiGLU，关闭 EXPDEC、旧 grouped/MMVQ 和 LFUSE 等替代分支。它是一组明确的核读条件，不代表所有机器的默认选择。

对应入口是 `expert_source.cpp:expert_pool_dispatch_multi`、`ExpertPool::run_split_multi_native` 和 `native_expert_grouped`。不能只读 `native_expert.cpp` 的通用 ggml 回退便得出 Q2_0 的 CPU 算术：`pool.cpp:1219–1240` 会进入 `q2_native_kernels → q2_rows_any` 的专用分支，输入也由 `act_quant_any` 准备。CUDA 所选分支在 `iq_kernels.cu:5071–5294`，汇合连接在 `verify.cpp:2118–2198`。

## 2. 从 GGUF 偏移找到一行里的 18 字节

这里的 Q2_0 是该分支的类型 `42`，不是 [GGUF 格式页](gguf-block-quantization-formats.md)中的 Q2_K。一个 Q2_0 块保存同一输出行沿输入维连续的 64 个权重：前 2 字节是 FP16 尺度 $d_w$，后 16 字节是两位码。每字节按低位到高位存四个码：

$$c_i=(\texttt{qs}[\lfloor i/4\rfloor]\gg 2(i\bmod4))\mathbin{\&}3,\qquad
\bar w_i=\operatorname{float}(d_w)(c_i-1).$$

码 `0,1,2,3` 对应 $-d_w,0,d_w,2d_w$。块总位宽为 $18\times8/64=2.25$ bit/weight，包含尺度开销。有限 FP16 尺度在这里可精确扩宽到 FP32，乘 $-1,0,1,2$ 也不需要额外近似；**格式误差发生在量化产物与原权重之间，读取编码不等于再量化一次。**（`third_party/ggml/ggml-common.h:186–192`；`include/strata/artifact/dequant.hpp:68–77`。）

例如，尺度 $d_w=0.5$ 的小端字节为 `00 38`，随后 16 字节均为 `e4`。`e4` 的四码是 `0,1,2,3`，整个块恢复为 $[-0.5,0,0.5,1]$ 重复 16 次。这是合法教学块，不是从模型抽出的参数。

| 投影 | 行数 × 行内权重数 | 每行块数 / 字节 | 单专家该矩阵字节数 |
| --- | --- | --- | ---: |
| gate | $640\times2560$ | $40$ 块 / $720$ B | 460800 |
| up | $640\times2560$ | $40$ 块 / $720$ B | 460800 |
| down | $2560\times640$ | $10$ 块 / $180$ B | 460800 |

原 GGUF 的 gate/up/down 是不同张量，各自包含专家维。若角色张量的起点为 $A$，专家编号为 $e$，一份专家矩阵大小为 $M$，行字节数为 $R$，第 $r$ 行第 $b$ 块在

$$A+eM+rR+18b.$$

布局样例给出的第 0 层三个起点分别为 gate `994197792`、up `1233624352`、down `757141792`；它们不是一个专家内部的相邻地址。native 加载路径分别取得三段切片后，形成 `[gate | up | down]` 的专家 blob：内部起点为 `0,460800,921600`，总大小 `1382400` B。上传 VRAM 或保存在主存时可以复制同一份 blob；数据位置改变不自动改变这些量化块。（`tests/data/native_experts/q2_0.txt:1–2`；`tools/iq_pack.py:expert_layout`；`native_expert.hpp:NativeFmt`。）

## 3. CPU：激活先量化，整数点积后恢复尺度

CPU 并不先展开整份浮点权重再做普通 FP32 GEMV。所选 AVX2 路径把每 32 个 FP32 激活作为一组，保存有符号 int8 码及 **FP32** 尺度。下文 $\operatorname{RN}_{32}$ 表示舍入到最近的 FP32 值，平局取偶；$\operatorname{FMA}_{32}(a,b,c)$ 表示先按精确值完成乘加，再只舍入一次到 FP32。这与激活整数码的半远离零取整是不同操作。对一组输入：

$$a=\max_i|x_i|,\quad s=\operatorname{RN}_{32}(a/127),\quad
v=\operatorname{RN}_{32}(1/s).$$

非零组先算 $t_i=\operatorname{RN}_{32}(x_iv)$，再加正或负的 `0.5f`、向零截断并限制在 $[-127,127]$。它按半远离零的意图实现取整，具体程序还包括加 `0.5f` 本身的 FP32 舍入。全零组产生零码和零尺度。同时保存

$$\texttt{sum}=\sum_iq_i\quad(\mathrm{INT32}),\qquad
\texttt{hx}=\operatorname{RN}_{32}(s\cdot\texttt{sum}).$$

历史函数名 `act_quant_q8_1_avx2` 不表示数据就是标准 GGML Q8_1 或 Q8_0：本地 `ActQ` 分开保存 `q/scale/sum/hx`。把标准 Q8_0 的 FP16 尺度规则直接套来，会误判 CPU 的第一次误差来源。（`q2_avx2.cpp:229–267`；`include/strata/kernels/cpu/expert.hpp:58–78`。）

**一个 64 权重块跨两个 32 激活组。** 暂时按实数运算，两者的共同点积关系为

$$z_{\rm block}=d_w\left[s_0\sum_{i=0}^{31}(c_i-1)q_i+
s_1\sum_{i=0}^{31}(c_{32+i}-1)q_{32+i}\right].$$

但 CPU 内核先保留无符号码 $c\in\{0,1,2,3\}$，把每四个 $c_iq_i$ 累加到一个 INT32 lane，共八个 lane；再以 FP32 FMA 更新八路累加器。两个半块分别使用 $d_ws_0$ 和 $d_ws_1$，跨整行的 40 或 10 个权重块继续累加。另一路累积修正

$$C\mathrel{+}=d_w(\texttt{hx}_0+\texttt{hx}_1),$$

最后按固定的八 lane 水平加法顺序求和，再减 $C$，实现码值中的“减 1”。整数和在本例大小内不溢出；修正与累加已经是有限精度浮点，不能把它们当成整数域内先减 1 的逐位等价程序。（`q2_avx2_rows.inl:7–39`。）

`nt=2` 时两个 token 各有自己的八路累加器和修正，只复用权重解包。该 Q2 专用 AVX2 分支不因 `nt` 从 1 变 2 就切到 IQ 格式的另一套点积；AVX-512、oracle 或其他格式仍须分别判断。

## 4. GPU：整数域先减 1，激活尺度保存为 FP16

验证器把同一 FP32 FFN 输入交给 `quantize_q8_1_rows`。CUDA 每 32 个值建立一个 Q8_1 块；全零组直接产生零码和零尺度，不做 `0/0`。非零组先用 FP32 的 $s=\operatorname{RN}_{32}(a/127)$ 计算 `roundf(x_i/s)`，再限制到 $[-127,127]$ 并存为 int8；**编码用的不是已经转成 FP16 的尺度**。随后才把 $s$ 存成 FP16，点积时读回 $s_h=\operatorname{float}(\operatorname{half}(s))$。

这带来两个独立区别：乘倒数再取整与直接除法再取整，边界附近的码不能先验认为相同；即便码相同，GPU 恢复数值使用 $s_h$，CPU 使用 $s$。例如 $a=1$ 时，FP32 尺度约为 `0.0078740157`，FP16 保存后约为 `0.0078735352`。GPU 激活块还保存一个 half sum 字段，但 **Q2_0 的点积不读取它**，不能把其舍入强行算进本条路径。（`iq_kernels.cu:2710–2728`；`include/strata/kernels/q8_1_finite.hpp:17–33`。）

`Split<42>` 把权重码解成有符号 $c-1$，用 DP4A 在 INT32 中算完一个 32 值片段：

$$I_k=\sum_{i=0}^{31}(c_i-1)q_i,\qquad \phi_k=(d_ws_h)I_k.$$

内核不需要先把整矩阵展开为 FP16；块尺度读成浮点，整数部分和恢复尺度后再参与浮点行归约。gate/up 行有 80 个这样的片段，down 行有 20 个。（`iq_kernels.cu:Split<42>`，1168–1209。）

所选 sub16 实现先让 lane $t=0,\ldots,15$ 分别累加片段，再做归约：

- gate/up：一路依次处理 $t,t+32,t+64$，另一路处理 $t+16,t+48$，两路相加；
- down：处理 $t$，当 $t<4$ 时再加 $t+16$；
- 随后各 lane 同步按 XOR 偏移 `8,4,2,1` 合并，得到该行结果。

这是不同于 CPU 八路 FMA 加末尾修正的浮点顺序。源码普通表达式 `d_w*d_8*sumi` 和部分 `s += ...` 没有全部用显式 RN 指令约束；CPU 的普通标量修正也有编译选择，实际编译器可能收缩乘加。本文核的是源码分组、显式边界和数据类型，没有机器指令或设备结果，不能把下文规定的算术参考称为 CPU/GPU 逐位模拟。（`iq_kernels.cu:row_dot_20_sub16/row_dot_80_sub16`，1525–1595；`q2_avx2_rows.inl:17–39`；`CMakeLists.txt:530–545、1599–1612`。）

`q8_1_finite` 还对超出 FP16 有限范围的尺度和 sum 作保护。教学输入避开这些范围，也不包含 NaN/Inf；不能据小数值例声称覆盖溢出、下溢、FTZ 或所有异常输入。

## 5. gate/up 到 down：中间激活还要量化一次

CPU 和所选 CUDA 路径都先得到 FP32 的 $g,u$。CPU pool 用 `std::exp` 计算 `g/(1+exp(-g))*u` 并写入 FP32 `ff`；CUDA 先保存 FP32 gate/up，再由 `swiglu_q8_1_entries_kernel` 用 `__expf`、加法、除法和显式 `__fmul_rn` 得到 FP32 $h$，接着形成 Q8_1。这里没有“先把 $h$ 存为 FP16”的中间步骤。

| 阶段 | CPU AVX2 专用 Q2 路径 | 所选 CUDA native 路径 |
| --- | --- | --- |
| FFN 输入 | FP32 $x$ → `ActQ`，FP32 scale | FP32 $x$ → Q8_1，FP16 保存 scale |
| gate/up | 整数部分和、FP32 FMA/修正 → FP32 $g,u$ | 整数部分和、片段缩放/归约 → FP32 $g,u$ |
| 非线性 | `std::exp` 所在表达式 → FP32 $h$ | `__expf` 所在表达式及最终乘法 RN → FP32 $h$ |
| down 输入 | $h$ 再经 `act_quant_any`，各组新 scale | $h$ 再经 `q8_1_store`，各组新 scale |
| down 输出 | 按同类 Q2 行内核得到 FP32 $p$ | 按 20 片段行归约得到 FP32 $p$ |

因此，gate/up 的差异先经非线性传播，$h$ 再量化时还可能改变组内最大值、尺度和其他元素的码。不能把最终差异全归给输入端某一个尺度，或假定 down 只是在同一个固定 $h$ 上追加误差。`std::exp` 与设备 `__expf` 的近似及编译条件也不同；共同数学指数参考只能帮助解释连接，不能验证这两者的真实差值。（`pool.cpp:1219–1240、1359–1379`；`iq_kernels.cu:2737–2755`。）

## 6. 独立专家输出怎样汇合，跳过又改变什么

CPU 为每个 `token × router rank` 写独立 FP32 专家向量，尚未乘 router 权重。GPU 专家虽按专家分组执行，仍由 `ent_dst` 写回原来的条目位置。验证图等待 CPU 输出就绪，把对应主机行复制到 `parts`，再通过 `moe_hit_add` 填入 GPU 结果。此后既不按 CPU/GPU 分成两个预加权总和，也不按完成先后排序。（`expert_source.cpp:4932–4958`；`verify.cpp:2149–2172`；`iq_kernels.cu:2260–2280`。）

固定 $K=10$、对齐满足 vec4 分支、已正常处理 shared gate 且无 LFUSE/remote 的两 token 窗口后，`native_moe_combine_multi` 进入 `combine_k10_vec4`。对每个输出坐标：

$$s_0=\operatorname{RN}_{32}(\alpha_0p_0),\qquad
s_j=\operatorname{FMA}_{32}(\alpha_j,p_j,s_{j-1}),\ j=1,\ldots,9,$$
$$Y=\operatorname{RN}_{32}(s_9+p_{\rm shared}).$$

$\alpha_j$ 是该 token 原来的 router 权重，$j$ 是路由排名位置；shared 已含自己的 gate，不再乘一份路由专家权重。这一版是路由专家从 0 到 9、最后 shared 的 FP32 顺序，不是 BF16 专家 slot，也不是某条 DeepInfer combine 的顺序。（`native_moe.cu:66–96、193–207`；`verify.cpp:2190–2193`。）

尾部跳过是第三种操作：符合条件的未命中专家在当前窗口中始终位于低排名时，分发将其标为 `kind=-2`，对应输出写零，既不传权重也不计算。其余 $\alpha$ 保持原值，不重新归一化。`STRATA_ROUTE_TAIL_SKIP=7` 的 rank 从 0 开始，即第 8–10 名可能符合条件；只要该专家在窗口任一 token 中排名小于 7，便不按这条规则跳过，缓存命中也不跳过。默认启用还受设备、缓存比例、NVFP4、peer/helper 等条件约束，见[Qwen 跳过条件](strata-qwen-expert-memory-and-execution.md)。（`expert_source.cpp:4854–4901、5076–5079`；`generate.cpp:9980–10026`。）

若冻结其余结果并暂按实数加权和，删去专家 $e$ 改变的是 $-\alpha_ep_e$，并非“多了一点反量化舍入”。真实 FP32 汇合还会因该项变零改变后续累加的舍入；删掉一项也不保证向原始浮点模型靠近或远离，贡献之间可能抵消。

## 7. 把误差放回各自的比较基准

比较 CPU 与 GPU 路径时，固定输入、router 选集与权重、shared 和其余专家输出，只改变指定专家的执行路径。路径 $\pi$ 包括其 CPU/GPU 分派及具体算术。比较同一路径是否跳过时，再冻结 $\pi$ 和其余结果，仅将指定贡献置零。记：

- $Y_*$：给定量化前权重的参考输出；与下一项使用相同的输入、非线性、较高精度累加和汇合算法，只改变权重。真实模型缺少原权重时，此项不能实际算出。
- $Y_{\rm fmt}$：把同一 GGUF 字节解码成 $\bar W$，不再量化激活，用较高精度完成专家和汇合的参考。
- $Y_{\pi,\varnothing}$：给定路径 $\pi$ 的完整计算，含激活量化、尺度保存、点积、非线性及汇合舍入，没有专家跳过。
- $Y_{\pi,S}$：同一条件下把集合 $S$ 的专家贡献置零，再按同一汇合程序得到的输出。

以下是按参考对象定义的向量差恒等式，而非三个误差范数相加：

$$Y_{\pi,S}-Y_*=
\underbrace{(Y_{\rm fmt}-Y_*)}_{\text{固定格式造成的差异}}+
\underbrace{(Y_{\pi,\varnothing}-Y_{\rm fmt})}_{\text{运行路径的数值差异}}+
\underbrace{(Y_{\pi,S}-Y_{\pi,\varnothing})}_{\text{跳过及其汇合影响}}.$$

这里路径差异包括激活再量化，不能全称为最后一次加法的舍入；格式差异则已包含量化尺度与码对原权重的近似。三项有方向和相互抵消，不能按位宽或某个标量误差直接推出任务质量。若打开跳过后调度、缓存或路由还随生成过程变化，必须重新说明比较条件，不能拿冻结单层的分解当成整段回答的误差归因。

本地[数值练习](../assets/strata-q2-expert-numerics/reference.py)以构造块复核块内位序与编码、激活尺度和两种点积顺序，并列出 gate/up、$h$、down 和汇合的阶段值。它采用自己明确规定的 FP32 运算与共同指数参考，没有运行 Strata、x86 专家指令或 CUDA kernel；不复现设备 `__expf`、编译乘加收缩和真实模型质量。练习中的量化前参考也是人工给定，不代表重新执行 GSQ/RCO；GGUF 地址关系由正文按布局样例与源码核对。

## 8. 构造块怎样把阶段差异串起来

练习保持 $D=2560,F=640$：每个 gate/up 行只有首个 64 权重块的尺度非零，四种行重复到 640 行；down 只计算第 0 个输出坐标，该行也仅首块非零。其余块尺度为零，因此仍可沿 80/20 片段的行归约追踪。两个 token 的前 64 个输入按下式构造，其余输入为零：

$$x_{t,i}=\operatorname{RN}_{32}\left(\frac{((17i+11t)\bmod97)-48}{37+7t}\right),\quad t\in\{0,1\}.$$

三个投影的尺度与码由脚本固定，先编码为真正的 18B 块，再解码或进入两条算术参考。人工 $W^*$ 对这 64 个解码值另加 $((i\bmod5)-2)\times0.0003$，只用于建立一个已知的量化前比较对象；没有执行量化拟合。下表是 token 0 的部分阶段值，均为**本地参考计算**，不是设备输出：

| 阶段 | 解码权重的 FP64 参考 | CPU 指定算术参考 | CUDA 顺序的算术参考 |
| --- | ---: | ---: | ---: |
| $g_0$ | 0.0175682292370 | 0.0173966959119 | 0.0173980891705 |
| $u_0$ | 0.102724647165 | 0.102579876781 | 0.102588132024 |
| $h_0$ | 0.000910271173541 | 0.000900036597159 | 0.000900181767065 |
| $p_0$，down 输出坐标 0 | 0.000148472532277 | 0.000148807477672 | 0.000149105762830 |

token 0 的输入前 64 个整数激活码在两条参考中完全相同，但第一组恢复尺度分别为 `0.0102149387822` 和 `0.0102157592773`；点积的缩放与归约仍不同，结果已在 gate/up 分开。$h$ 再量化后，第一组 CPU 尺度约为 `1.00530351119e-5`，CUDA 编码用的 FP32 尺度约为 `1.00546440081e-5`，保存为 FP16 后约为 `1.00731849670e-5`。后一次尺度差既包含前面 $h$ 的变化，也包含本次 FP16 保存，不能只归因于初始输入量化。

token 1 还展示编码本身不同：输入索引 15 的值为 `0.5454545617103577`，CPU/CUDA 指定算术分别给码 `63/64`；索引 35 的负值则为 `-63/-64`。这是乘倒数、除法及取整前中间舍入在边界处的区别，不能说“half 尺度先改变了编码”。

最后把这个 expert 0 放到两个 token 的 router rank 8，固定其权重约为 `0.05`，其余九个专家的该坐标与 shared 坐标由脚本给定，shared 为 `0.125`。token 0 的 $Y_*=0.0522074593233$、$Y_{\rm fmt}=0.0522074224667$；CPU 算术参考的最终值为 `0.0522074475884`，CUDA 算术参考为 `0.0522074624896`。CUDA 参考相对人工 $W^*$ 的两项差为：格式 `-3.68565925e-8`、路径 `+4.00229359e-8`，方向相反，合计约 `+3.16634335e-9`。这只说明本例存在抵消，不支持 CUDA 更准确的一般结论。

再冻结路径和所有其他输入，假设该专家在两个 token 中都未驻显存并符合尾部规则，将它的输出置零。CUDA 算术参考变为 `0.0522000044584`，相对不跳过下降约 `7.45803118e-6`；路由权重保持原值，没有重归一化。这个差远大于本例前两项的净抵消，也仍不能外推真实模型质量。

码全为 1 时，解码权重全为零，但 CPU 的原码点积与偏移修正分别经过浮点舍入，两者不保证精确抵消。尺度为 `0.25`、两组激活分别全为 `127` 和 `254` 的特选输入可以精确抵消；换成上面的 token 1 输入，同一全零权重块在 CPU 算术参考中留下 `-4.470348358154297e-8`。这个残差属于路径舍入，不能据此认定偏移修正漏减或块解码错误。

从项目根目录运行 `python3 -B wiki/assets/strata-q2-expert-numerics/reference.py` 可重算两 token 的全部阶段输出。自检覆盖块编解码、平局舍入、FMA 与分步乘加、激活边界、三项差分恒等式和跳过不重归一化。另有断言固定 token 1 的 `63/64`、`-63/-64` 编码差异及上述零权重残差；大数抵消例分别检查 CPU 水平归约、CUDA lane 内累加次序和跨 lane 的蝶形归约。真实编译产物、CPU/GPU 逐阶段设备值、指数近似、全部可选分支及其他量化格式仍未核验。

## 来源身份

- Niko1221/Strata，标签 `v0.2.4`，commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`：`https://github.com/Niko1221/Strata/tree/96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`。核读所列布局样例、Q2 专用 CPU 分发与 AVX2 行内核、CUDA Q8_1/类型 42 行点积、SwiGLU、验证图汇合及尾部跳过；未读取该模型实际 GGUF 权重或量化前参数。
