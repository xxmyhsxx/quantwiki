---
title: TTQ 在线编码与 Marlin：格式、缓冲生命周期及未闭合环节
type: implementation
tags:
  - ptq
  - weight-only
  - gpu
  - inference
sources:
  - raw/papers/2026-10-20/ttq
  - raw/repositories/2026-10-27/vllm-0.15.1
  - raw/articles/2026-10-27/pytorch-cuda-semantics-2.9
updated: 2026-10-28
---

# TTQ 在线编码与 Marlin：格式、缓冲生命周期及未闭合环节

TTQ 论文描述了从当前激活生成权重整数码的过程，但所给伪代码尚不能直接接通它指定的 vLLM 0.15.1 Marlin API。本页核清公开消费者的格式和内存职责，定位四类缺口：高精度源的构造与驻留、在线打包和元数据转换、低秩结果相加、完整捕获与计时。**已核清接口契约，不等于已取得作者的完整在线实现。** 方法目的与量化推导见 [TTQ](../methods/ttq.md)。

依据 arXiv:2603.19296v1 附录 H，以及 vLLM tag `v0.15.1` 对应 commit `1892993bc18e243e2c05841314c5e9c06a80c70d`，定向读取 13 个文件。Graph 与缓存分配器语义另核 PyTorch 2.9 文档和 v2.9.1 固定 RST。未安装、编译或运行这些项目，没有 GPU 正确性、速度和峰值显存实测。

截至本轮，已查论文源码入口、MERL 出版页、GitHub 的标题/arXiv ID/方法名检索，未定位到可确认属于作者的完整 TTQ 实现。搜索命中一个自称基于论文的第三方项目，但未确认作者关系，不用它补齐论文链路；OpenReview 页面访问遇到验证页，未核其讨论或附件。这个范围支持“本轮未取得”，不支持“作者一定没有公开代码”。

## 1. 从源矩阵到输出，哪些连接已有证据

统一采用行 token：$X\in\mathbb R^{T\times K}$、原权重 $W\in\mathbb R^{O\times K}$。$T$ 是本次统计 token 数，$K$ 为输入通道，$O$ 为输出通道；$D=\operatorname{diag}(d)$ 是正通道乘子组成的 $K\times K$ 对角矩阵。若使用秩为 $r$ 的固定因子 $A\in\mathbb R^{r\times K}$、$B\in\mathbb R^{O\times r}$，主体应量化残差 $M=W-BA$，理想输出为

$$Y=(XD^{-1})\operatorname{QDQ}(MD)^\mathsf T+(XA^\mathsf T)B^\mathsf T.$$

不使用低秩时取 $M=W$。下图虚线表示论文未展示完整连接的部分：

```mermaid
flowchart LR
  X[当前激活 X] --> D[通道乘子 d]
  SRC[高精度 W 或残差 M] --> V[按列缩放 MD]
  D --> V
  V --> Q[分组统计与逐元素整数码]
  Q -. 在线初次打包 .-> P[GPTQ packed]
  P --> R[GPU Marlin repack]
  Q -. 网格与元数据适配 .-> S[Marlin scales / zeros]
  X --> A[输入 X / d]
  D --> A
  A --> G[Marlin GEMM]
  R --> G
  S --> G
  X --> L[固定低秩投影]
  G -. 明确的相加语义 .-> Y[最终输出]
  L -.-> Y
```

论文 `find_params` 以 $d_k=(\|X_{:,k}\|_p+\lambda)^\alpha$ 得到乘子，再计算 `self.weight * d`，reshape 为每组 $g$ 个输入列，求 min/max、量化为 `int32`。这只能确认本次需要一个可读高精度源：伪代码没有构造函数，无法确定 `self.weight` 是 $W$ 还是 $M$、FP16/BF16/FP32、是否长期驻留 GPU，或何时搬运。

若它仍保存 $W$ 却又把 $BA$ 加到结果，便不同于上面的残差分解；是否预先做过减法，必须由构造代码确认。源矩阵常驻、从 CPU 搬运、分层加载也有不同成本，不能从一次属性读取判断其中哪一种。

## 2. `int32` 码矩阵还不是 4-bit 权重

论文每个 `int32` 元素只放一个整数码，占 4 字节；低 4 位有用不意味着已经压成每权重半字节。以下假设组长 $g$ 整除 $K$，限定普通 FP16 激活、W4、无 act-order 路径，格式转换可用下表解释：

| 阶段 | 逻辑或物理形状 | 每项含义 |
| --- | --- | --- |
| 论文行权重的码 | $[O,K]$，或分组后的 $[OK/g,g]$ | 每元素一个码 |
| 统一逻辑矩阵 | $[K,O]$ | $q_{ko}=Q_{ok}$；仍按同一输出列的连续 $K$ 范围分组 |
| GPTQ first-pack | $[K/8,O]$，int32 | 每字沿 $K$ 装 8 个 4-bit 码 |
| Marlin repack 后 | $[K/16,2O]$，int32 | tile 坐标和字内位序均符合 Marlin 消费者 |

first-pack 的数学定义为

$$P_{j,o}=\sum_{i=0}^{7}q_{8j+i,o}\,2^{4i}.$$

`gptq_marlin_repack` 已经要求输入是 $[K/8,O]$ packed，**不会把逐元素码自动做第一遍打包**。它检查 $K$ 按 16、$O$ 按 64 整除，要求连续 CUDA int32 输入，再分配新的 $[K/16,2O]$ 输出。函数名 GPTQ 指输入格式，不证明前面用了 GPTQ 优化算法。（`_custom_ops.py:gptq_marlin_repack`；`gptq_marlin_repack.cu` 的入口与核函数。）

该路径将 16×64 的逻辑块重排到线程消费位置，最后局部八码再按 `[0,2,4,6,1,3,5,7]` 交错。若最后待交错的八个值恰为 0–7，装入低位在前的字得到 `0x75316420`；这只是局部例子，不代替整块坐标置换。

### 追踪一个不在块起点的元素

取 $K=128,O=64,g=32$，满足上述静态整除条件；限定 FP16 激活、W4、无 act-order，不涉及 padding。源 `weight[2,9]` 属于输出行 2 的第 0 组：

| 对象 | 转换前 | 转换后物理位置 |
| --- | --- | --- |
| 权重码 | 逻辑 `q[9,2]` | first-pack `P[1,2]` 的 bit 4–7；Marlin `R[0,32]` 的 bit 20–23 |
| scale | 逻辑 `s[0,2]` | 重排后的 `s_marlin[0,16]` |
| 整数 zero | 逻辑 `zp[0,2]` | `zp_marlin[0,2]` 的 bit 0–3 |

以上是按固定布局公式完成的 CPU 坐标核算，不是 CUDA repack 实测。码值、所属组与数学权重不变，物理位置各自改变；消费者只有按配套协议读取三者，才能重建同一数值。dtype 和 shape 正确不足以证明位序、组号与元数据对应正确。

`marlin_utils_test.py:marlin_weights` 和 `quant_utils.py:pack_rows` 提供了可读的格式参考，但会 `.cpu().numpy()` 再拷回原设备。它们是测试辅助函数，不能直接当作论文 CUDA Graph 内的在线 GPU pack 实现。

## 3. 元数据转换不能套用权重置换

论文的每行组统计应先由 $[O,K/g]$ 转成 $[K/g,O]$，然后才应用消费者对应的置换。`marlin_permute_scales` 在分组、16-bit 激活路径对扁平数组的每 64 项使用独立 scale permutation，再恢复二维形状；单组/其他激活路径会采用不同分支。

对该 W4 整数 zero 路径，`marlin_zero_points` 同样先做元数据置换，再进行字内交错和沿输出列打包，输出为 $[K/g,O/8]$ int32。其置换规则不等于权重 tile 规则。上例 $O=64$，64 项恰好是一行，不会跨组；描述为“扁平块置换”更准确。（`marlin_utils.py:get_scale_perms`、`marlin_permute_scales`、`marlin_zero_points`。）

更关键的是网格含义。TTQ 的实数 offset $z$ 用

$$\hat v=sk+z,$$

常规 Marlin 整数零点则用 $s(k-z_{\rm int})$。只有 $z=-sz_{\rm int}$ 时才精确等价。例 $s=0.2,z=-0.26,k=3$，TTQ 恢复 0.34；取 $z_{\rm int}=\operatorname{round}(-z/s)=1$ 后得到 0.4，已经换了网格。

vLLM 0.15.1 C++ 有 `is_zp_float` 参数及部分模板处理，但 `generate_kernels.py` 的所有默认 `QUANT_CONFIGS` 都未设置它为 true，生成逻辑默认 false，并把该值写入 selector 条件。CMake 调用这个生成器；常规 Python apply 包装也传 false。因此不能凭参数存在就声称官方默认构建支持这条浮点零点路径。

数学上可用非整数码零点 $-z/s$ 保留原式，但这不直接规定 `b_zeros` 的可用输入格式，还需要相应内核实例、符号/单位、元数据布局与 dtype 配套；该 C++ float-zero 分支还要求激活 `a` 为 FP16。静态代码不足以确认作者是否使用自定义构建或其他适配。本轮未检查某个 wheel 的二进制，也未替作者实现新格式。（`generate_kernels.py`、`CMakeLists.txt`、`marlin.cu` 的 has-zp / dtype 检查；模板的 `scale_and_sub` 相关段。）

## 4. 第二参数是输出缓冲，不是低秩加数

论文写 `marlin_gemm(x, y0, W, S, Z)`，而固定版本 `_custom_ops.py:marlin_gemm` 的前五项实际是

```python
marlin_gemm(a, c, b_q_weight, b_bias, b_scales, ...)
```

还必须传 zero、workspace、类型、M/N/K 等参数。论文的五参数式不能按位置直接解释为这个 API，可能另有未展示的包装。

其中 `c` 是可选输出存储。C++ 验证其 $[T,O]$ 形状后将地址交给内核，未提供通用的 $\beta=1$ 加数接口。常规非 atomic 路径先将累加器置零，首个 split 不读旧 `c`，最终写回结果；之后读取 `c` 是合并本次 GEMM 的 split-K 部分和，不是保留任意预填数据。（`marlin.cu:marlin_gemm`；`marlin_template.h:zero_accums`、`global_reduce_fp16`、`write_result`。）

所以把低秩 $y_0$ 预填为输出缓冲，不能证明得到了 $Y_q+y_0$。完整 TTQ 需要另行相加，或有已验证的融合累加语义；原伪代码未展示这条连接。列 bias 也有独立的一维格式，不能直接当任意 $[T,O]$ token 相关补偿。

## 5. 逻辑寿命与物理回收是不同层次

下表描述已核消费者和论文示意的依赖，不声称它们已组合成作者程序：

| 对象 | 生产与最后用途 | 已知的持有方式或限制 |
| --- | --- | --- |
| 高精度 $W/M$ | 每次生成 $MD$ 时读 | 论文 `self.weight` 持有；dtype、驻留与残差构造未知 |
| $MD$ / 逐元素码 | 统计、选码、first-pack | 论文显示新张量与 reshape view；完整实现的融合与复用未知 |
| first-packed / Marlin-packed | repack 输入 / GEMM 输入 | GPU repack 新建输出；两者转换时有生产消费依赖 |
| scales / zeros / $d$ | GEMM 或输入预缩放 | 需与当次编码匹配；不能只缓存旧 metadata |
| $X/d$、低秩中间值及 $y_0$ | 当次主体/旁路和最终相加 | 原输入还服务低秩分支；最终相加路径未核 |
| GEMM 输出 `c` | 调用者传入或 C++ 分配 | 返回 Tensor 持有输出；预分配可复用地址，但无旧值累加保证 |
| `c_tmp` | FP32 split-K reduction | `use_fp32_reduce` 启用时由本次 C++ 调用分配，否则为空 |
| `a_tmp` | act-order 的输入置换 | 该分支存在时分配 $[T,K]$；本页无 act-order 例子为空 |
| workspace | 跨 threadblock 协调锁 | 普通 layer 加载后初始化零并持有；大小为 SM 数量级 int32，不是完整权重缓存 |

`MarlinLinearKernel.process_weights_after_loading` 是静态模型加载链：一次 repack、尺度转换和 workspace 构造后，普通 forward 复用固定量化权重。它解释消费者怎样存数据，不能替代 TTQ 每次因 $d$ 改变而重编码的实现。已有 [AWQ 部署路径](awq-implementation.md)解释静态 checkpoint 的格式迁移，但其较新源码快照不能替代本页固定的 0.15.1 契约。

C++ 局部 `c_tmp/a_tmp` 的 Tensor 引用在函数返回后结束，不意味着异步 CUDA 已完成，更不意味着显存已退还驱动。PyTorch 缓存分配器区分张量占用和保留内存，并管理可复用存储；跨流使用还需正确依赖。不能仅按变量离开作用域给峰值显存下结论。

### 一个字节预算例子

仍取 $K=128,O=64,g=32$，假设源和缩放权重均为 FP16：

| 对象 | 字节数 |
| --- | ---: |
| 一份高精度源或 $MD$ | 16,384 |
| 逐元素 int32 码 | 32,768 |
| first-packed 或 Marlin-packed，各一份 | 4,096 |
| FP16 scales | 512 |
| packed 整数 zeros | 128 |

源、临时缩放权重与两份 packed 的重叠取决于真实调度，不能把表中所有项目相加便称实测峰值，也不能只计最后 4,096 字节便称模型已压缩。若源为 FP32，源项还会加倍。

论文另把 $5120\times8192$ 个 FP16 权重的读取举为约 168 MB；单份 FP16 逻辑字节应为 83,886,080，FP32 才为 167,772,160。原文没有解释这项口径，本页不猜成 FP32 实际驻留或两份 FP16 传输，仅保留该数字不能确认源 dtype 的限制。

## 6. Graph 复用地址，不代表复用旧编码

PyTorch 2.9 官方契约是每次 replay 在相同地址执行捕获的操作；将新数据写入静态输入后，输入相关的 $d$、整数码及元数据仍需重新计算。CPU NumPy 工作不会自动变成重放中的 GPU 工作。

capture 期间的分配可以来自 graph-private pool，因此“代码里有 `empty`”本身不说明不能捕获。反过来，Python 临时变量消失也不保证地址释放：private pool 需保留到 graph 对象和捕获期间创建的 Tensor 都离开作用域。地址复用、值重算和旧编码缓存应分别描述。（PyTorch 2.9 CUDA Graphs / Graph memory management。）

判断论文最高约 $4.9\times$ 的 query 投影结果，还缺少完整 benchmark 来核：高精度源搬运是否计时、GPU first-pack/repack 与元数据是否在 replay 内、低秩是否正确相加、warmup/capture 和 steady replay 怎样分界、同步及峰值内存采用什么口径。现有结果继续保留为作者局部报告，不能据本页的接口分析断言它已被复现或否定。

## 7. 当前能确认的结论

论文到逐元素整数码的数据依赖，以及固定 vLLM 的 packed 输入、重排、元数据、输出与临时缓冲职责已有明确依据。完整作者链尚缺源矩阵构造、在线 GPU 初次打包、原网格适配、低秩相加和 capture/计时代码。取得这些材料后，可沿相同对象逐项对齐；没有必要用第三方近似实现或自行改写来冒充作者执行路径。

## 来源身份

- *TTQ: Activation-Aware Test-Time Quantization to Accelerate LLM Inference On The Fly*，`arXiv:2603.19296v1`，附录 H，`https://arxiv.org/abs/2603.19296v1`。
- vllm-project/vllm，`v0.15.1`，commit `1892993bc18e243e2c05841314c5e9c06a80c70d`，`https://github.com/vllm-project/vllm/tree/1892993bc18e243e2c05841314c5e9c06a80c70d`；13 文件局部保存，不是完整仓库。
- PyTorch CUDA semantics，官方 `2.9` 文档，读取于本轮，`https://docs.pytorch.org/docs/2.9/notes/cuda.html`；保存的官方 RST 来自 `v2.9.1` commit `d38164a545b4a4e4e0cf73ce67173f70574890b6`，`https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/docs/source/notes/cuda.rst`。
- MERL 作者出版页，TR2026-044，本轮查询用于定位代码入口，`https://www.merl.com/publications/TR2026-044`；未据其介绍扩展性能结论。
