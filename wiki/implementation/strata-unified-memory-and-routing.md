---
title: Strata 0.2.7.1：统一内存上的专家执行与路由取舍
type: implementation
tags:
  - moe
  - deployment
  - weight-quantization
  - kernels
sources:
  - raw/repositories/2026-10-29/strata
updated: 2026-10-29
---

# Strata 0.2.7.1：统一内存上的专家执行与路由取舍

Strata 0.2.7.1 把原有的分层 MoE 推理扩展到 DGX Spark 的 ARM/CUDA 组合，以及 Apple Silicon 上的 DeepSeek Metal 引擎。两种机器都让 CPU 与 GPU 使用同一组物理内存，但仍需决定哪些权重常驻、哪些从文件读取、由哪一侧计算，以及什么时候等待另一侧完成。**统一内存改变容量与传输条件，没有取消专家缓存、CPU 计算或 SSD 访问。**

从此前入库的 0.2.4 升到这一版，还会遇到小显存 Qwen 的驻留偏置路由、DeepSeek 的五专家模式，以及 Prefill 和 Decode 之间的缓存取舍。它们分别改变专家选择、计算量和读取时机，不能统称为数值不变的加速。本文沿这些主线解释；软件的准备—服务—原生引擎关系见 [Strata 整体执行](strata-inference-execution.md)，两条模型的基础流程见 [Qwen](strata-qwen-expert-memory-and-execution.md)和 [DeepSeek](strata-deepseek-v41-tiered-execution.md)历史实现页。

## 1. 先固定源码、发布说明和实际组件

本页源码固定在标签 `v0.2.7.1`，commit `46c152a1310f77cd2f0ce2c7cd213962df14fe83`。GitHub Release 的标签仍是 `v0.2.7`，页面标题和正文追加了 0.2.7.1；不能把该 Release 的 `5e8a4cc…` 当成本页源码 commit。发布说明于 2026-10-29 获取，可能含源码标签之后的解释；两种材料分别使用。

| 对象 | 本次发布说明中的版本 | 对理解更新的意义 |
| --- | --- | --- |
| 桌面应用 | 0.2.7，0.2.7.1 没有新安装器 | 桌面版本不等于每个原生引擎版本 |
| Terminal 的 Control | 0.1.53 | 平台识别、包选择与更新 feed 的读取属于控制层 |
| 原有 x86 Qwen / DeepSeek 引擎包 | 0.1.52 | 从 0.2.7 升级时，这些引擎没有同步变为新包 |
| Spark Qwen / DeepSeek 与 Mac DeepSeek 新包 | 0.1.53 | 新平台需要各自匹配的执行后端 |

Control 新 reader 遇到不认识的平台、backend 或归档格式时，可跳过该项并保留提示，继续读取认识的包；已识别条目的缺失字段、非法大小等仍会报错。这让增加 ARM 包不必使其他平台的整个更新目录失效，不能理解成忽略所有格式错误。（`strata_control/feed.py:_skipping/_engine_package/parse`。）

源码构建通过 `setup.py:LLAMA_CPP_COMMIT` 固定 llama.cpp 为 `3cf03257f219afbe7334045ff7c6a06ac68c627d`，Spark 构建脚本复用该获取入口；Mac 构建也接受外部 `STRATA_GGML_DIR`。本轮核了依赖入口，未获取并逐项审读这份外部依赖，也未检查发布二进制实际携带的编译产物。下面的源码结论不代替二进制一致性证明。

## 2. 小显存加速有两种不同的模型近似

### 2.1 Qwen：给已在显存中的专家加选择分数

通常 router 先决定用哪些专家，缓存只决定这些专家在哪里计算。所选新 Qwen 路径把缓存状态提前参与选择：在离散 NVIDIA GPU、总显存不超过 13 GiB、用户未覆盖设置时，`STRATA_ROUTE_PRIOR` 默认为 1.5；HIP、集成 GPU 和更大显存不取这个默认。实际调用还要求当前层有 512 个专家、选择 10 个，并有有效驻留表。（`include/strata/core/sm120_series.hpp:route_prior_default`；`src/core/verify.cpp:g_route_prior` 及 `route_prior_top10` 调用。）

设专家原始路由 logit 为 \(z_e\)，\(r_e=1\) 表示此专家已驻显存，\(\lambda\) 是偏置。源码等价于：

\[
S=\operatorname{Top10}_e(z_e+\lambda r_e),\qquad
w_e=\frac{\exp(z_e)}{\sum_{j\in S}\exp(z_j)},\quad e\in S.
\]

**偏置只用于选集合，集合内权重仍来自原始 logits。** 实现先减去全体 logits 的最大值再求指数，公因子在最后归一化时消掉；它没有用加偏置后的 softmax 作为专家贡献权重。（`src/kernels/cuda/route_prior.cu:route_prior_k`。）

用一个只解释选择边界的教学例子：假设第十名附近有两个候选，未驻留专家的原分数为 2.0，驻留专家为 1.2。加 1.5 后，后者以 2.7 进入选集，可能替换前者；它的贡献权重仍用 1.2 对应的指数计算。由此少了一次冷专家读取或 CPU 计算，但 MoE 函数本身也变了。这与先选定专家、再把同一专家搬到 GPU 的缓存命中不是一回事。

`STRATA_ROUTE_PRIOR=0` 关闭这一项。较强偏置不保证更好：作者在 RTX 3060 12 GB、IQ3_XXS 上报告 2.0 出现复制与代码缺陷，最终选 1.5；有限任务检查未发现同类缺陷，不等于所有任务质量不变。该门控是硬件规则，性能和质量数据的实测机器范围比规则窄。

### 2.2 DeepSeek：保留更短的路由列表

DeepSeek 的 `--experts N` 控制每层使用的路由专家数。所选模型原本取 6 个，Faster 模式取 5 个并重新归一化所保留专家的权重；共享专家另算。默认规则覆盖总显存不超过 16 GiB 的设备、规则识别为 integrated 的 GPU，以及至少两张且能容纳至少一半路由专家的 RDNA4 卡。显式参数优先，测试变量 `DS4_TOPK` 还可再次覆盖。（`src/dsv41/ds4_experts_rule.hpp:experts_per_word/experts_test_override`；`ds4_model.cu:load`。）

为单独说明归一化，先把公共的 `route_scale` 系数提到求和之外。设原六路归一化权重为 \(w_1,\ldots,w_6\)，总和为 1，省略该公共系数和共享专家后的理想算术输出为：

\[
y_5=\sum_{i=1}^{5}\frac{w_i}{1-w_6}E_i(x),\qquad
 y_6=\sum_{i=1}^{6}w_iE_i(x).
\]

实际 kernel 对选中分数归一化后再乘 `route_scale`；上式只解释路由贡献的变化，忽略分母的微小保护项。（`src/dsv41/ds4_kernels.cu:route_kernel`。）这既去掉第六路，也放大留下的五路。它不同于旧 Qwen 的尾部跳过——后者在所核分支中不重新归一化；也不同于 Qwen 的驻留加分——后者可能改变各排名，仍选 10 个。`--experts 6` 恢复本模型的六路计算，但不关闭其他数值或调度开关。

Mac 指南和本次作者测量采用六专家。不能仅因 Mac 共享内存，就套用上述 integrated 条件：这个快照的 Metal `get_device_properties` 将结构置零后填写名称、warpSize 和 working-set 大小，没有填 `integrated`；规则调用读取的正是该字段，而非另一个返回 1 的 `device_integrated` 接口。对测量中的 128 GB Mac，这解释了为何原生默认为六路；它不是所有内存规格与手工配置的统一保证。（`metal/src/gpu/runtime.cpp:get_device_properties/device_integrated`。）

## 3. Spark：先避免多留一份专家，再选择适合 GB10 的计算路径

### 3.1 内存预算中的文件映射与 GPU cache

Spark 的 GB10 由 ARM CPU 和 CUDA GPU 共用物理内存。Qwen setup 针对 Linux ARM64 的 GB10 写入 `--mmap-experts`：CPU 权重来源使用模型文件映射，省去默认 `ArenaExpertSource` 的整份常驻副本；GPU 仍保留专家 cache。此设置能给 GPU 专家和推理状态腾出空间。（`setup.py:is_gb10` 及 Qwen 参数构造；`src/program/generate.cpp` 的 `o.mmap_experts` 分支。）

官方 Spark 指南将其简述为“一份副本、GPU cache 使用文件页”。**所核通用 CUDA 路径只能支持更有限的表述：省去 CPU arena，不等于 GPU 直接零拷贝执行 mmap 页。** `ExpertCache` 仍用 `cudaMalloc` 等机制建立设备存储，`fill_slot` / `fill_slot_blocking` 从 host blob 拷贝到设备槽。文件 page cache 和设备分配可能同时占用这组物理内存，只是前者的干净页可回收。没有在 Spark 上跟踪物理页映射，本页不把指南简述升级成零副本保证。（`src/core/expert_cache.cpp:open/fill_slot/fill_slot_blocking`，分配实现在约 560–620 行。）

文件刚读过时，很多内存成为可回收 page cache；只看驱动报告的 free 可能低估可用预算。Qwen 的 `device_free_bytes` 对所识别 Linux unified GPU 取较大的“驱动 free”与“MemAvailable 减默认 6 GiB”；DeepSeek 的 `uma_free` 对 Linux 集成 NVIDIA 路径作类似修正，分别受 `STRATA_UMA_HEADROOM_GIB` 和 `DS4_UMA_HEADROOM_GIB` 控制。这个数是预算依据，仍须通过实际分配；它不是把 page cache 算成额外物理内存。

大查找表还要与专家争用内存。作者所测 64K Qwen 配置中，IQ3_S 的专家约 50.3 GB、PLE 表约 28.8 GB，表可留在 RAM；NVFP4 专家约 68.0 GB、PLE 表约 51.2 GB，表则留在 SSD 按需读取。两者都报告 24,576 个专家 cache 槽全部填满，但不能从“专家全驻留”推出“整模型无需 SSD”。这些是指定配置的作者观察，GB 与 GiB 不混用。（`docs/DGX_SPARK_LINUX.md`，内存表；PLE 的作用见 [Qwen 执行页](strata-qwen-expert-memory-and-execution.md)。）

### 3.2 ARM 需要匹配的 CPU 回退路径

原生进程即使主要使用 GPU，也可能调用 CPU 的路由或冷专家计算。ARM 无法执行 x86 的 AVX2/AVX-512 指令，因此该构建用 `portable.cpp` 替换相应单元；native GGUF 专家通过类型能力检查回到 ggml-cpu 的 `vec_dot`，而非误入 x86 专用核。该文件还提供所需的标量激活量化与 NEON 路由支持。（`CMakeLists.txt` 的非 x86 `strata_kernels_cpu` 分支；`src/kernels/cpu/portable.cpp` 与 `native_expert.cpp`。）

发布的 Spark 支持范围是 Qwen IQ3_S、NVFP4，以及短聊天范围内的 DeepSeek 2.00 bpw。官方 Q2_0/Gyro pack 未开放给 ARM；尤其 canonical Q2_0 的自有布局与 native GGUF 中可能出现的 Q2_0 类型不能混称。旧 [Q2_0 数值页](strata-q2-expert-numerics.md)固定的是 x86 AVX2/CUDA 路径，不能当作 ARM 的执行证明。

### 3.3 四项默认开关作用于不同环节

`src/core/nv_defaults.cpp:nv_default_env/apply_nv_defaults` 对 compute capability 12.1 注入以下四项，已显式设置的环境变量保留。`STRATA_SM121_PERF=0` 阻止这组自动注入；它不会清掉用户自行设置的单项。

| 开关 | 改变哪一步 | 数值与验证边界 |
| --- | --- | --- |
| `STRATA_PF_FUSED=1` | IQ Prefill 的 gate/up kernel 接着完成 SwiGLU 与中间激活 INT8 量化，再由 down kernel 消费 | 与原 MMQ 路径的舍入不同，不能由名称中的“融合”推出等值 |
| `STRATA_PREFILL_NVFP4=w4a4` | NVFP4 Prefill 将激活量化为 FP4，与 FP4 权重做矩阵乘 | 原默认模式为 W4A8；权重文件未重做量化，在线激活表示却变了 |
| `STRATA_HC_UPMIX=1` | 合并 hyper-connection 读取中的 up projection 与 mix | 作者报告相应对照 logits 一致；本轮只核默认注入，未独立验证设备等值 |
| `STRATA_SPEC_COST=1` | 根据草稿成本选择验证窗口 | 改变尝试的草稿数量；仍需主模型验证，不能抵消前两项对主模型的改变 |

IQ 所选 CUDA 路径先将每个 token 的输入按 32 个值分组量化为 INT8，并按专家组织行；权重低比特码在 kernel 内解到带尺度的 INT8 tile。gate/up 结果直接进入 SwiGLU，再按 32 个中间特征求尺度并写 INT8，供后续 down 使用。因此融合减少了独立非线性、再量化步骤及其浮点中间结果的读写，并非把整个专家压成一个 kernel；不支持的格式组合仍走其他路径。（`src/prefill/prefill.cpp` 的 `fused_l` 分支；`moe_fused_iq.cu:native_kernel` 的 GU epilogue。）

NVFP4 模式解析及 W4A4 量化/矩阵调用入口见 `src/prefill/moe_mmq.cu:nvfp4_mode`、`quantize_nvfp4_w4a4/run_nvfp4_w4a4`。本轮没有把所有格式的融合 kernel、MMA 指令和设备误差逐项审完。

setup 还可写入 32,768-token prompt chunk，以及 MTP 的 `--mtp-q4 all` 和 `--mtp-hnorm stream`。前者为草稿层投影和草稿输出 head 建立 Q4_0 权重副本，减少每步草稿读取的字节；不是把主模型权重全部改成四位，草稿 Prefill 的 batched K/V 路径还保留 Q8_0 原件。后者对 hyper-connection 的各条隐藏状态分支分别做 RMS 归一化，替代把四条分支拼在一起求一个 RMS；这里的 stream 是模型分支，不是 GPU 命令流。（`include/strata/core/mtp.hpp:set_q4/set_hnorm_per_stream`；`src/core/mtp.cpp:make_q4_dense/make_q4_head` 及 `hnorm_stream_` 分支。）这些启动参数与上述引擎默认表不同。关闭 `STRATA_SM121_PERF` 不会自动改回这些参数。大 chunk 旨在让更多 token 共用权重读取，草稿调整旨在降低提议成本或提高接受率；两者是否增加最终 tokens/s，取决于主模型验证成本与设备负载。

## 4. Mac：共用 DeepSeek 调度，另接 Metal 计算与同步

### 4.1 从同一模型流程接到两种处理器

Mac 的 `strata-dsv41` 继续使用 `ds4_main.cpp` 和 `ds4_model.cu` 的模型组织；构建将所列 `.cu` 按 C++ 编译，经 Metal 兼容接口调用对应 MSL kernel。它没有让 Apple GPU 执行 CUDA 二进制。DeepSeek 的 runtime 变体由 `STRATA_DS4_RUNTIME` 隔离，Qwen 的 Metal 目标不因此整体更换实现。（`metal/CMakeLists.txt` 的 `STRATA_DS4_SOURCES`、`ds4_rt_mm/ds4_rt_gpu/strata_ds4`。）

一层 Decode 的主线是：

```text
当前输入与历史状态 → Attention / mHC → router 的专家 ID 与权重
                                         ↓ 查驻留表
                 GPU：共享专家与驻留专家   CPU：未驻留专家
                 Metal gate/up → SwiGLU   文件页 → ggml-cpu 点积
                         → down                 → SwiGLU → down
                              ↘              ↙
                            路由加权、combine → 下一层
```

`ds4_model.cu` 的 host-routed 路径在执行 CPU 专家前调用 `ds4_metal_kick`，提交已排队的 GPU 工作，让两侧有机会重叠。CPU 将各专家结果按路由权重累加到当前 token 的部分输出，上传后由 `combine` 与 GPU 路径合并。CPU 格式分派从 ggml 类型 traits 得到激活格式与 `vec_dot`；不是把量化权重一律先解成整块 FP32 再调用任意矩阵库。（`ds4_model.cu:cpu_experts` 及约 10275–10303 行；`ds4_gg_cpu.cpp:gg_cpu_fmt/gg_cpu_quant`。）

长 Prefill 仍按专家聚合多行，并可将未常驻的权重暂时流入 GPU。Metal 的 `iq_set_gu/iq_set_dn` 使用对应矩阵 kernel，不能把 Decode 的“冷专家由 CPU 算”套用于全部 prompt 行。（`metal/src/engine/ds4_finish.cpp:mm_set`；基础分组过程见 [DeepSeek 长 Prefill](strata-deepseek-v41-tiered-execution.md)。）

### 4.2 共享地址仍要保证读取顺序

统一内存只说明两侧能访问同一物理资源，不说明排队任务已经完成。例如某个 embedding 上传尚未完成，后继 kernel 就不能读取它；CPU 也不能在异步 GPU 读取之前复用输入缓冲。

所核实现用几处明确边界处理这些问题：`emb_upload` 在 Metal 分支做同步复制，因为下一窗口会改写主机 embedding 缓冲；`ds4_metal_flush` 先同步 runtime 的 stream，再收齐 deferred kernel dispatch；kernel 路径复用 shared context，避免无依赖的两个队列各自推进。这些是已核的正常路径，不代表所有跨流或异常恢复组合已证明正确。（`ds4_model.cu:emb_upload`；`metal/src/engine/ds4_finish.cpp:ds4_metal_kick/ds4_metal_flush/shared_cx`。）

兼容接口也有明确缺口：没有匹配 Metal dispatch 的通用 launch 会报错并中止。因此“共同源码编译成功”不能证明每个 CUDA 分支都有 Metal 实现。（`metal/include/metal_compat/cuda_launch.h`。）

### 4.3 为什么不把所有可用内存交给专家

Mac 的专家缓存与 macOS、匿名内存、文件缓存竞争同一物理资源。把驻留专家塞得太满，会挤压读取冷专家所需的文件缓存，并触发压缩或换页；理论上多留专家也可能使整机更慢。

`metal_expert_cap` 先确定要留给系统的空间。file-cache floor 指从 macOS `vm.vm_page_filecache_min` 读取的文件缓存最低页数，换算为字节后参与预算；读取不到就不使用这一项。默认留存量先取 `max(7 GB, 15% RAM)`，物理内存达到 64 GB 时，再与 `40% RAM`、可取得的 `floor + 12 GB` 取最大值，三者不相加。用物理内存减去留存量，并受 GPU recommended working set 约束，得到进程容量上限。

专家只能使用其中尚未被本进程占用的部分：继续扣去本进程的物理内存占用（footprint）和 1 GB 余量。源码还从系统匿名内存总量减去本进程 footprint 与固定的 8 GB 其他程序允许量，把剩余正值作为额外扣减；此处匿名内存包括压缩页的未压缩大小估计，不能直接等同于每个其他进程的精确账单。函数给剩余专家预算设置 4 GB 下限，调用方再与设备侧预算共同限制驻留。显式参数可以覆盖默认分配，不能只用“128 GB × 60%”当作最终专家容量。（`ds4_model.cu:metal_expert_cap/place_experts`。）

因此作者指南中约 68 GB 的专家驻留量只属于其所述 128 GB 条件。其他程序占用较多时，规则会减少驻留专家，让更多请求落到 CPU/SSD 路径。原始文件仍保存完整权重；限制的是常驻计算副本，不是删去冷专家。

### 4.4 发布默认收窄了哪些能力

- **DSpark 不加载。** Mac setup 写 `--dspark none`，避免 drafter 占用主模型专家需要的内存。作者报告未测到收益；源码还明确警告手工强开可能走到未实现的 Markov bias Metal dispatch，所以它不只是一个“默认关闭但完整可用”的性能选项。
- **DeepSeek 图片关闭。** Mac 正常安装路径为纯文本；Qwen 在 Mac 上的图片能力不能据此转移给 DeepSeek。发布说明称桌面中的 Mac DeepSeek 未实测，而固定指南列了桌面入口，本页以 Terminal 为已报告的接入范围，保留两份说明的差别。
- **Engram 默认两个读取线程。** 模型仍按 token 历史查询大表。作者报告更多线程时 16 次中有 3–9 次出现不同措辞，原因未定位；两线程减少了所测异常，但不能据此称竞态已被找到或修复。`DS4_ENGRAM_THREADS` 可覆盖；本轮未复现实验。

定位：`setup.py:install_dsv41` 的参数构造；`ds4_model.cu` 的 Metal drafter 分支与 Engram reader 初始化；固定指南 `docs/DEEPSEEK_MAC.md` 与获取的 Release 0.2.7.1 节。

## 5. Prefill 变快后，为什么首段 Decode 仍可能更慢

### 5.1 DeepSeek 把一部分读取从 prompt 后移到真正需要时

长 Prefill 会把多个专家流入 GPU；它不一定像窗口 Decode 那样填满 CPU 使用的 RAM store。旧策略在 prompt 后按热度预填 store，新默认 `DS4_SETTLE_STORE=0` 跳过这次集中读取，GPU 专家换入换出仍继续执行。这样可缩短 prompt 收尾，但开始回答时可能多遇到冷专家。

其代价可以用分项时间理解：

\[
T_{\rm request}=T_{\rm prefill}+T_{\rm settle}+T_{\rm decode}.
\]

去掉 settle 能降低第二项，却可能增加第三项；prompt 吞吐提高并不保证整段回答更早结束。作者在不同机器上的整请求结果也有相反方向，所以本页不把该策略写成无条件加速。`DS4_SETTLE_STORE=1` 恢复预填；新逻辑会跳过 CPU RAM copy 已持有的专家，避免重复读取。（`ds4_model.cu:cache_settle`；`ds4_experts_rule.hpp:settle_store_default/settle_skips_copy_experts`。）

另外两项默认试图减少后续冷读：引擎加载时的 `preload_store` 会先预填较可能使用的 CPU 专家，剩余 store 槽还能放入可能从 GPU 退回的冷专家；发生符合条件的单设备 GGUF 专家替换时，将 GPU 退出者直接复制到 store 槽，复制完成后将该 store 槽标为可读，省去下次从 SSD 重新读它。它们由 `DS4_STORE_SPARE`、`DS4_STORE_PUT` 控制，不是把全部 GPU 专家再无条件复制一遍。（`ds4_model.cu:preload_store`、swap 路径中的 `put_begin/put_done`。）

### 5.2 Qwen 的多卡层划分减少重复流送

另一项累积变化针对 CUDA layer split 的长 Prefill。原来的 chunk-major 次序是“一个 chunk 走完各层，再换下一个”；layer-major 在较大的 super-chunk 内先让同一层处理更多行，再推进下一层，使该层的流送专家少被重复读取。默认目标上限为 32,768 token，但仍受内存与运行条件限制。

以 32K 输入、原 chunk 为 8K 的教学情形为例，同层专家若在四个 chunk 都出现，旧次序可能重复装入四次；能合成一个 super-chunk 时，该层可把这些行组织在同一轮权重读取中。代价是更多行状态、索引和临时缓冲同时存在。显存不足、图片、特定 drafter taps、KVA 等条件可使入口退回普通路径；“两卡”本身不是一定启用的充分条件。（`src/prefill/prefill.cpp:lm_prepare/run_layer_major/run`；`sm120_series.hpp:prefill_layer_major_default`。）

本轮核了入口、组织目的和回退条件，未逐项审计多卡传输及全部 kernel。近似长 prompt 的 KVA、批量多卡流水和 split-serve 也出现在发布说明中，但不是本页已核实现范围；其中 KVA 和 split-serve 是需主动开启的选项，不能混入默认 Spark/Mac 路径。

## 6. 怎样读本次性能与质量证据

| 作者报告的观察 | 决定含义的条件 | 能说明与不能说明什么 |
| --- | --- | --- |
| Spark IQ3_S prompt 综合约 1.20×，NVFP4 约 1.24× | 一台 Spark；64K context；4K/16K/32K prompt；256-token 回答；每格四次，中位数；同引擎四开关 on/off | 支持该配置的 prompt 改善；decode 约 0.996× / 1.02×，不支持照搬早期每项约 5% 的 decode 增益 |
| Mac DeepSeek 2.00 代码短回答 15.2–16.0 tok/s，2.25 为 14.7–15.3 | M5 Max 128 GB；发布默认、六专家；每项两个新进程运行；另有加载后闲置的约 60 GB Qwen 服务 | 是共享文件缓存条件下的结果，不是空机、所有 M 系列或 64 GB Mac 的保证 |
| Mac 两档每 token SSD 读取约 48 MB / 111 MB | 同一指南的 2.00 / 2.25 条件 | 提示活跃读取可能成为瓶颈；不是模型固定每 token 必读的格式常数 |

上述数值来自固定指南与发布说明，均未在本轮重测。Spark 的融合/FP4 激活路径在作者长 prompt 检查中改变了 logits 与部分回答；61 任务 on/off 检查各有得失，不能把“通过更多任务”写成普遍质量提高。Mac 的长期稳定性、低于 128 GB 机器和超过约 32K 的 prompt 未覆盖；Spark DeepSeek 主要是短聊天，不能将另一模型的 64K 测试移给它。

本轮已核来源身份、默认规则、所选加载/分派/内存与同步连接。未安装 Strata、下载模型、编译、运行设备或复现速度；未核全套 Metal/CUDA 数值核、所有并发/多卡/故障分支。下一步若要判断实际机器的收益，应固定二进制、模型包、驻留状态和开关，分别测 Prefill、收尾与 Decode，并核对阶段输出；继续静态阅读不能替代这些设备证据。

## 来源身份

- Niko1221/Strata，源码标签 `v0.2.7.1`，commit `46c152a1310f77cd2f0ce2c7cd213962df14fe83`：`https://github.com/Niko1221/Strata/tree/46c152a1310f77cd2f0ce2c7cd213962df14fe83`；本页提到的 Spark/Mac 指南均取该树。
- Niko1221/Strata 发布说明，Release 标签 `v0.2.7`、标题含 `0.2.7.1`，获取于 2026-10-29，保存为同来源条目的 `release.json`：`https://github.com/Niko1221/Strata/releases/tag/v0.2.7`。其追加说明与源码标签分别固定。
