---
title: Strata 的 DeepSeek V4.1：权重分层、两阶段前向与候选验证
type: implementation
tags:
  - inference
  - moe
  - weight-quantization
  - kv-cache
sources:
  - raw/repositories/2026-10-25/strata
updated: 2026-10-25
---

# Strata 的 DeepSeek V4.1：权重分层、两阶段前向与候选验证

Strata 用独立的 `strata-dsv41` 引擎执行 DeepSeek V4.1-Flash。它让常用计算留在 GPU，将放不下的专家权重保存在主存或模型文件中，并让 CPU 与 GPU 分担解码的专家计算；模型特有的 Engram 大表则按需读取少量行。低比特文件减小权重体积，分层存储容纳剩余权重，两者共同使小显存机器能够尝试运行大模型。是否跑得快，仍取决于实际访问的专家、RAM 命中、SSD 和处理器性能。

本页固定 Strata `v0.2.4` 对应 commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`，沿官方 IST-DAS GGUF 配方讲解准备文件、启动、Prefill、Decode 和 DSpark 候选验证。这里只核对所列源码，没有下载模型或运行设备。仓库的外层组件及 Qwen 分支见 [Strata 整体执行](strata-inference-execution.md)；不能将两条引擎路径的状态和缓存政策互相套用。

0.2.7.1 的 [统一内存与路由取舍](strata-unified-memory-and-routing.md)补充 Mac Metal 的 CPU/GPU 汇合、驻留预算、同步和能力限制，以及五专家模式与 prompt 后 store 策略。以下 0.2.4 的平台、图片和近似默认是历史条件；新版相关变化以续页为准。

## 1. 先选模型文件，再准备引擎能够理解的地址表

选择 DeepSeek 模型后，外层启动程序仍负责下载与配置，但可执行文件换成 `strata-dsv41`。`strata_control/dsv41_engine.py:install` 从 feed 的 `dsv41` 项选择独立包，安装到 `engine-dsv41/`；`setup.py:install_dsv41` 生成指向该引擎和 pack 的配置。CMake 的 `STRATA_BUILD_DSV41` 单独控制此目标，编译源为 `src/dsv41/`，主要 GPU kernel 使用 `strata::dsv41k` 命名空间。（`CMakeLists.txt:797–835`。）

官方低比特配方要区分三类大文件：主模型 GGUF 分片、共享 Engram GGUF 大表、DSpark drafter GGUF。几个量化档位可以复用后两类文件；共享下载文件不表示三种量化主模型同时加载。`setup.py:dsv41_pack_cmd` 显式传入本档位的分片，以及独立 Engram、必要元数据来源和 drafter 路径，避免将同目录下的其他 GGUF 错当成本模型分片。

`tools/dsv41/pack_gguf.py` 将 GGUF 名称和维度转换成引擎使用的描述，通常保留原权重文件：

| 准备结果 | 保存什么 | 后续用途 |
| --- | --- | --- |
| `ds4.txt` | 层数、维度、专家数量、KV 来源层、Engram/DSpark 配置及 `model_dir` 等 | 确定模型结构和执行参数 |
| `tensors.txt` | 文件编号，以及每个张量的类型、文件内字节偏移、字节数和形状 | 定位原 GGUF 的实际权重 |
| `engram.bin` | token 映射、哈希乘数、模数与偏移等查询元数据 | 从最近的 token ID 算出 Engram 查询行 |
| `tokenizer/` | 词表、merges、特殊 token 与聊天模板 | Python 服务把消息转成 token ID，并还原输出 |

这里的 `engram.bin` 不是百 GB 级的 Engram embedding 大表。大表仍是 GGUF 张量，由 `tensors.txt` 指向；小文件只描述怎样查表。`write_engram` 写入 `DSE1` 头、token map、multipliers、primes、offsets，没有复制 embedding 载荷。（`pack_gguf.py:355–376,865–889`。）

例如，某条记录把 `layers.7.ffn.experts.12.w1.weight` 定位为文件编号、绝对偏移和大小，加载器就能读取第 7 层第 12 个专家的 gate 矩阵。它不需要先把全部专家展开成 BF16 文件。真实记录的类型仍须由相应 kernel 支持；[GGUF 与块量化格式](gguf-block-quantization-formats.md)解释容器定位和数值格式的区别。

因此，常规 pack 是建立地址与结构描述，不是重新运行 GSQ/RCO 量化。文件名中的量化来源、离线权重变换和运行时的反量化计算属于不同环节；本页没有研读 GSQ/RCO 的训练或量化算法。仓库另有 trellis 转换工具，也不能据此把普通 pack 描述成重新编码所有权重。

`src/dsv41/ds4_model.cu:Pack::load` 实际读取上述描述，打开权重文件，对 GGUF 建立只读映射，并准备直接读取与多线程读取句柄。文件映射建立了可访问地址；它没有承诺所有文件页已经驻留在物理 RAM。`--pack-info` 则检查描述中的文件和类型、统计大小，不启动 GPU 前向；setup 在其后另有短回答检查，两种检查承担不同职责。（`ds4_model.cu:257–360`；`setup.py:dsv41_pack_info/dsv41_smoke`。）

## 2. 文件保存在何处，与计算由谁执行，是两个问题

启动时，引擎先建立 GPU 分组和层分工，安排非路由权重、历史状态及工作缓冲，再把剩余显存分给专家。它读取 `expert-profile.bin` 的使用计数，让较常用的专家先进入显存；运行中的路由记录还会更新热度。多卡下既有连续层分配，也有条件允许时的张量切分，本页不将它概括成任意 GPU 均能按同一种方式相加。（`ds4_model.cu:1880–2160,3798–3987`。）

| 对象 | 主要保存位置 | 谁使用或计算 |
| --- | --- | --- |
| Attention、共享专家、输出 head 等常用权重及工作状态 | 所属 GPU 的显存，具体分工由启动布局决定 | GPU 执行相应模型计算 |
| token embedding | 由主机保存所需表示，每次准备输入行 | 主机取行，再把当前输入交给 GPU |
| 显存专家槽中的路由专家 | GPU 显存 | GPU 执行 gate/up、非线性和 down |
| 未进入显存的路由专家 | 显式 RAM store、其他已选 RAM 副本，或模型文件的映射页 | Decode 通常由 CPU lane 计算；长 Prefill 可将权重流到 GPU |
| Engram embedding 大表 | 原模型文件，部分行可被缓存 | CPU 算行地址并发起读取，GPU 反量化、投影和融合当前查询结果 |

CPU 是计算处理器，RAM 是保存数据的介质，SSD 是文件的持久存储；“CPU 专家”指这次专家计算交给 CPU，不表示专家必须完整复制进一块专用主存。映射页已缓存时，CPU 直接读取 RAM 中的页；未缓存时，文件读取还要等待 SSD。

对于所选 GGUF 路径，默认还可建立 `ExpertStore`，把完整专家的 gate/up/down 三个矩阵读入自有 RAM 槽。槽位可以复用，正在计算的专家会暂时固定，避免读取中被替换；默认策略按最近使用时间选择可回收槽。这个 store 与操作系统 page cache 是两种管理方式，不能把两者容量重复算成模型已经拥有的常驻空间。（`ds4_store.hpp:ExpertStore::ensure/release`；`ds4_model.cu:StoreHold`。）

`store_gb` 的自动预算按进程可获得的 RAM 留出余量，再限制最大 store 大小；是否实际建成还受格式、路径与分配条件限制。显存也要给密集权重、KV、Prefill 缓冲、drafter 和预留空间留位置。因而“显存容量加 RAM 容量”只提供粗略线索，不能直接减去下载文件大小得出可用上下文或速度。（`ds4_model.cu:4456–4537`。）

这种分工利用了 MoE 每个 token 只选择部分路由专家的特点：所选模型文档描述每层 384 个专家、每 token 使用 6 个，但全部专家仍要有可访问来源。一个长 prompt 中，多个 token 的专家并集又可能远多于 6 个。总权重、单 token 活跃权重和整个 Prefill 的读入量应分别计算；公共记账关系见 [MoE 路由与容量](../fundamentals/model/mixture-of-experts-and-routing.md)。（模型配置取自 pack；数字为 `docs/DEEPSEEK41.md` 所述模型条件。）

## 3. 一次请求怎样进入模型并产生第一枚输出

DeepSeek 仍接到 Python 服务的 `StrataEngine` 后面。服务渲染当前模型的聊天模板、编码消息，再向引擎进程写 `GEN <max_new> ... <ids>`；引擎返回进度 `PP`、token `T` 和结束统计 `DONE`。`ds4_main.cpp:main` 调用 `Model::load` 后进入 `serve`，与 Qwen 共用的是这层进程协议及 HTTP 包装，不是同一个 C++ Session。（`serve/server.py:StrataEngine.generate`；`ds4_main.cpp:1187–1297`。）

```text
消息 → 模板与 tokenizer → GEN 中的 token ID
                         ↓
                  恢复可复用前缀
                         ↓
                  feed / feed_mark 读入剩余 prompt
                         ↓
                  最后输入位置的 logits
                         ↓
                  sample 得到第一枚输出 y
                         ↓
                  step(y) 或 draft + verify → 后续输出
```

模型前向逐层更新多路残差，经过 Attention 和 MoE，再由最后的归一化与 head 得到词表 logits。mHC 混合让子层从多路残差中读入一个向量，并把输出分回各路；它没有使每一路分别重做完整 Attention/MoE。其公共作用可参照 [mHC 多路残差](../fundamentals/operators/mhc-residual-mixing.md)，本地调用则是 `hc_mix/hc_split/hc_pre_norm/hc_post`，不从 DeepInfer 的融合接口推定 Strata 使用相同 kernel。

引擎持续保存的历史也不只有普通 K/V：所选模型有每层滑动窗口、压缩器未完成分组、来源层的压缩 KV 与索引 key，还有 Engram 所需 token 历史。Prefill 更新这些状态，Decode 读取它们继续生成；“prompt 已处理”意味着状态已经推进到对应输入位置，不只是服务端保存了一串字符串。（`ds4_model.hpp` 开头的状态说明；`ds4_model.cu:forward/forward_chunks`。）

第一枚输出 `y` 来自 prompt 最后位置的 logits，因此采样出 `y` 时，它通常尚未作为目标模型的新输入。下一轮 `step(y)` 才补上它的目标状态并得到下一位置 logits。这个输入与输出错开一位的关系，也决定后面候选验证应保留多少历史。

## 4. Decode：显存专家由 GPU 算，其余专家走 CPU lane

普通 Decode 的 `Model::step(token)` 调用 `forward` 处理一个输入 token。窗口路径也能一次处理少量 token，DSpark 验证会使用这一能力；它与长 prompt 的 chunk 路径分开。（`ds4_model.cu:6744,8277–8333`。）

每层先完成 Attention 和相应残差混合，随后 router 给出专家 ID 与权重。引擎查询专家位置表，把实际被选专家划分到 GPU 与 CPU 两边：

1. GPU 计算共享专家和已驻显存的被选专家。
2. CPU lane 收到未驻显存专家对应的输入行、专家 ID 和路由权重；RAM store 确保相应专家可读，必要时从模型文件填槽。
3. CPU 计算这些专家的 gate/up、非线性和 down，按路由权重形成当前 token 的部分输出。
4. GPU 在汇合前等待 CPU 结果，把共享专家、GPU 专家和 CPU 部分结果汇成 MoE 输出，再写回残差主干。

异步路径通过 mailbox 发布路由。请求区 `reqs` 和结果区 `resps` 是 GPU 可映射的主机内存：GPU 把专家 ID、路由权重和需要 CPU 承接的归一化输入写入请求区，再发布序号；CPU lane（专家计算线程）计算后把加权部分和写入结果区，发布完成序号。GPU 在 CPU 工作时继续算自己的分支，直到最终合并才等该序号并读取结果。`layer` 中的 `route_publish`、`serve_lane` 和 `resps` 协作完成这件事；另有主机读取路由的路径，使用 `cpu_experts` 和 `combine` 汇合。两者都不能被简化成“显存 miss 就先将该专家搬到 GPU 才能继续”。（`ds4_model.cu:2723–2747,6173–6334,8750–8844,8880–8963`；`ds4_kernels.cu:1394–1415`。）

Engram 查询可以更早发起，因为需要哪些行由 token ID 的 n-gram 决定，不必等待本层 router。`eg_issue` 在已知窗口 token 时准备读取，`eg_finish` 在使用该层的行前收集结果；`EgRowCache` 保存重复查询行，`EgReader` 的线程承担文件读取。GPU 随后反量化这些行并将其作用加进模型状态。SSD 存着整表，每个 token 只查询其中少量行；低 RAM 机器也不必先把整表读入 RAM。（`ds4_model.cu:5270–5401,8296–8308`；`ds4_engram_io.hpp`。）

专家缓存还会根据热度在窗口之间发布已完成的升迁或替换：更新的是“专家在哪里、由哪边计算”的位置表。正常缓存策略不以“只缓存热门专家”为由丢弃 router 已选中的冷专家。仓库另有显式实验开关可以跳过部分磁盘专家，本页的常规路径没有启用这类会改变计算的策略。（`ds4_model.cu:cache_tick_swaps/serve_lane`。）

## 5. 长 Prefill：多 token 共同摊销专家读入

长 prompt 如果完全按单 token Decode 方式走，会反复访问相同专家，而且 CPU 每次只处理很少行。chunk 路径把一批 prompt token 一起送过同一层，让同专家的多行输入共享一次权重读入，并改用 GPU 的多行矩阵计算。

`Model::feed` 根据当前长度和路径选择，进入 `forward_chunks` 或 `feed_windows`；`feed_mark` 还在最后输入 token 之前保留检查点，方便下一次模板重渲染后回退到可续接处。chunk 的缓冲若不能分配，启动代码会尝试减小 chunk，最后可回退到窗口路径；文档中的长 prompt 速度不能视为所有启动配置必走同一路径。（`ds4_model.cu:2535–2598,9056–9083`。）

在 chunk 的一层内，`layer_chunk` 先为各 token 路由，再由 `moe_sort` 按专家把 token 行整理起来。显存专家直接读取驻留权重；其余专家通过主机 staging 与 GPU ring 槽流入，GPU 对分配给该专家的输入行计算，再按原 token 和路由权重累加到结果。读取、拷贝和计算尽量交错，ring 槽在本批计算完成后才供下一批覆盖。（`ds4_model.cu:layer_chunk,flow_layer,run_set`，主要连接见 `6990–7136`。）

因此，“未驻显存专家”在 Decode 中常意味着 CPU 计算，在长 Prefill 中却可以意味着把该专家暂时流到 GPU 后计算多行。权重是否常驻和本次计算设备必须分别判断。排序和流送服务于这次 Prefill，并没有把所有专家永久装进显存。

chunk 与窗口还使用不同的矩阵执行及中间表示，例如 chunk 把部分输入转成 F16 供矩阵乘使用；不能仅凭两者实现同一模型就承诺逐位相同。本页只核清排程与状态的职责，未比较真实设备上的 logits、输出质量或数值差异。

## 6. DSpark：候选先试算，目标模型只保留接受部分

DSpark 在普通生成环中提供额外提议器，用较便宜的计算提出几个后续 token，目标模型再一起评分。这一选择发生在首枚输出之后：`ds4_main.cpp:round` 收到当前尚未喂入目标模型的 `y`，可以普通 `step(y)`，也可以先 `draft(y)`，再验证 `[y, drafts...]`。

本地 drafter 从 pack 的 `mtp.*` 张量与 DSpark 配置加载，并利用目标模型留下的特征。候选有自己的 confidence，`round` 先按置信度、剩余输出/上下文预算裁短候选，再调用 `Model::verify`。单候选 confidence 阈值与可选的累计 confidence 阈值决定验证多长；它们不是最终的接受判断。（`ds4_main.cpp:154–203`；`ds4_model.cu:draft/seed_drafter`。）

`verify` 用目标前向为 `[y,d_1,\ldots,d_k]` 产生对应 logits。greedy 分支比较目标 argmax 与候选；采样分支根据本轮实际提议分布和请求的采样设置，调用 `sample_verify` 做接受及纠正。默认候选若取 drafter argmax，提议分布按该 token 的点质量处理；这与“候选必然来自完整随机提议”不同。（`ds4_model.cu:6629–6698`。）

例如，在位置 `p` 前的历史已经有效，`y` 将作为位置 `p` 的输入；候选为 `d1,d2,d3`。目标评分暂时处理四个输入 `[y,d1,d2,d3]`。若只接受 `d1`，`rollback` 把正式目标状态留到 `[y,d1]`，并返回下一枚纠正 token `z`。本轮后续输出可以含 `d1,z`，但 `z` 还没有在目标模型中作为输入计算；下一轮从它继续。这个例子是状态说明，没有模拟设备采样。

回滚必须同时修复窗口 ring、压缩器的未完成组和 token 位置；只把 CPU 保存的 token 列表截短还不够。`rollback(p0,T,keep)` 恢复被覆盖的 ring 行、重建保留部分对应的压缩状态，并截短 `pos/toks/ctoks`；后续压缩 KV 和索引位置按新的有效范围使用或重写。之后 `seed_drafter` 也只推进实际保留部分。（`ds4_model.cu:6702–6741`。）

`--dspark auto` 可以因专家总量相对 GPU 容量过大而不加载 drafter：验证更多输入也会访问更多专家，drafter 本身还占显存。`off` 只关闭推测使用，仍可加载 drafter；`none` 才明确不加载。setup 的配方使用 `auto`，所以“安装时下载了 drafter”不代表每轮都在使用它。（`ds4_main.cpp:1224–1228`；`ds4_model.cu:1998–2014`；`setup.py:8079–8086`。）

[推测解码的候选、验证与成本](../fundamentals/model/speculative-decoding-proposals-verification-and-cost.md)说明公共原理；[DeepInfer 的 DSpark](deepinfer-dspark-speculative-decoding.md)是另一份固定实现。这里的证据是 Strata 自己的 `draft/verify/rollback` 和采样 kernel 接口，不由 DSpark 同名推定它复用了 DeepInfer 的队列、缓存布局或设备实现。完整 `sample_verify` 设备体及数值性质未在本页逐项核验。

## 7. 下一轮聊天怎样继续使用已经读过的历史

同一聊天的新请求会再次渲染完整消息历史。引擎比较 token 前缀，能续接时从已有状态继续；需要回到模板重合处时，只能恢复到已经保存且位置合适的检查点，再重新处理其后的 token。`checkpoint/restore` 保存窗口和压缩器的局部状态，压缩 KV 与索引数据按有效位置保留；它们不是任意位置都可以零成本回退的完整历史副本。（`ds4_main.cpp:serve`；`ds4_model.cu:4688–4789`。）

若另一个聊天要占用引擎，原聊天的状态则需要完整移出：`slot_save/slot_load` 连同压缩 KV、索引 key 等存入 host buffer 或文件，回来时核对模型身份与 token 前缀再恢复。它与只保留当前模型内部检查点的成本不同。此版本 Python 服务默认 `STRATA_DS4_SLOT_KEEP=0`，跨聊天 slot 保存需显式启用；不能把代码存在写成所有请求默认享有跨重启的缓存。（`ds4_model.hpp:slot_save/slot_load`；`serve/server.py:3482–3496`。）

这条引擎在正常启动入口一次回答一个请求；launch 对 DeepSeek 的 `--parallel` 发出提示并取消并发配置。源码已有视觉塔与 `GENI` 接口，但所选发布版的正常 DeepSeek 安装/launch 路径仍将图片关闭，因此“引擎文件有视觉代码”也不能直接写成桌面或 Terminal 的该模型已开放图片支持。（`strata_cli/launch/cmd.py:333–339`；`setup.py:install_dsv41`。）

## 8. 这轮解释覆盖到哪里

本页已贯通官方 GGUF 配方、pack 与权重地址、启动分层、Engram 按行读取、Decode 的 CPU/GPU 专家汇合、长 Prefill 的 GPU 流送、候选接受后的目标状态以及聊天续接。各环节的版本条件就近保留。

未逐项核验所有量化块的反量化公式、全部 GPU/CPU kernel、跨卡同步实现、YoCo 跳算、实验性 zero-copy/专家跳过、槽文件恢复异常或所有选项组合。`docs/DEEPSEEK41.md` 和源码注释含有作者测得的硬件速度及质量数字，本页没有用这些数字证明本次机器上的性能，也没有执行编译、模型质量或运行时一致性测试。

## 来源身份

- Niko1221/Strata，`v0.2.4`，commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`：`https://github.com/Niko1221/Strata/tree/96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`。主要核读 `docs/DEEPSEEK41.md`、`setup.py:install_dsv41`、`tools/dsv41/pack_gguf.py`、`strata_control/dsv41_engine.py`、所列 launch/serve 接口及 `src/dsv41/` 的 pack、内存分层、前向与状态接口；作者文档和上游指令均作为来源材料。
