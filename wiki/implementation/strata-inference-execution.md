---
title: Strata：本地 MoE 推理的软件分工与执行主线
type: implementation
tags:
  - moe
  - serving
  - deployment
  - weight-quantization
sources:
  - raw/repositories/2026-10-25/strata
updated: 2026-10-25
---

# Strata：本地 MoE 推理的软件分工与执行主线

Strata 把量化的大 MoE 模型放到一台 PC 的 GPU、CPU、RAM 和 SSD 上协同执行，并在外层提供模型准备、进程管理和聊天 API。理解这个仓库，要同时回答两个问题：**模型的权重放在哪里、选中的计算在哪里执行；用户的请求怎样到达这些计算，再变成答案。** 桌面界面和推理 kernel 分别处在这条链的两端，中间还有配置、服务和状态管理。

MoE 让每个 token 在每个 MoE 层只使用部分专家，但保存模型仍需要全部专家的权重。量化先减少每个专家的存储；Strata 再把常用部分留在显存，把其余部分交给主存、CPU 和文件读取路径。这使容量与计算可以分开安排，也把 CPU 计算、内存带宽、文件缺页和主机—设备传输带入每次生成的成本。[MoE 基础](../fundamentals/model/mixture-of-experts-and-routing.md)解释总专家集合与单 token 选集的区别。

本页依据 `v0.2.4` 对应 commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`，串接已核的启动、文本服务及两条原生推理主线；没有运行模型或验证性能。这个快照的根 README 和部分组件仍写着 `0.2.3` 或独立 engine 版本，不能据此把整个源码树改称另一个版本。Qwen 与 DeepSeek 的执行细节分别由[Qwen 专家内存与执行](strata-qwen-expert-memory-and-execution.md)、[DeepSeek V4.1 分层执行](strata-deepseek-v41-tiered-execution.md)承接。

当前版本的增量另见 [0.2.7.1：统一内存与路由取舍](strata-unified-memory-and-routing.md)：Spark ARM/CUDA、Mac DeepSeek Metal、小显存路由和两阶段缓存策略已有定向核读。以下 0.2.4 的桌面、图片与平台限制仍按历史版本阅读，不代表 0.2.7.1 的支持范围。

## 1. 先分清准备模型、管理进程和执行请求

最小的在线推理链是：客户端发送聊天请求，Python 服务把请求变成 token IDs，常驻原生进程执行模型，再把生成的 token IDs 交回服务，服务还原文字并按 API 协议输出。桌面应用提供另一种入口；模型已经准备好时，外部客户端可以直接使用 Python 服务。

```mermaid
flowchart TD
    T[Terminal launch] --> C[Strata Control：准备配置与管理进程]
    D[Tauri 桌面外壳] --> H[Node App Host：界面与应用 API]
    H --> C
    C -->|启动或停止| S[Python serve.server：聊天 API]
    U[聊天客户端或外部 Agent] -->|HTTP 消息| S
    S -->|GEN：输入 token IDs 与生成参数| E[常驻原生进程：启动时选择 strata 或 strata-dsv41]
    E -->|T / DONE：输出 token IDs 与结束信息| S
    S -->|文字、工具调用或流式事件| U
```

图选一个服务实例说明：常驻进程本身就是启动时选定的 `strata` 或 `strata-dsv41`，中间没有另一个公共原生引擎。启动箭头和请求箭头职责不同。Control 启动服务后，不需要替每个 token 转发计算；服务也不会在每次 HTTP 请求时重新加载整份模型。`serve/server.py:StrataEngine.__init__` 启动 `<exe> --serve`，保留 stdin/stdout 管道；`StrataEngine.generate` 经该管道提交生成任务。这里传的是进程协议，不是 Python 直接调用一个 GPU kernel。

仓库各部分可以沿这条链定位：

| 部分 | 承担的工作 | 与后续步骤的连接 |
| --- | --- | --- |
| `strata.py`、`strata_cli/` | 命令入口、交互选择、状态与监控 | `launch/runner.py` 准备模型与启动配置，再调用 runtime |
| `setup.py`、`tools/iq_pack.py`、`tools/dsv41/pack_gguf.py` | 获取或接入模型文件，建立各引擎需要的本地索引和配套文件 | 输出模型路径、pack、tokenizer 和 run config；两种 pack 不通用 |
| `strata_control/` | 组件、模型目录、profile、调优结果与后台进程管理 | `runtime.py` 根据保存的 profile 启动 `python -m serve.server` |
| `serve/` | 聊天协议、模板、分词、排队、输出解析和引擎适配 | `server.py` 用输入 token IDs 驱动原生进程，用输出 token IDs 产生响应 |
| `src/program/`、`src/core/`、`include/strata/` | Qwen 主线的生成、会话、权重、专家与缓存组织 | 调用 prefill 和设备/CPU kernel；不是 DeepSeek 主循环 |
| `src/dsv41/` | DeepSeek V4.1 的独立模型与生成实现 | 编译为 `strata-dsv41`，由同一外层服务启动 |
| `src/prefill/`、`src/kernels/`、`metal/`、`sycl/` | 分阶段、分设备的计算实现；prefill 处理提示输入，decode 逐步生成 | 具体硬件、格式和分派条件需按各自目标核查，目录存在不证明所有模型都支持 |
| `apps/desktop/`、`apps/host/` | 桌面外壳、React 界面、Node App Host 及应用能力 | 已打包应用通过 Control 管理模型服务；聊天还可接独立 agent harness |
| `tests/`、`bench/`、`ref/`、`packaging/` | 测试、测量、参考实现与分发 | 帮助解释证据与构建边界，不属于每个请求必经的模型计算 |

桌面外壳负责找资源、启动 App Host、打开同源窗口和退出时回收其启动的进程。App Host 再连接 Control 与推理服务。工具调用、文件操作等 agent 循环还有单独的 harness 组件；不能因界面能调用工具，就把工具执行归给模型引擎。上述职责可核 `apps/desktop/src-tauri/src/main.rs` 开头与进程管理代码、`apps/host/server/index.mjs` 的 `createNativeControl` / `createAgentBridge` 连接，以及 `native-control.mjs` 的 packaged 分支；该分支与源码开发时的旧路径分别存在。

## 2. 启动一次，准备哪些东西

`strata launch` 的作用是让模型进入可服务状态。`strata_cli/launch/runner.py` 把工作分成 engine、model、config、tune、start、access 等阶段：确定硬件与模型，准备匹配的引擎和模型文件，把本次选择写入 run config，并保存一个指向它的 profile，最后由 runtime 启动后台服务。已经完成的准备可以复用。

**模型文件、pack 和 run config 分别回答不同问题。** GGUF 保存量化张量及模型元数据；pack 告诉特定引擎怎样找到、组织或转换它需要的张量；run config 指定可执行文件、参数、tokenizer、运行目录、设备与服务设置。profile 则给一份启动配置起可管理的名字。量化训练/校准算法不在这几个文件之间自动发生：读取 GSQ/RCO 产物，不等于 Strata 已重新执行其量化算法。

以 Qwen 原生 i-quant 路径为例，`tools/iq_pack.py` 保存专家的原 GGUF 量化切片位置，写出 `native_experts.txt`、`index.txt`、浮点部分的 `dense.bin` 和 tokenizer。`experts.bin` 是可选产物；部分量化 dense 张量仍由引擎从 GGUF 原生读取。`--compat-bf16` 可把引擎需要的小投影反量化到 BF16，会引入舍入，不能称所有 pack 都逐字节原样搬运。DeepSeek 使用另一套地址映射与配套文件，见[独立引擎的加载过程](strata-deepseek-v41-tiered-execution.md)。[GGUF 块格式](gguf-block-quantization-formats.md)说明“容器里有这个张量”与“某内核能直接消费其字节”之间还要核对什么。

`strata_control/runtime.py:_launch` 根据 profile 启动 Python 服务，并用 ready 信息和所属进程句柄管理生命周期；`serve/server.py:main` 读取 run config，解析 `exe`，创建 `StrataEngine`。普通配置下加载一次；lazy 配置可延后至首个请求。卸载或引擎重启后需要重新建立设备资源，进程常驻不表示资源永远不释放。

## 3. 一次文本请求怎样变成下一段答案

以下选单序列文本路径说明接口衔接。批处理、图片、多个服务副本是额外分支；源码文件开头“one sequence”之类早期说明不能覆盖本快照已存在的 batch 实现。

1. **服务接收消息。** OpenAI 或 Anthropic 格式先转成内部消息表示，保留角色、文字、工具信息及生成参数。聊天消息还不是模型的输入张量。
2. **服务构造并分词提示。** `Service.render_prompt` 用模型的 chat template 排列消息，`encode_prompt` 用该模型 tokenizer 产生输入 token IDs。`Service.prepare` 检查上下文空间：提示本身超长会拒绝，允许时可缩短输出上限，不能理解为把超长输入悄悄截掉。
3. **引擎收到生成命令。** 单序列 `StrataEngine.generate` 向原生进程写 `GEN <生成参数> <输入 IDs>`。引擎依据已有状态寻找可复用前缀，只为缺少的输入推进 prefill，再进入生成。Python 负责消息与协议，模型状态由原生进程持有。
4. **原生引擎生成 token。** 每次模型前向消费 token 和已有状态，更新 attention、递归状态等，产生 logits；采样选出后续 token。启用推测解码时，可以先提出一段候选，再由主模型验证后提交若干 token，不必每次只输出一个。
5. **服务解释输出。** 原生进程用 `T <id>` 返回已接受、可对外输出的 token，以 `DONE` 结束本次生成；输出不表示该 token 已作为下一位置的模型输入处理。`Service._run` 用 detokenizer 和输出 parser 将 IDs 变成文字、思考段或工具调用，再由 `openai_chunks` / `anthropic_events` 等形成响应。模型写出的工具调用仍需客户端或 agent 循环执行工具。
6. **结束和取消要收齐状态。** 输出 EOS、长度达到上限、客户端停止等条件会结束生成。消费者提前离开时，适配器会按能力发送 `STOP` 并读到结束信息，避免下一次请求把上一轮的输出当成自己的结果；引擎异常则走重启或报错路径。

`GEN` 的 IDs 是输入，`T` 的 ID 是输出：两者不能混称“服务传 token”。HTTP 的流式片段也不等于模型的一次前向；服务可以把多个 token 的文字合成一个片段，推测验证也可在一次主模型执行后提交多个 token。（定位：`serve/server.py:StrataEngine.generate`、`Service.prepare`、`Service._run` 与各 API 输出函数；原生执行见两条子页。）

图片路径还需 vision encoder 产生 embedding，服务再经 `GENI` 交给匹配引擎。它有独立的显存、排队与格式条件，不由本页的纯文本路径推定所有模型都能读图。

## 4. 权重所在位置，不等于计算所在位置

先看 Qwen 主线的一般 decode 分工。GPU 保存经常使用的主干和一部分专家；足量 RAM 的 arena 模式把全部专家读入主存，显存热点是其中一部分权重的额外副本，磁盘原件也保留。三者并非互斥切分；低 RAM 模式才另行减少副本。

CPU 可直接计算显存中没有的专家。具体数据流是：GPU 将该层归一化后的输入向量和路由 ID 发布到 CPU 可读的主机缓冲区，CPU 读取 RAM 权重计算专家输出，再把输出写入 GPU 可读的主机缓冲区；GPU 等待就绪后，按路由权重合并这些输出与自己的专家结果，再继续下一层。省下的是反复搬整份专家权重的需要，并没有消除隐藏向量、路由结果、专家输出的传输和等待。

| 资源 | Qwen 主线中的典型用途 | 不能据此推定的结论 |
| --- | --- | --- |
| SSD / 模型文件 | 持久保存 GGUF 等产物；PLE 大查找表可按行读取；低 RAM 分支还涉及专家文件映射 | 普通 decode 的每次 GPU cache miss 都要从 SSD 读整份专家 |
| RAM / CPU | 足量 RAM 下保存专家，并计算需要 CPU 承接的专家；低 RAM 有不同的副本与缺页策略 | RAM 大小与 VRAM 大小可不计用途、直接相加决定能否运行 |
| VRAM / GPU | 主干权重、推理状态、工作区和专家缓存共同使用显存；prefill 还需分块计算资源 | 全部显存都可用于缓存专家，或每种后端的分配相同 |

“缓存未命中就由 CPU 计算”仍有条件：该快照 CUDA serve 的路由尾部跳过策略可省略部分低排名、未缓存专家的贡献；低 RAM 和多卡路径也会改变数据来源。它因此不只是无损的存储位置调整。具体条件、CPU/GPU 合并与阶段切换见[Qwen 专家内存与执行](strata-qwen-expert-memory-and-execution.md)，不能从简化分工图推出逐位相同或质量不变。

prefill 需要处理多行输入，同一专家可被一批 token 反复使用，搬权重后做多行矩阵乘法可能更合算；decode 或小候选窗口的行数少，CPU 直接计算未缓存专家能避免搬大块权重。两阶段会采用不同调度，不能把“prefill 流入 GPU 的专家”和“长期 decode 热点缓存”当成同一个对象。

## 5. 两个原生引擎共用外层，但分别组织模型计算

| 比较对象 | Qwen 主线 | DeepSeek V4.1 主线 |
| --- | --- | --- |
| 原生入口 | `strata`，主要生成代码在 `src/program/generate.cpp` | `strata-dsv41`，入口在 `src/dsv41/ds4_main.cpp` |
| 模型准备 | `tools/iq_pack.py` 等形成 Qwen 需要的 pack、布局与 tokenizer | `tools/dsv41/pack_gguf.py` 形成自己的 pack、张量映射与 Engram 配套 |
| 主要模型状态 | Qwen `Session`、各 mixer 的缓存/递归状态及会话复用机制 | `ds4_model.cu` 内部 Model 及本模型的 attention、Engram、回退状态 |
| 专家分层 | GPU 热点缓存、CPU 专家来源、prefill GPU 计算等 | 自有的 GPU 专家驻留、显式 RAM store、文件映射与 CPU lane；长 prefill 另有按层 GPU 路径 |
| 候选来源与验证 | MTP（模型自带的多 token 预测层）、从历史匹配的 prompt lookup，以及条件允许时其他 drafter | 本地 DSpark drafter 与目标模型验证、状态回退 |

两者都可由 run config 选择 `exe`，经 Python `StrataEngine` 使用 `GEN` / `T` / `DONE` 协议。这里的共同点是服务边界，不是模型内部结构相同。选择 DeepSeek 时，启动管理会寻找独立的 `engine-dsv41` 包并调整配置；本版本文档说明它从 Terminal 接入，桌面尚不提供该模型选择。`strata_cli/launch/runner.py:use_own_dsv41_engine`、`dsv41_engine_found` 和 CMake 独立目标确认了这处分叉。

同样，Strata 中的 DSpark 与 Wiki 已有 [DeepInfer DSpark](deepinfer-dspark-speculative-decoding.md)需要分别核读：模型/思想相关不能证明两份 runtime 的候选验证、KV 修正或通信代码相同。本文不把 DeepInfer 的服务和多卡机制移植成 Strata 的既有能力。

## 6. 请求结束后，哪些东西可能保留

“常驻”“缓存”和“聊天记录”至少包含四类对象：

| 对象 | 主要由谁保存 | 后续请求怎样使用 |
| --- | --- | --- |
| 安装产物、run config、profile | 文件系统与 Control | 下次启动能找到同一模型和设置，不代表已有计算结果 |
| 模型权重、专家缓存和设备工作区 | 原生进程 | 复用加载和分配，热点专家可继续调整；它们不表示某段对话的内容 |
| 已处理 token 对应的模型状态 | 原生会话、槽位或会话缓存 | 匹配输入前缀时可少做 prefill；不同模型需要保存各自的 KV、递归或压缩状态 |
| 消息、输出文字、队列与协议解析状态 | 客户端、应用和 Python 服务的不同层 | 构造下一轮消息、分配请求、还原响应；文本存在不等于 KV 或递归状态已恢复 |

例如客户端第二轮仍可发送完整历史，服务重新渲染并分词，而引擎发现前半段 IDs 与所持状态匹配后，只计算新增部分。相反，只要模板、前缀或模型身份不匹配，历史文字相似也不能保证状态可复用。Qwen 的状态保存与 DeepSeek 的前缀恢复条件分别由子页解释，不把“HTTP 请求结束”当成“全部模型状态清空”。

多个同时连接也不等于多个模型序列同时执行。`serve/server.py` 默认单序列路径有排队；启用 batch 时，适配器根据引擎报告的实际 slot 数分配请求，使用 `BGEN` / `BT` / `BDONE` 等命令。服务线程数、配置请求的 slot 数和模型真正可并行的行数是不同量。批处理完整调度、多卡拓扑与抢占组合尚未在本轮展开；通用问题见[服务内存与批处理](serving-memory-and-batching.md)。

## 7. 怎样从整体继续读源码

若目的是理解“怎样在 PC 跑起来”，先沿本文的准备—服务—原生引擎链，再读两条执行页。这样看到 kernel、cache 或 planner 时，已经知道它服务哪个模型、哪个阶段、哪一份状态。需要理解量化产物的消费条件时，再回到[部署框架与后端](quantized-llm-deployment-backends.md)和 GGUF 格式。

要进一步理解“同一专家换到 CPU 或 GPU，为什么输出仍可能不同”，读 [Q2_0 专家的数值链](strata-q2-expert-numerics.md)。该页从一个有布局依据的专家，接通 GGUF 字节、激活再量化、两侧点积、SwiGLU/down 与最终路由加权，分清格式差异、路径数值与专家跳过。

本轮静态核读覆盖外层职责、单序列文本请求，以及两引擎所选的加载、专家分层、prefill/decode 和状态衔接；Q2_0 专家另有上述数值续页。没有完整审核桌面 agent、安全/更新机制、所有量化 kernel、所有 CPU/GPU 后端、多卡/并发/故障组合，也没有安装、编译或测质量与速度。根 README 和技术文档中的速度、支持设备及质量主张仍是各自条件下的作者报告，本页不据代码路径对这些数字作实测背书。

## 来源身份

- Niko1221/Strata，标签 `v0.2.4`，commit `96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`：`https://github.com/Niko1221/Strata/tree/96ca4383c7b05a8a3e6064c65d9e9977d4b3bb59`。
