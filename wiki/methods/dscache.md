---
title: DSCache：分开构造视频的累积与即时 KV
type: method
tags:
  - vlm
  - kv-cache
  - streaming
  - positional-encoding
sources:
  - raw/papers/2026-10-29/dscache
  - raw/repositories/2026-10-29/dscache
updated: 2026-10-30
---

# DSCache：分开构造视频的累积与即时 KV

DSCache 改变的是**近期 KV 如何构造**。普通流式模型在旧 KV 条件下编码新帧，高层的新 KV 因而含有历史影响；即使旧行后来被删，这种影响也可能继续传下去。DSCache 把最近几帧留在输入缓冲，等问题到来时仅以 system/sink 为条件重新编码，构造不依赖累积历史的即时 KV。回答再同时读取累积历史和即时 KV，以额外查询计算换取近期信息质量。

本页依据 ICML 2026 / PMLR 306 正式版 `pang26a`，核读主文及附录 A–F；代码固定为 `06176b1d5e8f0590679d8ea716513004712fc0ae`。静态核对聚焦 LLaVA-OV 的 StreamingBench 入口、输入缓冲/历史更新、即时重算、拼接和 RoPE patch；Qwen 的双帧缓冲差异仅定向读取，未全核其模型/生成分支，没有安装或运行。

## 1. 为什么删旧行不等于移除了历史影响

某层的新 token 输入已经经过前几层对历史的 attention，其投影得到的 K/V 也就含有历史条件。下一帧再以这些新 KV 为条件，历史影响可以间接延续。DSCache 论文称之为 cumulative effect；它是表示构造的依赖链，并非旧 KV 行物理上没有被删除。

附录 A 以单帧构造的 Value cache 为参考，比较不同构造上下文。LLaVA-OV-7B / StreamingBench 的表8中，流式构造上下文从4秒扩到32秒，cosine similarity 从0.81降到0.71，accuracy 从77.76降到76.67。单帧表示不是语义真值，相关性也不证明所有历史都是噪声；这组观察支持对依赖近期细节的任务减少历史干扰，不能证明历史条件普遍有害。长程推理仍需要累积信息。

## 2. 三份状态各自负责什么

令 $\phi(X,C)$ 表示“以旧缓存 $C$ 为条件，运行语言层编码输入 $X$，只返回新增 token 的各层 KV”。视觉编码器产生的输入特征与语言层 KV 是不同对象。

| 状态 | 保存内容与更新时机 | 作用 |
| --- | --- | --- |
| $C_a$ | 固定 system/attention-sink KV | 为构造及回答提供模型熟悉的起始上下文 |
| $B$ | 最近 $l_I$ 帧的语言层输入特征，FIFO更新 | 暂不在累积历史条件下构造这些帧的KV |
| $U$ | 最多 $l_U$ 的累积历史KV，输入离开 $B$ 时追加 | 保存较远上下文及其间接累积影响 |
| $I$ | 问题到来时从当前 $B$ 重新构造的即时KV | 提供不受 $U$ 构造干扰的近期信息 |

文字为便于理解统一按帧描述缓冲容量，实际每层 KV 的删除沿 token 轴进行；帧内 token 数随模型/分辨率变化。原文称 feature buffer，固定 Qwen 路径实际暂存原帧，并在凑够两帧后送视觉编码器，不能把所有适配器都当成相同特征布局。

整体时序可写成下面的论文流程示意；$\zeta(U)$ 是本次编码允许读取的历史子集：

```text
帧到达 X:
    X 加入 B
    若 B 溢出:
        E = 从 B 移出的最早输入
        U = [U, φ(E, [Ca, ζ(U)])]
        U 只留预算内最新历史 KV
问题到达 q:
    先完成截至查询时刻的帧更新
    I = φ(B, Ca)                 # 构造时不读 U
    C = [Ca, 选取的 U, I]
    用 C 编码 q，随后自回归生成
    独立 VQA 的查询/回答 KV 不写回长期视频状态
```

缓冲里的帧尚未进入 $U$，所以正常流程的近期 $I$ 与历史 $U$ 不重复覆盖同一批视频输入。$I$ 可以在每次查询重建；$U$ 跨查询保留。论文允许有连续对话任务时把回答放回缓冲，但所测独立 VQA 只保留视觉历史，不能把这条可选行为说成主实验默认。（式3–8、图2、附录 C。）

存储长度 $l_U$ 与更新时读取长度 $l_L$ 也要分开：$l_L\le l_U$，默认 $\zeta$ 取最近 $l_L$ 的历史。可以存较长历史，每次只读短子集构造新 KV。重新构造 $I$ 只隔离近期表示，**没有清除 $U$ 内已有的累积影响**；拼接后回答又会同时读两者。这不是重算整个视频所得完整因果前缀的等价缓存。

## 3. 无位置 K 允许重排位置，但等价性有条件

DSCache 保存应用 RoPE 前的 K，使用时才按本次 position IDs 旋转；V 按通常 RoPE 模型的形式不作该旋转。于是历史更新、即时构造和最终回答可以各自赋连续位置，防止索引无限增长。（§4.1、附录 B。）

数学保证只适用于**保留全部相关相对距离的共同平移**。令 $R(p)$ 为相同频率规则下的 RoPE，整理者将命题写成

$$[R(p-c)q]^T[R(r-c)k]=q^TR(r-p)k=[R(p)q]^T[R(r)k].$$

若两条执行中的内容向量、可见集合和 mask 相同，V 相同，则 attention 输出相同；加上其他子层不依赖绝对位置，可以逐层、逐步归纳。这个命题不意味着任意删除、拼接或压紧间隔都无损。比如原 sink 在0、历史在100，重新编号为0和1，相对距离从100变成1，就不属于同减常数。论文 §4.1 明确把 sink 与截断缓存重排连续编号排除在严格命题外。

同样，修改一个旧 K 的当前旋转位置不会倒回重算它在高层形成时的历史表示，也不恢复被删 token。这里的 position-agnostic 是**缓存不固化本次旋转**，不是模型不使用位置。其他多轴位置、动态频率缩放和不同 mask 组合不由上述普通 RoPE 恒等式自动保证。

## 4. 固定源码怎样落实这条路径

`DSCache/StreamingBench_last.py::generate_until` 按查询时刻先编码到达的帧。`llava_ov/long_function.py::visual_cache_encode_llava_spatial` 把每帧196个池化特征放进 `token_mem`，溢出的最早一帧才以 `visual_cache` 为条件送语言模型；历史超预算后，各层保留 system 前缀并删最旧视觉块。

查询时，入口先从 system cache 的副本编码缓冲中除最新帧外的特征，再追加最新帧的另一空间池化结果。**选择 `ls_*` 且实际取得非空历史时**，才去掉短缓存里重复的system，拼成system、long、short三段；`sample_long_cache`可按帧块抽样历史。`ltype='default'`、历史尚空或抽样未取得历史时，只使用含system的即时短缓存。CLI默认是`default`，README示例是`ls_1`，所以无额外参数运行不能直接当成论文的历史/即时联合方案。`continuous`分支把拼接后的长段位置重新连续编号；另一个分支保留被选历史的间隔。查询临时缓存从持久对象的副本构造，生成结果没有覆盖持久视频KV。（上述入口及 `concat_dynamic_caches`、`sample_long_cache`。）

`llava_onevision.py` 把 Qwen2 attention/model/generation 方法替换为 `generate_opt.py` 的版本。`ReID_Qwen2Attention_forward` 先 `past_key_value.update` 保存未旋转 K/V，再给当前 query 与完整临时 key 应用 RoPE。这个先写缓存、后旋转参与计算的顺序，是“无位置 K”实际成立的关键；只改 position IDs 而仍存旋转后的 K 会改变契约。

版本边界也影响复建。`requirements.txt` 固定 torch 2.9.0、transformers 4.49.0，并依赖外部 `TSwift_dev` commit `30f99565eb605bd8e4b89195efabe29ad4f37d35` 的 LLaVA 子目录。当前只核本归档中的相关路径，未取得该外部依赖体或验证这些导入/API能在所列环境执行。README示例的容量、空间 stride 和论文主表配置不直接等同；没有根据文件存在声称运行复现。

## 5. 质量收益伴随查询时重算成本

主实验在 StreamingBench 实时任务、OVO-Bench 上以1 fps处理视频，通常 $l_I=4$ 帧、$l_U=28$ 帧。附录 C 另说明最新帧增加空间分辨率，Qwen 最终解码时对累积历史以0.5 fps抽样；这两项也是主配方的一部分。RVS-Ego/Movie 为0.5 fps、总窗口256帧、构造历史时只读最近32帧，近期缓冲分别为4/8帧，不使用上述额外分辨率或抽样。不同表的“固定窗口”不可互换。

作者报告 StreamingBench 上 LLaVA-OV-7B 的 uniform/DSCache 为76.92/79.12%，Qwen2.5-VL-7B 为78.56/82.32%；OVO 总分分别为55.6/57.5%、52.2/55.4%。这些提升相对各自基线成立，并非所有子任务都改善，因果推理、计数等依赖远期的任务有取舍。（表1–3。）

H200、LLaVA-OV-7B / StreamingBench 的表7报告每查询：offline总时延2.85秒；uniform预填0.07、解码0.14、合计0.21秒；DSCache预填0.16、解码0.14、合计0.30秒。uniform和DSCache均16 GB。省去了相对offline的大窗口重算，同时比uniform多0.09秒，不能描述为同显存下各阶段都更快。缓冲越大，查询重算通常越贵；查询越频繁，这部分持续计算占比越高。

附录 E 的近似方案周期刷新一份近期缓存，以复用替代每次完整重建。8帧缓冲时，完整DSCache为0.35秒、79.08%，4秒周期近似为0.22秒、78.86%；周期改变也改变累积残留，16秒为78.48%，不是无需代价的缓存复用。该分支仅按论文核读，未追匹配实现。

DSCache 的可复用认识是：**保留多少历史、用什么历史构造新表示、查询时重新算什么**是三个选择。它不依赖未来查询来维护 $U$，但查询触发 $I$ 的构造；与把远期历史汇成不可拆回统计的 [ProtoKV](protokv.md) 在状态语义上不同。两者都需分别计算接收成本、持久状态、查询工作和质量边界。

## 来源身份

- Decouple and Cache: KV Cache Construction for Streaming Video Understanding，ICML 2026 / PMLR 306，`pang26a`，16页，`https://proceedings.mlr.press/v306/pang26a.html`。
- pangzhan27/DSCache，commit `06176b1d5e8f0590679d8ea716513004712fc0ae`，`https://github.com/pangzhan27/DSCache/tree/06176b1d5e8f0590679d8ea716513004712fc0ae`；核对范围及外部依赖边界见正文。
