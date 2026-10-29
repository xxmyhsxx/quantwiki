# 从 NCU 报告分析具体 kernel

当已有证据指向某个 kernel，或用户明确要求分析算子时，使用本文。Nsight Compute（NCU）报告用于解释该次调用内部的工作，整次推理是否变快仍要回原负载测量。指标原理、候选原因和采集示例见 [GPU 性能分析](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/gpu-kernel-performance-analysis.md)。

## 先认准测的是哪一次调用

从代码、调用日志和报告共同确认目标：输入 shape、dtype、stride/layout、实际 kernel 名称及模板实例、grid/block 配置、设备，以及它在调用链中的位置。变长输入还要保留长度分布；只保留平均长度可能掩盖工作量不均。

同名 kernel 可能有不同的执行分支和 launch 配置。先列出报告中的调用，再选择目标，不默认第一条记录就是热点。报告若不含输入信息，从采集配置补齐；无法恢复时，说明尚不能与哪组基线比较。

优先分析真实应用的调用。需要独立测试程序时，保留输入分布、布局、执行分支和必要状态，说明缓存、并发或前序工作与应用有何不同。独立程序里变快，只证明这组测试条件下的结果。

## 先读取已有报告，再决定是否补采集

保留原始报告，在装有兼容 NCU 的环境离线导出；读取报告不需要重新运行 GPU 任务。下面的路径是示例，替换成实际文件，确保输出目录存在，并为新输出选择未使用的名称：

```bash
ncu --import reports/kernel.ncu-rep --page details > analysis/kernel-details.txt
ncu --import reports/kernel.ncu-rep --page raw --csv > analysis/kernel-metrics.csv
```

从导出结果确认 kernel 名称、进程、context/stream、调用标识和可用指标。CSV 用 CSV 解析器读取，不按逗号手工切分。若用 NCU 自带的 `ncu_report` Python 接口，先确认模块与报告版本兼容，并遍历各 range/action，避免只读取第一个 launch。本能力包不提供该接口的适配脚本。

提取结果至少保留“报告位置、调用标识、完整指标名、值、单位”。比较两份报告时按实际输入与执行分支匹配；两份报告中的调用序号不必对应同一个工作。字段含义或单位变化时，先解释差别再比较。

遇到缺失值，区分未采集、设备不支持和读取失败；无法区分时记为原因未知。工具返回成功但没有匹配到目标 launch，也不能当作有效结果。先检查过滤条件和报告内容，不能把缺失值填成零。

## 按当前疑问选择指标

从报告已有的 launch、耗时和吞吐概览开始，选择下表中能区分当前解释的一行继续查。section 名称仅作定位提示，先核对本机 `ncu --list-sections` 与 `ncu --query-metrics`，不用其他架构的固定阈值判定好坏。

| 当前疑问 | 结合哪些数据读报告 | 下一项检查或对照 |
| --- | --- | --- |
| 工作量够不够、资源是否限制驻留？ | `LaunchStats`、`Occupancy` 中的 grid、block、设备 SM 数、寄存器/shared memory 限制和实际活跃情况 | 核对每个 block 做多少工作；改变 tile 或工作划分时，同时看额外工作、资源和耗时 |
| 少数 block 是否拖长尾部？ | 输入工作量分布、各 SM 活跃情况；已有时间采样时看尾部变化 | 比较长短输入的分配；条件允许时重分块，观察尾部和总耗时是否一起缩短 |
| 是带宽不够，还是依赖没有隐藏？ | `MemoryWorkloadAnalysis` 的层级流量与访问效率，配合 `SchedulerStats`、`WarpStateStats` 的发射和等待 | 核对等待的消费指令与更早的加载；减少重复访问或增加独立工作，观察流量、等待和耗时的变化 |
| 矩阵计算是否走了预期指令？ | `ComputeWorkloadAnalysis`、指令组成及适用于当前精度的 Tensor Core 指标 | 回查实际分派；同时检查解包、转换和供数成本，不只看算术单元活跃度 |
| 某段源码是否挡住执行？ | `SourceCounters`、附近的 SASS 指令，以及生产/消费 warp 的职责 | 确认样本对应的等待依赖；区分设计上允许空闲的 warp 与限制计算推进的 warp |

低 DRAM 吞吐与较多 long-scoreboard 等待，只能提示继续查访存依赖，不能单独定位到 HBM 或 L1。occupancy 低也不一定值得优先提高：如果寄存器减少后发生 spill，或更多 warp 没有可发射工作，耗时可能更差。具体解释沿 Wiki 的指标表继续核对。

源码采样中的热点位置不一定是产生问题的指令。查看附近 SASS 和依赖的生产者；内联代码要同时核对库函数与调用点。只有需要这一步时才要求行号信息。重新构建时保留正常优化并加 `-lineinfo`，不使用改变优化行为的调试构建代表生产速度。

## 数据不够时怎样补

先写清缺哪项证据，再选择少量 section 或 metric。过滤到已确认的 kernel 和代表性 launch，排除初始化与预热；不默认使用 `--set full`。怀疑尾部时，确认当前工具与设备支持的时间采样能否回答问题，再决定是否采集。

记录采集版本、命令、replay 方式及缓存/时钟条件。NCU 的重放和采集会改变执行，尤其是依赖其他 stream 或 rank 才能前进的 kernel；按 [Wiki 的 replay 说明](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/gpu-kernel-performance-analysis.md#采集方式本身会改变执行)选择受支持的方法。不能把 profiler 下的整段墙钟与正常基线比较，也不要为一次分析自行改动共享设备的时钟设置。

缺少权限、行号或采样支持时，先交付已有数据能说明的部分。例如没有行号仍可分析启动配置和流量；没有时间采样时，可提出尾部假设，但不能描述一条没有采到的 SM 活跃曲线。

## 把观察写成可验证的判断

以下为构造示例，不是实测：某变长输入 kernel 有 256 个 block，其中 240 个各循环 64 次，16 个各循环 4096 次；已有时间采样显示执行尾部只剩少量 SM 活跃。

> 当前数据支持“工作分配不均拖长尾部”。还需区分输入长度差异与最后一波 block 数量不足的影响。下一项对照保持输入与计算要求不变，调整长任务的分块方式；预期尾部缩短，同时检查新增调度或归约是否抵消收益。若独立计时变快，再回应用验证。

实际交付时，用报告中的具体指标、数值、单位和调用身份替换上述描述，并链接原始文件。若没有工作量分布，不能仅凭一条尾部曲线断言是变长输入造成。

NCU 规则中的预计加速比例可用于选择检查顺序，但先核对它依赖的指标与假设。不同规则的收益可能重叠，不能相加；kernel 的预计收益也不是整次推理的收益。改动完成后，按[测量协议](/Users/xiao/Documents/Projects/quantwiki/wiki/implementation/kernel-correctness-and-benchmarking.md)检查正确性并独立计时，再回原负载验证。

## 参考来源与适用范围

方法借鉴 MIT Han Lab 的 [ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill/tree/c7980a43cb88a8734d113b22b57ff66746cf5719)：核对真实调用、提取可追溯指标、比较报告，以及结合源码和时间采样分析。本文按问题选择所需数据，不采用其 Blackwell 指标清单、固定阈值或全量采集要求，也不包含上游脚本。

报告导出选项参考 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)，核读日期为 2026-10-29。命令需与本机工具版本核对；本文未用真实 NCU 报告或 GPU 采集验证。
