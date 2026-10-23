---
title: Atom 的混合整数 GEMM 与分页 KV 读取
type: implementation
tags:
  - kernels
  - data-format
  - kv-cache
  - serving
sources:
  - raw/repositories/2026-09-21/atom
  - raw/papers/2026-09-21/atom
updated: 2026-10-23
---

# Atom 的混合整数 GEMM 与分页 KV 读取

Atom 的整数线性层把输入分成两部分：多数通道使用 INT4，连续尾部的离群通道使用 INT8。内核分别计算整数部分和，按组恢复尺度，再合成浮点输出；注意力则从分页缓存读取压缩 K/V，边解码边计算。论文机制与测量条件见 [Atom](../methods/atom.md)。

作者快照 `7e3618b1a7a7c86e1c93cc909b1510c046d76ac6` 分别提供质量模拟、原生整数扩展和服务基准。本页先解释各自的数据流，再比较它们的网格与缓存差异；所读路径尚未把质量脚本的真实权重直接接到效率模型。核对范围为 Llama 质量入口与原生 7B 形状：输入宽度 4096、FFN 宽度 11008、头维 128、量化组长与高精度尾部（keeper）均为 128。没有导入上游、编译或运行 GPU；其他模型、格式、全部内存同步及边界形状未全面核查。

## 1. 校准选择原通道，重排仍保持浮点乘积

run_atom_ppl.sh 指定W4A4、对称group128、weight_channel_group=2、keeper128/INT8、激活裁剪0.9、权重0.85、GPTQ及KV量化。main.py先采浮点激活统计并生成/保存索引，重排模型，再加激活包装和逐block GPTQ，最后评测PPL。

outlier.py 的get_act_stats_llama将token展平，累积经缩放的输入Gram对角；其共同系数是 $2/N_{\rm seq}$，因此排序依据为校准token平方能量，不能仅凭hessian选项名解释成任务损失Hessian。get_reorder_index把大值排到最后，供连续128通道尾部使用。输出逐头排序的辅助索引虽被生成，所选Llama重排并未把全部输出索引应用到Q/K/V。

modelutils_llama.py 配对修改输入列与norm输出索引，gate/up采用相同输出置换，down采用对应输入置换；Q/K/V输出保留原顺序，避免直接破坏RoPE配对。变换的未量化恒等式见方法页；索引不是每token重新选择。

## 2. 质量脚本返回浮点值，没有打包缓存

gptq.py先处理普通列并将其量化误差反馈到剩余列，最后量化已受反馈的keeper尾部；高组不是直接从原权重无条件拷贝。Q最终写回原浮点weight，qLinearLayer.py调用F.linear。quant.py的普通权重按128输入列、2个相邻输出行共享参数；激活逐token/group恢复成浮点。尾部先隔离，普通部分量化后再接回INT8模拟值。

qLlamaLayer.py先对投影后的K模拟量化，再施加RoPE。past_key_value保存旋转后的浮点K及尚未经过该次V量化的浮点V；完整V在缓存拼接之后、AV之前模拟量化。QK、softmax及AV仍是浮点运算。这可以核对所选网格的质量，不能证明物理KV已缩为4 bit。

quant.py的激活/RTN对称INT4采用 $s=\max|x|/7$（另含裁剪与下限），码范围 $[-8,7]$；所选GPTQ普通权重则使用gptq.py的平移码0–15、zero=8、$s=(x_{\max}-x_{\min})c/15$。含正负的对称组对应 $2\max|x|c/15$，仅非负等组的边界另由find_params处理；keeper仍走quant.py的INT8模拟。模拟非对称KV采用**整数**零点 $\operatorname{round}(-\min/s)$。论文§2的对称公式为 $2\max|x|/15$；不能将这些分支或下面native编码视为逐bit相同。

## 3. native GEMM的表示、尺度和累加

原生线性层接收两组激活编码及其尺度，读取同样分成普通区和 keeper 尾部的权重，最终输出 FP16。`LinearInt4` 保存普通 UINT8 载荷（每字节两个 INT4 码）、INT8 keeper 和两套 FP16 尺度。所选效率模型用 `torch.empty` 创建权重参数，没有加载质量脚本生成的量化权重。`setup.py` 将 `punica_ops.cc`、RMSNorm/Reorder、整数 GEMM 和 FlashInfer 适配编译为扩展。

输入到输出按以下顺序衔接：

1. **归一化并按固定索引搬运激活。** RMSNorm 用 FP32 求平方和与倒平方根。C++ 的 RMSNorm/Reorder 入口选择组长 128、宽度 4096；Activate 入口选择 FFN 宽度 11008。
2. **分别编码普通区与尾部。** `Reorder.cu` 对两部分分别采用 `max/7` 和 `max/127` 的步长。Python 返回的 tuple 包含打包 INT4、尾部 INT8 及各自尺度；`scale_index` 对尺度作复制和对齐，供矩阵乘读取。所读段没有质量模拟中的 0.9 裁剪，两条路径的网格因此不能直接视为相同。
3. **按组形成整数部分和。** `DenseLayerGEMM_i4.cu` 使用组长 128；普通区调用 `m16n8k64.s32.s4.s4`，尾部调用 `m16n8k32.s32.s8.s8`，均得到 INT32 部分和。
4. **恢复每组尺度，再跨组相加。** `dequant` 读取权重与激活的 FP16 尺度，用 `__hmul2` 得到 FP16 舍入后的乘积，再转 FP32、乘整数部分和并加入 FP32 累加器。随后清空 INT32 部分和，继续下一组，最终写出 FP16。

因此，尺度乘积有一次 FP16 舍入，而跨组求和使用 FP32。论文图 8 描述 FP16 恢复/相加，所选代码的精度顺序应按上述 `dequant`、group 循环及 keeper 分支解释。

尺度复制、padding、普通/尾部buffer和输出都占空间。论文4.25 bit元素预算不等于LinearInt4全部容器的实际占用；weight_channel_group=2的模拟布局也不能无需转换就交给native尺度读取。分组恢复的数学位置见[归约维分组](quantized-matmul-scaling-execution.md#1.1%20%E5%BD%92%E7%BA%A6%E7%BB%B4%E5%88%86%E7%BB%84%E4%B8%BA%E4%BB%80%E4%B9%88%E8%A6%81%E5%9C%A8%E7%B4%AF%E5%8A%A0%E9%80%94%E4%B8%AD%E6%81%A2%E5%A4%8D%E5%B0%BA%E5%BA%A6)。

## 4. 输出INT4与KV的zero-point不是整数零点

K/V 投影调用 `dense_layer_gemm_i4_o4`，把输出写成 UINT8 载荷，并为每 128 个输出元素保存一对 FP16 参数。理解这一格式，需要连着看统计、编码和读取三步：

1. `local_max_min` 对 `abs(y)` 取极值，得到 $M=\max|y|$、$m=\min|y|$，再设 $s=(M-m)/15$、$z=-m$。
2. 编码却使用保留原符号的 $y$，计算 $\operatorname{round}((y+z)/s)$，转为 INT8 后用 `&0xf` 取低四位装入 nibble。取低位不等于把越界值饱和到合法端点。
3. 参数以 `half2` 保存 $(s,z)$；读取时按 $\widehat y=qs-z$ 解码。这里 $z$ 是实数偏移，不是 $s(q-z_{\rm int})$ 中的整数零点。

这三步显示，统计使用绝对值，编码使用原值，二者的范围可能不匹配；仅核对解码公式还不足以确认整个网格正确。（helper 及输出段 732、749–771 行。）

模拟KV先舍入整数零点，native则先用浮点s/z编码、再将参数写为FP16，两条路径有统计、网格及参数舍入差异。所读native输出量化与Reorder段没有显式零范围下限处理；模拟含1e-5下限。abs范围与原值编码不匹配，以及常量组/负值边界均未运行；保留静态差异，不能据此断言作者运行失败或声称这些接口完全等价。

量化标签__precision__s4只决定packed访问；quantization.cuh的KV解码实际取无符号nibble 0–15，再乘尺度、减实数偏移。它与GEMM的signed s4码含义不同，不能复用同一种zero-point或符号解释。

## 5. 分页writer到decode reader

KvPoolInt4数据形状为 $(C,L,2,H,P,D/2)$、uint8；参数为 $(C,L,2,H,P,2)$、FP16。C为物理页容量，2分别是K/V，P为页内token，D=128。请求通过indptr、物理页indices和last_page_offset定位有效历史，不能将逻辑序号直接当物理地址。

init/append在page.cuh将投影产生的packed K/V及half2参数复制进对应页，不在writer中施加RoPE。对每个token/头，仅载荷及这两个参数的元素预算为 $4+32/128=4.25$ bit；另有页表、空余页/尾页及其他buffer，不能据此声称总缓存恰为4.25 bit。

flashinfer_impl.cuh选择head128、Llama RoPE、theta=10000、scale=1、FP16 Q和输出。decode.cuh先读packed K/V及FP16参数，在float向量中解码；K按自身位置做float RoPE后参与QK，Q按当前seq_len−1旋转，V解码后合入浮点attention状态。这里没有先把完整KV恢复到全局FP16缓存。结果输出FP16；参数和输出的舍入仍在。该接口不自动支持别的RoPE配置或任意头维/GQA布局。

## 6. 效率基准有哪些简化

e2e/README明确效率模型不生成有意义的文本。llama.py的reorder_index使用randperm，预填充attention使用randn_like产生的K/V；所有decoder层的layer_idx为0。bench_textgen.py将KvPoolInt4设为1层，以共享缓存来减内存；decode确实经过INT4 writer/reader，但缓存不代表真实多层模型的独立状态。

bench_textgen.py以固定随机种子生成lognormal输入长度、随机输出长度与随机token。bench_textgen_all.py默认batch1–16，throughput为**输入+输出token总数/总时间**；论文服务图描述ShareGPT长度分布、batch8–256及generated tokens/s。公开默认脚本因此不能直接当作论文全部图10协议的逐项复现，也不能与真实模型质量结果合成“已测同一部署”。

本页确认所选原生指令、packed表示、尺度与分页调用链存在，并解释它们和模拟的差异；没有验证编译、同步正确性、全部形状、真实权重导出、端到端质量或性能。子模块只是原始材料的保存范围，未将未读vendor实现计为本页核查结果。

## 来源身份

| 来源 | 固定身份 | 本页范围 |
| --- | --- | --- |
| efeslab/Atom（`https://github.com/efeslab/Atom/tree/7e3618b1a7a7c86e1c93cc909b1510c046d76ac6`） | 7e3618b1a7a7c86e1c93cc909b1510c046d76ac6；保存的shallow source tree | 所选Llama校准/GPTQ/模拟；e2e原生GEMM、K/V输出量化、分页writer/reader与默认效率脚本 |
| Atom（`https://arxiv.org/abs/2310.19102v3`） | arXiv:2310.19102v3 | §2/4及图8的格式与恢复描述、服务测量协议；逐bit与代码一致性分别核对 |
