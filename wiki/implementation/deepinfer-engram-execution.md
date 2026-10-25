---
title: DeepInfer Engram：历史哈希、分片查表与 mHC 主干接入
type: implementation
tags:
  - inference
  - embeddings
  - kernels
  - distributed
sources:
  - raw/repositories/2026-10-20/deepinfer
  - raw/repositories/2026-10-26/tile-kernels-2.1.0
  - raw/articles/2026-10-26/pytorch-2.14-cuda-graph-contract
updated: 2026-10-26
---

# DeepInfer Engram：历史哈希、分片查表与 mHC 主干接入

Engram给语言主干增加一条按局部token组合检索参数的分支：将当前及相邻历史token组成n-gram，哈希到多张学习得到的embedding表，拼接检索向量，经投影和门控更新mHC多路主干，再继续Attention。它读取固定模型参数；Attention KV则由当前请求的隐藏状态逐轮生成。两者的内容、地址和生命周期不同，不能把Engram表当作另一份KV cache。

已有[Decoder主线](deepseek-v41-model-implementation.md)只描述了接入点。本页固定DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`，补读父仓库指定的 `tile-kernels==2.1.0` 源码发行包。选择NVIDIA、CP=1、含Engram的层，先讲BF16表/投影，随后说明ZOS拒绝尾部如何修正查询历史，以及正常单worker/单当前流下接收区跨fetch和主模型Graph串行重放的依赖。没有取得checkpoint、安装上游或执行设备；小张量是数学例子，不满足真实CUDA核的宽度约束。

## 1. 先把局部历史变成查询整数

这里用M表示本轮query行数，N表示最大n-gram长度，L表示Engram层数，H表示每种n-gram的表头数，d表示每个表项的向量宽度；m和D仍是mHC路数与模型隐藏宽度。`ngram_token_ids[M,N]` 的第r列是当前query向前r步的token，不是由最老排到最新。后续用其中的前2、前3、直到前N项分别构造2-gram至N-gram。

启用tokenizer压缩时，`CompressedVocabulary`逐个解码原始词表项，以Unicode正规化、去重音、小写和空白处理后的key合并ID；包含无效UTF-8替代字符的片段改用原词表拼写，避免不同字节片段被错误合并。它只改变Engram查询用的ID，不改变语言模型embedding、词表输出和采样所用的原ID。运行时维护CPU/GPU查找表及压缩后的pad ID。（`v4_modules/engram_metadata.py:CompressedVocabulary`；`engram.py:CompressedTokenizer`。）

非重叠输入由C++ `fill_engram_row`从请求的压缩token历史取值；超出当前列表的query位置从draft列表取原ID后映射。历史不足填压缩pad。向过去扫描遇到image sentinel时，该位置及更老位置全部填pad，阻止n-gram越过图像边界；当前位置为图像的行还有独立mask。（`csrc/engine/input_metadata/prepare_tensor_input_base.cpp:10–34`；`zos.cpp:prepare_token_inputs`。）

沿请求A的教学序列 `[4,1,0,3,1,4,2]`，位置6的当前anchor为2，给定这些ID的压缩映射恰为恒等，N=3，则查询行是 `[2,4,1]`。这只是给定映射，不表示关闭生产配置的压缩开关；教学pad另取0。位置0得到 `[4,0,0]`；若局部序列为 `[4,image,2]`，位置2得到 `[2,0,0]`。

## 2. 哈希先选表内行，再加各表的偏移

`EngramLayout.from_cfg`为每层、每种n-gram、每个head分配质数表长，所有层和head的质数按配置顺序保持唯一。每层的表依次拼成一个全局行空间；`tile_kernels.torch.engram.make_offsets`对本层表长做exclusive prefix sum。每层还有N个奇数乘数，由NumPy按 `seed+10007×layer_id` 产生。它们在初始化时固定，不在每轮随机更换。（`engram_metadata.py:EngramLayout/NgramHashMapping`。）

对一层的查询行t和乘数a，CUDA hash核按以下顺序工作：

$$u_n=\mathop{\mathrm{XOR}}_{r=0}^{n-1}(\mathrm{int64}(t_r)a_r),\qquad
 g_{n,h}=u_n\bmod p_{n,h}+o_{n,h},\quad n=2,\ldots,N.$$

XOR是整数逐位异或，p是对应head表长，o是该表在本层拼接空间的起点。不同head在同一种n-gram上复用u，再分别取模。哈希有碰撞，并不保证每个n-gram都有独立参数；多表拼接也不是一次Attention或检索后再top-k。结果是int32的 `[L,M,(N-1)H]`，作为DeepEP fetch的全局表行号。（TileKernels `engram_hash_cuda.py`；PyTorch reference同名路径只作对照。）

主例给定一层、H=1、两张表长257和263，偏移 `[0,257]`，乘数 `[3,5,129]`。这些数用于演示，不是从checkpoint读取的实际乘数：

```text
t = [2,4,1]，乘积 = [6,20,129]
2-gram：6 XOR 20 = 18             → 18 % 257 + 0   = 18
3-gram：18 XOR 129 = 147          → 147 % 263 + 257 = 404
```

## 3. 表按行分片，fetch提前发起，各层hook再等待

每层总行数按 `lcm(256, engram_group_size)` 补齐，再均分给Engram组内各rank。全局行g对应owner=`g//S`、本地行=`g%S`，S为每rank行数；owner属于Engram组，不能自动当作MoE EP组的rank。表的存储可配置为CPU RDMA storage或GPU storage，接收区在GPU。初始化将已加载表复制进DeepEP管理的存储，随后释放原模块对旧表的引用，不是在每轮搬整张表。（`engram_parameters.py:NgramEmbeddingParameters`；`engram.py:EngramRuntime.initialize`；`parallel_utils/userbuffer.py:allocate_engram`。）

主例两张表共520行，两rank时补至768行，S=384。行18在rank0本地18，行404在rank1本地20。给定两条表项向量为 `[1,0]` 和 `[0,1]`，当前query按表头顺序取得并拼接为 `e=[1,0,0,1]`，不会将两个向量相加；这些二维数值只用于解释拼接。

`DeepseekModel.forward`在decoder循环前一次生成所有Engram层的hash，再调用 `EngramRuntime.fetch`。DeepEP返回按层组织的wait hook；运行到对应层才调用 `embed_hook()`。这将“发起读取”和“本层消费”分开，使读取有机会与前面的层计算重叠，但没有性能测量就不能宣称具体收益。（`deepseek.py:178–188,212–220`；`engram.py:EngramRuntime.fetch`。）

原生路径中，`EngramBuffer.fetch`在当前CUDA stream发射fetch核；核按owner将请求打包，通过GIN get读取对应条目，并为各层/活动peer context发布最后一批请求的flush记录。hook在当前流发射 `engram_fetch_wait`，等待本层活动GIN context的这些记录，再返回接收区张量；它不是CPU把数据取回，也不是Python调用了普通 `torch.gather`。后续同流投影排在wait之后，才能读取已完成的表项。（DeepEP `csrc/buffers/engram.hpp:fetch`；`engram_fetch.cuh:101–207`；`engram_fetch_wait.cuh`。）

BF16 hook返回 `[M,(N-1)Hd]` 张量；FP8表则返回数据与scale tuple。接收数据是 `torch::from_blob` 包装的buffer视图，不是长期独立快照；第8节解释所选同流跨fetch顺序，任意跨流与异常恢复仍不在该保证范围。FP8路径还要打包/分发UE8M0并整理对齐列主序scale，本页只确认接口和分支，不沿本BF16算例推定其数值。

## 4. 检索向量投影成每路key和一个共享value

`Engram.forward`先执行 `fused_kv_projection(embed_hook())`，输出宽度 `(m+1)D`，再用PyTorch `unflatten`形成 `[M,m+1,D]`。前m个向量为各残差路的key，最后一个为各路共用的value。这里的key/value只服务当前Engram门控，不写Attention KV cache。（`engram.py:Engram.__init__/forward`；TileKernels `engram_gate_fwd_kernel.py`。）

BF16投影通过 `ReplicatedLinear`进入DeepGEMM；`.unflatten`组织视图，不做这个矩阵乘法。若启用FP8 embedding，配置还要求FP8 projection。相关GEMM后端条件与舍入限制由[BF16后端](deepinfer-bf16-shared-down-backends.md)承接，不能因为用了同一模块就断定每次实际走过cuBLASLt。

继续小例子，m=2、D=2；给定投影矩阵各行为：

```text
W = [[1,0,0,0], [0,0,0,0],
     [0,0,0,0], [0,0,0,-1],
     [2,0,0,0], [0,0,0,-2]]
W @ e = [1,0, 0,-1, 2,-2]
k0=[1,0]，k1=[0,-1]，v=[2,-2]
```

这些投影结果恰能由BF16表示，便于隔离下一步。实际投影的累加与转换不由本例重现。

## 5. 每路用当前主干与key算gate，再加入共享value

设第j路主干为x_j、检索key为k_j。初始化用TileKernels自定义核将两组BF16 RMS权重逐元素相乘，保存FP32的 `w_fused[j,d]`；推理gate核直接使用它，省去每token重复乘两组常量。CUDA核扩宽BF16的x/k，在FP32局部累加与warp归约中计算平方和及加权点积：

$$r_x=(D^{-1}\sum_d x_{j,d}^2+\epsilon)^{-1/2},\quad
r_k=(D^{-1}\sum_d k_{j,d}^2+\epsilon)^{-1/2},$$
$$s_j=(\sum_d x_{j,d}w^{fused}_{j,d}k_{j,d})r_xr_kD^{-1/2},$$
$$a_j=\sigma\!\left(\operatorname{copysign}\left(\sqrt{\max(|s_j|,c)},s_j\right)\right),\qquad
x'_j=\operatorname{BF16}(x_j+a_jv).$$

c是signed-sqrt的下限，不是对x、k或v的幅值裁剪；DeepInfer容器给c=`1e-6`，epsilon来自模型norm配置。每路得到一个标量gate，沿D维应用同一个value；gate不是在m路之间做softmax，所以各路gate不要求和为1。（`engram_parameters.py:EngramEmbedding`；TileKernels `engram_fused_weight_cuda.py`、`engram_gate_fwd_cuda.py`。）

给定两路主干 `x0=[1,0]、x1=[0,1]`，RMS权重全1，epsilon=c=`1e-6`。主例得到：

| 路 | 归一化加权点积s | gate约值 | 加v后、转BF16前的数学值 | BF16参考 |
| --- | ---: | ---: | --- | --- |
| 0 | 1.414211 | 0.766599 | `[2.533198,-1.533198]` | `[2.53125,-1.53125]` |
| 1 | -1.414211 | 0.233401 | `[.466802,.533198]` | `[.466796875,.53125]` |

本组gate恰互补源于对称输入，不是模型约束。表中用CPU数学函数和有限BF16转换作教学参考，没有模拟CUDA累加次序、近似rsqrt/sigmoid或编译收缩。生产核形状还要求D能分块且至少两个块，D=2不能原样启动。

源码还有一个不能用reference掩盖的细节：CUDA用 `copysign`，随包PyTorch reference用 `sign(s)`；在精确正零时，CUDA表达式保留正的sqrt(c)，reference的sign(0)则为0。c=`1e-6`时两条数学gate分别约 `.50025` 和 `.5`。这只是源码表达式差异，尚未确认设备位级结果或输出BF16是否显现差异，不能称reference与CUDA所有输入完全等价。

DeepInfer传 `save_for_backward=False、inplace=True`：核不保存反传中间量，并原地更新主干。图像mask为True时此核保持该行主干；hash核还将其索引设为-1，fetch不对负索引发有效get。跳过读取不等于接收区已清零，不能把mask语义解释成“查到全零embedding”。

## 6. 接入位置决定为什么不能沿用Mega mHC融合

普通中间层的顺序是：

```text
上一MoE输出及lazy数据
  → mHC post：恢复多路主干
  → 本层Engram hook：等待查表、投影、gate，原地修改主干
  → 本层mHC pre及RMSNorm：产生Attention的BF16/可选FP8输入
  → Attention → 后续MoE
```

`decoder_layer.py:111–118`把Engram封装为 `hc_post_intervention`；`hc.py:_hc_fused_post_pre`在post后、pre前执行它。首层没有上一post时，先expand为多路主干再执行hook。启用hook时分派显式排除 `_mega_mhc`，因为现有Mega核内部没有插入Engram的接口；不是PyTorch不能融合，也不是整层Attention/MoE都停用专用核。mHC后续过程见[多路残差](../fundamentals/operators/mhc-residual-mixing.md)。

这也解释了Engram为何需要当前隐藏状态：token历史决定查哪几个固定表项，当前层各路主干决定这些表项投影的value加入多少。仅靠token查表还没有完成这条分支。

## 7. ZOS必须先剔除上轮拒绝的尾部，再组成n-gram

这里的fresh指当前批次未通过remap匹配到上一轮GPU输出的请求，不是每个刚产生的token。CPU调度当前轮时，上轮接受数可能仍在GPU；不能把CPU暂存的所有draft都当成已提交历史。`prepare_token_ids_zos`将查询拆成CPU准备的窗口、fresh当前行，以及按remap读取的上一轮GPU输出；本仓库TileLang gather核利用最新接受数修正窗口起点。（`prepare_tensor_input_zos.py:185–274`；`csrc/engine/zos.cpp:prepare_token_inputs`。）

令上轮最多draft数为T、N为最大n-gram长度，窗口长W=`T+N-1`，上轮接受draft数为a，则 `nr=T-a`、`base=W-nr`。当前query内行j向前r步：

```text
j >= r：取当前轮第j-r个输入；匹配请求从GPU sampled/predict取原ID后映射
j <  r：取CPU窗口 win[base+j-r]
```

沿A的同一边界，给定CPU已提交历史末尾 `[3,1]`、上轮draft `[4,9]`，T=2、N=3，则 `win=[3,1,4,9]`。GPU最新接受数a=1，保留4、拒绝9；本轮GPUanchor为2，新draft为0，故当前两行是 `[2,0]`。base=4−1=3，最终n-gram行为 `[2,4,1]` 和 `[0,2,4]`，拒绝的9没有混入任何查询。

fresh请求由CPU提供当前行，采用nr=T，使base=N−1，只从已提交历史向回取；图像边界同样会截断回看。这里用T=2与当前q=2说明两者不同，不能把本轮query长度直接当作上轮draft容量。接受数如何产生、remap如何找回请求见[动态候选预算](deepinfer-dynamic-draft-budget.md)。本页未扩展到CP>1、全部可变预算/placeholder、图像和抢占组合的联合验证。

## 8. 接收区复用要同时满足到达与消费完成

### 8.1 新张量对象仍指向同一层的接收区域

DeepEP `EngramBuffer.fetch`没有为BF16 payload重新分配存储。每层起点固定为：

```text
layer_base(l) = context->buffer + l * Mmax * E * d * b
当前可见view = [M, E*d]，其中E=(N-1)H，b为每个数据元素的字节数
```

这里l是Engram层数组中的序号，实际decoder层号由runtime映射到hook。Mmax是初始化时的最大token容量；层间stride不用本轮M。CUDA设备体 `EngramLayout::get_recv_byte_offset`使用同一公式。每次 `torch::from_blob`只是重新包装同一地址；view不复制字节，也没有为这次取表创建私有slot或COW。（DeepEP `csrc/buffers/engram.hpp:fetch`；`layout/engram/workspace.cuh`。）

要区分三类存储：表参数在注册storage中长期保存，fetch只读它们；接收payload在固定GPU区中被各轮覆盖；本次 `last_gin_requests` 则用 `torch::empty`分配，保存各层/peer context的请求记录。hook按值捕获请求张量和返回view，并捕获buffer的 `this` 指针；它不是对payload内容的快照，也不是对buffer/context的共享所有权。保留hook或view，不能代替维持buffer自身寿命和设备访问顺序。

FP8另为本次返回scale建立backing，但data仍指向固定接收区；不能因为scale是另一个张量就认定整个tuple私有。本节的数值与复用主例限BF16。

### 8.2 逐层wait排空本层的取表请求，不等待投影消费者

fetch核先按层/peer context发GIN get。一个context有多个issue warp时，使用到达计数汇合，最后warp才执行 `flush_async`，把相应请求记录写到 `last_gin_requests[layer,context]`，并复位issue计数。这个复位表示提交汇合可继续，不表示embedding已被投影读完。（`engram_fetch.cuh:101–207`。）

本层hook发射 `engram_fetch_wait`，只读取本层的记录。活动context数为 `min(num_qps,ceil(M/32))`，再乘RDMA peer数；wait核对这些记录调用 `gin.wait(...,cuda::memory_order_relaxed)`。它不遍历其他层的记录，更不认识下一步GEMM的完成状态。所读代码以此作为GIN完成到投影读取的边界；NCCL内部和硬件可见性的完整实现尚未核，不能把relaxed参数解释为可省略跨流依赖。（`engram.hpp:fetch`；`engram_fetch_wait.cuh`；`comm/handle.cuh:wait/flush_async`。）

`Engram.forward`执行 `self.fused_kv_projection(embed_hook())`。Python先调用hook、取得view，再提交投影；两个调用返回都只表示host侧已推进。**投影消费完成**要求读取该view的设备工作已经结束。以整个投影GEMM完成作为安全边界足够；即使内部可能更早将输入搬走，当前接口也没有暴露那个更细的释放点。

投影输出另行分配，gate随后读取投影出的kv和主干，不再读取接收embedding。因此安全界限取决于旧投影的输入读取，不必延长到gate的最后一次主干写入；但投影输出本身也不能未经分析长期跨Graph保存为快照。（`engram.py:Engram.forward`；`layers/linear.py:apply_weight_bf16`。）

### 8.3 正常跨次fetch依靠同流顺序，接口没有自动消费者锁

所选单worker正常日程在当前流提交前向。DeepEP两个Engram launch显式传 `at::cuda::getCurrentCUDAStream()`；其锁定DeepJIT的 `enable_pdl`默认false，Engram调用没有覆盖它，所读DeepInfer配置也未修改这项DeepEP默认值。不要将DeepInfer为DeepGEMM/TileKernels开启PDL，推成Engram fetch也能提前覆盖旧输入。（`csrc/kernels/engram/engram.hpp`；DeepEP所锁DeepJIT `backend/cuda/options.hpp/kernel.hpp`；`worker/runtime_config.py:configure_worker_kernels`。）

在GIN完成语义成立、没有额外并发流/调用者的条件下，可按下面的设备依赖理解：

```text
本轮fetch提交各层get
  → 本层0 wait：数据可读 → 投影0消费完成
  → 本层1 wait：数据可读 → 投影1消费完成
  → 其余前向及本轮后续工作
  → 下一轮fetch：允许向同一接收区写新payload
```

前一层计算时，后一层的网络读取仍可在途；逐层wait并不要求一开始等待所有层到达。但下一次fetch会访问所有Engram层区域，不能仅凭第一层wait/投影结束就整体重用。正常模型循环消费所有配置的Engram hook；若调用者跳过某层，即使不再需要其数值，也须处理旧get仍可能写入的问题。

Python可以提前把下一步提交到队列，无需每轮CPU同步；同流的后继设备工作会排在旧读取后。ZOS让当前GPU前向与上一轮CPU后处理重叠，不等于两轮主模型前向可以任意并发。（`worker.py:execute_model_step`；`model_runner.py:execute_main_model`。）

接口中没有消费者完成event、跨流互斥、引用计数租约或“hook只能调用一次”的标记。跨流改造至少要保持“本轮到达→本轮读取”和“旧读取完成→新覆盖”两类依赖；若额外用event解决后者，应记录在旧投影读取之后，再让新fetch流等待。记录在旧wait之后只证明旧数据可读，保护不了尚未完成的读取；仅保留引用或用allocator的生命周期记录也不能阻止固定buffer被主动改写。这是依据读写关系提出的改造条件，不是当前源码已有额外event。

### 8.4 同一个A在下一轮看到新payload，旧view也随之变化

续接位置6的A：当前token2对应 `[2,4,1]`，表行 `[18,404]`，接收 `e6=[1,0,0,1]`。沿第4节的投影矩阵，投影结果为 `[1,0,0,-1,2,-2]`。假设本轮采到0，下一轮位置7的查询为 `[0,2,4]`；同一组教学乘数/表长给出行 `[10,257]`，人工指定其两条表项为 `[2,0]`、`[0,3]`，故 `e7=[2,0,0,3]`，新投影为 `[2,0,0,-3,4,-6]`。

给定两层、Mmax=4、E=2、d=2、BF16每元素2B，层stride是32B，起点分别为0和32B。本轮M=1时各层只展示第一个8B；即使换成M=2的图桶，层1仍从32B开始，不会移到16B。小载荷仅演示地址，不满足真实RDMA/计算核的所有对齐约束。

| 时刻 | 保留的旧接收view | 已算完的旧投影 |
| --- | --- | --- |
| 位置6的数据到达并wait后 | 读到e6，尚不能据此判断投影完成 | 可能尚未生成 |
| 旧投影完成、新覆盖前 | 仍读到e6 | 已有独立的本层kv结果 |
| 下一轮安全覆盖同一地址后 | 现在读到e7 | E被改写不会反向改变已经算出的kv；不据此保证旧kv自身跨Graph长期保留 |

反例是旧wait已完成，却在另一流让新payload先覆盖，旧投影之后才读：位置6便得到本应属于位置7的 `[2,0,0,-3,4,-6]`。这时hook和张量对象都可以仍活着，错误仍会发生。若确实需要保留e6内容，应在安全顺序中显式复制，并保护复制读源完成；普通view不具备这种效果。

### 8.5 Graph重放复用设备节点和地址，不再运行Python hook

主模型图捕获 `_run_model`，其中实际经过 `DeepseekModel.forward` 的Engram hash/fetch、逐层wait、投影和gate。捕获时Python创建的hook会被调用以发射wait节点；重放时执行已捕获节点，不重新调用 `EngramRuntime.fetch`、创建字典、调用Python闭包或重新执行 `torch::from_blob`。每次运行的fetch设备节点仍读取本轮hash、发get并重写请求记录，wait节点读取这次运行产生的记录，不把上次请求的完成当成这次已完成。（`cuda_graph_runner.py:_run_model/capture/replay`；`deepseek.py:178–220`。）

一次重放的关键顺序为：

```text
图外：更新固定ngram_token_ids等输入
图内：hash → fetch → wait0 → projection0 → … → wait1 → projection1 → …
图外：后续采样/调度；下一轮更新固定输入并提交下一张主图
```

同一桶重放改变输入内容；不同桶的M和工作节点可不同，但都访问同一个模型持有的Engram接收buffer。旧图结束读取后再执行新图，或从eager前向切回图执行，仍需满足前面的读写依赖。较大桶的占位行也可能参与查表/投影，不能只按真实请求数保护其中一部分。新图不会因为本轮有效行少，就自动清除接收区剩余旧字节。

捕获阶段各桶使用同一capture stream/pool，runner用 `wait_stream`串接warmup与后续工作；运行阶段调用 `graph.replay()`，没有将“capture stream”用作自动保护所有调用者的专用锁。replay返回也不表示GPU执行完毕。PyTorch 2.14公开文档确认重放使用固定地址、跳过CPU工作，允许在其他流重放，并对共享pool的并发和输出覆盖作限制。这里用该版本文档说明API契约，未确认目标安装版本或其具体实现；独立bucket图即使可按序选用，也不能由此推定可并发。

Graph内部 `torch::empty`产生的请求记录/投影等分配受Graph内存池生命周期约束；`from_blob`包住的外部Engram接收存储不因此归Graph所有。模型/EngramBuffer/context须在所有引用它们的重放期间有效。Graph持有地址、Python持有view和payload不可被提前覆盖，是三个不同条件；任意跨流、buffer销毁或错误恢复仍须另核。通用图入口见[CUDA Graph执行](deepinfer-cuda-graph-execution.md)。

## 执行分工与验证范围

| 环节 | 执行者 |
| --- | --- |
| 压缩词表和静态表长/乘数 | CPU Python/NumPy；压缩ID映射及非重叠历史准备还有C++扩展 |
| offsets、张量分配、视图、H2D | PyTorch；offsets属于初始化数值操作 |
| ZOS有效历史拼接 | 本仓库TileLang CUDA核 |
| n-gram哈希、常量权重融合、gate | TileKernels 2.1.0的TileLang CUDA核 |
| 表存储、get、flush记录、逐层wait | DeepEP C++/CUDA与GIN调用；底层NCCL/驱动内部未全核 |
| KV projection | ReplicatedLinear包装，BF16主线进入DeepGEMM；Python返回不表示设备读完 |
| capture/replay、固定输入更新、视图与分配 | Python/PyTorch及其Graph运行时；图内重放Engram设备节点 |

[CPU教学脚本](../assets/deepinfer-engram-execution/small-token-example.py)核历史顺序、pad/图像边界、哈希/分片地址、拼接和投影、gate数学值与BF16参考，以及拒绝尾部不进入查询。它不导入上游/PyTorch，不执行真实通信、CUDA Graph或模型，不证明质量、性能和逐位一致性。[接收区依赖脚本](../assets/deepinfer-engram-execution/buffer-reuse-example.py)另核BF16字节view/副本、两层固定stride、到达/读取/覆盖关系、跨流缺边反例和固定输入的CPU类比；它不是CUDA/NCCL或Graph模拟器。所选同流跨次fetch与图衔接已补，FP8 scale全链、任意跨流/销毁与恢复仍未全核。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。2026-10-26定向核Engram参数/metadata/runtime全文、模型与decoder/hc接入、userbuffer分配、CPU及ZOS token窗口准备、CUDA gather主线；未核全部并行/图像/抢占/配置组合。
- 同pin DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`，核Python EngramBuffer、C++ write/fetch与视图/回调、CUDA get/逐层flush和wait；没有运行其测试或核NCCL内部。
- TileKernels 2.1.0官方PyPI源码发行包，`https://pypi.org/project/tile-kernels/2.1.0/`，SHA-256 `7c35ba7d181577f669beb84e7ac763549262923719e96648cea6b0d88b2968ff`；父requirements明确指定此版。版本文件未提供commit_id，未确认Git commit；以发行包字节固定本页证据。核Engram hash/gate/fused-weight的Python入口、NVIDIA TileLang实现及对应PyTorch reference，未核Ascend/backward或全部特殊值；不执行上游安装、模型或设备验证。

- 2026-10-26接收区续读：补核DeepEP原生fetch/wait启动、固定布局、GIN wrapper、请求记录闭包与issue计数复位；DeepEP所锁DeepJIT `cba802df081985141eeee36803685775c183a047` 的CUDA launch默认值/覆盖/stream；DeepInfer线性投影、worker及主图输入更新/捕获/重放顺序。未核匹配NCCL内部或设备执行。
- PyTorch 2.14官方文档，`https://docs.pytorch.org/docs/2.14/notes/cuda.html`、`https://docs.pytorch.org/docs/2.14/generated/torch.cuda.CUDAGraph.html`，2026-10-26保存两份完整HTML，定向核Graph约束、固定地址、pool共享与异步launch说明。2.13页面未成功取得；不据本契约说明推定目标安装版本或全部跨版本实现一致。
