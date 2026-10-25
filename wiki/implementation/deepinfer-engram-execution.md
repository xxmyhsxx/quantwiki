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
updated: 2026-10-26
---

# DeepInfer Engram：历史哈希、分片查表与 mHC 主干接入

Engram给语言主干增加一条按局部token组合检索参数的分支：将当前及相邻历史token组成n-gram，哈希到多张学习得到的embedding表，拼接检索向量，经投影和门控更新mHC多路主干，再继续Attention。它读取固定模型参数；Attention KV则由当前请求的隐藏状态逐轮生成。两者的内容、地址和生命周期不同，不能把Engram表当作另一份KV cache。

已有[Decoder主线](deepseek-v41-model-implementation.md)只描述了接入点。本页固定DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`、DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`，补读父仓库指定的 `tile-kernels==2.1.0` 源码发行包。选择NVIDIA、CP=1、含Engram的层，先讲BF16表/投影，随后说明ZOS拒绝尾部如何修正查询历史。没有取得checkpoint、安装上游或执行设备；小张量是数学例子，不满足真实CUDA核的宽度约束。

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

BF16 hook返回 `[M,(N-1)Hd]` 张量；FP8表则返回数据与scale tuple。接收数据是 `torch::from_blob` 包装的buffer视图，不是长期独立快照；跨次fetch覆盖、任意跨流和异常恢复不由本页所选同流消费顺序保证。FP8路径还要打包/分发UE8M0并整理对齐列主序scale，本页只确认接口和分支，不沿本BF16算例推定其数值。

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

## 执行分工与验证范围

| 环节 | 执行者 |
| --- | --- |
| 压缩词表和静态表长/乘数 | CPU Python/NumPy；压缩ID映射及非重叠历史准备还有C++扩展 |
| offsets、张量分配、视图、H2D | PyTorch；offsets属于初始化数值操作 |
| ZOS有效历史拼接 | 本仓库TileLang CUDA核 |
| n-gram哈希、常量权重融合、gate | TileKernels 2.1.0的TileLang CUDA核 |
| 表存储、get、flush记录、逐层wait | DeepEP C++/CUDA与GIN调用；底层NCCL/驱动内部未全核 |
| KV projection | ReplicatedLinear包装，BF16主线进入DeepGEMM |

[CPU教学脚本](../assets/deepinfer-engram-execution/small-token-example.py)核历史顺序、pad/图像边界、哈希/分片地址、拼接和投影、gate数学值与BF16参考，以及拒绝尾部不进入查询。它不导入上游/PyTorch，不执行真实通信、CUDA Graph或模型，不证明质量、性能和逐位一致性。后续可继续核Engram buffer跨次调用的复用依赖及FP8 scale全链。

## 来源身份

- DeepInfer `8b16149741a4935e1dec8cea27853f273b374c5b`，`https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b`。2026-10-26定向核Engram参数/metadata/runtime全文、模型与decoder/hc接入、userbuffer分配、CPU及ZOS token窗口准备、CUDA gather主线；未核全部并行/图像/抢占/配置组合。
- 同pin DeepEP `93eb6eb238127e96c6d7a4a625a6dad158348509`，核Python EngramBuffer、C++ write/fetch与视图/回调、CUDA get/逐层flush和wait；没有运行其测试或核NCCL内部。
- TileKernels 2.1.0官方PyPI源码发行包，`https://pypi.org/project/tile-kernels/2.1.0/`，SHA-256 `7c35ba7d181577f669beb84e7ac763549262923719e96648cea6b0d88b2968ff`；父requirements明确指定此版。版本文件未提供commit_id，未确认Git commit；以发行包字节固定本页证据。核Engram hash/gate/fused-weight的Python入口、NVIDIA TileLang实现及对应PyTorch reference，未核Ascend/backward或全部特殊值；不执行上游安装、模型或设备验证。
