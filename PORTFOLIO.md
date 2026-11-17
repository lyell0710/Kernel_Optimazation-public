# CUDA Kernel 优化 Portfolio

*README 的深读层：方法论、逐算子拆解、跨算子规律*

我要回答的问题是：手写 CUDA 算子什么时候能赢过通用库、靠什么赢、输又输在哪一层。我把十个算子（reduce、softmax、gemv、int8 quantize、Tensor Core GEMM、FA2 forward，LLM 前向的三个融合逐元素算子 fused_add_rmsnorm、RoPE、silu_and_mul，以及完整的 W8A8 linear 链路）逐个拆开，先讲方法论，再给落地案例，最后收在跨算子规律上。

我怎么证明：每个算子都有一份逐级对照的测量，每一级只改一处，改动能测、能归因、能复现；文中每个现行数字都附实验记录指针，能一路指回原始数据文件。

边界在哪：领先幅度都带适用区间（例如 L2 常驻与 HBM 区间给的是相反结论），跨 harness 的对比标为推断级；只报单向结论的地方，会在同一段写明它的失效条件。门面与性能结果表见 [README.md](README.md)。

## 目录

- [方法论](#方法论)
  - [profile 优先于直觉](#profile-优先于直觉)
  - [控制变量归因](#控制变量归因)
  - [先判定 memory-bound 还是 compute-bound](#先判定-memory-bound-还是-compute-bound)
  - [优化是全链路问题](#优化是全链路问题)
- [项目拆解](#项目拆解)
  - [reduce:两个区间,两个结论](#reduce两个区间两个结论)
  - [softmax:与 cuDNN 的形状敏感性,加控制变量法归因](#softmax与-cudnn-的形状敏感性加控制变量法归因)
  - [gemv:极简结构反超,与一次真实工程踩坑](#gemv极简结构反超与一次真实工程踩坑)
  - [int8 quantize:kernel 融合对比 PyTorch eager](#int8-quantizekernel-融合对比-pytorch-eager)
  - [Tensor Core GEMM:wmma 版本梯](#tensor-core-gemmwmma-版本梯)
  - [FA2 forward:wmma 架构税的定量测量](#fa2-forwardwmma-架构税的定量测量)
  - [fused_add_rmsnorm:字节账要在哪一层记](#fused_add_rmsnorm字节账要在哪一层记)
  - [RoPE:同一个改动,两个区间两个方向](#rope同一个改动两个区间两个方向)
  - [silu_and_mul:融合一级与字节账预测精确吻合](#silu_and_mul融合一级与字节账预测精确吻合)
  - [W8A8:量化不是一个算子,是一条链路](#w8a8量化不是一个算子是一条链路)
- [跨项目规律](#跨项目规律)
  - [memory-bound 阶段,shared memory 微优化收益趋近于 0](#memory-bound-阶段shared-memory-微优化收益趋近于-0)
  - [特化 scope 内,hardware-optimal 胜过 algorithm-optimal](#特化-scope-内hardware-optimal-胜过-algorithm-optimal)
  - [NCU 指标必须与时延趋势联读](#ncu-指标必须与时延趋势联读)
  - [前置优化需要后置环节激活才能兑现](#前置优化需要后置环节激活才能兑现)
- [算子带宽画像](#算子带宽画像)

## 方法论

四条原则贯穿全部算子，下面按重要性排序。

### profile 优先于直觉

任何 GPU 优化的第一步都是 `ncu`，不是猜。每个算子都留了一次 profiler 推翻预判的记录：

- reduce：旧一代（Laptop）的记录曾主张「v6/v7 grid-stride 慢 6x」，这条叙事按 EXP-K01《四 kernel 4090 重基准》§5 降为「旧数据不可确证，不作主张」；4090 上的现行结论见下文两区间表（EXP-K04《标准库基准补齐与两区间重测》）。同一个算子的测量口径也被推翻过一次：经典配置 1600 万元素（67.1 MB），在 L2 有 72 MB 的 4090 上量到的是 L2 带宽，不是 HBM 带宽——等效带宽超过理论峰值就是判据。原始过程稿未随本仓公开。
- softmax：原先「v4 比 cuBLAS 快 26%，NCU 显示 cuBLAS L2 命中率 2.4 倍」整段撤销——对照物经源码核查是自写 kernel（EXP-K01 §5），归因对象并不是 cuBLAS。
- gemv：v4 拿 shared memory 缓存 vec，反而慢一倍；NCU 显示 BankSt 升到 13820（v3 为 0）——vec 被从 L1 多搬了一次。
- quantize：v4 的 char4 store 把 L2 命中率从 32% 压到 2%，时延反而更快——原因是消除了 read-modify-write 的补偿读。

profile 值钱的地方不是确认已知，而是打掉自以为已知的判断。

### 控制变量归因

只做 v0 到 v_n 的一路加速，说不清归因：它只能证明每一步有用，答不出每一步贡献多少。为此我给 softmax 构造了三个反例版本：

- v4.2（保留向量化、去掉 warp shuffle）：性能完全退回 v0——可见 v3 到 v4 的 30% 加速主要来自 warp shuffle，不是向量化。
- v4.3（main+tail 显式分离）：cols=1500 上不比 v4 快——可见 v4 真正的退化点是负载不均，不是 tail handling。
- v4.4（保留 float4 主循环、归约阶段故意制造 bank conflict）：比自写 warp 参照慢 8%——可见后置环节一退化，前面所有优化都被拖垮。

没有反例就没有归因。主动构造对比，是把实验方法落进工程的做法。

### 跨代校准：把结论的适用边界量出来

单人项目最容易出的错，是把在一个硬件上成立的经验当成通用规律。
所以换一代卡之后我没有重做那十个算子，而是**只改一个 CMake 变量**——
`set(CMAKE_CUDA_ARCHITECTURES 89)` 改成 `90`，代码一行不动，重编、重跑。

这个做法只有一个变量的好处，正好是它值钱的地方：**差异无处可归，只能归到指令世代与硬件区间。**
换卡之后我有三件事是确定的：源码逐字相同、编译命令只差一个数字、测量协议同一套。
那么「v6 从 cuBLAS 的 91.6% 掉到 35.9%」这个变化，就不可能是代码或测量的锅。

它同时量出了一条我自己没想到的边界。同一个 `v4→v5` 改动（微内核从 `wmma` 换成
`mma.sync` + `ldmatrix`），在 4090 上只涨 1.5%（在噪声内，EXP-K10 判过「持平」），
在 H100 上涨 160.7%。**也就是说 EXP-K10 那条「swizzle 不是解法」的结论，只管 Ada。**
要发现这件事，除了换卡没有别的办法——它在单代硬件上永远看不出来。

但这个方法有它答不了的问题，我把它写在记录里：**它只测出一个函数在两点上的取值，
测不出中间的机制。** 为什么 Hopper 上 smem padding 突然值钱了？反汇编能告诉我
「两版编出来的指令逐条相同、差别在地址形态」，但这只是「与 smem padding 一致」，
不是「因为 bank conflict」——后者要有计数器，而这台机器上 `ncu` 用不了。
所以本轮 H100 侧的机制解释里，只有一条是实测（cuBLAS 换了哪个 kernel，nsys 抓到的），
其余都标了推断级。

方法也有反例价值：同一套受控对照**证伪了一个事先的假设**——
原以为 `-arch=sm_89` 的 cubin 在 H100 上靠驱动 JIT 会慢，测下来两组没有可测差异。
原因是 fused-norm 是带宽受限的，贴上带宽墙之后指令层面怎么编都一样。
边界因此变成：**换 arch 只对 compute-bound 算子有意义。** 同批数据里 GEMM v5 涨 160.7% 就是反证。

这个方法还有一个起初没预料到的产出：**它测出的不只是「缺什么」，也包括「不缺什么」。**

在 H100 上补了一个用上 `wgmma` 的 GEMM（v7），结果**比 v6 慢 4.1 倍**。
合理——它只换了指令，tile 从 128×128 缩到 64×64、没有 TMA、没有 warp specialization。
但把它和 CUTLASS 官方 example 并列，再补一个控制臂，数字给出一条更硬的判断：

```
v6          sm_90   mma.sync              128x128  AI=64   284.5   (cuBLAS 35.9%)
v6_tile64   sm_90   mma.sync              64x64    AI=32   154.4   ← 控制臂：同几何、换指令
v7          sm_90a  wgmma                 64x64    AI=32    68.9   ← 本仓 wgmma 版
CUTLASS     sm_90a  wgmma + TMA + WS                ——     423.6   (cuBLAS 53.4%)
```

**同 tile、同 AI 下，`mma.sync` 是 `wgmma` 的 2.24 倍**——所以 v7 的降速不是 tile 小造成的，
是 v7 的 wgmma 用法有问题。把这个控制臂插进去之后，那 6.1 倍差额就拆成了性质不同的两段：
**v7 → v6_tile64 的 2.24 倍是 v7 自身的问题，v6_tile64 → CUTLASS 的 2.74 倍是 TMA / warp
specialization 的机制差。** 前者可改，后者要重写搬运与调度。

**这条负结果的价值就在这里：它把「手写只有 cuBLAS 的 35.9%」从一句抱怨变成一个有归因的结论**
——缺的不只是 wgmma。而且控制臂只花了 5 分钟（给 v6 的模板换个 `CtaTile<64,64,32,2>`），
却否掉了「算术强度不够」这个听起来很合理的归因。

这条阶梯还有下半段，它给「指令世代是台阶」划出了作用域。姊妹仓 triton-kernels 的 FP8 per-block GEMM（Triton 实现）
**已经在用 `wgmma`**（cubin 是 `sm_90a`、含 4 条 `QGMMA`），却只有 DeepGEMM 的 1/8.7。
所以那条规律描述的是「有没有用上新一代指令」的价值；**双方都用上之后，剩下的是纯实现竞争。**
**一条规律的作用域，和规律本身一样值得写下来。**

复现步骤与本轮踩坑记录未随本仓公开；
数字与自审见 EXP-K13。

### 先判定 memory-bound 还是 compute-bound

十个算子给出同一条经验：compute-bound 阶段，访存层面的小优化收益接近 0；memory-bound 阶段，指令层面的小优化收益接近 0。判定靠 NCU 三个指标交叉验证：

- SM% 高、DRAM% 低：compute-bound；
- SM% 低、DRAM% 高、StallLSB% 高：memory-bound。

每个算子上都能看到瓶颈类型迁移的拐点：reduce 在 v3 到 v4（DRAM% 71 至 96），softmax 在 v3 到 v4（DRAM% 66 至 76），gemv 在 v0 一步到位（DRAM% 直接 95%），quantize 在 v0 到 v1（DRAM% 61 至 84）。先判定瓶颈类型，再挑对应的优化手段；方向错了，施加多少优化都没有回报。

### 优化是全链路问题

kernel 的整体性能由最慢的那条链路决定；前段再快，被一个 `__syncthreads` 卡住，整体就回落——这就是 Amdahl 定律在 GPU 上的样子。最直接的证据是 softmax v4.4：main 循环保留 float4（带宽利用率 100%），归约阶段一退化（bank conflict 加全程同步），整体反而比自写 warp 参照慢。gemv v4 同源：加 shared memory 把 vec 从 L1 多搬一次，整体慢一倍。所以优化要覆盖全链路，任何被忽略的环节都可能变成新瓶颈。

## 项目拆解

### reduce:两个区间,两个结论

我要测的算子：float 数组求和（Σx）。对照物是官方 **CUB `DeviceReduce::Sum`**——随 toolkit 分发的同算子官方实现。此前用的 `cublasSasum` 算的是 Σ|x|，不是同一个算子，这个对照口径已废弃。

结果如下（RTX 4090，3 轮 mean±std；两侧同口径计时——显存分配与设备属性查询都放在计时区外；EXP-K04，原始数据 `records/data/exp_k04_reduce_hbmbound_calfix_3rounds.csv` 与 `records/data/exp_k04_cuda_reduce_calfix_3rounds.csv`）：

| 区间 | 版本 | 时延（ms，mean±std） | 等效带宽 | 占 HBM 理论峰值（1008.1 GB/s） |
|---|---|---|---|---|
| HBM-bound(1.07 GB) | CUB | 1.12789±0.00041 | 952.0 GB/s | 94.4% |
| | v7（自写最终版） | 1.12659±0.00033 | 953.1 GB/s | **94.5%** |
| | cuBLAS Sasum（异算子，仅作参照） | 1.14611±0.00025 | 936.9 GB/s | 92.9% |
| | v6 / v4 / v0 | 1.126 / 1.460 / 1.754 | 953.3 / 735.5 / 612.1 GB/s | 94.6 / 73.0 / 60.7% |
| L2 常驻（67.1 MB） | CUB | 0.019808±0.000136 |（超理论峰值） | 不适用 |
| | v7 | 0.022535±0.000065 |（超理论峰值） | 不适用 |
| | cuBLAS Sasum | 0.037186±0.000310 |（超理论峰值） | 不适用 |

同一份代码落在两个区间，得到两个方向相反的结论：

- **真正 DRAM-bound 时，手写和官方库贴的是同一堵物理墙。** 1.07 GB 数组远大于 4090 的 72 MB L2，v7 与 CUB 分别跑到理论峰值的 94.5% 与 94.4%，**在测量分辨率内贴平**（v7 侧反快 0.1%，与轮间 std 同量级，判不出方向）。代码优劣的空间被同一条 DRAM 带宽线压到测量噪声量级——这类算子的目标是逼近峰值，不是压过对手。
- **数据装进 L2 后，厂商库的调参优势才显出来：CUB 快 12.1%。** 67.1 MB 小于 L2 容量，瓶颈从 DRAM 带宽回到延迟隐藏、展开度、tile 尺寸与两阶段规约策略；CUB 按架构分派的 tuning 就是为这种局面准备的。自写 kernel 想追平，要补的是分尺寸调参，不是再省一次访存。

L2 常驻区间里，三个版本的等效带宽都是理论峰值的 1.8 至 3.4 倍，这本身就说明数据没有落到 DRAM；这个区间只报时延，不报带宽占比，报了就是错。带宽类结论必须先过一道「等效带宽对理论峰值」的合理性检查，否则就会把 L2 带宽当成 HBM 带宽汇报——本文早期跨机比较里出现的版本排序变化，更可能的解释就是两台机器不在同一区间。

旧一代数据怎么处理：本节旧稿拿 4070 Laptop 的数字立论（baseline 348 ms、「v6/v7 grid-stride 慢 6x 教学反例」及其 NCU 归因与 CUB/Thrust 行业延伸）。复查时发现 Laptop 端 v7 在两份数据文件里自相矛盾（1.665 ms 对 0.273 ms），「v6/v7 回退、4090 反转」这条叙事不可确证，不作主张（EXP-K01 §5）；旧稿全文未随本仓公开，其中的数字不对外引用。唯一例外是端到端口径「347.6 ms 至 0.291 ms，约 1193x」，那是 4070 Laptop 的测量，引用时必须带 Laptop 定语。Laptop 时代的 NCU 机理参照（Sec/Ld=4 证明 coalescing 未坏等）保留在归档稿与 profiler 原件中。

一句话收口：4090 上 v7（grid-stride two-pass）在 HBM-bound 区间达到 HBM 理论带宽的 94.5%，与官方 CUB 在测量分辨率内贴平；L2 常驻区间则是 CUB 快 12.1%（两项均 3 轮同口径计时，`records/data/exp_k04_reduce_hbmbound_calfix_3rounds.csv` 与 `records/data/exp_k04_cuda_reduce_calfix_3rounds.csv`）。所有标了库名的对照都经过调用点验真。


### softmax:与 cuDNN 的形状敏感性,加控制变量法归因

我要测的算子：1024x1024 fp32 矩阵逐行做 softmax。

对照物更正：本节旧稿头条「v4 比 cuBLAS 快 26%」以及全部 vs-cuBLAS 归因（L2 命中率 2.4 倍、online softmax 推断、行业延伸）一并**作废**——对照物 `softmax_cublas.cu` 经源码核查是自写 warp 原语 kernel，并不是 cuBLAS（cuBLAS 没有 softmax API；EXP-K01 §5）。作废段落未随本仓公开，其中的数字不对外引用；该文件在仓内已改名 `handwritten_ref`。

标准库对照：softmax 不在 BLAS 规范内，同算子的官方实现归 cuDNN。补齐后的对照是 `cudnnSoftmaxForward`（`MODE_INSTANCE` + `SOFTMAX_ACCURATE`，与本仓 v0 到 v4 同为「减最大值」的数值稳定口径），RTX 4090，3 轮 mean±std（EXP-K04，原始数据 `records/data/exp_k04_softmax_3rounds.csv`）：

| 形状 | 工作集 | v4（自写最优） | cuDNN | 判定 |
|---|---|---|---|---|
| 1024x1024（对齐） | 8.4 MB（常驻 L2） | **0.007768±0.000103 ms** | 0.008291±0.000023 ms | v4 快 **6.7%** |
| 1024x1500（非对齐） | 12.3 MB（常驻 L2） | 0.009832±0.000045 ms | **0.008947±0.000095 ms** | cuDNN 快 **9.9%** |
| 8192x4096（对齐，HBM-bound） | 268.4 MB | 0.294204±0.000211 ms | 0.294344±0.002551 ms | **持平（0.0%）** |

**上表有两个彼此独立的限定，别混为一谈。**

- **形状敏感性**（第 1、2 行对比）：对齐与否，决定 float4 特化能不能生效。
- **区间敏感性**（第 1、3 行对比）：前两行的工作集都常驻 4090 的 72 MB L2，等效带宽 1080 / 1035 GB/s **双双超过 1008 GB/s 的 DRAM 物理峰值**——这就是落在 L2 的信号。放大到 268 MB 后，两者同时贴到 912 GB/s（峰值 90.5%），**领先完全消失**。手写实现的指令效率优势（warp 原语、免 shared memory 往返、向量化访存）只在数据供给不成瓶颈时才兑现成时间；一旦真的撞上带宽墙，双方没有差别。

手写的优势只在形状对齐时成立；换成非对齐的 1500 列，cuDNN 反过来快 9.9%。厂商库的价值有很大一部分就是「所有形状都不塌」，而单一 shape 特化的收益必须连着它的适用边界一起报。这也从外部印证了下面 v4.3 反例的结论：v4 真正的退化点是非对齐形状上的负载不均。

仍然成立的是控制变量法归因——版本间比较不依赖外部对照物（时延是 Laptop 旧代口径，4090 端 3 轮复测排序一致，见 EXP-K01）：

| 版本 | 时延（ms，Laptop） | 说明 |
|---|---|---|
| v0 | 0.0262 | 起点 |
| v4(float4 + warp shuffle) | **0.0164** | 自写最优 |
| v4.2（去 warp shuffle） | 0.0262 | 反例 1：退回 v0，warp shuffle 是向量化收益的前提 |
| v4.3（main+tail 分离，cols=1500） | 0.0227 | 反例 2：v4 的真正退化点是负载不均 |
| v4.4（故意制造 bank conflict） | 0.0236 | 反例 3：后置退化拖垮前置优化（Amdahl） |
| handwritten_ref（原误标 cublas） | 0.0220 | 自写 warp 参照，非 cuBLAS |

关键贡献在于 v4.2 / v4.3 / v4.4 三个反例把归因做细了——没有反例就没有归因；这条方法论不依赖外部对照物，依然成立。

NCU 细节为 Laptop 时代采集（行名已更正；原 softmax NCU SUMMARY 已归档，未随本仓公开）。现行批次的原始数据见 `softmax/project-proof/profiling/ncu/` 下的 CSV。

### gemv:极简结构反超,与一次真实工程踩坑

我要测的算子：mat(4096x2048 fp32) × vec(2048 fp32) = y(4096 fp32)。

结果（4070 Laptop 口径；4090 端 3 轮口径为 v3 比 `cublasSgemv` 快 34.1%，EXP-K04，原始数据 `records/data/exp_k04_gemv_3rounds.csv`；前一轮同协议是 37.8%，差额来自 cuBLAS 侧的轮间波动。**这个幅度的适用区间是「工作集常驻 L2」**——4096×2048 fp32 = 33.6 MB 放得进 72 MB L2；一旦强制从显存冷读，两者一起撞上带宽墙，差距收敛到 1.4%，见 EXP-K09 §5.8）：

| 版本 | 时延 | 说明 |
|---|---|---|
| baseline | 0.618 ms | 单线程参照 |
| v0-v2(block-per-row) | 0.05-0.055 ms | 访问模式迭代 |
| v3(warp-per-row + warp shuffle) | **0.0325 ms** | 自写最优，比 cuBLAS 快 19% |
| v4(block + shared cache vec) | 0.0628 ms | 工程踩坑：慢一倍，比 cuBLAS 慢 56% |
| cuBLAS(`cublasSgemv`) | 0.0402 ms | 通用库基准 |

v4 是真实的工程踩坑，不是构造的反例——用 shared memory 缓存 vec 听起来合理，结果 BankSt 升到 13820，比 v3 多出一万余次 conflict。

NCU 关键数据：

| 指标 | v3 | cuBLAS | 解读 |
|---|---|---|---|
| L2Hit% | 2.7% | **21.0%** | cuBLAS 高 8 倍（column-major tiling） |
| DRAM% | **95.2%** | 94.7% | v3 略高 |
| StallLSB% | **94.8%** | 80.8% | v3 的 SM 全部时间在等 HBM |
| BankLd / BankSt | 0 / 0 | 0 / 0 | v3 完全不用 shared memory |

机制：v3 和 softmax v4 是同一个故事的第二次出现——hardware-optimal beats algorithm-optimal。cuBLAS 用 column-major tiling 拿到更好的 L2 复用（命中率 21% 对 2.7%），但被通用性的索引 / 转置开销拖累；v3 用 row-major 加 warp shuffle 的极简结构，把 HBM 调度器压到 95%。

v4 的教训：vec 本来就在 L1 cache 里（vec 8KB 远小于 L1 的几十 KB），再用 shared memory 缓存，等于多做一次「L1 到寄存器、到 shared memory、再回寄存器」的搬运。这类坑不是设计出来的，是对硬件状态判断错了；代价是数小时调试加一个慢一倍的 kernel，解药只有 profiler。

延伸一步：v3 在 mat 不超过 L2 的尺寸上稳定领先（此处 mat 32 MB，在 4090 的 72 MB L2 之内）；mat 远大于 L2 时，cuBLAS 的 L2 优势会消失，这份领先可能变成持平甚至反转——reduce 的两区间结果就是同一件事的直接演示。这也是 LLM 推理框架（TensorRT-LLM、vLLM）为每个 shape 维护 specialized kernel 的原因——本质上是在做比 cuBLAS 更激进、但 scope 更窄的库。

### int8 quantize:kernel 融合对比 PyTorch eager

我要测的算子：fp32 到 int8 的 per-channel symmetric quantize（1024 channels × 1024 hw，4MB 到 1MB）。

结果（4070 Laptop 口径；4090 端 v4 = 5.57±0.03 µs，3 轮，`records/data/exp_k01_int8_quantize_3rounds.csv`）：

| 版本 | 时延 | 说明 |
|---|---|---|
| baseline（GPU 单线程） | 121.35 ms | 参照系 |
| v0(grid-stride) | 0.0148 ms | 已比 PyTorch eager 快 3x |
| v3(block-per-channel + float4 read) | 0.00749 ms | scale 缓存进寄存器 |
| v4(+ char4 vectorized store) | **0.00663 ms** | 自写最优，比 PyTorch eager 快 6.6x |
| PyTorch eager(CUDA) | 0.0437 ms | 工业基准（`(x/s).round().clamp().to(int8)`） |
| PyTorch quantize_per_channel(CPU only) | 2.997 ms | PyTorch 官方 PTQ API |

NCU 关键数据：

| 指标 | v3 | v4 | 含义 |
|---|---|---|---|
| DRAM% | 84% | 85% | 接近算子上限（dtype 不对称使 85% 成为天花板） |
| L2Hit% | 32% | **2.15%** | 命中率暴跌，时延反而更快 |
| StallLSB% | 79% | 82% | SM 越来越纯粹地等 HBM |
| 时延 | 0.0075 ms | **0.0066 ms** | 快 12% |

第一个反直觉现象：L2 命中率暴跌，反而更快。v3 每次 store 1 字节会触发 read-modify-write（硬件读 4 字节 word、改 1 字节、写回），补偿读被记进 L2 hit；v4 用 char4 做 4 字节整体覆盖，不需要补偿读，命中计数下降的同时实际访存量也减少。同一个 L2 命中率暴跌，换一个场景可能是性能劣化，在这里却是优化——profiler 只给现象，原因要靠推理补上。

第二个反直觉现象：C++ v4 比 PyTorch eager 快 6.6x。原因不是算法更聪明，而是 PyTorch eager 把 `(x/s).round().clamp().to(int8)` 拆成 4 个独立 kernel，每个都要向 HBM materialize 4MB 中间 tensor，总 HBM 流量 32MB；手写版单 kernel 全程融合在 SRAM 内，流量只有 5MB——6.4x 的流量差，对应 6.6x 的时延差。

延伸一步：这是 Flash Attention 核心思想的最小复现——经典 attention 是 softmax(Q@K^T) @ V 三个独立 kernel，每个都 materialize 一份 N x N 中间矩阵；Flash Attention 把它们融合进一个 kernel，N x N 只存在于 SRAM。让中间 tensor 不再往返 HBM，是现代 GPU kernel 优化里最重要的单一原则。

### Tensor Core GEMM:wmma 版本梯

我要测的算子：fp16 GEMM 4096³（fp32 累加），对照是真 `cublasGemmEx`（调用点验真——softmax 对照物更正之后的标准动作）。RTX 4090。

结果（3 轮，EXP-K02《CUDA Tensor Core GEMM 版本梯》）：v0 naive 5.2，v1 smem tile 6.5，v2 wmma 89.5，v3 cp.async 双缓冲 95.5，v4 128x128 大 tile 133.1 TFLOPS，即真 cuBLAS 的 85.6%（CUDA 13.2；12.8 下为 77.9%）。

- compute-bound 算子的台阶是指令世代（v1 到 v2 就是 13.8x），访存微调只有 +25%——和前四个 memory-bound 项目完全相反；所以先判定 bound 类型，再动手。
- v4 理论 occupancy 33% 为全梯最低，却跑得最快（92 寄存器 x 256 线程 + 32KB smem，每 SM 只驻 2 个 block）——Tensor Core 吞吐靠 fragment 级 ILP 与 smem 复用喂满，不靠线程数遮蔽延迟。
- 与姊妹仓 Triton 版对照（triton-kernels#EXP-T02《流水线 GEMM》，3 轮 159.4±1.2 TFLOPS）：Triton 编译器发射 mma + ldmatrix + swizzle，wmma API 却不暴露 smem swizzle——同一块硬件上，「写 CUDA」不等于「到上限」，API 层级本身就是性能变量（剩余差距归因为推断，NCU 不可用）。

### FA2 forward:wmma 架构税的定量测量

我要测的算子：Flash Attention 2 前向（在线 softmax，D=128，causal+GQA），协议对齐自家 Triton 版（B=1，Hq=32，Hkv=8，S=4096）。RTX 4090。

结果（3 轮，EXP-K03《CUDA FA2 forward 简化版版本梯》）：v0 warp-per-row 4.9，v1 smem tile 5.5（+11%，L2 已扛住广播读），v2 wmma 24.4（4.5x），v3 8 warp 32.5（+33%），v4 cp.async 重叠 34.8 TFLOPS（只 +7.1%）；全 shape 通过 2e-2 正确性 gate。

同一套 wmma 工具箱，GEMM 和 FA2 得到相反结局——GEMM 够到 cuBLAS 的 85.6%（CUDA 13.2；12.8 下为 77.9%），FA2 只够到自家 Triton 版（123 TFLOPS，跨 harness）的 28%。原因落在 wmma 自身：accumulator fragment 的 lane 到元素映射没有定义，行级 softmax（max/exp/rescale）只能经由 shared memory 往返，外加每个 tile 5 次 `__syncthreads` 的相位链；v4 把 K/V 访存全部预取重叠后也只涨 7.1%，可见瓶颈不在访存，在那条相位链。越是依赖「融合免搬运」的算子，越需要 mma 级寄存器控制——这就是官方 FA2 实现选 CUTLASS/mma 而不是 wmma 的定量理由。

### fused_add_rmsnorm:字节账要在哪一层记

我要测的算子：`residual += x; out = rmsnorm(residual) * w`（bf16，H=4096），pre-norm Transformer 每层出现两次，两个输出都要落盘。我把手写 CUDA / Triton / PyTorch eager / torch.compile 四类臂放进同一个 harness 受测。RTX 4090。

结果（3 轮 mean±std，EXP-K05《LLM 融合逐元素算子三件套》、EXP-K08《BF16x8 向量化未兑现的定位与修复》，数据 `fused-norm/project-proof/data/derived_fused-norm_vec-after_stability.csv`）。有效带宽按算法下界 8 B/元素计，占峰值取自该 CSV 的 `pct_peak_mean` 列：

| 版本 / 对照臂 | HBM 区间（T=32768，工作集 1.0 GB） | L2 区间（T=2048，64 MB） |
|---|---|---|
| v0（未融合，两个 kernel） | 579.4 GB/s(57.5%) | 1251.9 GB/s |
| v1（融合成单 kernel） | 871.3 GB/s(86.4%) | 1565.7 GB/s |
| v2（warp shuffle 归约） | 917.1 GB/s(91.0%) | 2347.2 GB/s |
| v3(16 B 向量化) | **921.3 GB/s(91.4%)** | 3619.4 GB/s |
| v4（寄存器缓存消第二次读） | 920.8 GB/s(91.3%) | **3669.0 GB/s** |
| PyTorch eager | 176.2 GB/s(17.5%) | 409.5 GB/s |
| torch.compile | 920.1 GB/s(91.3%) | 1127.5 GB/s |
| Triton | 922.4 GB/s(91.5%) | 1747.9 GB/s |

- HBM 区间里手写 v3 相对 eager **5.23x**，相对 torch.compile 与 Triton 打平（差 0.1%）；L2 区间里手写 v4 相对 torch.compile **3.25x**。
- 三种实现在带宽墙前收敛：手写 CUDA 921.3、Triton 922.4、torch.compile 920.1 GB/s，两两差不到 0.25%，而未融合的 PyTorch eager 只有 176.2 GB/s。三个融合逐元素算子合起来是同一个形状——HBM 区间三种实现两两差距最大 3.3%（出在 RoPE 的 torch.compile 臂，另两个算子都在 0.3% 以内），未融合的 eager 落后 1.7 至 5.2 倍。**分水岭是融不融合，不是用什么语言写**（EXP-K05 §6 H7；三个算子的数字按 EXP-K08 修复后的口径复采，见各子项目的 `project-proof/data/derived_*_vec-after_stability.csv`）。
- v3 到 v4 在 HBM 区间零收益，是全梯最有信息量的一格。静态字节账预测「寄存器缓存消掉第二遍重读」应有 +25%，实测 0%；性能计数器把机制指了出来——DRAM 读扇区恒为 2.000×S 的算法下界（实测 2.001×S），而 L1 命中率 33.19%、L2 读命中率只有 0.20%，接住第二次读的是 **L1，不是 L2**（EXP-K09《向量化修复后的扇区账复采》 §5.1）。被优化掉的是一次 L1 命中，不是一次显存访问。
- 上面那格是 HBM 区间；换到 L2 常驻区间，同一批 kernel 的结论方向就变了。16 B 向量化此前在 SASS 层从未兑现，修复后 L2 常驻区间 v3 +21.3%、v4 +41.8%（同环境 A/B，未改动的 v1/v2 对照组 +0.1%，EXP-K08），而 HBM 区间三代全部落在噪声内。贴没贴上带宽墙，决定同一个优化有没有收益。
- 同一次向量化修复，在指令层和 HBM 层记出来的是两个数。指令层：L1TEX 请求精确降为原来的四分之一（v3 由 16.000×S 降到 4.000×S、v4 由 12.000×S 降到 3.000×S，降幅 75.0%），正是一条 128 位 load 顶四条 32 位（16 B / 4 B）。HBM 层：同一批 kernel 的 DRAM 读始终停在 2.000×S 的算法下界，一个扇区都没多要（EXP-K09 §5.1 与 §5.2 的守卫条件）。修复前 v3/v4 的 16.000 / 12.000×S 比标量版 v1/v2 的 4.000×S 还多三到四倍——那个「向量化」在兑现之前是负优化，只是被 L1 全部吸收，DRAM 侧才看不出来。**字节账要记在 HBM 层，不能记在指令层**：写在 kernel 注释里的静态计数是指令级的，它高估了可优化空间。

深挖材料：`fused-norm/README.md`。

### RoPE:同一个改动,两个区间两个方向

我要测的算子：q/k 就地旋转位置编码，Qwen3-8B 的 GQA 布局（HQ=32，HK=8，head_dim=128），bf16。RTX 4090。

结果（3 轮 mean±std，EXP-K05、EXP-K08，数据 `rope/project-proof/data/derived_rope_vec-after_stability.csv`）。有效带宽按算法下界 4 B/元素计，占峰值取自该 CSV 的 `pct_peak_mean` 列：

| 版本 / 对照臂 | HBM（T=32768，工作集 336 MB） | L2(T=2048,21 MB) | decode(T=1) |
|---|---|---|---|
| v0（一线程一元素，q/k 分离） | 430.0 GB/s(42.7%) | 732.4 GB/s | 19.53 us |
| v1（一线程一对，读 2 写 2） | 784.7 GB/s(77.8%) | 2025.6 GB/s | 11.22 us |
| v2（q/k 合并进一次 launch） | 775.0 GB/s(76.9%) | 2092.1 GB/s | 8.06 us |
| v3(16 B 向量化) | 887.8 GB/s(88.1%) | 3405.5 GB/s | 8.02 us |
| v4（免表，`__sincosf` 现算） | **906.8 GB/s(89.9%)** | **3425.1 GB/s** | **7.92 us** |
| PyTorch eager | 177.7 GB/s(17.6%) | 284.6 GB/s | 136.74 us |
| torch.compile | 877.5 GB/s(87.0%) | 562.8 GB/s | 81.55 us |
| Triton | 898.9 GB/s(89.2%) | 1117.7 GB/s | 38.47 us |

- v1 到 v2 是本仓最干净的「区间决定收益」案例：q/k 合并成一次 launch，在 HBM 区间是 **-1.2%**（0.865884 对 0.855165 ms，差值远超 3 轮 std），在 decode 区间是 **1.39x**（0.008056 对 0.011225 ms）——同一个改动，两个区间的收益差 32 倍且方向相反。带宽饱和时省一次 launch 毫无意义，T=1 时一次 launch 就足以主导总时间。成因由 nsys 的 launch 计数实测确认（`rope/project-proof/profiling/nsys/rope_kern_sum.csv`：`v1_kernel` Instances=248，`v2_kernel`=124）。计数器补齐了另一半账：合并后 Σ DRAM 读几乎不变（-1.1%，搬的是同样的数据），Σ 指令却涨 12.0%——省下的是 launch，付出的是 kernel 内部多出来的双张量下标与分支；HBM 区间单 kernel 约 214 μs，launch 占比可以忽略，于是只剩指令那一侧的代价（EXP-K09 §6.17）。
- v3 到 v4 的免表只赢 2.1%，而正是这个「只」给出了结论：cos/sin 两张表在 head_dim=128 时合计不到 17 MB，整份常驻 4090 的 72 MB L2，查表根本没走到显存。省掉的是一次 L2 命中，不是一次显存访问——与 fused-norm 那一格是同一类误判。
- HBM 区间手写 v4 相对 eager **5.10x**，相对 Triton 与 torch.compile 分别 +0.9% / +3.3%；L2 区间相对 torch.compile **6.09x**。

深挖材料：`rope/README.md`。

### silu_and_mul:融合一级与字节账预测精确吻合

我要测的算子：`out = silu(gate) * up`（bf16，I=12288），每层 MLP 出现一次，是 LLM 前向里张量最大的逐元素算子。RTX 4090。

结果（3 轮 mean±std，EXP-K05、EXP-K08，数据 `activation/project-proof/data/derived_activation_vec-after_stability.csv`）。有效带宽按算法下界 6 B/输出元素计，占峰值取自该 CSV 的 `pct_peak_mean` 列：

| 版本 / 对照臂 | HBM(T=8192,600 MB) | L2(T=256,19 MB) | decode(T=1) |
|---|---|---|---|
| v0（未融合，两个 kernel） | 540.4 GB/s(53.6%) | 1502.8 GB/s | 11.21 us |
| v1（融合成单 kernel） | 907.8 GB/s(90.1%) | 2408.1 GB/s | 7.60 us |
| v2(16 B 向量化) | 919.0 GB/s(91.2%) | 2402.2 GB/s | 7.57 us |
| v3（打包布局，vLLM 风格） | **928.3 GB/s(92.1%)** | **2553.0 GB/s** | **7.22 us** |
| PyTorch eager | 555.5 GB/s(55.1%) | 1027.6 GB/s | 17.43 us |
| torch.compile | 925.9 GB/s(91.9%) | 344.4 GB/s | 57.37 us |
| Triton | 927.8 GB/s(92.0%) | 1052.0 GB/s | 17.98 us |

- 融合一级的实测与字节账预测精确对上：未融合要搬 5 次（读 gate、写 tmp、读 tmp、读 up、写 out），融合后 3 次，预测 5/3 = 1.667x，实测 **1.680x**。这是全仓少数几处静态字节账直接兑现的地方，因为被消掉的是一整份与输入等大的中间张量往返——那是真的显存流量。
- v0 与 PyTorch eager 同速（540.4 对 555.5 GB/s），这是基线的自检条件：v0 复刻的正是 eager 的执行方式（两个 kernel、一份临时显存）；两者若差得多，说明基线写错了，而不是优化有效。
- **向量化兑现了，收益还是没有。** v1 到 v2 这一级（16 B 向量化）在 HBM 区间只挪动 +1.2%、L2 区间 -0.2%；而把这一级在 SASS 层真正兑现（`LDG.E.128` 由 0 转正）所带来的同环境 A/B 收益，四个区间全部 ≈0（EXP-K08）。计数器给出了原因：同一 grid 下指令数由 113,770,820 降到 68,485,431（-39.8%），而 L1TEX 全局读扇区 12,582,912 一个没省，DRAM 读 402.71 对 402.73 MB 一字节没变（EXP-K09 §5.16）。本算子的 L1TEX = L2 = DRAM = 12.58 M，浪费比 1.00×，每个扇区恰好被 touch 一次——访存本就完美合并，没有可回收的事务；向量化能省的只有指令条数，而时间由 DRAM 决定（EXP-K09 §6.3 与 §6.16）。「兑现向量化」和「向量化有收益」是两件事，只凭 SASS 判据就断言收益，会在这里错一次。
- 打包布局在算子层只有 +1.0%，收益不在被改的那一层：打包与分离在 HBM 层面搬的字节数完全一样，vLLM 用它是因为 gate_proj 与 up_proj 可以合并成一次 GEMM。算子级 bench 量不到这份收益，必须接进引擎才看得见。
- HBM 区间手写 v3 相对 eager **1.67x**，相对 torch.compile 与 Triton 打平；L2 区间相对 torch.compile **7.41x**。

深挖材料：`activation/README.md`。

### W8A8:量化不是一个算子,是一条链路

我要测的算子：per-token 动态量化 + INT8 Tensor Core GEMM + 融合反量化的完整 linear 链路（H=4096），decode 侧另配自写 dp4a GEMV。对照是 bf16 cuBLAS。RTX 4090。

结果（3 轮 mean±std，EXP-K06《W8A8 linear 完整链路》，数据 `w8a8/project-proof/data/derived_w8a8_vec-after_stability.csv`）：

| 场景 | bf16 对照 | W8A8 侧 | 相对 bf16 |
|---|---|---|---|
| prefill T=512,O=12288 | 0.34189 ms | 0.17534 ms | 1.950x |
| prefill T=2048,O=12288 | 1.31949 ms | **0.60875 ms** | **2.167x** |
| prefill T=8192,O=12288 | 5.20636 ms | 2.46936 ms | 2.109x |
| 同一份权重多做一次 `.contiguous()`（T=2048,O=12288） | 1.31949 ms | 1.81626 ms | **0.726x** |
| decode T=1,O=32768,自写 dp4a GEMV（两条臂都超 L2） | 0.28204 ms | 0.14302 ms | **1.972x** |

- **布局适配比任何一级 kernel 优化都值钱。** 单看 INT8 GEMM 这一步：列主序 0.48081 ms（2.74x bf16），行主序 1.74606 ms（0.756x bf16）——3.6 倍差距不涉及任何计算改动，全部来自 stride。INT8 Tensor Core 要求 B 矩阵列主序，而 `F.linear` 里的 `w.t()` 天然就是列主序，正确布局本来是免费的。
- **三步分解显示瓶颈不在量化。** T=2048、O=12288 下分步单测：量化 0.01024 ms（占最优链路时延的 1.7%）、INT8 GEMM 0.48081 ms（79.0%）、融合反量化 0.16272 ms（26.7%）；三项之和 0.65 ms 略高于融合链路的 0.61 ms。收益全部来自 GEMM 这一步；只做量化、后面仍走 bf16 GEMM，就是负收益。
- **量化会把被测对象搬到另一个存储层级，对比的前提就没了。** int8 GEMV 在三个输出宽度上给出 4.43x / 8.69x / 1.972x：O=4096 时两条臂都在 L2 内，O=12288 时 int8 权重 50 MB 落进 4090 的 72 MB L2、bf16 权重 101 MB 还在 HBM——两条臂不在同一层级上比，8.69x 是无效数字。只有 O=32768 这一档两边都超 L2，1.972x 可以外推；此时两条臂分别贴到 94.4% / 93.1% 带宽峰值（951.8 与 938.5 GB/s，峰值口径 1008 GB/s）。这是 reduce 两区间那条教训在量化算子上的重演，而且更隐蔽：上次是忘了测 HBM 区间，这次是量化本身跨过了 L2 的边界。
- **prefill 这条链路的 2.167x 反倒是跨区间不变的。** 把 O 从 12288 扫到 32768（int8 权重 134.2 MB、bf16 268.4 MB，两边都超 L2），整条链路的加速比是 2.221x 对 2.267x，跨过 L2 边界不降反升；INT8 GEMM 单步更稳，3.180x 对 3.202x 几乎不动（EXP-K09 §5.12 与 §6.12；该轮为采集主机工具链，只用于判定区间相关性，对外数字仍取上表）。机理是这条链路的优势来自算力（int8 Tensor Core 约 525 TOPS 对 bf16 约 165 TFLOPS，约 3.2 倍），不是数据待在哪一层，所以换个 cache 区间也不影响。对照之下，本仓两个访存受限算子的领先都只在 L2 区间成立：gemv 的 34.1% 在冷读时收敛到 1.4%，softmax 的 6.7% 在 HBM-bound 形状上归零。访存受限的算子必须先问「落在哪个区间」，算力受限的算子不必。
- decode 的 M=1 走不进库路径（`int8gemm_lib` 在 T=1 直接报 `self.size(0) needs to be greater than 16`），自写 dp4a GEMV 是必需品，不是选做题。

深挖材料：`w8a8/README.md`。

## 跨项目规律

下面四条规律，在各算子里反复出现。

### memory-bound 阶段,shared memory 微优化收益趋近于 0

规律：SM 大部分时间在等 HBM 的阶段，shared memory 上的小毛病被 HBM 等待时间盖住；bank conflict 消除、modulo 改位运算这类小优化，几乎没有时延收益。

证据：

- reduce v0 到 v2：bank conflict 削减 50%，时延几乎不动。
- softmax v0 到 v2：bank conflict 削减 70%，时延只省 2%。
- gemv v0 到 v2：Sec/Ld 变差，时延反而略降（HBM 等待盖住了 ALU 端的变差）。
- 反例——quantize v0 到 v1：位运算优化把 DRAM% 从 61% 拉到 84%。

反例的解释：quantize 是 memory-bound 加简单 ALU，指令路径短（没有 `__syncthreads` 这类大头），ALU 端的小优化才浮得出来；reduce / softmax / gemv 的指令路径里夹着 `__syncthreads`，那才是大头，v1 省下的几个 cycle 全被盖住。

（本条证据是 Laptop 时代的 NCU / 时延对，只用于讲机制；现行头条数字见前文各算子节。）

推论：一个优化技巧有没有效，取决于它优化的那个环节在总时间里占多少。没有普适有用或普适无用的技巧，只有匹配当前瓶颈的优化。

### 特化 scope 内,hardware-optimal 胜过 algorithm-optimal

规律：手写 kernel 赢过通用库（cuBLAS / cuDNN / PyTorch）的时候，很少是因为算法更聪明，绝大多数是因为手写侧敢假设通用库不能假设的东西（输入对齐、shape 固定、dtype 固定），于是能把硬件压得更狠。前提是还有余量可赢——瓶颈一旦已经是物理墙，双方都只能贴着同一条线。

四类赢法，再加一条边界：

| 项目 | 结果 | 手写侧的赢法 | 通用库的优势 |
|---|---|---|---|
| reduce(4090，HBM-bound) | v7 与官方 CUB **在测量分辨率内贴平**（94.5% 对 94.4% 理论峰值，3 轮同口径计时，`records/data/exp_k04_reduce_hbmbound_calfix_3rounds.csv`） | 单一 shape 的 two-pass 特化把 DRAM 压到物理墙 | 无余量可赢——同一条 DRAM 带宽线 |
| reduce（4090，L2 常驻） | CUB 比 v7 快 **12.1%**（3 轮同口径计时，`records/data/exp_k04_cuda_reduce_calfix_3rounds.csv`） |—— | 分尺寸 tuning（延迟隐藏 / 展开度 / 两阶段策略） |
| softmax(4090) | v4 比 cuDNN 快 **6.7%**（对齐 1024x1024，**限工作集常驻 L2**；HBM-bound 的 8192x4096 下两者持平，EXP-K09 §5.10）；非对齐 1024x1500 反被 cuDNN 快 9.9%（3 轮，EXP-K04） | 对齐形状上的 float4 + warp shuffle 特化 | 所有形状都不塌 |
| gemv(4090) | v3 比 `cublasSgemv` 快 **34.1%**（3 轮，EXP-K04；**限 L2 常驻区间**，冷读时收敛到 1.4%，EXP-K09 §5.8） | DRAM% 95% 对 95%（warp shuffle 极简结构） | L2 命中率 21% 对 2.7%(column-major tiling) |
| quantize | v4 比 PyTorch eager 快 **6.6x** | 1 kernel 对 4 kernel（融合避免中间 tensor） | 灵活性（eager 模式支持动态图） |

推论：

1. gemv 那一例是「手写侧赢硬件、通用库赢算法」；softmax 那一例是「用更窄的假设换性能」的典型——赢在对齐形状，输在非对齐形状，收益与边界是同一件事的两面。
2. reduce 两行给出这条规律的边界条件：瓶颈已经是物理墙时，谁也赢不了多少（两边在测量分辨率内贴平）；数据一旦装进 L2、余量重新出现，厂商库的分尺寸 tuning 就把 12.1% 赢了回去。先问「还有多少余量」，再问「谁写得更好」。
3. quantize 那一例说明融合是第三种赢法——与 Flash Attention 的思路一致。
4. scope 意识：v3 的领先在 mat 不超过 L2 的尺寸上稳定成立，mat 远大于 L2 时优势可能消失；softmax 的 6.7% 只在对齐形状上成立。这也是 LLM 推理框架为每个 shape 维护 specialized kernel 的原因——也是它们必须为每个 shape 各测一遍的原因。

### NCU 指标必须与时延趋势联读

规律：单看一个 NCU 指标的变化，判不出好坏，必须配合时延趋势反推机制；同一个指标的同一种变化，在不同场景下可能意味着完全相反的两件事。

同一个指标、相反含义的案例：

| 案例 | 指标变化 | 看似 | 实际 |
|---|---|---|---|
| quantize v4 | L2Hit% 32% 至 2% | 劣化 | 优化：消除了 read-modify-write 的补偿读 |
| gemv v3 | StallLSB% 76% 至 95% | 劣化 | 优化：SM 全部时间在等 HBM，没有资源浪费 |
| softmax v4 | SM% 71% 至 40% | 劣化 | 优化：计算开销被削减，HBM 压满 |
| softmax v3 / gemv v3 | Sec/Ld = 16 | 劣化 | float4 满载（每 lane 16 字节 x 32 lane = 16 sector） |

（原表里 reduce v6/v7 两行，随「v6/v7 慢 6x」叙事降级一并撤下——旧数据不可确证，EXP-K01 §5；原行未随本仓公开。）

推论：profiler 给的是现象，原因要靠推理。看 NCU 的关键不是背指标含义，而是把指标变化、时延变化、算法路径这三个证据拼起来反推机制——这就是「会跑 profiler」和「能用 profiler 解决问题」的区别。

### 前置优化需要后置环节激活才能兑现

规律：单链路上的优化投资，在被激活前收益有限；前置优化（bank conflict 消除、向量化）要等后置优化（warp shuffle、融合）激活才体现价值。反过来，后置环节一退化，所有前置优化都会被拖垮（Amdahl 定律）。

证据：

| 项目 | 前置优化 | 激活前 | 激活后 |
|---|---|---|---|
| reduce | float4 | 单看 v3 收益 12% | 加 warp shuffle 后总收益 60%（v3 至 v4 提升 30%） |
| softmax | float4 | v4.2 反例：拿掉 warp shuffle，向量化收益归零 | 加 warp shuffle 后 v4 比 v3 快 30% |
| gemv | warp shuffle 使 shared memory 不再必要 | v0-v2 用 shared memory 慢 | v3 弃用 shared memory 后比 cuBLAS 快 19% |
| quantize | float4 read 与 char4 store 配套 | 只优化 read 端收益有限 | read 与 store 都向量化后才取得最后 12% |

后置退化拖垮前置的反例：

- softmax v4.4：main 循环保留 float4（带宽利用率 100%），归约阶段制造 bank conflict 加全程同步，整体比自写 warp 参照慢 8%。
- gemv v4：v3 已是最优，再加 shared memory 缓存 vec，L1 多搬一次，反而慢一倍。

推论：优化是一条链，不是一个点。工程含义有两条：其一，单链路投资要等下游环节激活才兑现，短期看不到收益不代表方向错；其二，任何被忽略的环节都可能变成新瓶颈，最热的循环再快，也救不了链路上的一个 `__syncthreads`。

## 算子带宽画像

各算子共同验证一件事：不同算子的 DRAM% 上限由算法结构本身决定，跟优化好坏无关。

| 算子 | 最优版本 DRAM% | 上限原因 |
|---|---|---|
| reduce | 96% | 纯流式读加极少同步，HBM 几乎完全打满 |
| gemv | 95% | mat 流式读，与 reduce 类似 |
| softmax | 76% | reduce、计算、写回的复合算子，两次同步穿插 |
| quantize | 85% | 读 fp32 写 int8，dtype 不对称（4:1），write 端带宽天然低 |

（本表是 Laptop 时代的 NCU 采集；4090 容器内 NCU 不可用（EXP-K01 §7），所以结论按算子结构解读，不依赖具体卡。）

这张表说明 DRAM% 不是一个越高越好的孤立指标，要跟算子结构对照着读：76% 是 softmax 的算法上限，96% 是 reduce 的算法上限，两者不能横向比较。
