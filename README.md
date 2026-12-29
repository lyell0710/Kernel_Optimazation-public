# Kernel_Optimazation

*十个手写 CUDA 算子的优化版本梯：每一版只改一处，看它快在哪一层、又卡在哪一层*

我要回答的问题是：手写 CUDA kernel 什么时候能赢过 cuBLAS / PyTorch，靠什么赢，输的时候又输在哪一层。

我做的是十条优化版本梯：reduce、softmax、gemv、int8 quantize、Tensor Core GEMM、FA2 forward，LLM 前向的三个融合逐元素算子（fused_add_rmsnorm、RoPE、silu_and_mul），以及完整的 W8A8 linear 链路。每条梯都从 naive 起步，逐级对着同批次实测的官方库比：访存类算子在 HBM 区间与官方库持平、只在 L2 常驻区间领先；Tensor Core GEMM 到 cuBLAS 的 91.6%；FA2 只到同协议 Triton 版的 28%，负结果照报。每一步的提速能测、能归因、能复现。

赢法只有三种：形状特化、贴合硬件的极简结构、kernel 融合。输的原因也不是玄学 —— 比如 wmma 的架构税，一样能落到具体机制上。逐项目拆解与跨项目规律见 [PORTFOLIO.md](PORTFOLIO.md)。

**但这三条都是在 Ada 上量出来的。** 换到 Hopper 之后把同一份代码重编重跑，结果发现：有些结论迁移（epilogue 融合的收益、split-K 的拐点），有些直接翻转（同一个 smem padding 改动在 4090 上无效、在 H100 上值 2.6 倍），还有些只在 Ada 成立（与 CUB 的「贴平」）。**所以「什么时候该手写」这个问题，答案里必须带「在哪一代硬件上」这个定语。**

## 关于本仓

本仓是本项目的**公开展示版**，收录内容以可复现、可核验为限：

- **收录**：十个算子的 CUDA kernel 源码与版本梯、benchmark 原始数据（`*/project-proof/data/`、`records/data/` 下的 CSV）、性能图表、采集与绘图脚本、各算子 README 与 [PORTFOLIO.md](PORTFOLIO.md)。
- **未收录**：实验方法论文档、逐实验推导与记录，以及采集用的 `.ncu-rep` / `.nsys-rep` profiler 二进制原件。因此正文引用的「EXP-Kxx」为实验编号，其完整记录不随本仓提供；文中所有结论均可由本仓收录的数据与脚本复现或核验。

## 性能结果

所有测量都在 RTX 4090 上做，没特别注明的都是 3 轮 mean±std。
下面的「H100 跨代校准」是同一个问题的另一次测量——同一份代码、换一代卡，用来看哪些结论成立、哪些失效。

| 算子 | 结果 | 证据 |
|---|---|---|
| Tensor Core GEMM | v6 分层模板做到 **140.5±0.2 TFLOPS = 真 cuBLAS 的 91.6%**（4096³ fp16 输入 / fp32 累加，5 轮）。比上一级 v5 高的 +4.9% 经 SASS 归因＝cp.async 拷贝循环展开的编译期副作用，分层模板本身残差 −1.3%（在噪声内）。再上一级 v4 是 133.1±0.97 = 85.6%（CUDA 13.2；12.8 下为 77.9%） | EXP-K11,`gemm/project-proof/data/derived_exp-k11_codegen_attribution_5rounds.csv` |
| FA2 forward | **34.8±0.12 TFLOPS**（S=4096，D=128，causal+GQA，全部 shape 通过 2e-2 正确性 gate）；只有同协议 Triton 版的 28%（跨 harness，推断级）—— 这是 Ada 上 wmma 架构税的定量测量；换到 H100，官方 FA2 与本仓用同一条 MMA 指令仍大幅领先，差距主体变成实现质量（见下文 H100 一节） | EXP-K03，`flash-attn/project-proof/data/derived_fa2_proto_stability.csv` |
| reduce | HBM-bound 区间（1.07 GB）v7 达到 HBM 理论峰值的 **94.5%**(953.1 GB/s)，与官方 CUB 在测量分辨率内**贴平**（v7 反快 0.1%，与轮间 std 同量级）；L2 常驻区间（67 MB）反过来 CUB 快 **12.1%**；端到端从 347.6 ms 降到 0.291 ms，约 1193x（4070 Laptop 口径，**该端到端最优在 Laptop 上是 v5，不是 v7** —— 「自写最优」随环境变，三个环境里分别是 v5 / v5 / v7） | EXP-K04，`records/data/exp_k04_reduce_hbmbound_calfix_3rounds.csv`、`records/data/exp_k04_cuda_reduce_calfix_3rounds.csv` |
| softmax | 对齐形状 1024x1024 比 cuDNN 快 **6.7%**（0.007768 vs 0.008291 ms，3 轮）；非对齐的 1024x1500 反而被 cuDNN 快 9.9% —— 这是形状敏感性的代价。**这两个数字都只在工作集常驻 L2 的条件下取得**（1024x1024 fp32 = 8.4 MB，远小于 4090 的 72 MB L2；等效带宽 1080 GB/s 已超过 DRAM 峰值）。**放大到 HBM-bound 规模后领先完全消失** —— 8192x4096（268 MB）实测两者持平（3 轮，294.2 对 294.3 us，双双贴在 912 GB/s，即峰值的 90.5%）。手写的指令效率优势，只有在数据供给不成瓶颈时才兑现成时间 | EXP-K04，`records/data/exp_k04_softmax_3rounds.csv` |
| gemv | v3 比真 `cublasSgemv` 快 **34.1%**（4096x2048 = 33.6 MB，3 轮；前一轮同协议为 37.8%，差异来自 cuBLAS 侧的轮间波动）。**这个幅度只在工作集常驻 L2 时成立** —— 33.6 MB 放得进 4090 的 72 MB L2，等效带宽 2634 GB/s 已是 DRAM 峰值的 2.6 倍；强制冷读后两者一起撞带宽墙（902 对 894 GB/s），差距收敛到 1.4% | EXP-K04、EXP-K09，`records/data/exp_k04_gemv_3rounds.csv` |
| int8 quantize | v4 **5.57±0.03 µs**(1024² per-channel symmetric)；单 kernel 融合比 PyTorch eager 快 6.6x（4070 Laptop 口径，单轮） | EXP-K01,`records/data/exp_k01_int8_quantize_3rounds.csv` |
| fused_add_rmsnorm | HBM 区间（1.0 GB）达到 HBM 理论峰值的 **91.4%**(921.3 GB/s)，比 PyTorch eager 快 **5.23x**，与 torch.compile 和 Triton **打平**（差 0.1%）；L2 常驻区间（64 MB）**3669.0 GB/s**，比 torch.compile 快 **3.25x** | EXP-K05、EXP-K08，`fused-norm/project-proof/data/derived_fused-norm_vec-after_stability.csv` |
| RoPE | HBM 区间（336 MB）v4 达到 **89.9%**(906.8 GB/s)，比 PyTorch eager 快 **5.10x**；L2 常驻区间 **3425.1 GB/s**；同一个「q/k 合并 launch」的优化，在 HBM 区间是 -1.2%、在 decode 区间是 **1.39x** —— 收益方向相反 | EXP-K05、EXP-K08，`rope/project-proof/data/derived_rope_vec-after_stability.csv` |
| silu_and_mul | HBM 区间（600 MB）v3 达到 **92.1%**(928.3 GB/s)；融合一级实测 **1.680x**，与字节账预测的 5/3=1.667x 精确吻合；L2 区间比 torch.compile 快 **7.41x** | EXP-K05、EXP-K08，`activation/project-proof/data/derived_activation_vec-after_stability.csv` |
| W8A8 linear（完整链路） | prefill **2.167x** bf16 cuBLAS(T=2048/H=4096/O=12288)；decode 的 M=1 没有可用的库路径，自写 dp4a GEMV 在 HBM 区间 **1.972x**；同一份权重只要多做一次 `.contiguous()`，整条链路就变成 **0.726x** —— 3.6 倍的差距全部来自 stride | EXP-K06，`w8a8/project-proof/data/derived_w8a8_vec-after_stability.csv` |

![GEMM Tensor Core 版本梯](figures/01_gemm_tc_ladder.png)

*图 1：GEMM 的性能台阶来自指令世代 —— v1 到 v2 换成 wmma 一步就是 13.8x；访存微调只是坡，v0 到 v1 仅 +25%。v4 达到真 cuBLAS 的 85.6%（CUDA 13.2；12.8 下为 77.9%）。（数据：`gemm/project-proof/data/derived_gemm4096_stability.csv`；脚本：`scripts/plot_readme_figures.py`）*

![FA2 wmma 版本梯](figures/02_fa2_wmma_ladder.png)

*图 2：同一套 wmma 工具箱，FA2 只到 34.8 TFLOPS；v4 把 K/V 访存全部预取重叠后也只 +7.1%，说明瓶颈在那条 shared memory 往返的相位链上，而不是访存。（数据：`flash-attn/project-proof/data/derived_fa2_proto_stability.csv`；脚本：`scripts/plot_readme_figures.py`）*

![reduce 两区间对照](figures/03_reduce_two_regimes.png)

*图 3：同一个算子在两个区间有两种结局 —— HBM-bound 时手写 v7 与官方 CUB 同贴理论峰值（94.5% vs 94.4%，在测量分辨率内贴平），L2 常驻时反过来 CUB 快 12.1%。（数据：`records/data/exp_k04_reduce_hbmbound_calfix_3rounds.csv`、`records/data/exp_k04_cuda_reduce_calfix_3rounds.csv`；脚本：`scripts/plot_readme_figures.py`）*

图表全部由脚本从原始数据生成（matplotlib），跑 `python scripts/plot_readme_figures.py` 即可。

## H100 跨代校准：同一份代码，换一代卡

我要回答一个问题：**在 4090 上那些结论，到 H100 上还成立吗。**
问这个不是为了多测一张卡，而是因为「手写 CUDA 什么时候值得写」这个判断，
如果只在单代硬件上成立，那就不是方法，只是一个观察。

我怎么证明：把 `gemm` 与 `flash-attn` 的编译目标从 sm_89 改成 sm_90 重编，
**代码一行不改**，然后跑同一套 bench。再补一组第三方对照（DeepGEMM、
cuDNN 派发的 attention、同机 cuBLAS）。全部 3 轮，原始数据带 provenance 落盘。
因为代码逐字未改，差异只能归因到指令世代与硬件区间。

边界在哪：**所有 H100 数字都是 `wmma` + `mma.sync` 口径，工具链是 CUDA 13.0.3 / sm_90。**
手写侧一行 Hopper 的 `wgmma` 和 TMA 都没用（SASS 里 `WGMMA` 出现 0 次），
所以这些数字不代表手写 CUDA 在 H100 上的上限，只代表同一份 wmma 世代代码换卡后的表现。

| 问题 | Ada（RTX 4090） | H100 | 判定 |
|---|---|---|---|
| GEMM v6 绝对吞吐（TFLOPS） | 140.5 | **284.9** | 涨了一倍 |
| v6 / cuBLAS | **91.6%** | **35.9%** | **差距扩大 55.7pp** |
| 同一个 v4→v5 改动的增益 | +1.5%（在噪声内） | **+160.7%** | **方向反转** |
| FA2 v4（TFLOPS） | 34.8 | **30.5** | **−12.3%（倒退）** |
| fused-norm 的 L2 区间 | 常驻（64 MB < 72 MB） | **失效**（64 MB > 50 MB） | 预注册预测命中 |
| rope / activation 的 L2 区间 | 常驻 | **保持**，但余量只剩 1.06–1.22 倍 | 预测命中 |
| W8A8 vs bf16 cuBLAS | **2.167x** | **0.707x** | **本轮形状下不再领先** |
| 手写 wgmma 版（v7） | — | **68.9** | **比 v6 慢 4.1 倍（负结果）** |
| L2 容量（MB） | 72 | **50** | 更新的卡 cache 更小 |

**最反直觉的一条：同一个改动，两代卡上的收益差两个数量级。**
微内核从 `wmma` 换成 `mma.sync` + `ldmatrix`，Ada 上只涨 1.5%（在噪声内），H100 上涨 160.7%，
tile、流水、写回全没动。但反汇编之后发现，这个跳变**不是**「换了指令」造成的 ——
v4 与 v5 编出来的 `HMMA` / `LDSM` / `LDS` 条数逐项相同，
真差别是共享内存多了 5120 B padding、`LDSM` 的地址出现非 2 的幂位移。
所以它跟「打散 smem bank」一致，不是指令世代的功劳。
这条保留了初稿的错误归因并写明更正过程（EXP-K13 §2）。

**「手写变差了」是个误读——是 cuBLAS 换了赛道。**
v6 的绝对值在 H100 上是涨的（140.5 → 284.9 TFLOPS），
但 cuBLAS 涨了 4.2 倍。nsys 抓到了原因：cuBLAS 在 H100 上派发的是
`nvjet_sm90_hsh_256x128_64x4_1x2_h_bz_coopA_NNT`——Hopper 专用内核族、tile 从 128×128 变成 256×128；
在 4090 上则是 `ampere_fp16_s1688gemm_fp16_128x128_...`。**这不是推断，是 kernel 名。**
同一次采集还发现：INT8 GEMM 在 H100 上仍走 `cutlass_80_tensorop_i16832gemm_s8_*`（sm_80 世代）——
cuBLAS 给 fp16 做了代际升级，没给 int8 做。

**但补上 wgmma 也不解决问题——四个实现排成一条阶梯，答案比「缺什么指令」复杂。**

| 实现 | 编译目标 | 机制 | 4096³ TFLOPS | 相对 cuBLAS |
|---|---|---|---:|---:|
| v6 | `sm_90` | mma.sync + cp.async，tile 128×128 | 284.9 | 35.9% |
| **v7（本仓 wgmma 版）** | **`sm_90a`** | **wgmma + cp.async，tile 64×64，无 TMA / 无 warp specialization** | **68.9** | **8.7%** |
| CUTLASS example 48 | `sm_90a` | wgmma + TMA + warp-specialized | **423.6** | **53.4%** |
| cuBLAS | H100 原生 | — | 794.1 | 100% |

**拿到 wgmma 不等于拿到性能。** v7 与 CUTLASS example **同为 `sm_90a`、同发 `HGMMA`**，
差 **6.1 倍**。而且这 6.1 倍可以拆成性质不同的两段——这是补了一个控制臂之后才看清的：

| 差额 | 倍数 | 性质 |
|---|---:|---|
| v7 → v6_tile64（同 tile、换指令） | **2.24×** | **v7 的 wgmma 用法问题**（每条 wgmma 只用最小形状 m64n8k16） |
| v6_tile64 → CUTLASS | **2.74×** | TMA / warp specialization 等机制差 |

所以要「手写只有 cuBLAS 的 35.9%」这句话成立，**不能**归因于「没用 wgmma」——
补上 wgmma 而周边不动，反而更慢（284.9 → 68.9）。**wgmma 是入场券，不是加速器。**

（这条阶梯每一级都有独立证据：v7 正确性 64³/128³/512³/1024³ 全 PASS、
SASS 实测 32 条 `HGMMA.64x8x16.F32`；v7 只用到 HBM 带宽的 64%
——按 AI=32 折算上限是 107 TFLOPS，实测 68.9 只到 64%，所以排除带宽墙。
控制臂是把 v6 的分层模板实例化 `CtaTile<64,64,32,2>`、其余逐字不动，
得 154.4 TFLOPS。见 EXP-K13 §7）

**而且「指令世代是台阶」这条结论本身有边界。** 姊妹仓 triton-kernels 的 FP8 per-block GEMM（Triton 实现）
**已经在用 wgmma**（cubin 是 `sm_90a`、含 4 条 `QGMMA.64x128x32.F32.E4M3.E4M3`），
却只有 **155.0–158.6 TFLOPS = DeepGEMM 的 1/8.7**。所以到了 FP8 + per-block 缩放这个场景，
**双方都用上新一代指令之后，剩下的是纯实现竞争**——「指令世代」描述的是
「有没有用上新一代指令」的价值，它对已用上的一方不再有区分度。

同一次测量还留下第二个「H100 反而更慢」的实例：**这份 FP8 kernel 在 4090 上是 228.1 TFLOPS，
到 H100 上降到 155**——与 cuBLAS fp16 涨 5.2 倍形成对照。（第一个实例是 FA2 的 −12.3%。）
两条合起来是现象，不是巧合。

**换了一代硬件，MoE 的 GEMM 占比没动——变的是它内部怎么分。**
为了验证「grouped GEMM 是瓶颈」这条立项依据是否还成立，在 H100 上跑了真实的
MoE serving（vLLM 0.29 + DeepSeek-V2-Lite bf16），用 nsys 做全链路分解。
关键是负载要对齐：Ada 侧那条 56.4% 的测量条件是 **bs=32**，
所以采了四档负载连成曲线，而不是只报一个点。

| 峰值并发 | fused_moe | 稠密 GEMM | GEMM 合计 |
|---:|---:|---:|---:|
| 13 | 30.5% | 32.2% | 62.7% |
| 29 | 47.4% | 24.1% | 71.5% |
| **47** | **54.5%** | 20.2% | **74.7%** |
| 饱和 | 57.6% | — | — |

**在可比负载下（H100 峰值并发 47 对 Ada 的 bs=32）：54.5–57.6% ≈ Ada 的 56.4%，跨代基本不变。**
变的是构成——Ada 上是 MoE 一个 56% 独大，H100 上是 MoE 54.5% + 稠密 GEMM 20.2% 两块，
**GEMM 总量占比反而升到 74.7%**。

这条否掉了「H100 让 MoE 不再是瓶颈」这个直觉。它顺带演示了一个测量陷阱：
**低并发会伪装成性能提升**——首采在峰值并发 13 上得到 30.5%，看起来像占比腰斩，
实际只是服务器没压满。所以占比这类数字必须带并发条件一起报。

**FA2 在 H100 上是退步的，但差距的来源和最初的假设不一样。** 同一个 shape
（S=4096, D=128, GQA 32:8, causal, fp16），四个实现放在**同一个进程、同一份输入、
同一套计时**里排成阶梯：

| 实现 | TFLOPS | 相对本仓 | 编译目标 | 实测指令 |
|---|---:|---:|---|---|
| **官方 FA3（Hopper 原生）** | **663.8** | **21.8x** | **`sm_90a`** | **`HGMMA.64x128x16`（420 条）** |
| torch sdpa → cuDNN | 529.5 | 17.4x | — | 内核名含 `wgmma` |
| 官方 flash-attn 2.8.4 | 295.5 | 9.7x | `sm_90` | `HMMA.16816.F32` |
| 同 harness Triton | 213.6 | 7.0x | **`sm_90a`** | **`QGMMA`（wgmma）** |
| 本仓 FA2 v4 | **30.5** | 1.0x | `sm_90` | `HMMA.16816.F32` |

同 harness 的四臂在一个进程里跑完，所以这张表内部可比。
（官方 FA 先在独立进程里测过，得 271.3 TFLOPS；同进程测得 306.0，**差 13%**。
同进程值才是可比的，所以用 306.0。这条偏差本身也写进了已知缺口。）

四点从这张表读出来的：

- **官方 FA3 最快，连 cuDNN 都被它超过 25%**（663.8 vs 529.5）。
  而 **FA2 → FA3 这一代本身就值 2.25 倍**——光把 FA 从 `sm_90`(HMMA)
  换到 `sm_90a`(wgmma) 就有这么多。**本仓 fa2_v4 只有 FA3 的 4.6%。**


- **官方 FA2 用的也是 `HMMA.16816.F32`，和我的手写版同一条指令。**
  两者差 **10 倍**，差的不是指令，是实现质量。所以「拿不到 wgmma 所以慢」
  这个解释站不住——官方 FA2 也没拿到，照样快 10 倍。
- **而且用 `HMMA` 的官方 FA2 比用 `QGMMA` 的 Triton 还快**（306.0 vs 223.7）。
  **wgmma 不是充分条件**：拿到新指令不等于拿到性能。
- **wgmma 需要 `sm_90a`，而本仓 FA2 与官方 FA2 都只编了 `sm_90`。**
  这条最可操作：「89 改 90」这一步是必要的，但对吃到 Hopper 原生指令
  **不充分**。它也界定了「换一个 CMake 变量」这个方法的天花板——
  只能测出**硬件区间**差异，测不到**指令世代**。

**那 −12.3% 的退步，也不是恒定的「架构税」。** 两侧本来就有完整的 S 扫描，
合起来看比值是 **0.789 → 0.781 → 0.849 → 0.877**（S=512→4096），
**随 S 单调收敛**。如果是恒定架构税，比值应该不动。
所以缺口 = 小 S 的固定开销 + 一个残余缺口。而且 H100 的**绝对时延比 4090 更慢**
（4.505 vs 3.949 ms @ S=4096）。

残余缺口更像是什么？SASS 给了线索：FA2 里 `FFMA = 307` 远多于 `HMMA = 64`，
`MUFU = 97`——**这个 kernel 主要靠 CUDA core 的 exp/max/累加，不是 Tensor Core**。
而两卡的标量算力：

| | SM | FP32 lanes/SM | SM 时钟 | FP32 峰值 |
|---|---:|---:|---:|---:|
| RTX 4090 | 128 | 128 | ~2.52 GHz（规格值） | **82.6 TFLOPS** |
| H100 SXM | 132 | 128 | 1.98 GHz（本机实测） | **66.9 TFLOPS** |

**H100 的 FP32 只有 4090 的 0.81 倍**（时钟 1.98 vs 2.52 GHz，SM 只多 4 个），
而实测收敛值 0.877 与它同量级。所以更可能的情况是：**FA2 是标量密集型算子，
在 H100 上换了瓶颈类型**，而不是「Hopper 对 wmma 不友好」。
（这条标**推断级**——没有计数器，排不掉 smem 供给与 occupancy；
而且 0.877 高于 0.81，说明它也不是纯标量瓶颈。边界是这一族 shape。）

所以「手写 FA2 差」这件事拆开是两句：**对官方 FA2 差的那 10 倍在实现质量；
对 cuDNN 差的那 1.8 倍在指令世代。** 前者更值得改，而且不用换硬件。

（这条阶梯有两个副产品都值得记。一是官方 `flash_attn_func` 要求 `(B, S, H, D)` 布局，
而本仓与 sdpa 用 `(B, H, S, D)`——第一次跑时传错，得出一个
**1443 TFLOPS 的超峰值假数**，靠「超峰值即先怀疑自己」+ 与 sdpa 对拍定位出来。
二是第一次抓 kernel 名时把预热 GEMM 和 sdpa 对拍一起录进去了，
汇总里 94.4% 是 cuBLAS 的 `nvjet`——那是污染，不是 FA 用的。
原始记录留档在本机，未随本仓公开。）

**L2 那条线没消失，是被压到了临界点。** H100 的 L2 是 50 MB，比 4090 的 72 MB 小。
fused-norm 的 64 MB 工作集因此从「常驻」变成「落 HBM」（等效带宽从峰值的 364% 掉到 83.1%）；
rope（25 MB）与 activation（19 MB）仍然常驻，但余量从 2.5–3.4 倍压到 1.06–1.22 倍。
换句话说：**再大一点的 shape 就会跨过去。** 这条判据跨代成立，但分界线的位置随卡移动，
所以凡引用「L2 区间」结论都必须带是哪张卡。

**一条被证伪的假设，留在记录里。** 原以为 `-arch=sm_89` 编出来的 cubin 到 H100 上
要靠驱动 JIT、会慢一点。测下来没差——原生 sm_90 与 sm_89 两组在 HBM 档都贴 89.2% 峰值、
在 T=2048 档差异全在轮间噪声内。原因不复杂：fused-norm 是带宽受限的，数据供给是瓶颈，
指令层面怎么编都一样。这条边界很有用：**换 arch 只对 compute-bound 算子有意义**，
同批数据里 GEMM v5 换 sm_90 涨了 160.7%。

数字出处：EXP-K13；
SASS 逐指令统计与 nsys 的 kernel 名对照留档在本机，未随本仓公开。

## 这些 kernel 接进模型之后

算子级快多少，和端到端快多少，是两笔账。本仓的融合逐元素三件套与 W8A8 链路，已在 [llm-engine](https://github.com/lyell0710/llm-engine) 上接过端到端验证——那是一个 config 驱动的端到端推理实验台（llama / qwen2 / qwen3）。

| 接入内容 | 模型 | 端到端结果 | 出处 |
|---|---|---|---|
| fused_add_rmsnorm / RoPE / silu_and_mul（本仓 EXP-K05） | Qwen3-0.6B | decode 吞吐 **+44.1%**（31.15 → 44.88 tok/s）、TTFT **−28.4%**、TPOT **−30.6%**；贪心 128 token 与基线逐个一致 | llm-engine#EXP-D23 |
| W8A8 全链路（本仓 EXP-K06） | Qwen3-8B | 线性层权重 **13891.5 → 8762.7 MB（−36.9%）**、prefill TTFT **−14.8%**；再叠上融合算子，decode 吞吐 **+18.6%**（24.2 → 28.7 tok/s） | llm-engine#EXP-D24 |

**算子的倍数会被稀释成百分比。** 三个融合算子在本仓的算子级 bench 上相对 PyTorch eager 是 1.7–5.2 倍（EXP-K05），端到端只兑现成 TTFT −28.4% / TPOT −30.6%。倍数缩水的幅度本身是结论：它说明在 0.6B 这个尺度上，逐元素算子占前向时间的约三成，剩下七成由 GEMM 一类的算子占着。

**同一个 kernel 在两个阶段可以方向相反。** W8A8 在 prefill 上是 −14.8%（变快）、在 decode 上是 +10.7%（变慢）。这不是矛盾：prefill 的 GEMM 由算力主导，int8 赢在 Tensor Core 吞吐；decode 的 GEMV 由带宽主导，int8 赢在权重字节减半。而 kernel 级两个阶段都是正的（2.16x 与 1.97x，EXP-K06）——**所以 decode 的净亏必然来自 kernel 之外**，实测归因是主机侧开销占 61%（llm-engine#EXP-D24 §7）。

**这三条合起来说明一件事：一个算子在 kernel bench 上快，不等于它在系统里快。** 本仓负责证明前者，`llm-engine` 负责测后者，两边的数字都带指明适用区间的定语。

## 关键发现

**布局对齐比任何一级 kernel 优化都值钱。** 在 W8A8 链路上，同一份 int8 权重只是多做了一次 `.contiguous()`，INT8 GEMM 就从 2.74x bf16 掉到 0.756x，整条链路从 2.167x 变成 0.726x —— 3.6 倍的差距里没有任何计算改动，全部来自 stride。原因是 INT8 Tensor Core 要求 B 矩阵列主序，而 `F.linear` 里的 `w.t()` 天然就是列主序，正确布局本来免费。所以这条要和「赢的三种形态」并列：不改一行计算，只让数据以硬件想要的方式到达。（EXP-K06《W8A8 linear 完整链路》，`w8a8/project-proof/data/derived_w8a8_vec-after_stability.csv`）

**量化会把被测对象搬到另一个存储层级，从而破坏对比的前提。** int8 GEMV 在三个输出宽度下给出 4.43x / 8.69x / 1.972x 三个答案：O=12288 时 int8 权重 50 MB 落进 4090 的 72 MB L2、bf16 权重 101 MB 仍在 HBM—— 两条臂不在同一层级上比，8.69x 是无效数字。只有两边都超 L2 的那一档（1.972x）可外推，且此时两条臂分别贴到 94.4% / 93.1% 带宽峰值。这是 EXP-K04「测量效度先算账」在量化算子上的重演，而且更隐蔽：上次是忘了测 HBM 区间，这次是量化本身跨过了 L2 的边界。（EXP-K06《W8A8 linear 完整链路》，同一份 `w8a8/project-proof/data/derived_w8a8_vec-after_stability.csv` 的 decode 三档；峰值口径 1008 GB/s）

**贴上带宽墙之后，用什么语言写就不重要了，分水岭变成融不融合。** 三个访存主导的融合逐元素算子，HBM 区间里手写 CUDA（906.8–928.3 GB/s）、Triton（898.9–927.8）与 torch.compile（877.5–925.9）统统落在 87–92% 峰值，同一个算子内三者两两差距最大只有 3.3%（出在 rope 的 torch.compile 臂，另外两个算子都在 0.3% 以内）；而没融合的 PyTorch eager 落后 1.7–5.2 倍。手写 CUDA 的价值只在两处仍然成立：L2 常驻区间（比 torch.compile 快 3.25–7.41 倍）和 decode 的 launch 敏感区间（比 Triton 快 2.49–4.86 倍），而推理引擎恰好常驻这两个区间。再把 GEMM（手写够到真 cuBLAS 85.6%；CUDA 13.2，12.8 下为 77.9%）和 FA2（同一套 wmma 只够到自家 Triton 28%）放进来，「什么时候该用手写 CUDA」就是一条三点曲线：价值集中在需要 mma 级寄存器控制的场合。（本段三个逐元素算子的数字取自 `fused-norm/project-proof/data/derived_fused-norm_vec-after_stability.csv`、`rope/project-proof/data/derived_rope_vec-after_stability.csv`、`activation/project-proof/data/derived_activation_vec-after_stability.csv`：EXP-K05《LLM 融合逐元素算子三件套》、EXP-K08《BF16x8 向量化未兑现的定位与修复》；GEMM 的 85.6% 与 FA2 的 28% 另见 EXP-K02《CUDA Tensor Core GEMM 版本梯》与 EXP-K03《CUDA FA2 forward 简化版版本梯》）

**字节账要在 HBM 层面记，不能照指令数记。** fused_add_rmsnorm 在 HBM 区间，按指令计数预测「寄存器缓存能消掉第二遍重读」应该有 +25%，实测是 0%。性能计数器直接给出了原因：DRAM 读扇区恒为 **2.000×S** 的算法下界（两个输入张量各读一遍，实测 2.001×S），第二遍重读一个扇区都没落到显存；L1 命中率 **33.19%**，L2 读命中率只有 **0.20%** —— **接住它的是 L1，不是 L2**（EXP-K09《向量化修复后的扇区账复采》§5.1）。也就是说，被优化掉的是一次 L1 命中，而不是一次显存访问。静态字节账会高估可优化空间，根源就是它把「发出一次 load 指令」当成了「搬一次显存」。这条结论只限 HBM 区间；L2 常驻区间带宽有余，同一个改动的收益是另一回事。

**性能台阶来自指令世代，不是访存微调。** GEMM 版本梯上，smem tile 化（v0 到 v1）只带来 +25%，换成 Tensor Core 指令（v1 到 v2，wmma）一步就是 13.8x。也就是说，compute-bound 算子里访存微调只是坡，指令世代才是台阶；反过来说，memory-bound 的 reduce / gemv 里指令层面的微调收益趋近于 0。所以要先判断算子是 memory-bound 还是 compute-bound，再选优化手段 —— 优化的方向和 bound 不匹配，就没有回报。（**这条在 H100 上量出了作用域**：fp16 GEMM 上「换指令世代」值 +17.4pp——从 v6 的 cuBLAS 35.9% 到 CUTLASS 的 53.4%；但 FP8 + per-block 缩放场景里双方都已用上 `wgmma`，指令层不再有区分度。见下文「H100 跨代校准」。）

**wmma 的架构税（Ada 口径）：同一套工具箱，GEMM 够到 85.6%（CUDA 13.2；12.8 下为 77.9%），FA2 只够到 28%。** wmma accumulator fragment 从 lane 到元素的映射是编译器私有的，FA2 的行级 softmax(max/exp/rescale)没法直接在 fragment 上做——QK^T 结果必须 `store_matrix_sync` 落回 shared memory，再由标量段逐行重读，另外每个 tile 还有 5 次 `__syncthreads` 的相位链。测量显示，把 K/V 访存全部预取重叠后也只有 +7.1%，说明瓶颈在这条相位链而不是访存。所以越依赖「融合免搬运」的算子，越需要 mma 级的寄存器控制 —— 这正是官方 FA2 选 CUTLASS/mma 而不是 wmma 的定量理由。（**这条只在 Ada 上成立**：到了 H100 上，官方 FA2 与本仓手写版用的是同一条 `HMMA` 指令，差距变成 10 倍实现质量；且 −12% 的退步随 S 收敛、不是恒定架构税。见下文「H100 跨代校准」。）

**理论 occupancy 33% 是全梯最低，却跑得最快。** gemm v4 每线程 92 寄存器、256 线程，加上 32KB smem，每个 SM 只驻 2 个 block；但 4x2=8 个 accumulator fragment 常驻寄存器，一次 load 参与多次 `mma_sync`，Tensor Core 的吞吐是靠 fragment 级 ILP 和 smem 复用喂满的，不靠线程数遮蔽延迟。occupancy 是手段，不是目标。

**指标和单轮数字都只是现象，结论要靠交叉验证。** int8 quantize v4 的 L2 命中率从 32% 掉到 2%，反而更快：char4 整字覆盖消除了逐字节 store 触发的 read-modify-write 补偿读，命中计数下降的同时实际访存量也减少了。gemv 曾经单轮测到领先 84%，让对照物也跑 3 轮后回落到 34% —— 领先幅度里有一半来自 cuBLAS 侧的单轮波动。所以 profiler 指标要配合时延趋势反推机制，领先幅度要配对照物的方差才算数。

## 代码导览

GEMM 版本梯的五级结构和每级优化点如下（吞吐是 3 轮均值，TFLOPS，fp16 4096³，RTX 4090；EXP-K02《CUDA Tensor Core GEMM 版本梯》）：

```mermaid
flowchart LR
    v0["v0 naive<br>5.2"] -->|"smem tile 化<br>+25%"| v1["v1 smem tile<br>6.5"]
    v1 -->|"Tensor Core 指令<br>13.8x"| v2["v2 wmma<br>89.5"]
    v2 -->|"加载藏进计算"| v3["v3 cp.async 双缓冲<br>95.5"]
    v3 -->|"提高数据复用"| v4["v4 128x128 大 tile<br>133.1 = cuBLAS 85.6%"]
```

**Tensor Core 主循环：wmma 4x2 fragment 加 cp.async 双缓冲**（摘自 [gemm/src/gemm_v4.cu](gemm/src/gemm_v4.cu) L40-L64；8 个 warp，每个 warp 算 64x32 输出）

```cuda
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K)
            load_tile_async4(As[p ^ 1], Bs[p ^ 1], A, B, N, K,
                             bm, bn, k0 + BK, threadIdx.x, blockDim.x);   // 预取下一 tile
        __pipeline_wait_prior(k0 + BK < K ? 1 : 0);
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(af[i], &As[p][wr * 64 + i * 16][kk], BK);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(bf[j], &Bs[p][kk][wc * 32 + j * 16], BN);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
        p ^= 1;
    }
```

机制：shared memory 双缓冲 `As/Bs[2][…]`，mma 消费 buffer `p` 的同时用 `cp.async` 往 `p^1` 预取下一个 tile，加载完全藏进计算；4x2=8 个 accumulator fragment 常驻寄存器，一次 load 的 fragment 参与多次 `mma_sync`。正是这份 fragment 级 ILP 加 smem 复用，让理论 occupancy 只有 33% 的 v4 成为全梯最快（EXP-K02 §6）。

**FA2 的 wmma 架构税：softmax 被迫在 shared memory 上往返**（摘自 [flash-attn/src/fa2_v2.cu](flash-attn/src/fa2_v2.cu) L72-L92）

```cuda
            wmma::store_matrix_sync(&Ssm[(warp * 16) * LDS + n * 16], sc,
                                    LDS, wmma::mem_row_major);   // S 从 fragment 倒回 smem
        }
        __syncthreads();
        if (tid < BM) {                                // 行级在线 softmax
            const int row = q0 + tid;
            const int jend = min(BN, (causal ? row + 1 : S) - n0);
            float rmax = -1e30f;
            for (int j = 0; j < jend; ++j)
                rmax = fmaxf(rmax, Ssm[tid * LDS + j] * scale);
            const float mn = fmaxf(m_s[tid], rmax);
            const float alpha = __expf(m_s[tid] - mn);
            float sum = 0.f;
            for (int j = 0; j < BN; ++j) {
                float p = j < jend ? __expf(Ssm[tid * LDS + j] * scale - mn) : 0.f;
                Psm[tid * LDP + j] = __float2half(p);
                sum += p;
            }
            l_s[tid] = l_s[tid] * alpha + sum;
            m_s[tid] = mn; a_s[tid] = alpha;
        }
```

机制：wmma accumulator fragment 从 lane 到元素的映射是编译器私有的，行级 max/exp/rescale 没法在 fragment 上做 —— QK^T 的结果必须 `store_matrix_sync` 落到 shared memory，再由标量段逐行重读。这一次往返，加上每个 tile 5 次 `__syncthreads` 的相位链，把 FA2「融合免搬运」的优势吃掉大半：GEMM 用 wmma 够到 cuBLAS 的 85.6%（CUDA 13.2；12.8 下为 77.9%），FA2 只够到自家 Triton 版（mma + 寄存器驻留）的 28%（跨 harness）。这就是官方 FA2 选 CUTLASS/mma 而不是 wmma 的定量理由（EXP-K03《CUDA FA2 forward 简化版版本梯》§6）。

## 快速开始

```bash
# 单项目(以 gemm 为例;flash-attn 同构,bench 二进制为 fa2_bench)
cd gemm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
BENCH_OUT=project-proof/data/$(date -u +%Y%m%dT%H%M)_gemm4096_r1.csv ./build/gemm_bench

# softmax / gemv / int8-quantize 一键 bench 加出图
bash scripts/run_bench_and_plot_all.sh

# 3 轮 stability 复测(结果以带时间戳前缀的新文件落盘,不覆盖历史数据)
bash scripts/stability_rebench.sh

# NCU 全项目采集
bash scripts/run_ncu_all.sh
```

环境细节（GPU / CUDA / driver 与依赖）见各子项目 README；每个子项目自带 `project-proof/data/`（数字的原始出处）和 README。

## 实验记录摘要



每个实验的结论摘要如下（完整实验记录未随本仓公开；下表中的 `records/data/*.csv` 为原始数据）：

| 记录 | 结论 |
|---|---|
| EXP-K01 四 kernel 4090 重基准:roofline 迁移(4070 Laptop → 4090) | 四个 kernel（reduce / softmax / gemv / int8）在 RTX 4090 上重新基准，确立两条协议：3 轮 mean±std，对照物也要验真。gemv 单轮 84% 复测不成立；softmax 的对照库对比因为对照物是自写 kernel，整条撤销；reduce / gemv 的对照口径后来由 EXP-K04 取代。 |
| EXP-K02 CUDA Tensor Core GEMM 版本梯(v0→v4,vs 真 cuBLAS) | Tensor Core GEMM 版本梯从 v0 到 v4：性能台阶来自指令世代（v1 到 v2 是 13.8x），v4 达到 133.1 TFLOPS，等于真 cuBLAS 的 85.6%（CUDA 13.2；12.8 下为 77.9%）；理论 occupancy 33% 最低，却跑得最快。 |
| EXP-K03 CUDA FA2 forward 简化版版本梯(v0→v4,量化 wmma 架构税) | CUDA FA2 版本梯从 v0 到 v4：同一套 wmma 工具箱只做到 34.8 TFLOPS，是同协议 Triton 版的 28%（跨 harness）—— 架构税被量化了，瓶颈在那条 shared memory 往返的相位链上。 |
| EXP-K04 标准库基准补齐与两区间重测(CUB / cuDNN 入场) | 补齐同算子的官方基准（CUB / cuDNN），并分 L2 常驻与 HBM-bound 两个区间重测：HBM-bound 时 reduce v7 达到 HBM 理论带宽的 94.5%，与 CUB 贴平（v7 反快 0.1%）；L2 常驻时反过来 CUB 快 12.1%；softmax 对齐形状比 cuDNN 快 6.7%、非对齐慢 9.9%；gemv v3 比 `cublasSgemv` 快 34.1%。 |
| EXP-K05 LLM 融合逐元素算子三件套:fused_add_rmsnorm / rope / silu_and_mul | LLM 融合逐元素算子三件套（fused_add_rmsnorm / RoPE / silu_and_mul）的版本梯，第一次把手写 CUDA、Triton、PyTorch eager、torch.compile 四类臂放进同一个 harness 里受测：HBM 区间三种实现两两最大差 3.3%，L2 与 decode 区间手写领先 3.25–7.41x 和 2.49–4.86x（这三项按 EXP-K08 向量化修复后的复采口径更新，EXP-K05 当轮口径是两两差 <2%、领先 3.2–10.6x 与 2.5–11x）；跑前锁定的七条预测里四条成立、两条被数据推翻。 |
| EXP-K06 W8A8 linear 完整链路：per-token 量化 + INT8 GEMM/GEMV + 融合反量化 | W8A8 linear 的完整链路（per-token 量化 + INT8 GEMM + 融合反量化 + decode 用的 dp4a GEMV）：prefill 2.167x，decode 在 HBM 区间 1.972x；三步分解显示量化只占 1.7%、反量化占 26.7%；权重布局值 3.6 倍；M>16 是库路径的硬约束。 |
| EXP-K07 采集主机 NCU 计数器闭环：分管线利用率、GEMM 对照口径核验、fused-norm L2 命题转实测 | 在一台计数器可用的 RTX 4090 上，补齐六个 C++ 算子的计数器采集：wmma 的 Tensor 管线利用率从编译期推断升级为运行时实测（v1 是 0%，v2 是 25.71%）；gemm v4 与 cuBLAS 的性能比 77.9%（该机 CUDA 12.8，主力机 13.2 下为 85.6%），与两者 Tensor 管线利用率之比 77.7% 吻合；fused-norm「第二次读不出片」得到证实（DRAM 读恒为算法下界 2.000×，向量化修复前 L1 命中率 83%；修复后复采见 EXP-K09）；另外补采了 CUB 的同算子对照。 |
| EXP-K08 BF16x8 向量化未兑现的定位与修复：从 alignas 到 union | 三个逐元素算子声称的 16 B 向量化，在 SASS 层从来没有兑现过 —— `alignas(16)` 只保证地址对齐，不强制向量化访存。修复 fused-norm 之后，L2 常驻区间 v3 +21.3%、v4 +41.8%（同环境 A/B，未改动的 v1/v2 对照组 +0.1%）；v4 从慢于 v3 反转为快于 v3。 |
| EXP-K09 向量化修复后的扇区账复采：守卫验证与「浪费比」判据 | 向量化兑现后复采扇区账：L1TEX 请求精确降为原来的 1/4（16→4、12→3 ×S，正好等于 16 B/4 B），而 DRAM 读纹丝不动，停在 2.000×S 的算法下界 —— 可见修复前那版「向量化」在兑现之前是负优化，只是被 L1 全部吸收，才在 DRAM 侧看不出来；另外由 L1TEX/DRAM 的浪费比给出了「向量化有没有收益」的一条单向必要条件。 |
| EXP-K10 gemm/fa2 v5 = mma PTX + ldmatrix + smem padding | 用 `mma.sync.m16n8k16` PTX 加 `ldmatrix` 重写 gemm 与 FA2 的 v4 微内核，并消掉 smem bank conflict：两者正确性全 PASS，性能都与 v4 持平（gemm 135.1±2.08 对 132.8±0.49 TFLOPS，差值只有 1.1 倍合并 std；FA2 35.0 对 34.8 TFLOPS）。「smem swizzle 能消除这个瓶颈」这条推断，于是在两个算子上同时被证伪 —— 冲突波前占比高，不等于它就是性能瓶颈。 |
| EXP-K11 v6 分层模板 GEMM：四层 policy + epilogue 融合 + split-K | 4096³ 做到真 cuBLAS 的 **91.6%**（5 轮，v5 是 87.2%）；+4.9% 经 SASS 归因是 **cp.async 拷贝循环展开的 codegen 副作用**（模板本身残差 −1.3%，在噪声内）；bias+SiLU 融合省 **48.8%**；tall-K split-K **1.76×**（拐点在 split=4） |
| EXP-K12 CUDA 手写 FA2 backward（简化版）：重算而非存储 | 三梯度 **5/5** 过 gate（含 GQA 4:1/2:1、S 非整除，max_abs ≤9.9e-3）；**闭环了 forward-only 的边界**；CUDA-core 是 v0 级，每 FLOP 效率是 forward v0 的 **51%**（归因：每一对 (i,j) 要做 2 次蝶形归约，而 forward 只做 1 次） |
| EXP-K13 Hopper 跨代校准：Ada→Hopper 的结论迁移 | 同一份代码只改编译目标（`sm_89`→`sm_90`）重编重跑，量出**三个跨代翻转**：同一 smem padding 改动在 Ada 上无效、在 H100 上 **+160.7%**；reduce 与 CUB 在 Ada 贴平、在 H100 上 CUB 反超 **2.6%**；fused-norm 的 L2 区间失效（H100 的 L2 反而更小，50 MB vs 72 MB）。attention 五臂阶梯：官方 **FA3 663.8** > cuDNN 529.5 > FA2 295.5 > Triton 213.6 > 本仓 **30.5**（= FA3 的 4.6%）。**wgmma 三级门槛**：改编译目标无效（`90→90a` 性能不变）→ 改代码变慢（v7 慢 4.1×）→ 大 N 才起飞（CUTLASS 423.6）。**边界**：全部数字是 `wmma`/`mma.sync` 口径、CUDA 13.0.3、单卡单主机；计数器不可用，机制解释除三处实测外均标推断级。 |
| **Hopper v8 (`sm_90a`, `gemm/hopper_v8/`)** | 针对 EXP-K13 留下的 `v6 35.9%` / `v7 8.7%` 缺口，用纯 CUDA + 原生 `sm_90a` PTX 走完 **5 级单变量演进梯（`v8a→v8e`）**：大 N `WGMMA (m64n256k16)` → TMA 2D Load + `mbarrier` + 1P/2C Warp Specialization → 2D L2 Swizzle (`GROUP_M=8`，`8192³` 单变量 `+28.1%`) → `128×256×64` 4-stage (`192KB`) → **TMA 2D Store (`UTMASTG.2D`) + 硬件 `scale_d=0`**。在 **H100 NVL (CUDA 13.2)** 上全员 `0 bytes spill`、`rel_L2=0.0`，400W 稳态达同机 live cuBLAS **`99.4% (2048³) / 100.8% (4096³) / 101.2% (8192³)`**（`nsys` 6,140 轮均值 `99.5%`），未撞墙满频 Boost Min 达 **`486.5 TFLOPS (90.6%)`**。详情与图见 [gemm/hopper_v8/README.md](gemm/hopper_v8/README.md) 与 `results/h100_final/06_hopper_v8_evolution_ladder.png`。 |
| **MoE 变长专家 Grouped GEMM (`gemm/grouped/`)** | 零主机同步 GPU 排他扫描任务表驱动 CUDA `v1/v2/v3`（含 Gate+Up+SwiGLU Epilogue 融合，SASS `0 spill`，`memcheck 0 errors`）与同表 Triton，跨 **A100 (`sm_80`) / RTX 4090 (`sm_89`) / H100 NVL (`sm_90`)** 三代实测：用 `Static ≈ Tight` 反证空 CTA 假说，抓出 **A100/4090 上 Persistent 赢 `1.44–1.94×`、H100 NVL (`3.4 TB/s`) 上反转由 Static 与同表 Triton (`250.9T = 2.00×` `torch._grouped_mm`) 领先** 的跨代反转；替换真实 26 层 `DeepSeek-V2-Lite` 做到 `144/144` 逐 token 一致，Decode `B=1` 达 **`4.76×`** vs HF，并全模捕获进 **`CUDA Graph`（`diff=0.0`，`nsys` 实证 launch 从 `20,540→10` 次 / `44×` 坍缩，`B=1` 压至 `11.13–11.26 ms`）**。详情见 [gemm/grouped/README.md](gemm/grouped/README.md) 与 `results/a100_closure/04_*.png`、`results/h100_final/07_*.png`。 |

## 测量方法

- **每个数字都能溯源**：基准结果只写成带时间戳前缀的新文件，首行记录环境 / 代码版本 / 完整命令 / GPU / driver，从不覆盖历史数据。本文和图表里的每个数字都能指回原始数据文件。
- **关键结论不少于 3 轮**：本文里的对比数字都是 3 轮 mean±std，图上带误差条；对照物同样跑 3 轮 —— 自家 kernel 稳定不代表对照稳定，单轮的领先幅度里可能有一半来自对照的坏轮。
- **对照物要验真**：凡是标 cuBLAS 的对照都核查过源码调用点，确认是真实库调用；自写参照一律叫 handwritten_*，PyTorch 对照标明是 eager 还是 API 口径。
- **设对照臂，也设反例臂**：归因不靠「一路加速」的单调叙事，而靠故意构造的退化版本 —— softmax 的 v4.2 / v4.3 / v4.4 三个反例，把加速拆到了具体机制上（warp shuffle / 负载均衡 / bank conflict）。
- **负结果和被证伪的假设照常报告**：gemv 单轮曾测到领先 84%，3 轮复测显示一半以上来自 cuBLAS 侧的单轮波动，现行口径是 34.1%；softmax 曾经有过的对照库对比，因为对照物经源码核查是自写 kernel，整条撤销，改用 cuDNN 重做；reduce 曾经拿 `cublasSasum`(Σ|x|) 当对照，还测在 L2 常驻尺寸上，该口径整条撤销，改用同算子 CUB 分两个区间重测；跨 harness 的对比（vs Triton / sdpa）一律标推断级，不和同 harness 实测混着说。
- **profiler 隔离**：NCU / nsys 环境下测的时延不进 benchmark 表。

## 相关项目

- [vllmExperience](https://github.com/lyell0710/vllmExperience)— vLLM 推理服务实验的证据仓（2x4090）
- [llm-engine](https://github.com/lyell0710/llm-engine)— 端到端推理实验台（llama / qwen2 / qwen3），本仓融合算子与 W8A8 链路的接入方
- [triton-kernels](https://github.com/lyell0710/triton-kernels)— Triton 版 GEMM / FA2，本仓「跨 harness 对照」数字的口径出处
