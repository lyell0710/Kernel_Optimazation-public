# CUDA FA2 简化版:forward 版本梯 + backward(重算式)

> 两部分:**forward** 版本梯(EXP-K03)与 **backward** 简化版(EXP-K12)。
> backward 补齐了此前「本仓 FA2 只有 forward」的边界。

与自家 Triton 版（triton-kernels#EXP-T01《Triton FA2 forward》）同协议对照的 CUDA 原生实现， 完整记录见 EXP-K03。

## 版本梯(S=4096,B=1,Hq=32,Hkv=8,causal,3 轮,数据权威 = project-proof/data/)

| 版本 | 优化点 | TFLOPS | 归因 |
|---|---|---|---|
| v0 | warp-per-row 在线 softmax | 4.9 |— |
| v1 | K/V tile 进 smem | 5.5 | +11%（L2 已扛住广播读）|
| v2 | wmma QK^T/PV + smem 往返 softmax | 24.4 | Tensor Core ×4.5 |
| v3 | 8 warp 并行组织 | 32.5 | +33% |
| v4 | half S/P + cp.async K 双缓冲/V 重叠 | **34.8** | 仅 +7.1% → 瓶颈在相位链 |
| v5 | mma PTX + `ldmatrix` + smem padding | 35.0 | +0.6%,持平 → bank conflict 不是瓶颈 |

一句话读法：**wmma 做 GEMM 够到 cuBLAS 86%（EXP-K02《CUDA Tensor Core GEMM 版本梯》），做 FA2 只够到自家 Triton 版的 28%**——fragment 布局不透明逼出的 smem 往返吃掉融合优势， 这就是 FA2 官方实现要用 mma/CUTLASS 的定量理由。

## backward(EXP-K12:重算而非存储)

FA2 的 recomputation 真正所在:forward 不物化 S×S 的 P,只存行统计量
`LSE = m + log l`(空间 O(S) 而非 O(S²));backward 需要 P 时用 `Q·Kᵀ` 现场重算,
**不读任何 S×S 张量**。

四个 kernel——**Δ 必须预处理**(它用得到完整的 O 与 dO),这是「backward 不是
一个 kernel」的根本原因:

| # | kernel | 并行组织 |
|---|---|---|
| ① | LSE(在线 softmax,不出 O) | 一个 warp 独占 1 行 query,K tile 进 smem |
| ② | Δ = Σ_d O·dO | 一个 warp 算一行 |
| ③ | dK / dV | 一个 warp 独占 1 个 **key** 行,K/V 驻寄存器,Q/dO 流过 smem |
| ④ | dQ | 镜像:一个 warp 独占 1 个 **query** 行 |

正确性 **5/5**(含 GQA 4:1 与 2:1、causal/非 causal、S 非整除,`max_abs ≤9.9e-3`,
阈值 2e-2);参考 = CPU 双重精度物化反向(算法路径独立)。

性能(3 轮,B=1/Hq=32/Hkv=8/causal):

| S | latency (ms) | TFLOPS |
|---|---|---|
| 512 | 2.7329 ± 0.1827 | 1.96 |
| 1024 | 8.5812 ± 0.4350 | 2.50 |
| 2048 | 30.6864 ± 0.0577 | 2.80 |

**这是 v0 级(CUDA-core,无 wmma)**,不是生产级。同为 S=2048、同 harness:
forward 最直白的 v0 是 5.5 TFLOPS、best(v5) 是 31.8 —— 即 **backward 的每 FLOP
效率是 forward v0 的 51%**。原因可精确归因:backward 每对 (i,j) 要做 **2 次**
5 步蝶形归约(算 `s` 与算 `dP`),而 forward 只要 1 次。**这就是「backward 比
forward 更需要 mma」的定量证据**(mma 让一条指令吃掉 16×8×16,把归约整个消掉)。

## 复现

```bash
cmake -S . -B build && cmake --build build -j
BENCH_OUT=project-proof/data/$(date -u +%Y%m%dT%H%M)_fa2_proto_r1.csv ./build/fa2_bench
BENCH_OUT=project-proof/data/$(date -u +%Y%m%dT%H%M)_fa2_bwd_r1.csv   ./build/fa2_bwd_bench
```

## 对外措辞约束

| 约束 | 状态 | 说明 |
|---|---|---|
|「CUDA FA2 达到 sdpa/Triton 水平」 | 禁用（28%）| v5 mma PTX 路线 |
|「smem 往返是差距主因」 | **实测**（v4 增量 7.1% 佐证;计数器侧 `short_scoreboard` 50.13% vs `long_scoreboard` 0.31%）| 无 |
|「swizzle 能消除该瓶颈」 | **已证伪**（v5 消 bank conflict 后性能持平）| 无 |
| vs Triton/sdpa 数字 | **实测级**（同进程同数据同协议:FA2 = Triton **28.1%**、vs sdpa **23.4%**）| 无 |
|「FA2 backward 有了」 | **必须带限定**:CUDA 侧是 v0 级(EXP-K12)、Triton 侧 91%(EXP-T10) | 两侧**分开说**,不报 CUDA backward 的绝对 TFLOPS |
