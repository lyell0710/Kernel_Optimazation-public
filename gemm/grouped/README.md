# MoE Variable-Length Expert Grouped GEMM (CUDA v1/v2/v3 + Shared-Table Triton + DeepSeek-V2-Lite E2E)

本模块解决单卡细粒度稀疏 MoE（`E = 60 / 64 / 128` 专家）中的变长分组矩阵乘与端到端 FFN 瓶颈：以零主机同步的 GPU 排他前缀扫描任务表统一驱动手写 CUDA Tensor Core 核与 Triton 核，并与 `torch.mm`、补齐 `torch.bmm`、PyTorch 2.11 原生 `torch._grouped_mm` 及真实 26 层 `DeepSeek-V2-Lite` 模型逐层/端到端对照。

## 1. 架构与版本演进

| 版本 / 组件 | 核心机制 | 解决的瓶颈 |
|---|---|---|
| `gemm_grouped_table.cuh` + `scan.inc` | 单 CTA GPU 排他扫描生成任务表 `(expert_id, row_start, valid_rows)`，保证 tile 总数 $Q \le \lceil R/B_M \rceil + E - 1$ | 零 CPU-GPU 同步；避免 `torch.bmm` 偏斜填充浪费（真实 trace 实测浪费 `52.5%–84.2%`） |
| **CUDA v1** (`gemm_grouped.cu`) | `64×64×32` 2-stage `cp.async` + `mma.sync.m16n8k16`，同构三入口：`Static` / `Tight` / `Persistent` | 用 `Static ≈ Tight` 反证空 CTA 假说；用 `Persistent`（固定 `SM×2` CTA + 块级循环）把 60 专家权重工作集（346 MB）的并发 L2 抖动压平 |
| **CUDA v2** (`gemm_grouped_v2.cu`) | `64×128×32` 3-stage `cp.async` + 单 barrier + `half2` 向量化写回（SASS：`64/72 regs`, `BAR.SYNC 7→4`, `STG.E 96→48`, `0 spill`） | 减半 K 轴 `A` 重复加载，缩小与大 tile 库核的算力差距 |
| **CUDA v3** (`gemm_grouped_v3.cu`) | 模板化支持 `FP16/BF16`、任意 `E ≤ 1024, K%32==0, N%8==0`，自适应路由 `v3_small` / `v3_persistent`，新增 **Fused Gate+Up+SwiGLU Epilogue**（SASS `sm_80` 全 6 核 `0 bytes spill`） | 单次载入输入行并同时计算 `Gate` 与 `Up`，寄存器内融合 `SiLU(gate) * up`，省去两次中间张量 HBM 读写与一次 kernel launch |
| **Shared-Table Triton** (`triton-kernels/src/grouped_gemm/`) | 复用同一 GPU 任务表实现 `triton_equal`、`triton_tuned`、`triton_fused_swiglu` 与 4 后端可插拔 `FusedMoEBlock` | 在严格同表、同计时口径（A/B/C）下公平对比 CUDA 与 Triton 的微架构边界 |

## 2. 实测核心结果与诚实边界

### 2.1 RTX 4090（`sm_89`，72 MB L2，CUDA 12.8，PyTorch 2.11 + Triton 3.6）

- **全量校验**：CPU 边界穷举 `4096/4096 PASS`；GPU 36/36 单元校验全过（`rel_L2 ≤ 0.000207`，`max_row_L2 ≤ 0.000229`，远低于 `0.002 / 0.005` 门禁）；`compute-sanitizer --tool memcheck` 实测 `0 errors`。
- **L2 抖动归因与版本梯**（`E=60, top-4, K=2048, N=1408, FP16`，3 评测种子 × 5 轮中位数，Regime B）：
  - `T4096_balanced`：`v1 Static 37.6T` ≈ `v1 Tight 37.7T`（`1.00×`，直接证伪“空 CTA 是主因”）→ `v1 Persistent 72.6T`（**`1.94×`**）→ `v2 Persistent 90.9T`（`+25%`，逼近 `torch._grouped_mm 100.2T`）；`triton_tuned` 达 `146.8T`。
  - `T4096_hotspot`：`v1 Static 39.9T` → `v1 Persistent 64.5T`（**`1.62×`**，3/3 种子过关）→ `v2 Persistent 70.6T`（Regime C `1.696ms` 小幅领先 `torch._grouped_mm 1.719ms`）；`triton_tuned` 达 `127.7T`（Regime C `1.137ms`，快于补齐 `torch.bmm` `4.08×`）。
  - 小批量优势（`T32 / T512 hotspot`，Regime C）：手写 CUDA（`0.592 / 0.886 ms`）快于 `torch._grouped_mm`（`0.827 / 1.177 ms`，**`1.33–1.40×`**）。
- **诚实负结果与边界**：`T512_hotspot` 下 `v1 Persistent` 对 `Static` 的三评测种子中位加速比为 `1.1052× / 1.0910× / 1.0907×`，未全部跨过 `≥ 1.10×` 严格门禁，如实记为 `NEGATIVE_RESULT`；无锁频容器环境下 3780 条测量行中有 `9.9%` 出现 `CV > 5%` 频率抖动（数值误差 100% 通过）。完整审计见 `results/rtx4090_v2_full/report/summary_report.md`。

### 2.2 A100-PCIE-40GB（`sm_80`，40 MB L2）真实模型 `DeepSeek-V2-Lite` 26 层端到端替换

- **数值与生成零漂移**：替换全部 26 层 MoE（原生 `bf16`，显存 `32.54 GB`），在 `code / long_doc / math` 3 域各 Greedy Decode 48 步，4 后端 **`144/144（100.0%）` 逐 token 一致**（`cuda_v3_fused` step-0 logits max diff `0.375` < `torch._grouped_mm` `0.625`）。
- **端到端性能（CV `0.03%–0.68%`）**：

| 场景 | `hf_loop` | `torch._grouped_mm` | `triton_fused` | `cuda_v3_fused` | 相对 HF / `_grouped_mm` |
|---|---:|---:|---:|---:|---|
| **Decode `B=1`** (KV Cache) | `65.21 ms` (`15.3 tok/s`) | `20.83 ms` (`48.0`) | `14.39 ms` (`69.5`) | **`13.70 ms` (`73.0 tok/s`)** | **`4.76×` / `1.52×`** |
| **Decode `B=8`** (KV Cache) | `100.68 ms` (`79.5 tok/s`) | `33.72 ms` (`237.3`) | **`25.03 ms` (`319.6`)** | `26.06 ms` (`307.0`) | **`4.02×` / `1.35×`** |
| **Prefill `L=512`** TTFT | `200.07 ms` (MoE `91.8%`) | `84.92 ms` | **`58.66 ms`** (MoE `72.7%`) | `59.80 ms` (MoE `72.8%`) | **`3.41×` / `1.45×`** |
| **Prefill `L=2048`** TTFT | `266.11 ms` (MoE `81.9%`) | `138.68 ms` | **`132.56 ms`** (MLA `18.8%`) | `138.99 ms` (MLA `17.9%`) | **`2.01×` / `1.05×`** |

- **SwiGLU Epilogue 融合消融**（`E=64, top-6, K=2048, N=1408, bf16`）：相比未融合双核版，`cuda_v3_fused_swiglu` 在 `T=512 balanced` 降延迟 `5.6%`（`0.986→0.932 ms`，领先 `_grouped_mm` **`1.93×`**），在 `T=2048 hotspot` 降延迟 `8.3%`（`2.062→1.891 ms / 74.95 TFLOPS`，领先 `triton_fused 1.12×` 与 `_grouped_mm 1.24×`）。
- **`Qwen3-30B-A3B` 128 专家几何外推**（`E=128, top-8, K=2048, N=768, bf16`）：在 `T=32/512/2048 balanced` 及 `T=32/512 hotspot` 领先 `hf_loop` **`5.7×–19.8×`**、领先 `_grouped_mm` **`1.39×–3.19×`**；**诚实拐点**：`T=2048 hotspot` 极端热点下 CUTLASS 大 tile `_grouped_mm`（`1.40 ms / 110.4 TFLOPS`）反超 `triton_fused`（`1.69 ms`）与 `cuda_v3_fused`（`1.89 ms`）。
- **跨卡 L2 复验**（A100 `40 MB L2`，`E=60, T=4096, FP16`）：`v1 Static 43.18T ≈ v1 Tight 43.14T` → `v1 Persistent 62.08T (1.44×)` → `v2 Persistent 73.41T (1.70×)`，复现 4090 的调度规律。

完整端到端表与图表见 `results/a100_e2e/e2e_report.md` 及 `results/a100_e2e/01_*.png`–`03_*.png`。

### 2.3 A100 系统收口：全 26 层 `CUDA Graph`、`nsys` 启动坍缩与 `vLLM` 风格 `fused_moe` 拐点

- **全 26 层 `DeepSeek-V2-Lite` Decode `CUDA Graph`（HF `StaticCache`）**：`hf_loop`（`torch.nonzero` D2H 同步）与 PyTorch 2.11 原生 `torch._grouped_mm`（内部非固定 CPU-CUDA 拷贝）**均无法捕获进 CUDA Graph**；自研零 D2H 建表 + 固定 `SM×2` Persistent Grid 的 `triton_fused` 与 `cuda_v3_fused` **100% 捕获成功且 `Graph vs Eager` 逐位一致（`logits_max_abs_diff = 0.0`, `match = True`）**：
  - `B=1`：`triton_fused` `15.15 → 11.13 ms`（`89.9 tok/s`, **`1.36×`**），`cuda_v3_fused` `14.64 → 11.26 ms`（`88.8 tok/s`, **`1.30×`**），相对被迫停在 Eager 的 `torch._grouped_mm`（`22.22 ms`）扩大至 **`1.97×–2.00×`**，相对 `hf_loop`（`66.87 ms`）达 **`5.94×–6.01×`**。
  - `B=8`：`triton_fused` `19.90 → 16.41 ms`（`1.21×`），`cuda_v3_fused` `20.10 → 16.53 ms`（`1.22×`）。
- **`nsys` CUPTI 启动坍缩实证（`cuda_v3_fused` `B=1` 10 步）**：主机侧 launch 次数从 **`20,540` 次（`2,054` 次/token，主机 API 耗时 `45.94 ms`）** 坍缩为 **`10` 次 `cudaGraphLaunch`（主机 API `1.04 ms`，`44×` 下降）**；节点级追踪实测自研 `build_grouped_task_table` 仅占 `2.27 µs/层`（`0.5%`）。
- **单层对照 `vLLM` 风格块对齐 `fused_moe` 拐点**：在 `T ≤ 512`（`DeepSeek E=64` 与 `Qwen3 E=128`）下，自研 SwiGLU 寄存器内融合因省去 `[R, 2N]` HBM 读写全面领先 `1.07×–1.28×`；在 `T = 2048` 大批 Prefill 下，`W13=[W_gate;W_up]` 拼接 + `BN=128` 块对齐路径因避免双累加器寄存器受限反超 `1.25×–1.41×`。完整报告与图表见 `results/a100_closure/closure_report.md`、`04_cudagraph_and_nsys_launch.png`、`05_vllm_crossover_regime.png`。

## 3. 复现命令

```bash
# 1. 离线 CPU 边界穷举 (4096 组)
c++ -std=c++17 -O2 gemm/grouped/test_grouped_cpu_bounds.cpp -o /tmp/test_bounds && /tmp/test_bounds

# 2. 单卡全自动采样 + 校验 + memcheck + SASS (sm_89 或 sm_90)
bash scripts/grouped/run_oneshot.sh --arch sm_89 --out-dir results/run_sm89 --mode full

# 3. 真实 DeepSeek-V2-Lite 26 层端到端替换与路由 trace 采集 (需 >= 40GB GPU)
python3 scripts/e2e_moe/run_all_e2e_single_load.py \
  --model-path deepseek-ai/DeepSeek-V2-Lite \
  --out-dir results/a100_e2e
```
