# MoE Variable-Length Expert Grouped GEMM (CUDA `v1–v3` + Shared-Table Triton + `DeepSeek-V2-Lite` E2E)

Single-GPU variable-length Grouped GEMM for fine-grained Mixture-of-Experts (`E = 60 / 64 / 128`), built around a **zero-D2H GPU exclusive-scan task table** shared identically by hand-written CUDA Tensor Core kernels (`v1/v2/v3`) and Triton kernels, benchmarked across **Ampere A100-40GB (`sm_80`)**, **Ada RTX 4090 (`sm_89`)**, and **Hopper H100 NVL (`sm_90`)**.

## 1. Architecture & Version Ladder

| Component / Version | Core Mechanism | Bottleneck Addressed |
|---|---|---|
| `gemm_grouped_table.cuh` + `scan.inc` | Single-CTA GPU exclusive scan producing `(expert_id, row_start, valid_rows)` with tight tile upper bound $Q \le \lceil R/B_M \rceil + E - 1$ | Zero CPU–GPU sync (enables full-model `CUDA Graph`); eliminates padded `torch.bmm` compute waste (`52.5%–84.2%` on real routing traces) |
| **CUDA `v1`** (`gemm_grouped.cu`) | `64×64×32` 2-stage `cp.async` + `mma.sync.m16n8k16`; three identical inner-loop schedulers: `Static` / `Tight` / `Persistent` | Uses `Static ≈ Tight` to refute idle-CTA overhead; `Persistent` (`SM × 2` fixed grid) caps concurrent expert working set (`346 MB`) to prevent L2 thrashing |
| **CUDA `v2`** (`gemm_grouped_v2.cu`) | `64×128×32` 3-stage `cp.async` + single barrier + `half2` vectorized epilogue (`64/72 regs`, `BAR.SYNC 7→4`, `STG.E 96→48`, `0 spill`) | Halves `A` reload traffic along `K` and narrows gap to wide-tile library kernels |
| **CUDA `v3`** (`gemm_grouped_v3.cu`) | Templated `FP16/BF16`, arbitrary `E ≤ 1024, K%32==0, N%8==0`, adaptive `v3_small` / `v3_persistent`, plus **Fused Gate+Up+SwiGLU Epilogue** (`0 spill`) | Single input-tile load computing `Gate` and `Up` simultaneously with in-register `SiLU(gate) * up`, eliminating `[R, 2N]` HBM round-trips and one launch |
| **Shared-Table Triton** ([`triton-kernels/src/grouped_gemm/`](https://github.com/lyell0710/triton-kernels/tree/master/src/grouped_gemm)) | Consumes the exact same GPU task table (`triton_equal`, `triton_tuned`, `triton_fused_swiglu`) + pluggable 4-backend `FusedMoEBlock` | Fair apples-to-apples CUDA vs. Triton comparison under identical A/B/C timing regimes |

## 2. Cross-Generation Results & Honest Boundaries

### 2.1 3-Gen Scheduling Reversal (`E=60, top-4, K=2048, N=1408, FP16`, Regime B, 3 seeds × 5 rounds)

- **Verification:** `4096/4096` CPU boundary checks PASS; `36/36` GPU accuracy gates (`rel_L2 ≤ 2.1e-4`, `max_row_l2 ≤ 2.3e-4`); `compute-sanitizer --tool memcheck`: `0 errors`.
- **RTX 4090 (`sm_89`, `1.0 TB/s`, 72 MB L2):**
  - `T4096_balanced`: `v1 Static 37.6T` ≈ `v1 Tight 37.7T` (`1.00×`) → `v1 Persistent 72.6T` (**`1.94×`**) → `v2 Persistent 90.9T` (`+25%`, near `torch._grouped_mm 100.2T`); `triton_tuned` **`146.8T`**.
  - `T4096_hotspot`: `v1 Static 39.9T` → `v1 Persistent 64.5T` (**`1.62×`**, 3/3 seeds pass) → `v2 Persistent 70.6T` (Regime C `1.696 ms` beats `_grouped_mm 1.719 ms`); `triton_tuned` **`127.7T`** (`4.08×` vs. padded `bmm`).
  - Small-batch advantage (`T32 / T512 hotspot`, Regime C): CUDA (`0.592 / 0.886 ms`) beats `_grouped_mm` (`0.827 / 1.177 ms`, **`1.33–1.40×`**).
  - *Negative result:* `T512_hotspot` `v1 Persistent / Static` = `1.105× / 1.091× / 1.091×` (2/3 seeds below strict `≥ 1.10×` gate, logged as `NEGATIVE_RESULT`).
- **A100-PCIE-40GB (`sm_80`, `1.55 TB/s`, 40 MB L2):** Reproduces the exact L2-thrashing pattern (`T4096`: `v1 Static 43.2T ≈ Tight 43.1T → v1 Persistent 62.1T [1.44×] → v2 Persistent 73.4T [1.70×]`).
- **H100 NVL (`sm_90`, `3.4 TB/s` HBM3, 132 SMs):** Higher HBM3 bandwidth **reverses the CUDA scheduler winner**—`v1/v2 Static` (`97.2T / 126.0T`, tying `_grouped_mm` at `0.753 ms`) outperform `Persistent` (`0.81–0.83×`), while same-table **`triton_tuned`** hits **`250.9 TFLOPS` (`0.377 ms`) = `2.00×` PyTorch 2.14.1 `torch._grouped_mm`**. Fused `v3` SwiGLU (`E=64, bf16`) cuts latency **`25.5%–35.1%`** (`T=32/512/2048`), while at `T=2048` CUTLASS WGMMA `_grouped_mm` (`211–241T`) outperforms `mma.sync` `cuda_v3` (`133.5T`).

### 2.2 Real-Model 26-Layer `DeepSeek-V2-Lite` E2E & Full-Model `CUDA Graph`

- **Exactness (`bf16`, A100-40GB):** All 26 MoE layers replaced (`32.54 GB` VRAM); **`144/144 (100%)`** exact greedy token match across `code / long_doc / math` (48 steps each).
- **Eager End-to-End (A100-40GB, `CV 0.03%–0.68%`):**

| Workload | `hf_loop` | `torch._grouped_mm` | `triton_fused` | `cuda_v3_fused` | vs. HF / `_grouped_mm` |
|---|---:|---:|---:|---:|---|
| **Decode `B=1`** (KV Cache) | `65.21 ms` (`15.3 tok/s`) | `20.83 ms` (`48.0`) | `14.39 ms` (`69.5`) | **`13.70 ms` (`73.0 tok/s`)** | **`4.76×` / `1.52×`** |
| **Decode `B=8`** (KV Cache) | `100.68 ms` (`79.5 tok/s`) | `33.72 ms` (`237.3`) | **`25.03 ms` (`319.6`)** | `26.06 ms` (`307.0`) | **`4.02×` / `1.35×`** |
| **Prefill `L=512`** TTFT | `200.07 ms` (MoE `91.8%`) | `84.92 ms` | **`58.66 ms`** (MoE `72.7%`) | `59.80 ms` (MoE `72.8%`) | **`3.41×` / `1.45×`** |
| **Prefill `L=2048`** TTFT | `266.11 ms` (MoE `81.9%`) | `138.68 ms` | **`132.56 ms`** (MLA `18.8%`) | `138.99 ms` (MLA `17.9%`) | **`2.01×` / `1.05×`** |

- **Full-Model Decode `CUDA Graph` (`StaticCache`):**
  - On A100 (`PyTorch 2.11`), `hf_loop` (`torch.nonzero` D2H) and `torch._grouped_mm` (unpinned CPU-CUDA copy) **fail capture**; zero-D2H `triton_fused` (`B=1: 15.15 → 11.13 ms, 89.9 tok/s, 1.36×`) and `cuda_v3_fused` (`B=1: 14.64 → 11.26 ms, 1.30×`) capture bit-exactly (`logits_max_abs_diff = 0.0`), widening speedup to **`1.97–2.00×`** vs. Eager `_grouped_mm` (`22.22 ms`).
  - `nsys` CUPTI (`B=1`, 10 steps) confirms host launches collapse **`20,540 → 10`** (`45.94 → 1.04 ms` API time, **`44×`**); `build_grouped_task_table` takes `2.27 µs/layer` (`0.5%`).
  - On H100 (`PyTorch 2.14.1+cu132`), `_grouped_mm` graph capture is fixed (`5.84 → 2.60 ms` @ `B=1`), with `triton_fused` (`2.47 ms` @ `B=1` / `7.86 ms` @ `B=8`) and `cuda_v3_fused` (`2.55 ms` @ `B=1`) remaining ahead.
- **`vLLM`-Aligned `fused_moe` Crossover (`E=64` & `E=128`):** Self-written SwiGLU fusion wins **`T ≤ 512`** by **`1.07–1.28×`**; at **`T = 2048`**, packed `W13 = [W_gate; W_up]` + `BN=128` + direct gather wins by **`1.25–1.41×`**.

## 3. Reproduction

```bash
# 1. Offline CPU exhaustive boundary tests (4,096 cases)
c++ -std=c++17 -O2 gemm/grouped/test_grouped_cpu_bounds.cpp -o /tmp/test_bounds && /tmp/test_bounds

# 2. Full single-GPU matrix + correctness + memcheck + SASS (sm_80 / sm_89 / sm_90)
bash scripts/grouped/run_oneshot.sh --arch sm_89 --out-dir results/run_sm89 --mode full

# 3. Real DeepSeek-V2-Lite 26L drop-in & CUDA Graph benchmarks (requires >= 40GB GPU)
python3 scripts/e2e_moe/run_all_e2e_single_load.py --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/a100_e2e
python3 scripts/e2e_moe/bench_cudagraph_and_vllm.py --from-config --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/a100_closure
```
