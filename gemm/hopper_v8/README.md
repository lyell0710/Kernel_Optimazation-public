# Hopper Native Heavy GEMM (`sm_90a` WGMMA + 2D TMA Load/Store + Warp Specialization)

This module closes the architectural throughput gap left by legacy `mma.sync` (`v6`, `35.9%–45.4%` of `cuBLAS` on H100) and narrow `m64n8k16` WGMMA (`v7`, `8.7%`). Using pure CUDA and inline `sm_90a` PTX (zero CUTLASS runtime dependency), we construct a **5-stage single-variable ladder (`v8a → v8e`)** verified on **NVIDIA H100 NVL (94 GB, `sm_90a`, CUDA 13.2)**:
- **Correctness & Safety:** `rel_L2 = 0.0` against FP32 GPU & CPU FP64 cross-checks, `0 bytes spill` (`STL=0, LDL=0`) across every stage.
- **Performance:** Matches live `cuBLAS` under 400W sustained steady-state (**`99.4% / 100.8% / 101.2%`** at `2048³ / 4096³ / 8192³`, `CV ≤ 3%`) and reaches **`486.5 TFLOPS (90.6%)`** at unthrottled boost clocks.

## 1. Single-Variable Evolution Ladder (NVIDIA H100 NVL, FP16 in / FP32 accum)

| Version | Single Variable Added | `2048³` (vs cuBLAS) | `4096³` (vs cuBLAS) | `8192³` (vs cuBLAS) | Verified SASS & Hardware Mechanism |
|---|---|---:|---:|---:|---|
| Legacy `v6` (control) | `sm_90` `mma.sync` `128×128×32` | — | `221.7–225.5T` (`45.4%`) | — | Same-card `HMMA` reference |
| **`v8a`** (`gemm_v8a_wgmma_largeN.cu`) | Large-N `sm_90a` `WGMMA` (`m64n128/256k16`) + 128B swizzle + 3-stage `cp.async` | `261.2T` (`51.8%`) | `257.5T` (`51.7%`) | `243.5T` (`60.5%`) | Clears Gate-1 (`>35.9%`); `HGMMA` + `LDGSTS`, `0 spill` |
| **`v8b`** (`gemm_v8b_tma_ws.cu`) | + 2D TMA Load + `mbarrier` + 1P/2C Warp Spec (`128×128×64`, 4-stage) | `390.7T` (`85.3%`) | `372.8T` (`95.4%`) | `279.8T` (`68.8%`) | `UTMALDG.2D` ×2 + `ELECT`; exposes `8192³` L2 thrashing cliff |
| **`v8c`** (`gemm_v8c_swizzle.cu`) | + **2D L2 Tile Swizzle (`GROUP_M=8` snake)** + `CU_TENSOR_MAP_L2_PROMOTION_L2_128B` | `386.4T` (`84.3%`) | `371.3T` (`94.4%`) | **`359.8T` (`90.0%`)** | **`+28.1%`** single-variable gain on `8192³` (60 MB L2 reuse) |
| **`v8d`** (`gemm_v8d_128x256_4s.cu`) | + **Wide `128×256×64` tile** (`m64n256k16` × 2 consumer WGs, 4-stage `192 KB` SMEM) | `386.3T` (`82.5%`) | `375.5T` (`93.5%`) | **`386.6T` (`96.3%`)** | Matches `cuBLAS` `128x256_64x4` geometry; `154 regs, 0 spill` |
| **`v8e`** (`gemm_v8e_tmastore.cu`) | + **2D TMA Store Epilogue (`UTMASTG.2D` ×4)** + HW `scale_d=0` (`RZ,!UPT`) | **`447.8T` (`99.4%`)** | **`393.3T` (`100.8%`)** | **`405.0T` (`101.2%`)** | Zero-overhead accumulator init; all 3 sizes `CV ≤ 3%` |

## 2. Transparent 400W Power-Cap & Dual-Regime Attribution

- **400W Sustained Power Wall:** `results/h100_final/h100_boost_and_fp8/power_trace_v8d.csv` (250 ms polling) shows sustained dense FP16 GEMM hitting `403.1 W` (`sw_power_cap=Active`), reducing SM clocks from `1785 MHz` to `855–945 MHz`. Across 6,140 iterations at `4096³`, `nsys` records **`v8e` mean `329.5 µs` vs. `cuBLAS` (`nvjet_sm90_hsh_128x256_64x4_2x1_v_bz_coopA_TNN`) `328.0 µs` (`99.5%`)**.
- **Unthrottled Boost Regime:** In `nsys` minimum-latency bursts, `v8e` reaches **`486.5 TFLOPS` (`282.5 µs` vs. `cuBLAS 255.9 µs / 537.0T` = `90.6%`)**. Cooled single-burst roofline anchors at `8192³`: `FP16 480.3T` / `BF16 520.1T` / `FP8 e4m3 867.0T` (`1.81×`).

## 3. Reproduction

```bash
# Offline host-side descriptor encoding & boundary unit tests (any CPU)
c++ -std=c++17 -O2 gemm/hopper_v8/test_hopper_v8_host.cpp -o /tmp/test_v8 && /tmp/test_v8

# Full H100 (sm_90a) build + verification + 5-round benchmarks + SASS + nsys
cd gemm/hopper_v8 && bash run_hopper_v8.sh --mode full --max-hours 2
```
