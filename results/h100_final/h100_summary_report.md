# H100 NVL Final Closure Report: Hopper v8a→v8e + 3-Gen MoE Grouped GEMM Cross-Arch Audit

- **GPU**: `NVIDIA H100 NVL` (`95,830 MiB`, `132 SMs`, `60 MB L2`, `3.4 TB/s HBM3`, `400 W` TDP, Driver `620.70.06`)
- **Software**: CUDA `13.2.86` (`sm_90a`), GCC `13.3.0`, CMake `3.28.3`, PyTorch `2.14.1+cu132`, Triton `3.8.0`

## 1. Hopper v8 Dense GEMM Ladder (FP16 I/O, FP32 Accum, `0 bytes spill`, `rel_L2 = 0.0`)

| Version | Single-Variable Change | `2048³` (TFLOPS / % cuBLAS) | `4096³` (TFLOPS / % cuBLAS) | `8192³` (TFLOPS / % cuBLAS) | SASS Verification |
|---|---|---:|---:|---:|---|
| Legacy `v6` (same GPU) | `sm_90` `mma.sync` 128×128 | — | `225.5T` (`45.4%`) | — | `HMMA` |
| `v8a_wgmma_largeN` | `sm_90a` `m64n128/256k16` + 128B swizzle + `cp.async` | `261.2T` (`51.8%`) | `257.5T` (`51.7%`) | `243.5T` (`60.5%`) | `HGMMA:16, LDGSTS:168, spill:0` |
| `v8b_tma_ws` | + TMA Load + `mbarrier` + 1P/2C WS (`128×128×64`, 4s) | `390.7T` (`85.3%`) | `372.8T` (`95.4%`) | `279.8T` (`68.8%`) | `HGMMA:4, UTMALDG:2, spill:0` |
| `v8c_swizzle` | + 2D L2 Swizzle (`GROUP_M=8`) + `L2_PROMO_128B` | `386.4T` (`84.3%`) | `371.3T` (`94.4%`) | `359.8T` (`90.0%`) | `8192³ +28.1%` L2 recovery |
| `v8d_128x256_4s` | + Wide `128×256×64` (`m64n256k16`, 4s, 192KB SMEM) | `386.3T` (`82.5%`) | `375.5T` (`93.5%`) | `386.6T` (`96.3%`) | `HGMMA.64x256x16:4, UTMALDG:3, 154 regs` |
| **`v8e_tmastore`** | **+ TMA 2D Store (`UTMASTG.2D`) + HW `scale_d=0`** | **`447.8T` (`99.4%`)** | **`393.3T` (`100.8%`)** | **`405.0T` (`101.2%`)** | **`HGMMA:8, UTMA:11 (LDG+STG), spill:0, CV≤3%`** |

- **`nsys` 6,140-run audit (`4096³`)**: `v8e` Avg `329.5 µs` vs `cuBLAS (nvjet_sm90_hsh_128x256_64x4_2x1_v_bz_coopA_TNN)` Avg `328.0 µs` (**`99.5%`**); unthrottled boost Min `282.5 µs (486.5 TFLOPS)` vs `cuBLAS 255.9 µs (537.0 TFLOPS)` (**`90.6%`**).
- **400W Power Cap Trace (`power_trace_v8d.csv`)**: Sustained dense TC workload saturates the 400W NVL TDP (`403.1 W`, `sw_power_cap=Active`), throttling SM clock from `1785 MHz` to `855–945 MHz`.
- **Unthrottled Boost FP8 Roofline (`h100_boost_fp8_roofline.csv`, `8192³`, `1785 MHz`)**: `FP16 480.3T` / `BF16 520.1T` / `FP8 e4m3 (_scaled_mm) 867.0T` (`1.81×`).

## 2. 3-Generation MoE Grouped GEMM Cross-Architecture Reversal (`E=60, T=4096 hotspot, Regime B`)

- **A100-40GB (`sm_80`, `40MB L2`, `1.55 TB/s`)**: `v1 Static 43.4T` → `v1 Persistent 64.1T` (**`1.48×`**) → `v2 Persistent 76.4T`.
- **RTX 4090 (`sm_89`, `72MB L2`, `1.00 TB/s`)**: `v1 Static 39.9T` → `v1 Persistent 64.5T` (**`1.62×`**, `1.94×` balanced) → `v2 Persistent 70.6T`; `triton_tuned 127.7T`.
- **H100 NVL (`sm_90`, `60MB L2`, `3.40 TB/s`, `memcheck 0 errors`)**: **Direction reverses** — `v1 Static 97.2T` / `v2 Static 126.0T` (`0.750ms`, ties `torch._grouped_mm 0.753ms`) beat `v1 Persistent 79.2T` / `v2 Persistent 104.7T` (`0.81–0.83×`) because `3.4 TB/s` HBM3 absorbs weight traffic and exposes fixed-grid occupancy/tail limits on `132 SMs`; same-table **`triton_tuned` hits `250.9 TFLOPS (0.377ms)`**, beating PyTorch 2.14.1 `torch._grouped_mm` by **`2.00×`**.

## 3. H100 `v3` SwiGLU Fusion Ablation & PyTorch 2.14.1 CUDA Graph (`E=64, bf16`)

- **SwiGLU Epilogue Fusion**: `T=32 hotspot` `-25.5%` (`0.384→0.286ms`, beats `_grouped_mm 0.305ms`), `T=512 hotspot` **`-35.1%`** (`0.662→0.429ms`), `T=2048 balanced` `-24.6%` (`1.409→1.062ms / 133.5T`); honest boundary: at `T=2048`, CUTLASS SM90 WGMMA `_grouped_mm` (`211–241T`) outperforms `mma.sync` `cuda_v3`, directly connecting Track 1 (`Hopper v8e`) to next-gen Hopper MoE.
- **26-Layer MoE Stack CUDA Graph (PyTorch `2.14.1+cu132`)**: PyTorch 2.14.1 fixes `torch._grouped_mm` graph capture (`B=1: 5.84→2.60ms`), while self-written `triton_fused` (`2.47ms` @ B1 / `7.86ms` @ B8) and `cuda_v3_fused` (`2.55ms` @ B1, `rel_L2 = 0.0`) remain fastest; `hf_loop` still fails graph capture.
