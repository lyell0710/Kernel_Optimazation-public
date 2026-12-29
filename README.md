<div align="center">

# Kernel Optimization

**Hopper `sm_90a` WGMMA + 2D TMA GEMM (`v8a → v8e`) & 3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`)**

[![CI](https://github.com/lyell0710/Kernel_Optimazation-public/actions/workflows/ci.yml/badge.svg)](https://github.com/lyell0710/Kernel_Optimazation-public/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-0969DA)](https://github.com/lyell0710/Kernel_Optimazation-public/releases/tag/v1.0.0)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2013.2-76B900?logo=nvidia&logoColor=white)
![Arch](https://img.shields.io/badge/Arch-sm__80%20%7C%20sm__89%20%7C%20sm__90a-0B5FFF)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

[Highlights](#highlights) · [Hopper `sm_90a` GEMM](#1-hopper-native-sm_90a-gemm-gemmhopper_v8) · [3-Gen MoE Grouped GEMM](#2-3-gen-variable-length-moe-grouped-gemm--e2e-closure-gemmgrouped) · [Visual Showcase](#visual-showcase) · [Reproduction](#repository-layout--quick-reproduction)

</div>

Hand-written CUDA & inline `sm_90a` PTX heavy kernels across **Ampere A100-40GB**, **Ada RTX 4090**, and **Hopper H100 NVL**—every kernel passes `0 bytes spill`, full-element reference verification (`rel_L2`), `compute-sanitizer memcheck` (`0 errors`), and paired live library baselines (`cuBLAS`, `torch._grouped_mm`, `vLLM`-aligned `fused_moe`).

---

## Highlights

| Module | Architecture & Mechanism | Headline Verified Result | Entry Point |
|---|---|---|---|
| **Hopper `sm_90a` GEMM (`v8a → v8e`)** | Ada `mma.sync` (`91.6%` cuBLAS on 4090) → native `sm_90a` PTX: `WGMMA m64n256k16`, 2D TMA Load/Store (`UTMALDG`/`UTMASTG`), 4-stage `mbarrier`, 1P/2C Warp Spec, 2D L2 Swizzle (`GROUP_M=8`), HW `scale_d=0` | **`99.4% / 100.8% / 101.2%`** of live `cuBLAS` on H100 NVL (400W sustained steady-state; `nsys` 6,140-run mean **`99.5%`**); **`486.5 TFLOPS (90.6%)`** unthrottled boost; `8192³` L2 swizzle **`+28.1%`**; `0 spill`, `rel_L2 = 0` | [`gemm/hopper_v8/`](gemm/hopper_v8/README.md) |
| **3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`)** | Zero-D2H GPU exclusive-scan task table ($Q \le \lceil R/B_M \rceil + E - 1$), `Static / Tight / Persistent` schedulers, & register-fused Gate/Up SwiGLU epilogue | `Static ≈ Tight` refutes idle-CTA overhead; **3-gen reversal**: `Persistent` beats `Static` **`1.44–1.94×`** on A100/4090 (L2 thrashing), flipping back to `Static` on H100 (`3.4 TB/s` HBM3); fused SwiGLU cuts H100 latency **`25.5%–35.1%`** (`memcheck 0 errors`) | [`gemm/grouped/`](gemm/grouped/README.md) |
| **26-Layer `DeepSeek-V2-Lite` E2E & `CUDA Graph`** | Real 26-layer `bf16` drop-in (`4` pluggable backends), full-model decode `CUDA Graph` (`StaticCache`), `nsys` CUPTI trace, & `vLLM`-style `fused_moe` crossover | **`144/144`** exact greedy match; Decode `B=1` **`4.76×`** vs. HF; full-model `CUDA Graph` **`diff = 0.0`**, host launches **`20,540 → 10` (`44×` collapse)**, `B=1` **`11.13 ms`** (**`2.00×`** vs. non-capturable PyTorch 2.11 `_grouped_mm`); wins `vLLM` ref **`1.07–1.28×`** at `T ≤ 512` | [`scripts/e2e_moe/`](scripts/e2e_moe/) |

---

## 1. Hopper Native `sm_90a` GEMM (`gemm/hopper_v8/`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="showcase/diagrams/hopper_v8_pipeline_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="showcase/diagrams/hopper_v8_pipeline_light.svg">
    <img alt="Hopper sm_90a 1P/2C Warp-Specialized TMA Load/Store and WGMMA Pipeline" src="showcase/diagrams/hopper_v8_pipeline_light.svg" width="100%">
  </picture>
</p>

Single-variable evolution on **NVIDIA H100 NVL (CUDA 13.2, FP16 in / FP32 accum)** from the Ada `mma.sync` baseline (`gemm/src/gemm_v6.cu`, `91.6%` on RTX 4090 / `45.4%` on H100):

| Stage | Single Variable Added | `2048³` | `4096³` | `8192³` | SASS / Profile |
|---|---|---:|---:|---:|---|
| `v6` (control) | `sm_90` `mma.sync` `128×128×32` | — | `225.5T` (`45.4%`) | — | `HMMA` baseline |
| **`v8a`** | Large-N `WGMMA` (`m64n128/256k16`) + 128B swizzle + 3s `cp.async` | `261.2T` (`51.8%`) | `257.5T` (`51.7%`) | `243.5T` (`60.5%`) | `HGMMA`, `0 spill` |
| **`v8b`** | + 2D TMA Load + `mbarrier` + 1P/2C Warp Spec (`128×128×64`, 4s) | `390.7T` (`85.3%`) | `372.8T` (`95.4%`) | `279.8T` (`68.8%`) | Exposes `8192³` L2 cliff |
| **`v8c`** | + 2D L2 Tile Swizzle (`GROUP_M=8`) + `L2_PROMOTION_128B` | `386.4T` (`84.3%`) | `371.3T` (`94.4%`) | **`359.8T` (`90.0%`)** | **`+28.1%`** on `8192³` |
| **`v8d`** | + Wide `128×256×64` tile (`m64n256k16` × 2 WGs, `192 KB` SMEM) | `386.3T` (`82.5%`) | `375.5T` (`93.5%`) | **`386.6T` (`96.3%`)** | `154 regs`, `0 spill` |
| **`v8e`** | + 2D TMA Store (`UTMASTG.2D` ×4) + HW `scale_d=0` (`RZ,!UPT`) | **`447.8T` (`99.4%`)** | **`393.3T` (`100.8%`)** | **`405.0T` (`101.2%`)** | `rel_L2 = 0`, `CV ≤ 3%` |

- **400W Power-Cap Attribution:** Sustained dense FP16 hits H100 NVL's `403.1 W` cap ([`power_trace_v8d.csv`](results/h100_final/h100_boost_and_fp8/power_trace_v8d.csv), `1785 → 855–945 MHz`), where `nsys` (6,140 runs at `4096³`) measures `v8e` `329.5 µs` vs. `cuBLAS` `328.0 µs` (**`99.5%`**). At unthrottled boost clocks (`nsys` min), `v8e` achieves **`486.5 TFLOPS` vs. `537.0 TFLOPS` (`90.6%`)**.

---

## 2. 3-Gen Variable-Length MoE Grouped GEMM & E2E Closure (`gemm/grouped/`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="showcase/diagrams/moe_zero_d2h_arch_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="showcase/diagrams/moe_zero_d2h_arch_light.svg">
    <img alt="Zero-D2H GPU Exclusive-Scan Task Table and 3-Generation MoE Grouped GEMM Architecture" src="showcase/diagrams/moe_zero_d2h_arch_light.svg" width="100%">
  </picture>
</p>

- **Zero-D2H GPU Task Table:** Single-CTA exclusive scan builds `(expert_id, row_start, valid_rows)` strictly on GPU with $Q \le \lceil R/B_M \rceil + E - 1$ (`4096/4096` CPU boundary checks PASS), shared across CUDA `v1–v3` and [`triton-kernels`](https://github.com/lyell0710/triton-kernels).
- **3-Gen Scheduling Reversal (`E=60, T=4096 hotspot`, Regime B):** `Static ≈ Tight` (`1.00×`) refutes idle-CTA overhead. On **A100 (`1.55 TB/s`)** & **RTX 4090 (`1.0 TB/s`)**, `Persistent` (`SM × 2` cap) suppresses L2 weight thrashing and wins **`1.44–1.94×`**; on **H100 NVL (`3.4 TB/s` HBM3)**, `Static` (`126.0T`) flips ahead of `Persistent`, while shared-table Triton reaches **`250.9 TFLOPS` (`2.00×` PyTorch 2.14.1 `torch._grouped_mm`)**.
- **Register-Fused SwiGLU (`v3`) & Full-Model `CUDA Graph`:** In-register `Gate + Up + SwiGLU` cuts H100 latency **`25.5%–35.1%`** (`memcheck 0 errors`). On 26-layer `DeepSeek-V2-Lite` (`144/144` exact match), zero-D2H capture enables bit-exact `CUDA Graph` (`diff = 0.0`, `nsys` `20,540 → 10` launches / `44×` collapse, `B=1` `11.13 ms`) where `hf_loop` and PyTorch 2.11 `_grouped_mm` fail capture. Honest boundary: wins `vLLM`-aligned `fused_moe` **`1.07–1.28×` at `T ≤ 512`**, yields `1.25–1.41×` at `T = 2048` prefill.

---

## Visual Showcase

| Hopper `sm_90a` GEMM (`v8a → v8e` vs. live `cuBLAS`, 400W Steady vs. Boost) |
|---|
| ![Hopper v8 Evolution Ladder](showcase/01_hopper_v8_evolution_ladder.png) |

| 3-Gen MoE Scheduling Reversal (Ampere A100 → Ada RTX 4090 → Hopper H100 NVL) |
|---|
| ![MoE 3-Gen Reversal](showcase/02_moe_3gen_crossgen_reversal.png) |

| 26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph` (`diff = 0.0`, `44×` Host Launch Collapse) |
|---|
| ![DeepSeek-V2-Lite CUDA Graph](showcase/03_deepseek26_cudagraph_nsys.png) |

| `vLLM`-Aligned `fused_moe` Crossover (`T ≤ 512` SwiGLU Fusion Win vs. `T = 2048` Packed `W13` Reversal) |
|---|
| ![vLLM Crossover](showcase/04_vllm_fused_moe_crossover.png) |

---

## Repository Layout & Quick Reproduction

```text
├── .github/workflows/ci.yml  # Automated CPU host tests, py_compile, CSV & hygiene checks
├── showcase/                 # Dual-theme vector SVGs + 4 HD benchmark figures
├── gemm/
│   ├── hopper_v8/            # Hopper sm_90a PTX GEMM (v8a–v8e) + host tests + H100 runner
│   ├── grouped/              # MoE Grouped GEMM CUDA v1–v3 + GPU scan table + CPU/GPU tests
│   ├── grouped_contract/     # Shared ABI & JSON schema (CUDA <-> Triton)
│   └── src/                  # Ada mma.sync GEMM baseline (v5–v6 + cuBLAS, 91.6% live cuBLAS on 4090)
├── scripts/
│   ├── grouped/              # Cross-gen MoE benchmark runner & attribution plotter
│   └── e2e_moe/              # 26-layer DeepSeek-V2-Lite drop-in, CUDA Graph & vLLM crossover
└── results/                  # Frozen CSVs, power traces & reports (h100_final / a100_closure / a100_e2e / rtx4090_v2_full / ada_gemm_v6)
```

```bash
# 1. Offline CPU verification (no GPU required — runs in CI)
c++ -std=c++17 -O2 gemm/hopper_v8/test_hopper_v8_host.cpp -o /tmp/test_v8 && /tmp/test_v8
c++ -std=c++17 -O2 gemm/grouped/test_grouped_cpu_bounds.cpp -o /tmp/test_moe && /tmp/test_moe

# 2. Hopper sm_90a GEMM ladder (H100 + CUDA >= 12.4)
cd gemm/hopper_v8 && bash run_hopper_v8.sh --mode full --max-hours 2

# 3. 3-Gen MoE Grouped GEMM + memcheck + SASS (sm_80 / sm_89 / sm_90)
bash scripts/grouped/run_oneshot.sh --arch sm_90 --out-dir results/run_sm90 --mode full

# 4. DeepSeek-V2-Lite 26L E2E + CUDA Graph + vLLM crossover (>= 40GB GPU)
python3 scripts/e2e_moe/run_all_e2e_single_load.py --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/run_e2e
python3 scripts/e2e_moe/bench_cudagraph_and_vllm.py --from-config --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/run_cg
```

**Companion Repo:** [**triton-kernels**](https://github.com/lyell0710/triton-kernels) — Shared-table Triton Fused MoE (`250.9 TFLOPS` on H100), FlashAttention-2 fwd/bwd (`87%/91.2%`), and 3-stage pipelined GEMM (`159.4 TFLOPS`).
