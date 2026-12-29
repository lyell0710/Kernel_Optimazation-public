# Kernel Optimization — Hopper `sm_90a` GEMM, 3-Gen MoE Grouped GEMM & CUDA Kernel Ladders

![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2013.2-76B900?logo=nvidia&logoColor=white)
![Architectures](https://img.shields.io/badge/Arch-sm__80%20%7C%20sm__89%20%7C%20sm__90a-0B5FFF)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%202.14-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

Hand-written CUDA & inline PTX GPU kernels engineered with single-variable ablation ladders, strict numerical & memory safety gates (`0 bytes spill`, `rel_L2`, `compute-sanitizer memcheck`), and paired live baselines across **three NVIDIA GPU generations** (**Ampere A100-40GB** · **Ada RTX 4090** · **Hopper H100 NVL**).

---

## Executive Highlights (Resume-to-Evidence Map)

| Track | Scope & Hardware | Headline Verified Result | Code & Frozen Evidence |
|---|---|---|---|
| **1. Hopper Native GEMM (`v8a → v8e`)** | Pure CUDA + `sm_90a` PTX (`WGMMA m64n256k16`, 2D TMA Load/Store, 4-stage `mbarrier`, 1P/2C Warp Spec, 2D L2 Swizzle) on **H100 NVL** | **`99.4% / 100.8% / 101.2%`** of live `cuBLAS` at `2048³ / 4096³ / 8192³` (400W steady-state; `nsys` 6,140-run mean **`99.5%`**); **`486.5 TFLOPS (90.6%)`** unthrottled boost; `0 spill`, `rel_L2 = 0.0` | [`gemm/hopper_v8/`](gemm/hopper_v8/README.md) · [`results/h100_final/`](results/h100_final/hopper_v8/results.csv) |
| **2. 3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`)** | Zero-D2H GPU exclusive-scan task table + `Static / Tight / Persistent` + register-fused Gate/Up SwiGLU across **A100 / RTX 4090 / H100 NVL** | `Static ≈ Tight` refutes idle-CTA overhead; **3-gen scheduling reversal** (`Persistent` wins **`1.44–1.94×`** on A100/4090 via L2 stabilization, flips to `Static` on H100 `3.4 TB/s` HBM3); fused SwiGLU cuts H100 latency **`25–35%`**; shared-table Triton hits **`250.9 TFLOPS (2.00×`** `torch._grouped_mm`) | [`gemm/grouped/`](gemm/grouped/README.md) · [`results/h100_final/`](results/h100_final/h100_moe_sm90/results.csv) |
| **3. 26-Layer `DeepSeek-V2-Lite` E2E + Full-Model `CUDA Graph`** | Real 26-layer MoE drop-in (`bf16`), full-model decode `CUDA Graph` (`StaticCache`), `nsys` CUPTI trace, & `vLLM`-aligned `fused_moe` crossover | **`144/144`** exact greedy token match; Decode `B=1` **`4.76×`** vs HF eager; full-model `CUDA Graph` **`logits diff = 0.0`**, host launches **`20,540 → 10` (`44×` collapse)**, `B=1` **`11.13 ms`** (**`2.00×`** over non-capturable PyTorch 2.11 `_grouped_mm`); wins `vLLM` ref **`1.07–1.28×`** at `T ≤ 512`, reverses at `T = 2048` | [`scripts/e2e_moe/`](scripts/e2e_moe/) · [`results/a100_closure/`](results/a100_closure/cudagraph_bench.csv) |
| **4. Foundational 10-Operator Ladders & Ada → Hopper Calibration** | `gemm (v0→v6)` + 9 standalone operators in [`operators/`](operators/README.md) | Ada `v6` GEMM **`91.6%`** of live `cuBLAS` (`140.5 TFLOPS`); W8A8 prefill **`2.17×`** / decode **`1.97×`**; HBM-bound fused elementwise hits **`90–92%`** peak bandwidth; quantifies Ada `wmma` FA2 tax (**`28%`**) and 3 Ada→Hopper flips | [`operators/`](operators/README.md) · [`gemm/src/`](gemm/src/) |

---

## Visual Showcase

> Full curated gallery with figure-by-figure notes: [`showcase/README.md`](showcase/README.md)

| Hopper `sm_90a` GEMM (`v8a → v8e` vs. live `cuBLAS`) | 3-Gen MoE Scheduling Reversal (A100 → 4090 → H100) |
|---|---|
| ![Hopper v8 Evolution Ladder](showcase/01_hopper_v8_evolution_ladder.png) | ![MoE 3-Gen Cross-Gen Scheduling Reversal](showcase/02_moe_3gen_crossgen_reversal.png) |

| 26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph` & `nsys` `44×` Collapse | `vLLM`-Aligned `fused_moe` Crossover (`T ≤ 512` vs. `T = 2048`) |
|---|---|
| ![CUDA Graph and nsys Launch Collapse](showcase/03_deepseek26_cudagraph_nsys.png) | ![vLLM Fused MoE Crossover Regime](showcase/04_vllm_fused_moe_crossover.png) |

---

## Track 1: Hopper Native Heavy GEMM (`sm_90a`, `v8a → v8e`)

Porting Ada `mma.sync` kernels (`v6`) to Hopper leaves >55% of Tensor Core throughput on the table, while naively swapping in narrow `m64n8k16` WGMMA (`v7`) regresses to `8.7%` of `cuBLAS`. [`gemm/hopper_v8/`](gemm/hopper_v8/README.md) closes the entire gap via a **five-stage single-variable evolution ladder** in pure CUDA + inline `sm_90a` PTX (zero CUTLASS runtime dependency).

### Single-Variable Evolution on NVIDIA H100 NVL (`sm_90a`, CUDA 13.2, FP16 in / FP32 accum)

| Version | Single Variable Added | `2048³` (vs live cuBLAS) | `4096³` (vs live cuBLAS) | `8192³` (vs live cuBLAS) | Verified SASS & Register Profile |
|---|---|---:|---:|---:|---|
| Legacy `v6` (control) | `sm_90` `mma.sync` `128×128×32` | — | `221.7–225.5T` (`45.4%`) | — | `HMMA` same-card baseline |
| **`v8a`** ([`gemm_v8a_wgmma_largeN.cu`](gemm/hopper_v8/gemm_v8a_wgmma_largeN.cu)) | Large-N `WGMMA` (`m64n128/256k16`) + 128B swizzle + 3-stage `cp.async` | `261.2T` (`51.8%`) | `257.5T` (`51.7%`) | `243.5T` (`60.5%`) | `HGMMA` + `LDGSTS`, `0 spill` |
| **`v8b`** ([`gemm_v8b_tma_ws.cu`](gemm/hopper_v8/gemm_v8b_tma_ws.cu)) | + 2D TMA Load (`UTMALDG.2D`) + `mbarrier` + 1P/2C Warp Spec (`128×128×64`, 4s) | `390.7T` (`85.3%`) | `372.8T` (`95.4%`) | `279.8T` (`68.8%`) | Exposes `8192³` linear-order L2 thrashing cliff |
| **`v8c`** ([`gemm_v8c_swizzle.cu`](gemm/hopper_v8/gemm_v8c_swizzle.cu)) | + 2D L2 Tile Swizzle (`GROUP_M=8` snake) + `L2_PROMOTION_128B` | `386.4T` (`84.3%`) | `371.3T` (`94.4%`) | **`359.8T` (`90.0%`)** | **`+28.1%`** single-variable jump on `8192³` |
| **`v8d`** ([`gemm_v8d_128x256_4s.cu`](gemm/hopper_v8/gemm_v8d_128x256_4s.cu)) | + Wide `128×256×64` tile (`m64n256k16` × 2 consumer WGs, `192 KB` SMEM) | `386.3T` (`82.5%`) | `375.5T` (`93.5%`) | **`386.6T` (`96.3%`)** | Halves `A` traffic; `154 regs`, `0 spill` |
| **`v8e`** ([`gemm_v8e_tmastore.cu`](gemm/hopper_v8/gemm_v8e_tmastore.cu)) | + 2D TMA Store epilogue (`UTMASTG.2D` ×4) + HW `scale_d=0` (`RZ,!UPT`) | **`447.8T` (`99.4%`)** | **`393.3T` (`100.8%`)** | **`405.0T` (`101.2%`)** | `rel_L2 = 0.0`, `0 spill`, all 3 sizes `CV ≤ 3%` |

- **Transparent 400W Power-Cap Attribution:** Telemetry ([`power_trace_v8d.csv`](results/h100_final/h100_boost_and_fp8/power_trace_v8d.csv)) confirms sustained dense FP16 hits H100 NVL's `403.1 W` power cap (`sw_power_cap=Active`, SM clocks `1785 → 855–945 MHz`). Under steady-state load, `nsys` (6,140 iterations at `4096³`) measures **`v8e` mean `329.5 µs` vs. `cuBLAS` `328.0 µs` (`99.5%`)**.
- **Unthrottled Boost Regime:** At full boost clocks (`nsys` min latency), `v8e` reaches **`486.5 TFLOPS` (`282.5 µs`) vs. `cuBLAS` `537.0 TFLOPS` (`255.9 µs`) = `90.6%`**. Cooled single-burst roofline at `8192³`: `FP16 480.3T` / `BF16 520.1T` / `FP8 e4m3 867.0T` (`1.81×`).

---

## Track 2: 3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`)

Fine-grained MoE layers (`E = 60 / 64 / 128`) suffer from skewed token routing, empty experts, and launch overhead. A **zero-D2H GPU exclusive-scan task table** ([`gemm_grouped_table.cuh`](gemm/grouped/gemm_grouped_table.cuh)) guarantees $Q \le \lceil R/B_M \rceil + E - 1$ tiles with zero host sync, driving both CUDA (`v1/v2/v3`) and shared-table Triton ([`triton-kernels`](https://github.com/lyell0710/triton-kernels)).

1. **Refuting Idle-CTA Overhead (`Static ≈ Tight`):** Upper-bound static grids (`v1 Static`) match exact host-synced grids (`v1 Tight`) (`1.00×` on 4090 & A100), ruling out empty-CTA exit cost as the bottleneck.
2. **3-Generation Scheduling Reversal (`E=60, T=4096 hotspot`, Regime B):**
   - **A100 (`1.55 TB/s`, 40 MB L2) & RTX 4090 (`1.0 TB/s`, 72 MB L2):** `Persistent` (`SM × 2` cap) stabilizes the `346 MB` 60-expert weight working set, beating `Static` by **`1.44–1.94×`**.
   - **H100 NVL (`3.4 TB/s` HBM3, 132 SMs):** Higher HBM3 bandwidth **reverses the CUDA winner back to `v1/v2 Static`** (`97.2T / 126.0T`, tying `torch._grouped_mm` at `0.753 ms`), while shared-table **`triton_tuned`** hits **`250.9 TFLOPS` (`0.377 ms`) = `2.00×` PyTorch 2.14.1 `torch._grouped_mm`**.
3. **Register-Level SwiGLU Fusion (`v3`):** Fusing `Gate + Up + SiLU(gate) * up` cuts H100 latency **`25.5%–35.1%`** and A100 latency **`5.6%–8.3%`** (`memcheck 0 errors`, `0 spill`).
4. **Honest Boundaries:** `T512_hotspot` on 4090 logged as `NEGATIVE_RESULT` (`1.105× / 1.091× / 1.091×` vs. `≥ 1.10×` gate); at `T=2048` on H100, CUTLASS WGMMA `_grouped_mm` (`211–241T`) outperforms `mma.sync` `cuda_v3` (`133.5T`).

---

## Track 3: 26-Layer `DeepSeek-V2-Lite` E2E Drop-In, `CUDA Graph` & `vLLM` Crossover

- **Real-Model Drop-In (26/26 MoE Layers, `bf16`, A100-40GB):** **`144/144 (100%)`** exact greedy token match across `code / long_doc / math` (48 steps each). Eager Decode `B=1`: **`13.70 ms` (`73.0 tok/s`, `4.76×` vs. HF / `1.52×` vs. `_grouped_mm`)**; Prefill `L=512`: **`3.41×`** vs. HF (`200.07 → 58.66 ms`).
- **Full-Model Decode `CUDA Graph` (`StaticCache`):** `hf_loop` (`torch.nonzero` D2H) and PyTorch 2.11 `torch._grouped_mm` (unpinned CPU-GPU copy) **fail capture**; zero-D2H `triton_fused` (`B=1: 15.15 → 11.13 ms, 89.9 tok/s, 1.36×`) and `cuda_v3_fused` (`14.64 → 11.26 ms, 1.30×`) capture bit-exactly (**`logits_max_abs_diff = 0.0`**), reaching **`1.97–2.00×`** over Eager `_grouped_mm` (`22.22 ms`). `nsys` CUPTI proves **`20,540 → 10` host launches (`44×` API collapse)**; `build_grouped_task_table` takes `2.27 µs/layer` (`0.5%`). On H100 (`PyTorch 2.14.1+cu132`), `_grouped_mm` capture is fixed (`5.84 → 2.60 ms`), while `triton_fused` (`2.47 ms` @ `B=1` / `7.86 ms` @ `B=8`) and `cuda_v3_fused` (`2.55 ms`) stay ahead.
- **Crossover vs. `vLLM`-Aligned `fused_moe` (`E=64` & `E=128`):** Self-written SwiGLU fusion wins **`T ≤ 512` by `1.07–1.28×`**; at **`T = 2048`** prefill, packed `W13 + BN=128` wins by **`1.25–1.41×`**.

---

## Track 4: Foundational 10-Operator Ladders & Ada → Hopper Calibration

All 9 non-GEMM operator ladders are cleanly organized under [`operators/`](operators/README.md), paired with Ada GEMM `v0 → v6` in [`gemm/src/`](gemm/src/):

- **RTX 4090 Highlights:** `gemm v6` **`91.6%`** live `cuBLAS` (`140.5 TFLOPS`); `w8a8` linear prefill **`2.17×`** / decode **`1.97×`** (layout `.contiguous()` penalty `3.6×`); fused elementwise trio (`fused_add_rmsnorm` / `RoPE` / `silu_and_mul`) hits **`90–92%`** HBM peak and beats `torch.compile` **`3.25–7.41×`** in L2; `flash-attn` (`wmma`) honestly quantifies Ada's **`28%`** fragment-layout architecture tax.
- **Ada → Hopper Calibration (`sm_89 → sm_90`, Zero Source Changes):** Same `v4 → v5` SMEM padding (`+5120 B`) flips from `+1.5%` on 4090 to **`+160.7%`** on H100; smaller H100 L2 (`50 MB` vs. `72 MB`) pushes `64 MB` `fused_add_rmsnorm` from L2 to HBM; 5-arm H100 attention ladder ranks **FA3 `663.8T` > cuDNN `529.5T` > FA2 `295.5T` > Triton `213.6T` > `wmma` FA2 `30.5T`**.

<details>
<summary><b>Foundational 10-Operator Plots (RTX 4090) & Archival Notes</b></summary>

- Detailed Chinese cross-operator synthesis: [`docs/PORTFOLIO_zh.md`](docs/PORTFOLIO_zh.md)

| GEMM Tensor Core Ladder | FA2 `wmma` Architecture Tax | Reduce Two-Regime Comparison |
|---|---|---|
| ![GEMM Ladder](docs/figures/01_gemm_tc_ladder.png) | ![FA2 Tax](docs/figures/02_fa2_wmma_ladder.png) | ![Reduce Regimes](docs/figures/03_reduce_two_regimes.png) |

</details>

---

## Repository Hierarchy

```text
Kernel_Optimazation-public/
├── showcase/                 # Curated HD figures (01..05) & visual index for quick review
├── gemm/
│   ├── hopper_v8/            # [FLAGSHIP 1] Hopper sm_90a PTX GEMM ladder (v8a–v8e) + H100 runner
│   ├── grouped/              # [FLAGSHIP 2] 3-Gen MoE Grouped GEMM (CUDA v1–v3, GPU scan table)
│   ├── grouped_contract/     # Shared ABI & JSON schema between CUDA and Triton backends
│   └── src/                  # Ada/Ampere GEMM ladder (v0–v6, 91.6% live cuBLAS on RTX 4090)
├── operators/                # [FOUNDATION] 9 standalone CUDA operator ladders + index README
│   ├── flash-attn/  w8a8/  fused-norm/  rope/  activation/
│   └── cuda-reduce/  softmax/  gemv/  int8-quantize/
├── scripts/
│   ├── e2e_moe/              # [FLAGSHIP 3] DeepSeek-V2-Lite 26L E2E, CUDA Graph & vLLM crossover
│   └── grouped/              # Cross-gen MoE benchmark runner & automated attribution plotter
├── results/                  # Frozen CSVs, power traces, & reports (h100_final / a100_closure / a100_e2e / rtx4090_v2_full / legacy_4090)
└── docs/                     # Archival cross-operator synthesis & legacy figures
```

---

## Quick Reproduction

```bash
# 1. Offline CPU verification (no GPU required)
c++ -std=c++17 -O2 gemm/hopper_v8/test_hopper_v8_host.cpp -o /tmp/test_v8 && /tmp/test_v8
c++ -std=c++17 -O2 gemm/grouped/test_grouped_cpu_bounds.cpp -o /tmp/test_moe && /tmp/test_moe

# 2. Hopper sm_90a GEMM ladder (H100 + CUDA >= 12.4)
cd gemm/hopper_v8 && bash run_hopper_v8.sh --mode full --max-hours 2

# 3. 3-Gen MoE Grouped GEMM full matrix + memcheck + SASS (sm_80 / sm_89 / sm_90)
bash scripts/grouped/run_oneshot.sh --arch sm_90 --out-dir results/run_sm90 --mode full

# 4. DeepSeek-V2-Lite 26L E2E + CUDA Graph + vLLM crossover (>= 40GB GPU)
python3 scripts/e2e_moe/run_all_e2e_single_load.py --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/run_e2e
python3 scripts/e2e_moe/bench_cudagraph_and_vllm.py --from-config --model-path deepseek-ai/DeepSeek-V2-Lite --out-dir results/run_cg
```

## Companion Repositories

- [**triton-kernels**](https://github.com/lyell0710/triton-kernels) — Shared-table Triton Fused MoE (`250.9 TFLOPS` on H100), FlashAttention-2 fwd/bwd, pipelined & FP8 GEMM, Flash-Decoding, and CUDA Graph studies.
- [**llm-engine**](https://github.com/lyell0710/llm-engine) — End-to-end inference testbed integrating fused elementwise ops (`Qwen3-0.6B` decode `+44.1%`) and W8A8 (`Qwen3-8B` weights `-36.9%`, TTFT `-14.8%`).
- [**vllmExperience**](https://github.com/lyell0710/vllmExperience) — vLLM serving dispatch & CUDA Graph experiments (`2× RTX 4090`).
