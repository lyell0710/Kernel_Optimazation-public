# Visual Showcase

Curated architecture diagrams and benchmark figures backing every headline metric in the root [`README.md`](../README.md), generated directly from frozen CSV artifacts under [`../results/`](../results/).

## Architecture Diagrams (Light / Dark Adaptive SVG)

| Diagram | Light Theme | Dark Theme | Scope |
|---|---|---|---|
| Hopper `sm_90a` 1P/2C Pipeline | [`diagrams/hopper_v8_pipeline_light.svg`](diagrams/hopper_v8_pipeline_light.svg) | [`diagrams/hopper_v8_pipeline_dark.svg`](diagrams/hopper_v8_pipeline_dark.svg) | `v8e` 128×256×64 4-stage `mbarrier` TMA Load/Store + 2-consumer `WGMMA m64n256k16` |
| Zero-D2H GPU Task Table & MoE | [`diagrams/moe_zero_d2h_arch_light.svg`](diagrams/moe_zero_d2h_arch_light.svg) | [`diagrams/moe_zero_d2h_arch_dark.svg`](diagrams/moe_zero_d2h_arch_dark.svg) | Single-CTA exclusive scan ($Q \le \lceil R/B_M \rceil + E - 1$), 3-gen reversal, & SwiGLU fusion |

## Benchmark Figures

| # | Figure | Takeaway | Frozen Data |
|---|---|---|---|
| 01 | [`01_hopper_v8_evolution_ladder.png`](01_hopper_v8_evolution_ladder.png) | Hopper `sm_90a` GEMM (`v8a → v8e`): `45.4%` (`v6`) → **`99.4%–101.2%`** live `cuBLAS` (400W steady) & **`90.6%`** (`486.5 TFLOPS`) boost; `+28.1%` 2D L2 Swizzle on `8192³`. | [`../results/h100_final/hopper_v8/results.csv`](../results/h100_final/hopper_v8/results.csv) |
| 02 | [`02_moe_3gen_crossgen_reversal.png`](02_moe_3gen_crossgen_reversal.png) | 3-Gen MoE Reversal: `Static ≈ Tight` refutes idle-CTA overhead; `Persistent` wins `1.44–1.94×` on A100/4090, flips to `Static` on H100 (`3.4 TB/s` HBM3); Triton hits **`250.9T (2.00×)`**. | [`../results/h100_final/h100_moe_sm90/results.csv`](../results/h100_final/h100_moe_sm90/results.csv) |
| 03 | [`03_deepseek26_cudagraph_nsys.png`](03_deepseek26_cudagraph_nsys.png) | 26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph`: bit-exact (`diff = 0.0`), `nsys` host launches **`20,540 → 10` (`44×` collapse)**, `B=1` **`11.13 ms` (`2.00×`** vs. Eager PyTorch 2.11 `_grouped_mm`). | [`../results/a100_closure/cudagraph_bench.csv`](../results/a100_closure/cudagraph_bench.csv) |
| 04 | [`04_vllm_fused_moe_crossover.png`](04_vllm_fused_moe_crossover.png) | `vLLM`-Aligned `fused_moe` Crossover (`E=64` & `E=128`): register-fused SwiGLU wins **`1.07–1.28×` at `T ≤ 512`**, yields `1.25–1.41×` to packed `W13 + BN=128` at `T = 2048`. | [`../results/a100_closure/industrial_fused_moe_compare.csv`](../results/a100_closure/industrial_fused_moe_compare.csv) |
