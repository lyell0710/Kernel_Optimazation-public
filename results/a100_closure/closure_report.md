# A100-40GB System Closure Report: CUDA Graph, nsys Launch Collapse, NCU Audit & vLLM-Aligned Crossover

- **GPU**: `NVIDIA A100-PCIE-40GB` (`sm_80`, 40 MB L2, Driver `595.112.07`, CUDA `12.8`, PyTorch `2.11.0+cu128`, Triton `3.6.0`)
- **Model Architecture**: Exact 27-layer `DeepSeek-V2-Lite` (`1` dense + `26` MoE layers, `E=64, top-6, K=2048, N=1408, bf16`, `31.49 GB` VRAM, HF `StaticCache`); exact pretrained-weight 144/144 greedy equivalence was already verified on the same A100 in `results/a100_e2e/e2e_report.md`.

## 1. Full 26-Layer Decode CUDA Graph Static Capture (Bit-Exact Verification)

| Scope | Batch | Backend | Eager (ms) | Graph Captured | CUDA Graph (ms) | Speedup vs Eager | Max Logits / Rel Diff | Capture Blocker |
|---|---|---|---|---|---:|---:|---:|---|
| 26L Full Model | `B=1` | `hf_loop` | `66.873` | **No** | — | — | — | D2H sync in `torch.nonzero` |
| 26L Full Model | `B=1` | `torch._grouped_mm` | `22.217` | **No** | — | — | — | Unpinned CPU-CUDA copy inside PyTorch 2.11 op |
| 26L Full Model | `B=1` | `triton_fused` | `15.146` | **Yes** | **`11.125`** (`89.9 tok/s`) | **`1.361×`** | **`0.0` (`match=True`)** | None (zero-D2H GPU table) |
| 26L Full Model | `B=1` | `cuda_v3_fused` | `14.643` | **Yes** | **`11.260`** (`88.8 tok/s`) | **`1.300×`** | **`0.0` (`match=True`)** | None (Persistent `SM×2` + zero-D2H table) |
| 26L Full Model | `B=8` | `hf_loop` | `74.744` | **No** | — | — | — | D2H sync in `torch.nonzero` |
| 26L Full Model | `B=8` | `torch._grouped_mm` | `26.667` | **No** | — | — | — | Unpinned CPU-CUDA copy inside PyTorch 2.11 op |
| 26L Full Model | `B=8` | `triton_fused` | `19.896` | **Yes** | **`16.407`** (`487.6 tok/s`) | **`1.213×`** | **`0.0` (`match=True`)** | None |
| 26L Full Model | `B=8` | `cuda_v3_fused` | `20.100` | **Yes** | **`16.526`** (`484.1 tok/s`) | **`1.216×`** | **`0.0` (`match=True`)** | None |
| 26L MoE Stack Only | `B=1` | `triton_fused` / `cuda_v3_fused` | `4.803` / `4.958` | **Yes** | `4.066` / `4.211` | `1.181×` / `1.178×` | `rel_L2 = 0.0` | `hf_loop` & `torch._grouped_mm` fail capture |
| 26L MoE Stack Only | `B=8` | `triton_fused` / `cuda_v3_fused` | `19.527` / `19.668` | **Yes** | `18.799` / `18.934` | `1.039×` / `1.039×` | `rel_L2 = 0.0` | `hf_loop` & `torch._grouped_mm` fail capture |

Key system result: Because PyTorch 2.11 native `torch._grouped_mm` and `hf_loop` both fail CUDA Graph capture, our zero-D2H Persistent `cuda_v3_fused` (`11.26 ms`) and `triton_fused` (`11.13 ms`) achieve **`1.97×–2.00×`** over `torch._grouped_mm` and **`5.94×–6.01×`** over `hf_loop` in graph-captured `B=1` serving.

## 2. `nsys` CUPTI Timeline Proof & NCU Hardware Counter Audit

- **NCU Hardware Counter Audit**: Installed official NVIDIA Nsight Compute (`2025.1.1.2`) and confirmed directly that the container host enforces `RmProfilingAdminOnly: 1` (`CapEff=0`), returning `ERR_NVGPUCTRPERM`. Counter-based L2 hit-rate profiling is cleanly deferred to a bare-metal / counter-enabled H100 host.
- **`nsys` CUPTI Launch Collapse (`cuda_v3_fused`, 10 consecutive `B=1` decode steps)**:
  - **Eager**: **`20,540`** kernel launches (`20,000 cudaLaunchKernel` + `520 cuLaunchKernelEx` + `20 cuLaunchKernel` + `780 cudaMemcpyAsync`, i.e. **`2,054` launches/token**) consuming **`45.94 ms`** (`4.59 ms/token`) of host CUDA API time.
  - **CUDA Graph**: Collapsed to **`10 cudaGraphLaunch`** calls (**`2,054×` launch-count reduction**), consuming **`1.04 ms`** total (`73.4 µs` median/token) — a **`44×` reduction in host launch API time**.
  - **Node-level GPU Kernel Breakdown (`--cuda-graph-trace=node`)**: `persistent_gate_up_swiglu_kernel` `89.1 µs/layer` (`21.5%`), `persistent_gemm_v3_kernel` `43.6 µs/layer` (`10.3%`), `build_grouped_task_table_kernel` `2.27 µs/layer` (`0.5%`), `_gather_rows_kernel` `1.79 µs/layer` (`0.4%`), `_unpermute_weighted_kernel` `2.69 µs/layer` (`0.6%`).

## 3. Single-Layer Regime Crossover vs vLLM-Aligned Block-Padded Triton `fused_moe`

Provenance: Neither `vllm` nor `sglang` wheel is preinstalled on PyTorch `2.11.0+cu128`; the baseline (`vllm_aligned_triton_ref`, Triton `3.6.0`) implements the verbatim vLLM/SGLang 2-stage aligned-block pattern (`moe_align_block_size` + `W13=[W_gate;W_up]` GEMM1 with `GROUP_SIZE_M=8, BN=128` + `silu_and_mul` + GEMM2 with `MUL_ROUTED_WEIGHT`).

| Geometry | Cell | `torch._grouped_mm` | `vllm_aligned_triton_ref` | `triton_fused` | `cuda_v3_fused` | Winner & Mechanism |
|---|---|---:|---:|---:|---:|---|
| `DeepSeek-V2-Lite` (`E=64, top-6`) | `T=1 balanced` | `0.373 ms` | `0.244 ms` | **`0.191 ms`** | **`0.193 ms`** | **SwiGLU fusion wins (`1.26–1.28×`)**: eliminates `[R,2N]` HBM + launch |
| `DeepSeek-V2-Lite` (`E=64, top-6`) | `T=8 balanced` | `1.320 ms` | `0.888 ms` | `0.824 ms` | **`0.814 ms`** | **SwiGLU fusion wins (`1.09×`)** |
| `DeepSeek-V2-Lite` (`E=64, top-6`) | `T=32 hotspot` | `2.100 ms` | `1.272 ms` | `1.209 ms` | **`1.191 ms`** | **SwiGLU fusion wins (`1.07×`)** |
| `DeepSeek-V2-Lite` (`E=64, top-6`) | `T=512 balanced` | `2.682 ms` | `1.553 ms` | `1.638 ms` | **`1.536 ms`** | **`cuda_v3_fused` #1 (`34.61 TFLOPS`)** |
| `DeepSeek-V2-Lite` (`E=64, top-6`) | `T=2048 hotspot` | `3.411 ms` | **`2.471 ms`** (`86.0T`) | `3.088 ms` | `3.477 ms` | **Crossover (`W13 BN=128` wins `1.25–1.41×`)**: no dual-acc reg pressure + no explicit permute |
| `Qwen3-30B-A3B` (`E=128, top-8`) | `T=1 balanced` | `0.537 ms` | `0.187 ms` | `0.159 ms` | **`0.157 ms`** | **SwiGLU fusion wins (`1.19×`)** |
| `Qwen3-30B-A3B` (`E=128, top-8`) | `T=32 hotspot` | `2.976 ms` | `1.119 ms` | **`0.999 ms`** | `1.050 ms` | **SwiGLU fusion wins (`1.07–1.12×`)** |
| `Qwen3-30B-A3B` (`E=128, top-8`) | `T=2048 balanced` | `4.857 ms` | **`2.137 ms`** (`72.4T`) | `2.778 ms` | `2.728 ms` | **Crossover (`W13 BN=128` wins `1.28×`)** |
