# Foundational CUDA Operator Ladders (Ada RTX 4090 + Hopper Calibration)

Nine standalone single-variable CUDA optimization ladders accompanying the Ada/Ampere GEMM ladder in [`../gemm/src/`](../gemm/src/) (`v0 → v6`, `91.6%` of live `cuBLAS`). Every folder contains kernel sources, build/benchmark harnesses, and frozen CSV proofs under `project-proof/data/`.

| Directory | Operator | Headline RTX 4090 Result | Key Hardware Takeaway |
|---|---|---|---|
| [`flash-attn/`](flash-attn/) | FlashAttention-2 (`wmma` fwd + CUDA-core bwd) | `34.8 ± 0.12 TFLOPS` (`28%` of Triton FA2); bwd `5/5` autograd PASS | Quantifies opaque `wmma` fragment layout tax (forced SMEM round-trips + 5 syncs/tile) |
| [`w8a8/`](w8a8/) | W8A8 Linear Pipeline (quant + INT8 GEMM/GEMV + dequant) | Prefill **`2.17×`** bf16 `cuBLAS`; Decode `dp4a` GEMV **`1.97×`** (HBM) | Extra `.contiguous()` costs `3.6×`; quantization can shift weights into L2 (`8.69×` invalid vs. `1.97×` HBM) |
| [`fused-norm/`](fused-norm/) | `fused_add_rmsnorm` | **`91.4%`** HBM peak (`921.3 GB/s`); **`3.25×`** `torch.compile` in L2 | Fixed `alignas(16)` → `union` BF16x8 (`+41.8%` L2); NCU proves L1 absorbs 2nd read (`DRAM = 2.001×S`) |
| [`rope/`](rope/) | Rotary Position Embedding (RoPE) | **`89.9%`** HBM peak (`906.8 GB/s`); **`5.10×`** PyTorch eager | Merging Q/K launch yields `-1.2%` in HBM but **`+39%`** in decode launch-bound regime |
| [`activation/`](activation/) | `silu_and_mul` (SwiGLU activation) | **`92.1%`** HBM peak (`928.3 GB/s`); **`7.41×`** `torch.compile` in L2 | Fusion gain `1.680×` matches exact theoretical `5/3 = 1.667×` byte-accounting ratio |
| [`cuda-reduce/`](cuda-reduce/) | Block/Warp Reduction (`v0 → v7`) | **`94.5%`** HBM peak (`953.1 GB/s`), ties `CUB` (`+0.1%`) | Ties `CUB` in HBM regime; `CUB` wins `12.1%` in L2-resident regime |
| [`softmax/`](softmax/) | Online Row Softmax | **`+6.7%`** vs. `cuDNN` on aligned L2 shape; ties at `912 GB/s` in HBM | Demonstrates shape-alignment sensitivity (`-9.9%` unaligned) and L2 vs. HBM convergence |
| [`gemv/`](gemv/) | FP32 Matrix-Vector Multiply (`v0 → v3`) | **`+34.1%`** vs. `cublasSgemv` in L2; `+1.4%` cold HBM | Multi-round check exposed single-run cuBLAS noise (`84%` → `34.1%` real) |
| [`int8-quantize/`](int8-quantize/) | Per-Channel Symmetric INT8 Quantize | `5.57 ± 0.03 µs` (`1024²`), `6.6×` eager | `char4` stores drop L2 hit rate `32% → 2%` while running faster (eliminating RMW reads) |
