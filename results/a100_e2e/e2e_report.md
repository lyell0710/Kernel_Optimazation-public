# Real-Model Fused MoE End-to-End Report (DeepSeek-V2-Lite)

- **GPU**: `NVIDIA A100-PCIE-40GB` | **MoE Layers Replaced**: `26` | **VRAM after pack**: `32.54 GB`
- **Geometry**: `E=64, K=2048, N=1408` (`bf16` native)

## 1. Greedy Decode Equivalence & Logits Audit
| Backend | Domain | Exact Token Match | First Diverge | Step-0 Logits Max Abs | Step-0 Rel L2 |
|---|---|---:|---:|---:|---:|
| hf_loop | code | 48/48 (100.0%) | -1 | 0.0 | 0.0 |
| hf_loop | long_doc | 48/48 (100.0%) | -1 | 0.0 | 0.0 |
| hf_loop | math | 48/48 (100.0%) | -1 | 0.0 | 0.0 |
| torch_grouped_mm | code | 48/48 (100.0%) | -1 | 0.625 | 0.022709 |
| torch_grouped_mm | long_doc | 48/48 (100.0%) | -1 | 0.65625 | 0.026613 |
| torch_grouped_mm | math | 48/48 (100.0%) | -1 | 0.375 | 0.015061 |
| triton_fused | code | 48/48 (100.0%) | -1 | 0.6875 | 0.021322 |
| triton_fused | long_doc | 48/48 (100.0%) | -1 | 0.5 | 0.014579 |
| triton_fused | math | 48/48 (100.0%) | -1 | 0.375 | 0.012118 |
| cuda_v3_fused | code | 48/48 (100.0%) | -1 | 0.375 | 0.01637 |
| cuda_v3_fused | long_doc | 48/48 (100.0%) | -1 | 0.5 | 0.013441 |
| cuda_v3_fused | math | 48/48 (100.0%) | -1 | 0.40625 | 0.016319 |

## 2. End-to-End Prefill TTFT & Amdahl Breakdown
| Backend | SeqLen | TTFT (ms) | CV (%) | Speedup vs hf_loop | Routed MoE % | MLA % | Shared % |
|---|---|---:|---:|---:|---:|---:|---:|
| hf_loop | L512 | 200.074 | 0.41 | 1.00x | 91.83% | 3.24% | 1.66% |
| hf_loop | L2048 | 266.111 | 0.33 | 1.00x | 81.85% | 8.41% | 4.09% |
| torch_grouped_mm | L512 | 84.921 | 0.03 | 2.36x | 81.17% | 7.67% | 3.66% |
| torch_grouped_mm | L2048 | 138.679 | 0.49 | 1.92x | 64.28% | 17.0% | 7.85% |
| triton_fused | L512 | 58.656 | 0.28 | 3.41x | 72.69% | 11.1% | 5.27% |
| triton_fused | L2048 | 132.562 | 0.53 | 2.01x | 60.28% | 18.79% | 8.81% |
| cuda_v3_fused | L512 | 59.795 | 0.11 | 3.35x | 72.82% | 11.09% | 5.29% |
| cuda_v3_fused | L2048 | 138.994 | 0.68 | 1.91x | 61.08% | 17.9% | 8.53% |

## 3. End-to-End Decode TPOT
| Backend | Batch | TPOT (ms/step) | CV (%) | Tok/s | Speedup vs hf_loop | KV Cache |
|---|---|---:|---:|---:|---:|---|
| hf_loop | B1 | 65.21 | 0.47 | 15.3 | 1.00x | True |
| hf_loop | B8 | 100.683 | 0.1 | 79.5 | 1.00x | True |
| torch_grouped_mm | B1 | 20.825 | 0.45 | 48.0 | 3.13x | True |
| torch_grouped_mm | B8 | 33.718 | 0.17 | 237.3 | 2.99x | True |
| triton_fused | B1 | 14.387 | 0.32 | 69.5 | 4.53x | True |
| triton_fused | B8 | 25.034 | 0.31 | 319.6 | 4.02x | True |
| cuda_v3_fused | B1 | 13.701 | 0.28 | 73.0 | 4.76x | True |
| cuda_v3_fused | B8 | 26.06 | 0.32 | 307.0 | 3.86x | True |
