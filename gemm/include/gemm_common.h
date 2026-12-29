#pragma once
#include <cuda_fp16.h>
// ============================================================================
// Common interface for the Ada Tensor Core GEMM baseline (v5 / v6):
//   C[M, N] = A[M, K] * B[K, N], all row-major, FP16 storage / FP32 accum.
//
// Interface contract (caller = test_v6.cu):
//   - All pointers are device pointers; launches return asynchronously and
//     error checking is performed at host synchronization points.
//   - Shape preconditions (no tail-tile masking; misaligned shapes are OOB):
//       v5 / v6: M, N % 128 == 0 and K % 32 == 0;
//       v6_splitk: additionally K % (32 * split) == 0;
//       v6_tile64: M, N % 64 == 0 and K % 32 == 0.
//   - RTX 4090 anchor (4096^3, 5-round mean):
//       v5 = 133.7 TFLOPS (87.2% cuBLAS), v6 = 140.5 TFLOPS (91.6% cuBLAS).
// ============================================================================
void gemm_v5(const half* A, const half* B, half* C, int M, int N, int K);

// v6: layered policy-templated GEMM (CTA tile / warp layout / instruction /
// epilogue policies) + deterministic split-K.
void gemm_v6(const half* A, const half* B, half* C, int M, int N, int K);

// Controlled ablation arms (isolating tile geometry, pipeline waits, smem
// allocation mode, commit discipline, loop unrolling, warp layout, and stages):
void gemm_v6_tile64(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_nounroll_copy(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_cond_commit(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_static_smem(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_runtime_wait(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_warp1x8(const half* A, const half* B, half* C, int M, int N, int K);
void gemm_v6_stages3(const half* A, const half* B, half* C, int M, int N, int K);

// Fused epilogue: out = SiLU(A * B + bias), where bias is a (N,) device vector.
void gemm_v6_bias_silu(const half* A, const half* B, const half* bias, half* C,
                       int M, int N, int K);

// Deterministic split-K: Ws requires split * M * N FP32 elements.
void gemm_v6_splitk(const half* A, const half* B, float* Ws, half* C,
                    int M, int N, int K, int split);

// Live cuBLAS reference (cublasGemmEx, FP16 in / FP32 compute).
void gemm_cublas(const half* A, const half* B, half* C, int M, int N, int K);
