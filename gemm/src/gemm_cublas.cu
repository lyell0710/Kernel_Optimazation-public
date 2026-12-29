#include <cublas_v2.h>
#include "gemm_common.h"
// ============================================================================
// Live cuBLAS reference (cublasGemmEx, CUBLAS_COMPUTE_32F + DEFAULT_TENSOR_OP)
// using the same FP16 storage / FP32 accumulation precision as the custom ladder.
// Row-major trick: cuBLAS expects column-major matrices; C_row = A_row * B_row
// is equivalent to C^T = B^T * A^T in column-major order, so calling with
// (N, M, K) and swapping A/B pointers avoids any transpose or copy.
// ============================================================================
// Lazily create and reuse the cuBLAS handle in-process so handle/workspace
// initialization overhead does not pollute kernel latency measurements.
static cublasHandle_t handle = nullptr;
void gemm_cublas(const half* A, const half* B, half* C, int M, int N, int K) {
    if (!handle) cublasCreate(&handle);
    const float alpha = 1.f, beta = 0.f;
    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                 &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K,
                 &beta, C, CUDA_R_16F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
