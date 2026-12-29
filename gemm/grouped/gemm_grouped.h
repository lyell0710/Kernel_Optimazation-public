#pragma once

// Single-GPU variable-length MoE Grouped GEMM launcher interface (sm_80 / sm_89 / sm_90).
// Packed row-major FP16/BF16 X[R, K], W[E, N, K], Y[R, N] (16B aligned, FP32 accum).
// Device task table tasks[Q] (16B aligned) and device scalar d_num_tasks eliminate D2H sync.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "../grouped_contract/grouped_gemm_contract.h"

namespace moe_grouped {

// Async launchers assuming d_tasks / d_num_tasks are ready on `stream`.
cudaError_t launch_grouped_gemm_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream);

// Tight control arm using caller-supplied exact_q (skips launch when exact_q == 0).
cudaError_t launch_grouped_gemm_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream);

cudaError_t launch_grouped_gemm_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream);

// v2 wide-tile (64x128x32, 3-stage cp.async) sharing the same GPU task table.
cudaError_t launch_grouped_gemm_v2_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream);

// Tight control arm for v2 using exact_q.
cudaError_t launch_grouped_gemm_v2_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream);

cudaError_t launch_grouped_gemm_v2_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream);

// v3 templated FP16/BF16, arbitrary (E <= 1024, K % 32 == 0, N % 8 == 0, 16B aligned)
// supporting sm_80 (A100) / sm_89 (4090) / sm_90 (H100).
template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_persistent(
    const ScalarT* x, const ScalarT* w, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream);

template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_small(
    const ScalarT* x, const ScalarT* w, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream);

// Fused Gate+Up + SwiGLU epilogue:
// Y_e = silu(X_e @ W_gate[e]^T) * (X_e @ W_up[e]^T) with zero [R, 2N] HBM intermediate.
template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_gate_up_swiglu(
    const ScalarT* x, const ScalarT* w_gate, const ScalarT* w_up, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream);

}  // namespace moe_grouped
