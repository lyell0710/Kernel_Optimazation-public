#pragma once

// 单卡变长专家 GEMM 调度接口，面向 sm_89 / sm_90。
// X[R,K]、W[E,N,K]、Y[R,N] 均为连续行主序 FP16，基址 16 B 对齐，FP32 累加。
// tasks[Q] 为 16 B 对齐的设备表，d_num_tasks 为设备 int32 标量。
// 短专家受空 CTA 和尾块影响，长专家关注全局访存与 Tensor Core 利用率。
// vs v6: grid.x 的 M 坐标由任务表间接给出，三种调度共享同一计算体。
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "../grouped_contract/grouped_gemm_contract.h"

namespace moe_grouped {

// 调用方保证表已在 stream 上就绪，且每项只覆盖本专家的有效行。
// 异步提交，返回参数或启动错误。R = tokens * kTopK，Q 为实际 M 块数。
cudaError_t launch_grouped_gemm_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream);

// 控制臂直接使用调用方已知的精确 Q，Q = 0 时跳过启动。
cudaError_t launch_grouped_gemm_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream);

cudaError_t launch_grouped_gemm_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream);

// v2 共用任务表，每个 CTA 覆盖 64 行、128 列。
cudaError_t launch_grouped_gemm_v2_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream);

// 控制臂直接使用调用方已知的精确 Q，Q = 0 时跳过启动。
cudaError_t launch_grouped_gemm_v2_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream);

cudaError_t launch_grouped_gemm_v2_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream);

// v3 通用化 (E, K, N) + FP16/BF16 双精度 + 专家聚类 L2 Persistent / 小 T 高并行度 / Gate+Up SwiGLU 融合。
// 支持 sm_80 (A100) / sm_89 (4090) / sm_90 (H100)，要求 K % 32 == 0, N % 8 == 0, 基址 16B 对齐。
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

// Fused Gate+Up + SwiGLU Epilogue:
// Y_e = silu(X_e @ W_gate[e]^T) * (X_e @ W_up[e]^T), 零中间 [R, 2N] HBM 落盘。
template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_gate_up_swiglu(
    const ScalarT* x, const ScalarT* w_gate, const ScalarT* w_up, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream);

}  // namespace moe_grouped
