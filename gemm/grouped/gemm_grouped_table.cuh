#pragma once

// Zero-D2H GPU exclusive-scan task table builder for MoE Grouped GEMM (sm_80 / sm_89 / sm_90).
// Input: device non-negative int32 counts[E] (1 <= E <= 1024).
// Output: 16B-aligned GroupedTaskItem tasks[U] (U = ceil(R/BM) + E - 1), valid in [0, Q),
// plus device scalar Q[1] and optional offsets[E + 1]. Eliminates CPU readback for CUDA Graph.

#include "../grouped_contract/grouped_gemm_contract.h"
#include <cuda_runtime.h>

namespace moe_grouped {
namespace table_detail {

// Warp-wide inclusive scan over (rows, tiles); inactive lanes contribute 0.
__device__ __forceinline__ int2 inclusive_scan(int2 value, int lane) {
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const int rows = __shfl_up_sync(0xffffffffu, value.x, delta);
        const int tiles = __shfl_up_sync(0xffffffffu, value.y, delta);
        if (lane >= delta) {
            value.x += rows;
            value.y += tiles;
        }
    }
    return value;
}

}  // namespace table_detail

// Single-CTA kernel: gridDim.x = 1, blockDim.x = 32 * ceil(E / 32).
static __global__ void build_grouped_task_table_kernel(
    const int32_t* d_expert_counts, GroupedTaskItem* d_tasks, int32_t* d_num_tasks,
    int32_t* d_expert_offsets = nullptr, int32_t num_experts = kNumExperts,
    int32_t expected_rows = -1) {
    const int expert = threadIdx.x;
    const int lane = expert % 32;
    const int warp = expert / 32;
    const int warp_count = blockDim.x / 32;
    const int count = expert < num_experts ? d_expert_counts[expert] : 0;
    // Validate in 64 bits before the int32 scan or any descriptor write.
    if (expected_rows >= 0) {
        long long sum = count;
        for (int delta = 16; delta; delta >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        }
        __shared__ long long totals[32];
        if (lane == 0) totals[warp] = sum;
        const int negative = __syncthreads_or(count < 0);
        sum = lane < warp_count ? totals[lane] : 0;
        for (int delta = 16; delta; delta >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        }
        const long long total = __shfl_sync(0xffffffffu, sum, 0);
        if (negative || total != expected_rows) {
            if (expert == 0) *d_num_tasks = -1;
            // Tight uses host Q. Give every possible slot an empty tile.
            const int capacity = (expected_rows / kBlockM) +
                                 (expected_rows % kBlockM != 0) + num_experts - 1;
            for (int i = expert; i < capacity; i += blockDim.x) {
                d_tasks[i] = GroupedTaskItem{0, 0, 0, 0};
            }
            if (d_expert_offsets && expert < num_experts) d_expert_offsets[expert] = -1;
            if (d_expert_offsets && expert == 0) d_expert_offsets[num_experts] = -1;
            return;
        }
    }
    const int tiles = count / kBlockM + (count % kBlockM != 0);
    const int2 local = table_detail::inclusive_scan(make_int2(count, tiles), lane);

    // Separate 32-entry arrays give conflict-free warp-0 scan and broadcast reads.
    __shared__ int warp_rows[32];
    __shared__ int warp_tiles[32];
    if (lane == 31) {
        warp_rows[warp] = local.x;
        warp_tiles[warp] = local.y;
    }
    __syncthreads();  // Wait for all warp totals before warp 0 scans.
    if (warp == 0) {
        const int rows = lane < warp_count ? warp_rows[lane] : 0;
        const int blocks = lane < warp_count ? warp_tiles[lane] : 0;
        const int2 prefix = table_detail::inclusive_scan(make_int2(rows, blocks), lane);
        warp_rows[lane] = prefix.x - rows;
        warp_tiles[lane] = prefix.y - blocks;
        if (lane == 31) {
            *d_num_tasks = prefix.y;
            if (d_expert_offsets) {
                d_expert_offsets[num_experts] = prefix.x;
            }
        }
    }
    __syncthreads();  // Publish inter-warp exclusive prefixes.
    if (expert >= num_experts) return;

    // Exclusive row & task bases; empty experts emit zero task descriptors.
    const int row_base = warp_rows[warp] + (local.x - count);
    const int task_base = warp_tiles[warp] + (local.y - tiles);
    if (d_expert_offsets) {
        d_expert_offsets[expert] = row_base;
    }
    for (int tile = 0; tile < tiles; ++tile) {
        const int offset = tile * kBlockM;
        const int remaining = count - offset;
        const int valid = remaining < kBlockM ? remaining : kBlockM;
        d_tasks[task_base + tile] = GroupedTaskItem{expert, row_base + offset, valid, 0};
    }
}

// Caller guarantees non-null d_tasks with capacity >= U; ordered via CUDA stream.
inline cudaError_t launch_build_grouped_task_table(
    const int32_t* d_expert_counts, GroupedTaskItem* d_tasks, int32_t* d_num_tasks,
    int32_t* d_expert_offsets = nullptr, int32_t num_experts = kNumExperts,
    cudaStream_t stream = nullptr, int32_t expected_rows = -1) {
    if (num_experts < 1 || num_experts > 1024 || !d_expert_counts || !d_num_tasks ||
        !d_tasks) {
        return cudaErrorInvalidValue;
    }
    const int threads = ((num_experts + 31) / 32) * 32;
    build_grouped_task_table_kernel<<<1, threads, 0, stream>>>(
        d_expert_counts, d_tasks, d_num_tasks, d_expert_offsets, num_experts, expected_rows);
    return cudaGetLastError();
}

}  // namespace moe_grouped
