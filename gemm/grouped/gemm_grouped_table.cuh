#pragma once

// 单 GPU MoE 变长 Grouped GEMM 建表 | sm_89 / sm_90
// 输入设备端非负 int32 counts[E]，1 <= E <= 1024，R = sum(counts) 可用 int32 表示。
// 输出 16 B 对齐的 GroupedTaskItem tasks[U]，U = max_m_tiles(R,E,kBlockM)，仅 [0,Q) 有效。
// 设备端 Q[1] 与可选行偏移 offsets[E+1] 均为 int32，所有 int32 数组按 4 B 对齐。
// 面向按专家连续打包的 FP16 X[R,K]，只处理元数据。瓶颈为扫描同步与热点专家写表。
// vs v6: 稠密 GEMM 由矩形 grid 直接定位 m,n。MoE 每个专家独立分块，主机按 U 发射，
// GPU 建表并保存 Q，后续同流 GEMM 在读取 tasks[m] 前过滤 m >= Q，避免 D2H 同步。

#include "../grouped_contract/grouped_gemm_contract.h"
#include <cuda_runtime.h>

namespace moe_grouped {
namespace table_detail {

// 完整 warp 同时扫描行数和 M 块数。无效 lane 贡献零，仍参与全部 shuffle。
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

// 单 CTA，blockIdx.x = 0，blockDim.x = 32 * ceil(E/32)。直接调用也需遵守此约定。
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

    // 两个独立的 32 位数组使 warp 0 连续访问不同 bank，其余 warp 读取同址广播。
    // 元数据只读一次，无需 padding、swizzle 或 cp.async 多级流水。
    __shared__ int warp_rows[32];
    __shared__ int warp_tiles[32];
    if (lane == 31) {
        warp_rows[warp] = local.x;
        warp_tiles[warp] = local.y;
    }
    __syncthreads();  // warp 0 读取前，所有 warp 的总和必须可见。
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
    __syncthreads();  // 发布跨 warp 排他前缀，之后各线程可独立结束。
    if (expert >= num_experts) return;

    // threadIdx.x -> expert，减去自身贡献得到全局行起点和独占任务区间起点。
    // 空专家仍写 offsets，循环执行零次。n 由消费端 grid 映射，k 在 GEMM 内归约。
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

// 调用方保证任务表指针非空且容量至少为 U。仅检查发射状态，消费端依赖同流顺序。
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
