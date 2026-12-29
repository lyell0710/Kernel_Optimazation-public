// Variable-length MoE Grouped GEMM v1 (64x64x32, 2-stage cp.async + mma.sync.m16n8k16).
// Packed FP16 X[R, 2048], W[60, 1408, 2048] -> Y[R, 1408] with FP32 accumulation.
// Exposes three identical-compute schedulers (Static / Tight / Persistent) over GPU tasks[Q].
#include "gemm_grouped.h"
#include <climits>

namespace moe_grouped {
namespace {

constexpr int BM = kBlockM;
constexpr int BN = kBlockN;
constexpr int BK = kBlockK;
constexpr int N = kOutN;
constexpr int K = kHiddenK;
constexpr int A_LDM = BK + 8;
constexpr int B_LDM = BK + 8;
constexpr int kThreads = 128;
constexpr int kNTiles = (N + BN - 1) / BN;
static_assert(BM == 64 && BN == 64 && BK == 32 && kNumStages == 2,
              "Requires CtaTile<64,64,32,2>");
static_assert(K % BK == 0 && N % BN == 0 && kAlignElems * sizeof(half) == 16,
              "Unmasked weight vectors require complete K and N tiles");

// +8 half bank padding per row avoids ldmatrix SMEM bank conflicts across 8-row groups.
struct alignas(16) SharedTiles {
    half a[kNumStages][BM][A_LDM];
    half b[kNumStages][BN][B_LDM];
};

__device__ __forceinline__ unsigned smem_addr(const half* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void copy16(half* dst, const half* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void prefetch(
    SharedTiles& tiles, int stage, const half* x, const half* w, int k0, int rows) {
    // 128 threads load 2 A-vecs + 2 B-vecs each; invalid tail rows zero-fill via src-size=0.
    #pragma unroll
    for (int v = threadIdx.x; v < BM * BK / kAlignElems; v += kThreads) {
        const int m = v / (BK / kAlignElems);
        const int k = v * kAlignElems % BK;
        const bool valid = m < rows;
        copy16(&tiles.a[stage][m][k], x + (valid ? m : 0) * K + k0 + k,
               valid ? 16 : 0);
    }
    #pragma unroll
    for (int v = threadIdx.x; v < BN * BK / kAlignElems; v += kThreads) {
        const int n = v / (BK / kAlignElems);
        const int k = v * kAlignElems % BK;
        copy16(&tiles.b[stage][n][k], w + n * K + k0 + k, 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// 2x2 warps/CTA, each warp computes 32x32 (2x4 m16n8 tiles); W stored [N, K] loads as col-major W^T.
__device__ __forceinline__ void compute_stage(
    const SharedTiles& tiles, int stage, int wm, int wn, int lane,
    float (&acc)[2][4][4]) {
    #pragma unroll
    for (int k = 0; k < BK; k += 16) {
        unsigned a[2][4], b[4][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const half* ptr = &tiles.a[stage][wm + 16 * i + lane % 16][k + 8 * (lane / 16)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                         : "r"(smem_addr(ptr)) : "memory");
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half* ptr = &tiles.b[stage][wn + 8 * j + (lane % 8)][k + 8 * ((lane / 8) % 2)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(smem_addr(ptr)) : "memory");
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* c = acc[i][j];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
                               "r"(b[j][0]), "r"(b[j][1]));
            }
        }
    }
}

__device__ __forceinline__ void run_tile(
    SharedTiles& tiles, const half* x, const half* w, half* y,
    GroupedTaskItem task, int n_tile) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wm = (warp / 2) * 32;
    const int wn = (warp % 2) * 32;
    const int n0 = n_tile * BN;
    x += static_cast<size_t>(task.row_start) * K;
    w += static_cast<size_t>(task.expert_id) * N * K + static_cast<size_t>(n0) * K;
    y += static_cast<size_t>(task.row_start) * N;

    // Persistent CTAs reset accumulators and double-buffer pipeline per work item.
    float acc[2][4][4] = {};
    prefetch(tiles, 0, x, w, 0, task.valid_rows);
    #pragma unroll 1
    for (int step = 0; step < K / BK; ++step) {
        const int stage = step & 1;
        if (step + 1 < K / BK) {
            prefetch(tiles, stage ^ 1, x, w, (step + 1) * BK, task.valid_rows);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            // Drain final stage before switching tiles in persistent loop.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();  // Make current stage visible across all warps.
        compute_stage(tiles, stage, wm, wn, lane, acc);
        __syncthreads();  // Protect stage until all warps finish reading.
    }

    // Store m16n8 accumulator fragments with valid_rows / N bounds guards.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int local_m = wm + 16 * i + lane / 4 + 8 * (r / 2);
                const int global_n = n0 + wn + 8 * j + 2 * (lane % 4) + r % 2;
                if (local_m < task.valid_rows && global_n < N) {
                    y[local_m * N + global_n] = __float2half_rn(acc[i][j][r]);
                }
            }
        }
    }
}

// StaticGrid=true filters blockIdx.x >= *q on GPU; Tight (false) launches exact Q.
template <bool StaticGrid>
__global__ void grid_gemm(const half* x, const half* w, half* y,
                          const GroupedTaskItem* tasks, const int32_t* q) {
    if (StaticGrid && static_cast<int>(blockIdx.x) >= *q) return;
    __shared__ SharedTiles tiles;
    run_tile(tiles, x, w, y, tasks[blockIdx.x], blockIdx.y);
}

__global__ void persistent_gemm(const half* x, const half* w, half* y,
                                const GroupedTaskItem* tasks, const int32_t* q) {
    __shared__ SharedTiles tiles;
    const int64_t work = static_cast<int64_t>(*q) * kNTiles;
    // Grid-stride over flattened (task, n_tile) pairs with N inner-most for X reuse.
    for (int64_t id = blockIdx.x; id < work; id += gridDim.x) {
        run_tile(tiles, x, w, y, tasks[id / kNTiles], id % kNTiles);
        __syncthreads();  // Guard SMEM reuse before next persistent tile.
    }
}

}  // namespace

cudaError_t launch_grouped_gemm_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream) {
    if (total_rows < 0 || total_rows > INT_MAX - (BM - 1)) return cudaErrorInvalidValue;
    if (total_rows == 0) return cudaSuccess;
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    const dim3 grid(max_m_tiles(total_rows, kNumExperts, BM), kNTiles);
    grid_gemm<true><<<grid, kThreads, 0, stream>>>(x, w, y, d_tasks, d_num_tasks);
    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream) {
    if (exact_q < 0) return cudaErrorInvalidValue;
    if (exact_q == 0) return cudaSuccess;
    if (!x || !w || !y || !d_tasks) return cudaErrorInvalidValue;
    const dim3 grid(exact_q, kNTiles);
    grid_gemm<false><<<grid, kThreads, 0, stream>>>(x, w, y, d_tasks, nullptr);
    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream) {
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    if (sm_count <= 0 || blocks_per_sm <= 0 || sm_count > INT_MAX / blocks_per_sm) {
        return cudaErrorInvalidValue;
    }
    persistent_gemm<<<sm_count * blocks_per_sm, kThreads, 0, stream>>>(
        x, w, y, d_tasks, d_num_tasks);
    return cudaGetLastError();
}

}  // namespace moe_grouped
