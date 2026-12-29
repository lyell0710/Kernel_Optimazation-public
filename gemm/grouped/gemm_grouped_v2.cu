// Variable-length MoE Grouped GEMM v2 (64x128x32, 3-stage cp.async, half2 epilogue).
// Halves A reload traffic along N (11 N-tiles vs 22 in v1) and fits 2 CTAs/SM in 90 KiB SMEM.
#include "gemm_grouped.h"
#include <climits>

namespace moe_grouped {
namespace {

constexpr int BM = kBlockM;
constexpr int BN = 128;
constexpr int STAGES = 3;
constexpr int BK = kBlockK;
constexpr int N = kOutN;
constexpr int K = kHiddenK;
constexpr int A_LDM = BK + 8;
constexpr int B_LDM = BK + 8;
constexpr int kThreads = 256;
constexpr int kNTilesV2 = (N + BN - 1) / BN;
static_assert(BM == 64 && BN == 128 && BK == 32 && STAGES == 3);
static_assert(K == 2048 && N == 1408 && N % BN == 0 && kNTilesV2 == 11);
static_assert(kAlignElems * sizeof(half) == 16 && BM * BK == kThreads * kAlignElems);
static_assert(kThreads / 32 == (BM / 32) * (BN / 32));

// 1. Wide 64x128 tile reuses A across 4 warp columns; +8 half padding eliminates bank conflicts.
struct alignas(16) SharedTilesV2 {
    half a[STAGES][BM][A_LDM];
    half b[STAGES][BN][B_LDM];
};
// 2 CTAs use 90 KiB static SMEM, fitting sm_89's 100 KiB/SM limit.
static_assert(sizeof(SharedTilesV2) == 46080);

__device__ __forceinline__ unsigned smem_addr(const half* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void copy16(half* dst, const half* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void prefetch(
    SharedTilesV2& tiles, int stage, const half* x, const half* w, int k0, int rows) {
    // Each thread copies 1 A vector + 2 B vectors; tail rows zero-fill via src-size=0.
    const int row = threadIdx.x / (BK / kAlignElems);
    const int k = threadIdx.x % (BK / kAlignElems) * kAlignElems;
    const bool valid = row < rows;
    copy16(&tiles.a[stage][row][k], x + (valid ? row : 0) * K + k0 + k,
           valid ? 16 : 0);
    #pragma unroll
    for (int offset = 0; offset < BN; offset += BM) {
        const int n = row + offset;
        copy16(&tiles.b[stage][n][k], w + n * K + k0 + k, 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// 2x4 warps/CTA, each warp computes 32x32 (2x4 m16n8 tiles); W stored [N, K] loads as col-major W^T.
__device__ __forceinline__ void compute_stage(
    const SharedTilesV2& tiles, int stage, int wm, int wn, int lane,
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
    SharedTilesV2& tiles, const half* x, const half* w, half* y,
    GroupedTaskItem task, int n_tile) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wm = (warp / 4) * 32;
    const int wn = (warp % 4) * 32;
    const int n0 = n_tile * BN;
    x += static_cast<size_t>(task.row_start) * K;
    w += static_cast<size_t>(task.expert_id) * N * K + static_cast<size_t>(n0) * K;
    y += static_cast<size_t>(task.row_start) * N;

    // 2. 3-stage cp.async pipeline (single __syncthreads per step).
    float acc[2][4][4] = {};
    prefetch(tiles, 0, x, w, 0, task.valid_rows);
    prefetch(tiles, 1, x, w, BK, task.valid_rows);
    constexpr int steps = K / BK;
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        // Single barrier ensures current stage is ready and (step-1) slot is safe to refill.
        __syncthreads();
        if (step + 2 < steps) {
            prefetch(tiles, (step + 2) % STAGES, x, w, (step + 2) * BK, task.valid_rows);
        }
        compute_stage(tiles, step % STAGES, wm, wn, lane, acc);
    }

    // 3. Vectorized half2 epilogue store.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int local_m0 = wm + 16 * i + lane / 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int global_n = n0 + wn + 8 * j + 2 * (lane % 4);
            const float* c = acc[i][j];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int local_m = local_m0 + 8 * pair;
                if (local_m < task.valid_rows && global_n + 1 < N) {
                    *reinterpret_cast<half2*>(&y[local_m * N + global_n]) =
                        __halves2half2(__float2half_rn(c[2 * pair]),
                                       __float2half_rn(c[2 * pair + 1]));
                }
            }
        }
    }
}

// StaticGrid=true filters blockIdx.x >= *q on GPU; Tight (false) launches exact Q.
template <bool StaticGrid>
__global__ void grid_gemm_v2(const half* x, const half* w, half* y,
                          const GroupedTaskItem* tasks, const int32_t* q) {
    if (StaticGrid && static_cast<int>(blockIdx.x) >= *q) return;
    __shared__ SharedTilesV2 tiles;
    run_tile(tiles, x, w, y, tasks[blockIdx.x], blockIdx.y);
}

__global__ void persistent_gemm_v2(const half* x, const half* w, half* y,
                                const GroupedTaskItem* tasks, const int32_t* q) {
    __shared__ SharedTilesV2 tiles;
    const int64_t work = static_cast<int64_t>(*q) * kNTilesV2;
    // Grid-stride over flattened (task, n_tile) pairs with N inner-most for X reuse.
    for (int64_t id = blockIdx.x; id < work; id += gridDim.x) {
        run_tile(tiles, x, w, y, tasks[id / kNTilesV2], id % kNTilesV2);
        __syncthreads();  // Guard 3-stage SMEM reuse before next persistent tile.
    }
}

}  // namespace

cudaError_t launch_grouped_gemm_v2_static(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t total_rows, cudaStream_t stream) {
    if (total_rows < 0 || total_rows > INT_MAX - (BM - 1)) return cudaErrorInvalidValue;
    if (total_rows == 0) return cudaSuccess;
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    const dim3 grid(max_m_tiles(total_rows, kNumExperts, BM), kNTilesV2);
    grid_gemm_v2<true><<<grid, kThreads, 0, stream>>>(x, w, y, d_tasks, d_num_tasks);
    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm_v2_tight(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    int32_t exact_q, cudaStream_t stream) {
    if (exact_q < 0) return cudaErrorInvalidValue;
    if (exact_q == 0) return cudaSuccess;
    if (!x || !w || !y || !d_tasks) return cudaErrorInvalidValue;
    const dim3 grid(exact_q, kNTilesV2);
    grid_gemm_v2<false><<<grid, kThreads, 0, stream>>>(x, w, y, d_tasks, nullptr);
    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm_v2_persistent(
    const half* x, const half* w, half* y, const GroupedTaskItem* d_tasks,
    const int32_t* d_num_tasks, int32_t sm_count, int32_t blocks_per_sm,
    cudaStream_t stream) {
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    if (sm_count <= 0 || blocks_per_sm <= 0 || sm_count > INT_MAX / blocks_per_sm) {
        return cudaErrorInvalidValue;
    }
    persistent_gemm_v2<<<sm_count * blocks_per_sm, kThreads, 0, stream>>>(
        x, w, y, d_tasks, d_num_tasks);
    return cudaGetLastError();
}

}  // namespace moe_grouped
