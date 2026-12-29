// ============================================================================
// File: gemm_grouped_v3.cu
// Purpose: Generalized (arbitrary E, K, N) FP16/BF16 MoE Grouped GEMM v3 +
//          Fused Gate+Up SwiGLU Epilogue kernel (zero intermediate [R, 2N] HBM).
// Contract:
//   - X[R, K], W[E, N, K] -> Y[R, N] (Y_e = X_e @ W_e^T), FP32 accumulation.
//   - Fused SwiGLU: X[R, K], W_gate[E, N, K], W_up[E, N, K] -> Y[R, N]
//     where Y_e = silu(X_e @ W_gate[e]^T) * (X_e @ W_up[e]^T).
//   - Alignment: 16-byte base alignment, K % 32 == 0, N % 8 == 0, E <= 1024.
//   - Consumes the exact 16B GPU GroupedTaskItem table (BM=64) with zero D2H.
// Target Arch: sm_80 (A100 40MB L2) / sm_89 (RTX 4090 72MB L2) / sm_90 (H100).
// Bottleneck:
//   - Small T / decode: launch latency & N-tile parallelism (uses v3_small 64x64).
//   - Large T / prefill: L2 weight thrashing & Tensor Core pipe (uses v3_persistent
//     64x128 3-stage single-barrier + expert-clustered L2 work ordering).
//   - Gate+Up FFN: eliminates 50% X reads + 100% [R, 2N] intermediate HBM traffic.
// ============================================================================
#include "gemm_grouped.h"
#include <climits>
#include <cstdint>

namespace moe_grouped {
namespace {

constexpr int BM = kBlockM;   // 64 (locked to shared GroupedTaskItem contract)
constexpr int BK = kBlockK;   // 32
constexpr int A_LDM = BK + 8; // +16B padding breaks 32-bank ldmatrix conflicts
constexpr int B_LDM = BK + 8;

template <typename ScalarT>
struct ScalarTraits;

template <>
struct ScalarTraits<half> {
    using Vec2 = half2;
    __device__ __forceinline__ static void mma_m16n8k16(
        float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]));
    }
    __device__ __forceinline__ static Vec2 pack2(float lo, float hi) {
        return __halves2half2(__float2half_rn(lo), __float2half_rn(hi));
    }
};

template <>
struct ScalarTraits<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    __device__ __forceinline__ static void mma_m16n8k16(
        float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]));
    }
    __device__ __forceinline__ static Vec2 pack2(float lo, float hi) {
        return __halves2bfloat162(__float2bfloat16(lo), __float2bfloat16(hi));
    }
};

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

template <typename ScalarT>
__device__ __forceinline__ unsigned smem_u32(const ScalarT* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template <typename ScalarT>
__device__ __forceinline__ void cp_async_16(ScalarT* dst, const ScalarT* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes) : "memory");
}

// ============================================================================
// 1. Generalized 3-stage Single-Barrier Persistent GEMM (BN=128 large / BN=64 small)
// vs v2: removes compile-time E=60/K=2048/N=1408 hardcoding, adds safe N-tail
// zero-fill predication (supports Down Proj K=1408, N=2048 & arbitrary N%8==0),
// and templates fp16/bf16 so DeepSeek-V2-Lite (bf16, E=64) runs natively.
// ============================================================================
template <typename ScalarT, int BN, int STAGES>
struct alignas(16) SharedTilesV3 {
    ScalarT a[STAGES][BM][A_LDM];
    ScalarT b[STAGES][BN][B_LDM];
};

template <typename ScalarT, int BN, int STAGES, int kThreads>
__device__ __forceinline__ void prefetch_v3(
    SharedTilesV3<ScalarT, BN, STAGES>& tiles, int stage,
    const ScalarT* x, const ScalarT* w, int K, int N,
    int k0, int n0, int valid_rows) {
    // 256 threads (BN=128) or 128 threads (BN=64): each thread copies 16B vectors
    // along K (BK/8 = 4 vectors per row). Out-of-bounds M or N rows clamp src to
    // row 0 with src-size=0 so cp.async hardware zero-fills without reading OOB.
    #pragma unroll
    for (int v = threadIdx.x; v < (BM * BK) / kAlignElems; v += kThreads) {
        const int m = v / (BK / kAlignElems);
        const int k = (v % (BK / kAlignElems)) * kAlignElems;
        const bool ok = m < valid_rows;
        cp_async_16(&tiles.a[stage][m][k],
                    x + static_cast<size_t>(ok ? m : 0) * K + k0 + k,
                    ok ? 16 : 0);
    }
    #pragma unroll
    for (int v = threadIdx.x; v < (BN * BK) / kAlignElems; v += kThreads) {
        const int n = v / (BK / kAlignElems);
        const int k = (v % (BK / kAlignElems)) * kAlignElems;
        const bool ok = (n0 + n) < N;
        cp_async_16(&tiles.b[stage][n][k],
                    w + static_cast<size_t>(ok ? n : 0) * K + k0 + k,
                    ok ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <typename ScalarT, int BN, int STAGES>
__device__ __forceinline__ void compute_stage_v3(
    const SharedTilesV3<ScalarT, BN, STAGES>& tiles, int stage,
    int wm, int wn, int lane, float (&acc)[2][4][4]) {
    #pragma unroll
    for (int k = 0; k < BK; k += 16) {
        unsigned a[2][4], b[4][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ScalarT* ptr = &tiles.a[stage][wm + 16 * i + (lane % 16)][k + 8 * (lane / 16)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                         : "r"(smem_u32(ptr)) : "memory");
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ScalarT* ptr = &tiles.b[stage][wn + 8 * j + (lane % 8)][k + 8 * ((lane / 8) % 2)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[j][0]), "=r"(b[j][1])
                         : "r"(smem_u32(ptr)) : "memory");
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ScalarTraits<ScalarT>::mma_m16n8k16(acc[i][j], a[i], b[j]);
            }
        }
    }
}

template <typename ScalarT, int BN, int STAGES, int kThreads>
__device__ __forceinline__ void run_tile_v3(
    SharedTilesV3<ScalarT, BN, STAGES>& tiles,
    const ScalarT* x_base, const ScalarT* w_base, ScalarT* y_base,
    int K, int N, GroupedTaskItem task, int n_tile) {
    // Warp layout: 2 x (BN/32). Each warp computes 32x32 (2x4 m16n8k16 tiles).
    constexpr int kWarpsN = BN / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wm = (warp / kWarpsN) * 32;
    const int wn = (warp % kWarpsN) * 32;
    const int n0 = n_tile * BN;

    const ScalarT* x = x_base + static_cast<size_t>(task.row_start) * K;
    const ScalarT* w = w_base + static_cast<size_t>(task.expert_id) * N * K + static_cast<size_t>(n0) * K;
    ScalarT* y = y_base + static_cast<size_t>(task.row_start) * N;

    float acc[2][4][4] = {};
    const int steps = K / BK;
    // Prime STAGES-1 async buffers (for STAGES=3: step 0 and step 1 if steps>=2)
    prefetch_v3<ScalarT, BN, STAGES, kThreads>(tiles, 0, x, w, K, N, 0, n0, task.valid_rows);
    if (steps > 1) {
        prefetch_v3<ScalarT, BN, STAGES, kThreads>(tiles, 1, x, w, K, N, BK, n0, task.valid_rows);
    }

    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        // Single CTA barrier per K-step: guarantees current stage visible & stage (step-1) consumed.
        __syncthreads();
        if (step + 2 < steps) {
            prefetch_v3<ScalarT, BN, STAGES, kThreads>(
                tiles, (step + 2) % STAGES, x, w, K, N, (step + 2) * BK, n0, task.valid_rows);
        }
        compute_stage_v3<ScalarT, BN, STAGES>(tiles, step % STAGES, wm, wn, lane, acc);
    }

    // 32-bit vectorized store (half2 / bfloat162); N is guaranteed multiple of 8 so global_n+1 < N.
    using Vec2 = typename ScalarTraits<ScalarT>::Vec2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int local_m0 = wm + 16 * i + (lane / 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int global_n = n0 + wn + 8 * j + 2 * (lane % 4);
            const float* c = acc[i][j];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int local_m = local_m0 + 8 * pair;
                if (local_m < task.valid_rows && global_n + 1 < N) {
                    *reinterpret_cast<Vec2*>(&y[static_cast<size_t>(local_m) * N + global_n]) =
                        ScalarTraits<ScalarT>::pack2(c[2 * pair], c[2 * pair + 1]);
                }
            }
        }
    }
}

template <typename ScalarT, int BN, int STAGES, int kThreads>
__global__ void persistent_gemm_v3_kernel(
    const ScalarT* x, const ScalarT* w, ScalarT* y,
    const GroupedTaskItem* tasks, const int32_t* q_ptr,
    int K, int N, int n_tiles) {
    __shared__ SharedTilesV3<ScalarT, BN, STAGES> tiles;
    const int32_t q = *q_ptr;
    if (q <= 0) return;
    const int64_t total_work = static_cast<int64_t>(q) * n_tiles;
    // Expert-clustered L2 work ordering: consecutive work IDs sweep all N tiles of the
    // same M-task (same expert & X rows), keeping active expert count << L2 capacity
    // on both A100 (40 MB L2) and RTX 4090 (72 MB L2).
    for (int64_t id = blockIdx.x; id < total_work; id += gridDim.x) {
        const int task_idx = static_cast<int>(id / n_tiles);
        const int n_tile = static_cast<int>(id % n_tiles);
        run_tile_v3<ScalarT, BN, STAGES, kThreads>(tiles, x, w, y, K, N, tasks[task_idx], n_tile);
        // Protect shared-memory circular buffer before switching to the next task/expert.
        __syncthreads();
    }
}

// ============================================================================
// 2. Fused Gate+Up + SwiGLU Epilogue Grouped GEMM (BM=64, BN=64, BK=32, STAGES=2)
// vs unfused 2x GEMM + SwiGLU:
//   - Reads X[R, K] ONCE per (task, n_tile) instead of twice (50% less X HBM traffic).
//   - Eliminates the ENTIRE [R, 2*N] intermediate write + read between Gate/Up and SwiGLU.
//   - 4 warps (128 threads), 2x2 warp grid (32x32/warp), dual FP32 accumulators
//     acc_gate[2][4][4] + acc_up[2][4][4] = 64 FP32 regs/thread (0 spill).
//   - Shared memory = 2 * (64*40 + 64*40 + 64*40) * 2B = 30,720 B (<= 3 CTA/SM).
// ============================================================================
template <typename ScalarT>
struct alignas(16) SharedTilesSwiGLU {
    ScalarT a[2][BM][A_LDM];
    ScalarT bg[2][64][B_LDM];
    ScalarT bu[2][64][B_LDM];
};

template <typename ScalarT>
__device__ __forceinline__ void prefetch_swiglu(
    SharedTilesSwiGLU<ScalarT>& tiles, int stage,
    const ScalarT* x, const ScalarT* wg, const ScalarT* wu,
    int K, int N, int k0, int n0, int valid_rows) {
    // 128 threads: each thread copies 2 vectors of A, 2 of B_gate, 2 of B_up (all 16B).
    #pragma unroll
    for (int v = threadIdx.x; v < (BM * BK) / kAlignElems; v += 128) {
        const int m = v / (BK / kAlignElems);
        const int k = (v % (BK / kAlignElems)) * kAlignElems;
        const bool ok_m = m < valid_rows;
        cp_async_16(&tiles.a[stage][m][k],
                    x + static_cast<size_t>(ok_m ? m : 0) * K + k0 + k,
                    ok_m ? 16 : 0);
        const bool ok_n = (n0 + m) < N; // BM == BN == 64 so reuse same index m as n
        cp_async_16(&tiles.bg[stage][m][k],
                    wg + static_cast<size_t>(ok_n ? m : 0) * K + k0 + k,
                    ok_n ? 16 : 0);
        cp_async_16(&tiles.bu[stage][m][k],
                    wu + static_cast<size_t>(ok_n ? m : 0) * K + k0 + k,
                    ok_n ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <typename ScalarT>
__device__ __forceinline__ void compute_stage_swiglu(
    const SharedTilesSwiGLU<ScalarT>& tiles, int stage,
    int wm, int wn, int lane,
    float (&acc_g)[2][4][4], float (&acc_u)[2][4][4]) {
    #pragma unroll
    for (int k = 0; k < BK; k += 16) {
        unsigned a[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ScalarT* ptr = &tiles.a[stage][wm + 16 * i + (lane % 16)][k + 8 * (lane / 16)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                         : "r"(smem_u32(ptr)) : "memory");
        }
        // Stream B_gate then B_up against the SAME register-resident A fragments (zero extra A ldmatrix!)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned bg[2];
            const ScalarT* ptr_g = &tiles.bg[stage][wn + 8 * j + (lane % 8)][k + 8 * ((lane / 8) % 2)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(bg[0]), "=r"(bg[1]) : "r"(smem_u32(ptr_g)) : "memory");
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                ScalarTraits<ScalarT>::mma_m16n8k16(acc_g[i][j], a[i], bg);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned bu[2];
            const ScalarT* ptr_u = &tiles.bu[stage][wn + 8 * j + (lane % 8)][k + 8 * ((lane / 8) % 2)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(bu[0]), "=r"(bu[1]) : "r"(smem_u32(ptr_u)) : "memory");
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                ScalarTraits<ScalarT>::mma_m16n8k16(acc_u[i][j], a[i], bu);
            }
        }
    }
}

template <typename ScalarT>
__global__ void persistent_gate_up_swiglu_kernel(
    const ScalarT* x_base, const ScalarT* wg_base, const ScalarT* wu_base,
    ScalarT* y_base, const GroupedTaskItem* tasks, const int32_t* q_ptr,
    int K, int N, int n_tiles) {
    __shared__ SharedTilesSwiGLU<ScalarT> tiles;
    const int32_t q = *q_ptr;
    if (q <= 0) return;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wm = (warp / 2) * 32;
    const int wn = (warp % 2) * 32;
    const int steps = K / BK;
    const int64_t total_work = static_cast<int64_t>(q) * n_tiles;
    using Vec2 = typename ScalarTraits<ScalarT>::Vec2;

    for (int64_t id = blockIdx.x; id < total_work; id += gridDim.x) {
        const GroupedTaskItem task = tasks[id / n_tiles];
        const int n0 = static_cast<int>(id % n_tiles) * 64;

        const ScalarT* x = x_base + static_cast<size_t>(task.row_start) * K;
        const ScalarT* wg = wg_base + static_cast<size_t>(task.expert_id) * N * K + static_cast<size_t>(n0) * K;
        const ScalarT* wu = wu_base + static_cast<size_t>(task.expert_id) * N * K + static_cast<size_t>(n0) * K;
        ScalarT* y = y_base + static_cast<size_t>(task.row_start) * N;

        float acc_g[2][4][4] = {};
        float acc_u[2][4][4] = {};
        prefetch_swiglu<ScalarT>(tiles, 0, x, wg, wu, K, N, 0, n0, task.valid_rows);
        #pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            const int stage = step & 1;
            if (step + 1 < steps) {
                prefetch_swiglu<ScalarT>(tiles, stage ^ 1, x, wg, wu, K, N, (step + 1) * BK, n0, task.valid_rows);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            compute_stage_swiglu<ScalarT>(tiles, stage, wm, wn, lane, acc_g, acc_u);
            __syncthreads();
        }

        // Fused SwiGLU epilogue directly in FP32 registers -> 32-bit vectorized store!
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int local_m0 = wm + 16 * i + (lane / 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int global_n = n0 + wn + 8 * j + 2 * (lane % 4);
                const float* cg = acc_g[i][j];
                const float* cu = acc_u[i][j];
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int local_m = local_m0 + 8 * pair;
                    if (local_m < task.valid_rows && global_n + 1 < N) {
                        const float v0 = fast_silu(cg[2 * pair]) * cu[2 * pair];
                        const float v1 = fast_silu(cg[2 * pair + 1]) * cu[2 * pair + 1];
                        *reinterpret_cast<Vec2*>(&y[static_cast<size_t>(local_m) * N + global_n]) =
                            ScalarTraits<ScalarT>::pack2(v0, v1);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_persistent(
    const ScalarT* x, const ScalarT* w, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream) {
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    if (num_experts <= 0 || K <= 0 || N <= 0 || (K % BK) != 0 || (N % kAlignElems) != 0)
        return cudaErrorInvalidValue;
    if (sm_count <= 0 || blocks_per_sm <= 0 || sm_count > INT_MAX / blocks_per_sm)
        return cudaErrorInvalidValue;
    const int n_tiles = (N + 128 - 1) / 128;
    persistent_gemm_v3_kernel<ScalarT, 128, 3, 256><<<sm_count * blocks_per_sm, 256, 0, stream>>>(
        x, w, y, d_tasks, d_num_tasks, K, N, n_tiles);
    return cudaGetLastError();
}

template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_small(
    const ScalarT* x, const ScalarT* w, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream) {
    if (!x || !w || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    if (num_experts <= 0 || K <= 0 || N <= 0 || (K % BK) != 0 || (N % kAlignElems) != 0)
        return cudaErrorInvalidValue;
    if (sm_count <= 0 || blocks_per_sm <= 0 || sm_count > INT_MAX / blocks_per_sm)
        return cudaErrorInvalidValue;
    const int n_tiles = (N + 64 - 1) / 64;
    persistent_gemm_v3_kernel<ScalarT, 64, 3, 128><<<sm_count * blocks_per_sm, 128, 0, stream>>>(
        x, w, y, d_tasks, d_num_tasks, K, N, n_tiles);
    return cudaGetLastError();
}

template <typename ScalarT>
cudaError_t launch_grouped_gemm_v3_gate_up_swiglu(
    const ScalarT* x, const ScalarT* w_gate, const ScalarT* w_up, ScalarT* y,
    const GroupedTaskItem* d_tasks, const int32_t* d_num_tasks,
    int32_t num_experts, int32_t K, int32_t N,
    int32_t sm_count, int32_t blocks_per_sm, cudaStream_t stream) {
    if (!x || !w_gate || !w_up || !y || !d_tasks || !d_num_tasks) return cudaErrorInvalidValue;
    if (num_experts <= 0 || K <= 0 || N <= 0 || (K % BK) != 0 || (N % kAlignElems) != 0)
        return cudaErrorInvalidValue;
    if (sm_count <= 0 || blocks_per_sm <= 0 || sm_count > INT_MAX / blocks_per_sm)
        return cudaErrorInvalidValue;
    const int n_tiles = (N + 64 - 1) / 64;
    persistent_gate_up_swiglu_kernel<ScalarT><<<sm_count * blocks_per_sm, 128, 0, stream>>>(
        x, w_gate, w_up, y, d_tasks, d_num_tasks, K, N, n_tiles);
    return cudaGetLastError();
}

// Explicit template instantiations for FP16 and BF16
template cudaError_t launch_grouped_gemm_v3_persistent<half>(
    const half*, const half*, half*, const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);
template cudaError_t launch_grouped_gemm_v3_persistent<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);

template cudaError_t launch_grouped_gemm_v3_small<half>(
    const half*, const half*, half*, const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);
template cudaError_t launch_grouped_gemm_v3_small<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);

template cudaError_t launch_grouped_gemm_v3_gate_up_swiglu<half>(
    const half*, const half*, const half*, half*, const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);
template cudaError_t launch_grouped_gemm_v3_gate_up_swiglu<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
    const GroupedTaskItem*, const int32_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t);

}  // namespace moe_grouped
