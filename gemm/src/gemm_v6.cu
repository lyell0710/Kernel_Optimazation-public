#include <mma.h>
#include <cuda_pipeline.h>
#include "gemm_common.h"
// ============================================================================
// v6: Layered Policy-Templated Tensor Core GEMM (CUTLASS-inspired hierarchy)
//
// Decomposes the GEMM into orthogonal compile-time policies:
//   1. CTA policy      (CtaTile): BM/BN/BK tile geometry & pipeline STAGES
//   2. Warp policy     (WarpArr): WARPS_M x WARPS_N tile partitioning
//   3. Instruction     (helpers): ldmatrix + mma.sync.m16n8k16 primitives
//   4. Epilogue policy (Epi):     Identity or fused Bias + SiLU
//
// Orthogonal capabilities built on top of the policy hierarchy:
//   - Deterministic Split-K: partitions K across grid.z into an FP32 workspace
//     followed by a reduction kernel (avoids non-deterministic FP32 atomicAdd).
//   - Epilogue Fusion: fuses bias addition + SiLU in registers before store,
//     saving one full global read/write pass over C.
//
// Contract: M % BM == 0, N % BN == 0, K % BK == 0 (and K % (BK*split) == 0).
// ============================================================================
using namespace nvcuda;

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// -- Policy Layer 1: CTA tile geometry & pipeline depth ----------------------
template <int BM_, int BN_, int BK_, int STAGES_>
struct CtaTile {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BK % 16 == 0,
                  "CTA tile dimensions must be multiples of the mma.sync shape");
    // +8 half (+16B) SMEM row padding eliminates 8-row ldmatrix bank conflicts.
    static constexpr int A_LDM = BK + 8;
    static constexpr int B_LDM = BN + 8;
};

// -- Policy Layer 2: Warp partitioning within the CTA tile -------------------
template <int WM_, int WN_>
struct WarpArr {
    static constexpr int WM = WM_, WN = WN_;
    static constexpr int WARPS = WM * WN;
    static constexpr int THREADS = WARPS * 32;
};

// -- Epilogue policy ---------------------------------------------------------
enum class Epi { Identity, BiasSilu };

// -- Policy Layer 3: Instruction primitives (ldmatrix + mma.sync) ------------
// ldmatrix.x4 loads four 8x8 row-major A sub-tiles directly into mma a0..a3.
template <class CTA>
__device__ __forceinline__ void ldmatrix_a4(uint32_t a[4], const half* As,
                                            int row, int col) {
    const int lane = threadIdx.x & 31;
    const int r = lane & 7, g = lane >> 3;
    const half* addr = &As[(row + (g & 1) * 8 + r) * CTA::A_LDM + col + (g >> 1) * 8];
    uint32_t s = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(s));
}

// ldmatrix.x4.trans transposes four 8x8 tiles from row-major Bs into mma b0/b1.
template <class CTA>
__device__ __forceinline__ void ldmatrix_b4_trans(uint32_t b[4], const half* Bs,
                                                  int krow, int ncol) {
    const int lane = threadIdx.x & 31;
    const int r = lane & 7, g = lane >> 3;
    const half* addr = &Bs[(krow + (g & 1) * 8 + r) * CTA::B_LDM + ncol + (g >> 1) * 8];
    uint32_t s = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(s));
}

__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Issue cp.async transfers without committing so the caller maintains the
// invariant of exactly one commit group per k-step (see pipeline note below).
// Unrolled vs non-unrolled variants are separated into distinct helpers to
// avoid nvcc warning #128-D (unreachable loop) across template instantiations.
template <class CTA>
__device__ __forceinline__ void issue_tile_load_unroll(half (*As)[CTA::A_LDM],
                                                       half (*Bs)[CTA::B_LDM],
                                                       const half* __restrict__ A,
                                                       const half* __restrict__ B,
                                                       int N, int K, int bm, int bn,
                                                       int k0, int tid, int nthr) {
    for (int t = tid; t < CTA::BM * CTA::BK / 8; t += nthr) {
        int r = (t * 8) / CTA::BK, c = (t * 8) % CTA::BK;
        __pipeline_memcpy_async(&As[r][c], &A[(bm + r) * K + k0 + c], 16);
    }
    for (int t = tid; t < CTA::BK * CTA::BN / 8; t += nthr) {
        int r = (t * 8) / CTA::BN, c = (t * 8) % CTA::BN;
        __pipeline_memcpy_async(&Bs[r][c], &B[(k0 + r) * N + bn + c], 16);
    }
}

template <class CTA>
__device__ __forceinline__ void issue_tile_load_no_unroll(half (*As)[CTA::A_LDM],
                                                          half (*Bs)[CTA::B_LDM],
                                                          const half* __restrict__ A,
                                                          const half* __restrict__ B,
                                                          int N, int K, int bm, int bn,
                                                          int k0, int tid, int nthr) {
#pragma unroll 1
    for (int t = tid; t < CTA::BM * CTA::BK / 8; t += nthr) {
        int r = (t * 8) / CTA::BK, c = (t * 8) % CTA::BK;
        __pipeline_memcpy_async(&As[r][c], &A[(bm + r) * K + k0 + c], 16);
    }
#pragma unroll 1
    for (int t = tid; t < CTA::BK * CTA::BN / 8; t += nthr) {
        int r = (t * 8) / CTA::BN, c = (t * 8) % CTA::BN;
        __pipeline_memcpy_async(&Bs[r][c], &B[(k0 + r) * N + bn + c], 16);
    }
}

template <class CTA, bool COPY_UNROLL = true>
__device__ __forceinline__ void issue_tile_load(half (*As)[CTA::A_LDM],
                                                half (*Bs)[CTA::B_LDM],
                                                const half* __restrict__ A,
                                                const half* __restrict__ B,
                                                int N, int K, int bm, int bn,
                                                int k0, int tid, int nthr) {
    // Controlled ablation toggle: COPY_UNROLL=false isolates cp.async unrolling
    // codegen impact (16 vs 4 static LDGSTS instructions on RTX 4090).
    if constexpr (COPY_UNROLL)
        issue_tile_load_unroll<CTA>(As, Bs, A, B, N, K, bm, bn, k0, tid, nthr);
    else
        issue_tile_load_no_unroll<CTA>(As, Bs, A, B, N, K, bm, bn, k0, tid, nthr);
}

// -- Main Kernel -------------------------------------------------------------
template <class CTA, class WA, Epi EK, bool SPLITK, bool CONSTWAIT = true,
          bool STATICSMEM = false, bool CONDCOMMIT = false,
          bool COPY_UNROLL = true>
__global__ void gemm_v6_kernel(const half* __restrict__ A,
                               const half* __restrict__ B,
                               const half* __restrict__ bias,
                               float* __restrict__ Ws,
                               half* __restrict__ C,
                               int M, int N, int K, int split) {
    constexpr int BM = CTA::BM, BN = CTA::BN, BK = CTA::BK, ST = CTA::STAGES;
    constexpr int WM = BM / WA::WM;          // Per-warp M span
    constexpr int WN = BN / WA::WN;          // Per-warp N span
    constexpr int FM = WM / 16, FN = WN / 8; // Per-warp fragment counts

    // Dynamic shared memory allows STAGES >= 3 (> 48 KB static SMEM cap, e.g.
    // 55.5 KB for 128x128x32 s=3) via cudaFuncAttributeMaxDynamicSharedMemorySize.
    extern __shared__ char smem_raw[];
    half* As_all;
    half* Bs_all;
    if constexpr (STATICSMEM) {
        // Control arm: static SMEM (valid only when footprint <= 48 KB, e.g. s=2).
        __shared__ half sAs[ST][BM][CTA::A_LDM];
        __shared__ half sBs[ST][BK][CTA::B_LDM];
        As_all = &sAs[0][0][0];
        Bs_all = &sBs[0][0][0];
    } else {
        As_all = reinterpret_cast<half*>(smem_raw);
        Bs_all = As_all + (size_t)ST * BM * CTA::A_LDM;
    }
    // Each pipeline stage occupies a contiguous slice at offset s * stage_elems.

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wr = warp / WA::WN, wc = warp % WA::WN;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    auto As = [&](int s) {
        return reinterpret_cast<half(*)[CTA::A_LDM]>(As_all + (size_t)s * BM * CTA::A_LDM);
    };
    auto Bs = [&](int s) {
        return reinterpret_cast<half(*)[CTA::B_LDM]>(Bs_all + (size_t)s * BK * CTA::B_LDM);
    };

    const int k_per = K / split;                          // Full K when split == 1
    const int k_lo = SPLITK ? blockIdx.z * k_per : 0;
    const int k_hi = SPLITK ? k_lo + k_per : K;

    float acc[FM][FN][4];
#pragma unroll
    for (int m = 0; m < FM; ++m)
#pragma unroll
        for (int n = 0; n < FN; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.f;

    // -- Software pipeline: prime ST-1 stages, then overlap prefetch + compute.
    // Invariant: __pipeline_wait_prior(N) waits until at most N commit groups
    // remain in flight. Always issuing __pipeline_commit() on every k-step
    // (including tail no-op steps) keeps in-flight group counts invariant for
    // STAGES >= 3 so wait_prior(ST - 1) never returns early on an incomplete stage.
    for (int s = 0; s < ST - 1; ++s) {
        if (k_lo + s * BK < k_hi)
            issue_tile_load<CTA, COPY_UNROLL>(As(s), Bs(s), A, B, N, K, bm, bn, k_lo + s * BK,
                                 tid, WA::THREADS);
        __pipeline_commit();          // Always commit to preserve in-flight count
    }

    int p = 0;
    for (int k0 = k_lo; k0 < k_hi; k0 += BK) {
        // Prefetch before waiting so the next tile overlaps with wait + MMA.
        const int knext = k0 + (ST - 1) * BK;
        if (knext < k_hi)
            issue_tile_load<CTA, COPY_UNROLL>(As((p + ST - 1) % ST), Bs((p + ST - 1) % ST),
                                 A, B, N, K, bm, bn, knext, tid, WA::THREADS);
        if (!CONDCOMMIT) {
            __pipeline_commit();      // Constant commit invariant
        } else if (knext < k_hi) {
            __pipeline_commit();      // Control arm: conditional commit (v5 style)
        }
        // Wait for the oldest in-flight stage (stage p) before reading SMEM.
        if (CONDCOMMIT) {
            // Control arm: variable wait count paired with conditional commit.
            const int w = (knext < k_hi) ? (ST - 1) : (ST - 2);
            __pipeline_wait_prior(w);
        } else if (CONSTWAIT) {
            __pipeline_wait_prior(ST - 1);      // Compile-time immediate wait_group
        } else {
            // Control arm: runtime-valued wait argument.
            const int w = (knext < k_hi) ? (ST - 1) : (ST - 1);
            __pipeline_wait_prior(w);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[FM][4], b[FN][2];
#pragma unroll
            for (int m = 0; m < FM; ++m)
                ldmatrix_a4<CTA>(a[m], &As(p)[wr * WM + m * 16][0], 0, kk);
#pragma unroll
            for (int np = 0; np < FN / 2; ++np) {
                uint32_t b4[4];
                ldmatrix_b4_trans<CTA>(b4, &Bs(p)[kk][0], 0, wc * WN + np * 16);
                b[np * 2][0] = b4[0]; b[np * 2][1] = b4[1];
                b[np * 2 + 1][0] = b4[2]; b[np * 2 + 1][1] = b4[3];
            }
#pragma unroll
            for (int m = 0; m < FM; ++m)
#pragma unroll
                for (int n = 0; n < FN; ++n) mma_m16n8k16(acc[m][n], a[m], b[n]);
        }
        __syncthreads();                                   // Finish SMEM reads before overwrite
        p = (p + 1) % ST;
    }

    // -- Epilogue: mma.sync D fragment layout --------------------------------
    //   c0=D[g][2t], c1=D[g][2t+1], c2=D[g+8][2t], c3=D[g+8][2t+1].
    const int g = (tid & 31) >> 2, t = tid & 3;
#pragma unroll
    for (int m = 0; m < FM; ++m)
#pragma unroll
        for (int n = 0; n < FN; ++n) {
            const int r0 = bm + wr * WM + m * 16 + g;
            const int c0 = bn + wc * WN + n * 8 + 2 * t;
            if (SPLITK) {
                // Write FP32 partial sums to workspace for the reduction pass.
                float* w0 = &Ws[((size_t)blockIdx.z * M + r0) * N + c0];
                w0[0] = acc[m][n][0];
                w0[1] = acc[m][n][1];
                float* w1 = w0 + (size_t)8 * N;
                w1[0] = acc[m][n][2];
                w1[1] = acc[m][n][3];
            } else {
                half* d0 = &C[(size_t)r0 * N + c0];
                half* d1 = d0 + (size_t)8 * N;
                if (EK == Epi::BiasSilu) {
                    const float b0 = __half2float(bias[c0]);
                    const float b1 = __half2float(bias[c0 + 1]);
                    d0[0] = __float2half(silu(acc[m][n][0] + b0));
                    d0[1] = __float2half(silu(acc[m][n][1] + b1));
                    d1[0] = __float2half(silu(acc[m][n][2] + b0));
                    d1[1] = __float2half(silu(acc[m][n][3] + b1));
                } else {
                    d0[0] = __float2half(acc[m][n][0]);
                    d0[1] = __float2half(acc[m][n][1]);
                    d1[0] = __float2half(acc[m][n][2]);
                    d1[1] = __float2half(acc[m][n][3]);
                }
            }
        }
}

// Deterministic Split-K reduction: sums `split` FP32 partial buffers,
// applies the epilogue, and stores FP16 output C (memory-bandwidth bound).
template <Epi EK>
__global__ void gemm_v6_splitk_reduce_kernel(const float* __restrict__ Ws,
                                             const half* __restrict__ bias,
                                             half* __restrict__ C,
                                             int M, int N, int split) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N;
    if (i >= total) return;
    float s = 0.f;
    for (int z = 0; z < split; ++z) s += Ws[(size_t)z * total + i];
    if (EK == Epi::BiasSilu) s = silu(s + __half2float(bias[i % N]));
    C[i] = __float2half(s);
}

// -- Host-side policy instantiations -----------------------------------------
using V6_128x128x32 = CtaTile<128, 128, 32, 2>;
using V6_256x128x32 = CtaTile<256, 128, 32, 2>;
using V6_128x64x32  = CtaTile<128, 64, 32, 2>;
using V6_128x128x32s3 = CtaTile<128, 128, 32, 3>;

template <class CTA, class WA, Epi EK>
static void launch_v6(const half* A, const half* B, const half* bias, half* C,
                      int M, int N, int K) {
    constexpr int SMEM = CTA::STAGES * CTA::BM * CTA::A_LDM * 2
                       + CTA::STAGES * CTA::BK * CTA::B_LDM * 2;
    auto kern = gemm_v6_kernel<CTA, WA, EK, false>;
    // Configure dynamic SMEM limit once per template instantiation.
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        configured = true;
    }
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, WA::THREADS, SMEM>>>(A, B, bias, nullptr, C, M, N, K, 1);
}

// Control arm: runtime wait_prior count (all other code identical to gemm_v6).
void gemm_v6_runtime_wait(const half* A, const half* B, half* C, int M, int N, int K) {
    using CTA = V6_128x128x32; using W = WarpArr<2, 4>;
    constexpr int SMEM = CTA::STAGES * CTA::BM * CTA::A_LDM * 2
                       + CTA::STAGES * CTA::BK * CTA::B_LDM * 2;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, false, false>;
    static bool cfg = false;
    if (!cfg) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); cfg = true; }
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, W::THREADS, SMEM>>>(A, B, nullptr, nullptr, C, M, N, K, 1);
}

// Control arm: static SMEM allocation (isolates dynamic vs. static SMEM).
void gemm_v6_static_smem(const half* A, const half* B, half* C, int M, int N, int K) {
    using CTA = V6_128x128x32; using W = WarpArr<2, 4>;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, false, true, true>;
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, W::THREADS, 0>>>(A, B, nullptr, nullptr, C, M, N, K, 1);
}

// Control arm: conditional commit + dynamic wait count (matches v5 pipeline).
void gemm_v6_cond_commit(const half* A, const half* B, half* C, int M, int N, int K) {
    using CTA = V6_128x128x32; using W = WarpArr<2, 4>;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, false, true, false, true>;
    constexpr int SMEM = CTA::STAGES * CTA::BM * CTA::A_LDM * 2
                       + CTA::STAGES * CTA::BK * CTA::B_LDM * 2;
    static bool cfg = false;
    if (!cfg) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); cfg = true; }
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, W::THREADS, SMEM>>>(A, B, nullptr, nullptr, C, M, N, K, 1);
}

// Control arm: disable cp.async copy-loop unrolling (isolates LDGSTS width).
void gemm_v6_nounroll_copy(const half* A, const half* B, half* C, int M, int N, int K) {
    using CTA = V6_128x128x32; using W = WarpArr<2, 4>;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, false, true, false, false, false>;
    constexpr int SMEM = CTA::STAGES * CTA::BM * CTA::A_LDM * 2
                       + CTA::STAGES * CTA::BK * CTA::B_LDM * 2;
    static bool cfg = false;
    if (!cfg) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); cfg = true; }
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, W::THREADS, SMEM>>>(A, B, nullptr, nullptr, C, M, N, K, 1);
}

void gemm_v6(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<V6_128x128x32, WarpArr<2, 4>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// Control arm: 64x64x32 CTA tile (AI = 32 FLOP/B) to isolate tile geometry vs.
// narrow WGMMA instruction overhead on Hopper.
void gemm_v6_tile64(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<CtaTile<64, 64, 32, 2>, WarpArr<2, 2>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// Alternate warp layout (2x4 -> 1x8) verifying policy layer 2 orthogonality.
void gemm_v6_warp1x8(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<V6_128x128x32, WarpArr<1, 8>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// 3-stage pipeline (STAGES 2 -> 3) verifying policy layer 1 orthogonality.
void gemm_v6_stages3(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<V6_128x128x32s3, WarpArr<2, 4>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// Fused epilogue (bias + SiLU).
void gemm_v6_bias_silu(const half* A, const half* B, const half* bias, half* C,
                       int M, int N, int K) {
    launch_v6<V6_128x128x32, WarpArr<2, 4>, Epi::BiasSilu>(A, B, bias, C, M, N, K);
}

// Deterministic Split-K (for small M*N and large K; Ws requires split*M*N FP32).
void gemm_v6_splitk(const half* A, const half* B, float* Ws, half* C,
                    int M, int N, int K, int split) {
    using CTA = V6_128x128x32;
    using W = WarpArr<2, 4>;
    constexpr int SMEM = CTA::STAGES * CTA::BM * CTA::A_LDM * 2
                       + CTA::STAGES * CTA::BK * CTA::B_LDM * 2;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, true>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        configured = true;
    }
    dim3 grid(N / CTA::BN, M / CTA::BM, split);
    kern<<<grid, W::THREADS, SMEM>>>(A, B, nullptr, Ws, C, M, N, K, split);
    const size_t total = (size_t)M * N;
    gemm_v6_splitk_reduce_kernel<Epi::Identity>
        <<<(unsigned)((total + 255) / 256), 256>>>(Ws, nullptr, C, M, N, split);
}
