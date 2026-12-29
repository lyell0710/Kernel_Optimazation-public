#include <mma.h>
#include <cuda_pipeline.h>
#include "gemm_common.h"
// ============================================================================
// v5: Inline PTX mma.sync.m16n8k16 + ldmatrix + SMEM row padding.
//
// Motivation: Replacing opaque wmma fragments with ldmatrix + PTX mma.sync gives
// explicit shared-memory address control, eliminating the 77.1% shared-memory
// bank-conflict wavefront overhead observed in the wmma baseline under NCU.
//
// Tile geometry: 128x128 CTA tile, 8 warps (2x4), 64x32 per warp, BK=32,
// 2-stage cp.async pipeline.
//
// PTX ISA m16n8k16 fragment layout (g = lane >> 2, t = lane & 3):
//   A (16x16 f16, row-major, 4x .b32): a0=A[g][2t], a1=A[g+8][2t],
//     a2=A[g][2t+8], a3=A[g+8][2t+8].
//   B (16x8 f16, col-major, 2x .b32):  b0=B[2t][g], b1=B[2t+8][g].
//   C (16x8 f32, 4 regs):              c0=D[g][2t], c1=D[g+8][2t],
//     c2=D[g][2t+1], c3=D[g+8][2t+1].
//
// SMEM padding (+8 half = +16B per row: A_LDM=40, B_LDM=136) staggers bank
// indices across the 8 rows loaded by ldmatrix.
// Contract: M, N % 128 == 0 and K % 32 == 0.
// ============================================================================
using namespace nvcuda;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int A_LDM = 40, B_LDM = 136;   // Padded SMEM row strides (32+8 / 128+8 halfs)

// Per-warp fragment counts (64x32 = 4x m16 by 4x n8 -> 16 MMAs per k-step).
constexpr int FRAG_M = 4, FRAG_N = 4;

// ---- Micro-kernel primitives ----------------------------------------------
// ldmatrix.x4 loads four 8x8 row-major A tiles directly into mma registers a0..a3.
// Sub-tile g (lane >> 3) has row offset (g & 1) * 8 and col offset (g >> 1) * 8.
__device__ __forceinline__ void ldmatrix_a4(uint32_t a[4], const half* As,
                                            int row, int col) {
    int lane = threadIdx.x & 31;
    int r = lane & 7, g = lane >> 3;
    const half* addr = &As[(row + (g & 1) * 8 + r) * A_LDM + col + (g >> 1) * 8];
    uint32_t s = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(s));
}

// ldmatrix.x4.trans transposes four 8x8 tiles from row-major Bs into two n8 pairs:
// output register order = {n0_b0, n0_b1, n1_b0, n1_b1}.
__device__ __forceinline__ void ldmatrix_b4_trans(uint32_t b[4], const half* Bs,
                                                  int krow, int ncol) {
    int lane = threadIdx.x & 31;
    int r = lane & 7, g = lane >> 3;   // Sub-tile g: K half = g & 1, N offset = g >> 1
    const half* addr = &Bs[(krow + (g & 1) * 8 + r) * B_LDM + ncol + (g >> 1) * 8];
    uint32_t s = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(s));
}

// mma.sync.aligned.m16n8k16: FP32 accumulation with FP16 A/B operands.
__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- Cooperative cp.async prefetch with padded SMEM strides ---------------
__device__ __forceinline__ void load_tile_async5(
    half (*As)[A_LDM], half (*Bs)[B_LDM],
    const half* A, const half* B, int N, int K,
    int bm, int bn, int k0, int tid, int nthr) {
    for (int t = tid; t < BM * BK / 8; t += nthr) {
        int r = (t * 8) / BK, c = (t * 8) % BK;
        __pipeline_memcpy_async(&As[r][c], &A[(bm + r) * K + k0 + c], 16);
    }
    for (int t = tid; t < BK * BN / 8; t += nthr) {
        int r = (t * 8) / BN, c = (t * 8) % BN;
        __pipeline_memcpy_async(&Bs[r][c], &B[(k0 + r) * N + bn + c], 16);
    }
    __pipeline_commit();
}

__global__ void gemm_v5_kernel(const half* A, const half* B, half* C,
                               int M, int N, int K) {
    __shared__ half As[2][BM][A_LDM], Bs[2][BK][B_LDM];   // Double-buffered: 20 + 17 = 37 KB
    const int warp_id = threadIdx.x / 32;
    const int wr = warp_id / 4, wc = warp_id % 4;   // 64x32 warp tile
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const int lane = threadIdx.x & 31;

    // 16 FP32 accumulators (4x4), resident in registers for the full K loop.
    float acc[FRAG_M][FRAG_N][4];
    #pragma unroll
    for (int m = 0; m < FRAG_M; ++m)
        #pragma unroll
        for (int n = 0; n < FRAG_N; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.f;

    load_tile_async5(As[0], Bs[0], A, B, N, K, bm, bn, 0,
                     threadIdx.x, blockDim.x);
    int p = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K)
            load_tile_async5(As[p ^ 1], Bs[p ^ 1], A, B, N, K,
                             bm, bn, k0 + BK, threadIdx.x, blockDim.x);
        __pipeline_wait_prior(k0 + BK < K ? 1 : 0);
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[FRAG_M][4], b[FRAG_N][2];
            #pragma unroll
            for (int m = 0; m < FRAG_M; ++m)
                ldmatrix_a4(a[m], &As[p][wr * 64 + m * 16][0], 0, kk);
            #pragma unroll
            for (int np = 0; np < FRAG_N / 2; ++np) {
                uint32_t b4[4];
                ldmatrix_b4_trans(b4, &Bs[p][kk][0], 0, wc * 32 + np * 16);
                b[np * 2][0] = b4[0]; b[np * 2][1] = b4[1];
                b[np * 2 + 1][0] = b4[2]; b[np * 2 + 1][1] = b4[3];
            }
            #pragma unroll
            for (int m = 0; m < FRAG_M; ++m)
                #pragma unroll
                for (int n = 0; n < FRAG_N; ++n)
                    mma_m16n8k16(acc[m][n], a[m], b[n]);
        }
        __syncthreads();
        p ^= 1;
    }
    // Epilogue writeback matching mma.sync D fragment coordinates:
    //   c0=D[g][2t], c1=D[g][2t+1], c2=D[g+8][2t], c3=D[g+8][2t+1].
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int m = 0; m < FRAG_M; ++m)
        #pragma unroll
        for (int n = 0; n < FRAG_N; ++n) {
            int r0 = bm + wr * 64 + m * 16 + g;
            int c0 = bn + wc * 32 + n * 8 + 2 * t;
            half* dst = &C[r0 * N + c0];
            dst[0] = __float2half(acc[m][n][0]);       // c0 = D[g][2t]
            dst[1] = __float2half(acc[m][n][1]);       // c1 = D[g][2t+1]
            dst[8 * N] = __float2half(acc[m][n][2]);   // c2 = D[g+8][2t]
            dst[8 * N + 1] = __float2half(acc[m][n][3]); // c3 = D[g+8][2t+1]
        }
}
void gemm_v5(const half* A, const half* B, half* C, int M, int N, int K) {
    dim3 blk(256), grd(N / BN, M / BM);
    gemm_v5_kernel<<<grd, blk>>>(A, B, C, M, N, K);
}
