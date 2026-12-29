// ============================================================================
// File: hopper_v8_contract.h
// Purpose: Shared ABI, problem geometry, performance ladder gates, numerical
//          verification thresholds, and CSV schema contract for Phase-2 Hopper
//          Native Heavy GEMM (WGMMA Large-N + TMA 2D + Warp Specialization).
//
// Tensor Contract:
//   - Operation: D[M, N] = A[M, K] * B_nk[N, K]^T   (FP16 I/O, FP32 Accum)
//   - A:    [M, K] row-major FP16 (K contiguous, 16-byte / 8-elem aligned)
//   - B_nk: [N, K] K-major   FP16 (K contiguous, 16-byte / 8-elem aligned;
//           logically B[K, N] stored transposed so both A and B_nk use uniform
//           K-major 128B swizzled SMEM descriptors and 2D TMA box loads).
//   - B_kn: [K, N] row-major FP16 (optional companion buffer when comparing
//           against legacy row-major v6 interface in the same process).
//   - D:    [M, N] row-major FP16 (N contiguous, 16-byte / 8-elem aligned)
//
// Target Arch:
//   - sm_90a (NVIDIA H100 SXM5 80GB HBM3; MUST compile with explicit
//     `-gencode arch=compute_90a,code=sm_90a` — `-arch=sm_90a` alone emits
//     `.target sm_90` PTX and fails ptxas check on `wgmma.*` / `setmaxnreg.*`).
//   - Compatible with CUDA 12.3+ / CUDA 13.x (avoids removed `clockRate` /
//     `memoryClockRate` fields in `cudaDeviceProp`).
//
// Bottleneck & Design Regime:
//   - Primary 4096^3 FP16 GEMM has Arithmetic Intensity = 4096 / 3 = 1365.3
//     FLOP/Byte >> H100 Ridge Point (~295 FLOP/Byte @ 989 TFLOPS / 3.35 TB/s)
//     -> Strictly Compute / Tensor Core Issue & Math-Pipe Utilization Bound.
//   - Historical H100 baselines (measured in EXP-K13 & docs/hopper/wgmma_v7_notes.md,
//     NVIDIA H100 80GB HBM3, CUDA 13.0.3, 4096^3 FP16, 3-round mean):
//       * cuBLAS (`nvjet_sm90_hsh_256x128_64x4_...`): 794.1 TFLOPS (100.0%)
//       * CUTLASS 3.x SM90 Example 48 (FP16, WGMMA+TMA+WS): 423.6 TFLOPS (53.4%)
//       * Hand-written v6 (`sm_90`, `mma.sync` + `cp.async`, 128x128x32): 284.9 TFLOPS (35.9%)
//       * Hand-written v6_tile64 (`sm_90`, `mma.sync` control arm, 64x64x32): 154.4 TFLOPS (19.4%)
//       * Legacy v7 (`sm_90a`, `wgmma m64n8k16`, no swizzle/TMA/WS): 68.9 TFLOPS (8.7%)
//
// // vs v6: Moves from warp-synchronous `mma.sync.m16n8k16` + `ldmatrix` +
//           `cp.async` (`sm_90`) to warpgroup-asynchronous `wgmma.mma_async`
//           (`_SS` directly reading 128B-swizzled SMEM without `ldmatrix`),
//           hardware 2D TMA (`cp.async.bulk.tensor.2d`), `mbarrier` ring, and
//           Producer/Consumer Warp Specialization with `setmaxnreg` (`sm_90a`).
// // vs v7: Fixes v7's three root-cause bottlenecks:
//           (1) Upgrades narrow `m64n8k16` (16x issue overhead) to wide
//               `m64n128k16` / `m64n256k16`;
//           (2) Replaces unswizzled 8x8 core-matrix staging with 128B Swizzle
//               (`layout_type = 1`, `LBO` ignored, `SBO = 1024B`) matching TMA;
//           (3) Eliminates inline `wait_group 0` bubble via deep async ring & WS.
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstring>

namespace hopper_v8 {

// ----------------------------------------------------------------------------
// 1. Problem Matrix (4096^3 primary benchmark + 2048^3 / 8192^3 sweep + MoE)
// ----------------------------------------------------------------------------
struct GemmShape {
    int32_t m;
    int32_t n;
    int32_t k;
    const char* tag;
    bool is_primary;
};

inline constexpr GemmShape kProblemMatrix[] = {
    {2048, 2048, 2048, "2048_cubed_l2_trans", false}, // Working set ~24 MB < 50 MB H100 L2
    {4096, 4096, 4096, "4096_cubed_primary",  true},  // Primary gate anchor (matches EXP-K13)
    {8192, 8192, 8192, "8192_cubed_sustained", false} // Sustained HBM + steady-state clock
};

inline constexpr std::size_t kNumShapes = sizeof(kProblemMatrix) / sizeof(kProblemMatrix[0]);

// Alignment & data-type invariants
inline constexpr int32_t kAlignBytes = 16;              // 128-bit alignment for TMA global & uint4
inline constexpr int32_t kAlignHalfs = kAlignBytes / 2; // 8 FP16 elements
inline constexpr int32_t kSmemSwizzleAlignBytes = 1024; // 128B swizzle repeating pattern alignment
inline constexpr int32_t kWarpgroupThreads = 128;       // 4 contiguous warps = 1 warpgroup

// ----------------------------------------------------------------------------
// 2. Authentic Historical H100 Baselines (4096^3 FP16, EXP-K13 & v7 notes)
//    WARNING: Reference anchors ONLY for documentation & sanity checks.
//             Runtime Gate ratios MUST be computed against live in-process
//             cuBLAS (`cublasGemmEx` / `cublasLt`) on the same H100 clock state
//             (per HOPPER_PITFALLS C6: cross-process drift can reach 13%).
// ----------------------------------------------------------------------------
inline constexpr double kHistCublasTflops4096   = 794.1; // 100.0% (nvjet_sm90_hsh_256x128_...)
inline constexpr double kHistCutlass48Tflops4096 = 423.6; // 53.4%  (CUTLASS ex48 FP16, 3-run mean)
inline constexpr double kHistV6Tflops4096       = 284.9; // 35.9%  (v6 128x128x32 mma.sync)
inline constexpr double kHistV6Tile64Tflops4096 = 154.4; // 19.4%  (v6 64x64x32 control arm)
inline constexpr double kHistV7Tflops4096       = 68.9;  // 8.7%   (v7 64x64x64 wgmma m64n8k16)
inline constexpr double kH100DenseFp16PeakTflops = 989.4; // Physical ceiling sanity check (Pitfall C7)

// ----------------------------------------------------------------------------
// 3. Acceptance Ladder Gates (% of same-process live cuBLAS at 4096^3 FP16)
// ----------------------------------------------------------------------------
inline constexpr double kGate1BeatV6Pct       = 35.9; // Stage A minimum: beat v6 (35.9% cuBLAS)
inline constexpr double kGate2MatchCutlassPct = 53.4; // Stage B target: match/beat CUTLASS ex48 (53.4%)
inline constexpr double kGate3StretchPct      = 70.0; // Stage B+/Persistent/2-ConsumerWG stretch (70%+)

enum class GateLevel : int {
    kBelowGate1 = 0, // < 35.9% cuBLAS (regression / unoptimized)
    kPassGate1  = 1, // >= 35.9% cuBLAS (surpasses mma.sync v6 ceiling)
    kPassGate2  = 2, // >= 53.4% cuBLAS (matches/beats CUTLASS SM90 ex48 baseline)
    kPassStretch = 3 // >= 70.0% cuBLAS (approaches cuBLASLt / FA3 efficiency tier)
};

inline constexpr GateLevel evaluate_gate(double pct_of_live_cublas) {
    if (pct_of_live_cublas >= kGate3StretchPct)      return GateLevel::kPassStretch;
    if (pct_of_live_cublas >= kGate2MatchCutlassPct) return GateLevel::kPassGate2;
    if (pct_of_live_cublas >= kGate1BeatV6Pct)       return GateLevel::kPassGate1;
    return GateLevel::kBelowGate1;
}

inline constexpr const char* gate_level_str(GateLevel g) {
    switch (g) {
        case GateLevel::kPassStretch: return "PASS_STRETCH_70PCT";
        case GateLevel::kPassGate2:   return "PASS_GATE2_CUTLASS_53P4";
        case GateLevel::kPassGate1:   return "PASS_GATE1_BEAT_V6_35P9";
        default:                      return "BELOW_GATE1";
    }
}

// ----------------------------------------------------------------------------
// 4. Full-Element Numerical & Timing Verification Thresholds (NO Sub-Sampling!)
//    // vs v6 / v7: Replaces v6 prime-stride sampling (step 97) and v7 256x256
//                   corner-block check with 100% elementwise verification across
//                   all M*N outputs against FP32-accumulated reference (cuBLAS
//                   CUBLAS_COMPUTE_32F + CPU spot/small-matrix FP64 cross-check).
// ----------------------------------------------------------------------------
inline constexpr double kMaxFullRelL2     = 0.002; // ||D - D_ref||_2 / ||D_ref||_2 <= 2e-3
inline constexpr double kMaxRowRelL2      = 0.005; // max_i ||D[i,:] - D_ref[i,:]||_2 / ||D_ref[i,:]||_2 <= 5e-3
inline constexpr double kMaxAbsOverRefMax = 0.015; // max_{i,j} |D_{i,j} - D_ref_{i,j}| / max|D_ref| <= 1.5e-2
inline constexpr double kMaxCvPct         = 3.0;   // 3-to-5 round timing coefficient of variation <= 3.0%

// Benchmark protocol defaults (matches HOPPER_PITFALLS C6/C8: 1.5s global clock
// warmup + in-process interleaved 3+ rounds + post-peak sanity guard)
inline constexpr double kGlobalClockWarmupSec = 1.5;
inline constexpr int32_t kDefaultWarmupIters  = 10;
inline constexpr int32_t kDefaultBenchIters   = 50;
inline constexpr int32_t kDefaultBenchRounds  = 5;

// Script mode selects one contract shape and writes paired samples to CSV.
inline const GemmShape* open_benchmark_csv(int argc, char** argv) {
    if (argc != 7 || std::strcmp(argv[1], "--size") || std::strcmp(argv[3], "--rounds") ||
        std::strcmp(argv[5], "--csv")) return nullptr;
    auto parse = [](const char* arg) {
        const char* end = arg + std::strlen(arg);
        int value = 0;
        const auto result = std::from_chars(arg, end, value);
        return result.ec == std::errc{} && result.ptr == end ? value : 0;
    };
    if (parse(argv[4]) != kDefaultBenchRounds) return nullptr;
    const int size = parse(argv[2]);
    for (const auto& shape : kProblemMatrix) {
        if (shape.n == size && std::freopen(argv[6], "w", stdout)) return &shape;
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// 5. Hopper SM90a GMMA 64-bit Shared Memory Matrix Descriptor Specification
//    PTX ISA 8.4+ Table "Shared Memory Matrix Descriptor":
//      bit [ 0..13] (14b): start_address       = smem_uint32_addr >> 4
//      bit [14..15] ( 2b): reserved (0)
//      bit [16..29] (14b): leading_byte_offset = LBO_bytes >> 4
//      bit [30..31] ( 2b): reserved (0)
//      bit [32..45] (14b): stride_byte_offset  = SBO_bytes >> 4
//      bit [46..48] ( 3b): reserved (0)
//      bit [49..51] ( 3b): matrix_base_offset  = 0 (for 1024B-aligned swizzle base)
//      bit [52..61] (10b): reserved (0)
//      bit [62..63] ( 2b): layout_type:
//                            0 = SWIZZLE_NONE (interleaved 8x8 core matrices)
//                            1 = SWIZZLE_128B (8 rows x 64 halfs = 1024B atom)
//                            2 = SWIZZLE_64B  (8 rows x 32 halfs =  512B atom)
//                            3 = SWIZZLE_32B  (8 rows x 16 halfs =  256B atom)
//
//    CRITICAL INVARIANT (Pitfall v7 §C1 + PTX spec):
//      1) NEVER add a byte offset directly to a packed `uint64_t` descriptor if
//         `start_address` could overflow 14 bits into bit 14..16; or when doing
//         fast descriptor advance, ONLY increment `desc += (byte_off >> 4)` when
//         within the same 256KB shared memory window without carry! Explicit
//         reconstruction via `encode_gmma_desc()` is zero-bug and cheap.
//      2) For K-major `SWIZZLE_128B` (BK = 64 halfs = 128 bytes per row):
//         - Swizzle atom is 8 rows x 128 bytes = 1024 bytes.
//         - Within an 8x64-half atom, row `r` (0..7) and 16B chunk `c16` (0..7,
//           where `c16 = k_half / 8`) map to physical 16B chunk:
//               `phys_c16 = c16 ^ (r & 7)`
//           eliminating 8-way shared memory bank conflicts across both 128B
//           global->smem writes and WGMMA shared memory reads!
//         - Next 8-row group starts +1024 bytes later -> `SBO_bytes = 1024`
//           (`sbo_encoded = 1024 >> 4 = 64`).
//         - Advancing `ks` by +16 halfs (+32 bytes = 2 x 16B chunks) along K
//           within the 64-half row advances `start_address` by `+32` bytes
//           (`+2` in 16B units) because XOR swizzle is linear wrt base offset
//           aligned to 128B/1024B!
// ----------------------------------------------------------------------------
enum class GmmaSwizzle : uint64_t {
    kNone = 0ULL,
    k128B = 1ULL,
    k64B  = 2ULL,
    k32B  = 3ULL
};

#if defined(__CUDACC__)
#define HOPPER_V8_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define HOPPER_V8_HOST_DEVICE inline constexpr
#endif

HOPPER_V8_HOST_DEVICE uint64_t encode_gmma_desc(uint32_t smem_addr_bytes,
                                                uint32_t lbo_bytes,
                                                uint32_t sbo_bytes,
                                                GmmaSwizzle swizzle,
                                                uint32_t base_offset = 0) {
    return (static_cast<uint64_t>((smem_addr_bytes >> 4) & 0x3FFFU)) |
           (static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFU) << 16) |
           (static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFU) << 32) |
           (static_cast<uint64_t>(base_offset & 0x7U) << 49) |
           (static_cast<uint64_t>(swizzle) << 62);
}

// 128B Swizzle offset helper for K-major tile [ROWS, BK=64 halfs]:
// Maps logical (row, k_half) -> physical half index in 1024B-aligned SMEM buffer.
// Requirement: BK == 64 halfs (128 bytes per row, 8 x 16B chunks per row).
HOPPER_V8_HOST_DEVICE int32_t swizzle_128b_kmajor_half_offset(int32_t row, int32_t k_half) {
    const int32_t c16 = k_half >> 3;           // 0..7 (which 16B / 8-half chunk)
    const int32_t in_c16 = k_half & 7;         // 0..7 (half offset inside 16B chunk)
    const int32_t phys_c16 = c16 ^ (row & 7);  // Swizzle<3, 4, 3>: XOR 3 bits of chunk with row[2:0]
    return (row << 6) + (phys_c16 << 3) + in_c16;
}

// WGMMA m64nNk16 FP32 Accumulator Fragment Coordinate Mapping:
// For a 128-thread warpgroup (`wg_tid = tid % 128`), WGMMA distributes the
// 64 x WN output tile across `WN / 8` chunks of 4 FP32 registers per thread:
//   - Warpgroup warp index (0..3): `grp = wg_tid >> 5`
//   - Intra-warp quad row (0..7):  `g   = (wg_tid >> 2) & 7`
//   - Intra-quad thread col (0..3):`t   = wg_tid & 3`
//   - For chunk `b` in `[0, WN/8)`:
//       reg[4*b + 0] -> (row = grp*16 + g,     col = b*8 + 2*t + 0)
//       reg[4*b + 1] -> (row = grp*16 + g,     col = b*8 + 2*t + 1)
//       reg[4*b + 2] -> (row = grp*16 + g + 8, col = b*8 + 2*t + 0)
//       reg[4*b + 3] -> (row = grp*16 + g + 8, col = b*8 + 2*t + 1)
struct WgmmaAccCoord {
    int32_t m0;       // Row for reg[4*b + 0], reg[4*b + 1]
    int32_t m1;       // Row for reg[4*b + 2], reg[4*b + 3]  (== m0 + 8)
    int32_t col_pair; // Base column offset `2 * t` within each 8-col chunk `b`
};

HOPPER_V8_HOST_DEVICE WgmmaAccCoord decode_wgmma_m64_acc_coord(int32_t wg_tid) {
    const int32_t ln  = wg_tid & 127;
    const int32_t grp = ln >> 5;
    const int32_t g   = (ln >> 2) & 7;
    const int32_t t   = ln & 3;
    const int32_t m0  = (grp << 4) + g;
    return WgmmaAccCoord{m0, m0 + 8, t << 1};
}

// ----------------------------------------------------------------------------
// 6. Standardized CSV Schema & Process Exit Codes
// ----------------------------------------------------------------------------
inline constexpr const char* kCsvHeader =
    "run_id,gpu_name,sm_arch,cuda_ver,driver_ver,git_sha,"
    "impl,stage,tile_bmbnbk,stages,wgmma_shape,"
    "m,n,k,round,latency_ms,tflops,pct_of_live_cublas,"
    "rel_l2,max_row_l2,max_abs_over_refmax,cv_pct,gate_status,correctness_pass";

enum ExitCode : int {
    kExitOk                 = 0,
    kExitInvalidArgs        = 10,
    kExitArchUnsupported    = 12, // Non-SM90 GPU detected at runtime
    kExitTmaEncodeFailed    = 15, // cuTensorMapEncodeTiled error
    kExitNumericalGateFail  = 20, // Failed full-element RelL2 / RowL2 / NaN / Peak check
    kExitSuperPeakSanity    = 22, // Measured TFLOPS > 989.4 dense FP16 physical peak (Pitfall C7)
    kExitCvUnstable         = 30, // Timing CV > kMaxCvPct
    kExitBudgetExceeded     = 35, // Wall-clock lease budget guard triggered
    kExitNcuPermDegraded    = 40  // Non-fatal marker when downgraded to nsys + cuobjdump SASS
};

inline double compute_gemm_tflops(int32_t m, int32_t n, int32_t k, double latency_ms) {
    if (latency_ms <= 0.0) return 0.0;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    return flops / (latency_ms * 1.0e-3) / 1.0e12;
}

} // namespace hopper_v8
