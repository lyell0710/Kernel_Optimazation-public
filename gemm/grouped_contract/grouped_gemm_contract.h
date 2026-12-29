// ============================================================================
// File: grouped_gemm_contract.h
// Purpose: Shared read-only ABI & data-structure contract for Single-GPU MoE
//          Variable-Length Expert Grouped GEMM (CUDA + Triton + Benchmarks).
// Target Arch: sm_89 (RTX 4090 primary) & sm_90 (H100 single cross-gen replay).
// Ownership: Frozen contract. All parallel lanes MUST read this file and NEVER
//            diverge on struct layout, alignment, or exit codes.
// ============================================================================
#pragma once

#include <cstdint>

namespace moe_grouped {

// Frozen problem geometry (Qwen2-MoE / Mixtral-scale single-layer FFN projection)
constexpr int32_t kNumExperts = 60;
constexpr int32_t kTopK       = 4;
constexpr int32_t kHiddenK    = 2048;
constexpr int32_t kOutN       = 1408;

// Shared baseline tile geometry (matches Kernel_Optimazation v6 CtaTile<64,64,32,2>)
constexpr int32_t kBlockM     = 64;
constexpr int32_t kBlockN     = 64;
constexpr int32_t kBlockK     = 32;
constexpr int32_t kNumStages  = 2;

// Alignment requirements for vectorized 128-bit (cp.async / ld.global.v4) loads
constexpr int32_t kAlignElems = 8; // 8 x fp16 = 16 bytes

// Static upper bound on total M-tiles across E experts for total rows R = T * topK:
//   U = ceil(R / BM) + E - 1
// Rationale: Each expert can contribute at most 1 partially filled tail tile;
//            worst case splits R rows across E experts with E-1 extra partial tiles.
//            Using U lets host launch a static grid WITHOUT D2H sync to read exact Q.
inline constexpr int32_t max_m_tiles(int32_t total_rows,
                                     int32_t num_experts = kNumExperts,
                                     int32_t bm = kBlockM) {
    return (total_rows + bm - 1) / bm + num_experts - 1;
}

// 16-byte aligned GPU task descriptor produced by GPU exclusive-scan table builder.
// Both CUDA (static / tight / persistent) and Triton kernels consume this exact table.
struct alignas(16) GroupedTaskItem {
    int32_t expert_id;   // [0, E-1]
    int32_t row_start;   // Global row offset in packed X [0, R)
    int32_t valid_rows;  // Number of valid rows in this M-tile: [1, BM]
    int32_t reserved;    // Padding to 16 bytes (0)
};

// Numerical verification gates (full-element check, NO sampling)
constexpr double kMaxRelL2   = 0.002; // Full-tensor relative L2 vs FP32 ref
constexpr double kMaxRowL2   = 0.005; // Worst single-row relative L2 vs FP32 ref
constexpr double kMaxCvPct   = 5.0;   // Timing stability gate across 5 rounds

// Standardized process exit codes
enum ExitCode : int {
    kOk                 = 0,
    kErrInvalidArgs     = 10,
    kErrNumericalGate   = 20,
    kErrMemoryGuard     = 21,
    kErrCvUnstable      = 30,
    kErrNcuPermission   = 40, // Non-fatal when downgraded to nsys+SASS
};

} // namespace moe_grouped
