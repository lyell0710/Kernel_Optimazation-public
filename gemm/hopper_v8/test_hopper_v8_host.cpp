// Hopper v8 host-side contract & geometry verification (pure C++17, no GPU required).
// Exhaustively checks 128B K-major SMEM swizzle bank coverage, m64n128/256 WGMMA
// accumulator register-to-coordinate bijection, 64-bit GMMA descriptor bitfields,
// performance gate thresholds, and 24-column CSV schema.

#include "hopper_v8_contract.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {
using namespace hopper_v8;

void check(bool ok, const char* property, int first, int second) {
    if (!ok) {
        std::cerr << "FAIL " << property << " (" << first << ", " << second << ")\n";
        std::exit(EXIT_FAILURE);
    }
}

template <int Rows>
void test_swizzle() {
    std::array<bool, Rows * 64> seen{};
    for (int row = 0; row < Rows; ++row) {
        for (int k = 0; k < 64; ++k) {
            const int offset = swizzle_128b_kmajor_half_offset(row, k);
            // Low 3 row bits XOR half index bits [5:3], preserving 16B vector contiguity.
            const int expected = (row * 64 + k) ^ ((row % 8) * 8);
            check(offset == expected, "swizzle(row,k)", row, k);
            check(!seen[offset], "duplicate half(row,k)", row, k);
            seen[offset] = true;

            // Verify K-step XOR delta (16, 48, 16 for aligned k=0, 16, 32).
            if (k + 16 < 64) {
                const int next = swizzle_128b_kmajor_half_offset(row, k + 16);
                check((offset ^ next) == (k ^ (k + 16)), "K step(row,k)", row, k);
            }
        }
    }
    check(std::all_of(seen.begin(), seen.end(), [](bool hit) { return hit; }),
          "half coverage(rows,BK)", Rows, 64);

    // Every 8-row window of a 16B logical chunk spans all 32 4-byte SMEM banks (zero conflict).
    for (int start = 0; start + 8 <= Rows; ++start) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            uint32_t banks = 0;
            for (int row = start; row < start + 8; ++row) {
                const int half = swizzle_128b_kmajor_half_offset(row, chunk * 8);
                for (int word = 0; word < 4; ++word) {
                    banks |= 1u << ((half / 2 + word) % 32);
                }
            }
            check(banks == 0xffffffffu, "bank coverage(start,chunk)", start, chunk);
        }
    }
}

template <int WN>
void test_accumulators() {
    static_assert(kWarpgroupThreads == 128);
    std::array<bool, 64 * WN> seen{};
    for (int tid = 0; tid < kWarpgroupThreads; ++tid) {
        const auto coord = decode_wgmma_m64_acc_coord(tid);
        for (int reg = 0; reg < WN / 2; ++reg) {
            // Invert (row, col) -> (tid, reg) to verify full bijection without warp swaps.
            const int row = reg % 4 < 2 ? coord.m0 : coord.m1;
            const int col = 8 * (reg / 4) + coord.col_pair + reg % 2;
            check(row >= 0 && row < 64 && col >= 0 && col < WN, "bounds(tid,reg)", tid, reg);
            const int owner = (row / 16) * 32 + (row % 8) * 4 + (col % 8) / 2;
            const int slot = (col / 8) * 4 + ((row / 8) % 2) * 2 + col % 2;
            check(owner == tid && slot == reg, "inverse(tid,reg)", tid, reg);
            check(!seen[row * WN + col], "duplicate(row,col)", row, col);
            seen[row * WN + col] = true;
        }
    }
    check(std::all_of(seen.begin(), seen.end(), [](bool hit) { return hit; }),
          "output coverage(M,WN)", 64, WN);
}

void test_descriptor() {
    // Inject wide values into each 14-bit field (16B units) to detect reserved-bit leakage.
    for (int units = 0; units < 16384; ++units) {
        const uint32_t bytes = (static_cast<uint32_t>(units) << 4) | 0xfffc000fu;
        const uint64_t expected = units;
        check(encode_gmma_desc(bytes, 0, 0, GmmaSwizzle::kNone) == expected,
              "descriptor(units,shift)", units, 0);
        check(encode_gmma_desc(0, bytes, 0, GmmaSwizzle::kNone) == (expected << 16),
              "descriptor(units,shift)", units, 16);
        check(encode_gmma_desc(0, 0, bytes, GmmaSwizzle::kNone) == (expected << 32),
              "descriptor(units,shift)", units, 32);
    }
    constexpr GmmaSwizzle modes[] = {GmmaSwizzle::kNone, GmmaSwizzle::k128B,
                                     GmmaSwizzle::k64B, GmmaSwizzle::k32B};
    for (int mode = 0; mode < 4; ++mode) {
        for (int base = 0; base < 16; ++base) {
            const auto desc = encode_gmma_desc(1024, 16, 1024, modes[mode], base);
            const uint64_t expected = (static_cast<uint64_t>(mode) << 62) |
                                      (static_cast<uint64_t>(base % 8) << 49) |
                                      0x0000004000010040ULL;
            check(desc == expected, "descriptor(mode,base)", mode, base);
        }
    }
}

void test_reporting() {
    // Test adjacent doubles around thresholds to guard >= vs > regressions.
    constexpr double thresholds[] = {35.9, 53.4, 70.0};
    constexpr GateLevel levels[] = {GateLevel::kBelowGate1, GateLevel::kPassGate1,
                                    GateLevel::kPassGate2, GateLevel::kPassStretch};
    for (int index = 0; index < 3; ++index) {
        const double pct = thresholds[index];
        check(evaluate_gate(std::nextafter(pct, 0.0)) == levels[index], "gate(index,side)", index, -1);
        check(evaluate_gate(pct) == levels[index + 1], "gate(index,side)", index, 0);
        check(evaluate_gate(std::nextafter(pct, 100.0)) == levels[index + 1], "gate(index,side)", index, 1);
    }
    constexpr std::string_view expected =
        "run_id,gpu_name,sm_arch,cuda_ver,driver_ver,git_sha,impl,stage,tile_bmbnbk,stages,"
        "wgmma_shape,m,n,k,round,latency_ms,tflops,pct_of_live_cublas,rel_l2,max_row_l2,"
        "max_abs_over_refmax,cv_pct,gate_status,correctness_pass";
    const std::string_view header = kCsvHeader;
    const int columns = 1 + static_cast<int>(std::count(header.begin(), header.end(), ','));
    check(columns == 24 && header == expected, "CSV schema(actual,expected)", columns, 24);
}
} // namespace

int main() {
    test_swizzle<64>();
    test_swizzle<128>();
    test_accumulators<128>();
    test_accumulators<256>();
    test_descriptor();
    test_reporting();
    std::cout << "PASS hopper_v8 host: swizzle, banks, K step, accumulators, descriptor, gates, CSV\n";
    return EXIT_SUCCESS;
}
