// Hopper v8a 主机端契约卡 | C++17，直接运行，无需 CUDA 设备
// 输入   D = A[M,K] × B_nk[N,K]^T，A/B 为 K 连续的 FP16，累加器为 FP32。
// 布局   1024B 对齐的共享内存起点，行宽 64 half，每 8 行重复一次 XOR。
// 范围   穷举 64/128 行的地址与 bank、128 线程的 m64n128/256 寄存器归属，
//        核对描述符、同进程 cuBLAS 百分比门槛和 CSV 表头。GPU 数值与计时另测。
// 出口   首个反例打印检查项与坐标，返回非零。全部通过返回 0，NDEBUG 下仍检查。
// vs v6 / v7: v6 用 warp 级 ldmatrix，v7 用无 swizzle 的 m64n8。
//             v8a 要同时保证 K 方向的共享内存重排和宽 N 写回的坐标正确。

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
            // Why: 行号低三位只翻转 half 下标的 [5:3]，保留 16B 内部顺序。
            const int expected = (row * 64 + k) ^ ((row % 8) * 8);
            check(offset == expected, "swizzle(row,k)", row, k);
            check(!seen[offset], "duplicate half(row,k)", row, k);
            seen[offset] = true;

            // +16 half 在逻辑列上可能进位。任意 k 的 XOR 差为 k ^ (k+16)，
            // 对齐的 k=0,16,32 三步分别为 16,48,16。行组首行的物理步长恒为 +16。
            if (k + 16 < 64) {
                const int next = swizzle_128b_kmajor_half_offset(row, k + 16);
                check((offset ^ next) == (k ^ (k + 16)), "K step(row,k)", row, k);
            }
        }
    }
    check(std::all_of(seen.begin(), seen.end(), [](bool hit) { return hit; }),
          "half coverage(rows,BK)", Rows, 64);

    // Why: 同一逻辑 chunk 跨 8 行，一行的 16B 覆盖四个连续的 4B bank。
    // 起点每次只移一行，覆盖所有跨越 1024B 周期边界的窗口。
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
            // Why: 每四个寄存器跨两行、每行一对相邻列，下一组右移 8 列。
            // 反推所属线程与寄存器，能发现覆盖完整但两个 warp 整块对调的错误。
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
    // Why: 地址、LBO、SBO 各占 14 位，单位 16B。逐字段注入超宽输入，
    // 整字比较可捕获污染保留位或相邻字段的错误。超宽值只用于编码测试。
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
    // Why: 直接取阈值两侧相邻的 double，能发现 >= 被误改为 > 的回归。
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
