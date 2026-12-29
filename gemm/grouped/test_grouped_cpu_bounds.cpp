// CPU contract check for variable-length MoE grouped GEMM on sm_89 and sm_90.
// Input: naturally aligned int32 counts[E]. Output: Q 16-byte aligned int32[4]
// descriptors over packed FP16 X[R,K] -> Y[R,N] (8-element aligned rows).
// Only metadata is materialized. The cost is prefix sums and O(Q) table writes,
// independent of tensor-core throughput. No CUDA runtime or device is needed.
#include "../grouped_contract/grouped_gemm_contract.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <random>
#include <set>
#include <vector>

namespace {
using namespace moe_grouped;
using Counts = std::array<int32_t, kNumExperts>;
constexpr int kCases = 4096;
static_assert(sizeof(GroupedTaskItem) == 16 && alignof(GroupedTaskItem) == 16);

std::vector<GroupedTaskItem> build_table(const Counts& counts) {
    // Expert lane e scans two independent quantities. Rounding before the
    // tile scan keeps a partial tile from crossing into the next expert.
    std::array<int32_t, kNumExperts + 1> rows{}, tiles{};
    for (int e = 0; e < kNumExperts; ++e) {
        rows[e + 1] = rows[e] + counts[e];
        tiles[e + 1] = tiles[e] + (counts[e] + kBlockM - 1) / kBlockM;
    }

    // vs v6: the M coordinate now comes from table[q]. For a fixed N tile,
    // q = tiles[e] + local_m selects expert e and its packed row interval.
    // Completing both scans first makes every output range known and disjoint.
    std::vector<GroupedTaskItem> table(tiles.back());
    for (int e = 0; e < kNumExperts; ++e) {
        for (int q = tiles[e]; q < tiles[e + 1]; ++q) {
            const int32_t offset = (q - tiles[e]) * kBlockM;
            table[q] = {e, rows[e] + offset, std::min(kBlockM, counts[e] - offset), 0};
        }
    }
    return table;
}

const char* verify(const Counts& counts) {
    const auto table = build_table(counts);
    int32_t total = 0;
    for (int32_t count : counts) total += count;
    const int32_t upper = max_m_tiles(total);
    if (table.size() > static_cast<std::size_t>(upper)) return "Q > U";
    if (std::all_of(counts.begin(), counts.end(), [](int n) { return n == 1; }) &&
        (upper != kNumExperts || table.size() != kNumExperts)) return "expected Q = U = E";

    // Independent oracle: consume each expert's remaining rows in order,
    // without reusing either prefix array or the builder's ceil division.
    Counts remaining = counts;
    int expert = 0;
    int32_t cursor = 0;
    for (const auto& item : table) {
        while (expert < kNumExperts && remaining[expert] == 0) ++expert;
        if (expert == kNumExperts || item.expert_id != expert) return "wrong or empty expert";
        if (item.row_start != cursor) return "gap or overlap";
        if (item.valid_rows < 1 || item.valid_rows > kBlockM) return "invalid tile size";
        if (item.valid_rows != std::min(kBlockM, remaining[expert])) return "wrong tail";
        if (item.reserved != 0) return "nonzero reserved field";
        remaining[expert] -= item.valid_rows;
        cursor += item.valid_rows;
    }
    return cursor == total ? nullptr : "sum(valid_rows) != R";
}

std::set<Counts> make_cases() {
    std::set<Counts> cases;
    cases.insert(Counts{});
    Counts ones{};
    ones.fill(1);
    cases.insert(ones);
    constexpr int32_t edges[] = {1, 63, 64, 65, 128};
    for (int e = 0; e < kNumExperts; ++e) {
        for (int32_t n : edges) {
            Counts single{};
            single[e] = n;
            cases.insert(single);
        }
        Counts hot{};
        hot[e] = 9900;
        hot[(e + 1) % kNumExperts] = 100;
        cases.insert(hot);
    }

    // Exhaust all small multi-expert combinations across scan boundaries.
    for (int a : {0, 1, 63, 64, 65, 128}) {
        for (int b : edges) {
            for (int c : edges) {
                Counts mixed{};
                mixed[0] = a;
                mixed[31] = b;
                mixed[32] = c;
                mixed[59] = 129;
                cases.insert(mixed);
            }
        }
    }

    std::mt19937 random(42);
    while (cases.size() < kCases) {
        Counts counts{};
        for (auto& n : counts) {
            // Logarithmic buckets mix many short tails with rare large experts.
            const int shift = random() % 14;
            n = (random() % 4 == 0) ? 0 : (1 + random() % (1u << shift));
        }
        cases.insert(counts);
    }
    return cases;
}
}  // namespace

int main() {
    const auto cases = make_cases();
    if (cases.size() != kCases) return moe_grouped::kErrInvalidArgs;
    int passed = 0;
    for (const auto& counts : cases) {
        if (const char* failure = verify(counts)) {
            std::cerr << "Case " << passed + 1 << " failed: " << failure << " counts:";
            for (int n : counts) std::cerr << ' ' << n;
            std::cerr << std::endl;
            return moe_grouped::kErrMemoryGuard;
        }
        ++passed;
    }
    std::cout << passed << '/' << kCases << " PASS" << std::endl;
    return moe_grouped::kOk;
}
