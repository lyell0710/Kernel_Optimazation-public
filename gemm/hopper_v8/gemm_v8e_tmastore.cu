// nvcc -std=c++17 -O3 -gencode arch=compute_90a,code=sm_90a gemm_v8e_tmastore.cu -lcuda -lcublas -o v8e
// Single-variable upgrade over v8d_128x256_4s:
//   - Replaces 64x 32-bit half2 global epilogue stores with hardware TMA 2D Store
//     (cp.async.bulk.tensor.2d.global.shared::cta -> SASS `UTMASTG.2D`) via
//     2x 16KB per-consumer SMEM staging buffers (192 KB ring + 32 KB epilogue = 224 KB <= 227 KB),
//     overlapped asynchronously with the next output tile's WGMMA mainloop!
//   - Uses hardware WGMMA `scale_d=0` on (step==0 && kk==0) to eliminate 128-reg
//     software zero-init overhead before every output tile.
#include "hopper_v8_contract.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace hopper_v8 {
namespace v8e {
constexpr int BM = 128, BN = 256, BK = 64, Stages = 4, GroupM = 8;
constexpr int WG = kWarpgroupThreads, Threads = 3 * WG;
constexpr int ABytes = BM * BK * sizeof(half);           // 16 KB
constexpr int BHalfBytes = (BN / 2) * BK * sizeof(half); // 16 KB
constexpr int BBytes = BN * BK * sizeof(half);           // 32 KB
constexpr int StageBytes = ABytes + BBytes;              // 48 KB
constexpr int RingBytes = Stages * StageBytes;           // 192 KB
// Epilogue SMEM: 2 Consumer WGs x [64 rows x 64 cols x 2B = 8 KB] = 16 KB (4 TMA stores/tile, 1024B aligned)
constexpr int EpiCols = 64;
constexpr int EpiBytesPerWG = 64 * EpiCols * sizeof(half); // 8 KB (64 rows x 128B row = 128B swizzle exact!)
constexpr int EpiBase = RingBytes;                         // 192 KB (1024B aligned)
constexpr int BarrierBase = EpiBase + 2 * EpiBytesPerWG;   // 208 KB
constexpr int SharedBytes = BarrierBase + 2 * Stages * sizeof(uint64_t); // 208 KB + 64 B < 227 KB
static_assert(RingBytes % 1024 == 0 && EpiBase % 1024 == 0 && EpiBytesPerWG % 1024 == 0);
static_assert(SharedBytes <= 227 * 1024 && WG * (40 + 2 * 232) <= 65536);

__device__ __forceinline__ void swizzle_tile_2d(int tile, int rows_tiles, int cols_tiles,
                                                int& tile_m, int& tile_n) {
    const int tiles_per_group = GroupM * cols_tiles;
    const int group_id = tile / tiles_per_group;
    const int first_m = group_id * GroupM;
    const int actual_m = min(GroupM, rows_tiles - first_m);
    const int local = tile - group_id * tiles_per_group;
    const int n_idx = local / actual_m;
    tile_m = first_m + (local % actual_m);
    tile_n = (group_id & 1) ? (cols_tiles - 1 - n_idx) : n_idx;
}

__device__ __forceinline__ void init_barrier(unsigned addr, unsigned arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void wait_phase(unsigned addr, unsigned parity) {
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(addr), "r"(parity) : "memory");
    } while (!done);
}

__device__ __forceinline__ void load_box(unsigned dst, const CUtensorMap* map,
                                         int k, int row, unsigned full) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(k), "r"(row), "r"(full) : "memory");
}

__device__ __forceinline__ void store_box(const CUtensorMap* map, int col, int row, unsigned src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
                 "[%0, {%1, %2}], [%3];" :: "l"(map), "r"(col), "r"(row), "r"(src) : "memory");
}

__device__ __forceinline__ void release_slot(unsigned empty) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty) : "memory");
}

template <int ScaleD>
__device__ __forceinline__ void mma256(float (&d)[128], unsigned a, unsigned b) {
    const uint64_t da = encode_gmma_desc(a, kAlignBytes, kSmemSwizzleAlignBytes, GmmaSwizzle::k128B);
    const uint64_t db = encode_gmma_desc(b, kAlignBytes, kSmemSwizzleAlignBytes, GmmaSwizzle::k128B);
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,"
                 "%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,"
                 "%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,"
                 "%40,%41,%42,%43,%44,%45,%46,%47,"
                 "%48,%49,%50,%51,%52,%53,%54,%55,"
                 "%56,%57,%58,%59,%60,%61,%62,%63,"
                 "%64,%65,%66,%67,%68,%69,%70,%71,"
                 "%72,%73,%74,%75,%76,%77,%78,%79,"
                 "%80,%81,%82,%83,%84,%85,%86,%87,"
                 "%88,%89,%90,%91,%92,%93,%94,%95,"
                 "%96,%97,%98,%99,%100,%101,%102,%103,"
                 "%104,%105,%106,%107,%108,%109,%110,%111,"
                 "%112,%113,%114,%115,%116,%117,%118,%119,"
                 "%120,%121,%122,%123,%124,%125,%126,%127"
                 "}, %128, %129, %130, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
                 "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
                 "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
                 "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
                 "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
                 "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
                 "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(da), "l"(db), "n"(ScaleD) : "memory");
}

__device__ __forceinline__ void wg_sync(int bar_id) {
    asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
}

// Store 64x256 output tile using 4 consecutive 64x64 TMA 2D stores (128B swizzled SMEM,
// zero bank conflicts on half2 SMEM stores, leaves final TMA store in flight across tiles).
__device__ __forceinline__ void tma_store_tile(
        half* smem_epi, unsigned smem_epi_addr, const CUtensorMap* map_d,
        int base_row, int base_col, int wg_lane, int bar_id, const float (&d)[128]) {
    const auto coord = decode_wgmma_m64_acc_coord(wg_lane);
    #pragma unroll
    for (int sub = 0; sub < BN / EpiCols; ++sub) {
        // Only wg_lane==0 owns the TMA bulk-group queue; wg_sync blocks all 128 threads until safe.
        if (wg_lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        wg_sync(bar_id);
        #pragma unroll
        for (int c = 0; c < EpiCols / 8; ++c) {
            const int chunk = sub * (EpiCols / 8) + c;
            const int reg = 4 * chunk;
            const int col_local = c * 8 + coord.col_pair;
            // 128B swizzle on 64-half row matches CU_TENSOR_MAP_SWIZZLE_128B on map_d
            const int off0 = swizzle_128b_kmajor_half_offset(coord.m0, col_local);
            const int off1 = swizzle_128b_kmajor_half_offset(coord.m1, col_local);
            *reinterpret_cast<half2*>(smem_epi + off0) = __floats2half2_rn(d[reg], d[reg + 1]);
            *reinterpret_cast<half2*>(smem_epi + off1) = __floats2half2_rn(d[reg + 2], d[reg + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        wg_sync(bar_id);
        if (wg_lane == 0) {
            store_box(map_d, base_col + sub * EpiCols, base_row, smem_epi_addr);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }
}

__global__ __launch_bounds__(Threads, 1) void kernel(
        const __grid_constant__ CUtensorMap map_a,
        const __grid_constant__ CUtensorMap map_b,
        const __grid_constant__ CUtensorMap map_d,
        int m, int n, int k, int tiles) {
    extern __shared__ __align__(1024) unsigned char storage[];
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(storage));
    const unsigned full = base + BarrierBase;
    const unsigned empty = full + Stages * 8;
    const int tid = threadIdx.x;
    const int group = tid / WG;
    if (group == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid < Stages) {
            init_barrier(full + tid * 8, 1);
            init_barrier(empty + tid * 8, 2 * WG);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    }
    __syncthreads();
    if (group == 0 && tid >= 32) return;
    const int rows_tiles = m / BM;
    const int cols_tiles = n / BN;
    const int steps = k / BK;
    uint64_t sequence = 0;
    if (group == 0) {
        unsigned elected;
        asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }"
                     : "=r"(elected));
        if (!elected) return;
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
            int tm, tn;
            swizzle_tile_2d(tile, rows_tiles, cols_tiles, tm, tn);
            const int row = tm * BM;
            const int col = tn * BN;
            for (int step = 0; step < steps; ++step, ++sequence) {
                const unsigned slot = sequence % Stages;
                const unsigned phase = (sequence / Stages) & 1;
                if (sequence >= Stages) wait_phase(empty + slot * 8, phase ^ 1);
                const unsigned ready = full + slot * 8;
                const unsigned dst = base + slot * StageBytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(ready), "r"(StageBytes) : "memory");
                load_box(dst, &map_a, step * BK, row, ready);
                load_box(dst + ABytes, &map_b, step * BK, col, ready);
                load_box(dst + ABytes + BHalfBytes, &map_b, step * BK, col + 128, ready);
            }
        }
        return;
    }

    const int wg_idx = group - 1; // 0 or 1
    const int row_offset = wg_idx * 64;
    const int bar_id = wg_idx + 1; // distinct named barriers 1 and 2 for the 2 consumer WGs
    half* smem_epi = reinterpret_cast<half*>(storage + EpiBase + wg_idx * EpiBytesPerWG);
    const unsigned smem_epi_addr = base + EpiBase + wg_idx * EpiBytesPerWG;

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        int tm, tn;
        swizzle_tile_2d(tile, rows_tiles, cols_tiles, tm, tn);
        float d[128];
        // step 0: hardware scale_d=0 on kk=0 avoids 128-reg zero-init instructions
        {
            const unsigned slot = sequence % Stages;
            wait_phase(full + slot * 8, (sequence / Stages) & 1);
            const unsigned src = base + slot * StageBytes;
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            mma256<0>(d, src + (row_offset * BK + 0) * 2, src + ABytes + 0 * 2);
            mma256<1>(d, src + (row_offset * BK + 16) * 2, src + ABytes + 16 * 2);
            mma256<1>(d, src + (row_offset * BK + 32) * 2, src + ABytes + 32 * 2);
            mma256<1>(d, src + (row_offset * BK + 48) * 2, src + ABytes + 48 * 2);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            ++sequence;
        }
        for (int step = 1; step < steps; ++step, ++sequence) {
            const unsigned slot = sequence % Stages;
            wait_phase(full + slot * 8, (sequence / Stages) & 1);
            const unsigned src = base + slot * StageBytes;
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                mma256<1>(d, src + (row_offset * BK + kk) * 2, src + ABytes + kk * 2);
            }
            asm volatile("wgmma.commit_group.sync.aligned;\n\t"
                         "wgmma.wait_group.sync.aligned 1;" ::: "memory");
            release_slot(empty + ((sequence - 1) % Stages) * 8);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(d[i]));
        release_slot(empty + ((sequence - 1) % Stages) * 8);

        const int row = tm * BM + row_offset;
        const int col = tn * BN;
        tma_store_tile(smem_epi, smem_epi_addr, &map_d, row, col, tid % WG, bar_id, d);
    }
    // Drain final in-flight TMA store before CTA exits
    if ((tid % WG) == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    wg_sync(bar_id);
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
inline void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS status %d\n", int(status));
        std::exit(EXIT_FAILURE);
    }
}

CUtensorMap encode_map(const half* ptr, int rows, int cols, int box_cols, int box_rows,
                       CUtensorMapL2promotion l2_promo) {
    CUtensorMap map{};
    const cuuint64_t dims[] = {cuuint64_t(cols), cuuint64_t(rows)};
    const cuuint64_t stride[] = {cuuint64_t(cols) * sizeof(half)};
    const cuuint32_t box[] = {cuuint32_t(box_cols), cuuint32_t(box_rows)};
    const cuuint32_t steps[] = {1, 1};
    CUresult status = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
        const_cast<half*>(ptr), dims, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled status %d\n", int(status));
        std::exit(kExitTmaEncodeFailed);
    }
    return map;
}

struct Plan {
    CUtensorMap a, b, d;
    int m, n, k, tiles, blocks;
    Plan(const half* lhs, const half* rhs, half* out, int height, int width, int depth)
        : m(height), n(width), k(depth) {
        int device;
        cudaDeviceProp prop{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        if (prop.major != 9 || prop.minor != 0 || prop.sharedMemPerBlockOptin < SharedBytes)
            std::exit(kExitArchUnsupported);
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
        a = encode_map(lhs, m, k, BK, BM, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        b = encode_map(rhs, n, k, BK, BN / 2, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        d = encode_map(out, m, n, EpiCols, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        tiles = (m / BM) * (n / BN);
        blocks = std::min(tiles, prop.multiProcessorCount);
    }
    void launch(cudaStream_t stream) const {
        kernel<<<blocks, Threads, SharedBytes, stream>>>(a, b, d, m, n, k, tiles);
        check(cudaGetLastError());
    }
};

struct Buffer {
    static constexpr size_t guard = 4096;
    half* data;
    size_t count;
    explicit Buffer(size_t elements) : count(elements) {
        half* raw;
        check(cudaMalloc(&raw, (count + 2 * guard) * sizeof(half)));
        check(cudaMemset(raw, 0xff, (count + 2 * guard) * sizeof(half)));
        data = raw + guard;
    }
    ~Buffer() { check(cudaFree(data - guard)); }
    bool intact() const {
        unsigned short edge[guard];
        for (auto ptr : {data - guard, data + count}) {
            check(cudaMemcpy(edge, ptr, sizeof(edge), cudaMemcpyDeviceToHost));
            for (auto word : edge) if (word != 0xffff) return false;
        }
        return true;
    }
};

struct Errors {
    double rel = 0, row = 0, peak = 0;
    bool pass() const {
        return rel <= kMaxFullRelL2 && row <= kMaxRowRelL2 && peak <= kMaxAbsOverRefMax;
    }
};

Errors compare(const Buffer& got, const Buffer& ref, int n) {
    std::vector<half> x(got.count), y(ref.count);
    check(cudaMemcpy(x.data(), got.data, got.count * sizeof(half), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), ref.data, ref.count * sizeof(half), cudaMemcpyDeviceToHost));
    double sum = 0, norm = 0, worst = 0, max_err = 0, max_ref = 0;
    bool finite = true;
    for (size_t i = 0; i < got.count; i += n) {
        double err2 = 0, ref2 = 0;
        for (int j = 0; j < n; ++j) {
            double value = __half2float(x[i+j]), target = __half2float(y[i+j]);
            finite &= std::isfinite(value) && std::isfinite(target);
            double diff = value - target;
            err2 += diff * diff;
            ref2 += target * target;
            max_err = std::max(max_err, std::abs(diff));
            max_ref = std::max(max_ref, std::abs(target));
        }
        worst = std::max(worst, std::sqrt(err2 / std::max(ref2, 1e-30)));
        sum += err2;
        norm += ref2;
    }
    if (!finite) return {INFINITY, INFINITY, INFINITY};
    return {std::sqrt(sum / std::max(norm, 1e-30)), worst, max_err / std::max(max_ref, 1e-30)};
}

using Times = double[kDefaultBenchRounds];
double variation(const Times& times) {
    double mean = std::accumulate(times, times + kDefaultBenchRounds, 0.0) / kDefaultBenchRounds;
    double squares = 0;
    for (double ms : times) squares += (ms - mean) * (ms - mean);
    return 100 * std::sqrt(squares / kDefaultBenchRounds) / mean;
}

int benchmark(GemmShape shape, cublasHandle_t handle, cudaStream_t stream,
              const cudaDeviceProp& prop, int driver, int runtime, long long run_id) {
    const int m = shape.m, n = shape.n, k = shape.k;
    Buffer a(size_t(m)*k), b(size_t(n)*k), out(size_t(m)*n), ref(size_t(m)*n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<half> ha(a.count), hb(b.count);
    for (auto& v : ha) v = __float2half(sample(rng));
    for (auto& v : hb) v = __float2half(sample(rng));
    check(cudaMemcpy(a.data, ha.data(), a.count * sizeof(half), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.data, hb.data(), b.count * sizeof(half), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    Plan plan(a.data, b.data, out.data, m, n, k);
    auto launch = [&](bool native) {
        if (native) {
            plan.launch(stream);
        } else {
            const float alpha = 1, beta = 0;
            check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                b.data, CUDA_R_16F, k, a.data, CUDA_R_16F, k, &beta, ref.data, CUDA_R_16F, n,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    };
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    do {
        for (int i = 0; i < kDefaultWarmupIters; ++i) {
            launch(false);
            launch(true);
        }
        check(cudaStreamSynchronize(stream));
    } while (std::chrono::duration<double>(Clock::now() - start).count() < 4.0);

    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    Times native{}, live{};
    const int iters = (m >= 8192) ? 20 : kDefaultBenchIters;
    for (int r = 0; r < kDefaultBenchRounds; ++r) {
        for (int turn = 0; turn < 2; ++turn) {
            const bool ours = (r + turn) & 1;
            check(cudaEventRecord(begin, stream));
            for (int i = 0; i < iters; ++i) launch(ours);
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, begin, end));
            if (!(elapsed > 0) || !std::isfinite(elapsed)) return kExitCvUnstable;
            (ours ? native[r] : live[r]) = double(elapsed) / iters;
        }
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    const Errors error = compare(out, ref, n);
    bool ok = error.pass();
    for (const Buffer* buf : {&a, &b, &out, &ref}) ok &= buf->intact();
    for (int row : {0, m/2, m-1}) {
        int col = (row + 17) % n;
        double dot = 0;
        for (int p = 0; p < k; ++p)
            dot += double(__half2float(ha[row*k+p])) * __half2float(hb[col*k+p]);
        half value;
        check(cudaMemcpy(&value, ref.data + row*n + col, sizeof(value), cudaMemcpyDeviceToHost));
        ok &= std::abs(dot - __half2float(value)) <= kMaxFullRelL2 * std::max(1.0, std::abs(dot));
    }
    const double cv = variation(native), live_cv = variation(live);
    bool peak_ok = true;
    double total_live = 0, total_native = 0;
    for (int r = 0; r < kDefaultBenchRounds; ++r) {
        total_live += live[r];
        total_native += native[r];
        for (double ms : {live[r], native[r]})
            peak_ok &= compute_gemm_tflops(m,n,k,ms) <= kH100DenseFp16PeakTflops;
    }
    const bool stable = std::max(cv, live_cv) <= kMaxCvPct;
    const char* gate = "N/A";
    if (!ok || !peak_ok || !stable) gate = "INVALID";
    else if (shape.is_primary) gate = gate_level_str(evaluate_gate(100 * total_live / total_native));
    for (int r = 0; r < kDefaultBenchRounds; ++r) {
        std::printf("%lld,\"%s\",sm_90a,%d,%d,unknown,", run_id, prop.name, runtime, driver);
        std::printf("cublas,reference,NA,0,NA,%d,%d,%d,%d,%.9g,%.9g,100,0,0,0,%.6g,REFERENCE,%d\n",
                    m,n,k,r+1,live[r],compute_gemm_tflops(m,n,k,live[r]),live_cv,int(ok));
        std::printf("%lld,\"%s\",sm_90a,%d,%d,unknown,", run_id, prop.name, runtime, driver);
        std::printf("v8e_128x256_tmastore,E,%dx%dx%d,%d,m64n256k16,%d,%d,%d,%d,%.9g,%.9g,%.6f,%.9g,%.9g,%.9g,%.6g,%s,%d\n",
                    BM,BN,BK,Stages,m,n,k,r+1,native[r],compute_gemm_tflops(m,n,k,native[r]),
                    100 * live[r] / native[r],error.rel,error.row,error.peak,cv,gate,int(ok));
    }
    if (!ok) return kExitNumericalGateFail;
    if (!peak_ok) return kExitSuperPeakSanity;
    return stable ? kExitOk : kExitCvUnstable;
}
} // namespace v8e
} // namespace hopper_v8

int main(int argc, char** argv) {
    using namespace hopper_v8;
    using namespace hopper_v8::v8e;
    const auto* selected = argc == 1 ? nullptr : open_benchmark_csv(argc, argv);
    if (argc != 1 && !selected) return kExitInvalidArgs;
    int device, driver, runtime;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 9 || prop.minor != 0) return kExitArchUnsupported;
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    cudaStream_t stream;
    cublasHandle_t handle;
    check(cudaStreamCreate(&stream));
    check(cublasCreate(&handle));
    check(cublasSetStream(handle, stream));
    const long long run_id = std::chrono::system_clock::now().time_since_epoch().count();
    std::puts(kCsvHeader);
    int result = kExitOk;
    for (const auto& shape : kProblemMatrix) {
        if (selected && selected != &shape) continue;
        int status = benchmark(shape, handle, stream, prop, driver, runtime, run_id);
        if (status != kExitOk && (result == kExitOk || result == kExitCvUnstable)) result = status;
    }
    check(cublasDestroy(handle));
    check(cudaStreamDestroy(stream));
    return result;
}
