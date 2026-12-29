// nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a gemm_v8a_wgmma_largeN.cu -lcublas -o v8a
// Run ./v8a [square dimension] [warpgroup N] [warpgroups per CTA].
// vs v6 (mma.sync 35.9%) / vs v7 (m64n8k16 8.7%):
// 1. Bottleneck: v6 requires per-warp register loads; v7 issues 16 narrow instructions for N=128.
// 2. Design: 128 threads read K-major SMEM operands directly via one wide m64n128/256k16 WGMMA.
// 3. Trade-off & Gate: N/2 FP32 accumulators per thread, shared B across 2 warpgroups, live cuBLAS paired check.
#include "hopper_v8_contract.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace hopper_v8;
using Half = __half;
constexpr int BK = 64;
constexpr int Stages = 3;
constexpr int Atom = kSmemSwizzleAlignBytes;
static_assert(BK * sizeof(Half) * 8 == Atom && kAlignHalfs == 8);

// 1. Layout: 64 halfs (128 B) per row, XOR phase repeats every 8 rows; step s starts at tile_base + 32*s.
// 2. Descriptor: [13:0]=addr/16, [29:16]=LBO/16=1 (implicit 128B K-major), [45:32]=SBO/16=64,
//    [51:49]=base_offset=0, [63:62]=1 (128B swizzle mode).
// 3. Bounds: reserved bits zeroed; re-encode per step to avoid carry overflow.
__device__ __forceinline__ uint64_t descriptor(const Half* tile, int step) {
    const uint32_t addr = __cvta_generic_to_shared(tile + step * 16);
    return encode_gmma_desc(addr, kAlignBytes, Atom, GmmaSwizzle::k128B);
}

template<int N>
__device__ __forceinline__ void mma(float (&acc)[N / 2], uint64_t a, uint64_t b) {
    static_assert(N == 128 || N == 256);
    // scale-D=true, scale-A=scale-B=+1, trans-A=trans-B=0 (K-major SS).
    if constexpr (N == 128) {
        asm volatile(
            "{ .reg .pred accumulate; setp.ne.b32 accumulate, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7, "
            "%8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, "
            "%24, %25, %26, %27, %28, %29, %30, %31, "
            "%32, %33, %34, %35, %36, %37, %38, %39, "
            "%40, %41, %42, %43, %44, %45, %46, %47, "
            "%48, %49, %50, %51, %52, %53, %54, %55, "
            "%56, %57, %58, %59, %60, %61, %62, %63}, "
            "%64, %65, accumulate, 1, 1, 0, 0; }\n"
            :
            "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
            "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
            "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
            "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
            "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
            "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
            "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
            "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]),
            "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]),
            "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]),
            "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]),
            "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]),
            "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]),
            "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]),
            "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]),
            "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
            : "l"(a), "l"(b) : "memory");
    }
    else {
        asm volatile(
            "{ .reg .pred accumulate; setp.ne.b32 accumulate, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7, "
            "%8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, "
            "%24, %25, %26, %27, %28, %29, %30, %31, "
            "%32, %33, %34, %35, %36, %37, %38, %39, "
            "%40, %41, %42, %43, %44, %45, %46, %47, "
            "%48, %49, %50, %51, %52, %53, %54, %55, "
            "%56, %57, %58, %59, %60, %61, %62, %63, "
            "%64, %65, %66, %67, %68, %69, %70, %71, "
            "%72, %73, %74, %75, %76, %77, %78, %79, "
            "%80, %81, %82, %83, %84, %85, %86, %87, "
            "%88, %89, %90, %91, %92, %93, %94, %95, "
            "%96, %97, %98, %99, %100, %101, %102, %103, "
            "%104, %105, %106, %107, %108, %109, %110, %111, "
            "%112, %113, %114, %115, %116, %117, %118, %119, "
            "%120, %121, %122, %123, %124, %125, %126, %127}, "
            "%128, %129, accumulate, 1, 1, 0, 0; }\n"
            :
            "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
            "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
            "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
            "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
            "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
            "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
            "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
            "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]),
            "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]),
            "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]),
            "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]),
            "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]),
            "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]),
            "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]),
            "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]),
            "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]),
            "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]),
            "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]),
            "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]),
            "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]),
            "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]),
            "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]),
            "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]),
            "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]),
            "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]),
            "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]),
            "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]),
            "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]),
            "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]),
            "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]),
            "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]),
            "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127])
            : "l"(a), "l"(b) : "memory");
    }
}

// 1. Coalesced 16B vectorized global load (32 threads cover 4 rows).
// 2. Swizzled SMEM destination applies chunk XOR (row & 7) matching the WGMMA descriptor.
// 3. Full-tile contract: base pointers, strides, and vector accesses are 16B aligned.
template<int Rows, int Threads>
__device__ __forceinline__ void copy_tile(Half* dst, const Half* src, int stride) {
    static_assert(Rows * BK % (Threads * kAlignHalfs) == 0);
    #pragma unroll
    for (int index = threadIdx.x; index < Rows * 8; index += Threads) {
        const int row = index / 8;
        const int col = (index % 8) * kAlignHalfs;
        const uint32_t address = __cvta_generic_to_shared(
            dst + swizzle_128b_kmajor_half_offset(row, col));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(address), "l"(src + row * stride + col) : "memory");
    }
}

// v8b can replace issue/await with two TMA boxes and a per-stage mbarrier.
template<int M, int N, int Threads>
__device__ __forceinline__ void issue(Half* stage, const Half* a, const Half* b,
                                      int stride, int tile) {
    const int offset = tile * BK;
    if (offset < stride) {
        copy_tile<M, Threads>(stage, a + offset, stride);
        copy_tile<N, Threads>(stage + M * BK, b + offset, stride);
    }
    // Empty tail groups preserve the same wait distance during drain.
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void await_stage() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
}

template<int N, int Groups>
__global__ void gemm(const Half* __restrict__ a, const Half* __restrict__ b,
                     Half* __restrict__ d, int n, int k) {
    static_assert(Groups == 1 || Groups == 2);
    constexpr int M = Groups * 64;
    constexpr int Threads = Groups * kWarpgroupThreads;
    constexpr int StageSize = (M + N) * BK;
    extern __shared__ __align__(1024) Half ring[];
    const int group = threadIdx.x / kWarpgroupThreads;
    const int row = blockIdx.y * M;
    const int col = blockIdx.x * N;
    a += row * k;
    b += col * k;
    float acc[N / 2] = {};

    // 1. Prime 2 pipeline stages (A + B per K-tile), keeping the 3rd slot for next prefetch.
    // 2. Wait on oldest stage + CTA sync while overlapping 2 in-flight copies; commit 4 WGMMAs/group.
    // 3. wgmma.wait_group 0 drains reads before __syncthreads protects shared B from overwrite.
    #pragma unroll
    for (int t = 0; t < Stages - 1; ++t)
        issue<M, N, Threads>(ring + t * StageSize, a, b, k, t);
    for (int t = 0; t < k / BK; ++t) {
        await_stage();
        const int next = t + Stages - 1;
        issue<M, N, Threads>(ring + (next % Stages) * StageSize, a, b, k, next);
        const Half* stage = ring + (t % Stages) * StageSize;
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[i]));
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int s = 0; s < BK / 16; ++s) {
            mma<N>(acc, descriptor(stage + group * 64 * BK, s),
                   descriptor(stage + M * BK, s));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n"
                     "wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[i]));
        __syncthreads();
    }

    // 1. Each warp owns 16 rows; 4 lanes collaboratively store 8 cols across two rows (delta=8).
    // 2. Each 4-reg chunk stores upper-row pair + lower-row pair via aligned half2 writes.
    // 3. Single round-to-nearest-even FP32->FP16 conversion after full K reduction.
    const auto coord = decode_wgmma_m64_acc_coord(threadIdx.x % kWarpgroupThreads);
    Half* base = d + (row + group * 64) * n + col + coord.col_pair;
    #pragma unroll
    for (int chunk = 0; chunk < N / 8; ++chunk) {
        const int r = 4 * chunk;
        *reinterpret_cast<half2*>(base + coord.m0 * n + chunk * 8) =
            __floats2half2_rn(acc[r], acc[r + 1]);
        *reinterpret_cast<half2*>(base + coord.m1 * n + chunk * 8) =
            __floats2half2_rn(acc[r + 2], acc[r + 3]);
    }
}

#define CHECK(call) do {                                                   \
    const auto status = (call);                                            \
    if (status != 0) {                                                     \
        std::fprintf(stderr, "%s failed (%d) at %d\n", #call, int(status), __LINE__); \
        throw int(kExitNumericalGateFail);                                 \
    }                                                                      \
} while (false)

template<class T>
struct Buffer {
    static constexpr size_t pad = 1024;
    T* raw = nullptr;
    T* data;
    size_t count;
    explicit Buffer(size_t elements) : count(elements) {
        CHECK(cudaMalloc(&raw, (count + 2 * pad) * sizeof(T)));
        data = raw + pad;
        CHECK(cudaMemset(raw, 0xa5, pad * sizeof(T)));
        CHECK(cudaMemset(data + count, 0xa5, pad * sizeof(T)));
    }
    ~Buffer() { cudaFree(raw); }
    bool intact() const {
        std::array<unsigned char, pad * sizeof(T)> bytes;
        for (const T* edge : {raw, data + count}) {
            CHECK(cudaMemcpy(bytes.data(), edge, bytes.size(), cudaMemcpyDeviceToHost));
            for (auto byte : bytes) if (byte != 0xa5) return false;
        }
        return true;
    }
};

bool verify(const Buffer<Half>& output, const Buffer<float>& reference,
            const std::vector<Half>& a, const std::vector<Half>& b, int n, std::array<double, 3>& errors) {
    constexpr int rows = 64;
    std::vector<Half> result(rows * n);
    std::vector<float> ref(rows * n);
    double diff2 = 0, norm2 = 0, worst = 0, max_error = 0, max_ref = 0;
    auto ratio = [](double error, double scale) {
        return scale > 0 ? error / scale : (error == 0 ? 0.0 : double(INFINITY));
    };
    for (int start = 0; start < n; start += rows) {
        CHECK(cudaMemcpy(result.data(), output.data + start * n,
                         result.size() * sizeof(Half), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ref.data(), reference.data + start * n,
                         ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i) {
            double row_error = 0, row_norm = 0;
            for (int j = 0; j < n; ++j) {
                const double x = __half2float(result[i * n + j]);
                const double y = ref[i * n + j];
                if (!std::isfinite(x) || !std::isfinite(y)) return false;
                row_error += (x - y) * (x - y);
                row_norm += y * y;
                max_error = std::max(max_error, std::abs(x - y));
                max_ref = std::max(max_ref, std::abs(y));
            }
            diff2 += row_error;
            norm2 += row_norm;
            worst = std::max(worst, std::sqrt(ratio(row_error, row_norm)));
        }
        // Independent FP64 dot product per slab checks the cuBLAS transpose.
        const int row = start + rows - 1;
        const int col = (row * 17 + 3) % n;
        double dot = 0;
        for (int k = 0; k < n; ++k)
            dot += double(__half2float(a[row * n + k])) * __half2float(b[col * n + k]);
        if (std::abs(dot - ref[(rows - 1) * n + col]) > kMaxFullRelL2 * std::max(1.0, std::abs(dot)))
            return false;
    }
    const double rel = std::sqrt(ratio(diff2, norm2));
    const double peak = ratio(max_error, max_ref);
    errors = {rel, worst, peak};
    std::fprintf(stderr, "rel_l2=%.8g max_row_l2=%.8g max_abs_over_refmax=%.8g\n", rel, worst, peak);
    return rel <= kMaxFullRelL2 && worst <= kMaxRowRelL2 && peak <= kMaxAbsOverRefMax;
}

using Samples = std::array<double, kDefaultBenchRounds>;
struct Stats { double median, cv; };
Stats summarize(Samples samples) {
    std::sort(samples.begin(), samples.end());
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double variance = 0;
    for (double x : samples) variance += (x - mean) * (x - mean);
    return {samples[samples.size() / 2], 100 * std::sqrt(variance / samples.size()) / mean};
}

template<int N, int Groups>
int run(int n, const cudaDeviceProp* csv_device = nullptr) {
    constexpr int M = 64 * Groups;
    constexpr int bytes = Stages * (M + N) * BK * sizeof(Half);
    if (n % N || n % M || n % BK) return kExitInvalidArgs;
    CHECK(cudaFuncSetAttribute(gemm<N, Groups>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const size_t count = size_t(n) * n;
    Buffer<Half> a(count), b(count), d(count), baseline(count);
    Buffer<float> ref(count);
    std::vector<Half> host_a(count), host_b(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-0.5f, 0.5f);
    for (auto* host : {&host_a, &host_b})
        for (auto& x : *host) x = __float2half(uniform(rng));
    CHECK(cudaMemcpy(a.data, host_a.data(), count * sizeof(Half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b.data, host_b.data(), count * sizeof(Half), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d.data, 0xff, count * sizeof(Half)));
    CHECK(cudaMemset(ref.data, 0xff, count * sizeof(float)));
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    const float alpha = 1, beta = 0;
    auto blas = [&](void* out, cudaDataType_t type) {
        // Column-major view D^T = (B_nk^T)^T * A^T.
        CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n,
              &alpha, b.data, CUDA_R_16F, n, a.data, CUDA_R_16F, n,
              &beta, out, type, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    auto live = [&] { blas(baseline.data, CUDA_R_16F); };
    auto launch = [&] {
        gemm<N, Groups><<<dim3(n / N, n / M), Groups * kWarpgroupThreads, bytes>>>(
            a.data, b.data, d.data, n, n);
        CHECK(cudaGetLastError());
    };
    blas(ref.data, CUDA_R_32F);
    launch();
    CHECK(cudaDeviceSynchronize());
    auto guards = [&] {
        return a.intact() && b.intact() && d.intact() && baseline.intact() && ref.intact();
    };
    std::array<double, 3> errors{};
    if (!guards() || !verify(d, ref, host_a, host_b, n, errors)) {
        std::fprintf(stderr, "Guard or numerical verification failed\n");
        return kExitNumericalGateFail;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    do {
        for (int i = 0; i < kDefaultWarmupIters; ++i) {
            live();
            launch();
        }
        CHECK(cudaDeviceSynchronize());
    } while (std::chrono::duration<double>(Clock::now() - start).count() < kGlobalClockWarmupSec);

    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    auto measure = [&](auto& operation) {
        CHECK(cudaEventRecord(begin));
        for (int i = 0; i < kDefaultBenchIters; ++i) operation();
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        const double rate = compute_gemm_tflops(n, n, n, double(ms) / kDefaultBenchIters);
        if (!(rate > 0 && rate <= kH100DenseFp16PeakTflops)) throw int(kExitSuperPeakSanity);
        return double(ms) / kDefaultBenchIters;
    };
    Samples native{}, vendor{};
    for (int i = 0; i < kDefaultBenchRounds; ++i) {
        if (i % 2 == 0) vendor[i] = measure(live);
        native[i] = measure(launch);
        if (i % 2 == 1) vendor[i] = measure(live);
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    CHECK(cublasDestroy(handle));
    if (!guards() || !verify(d, ref, host_a, host_b, n, errors)) return kExitNumericalGateFail;
    const Stats x = summarize(native), y = summarize(vendor);
    const double pct = 100 * y.median / x.median;
    if (csv_device) {
        int runtime, driver;
        CHECK(cudaRuntimeGetVersion(&runtime));
        CHECK(cudaDriverGetVersion(&driver));
        const long long id = std::chrono::system_clock::now().time_since_epoch().count();
        const double ratio = 100 * std::accumulate(vendor.begin(), vendor.end(), 0.0) /
                             std::accumulate(native.begin(), native.end(), 0.0);
        const bool stable = std::max(x.cv, y.cv) <= kMaxCvPct;
        const char* gate = n == 4096 ? gate_level_str(evaluate_gate(ratio)) : "N/A";
        std::puts(kCsvHeader);
        for (int r = 0; r < kDefaultBenchRounds; ++r) {
            std::printf("%lld,\"%s\",sm_90a,%d,%d,unknown,cublas,reference,NA,0,NA,"
                        "%d,%d,%d,%d,%.12g,%.12g,100,0,0,0,%.6g,REFERENCE,1\n",
                        id, csv_device->name, runtime, driver, n,n,n,r+1,vendor[r],
                        compute_gemm_tflops(n,n,n,vendor[r]),y.cv);
            std::printf("%lld,\"%s\",sm_90a,%d,%d,unknown,v8a_wgmma_largeN,A,%dx%dx%d,%d,m64n%dk16,"
                        "%d,%d,%d,%d,%.12g,%.12g,%.9g,%.9g,%.9g,%.9g,%.6g,%s,1\n",
                        id, csv_device->name, runtime, driver, M,N,BK,Stages,N,n,n,n,r+1,native[r],
                        compute_gemm_tflops(n,n,n,native[r]),100 * vendor[r] / native[r],
                        errors[0],errors[1],errors[2],x.cv,
                        stable ? gate : "INVALID");
        }
        return stable ? kExitOk : kExitCvUnstable;
    }
    std::printf("n=%d CTA=%dx%dx%d median_TFLOPS=%.3f CV=%.3f%% "
                "cuBLAS_median_TFLOPS=%.3f cuBLAS_CV=%.3f%% live=%.3f%%\n",
                n, M, N, BK, compute_gemm_tflops(n,n,n,x.median), x.cv,
                compute_gemm_tflops(n,n,n,y.median), y.cv, pct);
    if (x.cv > kMaxCvPct || y.cv > kMaxCvPct) return kExitCvUnstable;
    for (const auto& shape : kProblemMatrix)
        if (shape.is_primary && n == shape.n) std::puts(gate_level_str(evaluate_gate(pct)));
    return kExitOk;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace hopper_v8;
    int args[] = {kProblemMatrix[1].n, 128, 2};
    const auto* selected = open_benchmark_csv(argc, argv);
    if (selected) {
        args[0] = selected->n;
        argc = 1;
    }
    if (argc > 4) return kExitInvalidArgs;
    for (int i = 1; i < argc; ++i) {
        const char* end = argv[i] + std::strlen(argv[i]);
        const auto parsed = std::from_chars(argv[i], end, args[i - 1]);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return kExitInvalidArgs;
    }
    const auto [n, width, groups] = args;
    if (n <= 0 || n > 46340 || (width != 128 && width != 256) ||
        (groups != 1 && groups != 2) || n % width) return kExitInvalidArgs;
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 9 || prop.minor != 0) return kExitArchUnsupported;
    if (selected) return run<128, 2>(n, &prop);
    if (width == 128) return groups == 1 ? run<128, 1>(n) : run<128, 2>(n);
    return groups == 1 ? run<256, 1>(n) : run<256, 2>(n);
} catch (int code) {
    return code;
}
