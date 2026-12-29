// nvcc -std=c++17 -O3 -gencode arch=compute_90a,code=sm_90a gemm_v8b_tma_ws.cu -lcuda -lcublas -o v8b
// Define HOPPER_V8B_NO_MAIN to embed the launcher in a separate harness.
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
namespace v8b {
constexpr int BM = 128, BN = 128, BK = 64, Stages = 4;
constexpr int WG = kWarpgroupThreads, Threads = 3 * WG;
constexpr int ABytes = BM * BK * sizeof(half);
constexpr int StageBytes = ABytes + BN * BK * sizeof(half);
constexpr int BarrierBase = Stages * StageBytes;
constexpr int SharedBytes = BarrierBase + 2 * Stages * sizeof(uint64_t);
static_assert(StageBytes % kSmemSwizzleAlignBytes == 0 && ABytes % 1024 == 0);
static_assert(SharedBytes < (1 << 18) && WG * (40 + 2 * 232) <= 65536);

// 1. Problem: two consumer warpgroups share B without redundant loads under async TMA.
// vs v8a / CUTLASS ex48 (53.4%): hardware 2D TMA replaces thread-level address ALU & cp.async.
// 2. Protocol: full[s] tracks 1 producer arrival + 2 TMA byte counts; empty[s] tracks 2 consumer WGs.
// 3. Boundary: initial phase=0; sequence counter advances continuously across persistent tiles.
__device__ __forceinline__ void init_barrier(unsigned addr, unsigned arrivals) {
    // Initialize 64-bit CTA mbarrier arrival count and phase bit.
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void wait_phase(unsigned addr, unsigned parity) {
    // Poll mbarrier.try_wait.parity until the target phase flips.
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(addr), "r"(parity) : "memory");
    } while (!done);
}

__device__ __forceinline__ void load_box(unsigned dst, const CUtensorMap* map,
                                         int k, int row, unsigned full) {
    // Issue 2D TMA bulk tensor load at element coords (k, row), crediting full[s] tx-bytes.
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(k), "r"(row), "r"(full) : "memory");
}

__device__ __forceinline__ void release_slot(unsigned empty) {
    // Release consumer read ownership; final arrival flips the empty barrier phase.
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty) : "memory");
}

// 1. Consumer warpgroup owns 64 rows (64 FP32 accumulators/thread for N=128).
// vs v8a / CUTLASS ex48: keeps 1 in-flight WGMMA group to overlap adjacent K-tiles.
// 2. Both K-major SMEM descriptors use 128B swizzle (8-row stride = 1024 B).
// 3. Re-encodes descriptor per K16 substep; hardware applies row-XOR swizzle.
__device__ __forceinline__ void mma(float (&d)[64], unsigned a, unsigned b) {
    const uint64_t da = encode_gmma_desc(a, kAlignBytes, kSmemSwizzleAlignBytes, GmmaSwizzle::k128B);
    const uint64_t db = encode_gmma_desc(b, kAlignBytes, kSmemSwizzleAlignBytes, GmmaSwizzle::k128B);
    // Asynchronous warpgroup m64n128k16 FP16->FP32 MMA (scale_d=1, scale_a/b=+1, K-major).
    asm volatile("{ .reg .pred accumulate; setp.ne.b32 accumulate, 1, 0; "
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,"
                 "%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,"
                 "%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,"
                 "%40,%41,%42,%43,%44,%45,%46,%47,"
                 "%48,%49,%50,%51,%52,%53,%54,%55,"
                 "%56,%57,%58,%59,%60,%61,%62,%63"
                 "}, %64, %65, accumulate, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db) : "memory");
}

__device__ __forceinline__ void store_tile(half* out, int n, int lane, const float (&d)[64]) {
    const auto coord = decode_wgmma_m64_acc_coord(lane);
    #pragma unroll
    for (int chunk = 0; chunk < BN / 8; ++chunk) {
        const int col = chunk * 8 + coord.col_pair;
        const int reg = 4 * chunk;
        *reinterpret_cast<half2*>(out + size_t(coord.m0) * n + col) = __floats2half2_rn(d[reg], d[reg+1]);
        *reinterpret_cast<half2*>(out + size_t(coord.m1) * n + col) = __floats2half2_rn(d[reg+2], d[reg+3]);
    }
}

// 1. Persistent 1P/2C CTA reuses the 4-stage SMEM ring across output tiles.
// 2. Grid capped at SM count; producer & consumers advance identical grid-stride sequences.
// 3. Only initialization uses CTA __syncthreads; steady-state relies solely on per-stage mbarriers.
__global__ __launch_bounds__(Threads, 1) void kernel(
        const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b,
        half* __restrict__ out, int n, int k, int tiles) {
    extern __shared__ __align__(1024) unsigned char storage[];
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(storage));
    const unsigned full = base + BarrierBase;
    const unsigned empty = full + Stages * 8;
    const int tid = threadIdx.x;
    const int group = tid / WG;
    if (group == 0) {
        // Release excess registers from producer WG back to the CTA register pool.
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid < Stages) {
            init_barrier(full + tid * 8, 1);
            init_barrier(empty + tid * 8, 2 * WG);
            // Publish mbarrier initialization to the TMA async proxy.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    } else {
        // Claim 232 registers/thread for each consumer WG from the CTA pool.
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    }
    __syncthreads();
    if (group == 0 && tid >= 32) return;
    const int columns = n / BN;
    const int steps = k / BK;
    uint64_t sequence = 0;
    if (group == 0) {
        unsigned elected;
        // Elect a single lane in warp 0 to issue TMA descriptors.
        asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }"
                     : "=r"(elected));
        if (!elected) return;
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
            const int row = tile / columns * BM;
            const int col = tile % columns * BN;
            for (int step = 0; step < steps; ++step, ++sequence) {
                const unsigned slot = sequence % Stages;
                const unsigned phase = (sequence / Stages) & 1;
                if (sequence >= Stages) wait_phase(empty + slot * 8, phase ^ 1);
                const unsigned ready = full + slot * 8;
                const unsigned dst = base + slot * StageBytes;
                // Register expected TMA byte count and complete single producer arrival.
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(ready), "r"(StageBytes) : "memory");
                load_box(dst, &map_a, step * BK, row, ready);
                load_box(dst + ABytes, &map_b, step * BK, col, ready);
            }
        }
        return;
    }
    const int row_offset = (group - 1) * 64;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        float d[64] = {};
        #pragma unroll
        for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i]));
        // Fence regular accumulator zero-init before async WGMMA reads/writes.
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        for (int step = 0; step < steps; ++step, ++sequence) {
            const unsigned slot = sequence % Stages;
            wait_phase(full + slot * 8, (sequence / Stages) & 1);
            const unsigned src = base + slot * StageBytes;
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                mma(d, src + (row_offset * BK + kk) * 2, src + ABytes + kk * 2);
            }
            // Commit 4 K16 substeps as 1 group; wait_group 1 ensures prior stage SMEM is free.
            asm volatile("wgmma.commit_group.sync.aligned;\n\t"
                         "wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (step) release_slot(empty + ((sequence - 1) % Stages) * 8);
        }
        // Drain final WGMMA group before reading FP32 accumulators in epilogue.
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i]));
        release_slot(empty + ((sequence - 1) % Stages) * 8);
        const int row = tile / columns * BM + row_offset;
        store_tile(out + size_t(row) * n + tile % columns * BN, n, tid % WG, d);
    }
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

CUtensorMap encode_map(const half* ptr, int rows, int k, int box_rows) {
    CUtensorMap map{};
    const cuuint64_t dims[] = {cuuint64_t(k), cuuint64_t(rows)};
    const cuuint64_t stride[] = {cuuint64_t(k) * sizeof(half)};
    const cuuint32_t box[] = {BK, cuuint32_t(box_rows)};
    const cuuint32_t steps[] = {1, 1};
    CUresult status = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
        const_cast<half*>(ptr), dims, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled status %d\n", int(status));
        std::exit(kExitTmaEncodeFailed);
    }
    return map;
}

// Pre-encoded TMA plan constructed outside timing loops; full-tile inputs only.
struct Plan {
    CUtensorMap a, b;
    int n, k, tiles, blocks;
    Plan(const half* lhs, const half* rhs, int m, int width, int depth) : n(width), k(depth) {
        if (!lhs || !rhs || (uintptr_t(lhs) | uintptr_t(rhs)) % kAlignBytes ||
            m <= 0 || n <= 0 || k <= 0 || m % BM || n % BN || k % BK ||
            int64_t(m / BM) * (n / BN) > INT32_MAX - 65536) std::exit(kExitInvalidArgs);
        int device;
        cudaDeviceProp prop{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        if (prop.major != 9 || prop.minor != 0 || prop.sharedMemPerBlockOptin < SharedBytes)
            std::exit(kExitArchUnsupported);
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
        a = encode_map(lhs, m, k, BM);
        b = encode_map(rhs, n, k, BN);
        tiles = (m / BM) * (n / BN);
        blocks = std::min(tiles, prop.multiProcessorCount);
    }
    void launch(half* out, cudaStream_t stream) const {
        if (!out || uintptr_t(out) % kAlignBytes) std::exit(kExitInvalidArgs);
        kernel<<<blocks, Threads, SharedBytes, stream>>>(a, b, out, n, k, tiles);
        check(cudaGetLastError());
    }
};

#ifndef HOPPER_V8B_NO_MAIN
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
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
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
    Plan plan(a.data, b.data, m, n, k);
    auto launch = [&](bool native) {
        if (native) {
            plan.launch(out.data, stream);
        } else {
            // Row-major D = A @ B_nk^T maps to column-major D^T = B_nk @ A^T.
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
    } while (std::chrono::duration<double>(Clock::now() - start).count() < kGlobalClockWarmupSec);

    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    Times native{}, live{};
    for (int r = 0; r < kDefaultBenchRounds; ++r) {
        for (int turn = 0; turn < 2; ++turn) {
            const bool ours = (r + turn) & 1;
            check(cudaEventRecord(begin, stream));
            for (int i = 0; i < kDefaultBenchIters; ++i) launch(ours);
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, begin, end));
            if (!(elapsed > 0) || !std::isfinite(elapsed)) return kExitCvUnstable;
            (ours ? native[r] : live[r]) = double(elapsed) / kDefaultBenchIters;
        }
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    const Errors error = compare(out, ref, n);
    bool ok = error.pass();
    for (const Buffer* buf : {&a, &b, &out, &ref}) ok &= buf->intact();
    // Independent CPU FP64 spot-check on off-diagonal reference elements.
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
        std::printf("v8b_tma_ws,B,%dx%dx%d,%d,m64n128k16,%d,%d,%d,%d,%.9g,%.9g,%.6f,%.9g,%.9g,%.9g,%.6g,%s,%d\n",
                    BM,BN,BK,Stages,m,n,k,r+1,native[r],compute_gemm_tflops(m,n,k,native[r]),
                    100 * live[r] / native[r],error.rel,error.row,error.peak,cv,gate,int(ok));
    }
    if (!ok) return kExitNumericalGateFail;
    if (!peak_ok) return kExitSuperPeakSanity;
    return stable ? kExitOk : kExitCvUnstable;
}
#endif
} // namespace v8b
} // namespace hopper_v8

#ifndef HOPPER_V8B_NO_MAIN
int main(int argc, char** argv) {
    using namespace hopper_v8;
    using namespace hopper_v8::v8b;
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
#endif
