#include <mma.h>
#include <cuda_pipeline.h>
#include "gemm_common.h"
// ============================================================================
// v6 · 分层模板化 GEMM(对标 CUTLASS 的设计模式,不是复刻其代码)
//
// 【为什么要这一版】v0–v5 是"逐版递进"的教学梯:每一版把 tile / warp 排布 /
// 流水深度**硬编码**在 kernel 里。于是"改一个 tile 尺寸"= 改十几处常量,而
// split-K、epilogue 融合这类**正交能力**无处安放。
// v6 把 GEMM 拆成三层正交 policy —— CUTLASS 的核心洞察正在于此:
//
//   ① CTA 级  (CtaTile)  :BM/BN/BK + 流水级数 STAGES    —— "搬多少、几级流水"
//   ② warp 级 (WarpArr)  :WARPS_M × WARPS_N 的排布       —— "每个 warp 认领哪块"
//   ③ 指令级  (原语函数)  :ldmatrix / mma.sync            —— "用什么指令算"
//   (+) Epilogue policy  :Identity / Bias+SiLU           —— "算完怎么写出"
//
// 三层各自独立:换 STAGES 不动 warp 排布;换 epilogue 不动任何一个循环。
// 这不是"更短或更快的 GEMM",而是"同样的 GEMM,把变化点收进 policy" —— 被问
// 「你懂 CUTLASS 的分层吗」时,能指着这三个模板参数说清哪一层管什么。
//
// 【本版新增的两项正交能力】
//   1. split-K:M·N 小、K 大时(如 1024²×8192 的 up_proj 形状),M·N/(BM·BN)
//      个 CTA 喂不满 128 个 SM,而 K 方向是可并行的富矿。做法:grid.z 切 K,
//      各 CTA 写 fp32 部分和到 workspace,再由 reduce kernel 求和 + epilogue。
//      **为什么不用 atomicAdd**:fp32 原子加的求和顺序不确定 → 同输入两次跑
//      不逐位相同,违反本仓 3 轮逐位可比的复现纪律。
//   2. epilogue 融合:把 bias 加与 SiLU 放进写回段,省掉"再跑一个逐元素 kernel"
//      所需的**一整轮输出读写**(读 C + 写 C)。
//
// 契约:M % BM == 0、N % BN == 0、K % BK == 0(split 时另需 K % (BK*split) == 0)。
// ============================================================================
using namespace nvcuda;

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// ── policy 层 ①:CTA tile ────────────────────────────────────────────────────
template <int BM_, int BN_, int BK_, int STAGES_>
struct CtaTile {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BK % 16 == 0,
                  "tile 必须是 mma 形状的整数倍");
    // smem 行宽 +8 half = +16B 的错位:消 ldmatrix 8 行读取的 bank 冲突
    // (推导见 v5 文件头;对 BK=32/64 都成立:8 行起始 bank 两两不同)
    static constexpr int A_LDM = BK + 8;
    static constexpr int B_LDM = BN + 8;
};

// ── policy 层 ②:warp 排布(每个 warp 认领 CTA tile 的哪一块) ────────────────
template <int WM_, int WN_>
struct WarpArr {
    static constexpr int WM = WM_, WN = WN_;
    static constexpr int WARPS = WM * WN;
    static constexpr int THREADS = WARPS * 32;
};

// ── epilogue policy ────────────────────────────────────────────────────────
enum class Epi { Identity, BiasSilu };

// ── policy 层 ③:指令原语(与 v5 逐字相同 —— 指令级 policy 的"实现体") ──────
// ldmatrix.x4 加载 4 个 8x8(row-major),结果 = mma 的 a0..a3(同一 ISA 定义,零拷贝)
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

// ldmatrix.x4.trans:从 row-major 的 B_s 转置加载,结果恰好 = mma 的 b0/b1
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

// cp.async 只发拷贝、**不 commit** —— 把 commit 交给调用方,是为了保证
// 「每个 k-step 恰好一个 commit 组」这个不变量(理由见下方流水注释)。
// 【实验开关】COPY_UNROLL=false 的版本单独成一个函数 —— 而不是同一个函数里的分支。
// 写成 `if (false) { ...loop... }` 时 nvcc 仍会分析那个循环并报
// `warning #128-D: loop is not reachable`;试过 `if constexpr` 也压不住
// (因为分派函数里 `return` 之后的循环对另一实例化确实不可达)。
// 正解:两个**并列**函数各含自己的循环,分派函数里一行循环都没有。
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
    // 【实验开关】COPY_UNROLL=false 时禁止展开拷贝循环 —— 用于验证
    // 「cp.async 的发射宽度(codegen)是 5% 差异的来源」这一假设(EXP-K11 §8 归因要求)
    if constexpr (COPY_UNROLL)
        issue_tile_load_unroll<CTA>(As, Bs, A, B, N, K, bm, bn, k0, tid, nthr);
    else
        issue_tile_load_no_unroll<CTA>(As, Bs, A, B, N, K, bm, bn, k0, tid, nthr);
}

// ── 主 kernel ───────────────────────────────────────────────────────────────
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
    constexpr int WM = BM / WA::WM;          // 每个 warp 的 M 跨度
    constexpr int WN = BN / WA::WN;          // 每个 warp 的 N 跨度
    constexpr int FM = WM / 16, FN = WN / 8; // 该 warp 的 fragment 个数

    // 动态 shared memory:静态 smem 上限 48KB,STAGES=3 的 128x128x32 要 55.5KB,
    // 装不下(实测 ptxas error: uses too much shared data)。CUTLASS 也正是因此
    // 全程用动态 smem —— 好处是 tile/级数在编译期算完、运行时按需申请,
    // 不必为"最深的流水"把所有实例都钉死在 48KB 以内。
    extern __shared__ char smem_raw[];
    half* As_all;
    half* Bs_all;
    if constexpr (STATICSMEM) {
        // 对照臂:静态 smem(只对装得下 48KB 的配置成立,如 STAGES=2)
        __shared__ half sAs[ST][BM][CTA::A_LDM];
        __shared__ half sBs[ST][BK][CTA::B_LDM];
        As_all = &sAs[0][0][0];
        Bs_all = &sBs[0][0][0];
    } else {
        As_all = reinterpret_cast<half*>(smem_raw);
        Bs_all = As_all + (size_t)ST * BM * CTA::A_LDM;
    }
    // 每个 stage 在数组里是连续的一段,起址 = s * (该 stage 的元素数)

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

    const int k_per = K / split;                          // split=1 时即整个 K
    const int k_lo = SPLITK ? blockIdx.z * k_per : 0;
    const int k_hi = SPLITK ? k_lo + k_per : K;

    float acc[FM][FN][4];
#pragma unroll
    for (int m = 0; m < FM; ++m)
#pragma unroll
        for (int n = 0; n < FN; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.f;

    // ── 软件流水:先灌 ST-1 级,之后每轮"算了当前片、补下一片"。
    // 保证"stage p 在算之前一定就绪"的是 __pipeline_wait_prior(ST-2):它等到
    // "至多还剩 ST-2 组在飞",即最老的那一组(正是 stage p)完成。
    //
    // 【不变量·本版最隐蔽的一个 bug】wait_prior(N) 的语义是"等到只剩最近的 N 组",
    // 它**依赖 commit 组数恒定**。若尾部因 knext 越界而跳过 commit,在飞组数会掉到
    // 小于 ST-1,此时 wait_prior(ST-2) 退化成**空操作**,直接读到尚未完成的
    // cp.async —— 静默错误结果(实测 ST=3 三轮:rel=1.4e-2 / 6.7e-4 / 1.0e-1,不确定)。
    // 更阴的是 **ST=2 免疫**:那时 wait_prior(0) = 等全部完成,把错误完全掩盖掉,
    // 于是"改一个 STAGES 就出错"看起来像 tile 参数问题,实际是 commit 计数问题。
    // 修法:不管有没有数据要搬,每个 k-step 都发一次 __pipeline_commit()。
    for (int s = 0; s < ST - 1; ++s) {
        if (k_lo + s * BK < k_hi)
            issue_tile_load<CTA, COPY_UNROLL>(As(s), Bs(s), A, B, N, K, bm, bn, k_lo + s * BK,
                                 tid, WA::THREADS);
        __pipeline_commit();          // 空提交也要发:见下方不变量
    }

    int p = 0;
    for (int k0 = k_lo; k0 < k_hi; k0 += BK) {
        // 预取放在**等待之前**(与 v5 同序):此时槽 (p+ST-1)%ST 已被上一轮算完
        // 并在轮末 __syncthreads() 后释放,可以安全覆写;提前发 cp.async 让它在
        // 本轮的等待与计算期间并行落地 —— 放在算完之后发会少一整轮的隐藏时间。
        const int knext = k0 + (ST - 1) * BK;
        if (knext < k_hi)
            issue_tile_load<CTA, COPY_UNROLL>(As((p + ST - 1) % ST), Bs((p + ST - 1) % ST),
                                 A, B, N, K, bm, bn, knext, tid, WA::THREADS);
        if (!CONDCOMMIT) {
            __pipeline_commit();      // 恒定提交:组数不变量(见注释)
        } else if (knext < k_hi) {
            __pipeline_commit();      // 对照臂:只在真搬了数据时提交(= v5 的写法)
        }
        // 预取已发,故在飞组数 = ST-1(本轮这个 + 之前 ST-2 个);要等的是最老的
        // 那个 = 本轮要算的 stage p → 允许留下最近 ST-1 组,即 wait_prior(ST-1)
        if (CONDCOMMIT) {
            // 对照臂:提交数会变,故等待数必须跟着变(= v5 的 `k0+BK<K ? 1 : 0`)
            const int w = (knext < k_hi) ? (ST - 1) : (ST - 2);
            __pipeline_wait_prior(w);
        } else if (CONSTWAIT) {
            __pipeline_wait_prior(ST - 1);      // 编译期常量:可发射最优的 wait_group 立即数
        } else {
            // 对照臂:把等待数做成运行期值(模拟 v5 的 `k0+BK<K ? 1 : 0` 三元写法)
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
        __syncthreads();                                   // 算完才能覆写本 stage
        p = (p + 1) % ST;
    }

    // ── epilogue:mma D fragment 布局(实测验证,见 v5 的 mma_test) ──
    //   c0=D[g][2t] c1=D[g][2t+1] c2=D[g+8][2t] c3=D[g+8][2t+1]
    const int g = (tid & 31) >> 2, t = tid & 3;
#pragma unroll
    for (int m = 0; m < FM; ++m)
#pragma unroll
        for (int n = 0; n < FN; ++n) {
            const int r0 = bm + wr * WM + m * 16 + g;
            const int c0 = bn + wc * WN + n * 8 + 2 * t;
            if (SPLITK) {
                // 部分和 → fp32 workspace,索引与 reduce kernel 约定一致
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

// split-K 收尾:把 split 份 fp32 部分和加起来、套 epilogue、落 fp16 C。
// 这是**纯访存**kernel(读 split 次 + 写 1 次),没有计算 —— 所以 split 太大会亏:
// 收益曲线是"并行度上升"与"多读 (split-1) 遍输出"的对抗,本函数负责量它。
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

// ── 宿主端封装 ──────────────────────────────────────────────────────────────
// 三个具名 policy 组合 = 一个可用 GEMM。这是"分层"最直接的收益:想试别的 tile,
// 只改这里的模板实参,不碰任何循环体。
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
    // 每个模板实例各自配置一次(static 在模板函数内 = 每实例一份)
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        configured = true;
    }
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, WA::THREADS, SMEM>>>(A, B, bias, nullptr, C, M, N, K, 1);
}

// 控制变量臂:除 wait_prior 的实参是常量还是运行期值外,与 gemm_v6 逐字相同。
// 用途:把 5.0% 的优势归因到具体哪一条结构差异(EXP-K11 §8 要求)。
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

// 控制变量臂:静态 smem,其余与 gemm_v6 逐字相同(隔离"动态 vs 静态 smem")
void gemm_v6_static_smem(const half* A, const half* B, half* C, int M, int N, int K) {
    using CTA = V6_128x128x32; using W = WarpArr<2, 4>;
    auto kern = gemm_v6_kernel<CTA, W, Epi::Identity, false, true, true>;
    dim3 grid(N / CTA::BN, M / CTA::BM, 1);
    kern<<<grid, W::THREADS, 0>>>(A, B, nullptr, nullptr, C, M, N, K, 1);
}

// 控制变量臂:条件提交 + 随之调整的等待数(= v5 的流水纪律),其余逐字相同。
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

// 控制变量臂:禁止展开 cp.async 拷贝循环(其余逐字相同)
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

// 控制变量臂(EXP-K13 §1b 的归因用):把 CTA tile 从 128x128 降到 64x64,
// **其余逐字相同**(同一份分层模板、同一套 mma.sync + cp.async)。
// 目的:隔离"tile 几何 / 算术强度"这一项。
//   本臂 AI = 2*64*64*32 / ((64+64)*32*2) = 32 FLOP/B —— 与 v7(wgmma) 的 tile 几何一致。
// 判据:若本臂也≈69 TFLOPS,说明 v7 的 4.1x 降速来自 tile 而非 wgmma;
//       若本臂明显更高,则 v7 的 wgmma 用法有问题。
void gemm_v6_tile64(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<CtaTile<64, 64, 32, 2>, WarpArr<2, 2>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// 同 tile、只是换了 warp 排布(2x4 → 1x8:每 warp 128x16)——证明第②层可独立替换
void gemm_v6_warp1x8(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<V6_128x128x32, WarpArr<1, 8>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// 同 policy、只改 STAGES(2 → 3)——证明第①层可独立替换
void gemm_v6_stages3(const half* A, const half* B, half* C, int M, int N, int K) {
    launch_v6<V6_128x128x32s3, WarpArr<2, 4>, Epi::Identity>(A, B, nullptr, C, M, N, K);
}

// epilogue 融合版(bias 加 + SiLU)
void gemm_v6_bias_silu(const half* A, const half* B, const half* bias, half* C,
                       int M, int N, int K) {
    launch_v6<V6_128x128x32, WarpArr<2, 4>, Epi::BiasSilu>(A, B, bias, C, M, N, K);
}

// split-K 版(M·N 小 + K 大时使用;Ws 需 split×M×N 个 fp32)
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
