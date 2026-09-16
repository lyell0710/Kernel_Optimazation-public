// ============================================================================
// FA2 backward 简化版(CUDA-core,无 wmma)。
//
// 【为什么要有它】本仓 FA2 此前**只有 forward**(fa2_v0..v5),这是 EXP-K03 §7 明
// 列的边界。backward 是 FlashAttention 论文里 **recomputation** 的真正所在:
// forward 不物化 S×S 的 P,只存行统计量 LSE = m + log l(空间 O(S) 而非 O(S²));
// backward 需要 P 时用 Q·Kᵀ 现场重算。所以本实现**不读任何 S×S 张量**。
//
// 【四行公式(白板必推)】
//   Δ_i   = Σ_d O[i,d]·dO[i,d]                  每行的"输出已收敛度"
//   dS_ij = P_ij · (dP_ij − Δ_i),  dP = dO·Vᵀ   softmax 的雅可比:减去行内加权均值
//   dV = Pᵀ·dO     dQ = scale·(dS·K)      dK = scale·(dSᵀ·Q)
// 其中 P_ij = exp(s_ij − LSE_i) 直接用 LSE 得**已归一化**权重(省一次除),
// s_ij = scale·(Q_i·K_j)。
//
// 【scale 必须补乘 —— 这是本实现最容易错的一处】
//   s = scale·(q·kᵀ),而 dS 是对**已缩放**的分数求的导,所以
//       ∂s/∂q = scale·k  ⟹  dq/dk 要再乘一次 scale。
//   漏掉它梯度会整体放大 1/scale = √D = 11.31(D=128)倍。
//   指纹很好认:**dv 不经过 scale,所以 dv 会完全正确,只有 dq/dk 整体跑偏**。
//   (Triton 侧 EXP-T10 就是这个指纹抓到的。)
//
// 【四个 kernel,不是一个 —— 因为 Δ 必须预处理】
//   Δ_i 用得到完整的 O 和 dO,没法在分块循环里边算边用,所以:
//     ① LSE  : 在线 softmax 跑一遍,只出 LSE(不出 O)—— backward 的输入
//     ② Δ    : Σ_d O·dO,纯归约,最规整的一个
//     ③ dK/dV: 每个 warp 独占 1 个 key 行,K/V 驻寄存器,Q/dO 分块流过 smem
//     ④ dQ   : 镜像 —— 每个 warp 独占 1 个 query 行,Q/dO 驻寄存器,K/V 分块流过
//
// 【为什么 ③④ 的累加器驻寄存器、写回一次、零原子】
//   本仓要求 3 轮逐位可比。atomicAdd 在 fp32 上求和顺序不确定,同一输入两次跑
//   结果不逐位相同。③④ 各让一个方向"驻留 + 循环另一个方向",累加天然确定。
//
// 【GQA 的索引纪律 —— 最容易写错的地方】
//   Q/O/dO/dQ 按 **q head** 索引,基数 B·Hq;
//   K/V/dK/dV 按 **kv head** 索引,基数 B·Hkv。
//   hq 与 hkv 的换算是 hkv = hq / G(G = Hq/Hkv)。把 K/V 也按 q head 索引
//   会让 GQA 形状读错行 —— 而 G=1(MHA)时这个 bug **完全不显形**,所以必须
//   在 GQA 形状上测(本文件的 gate 覆盖 4:1 与 2:1)。
//
// 【性能定位:这是 v0 级】
//   每对 (i,j) 要 2 次 5 步蝶形归约(10 条 shuffle),而真正有用的算术只有
//   2E = 8 次乘加 —— 归约开销与算术同量级。这与 forward v0 的 27.8ms 同源
//   (EXP-K03 §6:瓶颈是"每 key 一次蝶形",不是 HBM)。要快必须换 mma/wmma,
//   让一条指令吃掉 16×8×16 —— 那是另一张技能票,本文件不做,如实标注。
//
// 契约:D=128(FA_D)固定;fp16 存储 / fp32 累加;GQA 要求 Hq % Hkv == 0;
//       causal 与非 causal 均可;S 任意(尾块由 mask/continue 兜底)。
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "fa_common.h"

// ── warp 内蝶形 allreduce(sum) ──────────────────────────────────────────────
// 用 allreduce 而非 reduce:归约完 **32 个 lane 都拿到**结果。因为每个 lane
// 都要用同一个标量(score / dP)去更新**各自**持有的那 E 份累加器 —— 若是
// 普通 reduce(只有 lane0 拿到),还得再广播一次。
__device__ __forceinline__ float bwd_allreduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// 把扁平化的 (b, hq) 换成 K/V 侧的 (b, hkv) 行基址 —— 见文件头「GQA 的索引纪律」
__device__ __forceinline__ size_t kv_row_base(int bh, int Hq, int Hkv, int S) {
    const int b = bh / Hq, hq = bh % Hq;
    return ((size_t)b * Hkv + hq / (Hq / Hkv)) * S;
}

// ============================================================================
// ① LSE kernel:O(S) 的行统计量,backward 的输入
//    在线 softmax 跑一遍,但**不做 P·V** —— 只需要 m 与 l。
//    结构同 forward v1:一个 warp 独占 1 行 query,K tile 进 smem 被 WARPS 个
//    warp 共享。
// ============================================================================
template <int BC, int WARPS>
__global__ void bwd_lse_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                               float* __restrict__ LSE, int S, int Hq, int Hkv,
                               float scale, bool causal) {
    constexpr int D = FA_D, E = D / 32;
    __shared__ float Ks[BC][D];

    const int lane  = threadIdx.x & 31;
    const int wid   = threadIdx.x >> 5;
    const int q_idx = blockIdx.x * WARPS + wid;
    // causal 整块跳过必须用 **block 一致** 的阈值:下面有 __syncthreads(),
    // 用 per-warp 的 q_idx 去跳会让不同 warp 在不同的 k0 处离开循环 → 死锁。
    const int block_last = blockIdx.x * WARPS + (WARPS - 1);
    const int bh = blockIdx.y;                       // b*Hq + hq
    const size_t qb = (size_t)bh * S;                // Q 侧行基址
    const size_t kb = kv_row_base(bh, Hq, Hkv, S);   // K 侧行基址

    // q 提前乘 scale:这样下面每个 s 都省一次乘法(与 forward 同一手法)
    float q[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        q[e] = (q_idx < S)
                   ? __half2float(Q[(qb + q_idx) * D + lane + e * 32]) * scale
                   : 0.0f;
    float m = -INFINITY, l = 0.0f;

    for (int k0 = 0; k0 < S; k0 += BC) {
        if (causal && k0 > block_last) break;
        for (int idx = threadIdx.x; idx < BC * D; idx += WARPS * 32) {
            const int r = idx / D, c = idx % D;
            const int kk = k0 + r;
            Ks[r][c] = (kk < S) ? __half2float(K[(kb + kk) * D + c]) : 0.0f;
        }
        __syncthreads();

        for (int j = 0; j < BC; ++j) {
            const int kv = k0 + j;
            if (kv >= S) break;
            if (causal && kv > q_idx) break;   // 行内跳过:此处无 sync,per-warp 安全
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) part += q[e] * Ks[j][lane + e * 32];
            const float s = bwd_allreduce_sum(part);
            // 在线 softmax 换基(推导见 forward 文件头;这里只需 m 与 l)
            const float m_new = fmaxf(m, s);
            l = l * __expf(m - m_new) + __expf(s - m_new);
            m = m_new;
        }
        __syncthreads();
    }

    if (q_idx < S) {
        // LSE = m + log(l)。P_ij = exp(s_ij − LSE_i) 就是**已归一化**的权重。
        // l > 0 的保证:q_idx < S 时循环至少处理了 kv=0(causal 下每行都看得见
        // 它自己),故 l >= exp(0) = 1。
        LSE[qb + q_idx] = m + __logf(l);
    }
}

// ============================================================================
// ② Δ kernel:Δ_i = Σ_d O[i,d]·dO[i,d]
//    最规整的一个 —— 只沿 head_dim 归约,行与行完全独立。
//    一个 warp 算一行(D=128 → 每 lane 4 个元素,一次蝶形即可)。
// ============================================================================
template <int WARPS>
__global__ void bwd_delta_kernel(const half* __restrict__ O, const half* __restrict__ dO,
                                 float* __restrict__ Delta, int S) {
    constexpr int D = FA_D, E = D / 32;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * WARPS + (threadIdx.x >> 5);
    const int bh   = blockIdx.x;
    if (row >= S) return;          // 本 kernel 无 __syncthreads,可以安全早退

    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const size_t off = ((size_t)bh * S + row) * D + lane + e * 32;
        acc += __half2float(O[off]) * __half2float(dO[off]);
    }
    acc = bwd_allreduce_sum(acc);
    if (lane == 0) Delta[(size_t)bh * S + row] = acc;
}

// ============================================================================
// ③ dK / dV kernel
//    grid = ( ceil(S/WARPS), B·Hkv );  每个 warp 独占 1 个 **key** 行 j。
//    k[j][:] 与 v[j][:] 全程驻寄存器;Q/dO 分块流过 smem(被 WARPS 个 warp 共享,
//    因为不同 warp 虽然 key 行不同,却要读**同一批** query 行 —— 这就是复用来源)。
// ============================================================================
template <int BM, int WARPS>
__global__ void bwd_dkdv_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                                const half* __restrict__ V, const half* __restrict__ dO,
                                const float* __restrict__ LSE, const float* __restrict__ Delta,
                                half* __restrict__ dK, half* __restrict__ dV,
                                int S, int Hq, int Hkv, float scale, bool causal) {
    constexpr int D = FA_D, E = D / 32;
    __shared__ float Qs[BM][D], dOs[BM][D];
    __shared__ float lse_s[BM], delta_s[BM];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int j    = blockIdx.x * WARPS + wid;        // 本 warp 负责的 key 行
    const int hkv  = blockIdx.y % Hkv;
    const int b    = blockIdx.y / Hkv;
    const bool jv  = (j < S);
    const int G    = Hq / Hkv;
    const size_t kvbase = ((size_t)b * Hkv + hkv) * S;

    // k[j][:]、v[j][:] 一次性载入寄存器,整个 kernel 不再碰全局
    float kreg[E], vreg[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const size_t off = (kvbase + (jv ? j : 0)) * D + lane + e * 32;
        kreg[e] = jv ? __half2float(K[off]) : 0.0f;
        vreg[e] = jv ? __half2float(V[off]) : 0.0f;
    }

    float dk[E], dv[E];
#pragma unroll
    for (int e = 0; e < E; ++e) { dk[e] = 0.0f; dv[e] = 0.0f; }

    // causal 的三角性在 backward 这一侧是**抬升 M 循环的下界**(forward 那边是
    // 收缩 N 循环的上界)—— 同一个三角性,两个方向各用一次,合计省掉一半算力。
    // 必须 block 一致(下面有 sync),故用本 block 最小 key 行号往下取整到 BM。
    int lo = 0;
    if (causal) lo = (blockIdx.x * WARPS / BM) * BM;

    // GQA:组内 G 个 q head 的贡献全部加进**同一套** dk/dv 累加器(串行循环,
    // 不是并行归约 —— 简化版的取舍,如实标注)
    for (int g = 0; g < G; ++g) {
        const int bh = b * Hq + hkv * G + g;
        for (int i0 = lo; i0 < S; i0 += BM) {
            for (int t = threadIdx.x; t < BM * D; t += WARPS * 32) {
                const int r = t / D, c = t % D;
                const int i = i0 + r;
                const size_t off = ((size_t)bh * S + (i < S ? i : 0)) * D + c;
                Qs[r][c]  = (i < S) ? __half2float(Q[off])  : 0.0f;
                dOs[r][c] = (i < S) ? __half2float(dO[off]) : 0.0f;
            }
            if (threadIdx.x < BM) {
                const int i = i0 + threadIdx.x;
                const size_t lso = (size_t)bh * S + (i < S ? i : 0);
                lse_s[threadIdx.x]   = (i < S) ? LSE[lso]   : 0.0f;
                delta_s[threadIdx.x] = (i < S) ? Delta[lso] : 0.0f;
            }
            __syncthreads();

            for (int r = 0; r < BM; ++r) {
                const int i = i0 + r;
                if (i >= S) break;
                // causal: query i 只看得到 key j <= i。j 固定、i 递增,所以这是
                // 一个**前缀跳过**(continue)而不是后缀跳过(break)。
                // 此处无 __syncthreads,各 warp 独立 diverging 是安全的。
                if (causal && j > i) continue;

                float ps = 0.0f, pd = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    ps += Qs[r][lane + e * 32] * kreg[e];
                    pd += dOs[r][lane + e * 32] * vreg[e];
                }
                const float s  = bwd_allreduce_sum(ps) * scale;   // ← s 用已缩放口径
                const float p  = __expf(s - lse_s[r]);            // 用 LSE 直接得归一化 P
                const float dp = bwd_allreduce_sum(pd);
                const float ds = p * (dp - delta_s[r]);           // softmax 雅可比

#pragma unroll
                for (int e = 0; e < E; ++e) {
                    dk[e] += ds * Qs[r][lane + e * 32];
                    dv[e] += p  * dOs[r][lane + e * 32];
                }
            }
            __syncthreads();
        }
    }

    if (jv) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const size_t off = (kvbase + j) * D + lane + e * 32;
            // dK 要乘 scale(∂s/∂k 的因子);dV 不经过 scale,不乘
            dK[off] = __float2half(dk[e] * scale);
            dV[off] = __float2half(dv[e]);
        }
    }
}

// ============================================================================
// ④ dQ kernel —— 与 ③ 完全镜像
//    grid = ( ceil(S/WARPS), B·Hq );  每个 warp 独占 1 个 **query** 行 i。
//    q[i][:] 与 dO[i][:] 驻寄存器;K/V tile 分块流过 smem。
// ============================================================================
template <int BC, int WARPS>
__global__ void bwd_dq_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                              const half* __restrict__ V, const half* __restrict__ dO,
                              const float* __restrict__ LSE, const float* __restrict__ Delta,
                              half* __restrict__ dQ, int S, int Hq, int Hkv,
                              float scale, bool causal) {
    constexpr int D = FA_D, E = D / 32;
    __shared__ float Ks[BC][D], Vs[BC][D];

    const int lane  = threadIdx.x & 31;
    const int wid   = threadIdx.x >> 5;
    const int i     = blockIdx.x * WARPS + wid;      // 本 warp 负责的 query 行
    const int bh    = blockIdx.y;                    // b*Hq + hq
    const bool iv   = (i < S);
    const size_t qb = (size_t)bh * S;
    const size_t kb = kv_row_base(bh, Hq, Hkv, S);

    float qreg[E], doreg[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const size_t off = (qb + (iv ? i : 0)) * D + lane + e * 32;
        qreg[e]  = iv ? __half2float(Q[off])  : 0.0f;
        doreg[e] = iv ? __half2float(dO[off]) : 0.0f;
    }
    const float lse_i   = iv ? LSE[qb + i]   : 0.0f;
    const float delta_i = iv ? Delta[qb + i] : 0.0f;

    float dq[E];
#pragma unroll
    for (int e = 0; e < E; ++e) dq[e] = 0.0f;

    // causal:本 block 最大的 query 行是 block_last,它只看得到 key <= block_last,
    // 故 key 循环的上界收到 block_last+1(**block 一致**,因为下面有 sync)。
    int hi = S;
    if (causal) {
        const int block_last = blockIdx.x * WARPS + (WARPS - 1);
        hi = (block_last + 1 < S) ? (block_last + 1) : S;
    }

    for (int k0 = 0; k0 < hi; k0 += BC) {
        for (int t = threadIdx.x; t < BC * D; t += WARPS * 32) {
            const int r = t / D, c = t % D;
            const int kk = k0 + r;
            const size_t off = (kb + (kk < S ? kk : 0)) * D + c;
            Ks[r][c] = (kk < S) ? __half2float(K[off]) : 0.0f;
            Vs[r][c] = (kk < S) ? __half2float(V[off]) : 0.0f;
        }
        __syncthreads();

        for (int j = 0; j < BC; ++j) {
            const int kv = k0 + j;
            if (kv >= S) break;
            if (causal && kv > i) break;   // kv 随 j 递增 ⟹ 后缀跳过,可 break

            float ps = 0.0f, pd = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                ps += qreg[e] * Ks[j][lane + e * 32];
                pd += doreg[e] * Vs[j][lane + e * 32];
            }
            const float s  = bwd_allreduce_sum(ps) * scale;
            const float p  = __expf(s - lse_i);
            const float dp = bwd_allreduce_sum(pd);
            const float ds = p * (dp - delta_i);

#pragma unroll
            for (int e = 0; e < E; ++e) dq[e] += ds * Ks[j][lane + e * 32];
        }
        __syncthreads();
    }

    if (iv) {
#pragma unroll
        for (int e = 0; e < E; ++e)
            // 同 dK:dQ 要乘 scale(∂s/∂q 的因子)
            dQ[(qb + i) * D + lane + e * 32] = __float2half(dq[e] * scale);
    }
}

// ============================================================================
// 宿主端封装
// ============================================================================
// LSE/Δ 由本函数内部申请与释放(fp32,各 B·Hq·S 个)。调用方只给 fp16 的
// Q/K/V/O/dO;dQ/dK/dV 必须**预先分配好**(不在这里 alloc,便于复用缓冲)。
void fa2_backward(const half* Q, const half* K, const half* V,
                  const half* O, const half* dO,
                  half* dQ, half* dK, half* dV,
                  int B, int Hq, int Hkv, int S, bool causal) {
    const float scale = 1.0f / sqrtf((float)FA_D);

    float* LSE = nullptr; float* Delta = nullptr;
    const size_t n = (size_t)B * Hq * S;
    cudaMalloc(&LSE, n * sizeof(float));
    cudaMalloc(&Delta, n * sizeof(float));

    constexpr int W = 4;      // 每 block 4 warp
    constexpr int T = W * 32;

    // ① LSE + ② Δ
    dim3 g1((S + W - 1) / W, B * Hq);
    bwd_lse_kernel<32, W><<<g1, T>>>(Q, K, LSE, S, Hq, Hkv, scale, causal);
    bwd_delta_kernel<W><<<dim3(B * Hq, (S + W - 1) / W), T>>>(O, dO, Delta, S);

    // ③ dK/dV:grid.y 是 B·Hkv —— 注意是 kv head,不是 q head(见文件头的索引纪律)
    dim3 g3((S + W - 1) / W, B * Hkv);
    bwd_dkdv_kernel<16, W><<<g3, T>>>(Q, K, V, dO, LSE, Delta, dK, dV,
                                      S, Hq, Hkv, scale, causal);

    // ④ dQ
    dim3 g4((S + W - 1) / W, B * Hq);
    bwd_dq_kernel<32, W><<<g4, T>>>(Q, K, V, dO, LSE, Delta, dQ,
                                    S, Hq, Hkv, scale, causal);

    cudaFree(LSE);
    cudaFree(Delta);
}
