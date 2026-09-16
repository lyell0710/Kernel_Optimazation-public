// ============================================================================
// FA2 backward 正确性 gate + benchmark。
//
// 【参考物的选择】backward 的参考 = **CPU 双重精度、老老实实物化 S×S** 的
// 注意力反向。这是算法路径完全独立的对照(不是另一个手写 kernel),
// 所以"对得上"不可能是"两边错得一样"。
//
// 【为什么必须有 GQA 形状】把 K/V 按 q head 而不是 kv head 索引,是 backward
// 最容易犯的错,而 **G=1(MHA)时它完全不显形**。所以 gate 里必须放 G=4 与 G=2。
//
// 【口径】输出量级 O(1),用 max_abs(绝对误差),阈值 2e-2 —— 与 forward gate
// 同口径。不用逐元素 max_rel:参考里混着近零元素,分母趋零时比值会爆
// (本仓 handwrite 讲稿 §8 的 max_rel=2.55e-3 就是这么来的,而它的 max_abs
// 只有 1.19e-7)。报精度前先问分母是什么。
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <fstream>
#include <string>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>
#include "fa_common.h"

// 见 fa2_bwd.cu(backward 主 kernel 的宿主封装)
void fa2_backward(const half* Q, const half* K, const half* V,
                  const half* O, const half* dO,
                  half* dQ, half* dK, half* dV,
                  int B, int Hq, int Hkv, int S, bool causal);

static const char* nvidia_driver_version() {
    static char buf[64] = "unknown";
    std::ifstream f("/proc/driver/nvidia/version");
    std::string tok;
    while (f >> tok) {
        if (tok.find('.') == std::string::npos) continue;
        bool ok = true;
        for (char c : tok)
            if (!(c >= '0' && c <= '9') && c != '.') { ok = false; break; }
        if (ok && tok.size() < sizeof(buf)) { snprintf(buf, sizeof buf, "%s", tok.c_str()); break; }
    }
    return buf;
}

// ── CPU 双重精度参考:物化 S×S 的注意力反向 ────────────────────────────────
// 按文件头那四行公式写,故意"最直白"—— 直白才独立。
static void ref_bwd_cpu(const std::vector<float>& Q, const std::vector<float>& K,
                        const std::vector<float>& V, const std::vector<float>& dO,
                        std::vector<float>& dQ, std::vector<float>& dK,
                        std::vector<float>& dV,
                        int B, int Hq, int Hkv, int S, bool causal) {
    constexpr int D = FA_D;
    const double scale = 1.0 / std::sqrt((double)D);
    const int G = Hq / Hkv;

    std::vector<double> O((size_t)B * Hq * S * D, 0.0);   // 由 Q,K,V 重算(与 backward 输入一致)
    std::fill(dQ.begin(), dQ.end(), 0.0f);
    std::fill(dK.begin(), dK.end(), 0.0f);
    std::fill(dV.begin(), dV.end(), 0.0f);

    for (int b = 0; b < B; ++b)
    for (int hq = 0; hq < Hq; ++hq) {
        const int hkv = hq / G;
        const size_t qb = ((size_t)b * Hq + hq) * S;
        const size_t kb = ((size_t)b * Hkv + hkv) * S;

        // ① 先把这一头的 O 重算出来(backward 拿到的是 forward 产出的 O;
        //    这里用同一批 Q/K/V 算,与 dO 一起构成 Δ 的来源)
        for (int i = 0; i < S; ++i) {
            const int jmax = causal ? (i + 1) : S;
            std::vector<double> p(jmax);
            double m = -INFINITY;
            std::vector<double> s(jmax);
            for (int j = 0; j < jmax; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double)Q[(qb + i) * D + d] * (double)K[(kb + j) * D + d];
                s[j] = dot * scale;
                m = std::fmax(m, s[j]);
            }
            double l = 0.0;
            for (int j = 0; j < jmax; ++j) { p[j] = std::exp(s[j] - m); l += p[j]; }
            for (int d = 0; d < D; ++d) {
                double a = 0.0;
                for (int j = 0; j < jmax; ++j) a += p[j] * (double)V[(kb + j) * D + d];
                O[(qb + i) * D + d] = a / l;
            }
        }

        // ② 反向。逐步照抄四行公式,不做任何手工化简 —— 方便与文件头的公式对读
        for (int i = 0; i < S; ++i) {
            const int jmax = causal ? (i + 1) : S;
            std::vector<double> p(jmax), dp(jmax);
            std::vector<double> s(jmax);
            double m = -INFINITY;
            for (int j = 0; j < jmax; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double)Q[(qb + i) * D + d] * (double)K[(kb + j) * D + d];
                s[j] = dot * scale;
                m = std::fmax(m, s[j]);
            }
            double l = 0.0;
            for (int j = 0; j < jmax; ++j) { p[j] = std::exp(s[j] - m); l += p[j]; }
            for (int j = 0; j < jmax; ++j) p[j] /= l;              // 归一化 P

            // Δ_i = Σ_d O[i,d]·dO[i,d]
            double delta = 0.0;
            for (int d = 0; d < D; ++d)
                delta += O[(qb + i) * D + d] * (double)dO[(qb + i) * D + d];

            // dP_ij = Σ_d dO[i,d]·V[j,d]
            for (int j = 0; j < jmax; ++j) {
                double a = 0.0;
                for (int d = 0; d < D; ++d)
                    a += (double)dO[(qb + i) * D + d] * (double)V[(kb + j) * D + d];
                dp[j] = a;
            }

            for (int j = 0; j < jmax; ++j) {
                const double ds = p[j] * (dp[j] - delta);          // softmax 雅可比
                // dV_jd += P_ij · dO_id   (不经过 scale)
                for (int d = 0; d < D; ++d)
                    dV[(kb + j) * D + d] += (float)(p[j] * (double)dO[(qb + i) * D + d]);
                // dQ_id += scale · ds_ij · K_jd ;  dK_jd += scale · ds_ij · Q_id
                for (int d = 0; d < D; ++d) {
                    dQ[(qb + i) * D + d] += (float)(scale * ds * (double)K[(kb + j) * D + d]);
                    dK[(kb + j) * D + d] += (float)(scale * ds * (double)Q[(qb + i) * D + d]);
                }
            }
        }
    }
}

static float max_err(const half* a, const half* b, size_t n) {
    std::vector<half> ha(n), hb(n);
    cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
    float e = 0;
    for (size_t i = 0; i < n; ++i)
        e = fmaxf(e, fabsf(__half2float(ha[i]) - __half2float(hb[i])));
    return e;
}

// device 侧缓冲。r* 是"CPU 参考值的 device 副本"(只为用 max_err 比对而存在,
// 不是 kernel 的输入) —— 名字里带 r 以示区别。
struct Bufs {
    half *Q, *K, *V, *O, *dO, *dQ, *dK, *dV;
    half *rQ, *rK, *rV;
};
static void free_bufs(Bufs& b) {
    cudaFree(b.Q); cudaFree(b.K); cudaFree(b.V); cudaFree(b.O); cudaFree(b.dO);
    cudaFree(b.dQ); cudaFree(b.dK); cudaFree(b.dV);
    cudaFree(b.rQ); cudaFree(b.rK); cudaFree(b.rV);
}

static void fill(std::vector<half>& h) {
    for (auto& x : h) x = __float2half((rand() / float(RAND_MAX) - 0.5f) * 2);
}

// 跑一个形状:CPU 参考 vs GPU,逐梯度比 max_abs
static bool run_case(int B, int Hq, int Hkv, int S, bool causal, int iters) {
    constexpr int D = FA_D;
    const size_t nq = (size_t)B * Hq * S * D, nk = (size_t)B * Hkv * S * D;

    std::vector<half> hQ(nq), hK(nk), hV(nk), hdO(nq);
    fill(hQ); fill(hK); fill(hV); fill(hdO);

    // 参考(CPU double)
    std::vector<float> fQ(nq), fK(nk), fV(nk), fdO(nq), fdQ(nq), fdK(nk), fdV(nk);
    for (size_t i = 0; i < nq; ++i) { fQ[i] = __half2float(hQ[i]); fdO[i] = __half2float(hdO[i]); }
    for (size_t i = 0; i < nk; ++i) { fK[i] = __half2float(hK[i]); fV[i] = __half2float(hV[i]); }
    ref_bwd_cpu(fQ, fK, fV, fdO, fdQ, fdK, fdV, B, Hq, Hkv, S, causal);

    std::vector<half> rQ(nq), rK(nk), rV(nk);
    for (size_t i = 0; i < nq; ++i) rQ[i] = __float2half(fdQ[i]);
    for (size_t i = 0; i < nk; ++i) { rK[i] = __float2half(fdK[i]); rV[i] = __float2half(fdV[i]); }

    // GPU:O 由 forward(v5)产出,再跑 backward —— 与真实用法一致
    Bufs b{};
    const size_t szO = nq * 2, szK = nk * 2;
    cudaMalloc(&b.Q, szO); cudaMalloc(&b.O, szO); cudaMalloc(&b.dO, szO);
    cudaMalloc(&b.dQ, szO); cudaMalloc(&b.rQ, szO);
    cudaMalloc(&b.K, szK); cudaMalloc(&b.V, szK);
    cudaMalloc(&b.dK, szK); cudaMalloc(&b.dV, szK);
    cudaMalloc(&b.rK, szK); cudaMalloc(&b.rV, szK);
    cudaMemcpy(b.Q, hQ.data(), nq * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.K, hK.data(), nk * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.V, hV.data(), nk * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.dO, hdO.data(), nq * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.rK, rK.data(), nk * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.rV, rV.data(), nk * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(b.rQ, rQ.data(), nq * 2, cudaMemcpyHostToDevice);

    // O 先用 forward v5 出(backward 需要真实的前向输出)
    fa2_v5(b.Q, b.K, b.V, b.O, B, Hq, Hkv, S, causal);
    cudaDeviceSynchronize();

    // 参考侧也用同一个 O?—— 不。参考的 O 由 CPU 独立重算(ref_bwd_cpu 内部),
    // 这样两边连"前向输出"都不是同一个来源,gate 才算独立。
    cudaMemset(b.dQ, 0, szO); cudaMemset(b.dK, 0, szK); cudaMemset(b.dV, 0, szK);
    fa2_backward(b.Q, b.K, b.V, b.O, b.dO, b.dQ, b.dK, b.dV, B, Hq, Hkv, S, causal);
    cudaError_t err = cudaDeviceSynchronize();

    float eQ = 1e9f, eK = 1e9f, eV = 1e9f;
    if (err == cudaSuccess) {   // launch 失败记天大误差:崩溃版本不得静默跳过
        eQ = max_err(b.dQ, b.rQ, nq);
        eK = max_err(b.dK, b.rK, nk);
        eV = max_err(b.dV, b.rV, nk);
    } else {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
    }
    const bool ok = (eQ < 2e-2f && eK < 2e-2f && eV < 2e-2f);
    printf("| %d | %d | %d | %-5d | %d | %8.2e | %8.2e | %8.2e | %s |\n",
           B, Hq, Hkv, S, causal, eQ, eK, eV, ok ? "PASS" : "FAIL");

    // ── bench(仅正确性通过时)────────────────────────────────────────────
    if (ok && iters > 0) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int w = 0; w < 5; ++w)
            fa2_backward(b.Q, b.K, b.V, b.O, b.dO, b.dQ, b.dK, b.dV, B, Hq, Hkv, S, causal);
        cudaEventRecord(e0);
        for (int it = 0; it < iters; ++it)
            fa2_backward(b.Q, b.K, b.V, b.O, b.dO, b.dQ, b.dK, b.dV, B, Hq, Hkv, S, causal);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
        // 【FLOPs 口径 · 必须写清】backward 有 5 个 2·S²·D 的矩阵乘:
        //   QKᵀ(S 重算) / dO·Vᵀ(dP) / Pᵀ·dO(dV) / dS·K(dQ) / dSᵀ·Q(dK)
        //   ⟹ 10·S²·D per head(≈ 2.5× forward 的 4·S²·D),causal ÷2。
        // 【易错】常见的 8·S²·D 是**不重算**的口径(存了 P,只需 4 个矩阵乘)。
        // 本实现重算 S,实际执行 5 个,所以必须用 10 —— 用 8 会把效率低估 20%。
        // (Triton 侧 EXP-T10 最初也写的 8,已在记录 §7 勘误;由于两边同乘同除,
        //  与 SDPA 的**比值**不受影响,只有绝对 TFLOPS 要改。)
        const double tf = 10.0 * B * Hq * (double)S * S * D / (causal ? 2.0 : 1.0) / 1e12;
        printf("    bench: %8.4f ms  %7.2f TFLOPS\n", ms, tf / (ms / 1e3));
    }

    free_bufs(b);
    return ok;
}

int main() {
    srand(42);   // 固定种子:轮间/形状间输入一致,数字才可比
    int iters = 20;
    if (const char* e = std::getenv("BENCH_ITERS")) iters = atoi(e);

    const char* outp = std::getenv("BENCH_OUT");
    std::ofstream csvf(outp ? outp : "project-proof/data/fa2_bwd_bench.csv", std::ios::trunc);
    {   // 首行 provenance(CORE 铁律 4)
        cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
        int drv = 0; cudaDriverGetVersion(&drv);
        char ts[32]; time_t t = time(nullptr);
        strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", gmtime(&t));
        const char* sha = std::getenv("GIT_SHA");
        csvf << "# provenance: env=4090-container sha=" << (sha ? sha : "unknown")
            << " cmd=\"BENCH_ITERS=" << iters << " fa2_bwd_bench\" date=" << ts
            << " gpu=\"" << prop.name << "\" driver=" << nvidia_driver_version()
            << " cuda=" << drv / 1000 << "." << drv % 1000 / 10 << "\n";
    }
    csvf << "kernel,B,Hq,Hkv,S,causal,latency_ms,tflops,max_abs_dq,max_abs_dk,max_abs_dv,"
           "correctness_pass\n";

    printf("| B | Hq | Hkv | S     | causal | max_abs_dq | max_abs_dk | max_abs_dv | pass |\n");
    bool all = true;
    // 形状族:GQA 必须覆盖(把 K/V 按 q head 索引的错在 G=1 时完全不显形)、
    //         causal 与非 causal、S 非 WARPS/BC 倍数
    all &= run_case(1, 8, 8, 128, true,  iters);   // MHA + causal
    all &= run_case(1, 8, 8, 128, false, iters);   // MHA + 非 causal
    all &= run_case(1, 8, 2, 128, true,  iters);   // GQA 4:1 ★
    all &= run_case(1, 8, 4, 200, true,  iters);   // GQA 2:1 + S 非整除
    all &= run_case(1, 8, 2, 130, true,  iters);   // GQA 4:1 + 非整除 + 尾部 warp
    printf("CORRECTNESS %s\n\n", all ? "PASS" : "FAIL");

    // ── bench(协议形状,与 forward 的 EXP-K03 对齐:B=1,Hq=32,Hkv=8,causal)
    // 这个实现是 v0 级(每 (i,j) 两次蝶形归约),S=4096 会明显慢 —— 如实报告。
    if (all) {
        printf("bench(协议形状 B=1 Hq=32 Hkv=8 causal;v0 级实现,慢是预期内)\n");
        for (int S : {512, 1024, 2048}) {
            const size_t nq = (size_t)32 * S * FA_D, nk = (size_t)8 * S * FA_D;
            std::vector<half> hQ(nq), hK(nk), hV(nk), hdO(nq);
            fill(hQ); fill(hK); fill(hV); fill(hdO);
            Bufs b{};
            const size_t szO = nq * 2, szK = nk * 2;
            cudaMalloc(&b.Q, szO); cudaMalloc(&b.O, szO); cudaMalloc(&b.dO, szO);
            cudaMalloc(&b.dQ, szO); cudaMalloc(&b.K, szK); cudaMalloc(&b.V, szK);
            cudaMalloc(&b.dK, szK); cudaMalloc(&b.dV, szK);
            cudaMemcpy(b.Q, hQ.data(), nq * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(b.K, hK.data(), nk * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(b.V, hV.data(), nk * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(b.dO, hdO.data(), nq * 2, cudaMemcpyHostToDevice);
            fa2_v5(b.Q, b.K, b.V, b.O, 1, 32, 8, S, true);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int w = 0; w < 5; ++w)
                fa2_backward(b.Q, b.K, b.V, b.O, b.dO, b.dQ, b.dK, b.dV, 1, 32, 8, S, true);
            cudaEventRecord(e0);
            for (int it = 0; it < iters; ++it)
                fa2_backward(b.Q, b.K, b.V, b.O, b.dO, b.dQ, b.dK, b.dV, 1, 32, 8, S, true);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
            const double tf = 10.0 * 32 * (double)S * S * FA_D / 2 / 1e12;   // 口径同 run_case
            printf("  S=%-5d %8.4f ms %7.2f TFLOPS\n", S, ms, tf / (ms / 1e3));
            csvf << "fa2_bwd_bench,1,32,8," << S << ",1,"
                << std::fixed << std::setprecision(4) << ms << ","
                << std::setprecision(2) << tf / (ms / 1e3) << ",,,,\n";
            free_bufs(b);
        }
    }
    return all ? 0 : 1;
}
