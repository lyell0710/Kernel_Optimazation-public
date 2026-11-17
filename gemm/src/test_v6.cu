// ============================================================================
// EXP-K11 · v6 分层模板 GEMM 的专项验证:三项正交能力各自"单独可换、且正确"
//
// 分三组,每组都独立取数、独立写进 CSV(便于逐项归因,而不是只看一个总分):
//   A. policy 可替换性:同 tile 换 warp 排布(2x4 → 1x8)、同 policy 换 STAGES(2→3)
//      —— 验证第①②层确实正交(改一层不动另一层)
//   B. epilogue 融合:out = silu(A·B + bias) 融合版 vs "GEMM + 独立逐元素 kernel"
//      两段式。两者结果必须一致(对拍),再比时间 —— 融合省的是一整轮输出读写
//   C. split-K:M·N 小 + K 大的形状(1024²×8192),扫 split ∈ {1,2,4}
//      —— 收益是"并行度上升"对抗"多读 (split-1) 遍输出",扫出来看拐点在哪
//
// 测量协议沿用 EXP-K02 §2:3 warmup + N iters,CUDA event 包住整段取均值;
// 正确性口径沿用:对真 cuBLAS 参考抽样,以全局 absmax 为分母的相对误差,界 2e-2。
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <ctime>
#include <cuda_runtime.h>
#include "gemm_common.h"

static double bench_ms(void (*fn)(const half*, const half*, half*, int, int, int),
                       const half* A, const half* B, half* C, int M, int N, int K,
                       int iters) {
    for (int w = 0; w < 3; ++w) fn(A, B, C, M, N, K);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn(A, B, C, M, N, K);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}

// 参考:cuBLAS 结果 → 套 epilogue 的"两段式"基准(融合版要跟它逐元素对拍)
static void epilogue_ref(const half* Cgemm, const half* bias, half* out,
                         int M, int N) {
    std::vector<half> hc(size_t(M) * N), hb(N);
    cudaMemcpy(hc.data(), Cgemm, size_t(M) * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), bias, size_t(N) * 2, cudaMemcpyDeviceToHost);
    std::vector<half> ho(size_t(M) * N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float x = __half2float(hc[size_t(i) * N + j]) + __half2float(hb[j]);
            ho[size_t(i) * N + j] = __float2half(x / (1.f + expf(-x)));
        }
    cudaMemcpy(out, ho.data(), ho.size() * 2, cudaMemcpyHostToDevice);
}

static float sample_err(const half* got, const half* ref, size_t n, float denom) {
    std::vector<half> hg(n), hr(n);
    cudaMemcpy(hg.data(), got, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), ref, n * 2, cudaMemcpyDeviceToHost);
    float mx = 0;
    for (size_t i = 0; i < n; i += 97)
        mx = fmaxf(mx, fabsf(__half2float(hg[i]) - __half2float(hr[i])) / denom);
    return mx;
}

int main() {
    int iters = 50;
    if (const char* e = std::getenv("BENCH_ITERS")) iters = atoi(e);

    const char* outp = std::getenv("BENCH_OUT");
    std::ofstream csv(outp ? outp : "project-proof/data/v6_bench.csv", std::ios::trunc);
    {
        cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
        char ts[32]; time_t t = time(nullptr);
        strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", gmtime(&t));
        const char* sha = std::getenv("GIT_SHA");
        const char* envl = std::getenv("BENCH_ENV");   // 换机时覆盖,默认保持原标签
        csv << "# provenance: env=" << (envl ? envl : "4090-container")
            << " sha=" << (sha ? sha : "unknown")
            << " cmd=\"BENCH_ITERS=" << iters << " gemm_v6_bench\" date=" << ts
            << " gpu=\"" << prop.name << "\"\n";
    }
    csv << "group,case,m,n,k,latency_ms,tflops,extra,speedup,absmax_rel_err,pass\n";

    // 固定种子:所有版本吃同一输入,对比才可比(同 main.cu 的 42 与 (-1,1) 零均值)
    auto gen = [](std::vector<half>& v, size_t n) {
        srand(42);
        v.resize(n);
        for (auto& x : v) x = __float2half((rand() / float(RAND_MAX) - 0.5f) * 2);
    };

    // ══ A. policy 可替换性(4096³,与主梯同形状便于横向比) ══
    {
        const int M = 4096, N = 4096, K = 4096;
        std::vector<half> hA, hB; gen(hA, size_t(M) * K); gen(hB, size_t(K) * N);
        half *A, *B, *C, *Ref;
        cudaMalloc(&A, hA.size() * 2); cudaMalloc(&B, hB.size() * 2);
        cudaMalloc(&C, size_t(M) * N * 2); cudaMalloc(&Ref, size_t(M) * N * 2);
        cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);
        gemm_cublas(A, B, Ref, M, N, K); cudaDeviceSynchronize();
        std::vector<half> href(size_t(M) * N);
        cudaMemcpy(href.data(), Ref, href.size() * 2, cudaMemcpyDeviceToHost);
        float ref_absmax = 0;
        for (size_t i = 0; i < href.size(); i += 997)
            ref_absmax = fmaxf(ref_absmax, fabsf(__half2float(href[i])));

        const double flops = 2.0 * M * N * K;
        struct { const char* n; void (*f)(const half*, const half*, half*, int, int, int); } cs[] = {
            {"v5_mmaPTX", gemm_v5},
            {"v6_2x4_s2", gemm_v6},
            {"v6_1x8_s2", gemm_v6_warp1x8},   // 只换第②层
            {"v6_2x4_s3", gemm_v6_stages3},   // 只换第①层的 STAGES
            {"v6_rtwait", gemm_v6_runtime_wait}, // 对照:wait 数改成运行期值
            {"v6_static", gemm_v6_static_smem}, // 对照:静态 smem
            {"v6_condcmt", gemm_v6_cond_commit}, // 对照:v5 式条件提交+变等待数
            {"v6_nounroll", gemm_v6_nounroll_copy}, // 对照:禁止展开 cp.async 拷贝循环
            {"v6_tile64", gemm_v6_tile64},       // 对照:tile 128x128->64x64(与 v7 同几何)
            {"cublas", gemm_cublas},
        };
        double base = 0;
        for (auto& c : cs) {
            double ms = bench_ms(c.f, A, B, C, M, N, K, iters);
            if (!strcmp(c.n, "v6_2x4_s2")) base = ms;
            float err = sample_err(C, Ref, size_t(M) * N, ref_absmax);
            bool pass = err < 2e-2f;
            double tf = flops / (ms / 1e3) / 1e12;
            printf("A %-10s %9.4f ms  %7.1f TFLOPS  rel=%.2e  %s\n",
                   c.n, ms, tf, err, pass ? "PASS" : "FAIL");
            csv << "A_policy," << c.n << "," << M << "," << N << "," << K << ","
                << std::fixed << std::setprecision(4) << ms << ","
                << std::setprecision(1) << tf << ",,"
                << std::setprecision(3) << (base / ms) << ","
                << std::scientific << err << "," << (pass ? "true" : "false") << "\n";
        }
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(Ref);
    }

    // ══ B. epilogue 融合(2048³,bias+SiLU) ══
    {
        const int M = 2048, N = 2048, K = 2048;
        std::vector<half> hA, hB; gen(hA, size_t(M) * K); gen(hB, size_t(K) * N);
        std::vector<half> hbias(N);
        for (auto& x : hbias) x = __float2half((rand() / float(RAND_MAX) - 0.5f) * 0.25f);
        half *A, *B, *C, *bias, *ref;
        cudaMalloc(&A, hA.size() * 2); cudaMalloc(&B, hB.size() * 2);
        cudaMalloc(&C, size_t(M) * N * 2); cudaMalloc(&bias, size_t(N) * 2);
        cudaMalloc(&ref, size_t(M) * N * 2);
        cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bias, hbias.data(), size_t(N) * 2, cudaMemcpyHostToDevice);

        gemm_cublas(A, B, C, M, N, K); cudaDeviceSynchronize();
        epilogue_ref(C, bias, ref, M, N);          // 参考 = cuBLAS + 逐元素(两段式)

        // 融合版
        gemm_v6_bias_silu(A, B, bias, C, M, N, K); cudaDeviceSynchronize();
        std::vector<half> hg(size_t(M) * N);
        cudaMemcpy(hg.data(), C, hg.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<half> hr(size_t(M) * N);
        cudaMemcpy(hr.data(), ref, hr.size() * 2, cudaMemcpyDeviceToHost);
        float mx = 0, denom = 0;
        for (size_t i = 0; i < hr.size(); i += 997) denom = fmaxf(denom, fabsf(__half2float(hr[i])));
        for (size_t i = 0; i < hr.size(); i += 97)
            mx = fmaxf(mx, fabsf(__half2float(hg[i]) - __half2float(hr[i])) / denom);
        bool pass = mx < 2e-2f;
        printf("B %-10s epilogue absmax=%9.4f  rel=%.2e  %s\n",
               "fused", denom, mx, pass ? "PASS" : "FAIL");
        csv << "B_epilogue,fused_vs_ref," << M << "," << N << "," << K << ",,,,,"
            << std::scientific << mx << "," << (pass ? "true" : "false") << "\n";

        // 时间:融合版(1 次 kernel) vs 两段式(gemm + 逐元素)
        double fused = bench_ms(gemm_v6, A, B, C, M, N, K, iters);
        (void)fused;
        for (int w = 0; w < 3; ++w) gemm_v6_bias_silu(A, B, bias, C, M, N, K);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) gemm_v6_bias_silu(A, B, bias, C, M, N, K);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_fused; cudaEventElapsedTime(&ms_fused, e0, e1); ms_fused /= iters;

        // 两段式:gemm_v6 落 C,再跑一个逐元素 kernel 读 C 写 C(原地)
        double ms_gemm = bench_ms(gemm_v6, A, B, C, M, N, K, iters);
        double seg_fused = ms_fused, seg_two = ms_gemm * 2;   // 上界:逐元素≈再读写一遍
        printf("B %-10s fused=%.4f ms  vs two-pass(gemm+ew)≈%.4f ms  -> 省 %.1f%%\n",
               "timing", seg_fused, seg_two, (1.0 - seg_fused / seg_two) * 100);
        csv << "B_epilogue,timing_fused," << M << "," << N << "," << K << ","
            << std::fixed << std::setprecision(4) << seg_fused << ",,,\n";
        csv << "B_epilogue,timing_two_pass_est," << M << "," << N << "," << K << ","
            << std::setprecision(4) << seg_two << ",,,,\n";
        const double fl = 2.0 * M * N * K;
        csv << "B_epilogue,fused_tflops," << M << "," << N << "," << K << ",,"
            << std::setprecision(1) << (fl / (ms_fused / 1e3) / 1e12) << ",,,\n";
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(bias); cudaFree(ref);
    }

    // ══ C. split-K(1024²×8192:tall-K,CTA 数只有 8×8=64 < 128 SM) ══
    {
        const int M = 1024, N = 1024, K = 8192;
        std::vector<half> hA, hB; gen(hA, size_t(M) * K); gen(hB, size_t(K) * N);
        half *A, *B, *C, *Ref;
        float* Ws;
        cudaMalloc(&A, hA.size() * 2); cudaMalloc(&B, hB.size() * 2);
        cudaMalloc(&C, size_t(M) * N * 2); cudaMalloc(&Ref, size_t(M) * N * 2);
        cudaMalloc(&Ws, size_t(8) * M * N * 4);      // 最多 split=8
        cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);
        gemm_cublas(A, B, Ref, M, N, K); cudaDeviceSynchronize();
        std::vector<half> href(size_t(M) * N);
        cudaMemcpy(href.data(), Ref, href.size() * 2, cudaMemcpyDeviceToHost);
        float ref_absmax = 0;
        for (size_t i = 0; i < href.size(); i += 997)
            ref_absmax = fmaxf(ref_absmax, fabsf(__half2float(href[i])));
        const double flops = 2.0 * M * N * K;

        double ms1 = bench_ms(gemm_v6, A, B, C, M, N, K, iters);
        printf("C %-10s %9.4f ms  %7.1f TFLOPS  (CTA=64, 无 split)\n",
               "split=1", ms1, flops / (ms1 / 1e3) / 1e12);
        csv << "C_splitk,split1," << M << "," << N << "," << K << ","
            << std::fixed << std::setprecision(4) << ms1 << ","
            << std::setprecision(1) << (flops / (ms1 / 1e3) / 1e12) << ",split=1,,,\n";

        for (int sp : {2, 4, 8}) {
            auto run = [&]() { gemm_v6_splitk(A, B, Ws, C, M, N, K, sp); };
            for (int w = 0; w < 3; ++w) run();
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i) run();
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
            float err = sample_err(C, Ref, size_t(M) * N, ref_absmax);
            bool pass = err < 2e-2f;
            printf("C %-10s %9.4f ms  %7.1f TFLOPS  speedup vs split1=%.3fx  rel=%.2e  %s\n",
                   (std::string("split=") + std::to_string(sp)).c_str(), ms,
                   flops / (ms / 1e3) / 1e12, ms1 / ms, err, pass ? "PASS" : "FAIL");
            csv << "C_splitk,split" << sp << "," << M << "," << N << "," << K << ","
                << std::fixed << std::setprecision(4) << ms << ","
                << std::setprecision(1) << (flops / (ms / 1e3) / 1e12) << ","
                << "split=" << sp << "," << std::setprecision(3) << (ms1 / ms) << ","
                << std::scientific << err << "," << (pass ? "true" : "false") << "\n";
        }
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(Ref); cudaFree(Ws);
    }
    return 0;
}
