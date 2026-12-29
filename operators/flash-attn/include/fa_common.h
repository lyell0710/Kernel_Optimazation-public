#pragma once
#include <cuda_fp16.h>
// ============================================================================
// FA2 forward 简化版版本梯公共接口。
// 问题:单 kernel 融合 QK^T → 在线 softmax → P·V,不物化 S×S 注意力矩阵
// (FlashAttention-2 前向)。
// 布局:Q/O [B,Hq,S,D]、K/V [B,Hkv,S,D],row-major;fp16 存储 / fp32 在线
// 累加;D = 128 固定(FA_D);GQA:要求 Hq % Hkv == 0,query head h 使用
// kv head h / (Hq/Hkv)。
// 契约:v0/v1 任意 S;v2/v3/v4 额外要求 S % 64 == 0(bench 形状均满足,
// 通用尾块由 v0/v1 兜底,EXP-K03（CUDA FA2 forward 简化版版本梯）§7)。指针为 device 指针,launch 异步。
// 正确性:全版本全 shape max_abs_err < 2e-2 vs fp32 两遍参考
// (实测 4.88e-04,EXP-K03 §5)。
// 性能锚(S=4096 协议点:B=1,Hq=32,Hkv=8,causal;4090,3 轮,EXP-K03):
//   v0 4.9 → v1 5.5 → v2 24.4 → v3 32.5 → v4 34.8 TFLOPS
//   = 自家 Triton 版(mma+寄存器驻留)的 28%(跨 harness,推断级)——
//   wmma 架构税的定量测量,机理见 fa2_v2.cu 文件头。
// ============================================================================
void fa2_v0(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
void fa2_v1(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
void fa2_v2(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
void fa2_v4(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
void fa2_v5(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
void fa2_v3(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal);
// ---------------------------------------------------------------------------
// EXP-K12:FA2 **backward** 简化版(CUDA-core,无 wmma)。
// 此前本仓 FA2 只有 forward(EXP-K03 §7 明列的边界);本版补齐 dQ/dK/dV。
// 设计:重算而非存储 —— forward 只存行统计量 LSE = m + log l(O(S) 而非 O(S²)),
// backward 需要 P 时用 Q·Kᵀ 现场重算,不读任何 S×S 张量。
// 结构:四个 kernel(LSE / Δ 预处理 / dK,dV / dQ);Δ 必须预处理是因为它用得到
// 完整的 O 与 dO。dK,dV 与 dQ 两个 kernel 互为镜像:各让一个方向驻寄存器、
// 循环另一个方向,累加器写回一次、零原子(FP32 原子加求和顺序不定,违反
// 本仓 3 轮逐位可比纪律)。
// 正确性:5/5 形状 PASS(含 GQA 4:1 与 2:1、causal 与非 causal、S 非整除),
// max_abs ≤ 9.9e-3,阈值 2e-2;参考 = CPU 双重精度物化反向(算法路径独立)。
// 性能(3 轮,B=1,Hq=32,Hkv=8,causal):S=512/1K/2K = 1.96/2.50/2.80 TFLOPS。
// **这是 v0 级**(每对 (i,j) 两次 5 步蝶形归约,归约开销与算术同量级);
// 同为 S=2048,forward 最直白的 v0 是 5.5 TFLOPS,best(v5) 是 31.8 ——
// 即 backward 的**每 FLOP 效率是 forward v0 的 51%**,原因就是它要做 2 次归约
// 而 forward 只要 1 次。要快必须换 mma/wmma(另一张技能票,本版不做)。
// 契约:D=128 固定;fp16 存储/fp32 累加;任意 S;Hq % Hkv == 0。
// ---------------------------------------------------------------------------
void fa2_backward(const half* Q, const half* K, const half* V,
                  const half* O, const half* dO,
                  half* dQ, half* dK, half* dV,
                  int B, int Hq, int Hkv, int S, bool causal);

// fp32 精算参考(非在线,两遍法,正确性 gate 专用,慢)
void attn_ref_fp32(const half* Q, const half* K, const half* V, half* O,
                   int B, int Hq, int Hkv, int S, bool causal);
constexpr int FA_D = 128;
