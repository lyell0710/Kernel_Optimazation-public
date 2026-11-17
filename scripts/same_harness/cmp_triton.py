#!/usr/bin/env python3
"""同 harness 复测:本仓 CUDA kernel vs 姊妹仓 triton-kernels 的 Triton 实现。

为「一切 vs Triton/sdpa 数字为跨 harness,推断级」这一限制提供解除条件。
要点是消除四处不对称——**同一进程、同一份数据、同一套 warmup/计时协议、同一次会话**。
此前 CUDA 侧走 C++ bench、Triton 侧走 Python bench,四项全不同,故只能算推断级。

**sdpa 臂的取证（2026-09-18 补）**：只写「vs sdpa」是不够的——SDPA 会在
flash / mem_efficient / cudnn / math 之间按形状派发，**不同 backend 是不同的对照物**。
本脚本每次运行都把派发目标钉下来（候选可用性 + profiler 实测 kernel 名）并随数字一起打印，
免得数字丢掉坐标系。判定依据见 classify_backend()。

用法:
  TRITON_KERNELS_SRC=$HOME/triton-kernels/src python3 cmp_triton.py
"""
import os, sys, time, statistics as st
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TSRC = os.environ.get("TRITON_KERNELS_SRC", os.path.expanduser("~/triton-kernels/src"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
ITERS  = int(os.environ.get("ITERS", "50"))
WARMUP = int(os.environ.get("WARMUP", "20"))
# 编译目标架构。默认保持原值 sm_89(4090 口径);换代硬件时用 CUDA_ARCH 覆盖,
# 因为 sm_89 的 cubin 无法在 sm_90 上加载(会退化成 "no kernel image")。
CUDA_ARCH = os.environ.get("CUDA_ARCH", "sm_89")

def build_ext():
    from torch.utils.cpp_extension import load
    return load(
        name="same_harness_ext",
        sources=[os.path.join(HERE, "binding.cu"),
                 os.path.join(ROOT, "gemm/src/gemm_v4.cu"),
                 os.path.join(ROOT, "gemm/src/gemm_cublas.cu"),
                 os.path.join(ROOT, "flash-attn/src/fa2_v4.cu")],
        extra_include_paths=[os.path.join(ROOT, "gemm/include"),
                             os.path.join(ROOT, "flash-attn/include")],
        extra_cuda_cflags=["-O3", f"-arch={CUDA_ARCH}", "--expt-relaxed-constexpr"],
        extra_ldflags=["-lcublas"],
        verbose=False)

def timeit(fn):
    """统一计时协议:CUDA event,warmup 后取 ITERS 次平均,重复 ROUNDS 轮。"""
    for _ in range(WARMUP): fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(ROUNDS):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize(); s.record()
        for _ in range(ITERS): fn()
        e.record(); torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / ITERS)
    return st.mean(out), (st.stdev(out) if len(out) > 1 else 0.0)


def classify_backend(kernel_names):
    """按 profiler 抓到的 kernel 名判定 SDPA 实际走的 backend。

    只认 kernel 名这一项证据:「can_use_* 为 True」只说明候选可用,不等于被选中;
    backend 之间数值本就近似,靠输出比对也分不出来。
    """
    j = " ".join(kernel_names).lower()
    if "flash_fwd" in j or "pytorch_flash" in j:
        return "官方 FA 实现（PyTorch 内置 pytorch_flash::flash_fwd_kernel）"
    if "cudnn" in j:
        return "cuDNN attention（cudnn 生成 kernel）"
    if "cutlass" in j or "fmha" in j or "mem_efficient" in j:
        return "memory-efficient（CUTLASS 系）"
    if "softmax" in j or "sgemm" in j or "bmm" in j or "elementwise" in j:
        return "MATH（非融合:bmm + softmax）"
    return "未能判定"


def sdpa_provenance(q, k, v, rounds=3):
    """取证:此形状下 SDPA 实际派发到哪个 backend。不改计时协议,只加诊断。"""
    from torch.nn.functional import scaled_dot_product_attention as _sdpa
    out = {}
    try:
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, True, True)
        for nm in ("can_use_flash_attention", "can_use_efficient_attention",
                   "can_use_cudnn_attention"):
            f = getattr(torch.backends.cuda, nm, None)
            if f is None:
                continue
            try:
                out[nm] = bool(f(params, True))
            except TypeError:
                out[nm] = bool(f(params))
    except Exception as ex:
        out["SDPAParams"] = f"不可用: {ex}"

    try:
        from torch.profiler import profile, ProfilerActivity
        def run():
            return _sdpa(q, k, v, is_causal=True, enable_gqa=True)
        for _ in range(2):
            run()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(rounds):
                run()
            torch.cuda.synchronize()

        def dev_t(e):
            for a in ("device_time_total", "cuda_time_total"):
                val = getattr(e, a, None)
                if val is not None:
                    return float(val)
            return 0.0

        rows = sorted(((e.key, dev_t(e)) for e in prof.key_averages()),
                      key=lambda r: -r[1])
        out["kernels"] = [kk for kk, t in rows if t > 0][:3]
    except Exception as ex:
        out["kernels"] = [f"profiler 不可用: {ex}"]
    return out


def print_sdpa_provenance(q, k, v):
    """打印 sdpa 臂的坐标系,并返回 backend 判定字符串。"""
    prov = sdpa_provenance(q, k, v)
    print("  取证 — sdpa 臂实际派发目标:")
    for nm in ("can_use_flash_attention", "can_use_efficient_attention",
               "can_use_cudnn_attention"):
        if nm in prov:
            print(f"    {nm:28s}: {prov[nm]}")
    if "SDPAParams" in prov:
        print(f"    SDPAParams                   : {prov['SDPAParams']}")
    for kk in prov.get("kernels", []):
        print(f"    kernel: {kk[:88]}")
    verdict = classify_backend(prov.get("kernels", []))
    print(f"    ==> 判定: {verdict}")
    return verdict

def main():
    dev = "cuda"
    ext = build_ext()
    sys.path.insert(0, TSRC)
    print(f"# 同 harness 对照 | rounds={ROUNDS} iters={ITERS} warmup={WARMUP}")
    print(f"# torch {torch.__version__} | {torch.cuda.get_device_name(0)}")

    # ---------------- GEMM 4096^3 ----------------
    try:
        import gemm_pipelined as TG
    except Exception as ex:
        TG = None; print(f"# Triton GEMM 不可用: {ex}")
    M = N = K = 4096
    g = torch.Generator(device=dev).manual_seed(1234)
    A = (torch.randn(M, K, generator=g, device=dev, dtype=torch.float16) * 0.05).contiguous()
    B = (torch.randn(K, N, generator=g, device=dev, dtype=torch.float16) * 0.05).contiguous()
    C = torch.empty(M, N, device=dev, dtype=torch.float16)
    ref = (A.float() @ B.float()).half()
    flops = 2.0 * M * N * K
    print(f"\n## GEMM {M}x{N}x{K} fp16  (同一份 A/B,seed=1234)")
    print(f"  {'臂':<22}{'ms':>10}{'±std':>9}{'TFLOPS':>10}{'max_rel_err':>13}")
    rows = []
    for name, fn in [("cuda_v4(本仓)", lambda: ext.gemm_v4(A, B, C)),
                     ("cuda_cublas(本仓)", lambda: ext.gemm_cublas(A, B, C))]:
        fn(); torch.cuda.synchronize()
        err = ((C.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        m, s = timeit(fn); rows.append((name, m, s, err))
    if TG is not None:
        def tfn():
            global _TO
            _TO = TG.gemm(A, B)
        tfn(); torch.cuda.synchronize()
        err = ((_TO.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        m, s = timeit(tfn); rows.append(("triton(姊妹仓)", m, s, err))
    for n_, m, s, e in rows:
        print(f"  {n_:<22}{m:>10.4f}{s:>9.4f}{flops/(m*1e-3)/1e12:>10.1f}{e:>13.2e}")
    if len(rows) >= 3:
        cu = [r for r in rows if r[0].startswith("cuda_v4")][0][1]
        tr = [r for r in rows if r[0].startswith("triton")][0][1]
        print(f"  ==> cuda_v4 / triton = {tr/cu*100:.1f}%  (>100% 表示 CUDA 更快)")

    # ---------------- FA2 协议形状 (B=1,Hq=32,Hkv=8,S=4096,D=128,causal) ----------------
    try:
        import fa2_fwd as TF
    except Exception as ex:
        TF = None; print(f"\n# Triton FA2 不可用: {ex}")
    Bq, Hq, Hkv, S, D = 1, 32, 8, 4096, 128
    g2 = torch.Generator(device=dev).manual_seed(4321)
    q = (torch.randn(Bq, Hq, S, D, generator=g2, device=dev, dtype=torch.float16) * 0.1).contiguous()
    k = (torch.randn(Bq, Hkv, S, D, generator=g2, device=dev, dtype=torch.float16) * 0.1).contiguous()
    v = (torch.randn(Bq, Hkv, S, D, generator=g2, device=dev, dtype=torch.float16) * 0.1).contiguous()
    o = torch.empty(Bq, Hq, S, D, device=dev, dtype=torch.float16)
    # FA2 FLOPs(causal 约一半):4*B*Hq*S^2*D/2
    fl = 4.0 * Bq * Hq * S * S * D / 2
    print(f"\n## FA2 B={Bq} Hq={Hq} Hkv={Hkv} S={S} D={D} causal fp16  (同一份 q/k/v,seed=4321)")
    # 取证先行:先把 sdpa 臂的参照物钉下来,再报数字
    sdpa_backend = print_sdpa_provenance(q, k, v)
    # 参考:torch sdpa(同时也是红线里点名的对照物之一)
    def sdpa():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    try:
        ref2 = sdpa().float(); sdpa_ok = True
    except Exception as ex:
        ref2 = None; sdpa_ok = False; print(f"  (sdpa 不可用: {ex})")
    print(f"  {'臂':<22}{'ms':>10}{'±std':>9}{'TFLOPS':>10}{'max_rel_err':>13}")
    rows2 = []
    def cufn(): ext.fa2_v4(q, k, v, o, Hkv, True)
    cufn(); torch.cuda.synchronize()
    e_cu = ((o.float()-ref2).abs().max()/ref2.abs().max()).item() if sdpa_ok else float('nan')
    m, sd = timeit(cufn); rows2.append(("cuda_v4(本仓)", m, sd, e_cu))
    if TF is not None:
        def tfa():
            global _TFO
            _TFO = TF.fa2_forward(q, k, v, causal=True)
        tfa(); torch.cuda.synchronize()
        e_tf = ((_TFO.float()-ref2).abs().max()/ref2.abs().max()).item() if sdpa_ok else float('nan')
        m, sd = timeit(tfa); rows2.append(("triton(姊妹仓)", m, sd, e_tf))
    if sdpa_ok:
        m, sd = timeit(lambda: sdpa()); rows2.append(("torch_sdpa", m, sd, 0.0))
    for n_, m, sd, e in rows2:
        print(f"  {n_:<22}{m:>10.4f}{sd:>9.4f}{fl/(m*1e-3)/1e12:>10.1f}{e:>13.2e}")
    d = {r[0].split('(')[0]: r[1] for r in rows2}
    if "cuda_v4" in d and "triton" in d:
        print(f"  ==> cuda_v4 / triton = {d['triton']/d['cuda_v4']*100:.1f}%")
    if "cuda_v4" in d and "torch_sdpa" in d:
        print(f"  ==> cuda_v4 / sdpa   = {d['torch_sdpa']/d['cuda_v4']*100:.1f}%"
              f"   [参照物: {sdpa_backend}]")

if __name__ == "__main__":
    main()
