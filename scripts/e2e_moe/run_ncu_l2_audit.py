#!/usr/bin/env python3
"""Minimal single-launch NCU / nsys profiling harness for MoE Grouped GEMM.

Uses cudaProfilerStart/Stop (--profile-from-start off) + NVTX ranges so `ncu`
profiles ONLY the target kernel launch (never warmup or routing setup),
completing full L2 Hit Rate + DRAM Read/Write + Warp Stall collection in <60s.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemm" / "grouped"))
sys.path.insert(0, str(ROOT.parent / "triton-kernels" / "src"))

from grouped_gemm.fused_moe_layer import (
    build_task_table_gpu,
    permute_tokens_gpu,
    triton_grouped_gate_up_swiglu,
)
from grouped_gemm.triton_grouped_gemm import triton_grouped_gemm_tuned
from grouped_gemm.workload_gen import generate_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=[
            "v1_static", "v1_tight", "v1_persistent",
            "v2_static", "v2_persistent",
            "torch_grouped_mm", "triton_tuned",
            "v3_unfused", "v3_fused_swiglu", "triton_fused_swiglu",
        ],
        required=True,
    )
    parser.add_argument("--dist", choices=["balanced", "hotspot"], default="balanced")
    parser.add_argument("--tokens", type=int, default=4096)
    args = parser.parse_args()

    import moe_grouped_cuda

    if args.case in ("v3_unfused", "v3_fused_swiglu", "triton_fused_swiglu"):
        # DeepSeek-V2-Lite geometry (E=64, top-6, K=2048, N=1408, bf16)
        E, topk, K, N = 64, 6, 2048, 1408
        T = args.tokens
        R = T * topk
        torch.manual_seed(123)
        x = torch.randn(T, K, device="cuda:0", dtype=torch.bfloat16)
        w_g = (torch.randn(E, N, K, device="cuda:0", dtype=torch.bfloat16) * 0.02).contiguous()
        w_u = (torch.randn(E, N, K, device="cuda:0", dtype=torch.bfloat16) * 0.02).contiguous()
        probs = torch.full((E,), 1.0 / E, device="cuda:0") if args.dist == "balanced" else torch.cat([
            torch.full((4,), 0.125, device="cuda:0"), torch.full((E - 4,), 0.5 / (E - 4), device="cuda:0")
        ])
        ids = torch.multinomial(probs.expand(T, -1), topk, replacement=False)
        x_packed, counts, _ = permute_tokens_gpu(x, ids, E)
        tasks, num_tasks, _ = build_task_table_gpu(counts, R, moe_grouped_cuda)
        out = torch.empty((R, N), device="cuda:0", dtype=torch.bfloat16)
        out_u = torch.empty((R, N), device="cuda:0", dtype=torch.bfloat16)

        def run():
            if args.case == "v3_unfused":
                moe_grouped_cuda.grouped_gemm_v3_auto(x_packed, w_g, tasks, num_tasks, out, 2)
                moe_grouped_cuda.grouped_gemm_v3_auto(x_packed, w_u, tasks, num_tasks, out_u, 2)
                _ = F.silu(out) * out_u
            elif args.case == "v3_fused_swiglu":
                moe_grouped_cuda.grouped_gemm_v3_gate_up_swiglu(x_packed, w_g, w_u, tasks, num_tasks, out, 3)
            else:
                triton_grouped_gate_up_swiglu(x_packed, w_g, w_u, tasks, num_tasks, out)
    else:
        # Phase 1 L2 attribution geometry (E=60, top-4, K=2048, N=1408, fp16)
        torch.manual_seed(123)
        counts = torch.tensor(
            generate_counts(args.tokens, args.dist, 123), device="cuda:0", dtype=torch.int32
        ).contiguous()
        R = int(counts.sum().item())
        x_packed = torch.randn((R, 2048), device="cuda:0", dtype=torch.float16).contiguous()
        w = (torch.randn((60, 1408, 2048), device="cuda:0", dtype=torch.float16) * 0.02).contiguous()
        tasks, num_tasks, _ = moe_grouped_cuda.build_task_table(counts, R)
        exact_q = int(num_tasks.item())
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        out = torch.empty((R, 1408), device="cuda:0", dtype=torch.float16)

        if args.case == "triton_tuned":
            triton_grouped_gemm_tuned(x_packed, w, tasks, num_tasks, out, seed=42, strategy="persistent")
            torch.cuda.synchronize()

        def run():
            if args.case == "v1_static":
                moe_grouped_cuda.grouped_gemm_static(x_packed, w, tasks, num_tasks, out)
            elif args.case == "v1_tight":
                moe_grouped_cuda.grouped_gemm_tight(x_packed, w, tasks, num_tasks, exact_q, out)
            elif args.case == "v1_persistent":
                moe_grouped_cuda.grouped_gemm_persistent(x_packed, w, tasks, num_tasks, out, 2)
            elif args.case == "v2_static":
                moe_grouped_cuda.grouped_gemm_v2_static(x_packed, w, tasks, num_tasks, out)
            elif args.case == "v2_persistent":
                moe_grouped_cuda.grouped_gemm_v2_persistent(x_packed, w, tasks, num_tasks, out, 2)
            elif args.case == "torch_grouped_mm":
                _ = torch._grouped_mm(x_packed, w.transpose(1, 2), offs=offs)
            elif args.case == "triton_tuned":
                triton_grouped_gemm_tuned(x_packed, w, tasks, num_tasks, out, seed=123, strategy="persistent")

    # Warmup outside profiler
    for _ in range(3):
        run()
    torch.cuda.synchronize()

    # Flush L2 before single profiled launch so cold/steady cache behavior is fair
    l2_flush = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device="cuda:0")
    l2_flush.zero_()
    torch.cuda.synchronize()
    del l2_flush

    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push(args.case)
    run()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
