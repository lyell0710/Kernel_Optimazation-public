#!/usr/bin/env python3
"""Capture real multi-layer MoE routing traces from an open-source MoE LLM
(default: deepseek-ai/DeepSeek-V2-Lite, E=64, top-6, K=2048, N=1408, bf16)
across 3 real workload domains (code, long technical summary, math reasoning),
then benchmark 4 full Fused MoE FFN backends directly on real shallow/mid/deep traces.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemm" / "grouped"))
sys.path.insert(0, str(ROOT.parent / "triton-kernels" / "src"))

from grouped_gemm.fused_moe_layer import BM, FusedMoEBlock


PROMPTS = {
    "code": (
        "You are a senior CUDA systems engineer. Write a detailed technical design and "
        "annotated C++/CUDA implementation for a persistent warp-specialized GEMM kernel "
        "with asynchronous shared-memory double buffering, bank-conflict-free ldmatrix "
        "swizzling, and split-K reduction. Explain register pressure, occupancy limits, "
        "and roofline transitions between small-batch decode and large-batch prefill:\n\n"
        "```cpp\n// Begin design specification and kernel walkthrough\n"
    ),
    "long_doc": (
        "Summarize the architectural trade-offs in modern sparse Mixture-of-Experts "
        "large language models, covering token routing load balancing, auxiliary-loss-free "
        "bias updates, Multi-Head Latent Attention (MLA) KV cache compression via low-rank "
        "key-value joint projection and matrix absorption, shared vs routed experts, "
        "and single-GPU L2 cache thrashing when total expert weight footprint exceeds "
        "the on-chip L2 capacity. Provide concrete analytical formulas and bottleneck "
        "breakdowns for both compute-bound prefill and memory-bound decode regimes.\n\n"
    ),
    "math": (
        "Prove step by step why the worst-case number of M-dimension tiles across E "
        "variable-length MoE experts with tile height BM and total routed tokens R "
        "satisfies Q <= ceil(R / BM) + E - 1, construct an explicit tight extremal "
        "assignment achieving equality, and then derive the arithmetic intensity of "
        "grouped GEMM as a function of active expert count, token skew entropy, and "
        "weight reuse across tiles. Show every algebraic inequality carefully.\n\n"
    ),
}


def build_target_len_ids(tokenizer, text: str, target_len: int, device: str) -> torch.Tensor:
    ids = tokenizer.encode(text, add_special_tokens=True)
    if len(ids) == 0:
        ids = [1]
    rep = (target_len + len(ids) - 1) // len(ids)
    ids = (ids * rep)[:target_len]
    return torch.tensor([ids], device=device, dtype=torch.long)


def compute_trace_metrics(counts: List[int], E: int, R: int) -> Dict[str, float]:
    active = sum(1 for c in counts if c > 0)
    empty_pct = 100.0 * (E - active) / E
    sorted_c = sorted(counts, reverse=True)
    top1_pct = 100.0 * sorted_c[0] / max(R, 1)
    top5_pct = 100.0 * sum(sorted_c[:5]) / max(R, 1)
    max_c = sorted_c[0]
    mean_c = R / max(E, 1)
    imbalance = max_c / max(mean_c, 1e-9)
    # Normalized Shannon entropy in [0, 1] (1 = perfectly uniform, 0 = 1 expert)
    probs = [c / R for c in counts if c > 0]
    ent = -sum(p * math.log(p) for p in probs) / math.log(max(E, 2)) if probs else 0.0
    Q = sum((c + BM - 1) // BM for c in counts)
    U = (R + BM - 1) // BM + E - 1
    tile_pad_waste_pct = 100.0 * (Q * BM - R) / max(Q * BM, 1)
    bmm_pad_waste_pct = 100.0 * (active * max_c - R) / max(active * max_c, 1)
    return {
        "total_rows": R,
        "active_experts": active,
        "empty_expert_pct": round(empty_pct, 2),
        "max_count": max_c,
        "imbalance_max_over_mean": round(imbalance, 3),
        "top1_share_pct": round(top1_pct, 2),
        "top5_share_pct": round(top5_pct, 2),
        "norm_entropy": round(ent, 4),
        "Q": Q,
        "U": U,
        "tile_pad_waste_pct": round(tile_pad_waste_pct, 2),
        "bmm_pad_waste_pct": round(bmm_pad_waste_pct, 2),
    }


def measure_block(block: FusedMoEBlock, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, rounds: int = 5):
    for _ in range(5):
        block(x, ids, w)
    torch.cuda.synchronize()
    # Adaptive repeat to cover >= 15 ms per round for low CV
    s0 = torch.cuda.Event(enable_timing=True)
    e0 = torch.cuda.Event(enable_timing=True)
    s0.record()
    block(x, ids, w)
    e0.record()
    e0.synchronize()
    est = max(s0.elapsed_time(e0), 0.02)
    repeat = max(10, min(200, int(15.0 / est)))

    times = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(repeat):
            block(x, ids, w)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) / repeat)
    med = statistics.median(times)
    cv = 100.0 * statistics.stdev(times) / statistics.mean(times) if len(times) > 1 else 0.0
    return med, cv, times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 2048])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[TRACE] Loading tokenizer & model from {args.model_path}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()

    # Dynamically locate native transformers 5.x MoE layers (3D gate_up_proj/down_proj)
    # or legacy ModuleList experts
    moe_layers = []
    for name, mod in model.named_modules():
        if hasattr(mod, "gate") and hasattr(mod, "experts") and (
            hasattr(mod.experts, "gate_up_proj") or isinstance(mod.experts, torch.nn.ModuleList)
        ):
            moe_layers.append((name, mod))
    assert moe_layers, "No MoE layers with .gate and .experts found!"
    ex0 = moe_layers[0][1].experts
    if hasattr(ex0, "gate_up_proj"):
        E = int(ex0.gate_up_proj.shape[0])
        N = int(ex0.gate_up_proj.shape[1] // 2)
        K = int(ex0.gate_up_proj.shape[2])
    else:
        E = len(ex0)
        N, K = ex0[0].gate_proj.weight.shape
    print(f"[TRACE] Detected {len(moe_layers)} MoE layers: E={E}, K={K}, N={N}", flush=True)

    captured: Dict[str, List[torch.Tensor]] = {}
    hooks = []

    def make_hook(lname: str):
        def _hook(_mod, _inp, output):
            # Native transformers DeepseekV2TopkRouter returns (router_logits, topk_weights, topk_indices)
            # Legacy remote-code MoEGate returns (topk_idx, topk_weight, aux_loss)
            if isinstance(output, tuple) and len(output) == 3:
                a, b, c = output
                if c is not None and c.dtype in (torch.int32, torch.int64):
                    topk_w, topk_idx = b.detach(), c.detach()
                else:
                    topk_idx, topk_w = a.detach(), b.detach()
            else:
                vals, topk_idx = output.detach().topk(6, dim=-1)
                topk_w = torch.softmax(vals, dim=-1)
            captured[lname] = (topk_idx.cpu(), topk_w.cpu())
        return _hook

    for lname, mod in moe_layers:
        hooks.append(mod.gate.register_forward_hook(make_hook(lname)))

    trace_summary = {
        "model_path": args.model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "num_moe_layers": len(moe_layers),
        "E": E, "K": K, "N": N,
        "domains": {},
    }
    saved_rep_traces = {}

    with torch.no_grad():
        for domain, prompt in PROMPTS.items():
            trace_summary["domains"][domain] = {}
            for seq_len in args.seq_lens:
                captured.clear()
                input_ids = build_target_len_ids(tok, prompt, seq_len, "cuda:0")
                _ = model(input_ids=input_ids, use_cache=False)
                torch.cuda.synchronize()

                layer_rows = []
                for idx, (lname, _mod) in enumerate(moe_layers):
                    topk_idx, topk_w = captured[lname]
                    topk = int(topk_idx.shape[-1])
                    flat = topk_idx.reshape(-1)
                    counts = torch.bincount(flat.to(torch.int64), minlength=E).tolist()
                    R = int(flat.numel())
                    m = compute_trace_metrics(counts, E, R)
                    m["layer_idx"] = idx
                    m["layer_name"] = lname
                    m["top_k"] = topk
                    layer_rows.append(m)
                    # Save representative shallow (0), mid (len//2), deep (len-1) full traces
                    if seq_len == max(args.seq_lens) and idx in (0, len(moe_layers) // 2, len(moe_layers) - 1):
                        tag = {0: "shallow", len(moe_layers) // 2: "mid", len(moe_layers) - 1: "deep"}[idx]
                        saved_rep_traces[f"{domain}_L{seq_len}_{tag}_layer{idx}"] = (
                            topk_idx.clone(), topk_w.clone(), m
                        )

                trace_summary["domains"][domain][f"L{seq_len}"] = layer_rows
                mean_top5 = statistics.mean(r["top5_share_pct"] for r in layer_rows)
                max_imb = max(r["imbalance_max_over_mean"] for r in layer_rows)
                mean_bmm_w = statistics.mean(r["bmm_pad_waste_pct"] for r in layer_rows)
                print(f"[TRACE] {domain:8s} L={seq_len:4d} | mean_top5={mean_top5:5.1f}% | max_imbalance={max_imb:5.2f}x | mean_bmm_waste={mean_bmm_w:5.1f}%", flush=True)

    for h in hooks:
        h.remove()

    # Grab one real layer's weights for real-trace Fused MoE FFN benchmarking before freeing model
    mid_ex = moe_layers[len(moe_layers) // 2][1].experts
    if hasattr(mid_ex, "gate_up_proj"):
        wg_c, wu_c = mid_ex.gate_up_proj.data.chunk(2, dim=1)
        w_gate = wg_c.contiguous().clone()
        w_up = wu_c.contiguous().clone()
        w_down = mid_ex.down_proj.data.contiguous().clone()
    else:
        w_gate = torch.stack([e.gate_proj.weight.data for e in mid_ex]).contiguous().clone()
        w_up = torch.stack([e.up_proj.weight.data for e in mid_ex]).contiguous().clone()
        w_down = torch.stack([e.down_proj.weight.data for e in mid_ex]).contiguous().clone()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    (args.out_dir / "real_routing_traces.json").write_text(
        json.dumps(trace_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Benchmark all 4 Fused MoE FFN backends directly on real captured routing traces!
    cuda_mod = None
    try:
        import moe_grouped_cuda
        cuda_mod = moe_grouped_cuda
    except Exception as exc:
        print(f"[WARN] moe_grouped_cuda unavailable: {exc}", flush=True)

    backends = ["hf_loop"]
    if hasattr(torch, "_grouped_mm"):
        backends.append("torch_grouped_mm")
    backends.append("triton_fused")
    if cuda_mod is not None:
        backends.append("cuda_v3_fused")

    rows_csv = []
    torch.manual_seed(123)
    for trace_name, (topk_idx_cpu, topk_w_cpu, meta) in saved_rep_traces.items():
        T = int(topk_idx_cpu.shape[0])
        topk = int(topk_idx_cpu.shape[1])
        x = torch.randn(T, K, device="cuda:0", dtype=torch.bfloat16) * 0.5
        ids = topk_idx_cpu.to("cuda:0", dtype=torch.long).contiguous()
        tw = topk_w_cpu.to("cuda:0", dtype=torch.bfloat16).contiguous()

        ref = FusedMoEBlock(w_gate, w_up, w_down, backend="hf_loop")(x, ids, tw).float()
        # Total effective FLOPs for full MoE FFN (Gate + Up + Down = 3 * 2 * R * K * N)
        R = T * topk
        flops = 6.0 * R * K * N

        for b in backends:
            blk = FusedMoEBlock(w_gate, w_up, w_down, backend=b, cuda_mod=cuda_mod)
            out = blk(x, ids, tw).float()
            rel_l2 = ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            med_ms, cv_pct, _ = measure_block(blk, x, ids, tw)
            tflops = flops / (med_ms * 1e9)
            rows_csv.append({
                "trace": trace_name,
                "tokens": T,
                "top_k": topk,
                "R": R,
                "active_experts": meta["active_experts"],
                "top5_share_pct": meta["top5_share_pct"],
                "imbalance": meta["imbalance_max_over_mean"],
                "bmm_pad_waste_pct": meta["bmm_pad_waste_pct"],
                "backend": b,
                "latency_ms": round(med_ms, 4),
                "cv_pct": round(cv_pct, 2),
                "eff_tflops": round(tflops, 2),
                "rel_l2_vs_hf": round(rel_l2, 6),
            })
            print(f"[FFN-REAL] {trace_name:32s} {b:18s} {med_ms:7.3f} ms (CV={cv_pct:4.1f}%) {tflops:6.1f}T rel_L2={rel_l2:.5f}", flush=True)

    csv_path = args.out_dir / "real_trace_layer_bench.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    print(f"[TRACE] Saved {csv_path} ({len(rows_csv)} rows)", flush=True)


if __name__ == "__main__":
    main()
