#!/usr/bin/env python3
"""Single-load unified DeepSeek-V2-Lite (26 MoE layers) Real-Routing + Full E2E Drop-In
+ Real-Trace FFN + Qwen3-128E + A100 Cross-Card L2 benchmark runner.

Loads the 29 GB model ONCE from local NVMe (/tmp/ds_v2_lite) to avoid NFS mmap
random-read stalls, executes all 4 phases cleanly, and writes frozen JSON/CSV outputs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemm" / "grouped"))
sys.path.insert(0, str(ROOT.parent / "triton-kernels" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from grouped_gemm.fused_moe_layer import FusedMoEBlock
from trace_real_routing import PROMPTS, build_target_len_ids, compute_trace_metrics, measure_block
from bench_deepseek_e2e import install_dropin_moe, set_backend, run_greedy, bench_prefill_and_amdahl, bench_decode_step


def bench_fn(fn, rounds: int = 5):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record(); fn(); e0.record(); e0.synchronize()
    rep = max(10, min(200, int(15.0 / max(s0.elapsed_time(e0), 0.02))))
    ts = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(rep):
            fn()
        e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / rep)
    return statistics.median(ts), 100.0 * statistics.stdev(ts) / statistics.mean(ts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--decode-batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--greedy-tokens", type=int, default=48)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import moe_grouped_cuda
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    print(f"[UNIFIED] Loading model ONCE from {args.model_path} on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"[UNIFIED] Model loaded in {time.monotonic() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Locate MoE layers
    moe_layers = []
    for name, mod in model.named_modules():
        if hasattr(mod, "gate") and hasattr(mod, "experts") and hasattr(mod.experts, "gate_up_proj"):
            moe_layers.append((name, mod))
    assert moe_layers, "No native 3D MoE layers found!"
    ex0 = moe_layers[0][1].experts
    E = int(ex0.gate_up_proj.shape[0])
    N = int(ex0.gate_up_proj.shape[1] // 2)
    K = int(ex0.gate_up_proj.shape[2])
    print(f"[UNIFIED] Found {len(moe_layers)} MoE layers: E={E}, K={K}, N={N}", flush=True)

    # =========================================================================
    # PHASE 1: Capture real 26-layer routing traces across Code / Long Doc / Math
    # =========================================================================
    print("\n=== PHASE 1: REAL 26-LAYER ROUTING TRACE CAPTURE ===", flush=True)
    captured = {}
    hooks = []
    for lname, mod in moe_layers:
        def _mk(ln):
            def _hk(_m, _i, out):
                _, tw, tidx = out
                captured[ln] = (tidx.detach().cpu(), tw.detach().cpu())
            return _hk
        hooks.append(mod.gate.register_forward_hook(_mk(lname)))

    trace_summary = {
        "model_path": args.model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "num_moe_layers": len(moe_layers),
        "E": E, "K": K, "N": N,
        "domains": {},
    }
    saved_rep_traces = {}
    with torch.no_grad():
        for dom, txt in PROMPTS.items():
            trace_summary["domains"][dom] = {}
            for L in args.seq_lens:
                captured.clear()
                inp = build_target_len_ids(tok, txt, L, "cuda:0")
                _ = model(input_ids=inp, use_cache=False)
                torch.cuda.synchronize()
                lrows = []
                for idx, (lname, _) in enumerate(moe_layers):
                    tidx, tw = captured[lname]
                    topk = int(tidx.shape[-1])
                    flat = tidx.reshape(-1)
                    counts = torch.bincount(flat.to(torch.int64), minlength=E).tolist()
                    m = compute_trace_metrics(counts, E, int(flat.numel()))
                    m["layer_idx"] = idx
                    m["layer_name"] = lname
                    m["top_k"] = topk
                    lrows.append(m)
                    if L == max(args.seq_lens) and idx in (0, len(moe_layers) // 2, len(moe_layers) - 1):
                        tag = {0: "shallow", len(moe_layers) // 2: "mid", len(moe_layers) - 1: "deep"}[idx]
                        saved_rep_traces[f"{dom}_L{L}_{tag}_layer{idx}"] = (tidx.clone(), tw.clone(), m)
                trace_summary["domains"][dom][f"L{L}"] = lrows
                print(
                    f"  [TRACE] {dom:8s} L={L:4d} | mean_top5={statistics.mean(r['top5_share_pct'] for r in lrows):5.1f}% | "
                    f"max_imbalance={max(r['imbalance_max_over_mean'] for r in lrows):5.2f}x | "
                    f"mean_bmm_waste={statistics.mean(r['bmm_pad_waste_pct'] for r in lrows):5.1f}%",
                    flush=True,
                )
    for h in hooks:
        h.remove()
    (args.out_dir / "real_routing_traces.json").write_text(
        json.dumps(trace_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # PHASE 2: Drop-In Replace all 26 MoE Layers -> 4-Backend Full E2E Eval
    # =========================================================================
    print("\n=== PHASE 2: FULL 26-LAYER E2E DROP-IN REPLACEMENT (4 BACKENDS) ===", flush=True)
    replaced = install_dropin_moe(model, backend="hf_loop", cuda_mod=moe_grouped_cuda)
    vram_after = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"  [E2E] Replaced {len(replaced)} MoE layers in-place | VRAM={vram_after} GB", flush=True)

    # Keep reference to layer-mid packed weights for Phase 3
    mid_blk = replaced[len(replaced) // 2][2]
    w_g_mid = mid_blk.w_gate.clone()
    w_u_mid = mid_blk.w_up.clone()
    w_d_mid = mid_blk.w_down.clone()

    backends = ["hf_loop", "torch_grouped_mm", "triton_fused", "cuda_v3_fused"]
    greedy_inputs = {dom: build_target_len_ids(tok, txt, 128, "cuda:0") for dom, txt in PROMPTS.items()}
    prefill_inputs = {L: build_target_len_ids(tok, PROMPTS["code"], L, "cuda:0") for L in args.seq_lens}

    summary = {
        "model_path": args.model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gb_after_replace": vram_after,
        "num_moe_layers": len(replaced),
        "backends": {},
    }
    ref_greedy = {}
    csv_e2e = []

    for b in backends:
        print(f"\n  --- Backend: {b} ---", flush=True)
        set_backend(replaced, b)
        b_res = {"greedy": {}, "prefill": {}, "decode": {}}

        for dom, inp in greedy_inputs.items():
            ids_out, logits0 = run_greedy(model, inp, max_new_tokens=args.greedy_tokens)
            if b == "hf_loop":
                ref_greedy[dom] = (ids_out, logits0)
                match_cnt, first_div, max_diff, rel_diff = len(ids_out), -1, 0.0, 0.0
            else:
                r_ids, r_logits = ref_greedy[dom]
                match_cnt = sum(1 for a, c in zip(ids_out, r_ids) if a == c)
                first_div = next((i for i, (a, c) in enumerate(zip(ids_out, r_ids)) if a != c), -1)
                diff = (logits0 - r_logits).abs()
                max_diff = float(diff.max().item())
                rel_diff = float((diff.norm() / r_logits.norm().clamp_min(1e-12)).item())
            b_res["greedy"][dom] = {
                "total_tokens": len(ids_out),
                "exact_match_tokens": match_cnt,
                "exact_match_pct": round(100.0 * match_cnt / max(len(ids_out), 1), 2),
                "first_diverge_step": first_div,
                "step0_logits_max_abs_diff": round(max_diff, 5),
                "step0_logits_rel_l2": round(rel_diff, 6),
                "sample_text_preview": tok.decode(ids_out[:24], skip_special_tokens=True),
            }
            print(f"    [GREEDY {dom:8s}] match={match_cnt}/{len(ids_out)} (div={first_div}) max={max_diff:.5f} rel={rel_diff:.6f}", flush=True)

        for L, inp in prefill_inputs.items():
            pf = bench_prefill_and_amdahl(model, inp, rounds=5)
            b_res["prefill"][f"L{L}"] = pf
            csv_e2e.append({"backend": b, "phase": f"prefill_L{L}", "latency_ms": pf["ttft_ms"], "cv_pct": pf["cv_pct"], "moe_pct": pf["routed_moe_pct"]})
            print(f"    [PREFILL L={L:4d}] TTFT={pf['ttft_ms']:7.2f}ms (CV={pf['cv_pct']:4.1f}%) | MoE={pf['routed_moe_pct']:4.1f}% MLA={pf['mla_attn_pct']:4.1f}% Shared={pf['shared_experts_pct']:4.1f}%", flush=True)

        for bs in args.decode_batches:
            dc = bench_decode_step(model, batch_size=bs, context_len=256, steps=10, rounds=5)
            b_res["decode"][f"B{bs}"] = dc
            csv_e2e.append({"backend": b, "phase": f"decode_B{bs}", "latency_ms": dc["tpot_ms"], "cv_pct": dc["cv_pct"], "moe_pct": ""})
            print(f"    [DECODE  B={bs:4d}] TPOT={dc['tpot_ms']:7.2f}ms/tok (CV={dc['cv_pct']:4.1f}%) {dc['tok_per_s']:6.1f} tok/s kv={dc['kv_cache_used']}", flush=True)

        summary["backends"][b] = b_res

    (args.out_dir / "e2e_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out_dir / "e2e_bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "phase", "latency_ms", "cv_pct", "moe_pct"])
        w.writeheader(); w.writerows(csv_e2e)

    # Free full 29 GB model before microbenchmarks
    del model, replaced, mid_blk
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 3: Real-Trace Single-Layer Full Fused MoE FFN Benchmark (Real Weights!)
    # =========================================================================
    print("\n=== PHASE 3: REAL-TRACE FULL MOE FFN BENCHMARK (REAL LAYER-13 WEIGHTS) ===", flush=True)
    rows_ffn = []
    torch.manual_seed(123)
    for tname, (tidx_cpu, tw_cpu, meta) in saved_rep_traces.items():
        T = int(tidx_cpu.shape[0])
        topk = int(tidx_cpu.shape[1])
        R = T * topk
        x = torch.randn(T, K, device="cuda:0", dtype=torch.bfloat16) * 0.5
        ids = tidx_cpu.to("cuda:0", dtype=torch.long).contiguous()
        tw = tw_cpu.to("cuda:0", dtype=torch.float32).contiguous()
        ref = FusedMoEBlock(w_g_mid, w_u_mid, w_d_mid, backend="hf_loop")(x, ids, tw).float()
        flops = 6.0 * R * K * N
        for b in backends:
            blk = FusedMoEBlock(w_g_mid, w_u_mid, w_d_mid, backend=b, cuda_mod=moe_grouped_cuda)
            out = blk(x, ids, tw).float()
            rel_l2 = ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            med_ms, cv_pct, _ = measure_block(blk, x, ids, tw)
            tf = flops / (med_ms * 1e9)
            rows_ffn.append({
                "trace": tname, "tokens": T, "top_k": topk, "R": R,
                "active_experts": meta["active_experts"], "top5_share_pct": meta["top5_share_pct"],
                "imbalance": meta["imbalance_max_over_mean"], "bmm_pad_waste_pct": meta["bmm_pad_waste_pct"],
                "backend": b, "latency_ms": round(med_ms, 4), "cv_pct": round(cv_pct, 2),
                "eff_tflops": round(tf, 2), "rel_l2_vs_hf": round(rel_l2, 6),
            })
            print(f"  [FFN-REAL] {tname:32s} {b:18s} {med_ms:7.3f}ms (CV={cv_pct:4.1f}%) {tf:6.1f}T rel={rel_l2:.5f}", flush=True)
    with (args.out_dir / "real_trace_layer_bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_ffn[0].keys()))
        w.writeheader(); w.writerows(rows_ffn)
    del w_g_mid, w_u_mid, w_d_mid
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 4A: Qwen3-30B-A3B Geometry (E=128, top-8, K=2048, N=768, bf16)
    # =========================================================================
    print("\n=== PHASE 4A: QWEN3-30B-A3B GEOMETRY (E=128, top-8, K=2048, N=768, bf16) ===", flush=True)
    E3, topk3, K3, N3 = 128, 8, 2048, 768
    torch.manual_seed(123)
    wg3 = torch.randn(E3, N3, K3, device="cuda", dtype=torch.bfloat16) * 0.02
    wu3 = torch.randn(E3, N3, K3, device="cuda", dtype=torch.bfloat16) * 0.02
    wd3 = torch.randn(E3, K3, N3, device="cuda", dtype=torch.bfloat16) * 0.02
    q3_rows = []
    for T in (32, 512, 2048):
        for dist in ("balanced", "hotspot"):
            x = torch.randn(T, K3, device="cuda", dtype=torch.bfloat16)
            logits = torch.randn(T, E3, device="cuda") if dist == "balanced" else (torch.randn(T, E3, device="cuda") * 0.5)
            if dist == "hotspot":
                logits[:, :8] += 4.0
            vals, ids = logits.topk(topk3, dim=-1)
            tw = torch.softmax(vals, dim=-1).to(torch.float32)
            flops = 6.0 * (T * topk3) * K3 * N3
            ref = FusedMoEBlock(wg3, wu3, wd3, backend="hf_loop")(x, ids, tw).float()
            for b in backends:
                blk = FusedMoEBlock(wg3, wu3, wd3, backend=b, cuda_mod=moe_grouped_cuda)
                out = blk(x, ids, tw).float()
                rel = ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                ms, cv = bench_fn(lambda: blk(x, ids, tw))
                tf = flops / (ms * 1e9)
                q3_rows.append({"T": T, "dist": dist, "backend": b, "ms": round(ms, 4), "cv_pct": round(cv, 2), "tflops": round(tf, 2), "rel_l2": round(rel, 6)})
                print(f"  [Qwen3-128E] T={T:4d} {dist:8s} {b:18s} {ms:7.3f}ms (CV={cv:4.1f}%) {tf:6.1f}T rel={rel:.5f}", flush=True)
    with (args.out_dir / "qwen3_128e_ffn_a100.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(q3_rows[0].keys()))
        w.writeheader(); w.writerows(q3_rows)
    del wg3, wu3, wd3
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 4B: A100 (40MB L2) vs RTX 4090 (72MB L2) Exact L2-Thrashing Cross-Card Check
    # =========================================================================
    print("\n=== PHASE 4B: A100 (40MB L2) CROSS-CARD L2 THRASHING (E=60, K=2048, N=1408, fp16, T=4096) ===", flush=True)
    from grouped_gemm.workload_gen import generate_routes
    E2, topk2, K2, N2 = 60, 4, 2048, 1408
    w2 = torch.randn(E2, N2, K2, device="cuda", dtype=torch.float16)
    l2_rows = []
    for dist in ("balanced", "hotspot", "concentrated"):
        T = 4096
        R = T * topk2
        x2 = torch.randn(R, K2, device="cuda", dtype=torch.float16)
        ids = torch.tensor(generate_routes(T, dist, 123), device="cuda").reshape(-1)
        counts = torch.zeros(E2, device="cuda", dtype=torch.int32)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        tasks, num_tasks, offsets = moe_grouped_cuda.build_task_table(counts, R)
        exact_q = int(num_tasks.item())
        offs_inc = offsets[1:].contiguous()
        out = torch.empty((R, N2), device="cuda", dtype=torch.float16)
        flops = 2.0 * R * K2 * N2
        arms = {
            "cuda_v1_static": lambda: moe_grouped_cuda.grouped_gemm_static(x2, w2, tasks, num_tasks, out),
            "cuda_v1_tight": lambda: moe_grouped_cuda.grouped_gemm_tight(x2, w2, tasks, num_tasks, exact_q, out),
            "cuda_v1_persistent": lambda: moe_grouped_cuda.grouped_gemm_persistent(x2, w2, tasks, num_tasks, out, 2),
            "cuda_v2_static": lambda: moe_grouped_cuda.grouped_gemm_v2_static(x2, w2, tasks, num_tasks, out),
            "cuda_v2_persistent": lambda: moe_grouped_cuda.grouped_gemm_v2_persistent(x2, w2, tasks, num_tasks, out, 2),
            "torch_grouped_mm": lambda: torch._grouped_mm(x2, w2.transpose(1, 2), offs=offs_inc),
        }
        for name, fn in arms.items():
            ms, cv = bench_fn(fn)
            tf = flops / (ms * 1e9)
            l2_rows.append({"dist": dist, "impl": name, "ms": round(ms, 4), "cv_pct": round(cv, 2), "tflops": round(tf, 2)})
            print(f"  [A100-L2] T4096_{dist:12s} {name:20s} {ms:7.3f}ms (CV={cv:4.1f}%) {tf:6.1f}T", flush=True)
    with (args.out_dir / "a100_cross_card_l2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(l2_rows[0].keys()))
        w.writeheader(); w.writerows(l2_rows)

    print(f"\n[UNIFIED] ALL 4 PHASES DONE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
