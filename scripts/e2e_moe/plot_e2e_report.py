#!/usr/bin/env python3
"""Generate publication-grade plots and honest Markdown report from real-model
routing traces and full 26-layer DeepSeek-V2-Lite E2E Drop-In results.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, required=True)
    args = parser.parse_args()
    in_dir = args.in_dir

    traces = json.loads((in_dir / "real_routing_traces.json").read_text(encoding="utf-8"))
    ffn_rows = list(csv.DictReader((in_dir / "real_trace_layer_bench.csv").open(encoding="utf-8")))
    e2e = json.loads((in_dir / "e2e_summary.json").read_text(encoding="utf-8"))

    # 1. Plot real 26-layer routing profile across 3 domains
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    domains = list(traces["domains"].keys())
    max_L = sorted(traces["domains"][domains[0]].keys(), key=lambda s: int(s[1:]))[-1]
    for dom in domains:
        layers = traces["domains"][dom][max_L]
        xs = [r["layer_idx"] for r in layers]
        axes[0].plot(xs, [r["top5_share_pct"] for r in layers], marker="o", ms=3.5, label=dom)
        axes[1].plot(xs, [r["imbalance_max_over_mean"] for r in layers], marker="s", ms=3.5, label=dom)
    axes[0].set_title(f"Top-5 Hot Expert Token Share ({max_L})")
    axes[0].set_xlabel("MoE Layer Index")
    axes[0].set_ylabel("Top-5 Expert Share (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title(f"Expert Load Imbalance Max/Mean ({max_L})")
    axes[1].set_xlabel("MoE Layer Index")
    axes[1].set_ylabel("Max / Mean Count (x)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle(f"Real MoE Routing Profile - {Path(traces['model_path']).name} ({traces['gpu_name']})")
    fig.tight_layout()
    fig.savefig(in_dir / "01_real_routing_profile.png")
    plt.close(fig)

    # 2. Plot real-trace single-layer Fused MoE FFN 4-backend benchmark
    by_trace = defaultdict(dict)
    backends = []
    for r in ffn_rows:
        by_trace[r["trace"]][r["backend"]] = float(r["latency_ms"])
        if r["backend"] not in backends:
            backends.append(r["backend"])
    t_names = list(by_trace.keys())
    x = np.arange(len(t_names))
    w = 0.8 / max(len(backends), 1)
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=160)
    for i, b in enumerate(backends):
        vals = [by_trace[t].get(b, 0.0) for t in t_names]
        ax.bar(x + (i - (len(backends) - 1) / 2) * w, vals, width=w, label=b)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_L2048_", "\n") for t in t_names], fontsize=8)
    ax.set_ylabel("Full MoE FFN Latency (ms, lower is better)")
    ax.set_title(f"Full Fused MoE FFN on Real Captured Traces ({traces['gpu_name']})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(in_dir / "02_real_trace_ffn_bench.png")
    plt.close(fig)

    # 3. Plot E2E Prefill TTFT + Decode TPOT + Amdahl breakdown
    b_list = list(e2e["backends"].keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)
    pf_keys = list(e2e["backends"][b_list[0]]["prefill"].keys())
    x1 = np.arange(len(pf_keys))
    bw = 0.75 / len(b_list)
    for i, b in enumerate(b_list):
        axes[0].bar(x1 + (i - (len(b_list) - 1) / 2) * bw,
                    [e2e["backends"][b]["prefill"][k]["ttft_ms"] for k in pf_keys], width=bw, label=b)
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(pf_keys)
    axes[0].set_ylabel("TTFT (ms)")
    axes[0].set_title("E2E Prefill TTFT (26 MoE Layers)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    dc_keys = list(e2e["backends"][b_list[0]]["decode"].keys())
    x2 = np.arange(len(dc_keys))
    for i, b in enumerate(b_list):
        axes[1].bar(x2 + (i - (len(b_list) - 1) / 2) * bw,
                    [e2e["backends"][b]["decode"][k]["tpot_ms"] for k in dc_keys], width=bw, label=b)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(dc_keys)
    axes[1].set_ylabel("TPOT (ms/step)")
    axes[1].set_title("E2E Decode TPOT (26 MoE Layers)")
    axes[1].grid(axis="y", alpha=0.3)

    # Stacked Amdahl breakdown for largest prefill length
    last_pf = pf_keys[-1]
    routed = [e2e["backends"][b]["prefill"][last_pf]["routed_moe_ms"] for b in b_list]
    mla = [e2e["backends"][b]["prefill"][last_pf]["mla_attn_ms"] for b in b_list]
    shared = [e2e["backends"][b]["prefill"][last_pf]["shared_experts_ms"] for b in b_list]
    other = [e2e["backends"][b]["prefill"][last_pf]["other_ms"] for b in b_list]
    xb = np.arange(len(b_list))
    axes[2].bar(xb, routed, label="Routed MoE FFN")
    axes[2].bar(xb, mla, bottom=routed, label="MLA Attention")
    b2 = np.array(routed) + np.array(mla)
    axes[2].bar(xb, shared, bottom=b2, label="Shared Experts")
    axes[2].bar(xb, other, bottom=b2 + np.array(shared), label="Norm/LMHead/Other")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(b_list, rotation=15, fontsize=8)
    axes[2].set_ylabel("Hooked Forward Time (ms)")
    axes[2].set_title(f"Amdahl Component Breakdown ({last_pf})")
    axes[2].legend(fontsize=7)
    axes[2].grid(axis="y", alpha=0.3)
    fig.suptitle(f"End-to-End Drop-In Evaluation - {Path(e2e['model_path']).name} ({e2e['gpu_name']})")
    fig.tight_layout()
    fig.savefig(in_dir / "03_e2e_ttft_tpot_amdahl.png")
    plt.close(fig)

    # 4. Write clean Markdown summary report
    md = [
        f"# Real-Model Fused MoE End-to-End Report ({Path(e2e['model_path']).name})",
        "",
        f"- **GPU**: `{e2e['gpu_name']}` | **MoE Layers Replaced**: `{e2e['num_moe_layers']}` | **VRAM after pack**: `{e2e['vram_gb_after_replace']} GB`",
        f"- **Geometry**: `E={traces['E']}, K={traces['K']}, N={traces['N']}` (`bf16` native)",
        "",
        "## 1. Greedy Decode Equivalence & Logits Audit",
        "| Backend | Domain | Exact Token Match | First Diverge | Step-0 Logits Max Abs | Step-0 Rel L2 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for b, bd in e2e["backends"].items():
        for dom, gd in bd["greedy"].items():
            md.append(f"| {b} | {dom} | {gd['exact_match_tokens']}/{gd['total_tokens']} ({gd['exact_match_pct']}%) | {gd['first_diverge_step']} | {gd['step0_logits_max_abs_diff']} | {gd['step0_logits_rel_l2']} |")

    md += [
        "",
        "## 2. End-to-End Prefill TTFT & Amdahl Breakdown",
        "| Backend | SeqLen | TTFT (ms) | CV (%) | Speedup vs hf_loop | Routed MoE % | MLA % | Shared % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    hf_pf = e2e["backends"]["hf_loop"]["prefill"]
    for b, bd in e2e["backends"].items():
        for k, pf in bd["prefill"].items():
            sp = hf_pf[k]["ttft_ms"] / max(pf["ttft_ms"], 1e-6)
            md.append(f"| {b} | {k} | {pf['ttft_ms']} | {pf['cv_pct']} | {sp:.2f}x | {pf['routed_moe_pct']}% | {pf['mla_attn_pct']}% | {pf['shared_experts_pct']}% |")

    md += [
        "",
        "## 3. End-to-End Decode TPOT",
        "| Backend | Batch | TPOT (ms/step) | CV (%) | Tok/s | Speedup vs hf_loop | KV Cache |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    hf_dc = e2e["backends"]["hf_loop"]["decode"]
    for b, bd in e2e["backends"].items():
        for k, dc in bd["decode"].items():
            sp = hf_dc[k]["tpot_ms"] / max(dc["tpot_ms"], 1e-6)
            md.append(f"| {b} | {k} | {dc['tpot_ms']} | {dc['cv_pct']} | {dc['tok_per_s']} | {sp:.2f}x | {dc['kv_cache_used']} |")

    (in_dir / "e2e_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Wrote {in_dir / 'e2e_report.md'} and 3 PNG plots.", flush=True)


if __name__ == "__main__":
    main()
