#!/usr/bin/env python3
"""Render publication-grade figures for A100 CUDA Graph + nsys launch collapse
and vLLM-aligned fused_moe crossover analysis.
"""
from __future__ import annotations

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    d = root / "results" / "a100_closure"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    })

    # -------------------------------------------------------------------------
    # Fig 04: 26-Layer Decode CUDA Graph Capture + nsys Host Launch Collapse
    # -------------------------------------------------------------------------
    cg_rows = list(csv.DictReader((d / "cudagraph_bench.csv").open(encoding="utf-8")))
    e2e = {(r["batch"], r["backend"]): r for r in cg_rows if r["scope"] == "e2e_26layer_decode"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    backends = ["hf_loop", "torch_grouped_mm", "triton_fused", "cuda_v3_fused"]
    labels = ["hf_loop\n(D2H sync)", "torch._grouped_mm\n(CPU-GPU copy)", "triton_fused\n(Zero-D2H Table)", "cuda_v3_fused\n(Persistent SMx2)"]
    x = np.arange(len(backends))
    w = 0.20

    b1_e = [float(e2e[("B1", b)]["eager_ms"]) for b in backends]
    b1_g = [float(e2e[("B1", b)]["graph_ms"]) if e2e[("B1", b)]["graph_captured"] == "True" else np.nan for b in backends]
    b8_e = [float(e2e[("B8", b)]["eager_ms"]) for b in backends]
    b8_g = [float(e2e[("B8", b)]["graph_ms"]) if e2e[("B8", b)]["graph_captured"] == "True" else np.nan for b in backends]

    bars1 = ax1.bar(x - 1.5*w, b1_e, w, label="B=1 Eager", color="#637083")
    bars2 = ax1.bar(x - 0.5*w, [0 if np.isnan(v) else v for v in b1_g], w, label="B=1 CUDA Graph (diff=0.0)", color="#15806c")
    bars3 = ax1.bar(x + 0.5*w, b8_e, w, label="B=8 Eager", color="#a3b1c2")
    bars4 = ax1.bar(x + 1.5*w, [0 if np.isnan(v) else v for v in b8_g], w, label="B=8 CUDA Graph (diff=0.0)", color="#23658c")

    for idx, val in enumerate(b1_e):
        ax1.text(x[idx] - 1.5*w, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    for idx, val in enumerate(b1_g):
        if np.isnan(val):
            ax1.text(x[idx] - 0.5*w, 2.2, "FAIL", ha="center", va="bottom", fontsize=7.5, color="#ac4051", fontweight="bold", rotation=90)
        else:
            ax1.text(x[idx] - 0.5*w, val + 1.0, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#15806c", fontweight="bold")
    for idx, val in enumerate(b8_e):
        ax1.text(x[idx] + 0.5*w, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    for idx, val in enumerate(b8_g):
        if np.isnan(val):
            ax1.text(x[idx] + 1.5*w, 2.2, "FAIL", ha="center", va="bottom", fontsize=7.5, color="#ac4051", fontweight="bold", rotation=90)
        else:
            ax1.text(x[idx] + 1.5*w, val + 1.0, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#23658c", fontweight="bold")

    ax1.set_xticks(x, labels)
    ax1.set_ylabel("26-Layer Decode TPOT (ms/step, lower is better)")
    ax1.set_title("A. Full 26-Layer DeepSeek-V2-Lite Decode: Eager vs CUDA Graph", loc="left")
    ax1.set_ylim(0, 86)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.2)

    # Panel B: nsys 10-step B=1 Launch API & Wall-Time Breakdown (cuda_v3_fused)
    modes = ["Eager\n(10 steps)", "CUDA Graph\n(10 steps)"]
    host_api_ms = [45.94, 1.04]     # cudaLaunchKernel+cuLaunchKernelEx+MemcpyAsync vs cudaGraphLaunch
    gpu_exec_ms = [100.49, 111.56]  # wall (146.43 / 112.60) minus host API overlap-attributed bubble
    # Show clean paired metrics: Host Launch API Time (ms) & Total Wall Time (ms)
    xx = np.arange(2)
    bw = 0.32
    b_wall = ax2.bar(xx - bw/2, [146.43, 112.60], bw, label="10-Step Total Wall Time (ms)", color="#23658c")
    b_api = ax2.bar(xx + bw/2, host_api_ms, bw, label="Host CUDA Launch API Time (ms)", color="#dc7730")

    ax2.text(xx[0] - bw/2, 146.43 + 3, "146.4 ms\n(14.64/tok)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.text(xx[1] - bw/2, 112.60 + 3, "112.6 ms\n(11.26/tok, 1.30x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#15806c")
    ax2.text(xx[0] + bw/2 + 0.02, 45.94 + 3, "45.94 ms\n20,540 launches", ha="center", va="bottom", fontsize=7.6, color="#dc7730", fontweight="bold")
    ax2.text(xx[1] + bw/2 + 0.06, 4.0, "1.04 ms (44x↓)\n10 GraphLaunches", ha="center", va="bottom", fontsize=7.4, color="#15806c", fontweight="bold")

    ax2.set_xticks(xx, modes)
    ax2.set_xlim(-0.55, 1.65)
    ax2.set_ylabel("Time across 10 Decode Steps (ms)")
    ax2.set_title("B. nsys CUPTI Proof (cuda_v3_fused B=1)", loc="left")
    ax2.set_ylim(0, 178)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.2)

    fig.suptitle("A100-40GB CUDA Graph Static Capture & Host Launch Collapse (DeepSeek-V2-Lite 26L)", fontweight="bold", fontsize=12.5)
    fig.savefig(d / "04_cudagraph_and_nsys_launch.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 05: Single-Layer Crossover vs vLLM-Aligned Triton & torch._grouped_mm
    # -------------------------------------------------------------------------
    ind = list(csv.DictReader((d / "industrial_fused_moe_compare.csv").open(encoding="utf-8")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), constrained_layout=True)

    impls = ["torch_grouped_mm", "vllm_aligned_triton_ref", "triton_fused", "cuda_v3_fused"]
    impl_labels = {
        "torch_grouped_mm": "torch._grouped_mm (CUTLASS)",
        "vllm_aligned_triton_ref": "vLLM-aligned Triton (W13 BN=128)",
        "triton_fused": "triton_fused (SwiGLU Epilogue)",
        "cuda_v3_fused": "cuda_v3_fused (Persistent SwiGLU)",
    }
    colors = {
        "torch_grouped_mm": "#637083",
        "vllm_aligned_triton_ref": "#dc7730",
        "triton_fused": "#23658c",
        "cuda_v3_fused": "#15806c",
    }

    panels = [
        (ax1, "DeepSeek-V2-Lite", [(1, "balanced"), (8, "balanced"), (32, "hotspot"), (512, "balanced"), (2048, "hotspot")],
         "A. DeepSeek-V2-Lite (E=64, top-6, K=2048, N=1408, bf16)"),
        (ax2, "Qwen3-30B-A3B", [(1, "balanced"), (32, "hotspot"), (512, "balanced"), (2048, "balanced"), (2048, "hotspot")],
         "B. Qwen3-30B-A3B (E=128, top-8, K=2048, N=768, bf16)"),
    ]
    lookup = {(r["geometry"], int(r["T"]), r["dist"], r["impl"]): float(r["ms"]) for r in ind}

    for ax, geom, cells, title in panels:
        xx = np.arange(len(cells))
        bw = 0.19
        for i, impl in enumerate(impls):
            vals = [lookup[(geom, t, dist, impl)] for t, dist in cells]
            bars = ax.bar(xx + (i - 1.5)*bw, vals, bw, label=impl_labels[impl], color=colors[impl])
            for j, v in enumerate(vals):
                ax.text(xx[j] + (i - 1.5)*bw, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.set_xticks(xx, [f"T={t}\n{dist[:4]}" for t, dist in cells])
        ax.set_ylabel("Single-Layer FFN Latency (ms, lower is better)")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, max(lookup[(geom, t, dist, impl)] for t, dist in cells for impl in impls) * 1.24)
        ax.grid(axis="y", alpha=0.25)
        ax.axvline(len(cells) - 1.5 if geom == "DeepSeek-V2-Lite" else len(cells) - 2.5,
                   color="#ac4051", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.suptitle("A100-40GB Single-Layer Regime Crossover: SwiGLU Fusion Wins T<=512; W13 BN=128 Wins T=2048", fontweight="bold", fontsize=12.2)
    fig.savefig(d / "05_vllm_crossover_regime.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 04_cudagraph_and_nsys_launch.png and 05_vllm_crossover_regime.png")


if __name__ == "__main__":
    main()
