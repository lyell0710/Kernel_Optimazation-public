#!/usr/bin/env python3
"""Render publication-grade figures for H100 NVL Hopper v8a..v8e evolution ladder
(with 400W power-cap / boost-clock proof) and 3-generation MoE Grouped GEMM
cross-architecture reversal (A100 sm_80 -> RTX 4090 sm_89 -> H100 NVL sm_90).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    hdir = root / "results" / "h100_final"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    })

    # -------------------------------------------------------------------------
    # Fig 06: Hopper v8a -> v8e Evolution Ladder + 400W Power Wall Attribution
    # -------------------------------------------------------------------------
    manifest = json.loads((hdir / "hopper_v8" / "env_manifest.json").read_text(encoding="utf-8"))
    res = {(r["target"], r["size"]): r for r in manifest["results"]}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    stages = [
        ("v6\nmma.sync", None),
        ("v8a\nLarge-N\nWGMMA", "gemm_v8a_wgmma_largeN"),
        ("v8b\n+TMA+WS\n128x128", "gemm_v8b_tma_ws"),
        ("v8c\n+L2 Swizzle\n(GrpM=8)", "gemm_v8c_swizzle"),
        ("v8d\n+128x256\n4-stage", "gemm_v8d_128x256_4s"),
        ("v8e\n+TMA Store\nscale_d=0", "gemm_v8e_tmastore"),
    ]
    x = np.arange(len(stages))
    bw = 0.25

    pct_2048 = [np.nan] + [res[(t, 2048)]["pct_of_live_cublas"] for _, t in stages[1:]]
    pct_4096 = [45.4] + [res[(t, 4096)]["pct_of_live_cublas"] for _, t in stages[1:]]
    pct_8192 = [np.nan] + [res[(t, 8192)]["pct_of_live_cublas"] for _, t in stages[1:]]

    ax1.bar(x - bw, [0 if np.isnan(v) else v for v in pct_2048], bw, label="2048³ (% live cuBLAS)", color="#89a8c4")
    ax1.bar(x, pct_4096, bw, label="4096³ Primary (% live cuBLAS)", color="#23658c")
    ax1.bar(x + bw, [0 if np.isnan(v) else v for v in pct_8192], bw, label="8192³ Sustained (% live cuBLAS)", color="#15806c")

    for i, v in enumerate(pct_2048):
        if not np.isnan(v):
            ax1.text(x[i] - bw, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, rotation=90)
    for i, v in enumerate(pct_4096):
        ax1.text(x[i], v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", rotation=90)
    for i, v in enumerate(pct_8192):
        if not np.isnan(v):
            ax1.text(x[i] + bw, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#15806c", fontweight="bold", rotation=90)

    ax1.axhline(35.9, color="#637083", linestyle=":", linewidth=1.0, label="Gate-1: Hist v6 (35.9%)")
    ax1.axhline(53.4, color="#dc7730", linestyle="--", linewidth=1.1, label="Gate-2: CUTLASS ex48 (53.4%)")
    ax1.axhline(70.0, color="#ac4051", linestyle="-.", linewidth=1.1, label="Stretch Gate (70.0%)")
    ax1.axhline(100.0, color="#111111", linestyle="-", linewidth=0.9, alpha=0.5)

    ax1.set_xticks(x, [s[0] for s in stages])
    ax1.set_ylabel("Throughput (% of Same-Process Live cuBLAS)")
    ax1.set_ylim(0, 122)
    ax1.set_title("A. Hopper sm_90a Single-Variable Evolution (0 spill, rel_L2=0.0)", loc="left")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.5)

    # Panel B: 400W Power Cap Trace (power_trace_v8d.csv)
    pt_rows = list(csv.DictReader((hdir / "h100_boost_and_fp8" / "power_trace_v8d.csv").open(encoding="utf-8")))
    t_sec = np.arange(len(pt_rows)) * 0.25
    watts = [float(r[" power.draw [W]"].replace("W", "").strip()) for r in pt_rows]
    mhz = [float(r[" clocks.current.sm [MHz]"].replace("MHz", "").strip()) for r in pt_rows]

    l1 = ax2.plot(t_sec, watts, color="#ac4051", linewidth=2.0, marker="o", markersize=3.5, label="GPU Power (W)")
    ax2.axhline(400.0, color="#ac4051", linestyle="--", linewidth=1.0, alpha=0.7, label="400W TDP Cap")
    ax2.set_xlabel("Elapsed Time during 4096³ Run (s)")
    ax2.set_ylabel("Power Draw (W)", color="#ac4051")
    ax2.set_ylim(0, 470)
    ax2.grid(axis="y", alpha=0.22)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    l2 = ax2b.plot(t_sec, mhz, color="#23658c", linewidth=2.0, marker="s", markersize=3.2, label="SM Clock (MHz)")
    ax2b.set_ylabel("SM Clock (MHz)", color="#23658c")
    ax2b.set_ylim(0, 2050)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, frameon=False, loc="lower right", fontsize=8.0)
    ax2.set_title("B. 400W sw_power_cap Proof (nsys Boost Min: v8e 486.5T = 90.6%)", loc="left")
    ax2.annotate(
        "Hits 400W TDP -> clock drops\n1785 -> ~885 MHz (v8e 99.5% cuBLAS)",
        xy=(2.5, 398), xytext=(1.55, 290),
        arrowprops={"arrowstyle": "->", "color": "#444"},
        fontsize=7.8, bbox={"boxstyle": "round,pad=0.3", "fc": "#fff8f0", "ec": "#dc7730"},
    )

    fig.suptitle("NVIDIA H100 NVL (sm_90a, CUDA 13.2): Hopper v8a -> v8e Reaching cuBLAS Parity", fontweight="bold", fontsize=12.4)
    fig.savefig(hdir / "06_hopper_v8_evolution_ladder.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 07: 3-Gen MoE Cross-Arch Reversal + H100 SwiGLU / Architectural Tax
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9), constrained_layout=True)

    # Panel A: T4096_hotspot (or balanced) E=60 FP16 TFLOPS across A100, RTX 4090, H100 NVL
    # Verified from a100_cross_card_l2.csv, rtx4090_v2_full/results.csv, h100_moe_sm90/results.csv
    # Effective FLOPs for T=4096, top-4, K=2048, N=1408: 2 * 16384 * 2048 * 1408 = 94.4893 GFLOP
    flops_e60 = 2.0 * 16384 * 2048 * 1408 / 1e9
    gpus = ["A100-40GB\n(sm_80, 40MB L2,\n1.55 TB/s)", "RTX 4090\n(sm_89, 72MB L2,\n1.00 TB/s)", "H100 NVL\n(sm_90, 60MB L2,\n3.40 TB/s)"]
    v1_stat = [43.37, 39.9, flops_e60 / 0.9719]
    v1_pers = [64.06, 64.5, flops_e60 / 1.1934]
    v2_best = [76.39, 70.6, flops_e60 / 0.7502]  # v2_persistent on A100/4090, v2_static on H100
    gm_tfl  = [82.63, 71.0, flops_e60 / 0.7525]  # Regime B T4096_hotspot
    tr_tfl  = [np.nan, 127.7, flops_e60 / 0.3766]

    # Exact 4090 Regime B T4096_hotspot torch_grouped_mm check from results.csv
    r4090_rows = list(csv.DictReader((root / "results" / "rtx4090_v2_full" / "results.csv").open(encoding="utf-8")))
    gm_4090 = [float(r["tflops_effective"]) for r in r4090_rows if r["tokens"] == "4096" and r["dist"] == "hotspot" and r["regime"] == "B" and r["impl"] == "torch_grouped_mm" and r["seed"] in ("123", "456", "789")]
    if gm_4090:
        gm_tfl[1] = float(np.median(gm_4090))

    gx = np.arange(3)
    w = 0.16
    series = [
        ("v1 Static (64x64)", v1_stat, "#637083"),
        ("v1 Persistent (64x64)", v1_pers, "#dc7730"),
        ("v2 Best (64x128)", v2_best, "#23658c"),
        ("torch._grouped_mm", gm_tfl, "#895794"),
        ("triton_tuned (same table)", tr_tfl, "#15806c"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        bars = ax1.bar(gx + (i - 2.0) * w, [0 if np.isnan(v) else v for v in vals], w, label=lbl, color=col)
        for j, v in enumerate(vals):
            if not np.isnan(v):
                ax1.text(gx[j] + (i - 2.0) * w, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax1.set_xticks(gx, gpus)
    ax1.set_ylabel("Effective Throughput (TFLOPS, T=4096 Hotspot, Regime B)")
    ax1.set_ylim(0, 290)
    ax1.set_title("A. 3-Gen Scheduling Reversal: Persistent Wins on A100/4090, Flips on H100", loc="left")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.6)

    # Panel B: H100 SwiGLU Fusion Ablation + SM90 Architectural Tax (E=64, bf16)
    sw_rows = list(csv.DictReader((hdir / "h100_moe_closure" / "swiglu_fusion_ablation_h100.csv").open(encoding="utf-8")))
    sw_map = {(int(r["T"]), r["dist"], r["impl"]): float(r["ms"]) for r in sw_rows}
    cells = [(32, "hotspot"), (512, "balanced"), (512, "hotspot"), (2048, "balanced"), (2048, "hotspot")]
    cx = np.arange(len(cells))
    cw = 0.19
    sw_impls = [
        ("cuda_v3_unfused", "CUDA v3 Unfused (mma.sync)", "#a3b1c2"),
        ("cuda_v3_fused_swiglu", "CUDA v3 Fused SwiGLU (-25%~-35%)", "#23658c"),
        ("triton_fused_swiglu", "Triton Fused SwiGLU", "#15806c"),
        ("torch_grouped_mm_unfused", "torch._grouped_mm (SM90 WGMMA)", "#dc7730"),
    ]
    for i, (k, lbl, col) in enumerate(sw_impls):
        vals = [sw_map[(t, d, k)] for t, d in cells]
        ax2.bar(cx + (i - 1.5) * cw, vals, cw, label=lbl, color=col)
        for j, v in enumerate(vals):
            ax2.text(cx[j] + (i - 1.5) * cw, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax2.set_xticks(cx, [f"T={t}\n{d[:4]}" for t, d in cells])
    ax2.set_ylabel("Gate+Up+SwiGLU Latency (ms, lower is better)")
    ax2.set_ylim(0, 1.72)
    ax2.set_title("B. H100 SwiGLU Fusion Gain vs SM90 WGMMA Crossover (E=64 bf16)", loc="left")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.6)

    fig.suptitle("MoE Variable-Length Grouped GEMM: 3-Gen Cross-Architecture & H100 SwiGLU Closure", fontweight="bold", fontsize=12.2)
    fig.savefig(hdir / "07_moe_3gen_crossgen_reversal.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 06_hopper_v8_evolution_ladder.png and 07_moe_3gen_crossgen_reversal.png")


if __name__ == "__main__":
    main()
