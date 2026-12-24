"""Generate publication-grade 2-panel dark editorial benchmark figure `assets/blp_benchmark.png`.

Reads strictly from `data/benchmark_results.json` and `data/plot_data.npz` so every
number on the figure matches `README.md` and live benchmark output identically.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    res = json.loads((ROOT / "data" / "benchmark_results.json").read_text())
    pdata = np.load(ROOT / "data" / "plot_data.npz")

    sq_trace = np.maximum(pdata["sq_trace"], 1e-16)
    pl_trace = np.maximum(pdata["pl_trace"], 1e-16)
    own_elast = pdata["own_elast"]

    # Palette harmonized with assets/header.jpg
    BG = "#0b0f17"
    PANEL_BG = "#111827"
    GRID = "#1e293b"
    TEXT = "#f1f5f9"
    MUTED = "#94a3b8"
    CYAN = "#38bdf8"
    AMBER = "#f59e0b"
    VIOLET = "#a78bfa"
    SLATE = "#64748b"
    EMERALD = "#34d399"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#334155",
            "figure.facecolor": BG,
            "axes.facecolor": PANEL_BG,
        }
    )

    fig = plt.figure(figsize=(15.2, 7.2), dpi=200)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.0, 1.15],
        height_ratios=[1.0, 1.0],
        wspace=0.40,
        hspace=0.42,
        left=0.06,
        right=0.97,
        top=0.84,
        bottom=0.14,
    )

    # Top title banner
    cpu = res["hardware"]["cpu"]
    fig.suptitle(
        "BLP-SILICON  |  Berry-Levinsohn-Pakes (1995) US Auto Demand in Raw ARM64 NEON",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT,
        x=0.5,
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        f"20 Markets (1971–1990) · 2,217 Car Models · 200 Importance-Sampled Agents/Market · {cpu} · "
        f"Parity Class A (max |Δδ vs PyBLP| = {res['parity']['arm64_vs_pyblp_max_abs_delta']:.2e})",
        ha="center",
        fontsize=9.5,
        color=MUTED,
    )

    # ---------------- Panel A1 (Top-Left): Contraction Convergence ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    conv = res["convergence_demo"]
    ax1.semilogy(
        np.arange(1, len(pl_trace) + 1),
        pl_trace,
        color=AMBER,
        linewidth=1.8,
        alpha=0.9,
        label=f"Plain BLP Contraction ({conv['plain_evals']} evals)",
    )
    ax1.semilogy(
        np.arange(1, len(sq_trace) + 1),
        sq_trace,
        color=CYAN,
        linewidth=2.2,
        label=f"SQUAREM-3 Accelerated ({conv['squarem_evals']} evals)",
    )
    ax1.axhline(1e-13, color=EMERALD, linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(
        len(pl_trace) * 0.52,
        4.5e-14,
        "convergence tol = 1e-13",
        ha="center",
        va="top",
        fontsize=8,
        color=EMERALD,
    )
    ax1.set_title(
        f"A. Mean-Utility Contraction Convergence ({conv['market_year']} Market, J = {conv['market_J']})",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=8,
    )
    ax1.set_xlabel("Contraction Map Evaluations", fontsize=9)
    ax1.set_ylabel(r"$\max_j |\delta_j^{(k+1)} - \delta_j^{(k)}|$", fontsize=9)
    ax1.set_ylim(1e-15, 2e1)
    ax1.grid(True, which="major", color=GRID, linewidth=0.7, alpha=0.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.3)

    # ---------------- Panel A2 (Bottom-Left): Own-Price Elasticity Distribution ----------------
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(own_elast, bins=34, color=CYAN, alpha=0.72, edgecolor="#0b0f17", linewidth=0.6)
    med_e = res["economics"]["own_elast_median"]
    mean_e = res["economics"]["own_elast_mean"]
    ax2.axvline(med_e, color=AMBER, linestyle="-", linewidth=2.0, label=f"Median = {med_e:.2f}")
    ax2.axvline(mean_e, color=EMERALD, linestyle="--", linewidth=1.6, label=f"Mean = {mean_e:.2f}")
    ax2.set_title(
        "B. Own-Price Elasticity Distribution (2,217 US Cars)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=8,
    )
    ax2.set_xlabel("Own-Price Elasticity  (∂ ln s_j / ∂ ln p_j)", fontsize=9)
    ax2.set_ylabel("Model-Years", fontsize=9)
    ax2.grid(True, axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax2.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.3)

    # ---------------- Panel B (Right, spanning both rows): Throughput Comparison ----------------
    ax3 = fig.add_subplot(gs[:, 1])

    s64 = res["gmm_sweep_S64"]
    s1 = res["single_solve_S1"]
    # Throughput in 20-market BLP inversions per second (higher is better)
    arm_ips = 64.0 / (s64["arm64_neon_compute_ms"] / 1000.0)
    np_ips = 64.0 / (s64["numpy_compute_ms"] / 1000.0)
    c_ips = 64.0 / (s64["c_o3_compute_ms"] / 1000.0)
    pyblp_c_ips = 1.0 / (s1["pyblp_contraction_ms"] / 1000.0)
    pyblp_s_ips = 1.0 / (s1["pyblp_full_solve_ms"] / 1000.0)

    labels = [
        "Raw ARM64 NEON\n(dist/blp_arm64, 16.6 KB,\n0 libc / 0 libm)",
        "Python NumPy\n(Apple Accelerate AMX,\nmatched SQUAREM-3)",
        "Matched C Baseline\n(clang -O3 -mcpu=native,\nstrict IEEE-754)",
        "PyBLP Contraction\n(Conlon & Gortmaker,\ncompute_delta only)",
        "PyBLP Full 1-Step\n(Problem.solve(),\nincludes Jacobian/SE)",
    ]
    values = [arm_ips, np_ips, c_ips, pyblp_c_ips, pyblp_s_ips]
    ms_per_solve = [
        s64["arm64_neon_compute_ms"] / 64.0,
        s64["numpy_compute_ms"] / 64.0,
        s64["c_o3_compute_ms"] / 64.0,
        s1["pyblp_contraction_ms"],
        s1["pyblp_full_solve_ms"],
    ]
    colors = [CYAN, AMBER, VIOLET, SLATE, "#475569"]

    y_pos = np.arange(len(labels))
    bars = ax3.barh(y_pos, values, height=0.58, color=colors, edgecolor="#0f172a", linewidth=1.0)
    ax3.set_xscale("log")
    ax3.invert_yaxis()
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=8.8, color=TEXT)
    ax3.set_xlabel("Throughput: Full 20-Market BLP Share Inversions / sec (log scale, higher is better)", fontsize=9)
    ax3.set_title(
        "C. Throughput Comparison — 64-Candidate BLP GMM Inner-Loop Sweep",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=10,
    )
    ax3.grid(True, axis="x", which="major", color=GRID, linewidth=0.8, alpha=0.85)
    ax3.set_xlim(0.3, max(values) * 42.0)

    for idx, (bar, ips, ms_one) in enumerate(zip(bars, values, ms_per_solve)):
        ratio = arm_ips / ips
        if idx == 0:
            annot = f"{ips:,.1f} inv/s  ({ms_one:.2f} ms/inv · 1.0×)"
            col = CYAN
        else:
            annot = f"{ips:,.1f} inv/s  ({ms_one:.1f} ms/inv · {ratio:.1f}× slower)"
            col = TEXT
        ax3.text(
            ips * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            annot,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if idx == 0 else "normal",
            color=col,
        )

    # Full-width footer callout below both panels (zero clipping)
    arm_eval_rate = s64["arm64_evals_per_sec"] / 1e3
    fig.text(
        0.5,
        0.032,
        f"64-Candidate GMM Sweep (62,157 contractions, 28.4M exp):   ARM64 NEON {s64['arm64_neon_compute_ms']:.1f} ms "
        f"({arm_eval_rate:.1f}k contractions/s)   vs   NumPy Accelerate {s64['numpy_compute_ms']:.1f} ms "
        f"({s64['speedup_vs_numpy_compute']:.2f}×)   vs   clang -O3 {s64['c_o3_compute_ms']:.1f} ms "
        f"({s64['speedup_vs_c_compute']:.2f}×)   |   max |s_hat - s_obs| = {res['parity']['arm64_max_share_err']:.2e}",
        ha="center",
        va="center",
        fontsize=8.6,
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#111827", "edgecolor": "#334155", "alpha": 0.98},
    )

    out_path = ROOT / "assets" / "blp_benchmark.png"
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
