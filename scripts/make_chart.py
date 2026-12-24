"""Generate publication-grade 3-panel dark editorial benchmark figure `assets/blp_benchmark.png`.

Reads strictly from `data/benchmark_results.json` and `data/plot_data.npz` so every
number on the figure matches `README.md` and live benchmark receipts identically.
Panel C compares matched multi-candidate contraction workloads across ALL 6 engines
(Raw ARM64 NEON, NEON-Intrinsics C, Vector-libm C, NumPy Accelerate, Scalar-libm C,
and PyBLP `compute_delta` from warmed 3-trial S=8 medians).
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

    BG = "#0b0f17"
    PANEL_BG = "#111827"
    GRID = "#1e293b"
    TEXT = "#f1f5f9"
    MUTED = "#94a3b8"
    CYAN = "#38bdf8"
    TEAL = "#2dd4bf"
    AMBER = "#f59e0b"
    VIOLET = "#a78bfa"
    INDIGO = "#818cf8"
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

    fig = plt.figure(figsize=(15.6, 7.6), dpi=200)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.0, 1.22],
        height_ratios=[1.0, 1.0],
        wspace=0.42,
        hspace=0.42,
        left=0.06,
        right=0.97,
        top=0.84,
        bottom=0.14,
    )

    cpu = res["hardware"]["cpu"]
    pcls = res["parity"]["parity_class"]
    fig.suptitle(
        "BLP-SILICON  |  Canonical BLP (1995) US Auto Demand in Raw ARM64 NEON",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT,
        x=0.5,
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        f"20 Markets (1971–1990) · 2,217 Model-Years · 200 Agents/Market · Full PyBLP Spec (incl. space) · {cpu} · "
        f"Parity Class {pcls} (max |Δδ vs PyBLP| = {res['parity']['arm64_vs_pyblp_max_abs_delta']:.2e})",
        ha="center",
        fontsize=9.3,
        color=MUTED,
    )

    # ---------------- Panel A (Top-Left): Contraction Convergence ----------------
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

    # ---------------- Panel B (Bottom-Left): Own-Price Elasticity Distribution ----------------
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(own_elast, bins=34, color=CYAN, alpha=0.72, edgecolor="#0b0f17", linewidth=0.6)
    med_e = res["economics"]["own_elast_median"]
    mean_e = res["economics"]["own_elast_mean"]
    ax2.axvline(med_e, color=AMBER, linestyle="-", linewidth=2.0, label=f"Median = {med_e:.2f}")
    ax2.axvline(mean_e, color=EMERALD, linestyle="--", linewidth=1.6, label=f"Mean = {mean_e:.2f}")
    ax2.set_title(
        "B. Canonical Own-Price Elasticity Distribution (2,217 Model-Years)",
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

    # ---------------- Panel C (Right): Matched Multi-Candidate Sweep Throughput ----------------
    ax3 = fig.add_subplot(gs[:, 1])

    s64 = res["gmm_sweep_S64"]
    bin_kb = res["hardware"]["arm64_binary_bytes"] / 1000.0
    arm_ips = s64["arm64_inversions_per_sec"]
    csimd_ips = s64["c_simd_inversions_per_sec"]
    np_ips = s64["numpy_inversions_per_sec"]
    cveclib_ips = s64["c_veclib_inversions_per_sec"]
    cscalar_ips = s64["c_scalar_inversions_per_sec"]
    pyblp_s8_ips = s64["pyblp_contraction_s8_inversions_per_sec"]

    rows = [
        (
            f"Raw ARM64 NEON\n(dist/blp_arm64, {bin_kb:.1f} KB,\n0 imports / inline exp+log)",
            arm_ips,
            s64["arm64_neon_compute_ms"] / 64.0,
            CYAN,
            True,
        ),
        (
            "NEON-Intrinsics C\n(blp_c_simd, <arm_neon.h>,\nmatched 4-row + inline exp)",
            csimd_ips,
            s64["c_neon_simd_compute_ms"] / 64.0,
            TEAL,
            False,
        ),
        (
            "Python NumPy\n(Apple Accelerate AMX,\nmatched SQUAREM-3)",
            np_ips,
            s64["numpy_compute_ms"] / 64.0,
            AMBER,
            False,
        ),
        (
            "Vector-libm C (-fveclib)\n(clang -O3 Darwin_libsystem_m,\n_simd_exp_d2, strict IEEE)",
            cveclib_ips,
            s64["c_veclib_compute_ms"] / 64.0,
            INDIGO,
            False,
        ),
        (
            "Scalar-libm C (-O3)\n(clang -O3 -mcpu=native,\nscalar _exp/_log, strict IEEE)",
            cscalar_ips,
            s64["c_scalar_compute_ms"] / 64.0,
            VIOLET,
            False,
        ),
        (
            "PyBLP Contraction\n(compute_delta, S=8 warmed\n3-trial median; 8× est.)",
            pyblp_s8_ips,
            s64["pyblp_contraction_s8_ms_median"] / 8.0,
            SLATE,
            False,
        ),
    ]
    # Sort descending by throughput so bar order always reflects live receipts
    rows.sort(key=lambda r: r[1], reverse=True)

    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    ms_per_solve = [r[2] for r in rows]
    colors = [r[3] for r in rows]
    is_arm = [r[4] for r in rows]

    y_pos = np.arange(len(labels))
    bars = ax3.barh(y_pos, values, height=0.58, color=colors, edgecolor="#0f172a", linewidth=1.0)
    ax3.set_xscale("log")
    ax3.invert_yaxis()
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=8.4, color=TEXT)
    ax3.set_xlabel("Throughput: Full 20-Market BLP Share Inversions / sec (log scale, higher is better)", fontsize=9)
    ax3.set_title(
        "C. Matched Contraction Throughput — 64-Candidate BLP GMM Sweep",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=10,
    )
    ax3.grid(True, axis="x", which="major", color=GRID, linewidth=0.8, alpha=0.85)
    ax3.set_xlim(1.0, max(values) * 48.0)

    for bar, ips, ms_one, arm_flag in zip(bars, values, ms_per_solve, is_arm):
        ratio = arm_ips / ips
        if arm_flag:
            annot = f"{ips:,.1f} inv/s  ({ms_one:.2f} ms/inv · 1.00×)"
            col = CYAN
        elif ratio >= 1.0:
            annot = f"{ips:,.1f} inv/s  ({ms_one:.2f} ms/inv · {ratio:.2f}× slower)"
            col = TEXT
        else:
            annot = f"{ips:,.1f} inv/s  ({ms_one:.2f} ms/inv · {1.0 / ratio:.2f}× faster)"
            col = TEXT
        ax3.text(
            ips * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            annot,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if arm_flag else "normal",
            color=col,
        )

    arm_eval_rate = s64["arm64_evals_per_sec"] / 1e3
    fig.text(
        0.5,
        0.032,
        f"64-Candidate Sweep ({s64['total_evals_arm64']:,} contractions, 28.4M A-matrix exp):  "
        f"ARM64 NEON {s64['arm64_neon_compute_ms']:.1f} ms ({arm_eval_rate:.1f}k/s)  |  "
        f"NEON-C {s64['c_neon_simd_compute_ms']:.1f} ms ({s64['speedup_vs_c_neon_simd']:.2f}×)  |  "
        f"veclib C {s64['c_veclib_compute_ms']:.1f} ms ({s64['speedup_vs_c_veclib']:.2f}×)  |  "
        f"Scalar-libm C {s64['c_scalar_compute_ms']:.1f} ms ({s64['speedup_vs_c_scalar']:.2f}×)  |  "
        f"NumPy {s64['numpy_compute_ms']:.1f} ms ({s64['speedup_vs_numpy']:.2f}×)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#111827", "edgecolor": "#334155", "alpha": 0.98},
    )

    out_path = ROOT / "assets" / "blp_benchmark.png"
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
