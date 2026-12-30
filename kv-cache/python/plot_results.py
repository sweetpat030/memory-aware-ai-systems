"""Phase 5: Publication-Quality Analysis Figure Generator.

Generates 6 clearly labeled PNG figures under `results/figures/`:
  1. fig1_context_vs_kv_size.png        [Analytical Estimate]
  2. fig2_batch_vs_memory_capacity.png  [Analytical Estimate]
  3. fig3_cxl_bw_vs_decode_latency.png  [Analytical Estimate - Assumed CXL Sweep]
  4. fig4_policy_comparison.png         [Simulated Result - C++17 KVBlockManager Replay]
  5. fig5_decode_roofline.png           [Analytical Estimate]
  6. fig6_measured_cpu_cache_cliff.png  [Measured Result - Local Host CPU ONLY]

Strictly separates real local CPU measurements (fig6) from analytical/simulated
GPU & CXL results (fig1-fig5).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "results" / "simulated"
MEAS_DIR = REPO_ROOT / "results" / "measured"
FIG_DIR = REPO_ROOT / "results" / "figures"

# Colorblind-safe Okabe-Ito-inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#5C6670"
C_DARK = "#1F2933"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFC",
            "axes.edgecolor": "#CBD2D9",
            "axes.grid": True,
            "grid.color": "#E4E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD2D9",
            "legend.fontsize": 9,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig1_context_vs_kv_size(sim_dir: Path, fig_dir: Path) -> Path:
    rows = _read_csv(sim_dir / "exp_a_context_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)

    styles = {
        "MHA": (C_RED, "o", "MHA (32 KV heads, 1x)"),
        "GQA": (C_BLUE, "s", "GQA (8 KV heads, 4x smaller)"),
        "MQA": (C_GREEN, "^", "MQA (1 KV head, 32x smaller)"),
    }

    for ax, batch in zip(axes, (1, 4)):
        for variant, (color, marker, label) in styles.items():
            sub = [
                r
                for r in rows
                if r["attention_variant"] == variant and int(r["batch_size"]) == batch
            ]
            sub.sort(key=lambda r: int(r["context_length"]))
            xs = [int(r["context_length"]) for r in sub]
            ys = [float(r["kv_cache_gib"]) for r in sub]
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2.2, markersize=6.5, label=label)
            # Annotate the 128K endpoint cleanly
            ax.annotate(
                f"{ys[-1]:.1f} GiB",
                xy=(xs[-1], ys[-1]),
                xytext=(-6, 7),
                textcoords="offset points",
                ha="right",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

        ax.axhline(7.0, color=C_DARK, linestyle=":", linewidth=1.4, label="24 GiB HBM KV Budget (7 GiB)")
        ax.axhline(23.0, color=C_ORANGE, linestyle="-.", linewidth=1.3, label="HBM + 16 GiB DRAM Quota (23 GiB)")
        ax.axhline(61.0, color=C_PURPLE, linestyle="--", linewidth=1.1, alpha=0.85, label="80 GiB HBM KV Budget (61 GiB)")

        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_ylim(2 ** -7.6, 2 ** 9.2)
        ax.set_xticks([512, 2048, 8192, 32768, 131072])
        ax.set_xticklabels(["512", "2K", "8K", "32K", "128K"])
        ax.set_xlabel("Context Length (tokens)")
        ax.set_title(f"Batch Size = {batch}")

    axes[0].set_ylabel("Theoretical KV Cache Size (GiB, FP16)")
    axes[0].legend(loc="upper left", fontsize=8.2)
    fig.suptitle(
        "Figure 1: Context Length vs. KV Cache Size (Llama-3-8B-like, L=32, d=128, FP16)\n"
        "[Analytical Estimate — NOT Measured GPU/CXL Hardware]",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = fig_dir / "fig1_context_vs_kv_size.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig2_batch_vs_memory_capacity(sim_dir: Path, fig_dir: Path) -> Path:
    rows = _read_csv(sim_dir / "exp_b_batch_sweep.csv")
    sub_8k_cxl = sorted(
        [r for r in rows if int(r["context_length"]) == 8192 and r["policy"] == "hbm_dram_cxl"],
        key=lambda r: int(r["batch_size"]),
    )
    batches = [int(r["batch_size"]) for r in sub_8k_cxl]
    x = np.arange(len(batches))

    weights = np.array([float(r["weights_gib"]) for r in sub_8k_cxl])
    overhead = np.array([float(r["overhead_gib"]) for r in sub_8k_cxl])
    hbm_kv = np.array([float(r["hbm_kv_gib"]) for r in sub_8k_cxl])
    dram_kv = np.array([float(r["dram_kv_gib"]) for r in sub_8k_cxl])
    cxl_kv = np.array([float(r["cxl_kv_gib"]) for r in sub_8k_cxl])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # Left: Stacked memory footprint across tiers
    ax1.bar(x, weights, color="#4A5568", label="Model Weights (15 GiB, HBM)")
    ax1.bar(x, overhead, bottom=weights, color="#A0AEC0", label="Runtime Overhead (2 GiB, HBM)")
    ax1.bar(x, hbm_kv, bottom=weights + overhead, color=C_BLUE, label="KV in GPU HBM (<=7 GiB)")
    ax1.bar(x, dram_kv, bottom=weights + overhead + hbm_kv, color=C_ORANGE, label="KV in Host DRAM (<=16 GiB)")
    ax1.bar(
        x,
        cxl_kv,
        bottom=weights + overhead + hbm_kv + dram_kv,
        color=C_RED,
        label="KV in CXL Type 3 Memory",
    )
    ax1.axhline(24.0, color=C_DARK, linestyle="--", linewidth=1.4, label="GPU HBM Limit (24 GiB)")
    ax1.axhline(40.0, color=C_PURPLE, linestyle=":", linewidth=1.4, label="HBM + DRAM Limit (40 GiB)")

    for i in range(len(batches)):
        tot = weights[i] + overhead[i] + hbm_kv[i] + dram_kv[i] + cxl_kv[i]
        ax1.text(i, tot + 0.8, f"{tot:.0f}G", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel("Batch Size (concurrent sequences)")
    ax1.set_ylabel("Total Memory Footprint (GiB)")
    ax1.set_title("Tiered Footprint (Context = 8,192, FP16)")
    ax1.set_ylim(0, 62)
    ax1.legend(loc="upper left", fontsize=7.9)

    # Right: Estimated Aggregate Token Throughput vs Batch Size (shows capacity != throughput!)
    pol_styles = {
        "hbm_only": (C_BLUE, "o-", "HBM-only (max batch=7; B>=8 infeasible)"),
        "hbm_dram": (C_ORANGE, "s--", "HBM + DRAM (16 GiB quota, 24 GB/s PCIe)"),
        "hbm_dram_cxl": (C_RED, "^:", "HBM + DRAM + CXL (host-staged 16 GB/s CXL)"),
    }
    b8_tps = None
    for pol, (color, fmt, label) in pol_styles.items():
        pr = sorted(
            [
                r
                for r in rows
                if int(r["context_length"]) == 8192
                and r["policy"] == pol
                and r["feasible"] == "True"
            ],
            key=lambda r: int(r["batch_size"]),
        )
        px = [batches.index(int(r["batch_size"])) for r in pr]
        py = [float(r["est_tokens_per_sec"]) for r in pr]
        if pol == "hbm_dram_cxl":
            for r in pr:
                if int(r["batch_size"]) == 8:
                    b8_tps = float(r["est_tokens_per_sec"])
        ax2.plot(px, py, fmt, color=color, linewidth=2.2, markersize=7, label=label)

    if b8_tps is not None:
        ax2.annotate(
            "Spill off HBM!\nPCIe/CXL reload\ndrops throughput",
            xy=(3, b8_tps),
            xytext=(4.15, max(b8_tps * 0.72, 65.0)),
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
            fontsize=8.3,
            color=C_RED,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=C_RED, lw=0.8),
        )
    ax2.set_ylim(0, 215)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.set_xlabel("Batch Size (concurrent sequences)")
    ax2.set_ylabel("Est. Aggregate Throughput (tok/s)")
    ax2.set_title("More Capacity != Higher Decode Throughput")
    ax2.legend(loc="upper right", fontsize=8.1)

    fig.suptitle(
        "Figure 2: Batch Size vs. Tiered Memory Capacity & Estimated Decode Throughput\n"
        "[Analytical Estimate — Simplified Decode Step, NOT Real vLLM TPOT/Throughput]",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = fig_dir / "fig2_batch_vs_memory_capacity.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig3_cxl_bw_vs_decode_latency(sim_dir: Path, fig_dir: Path) -> Path:
    rows = _read_csv(sim_dir / "exp_c_cxl_bw_latency_sweep.csv")
    breakeven = json.loads((sim_dir / "exp_c_breakeven_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # Left: Compare transfer modes at assumed setup latency = 30 us
    mode_styles = {
        "host_staged_serial": (C_RED, "o-", "Conservative Host-Staged (Serial)"),
        "host_staged_pipelined": (C_BLUE, "s--", "Host-Staged Pipelined (80% Stg / 50% Comp Overlap)"),
        "hypothetical_direct_cxl": (C_GREEN, "^:", "Hypothetical Direct CXL (Sensitivity Only)"),
    }
    for mk, (color, fmt, label) in mode_styles.items():
        sub = sorted(
            [
                r
                for r in rows
                if r["transfer_mode"] == mk and abs(float(r["assumed_cxl_setup_us"]) - 30.0) < 1e-6
            ],
            key=lambda r: float(r["assumed_cxl_bw_gbps"]),
        )
        xs = [float(r["assumed_cxl_bw_gbps"]) for r in sub]
        ys = [float(r["est_decode_step_ms"]) for r in sub]
        ax1.plot(xs, ys, fmt, color=color, linewidth=2.2, markersize=6, label=label)

    ax1.axvline(24.0, color=C_ORANGE, linestyle="--", linewidth=1.3, label="PCIe Host Staging BW (24 GB/s)")
    ax1.axhline(500.0, color=C_PURPLE, linestyle=":", linewidth=1.3, label="Example 500 ms Step SLO")
    ax1.axhline(
        breakeven["ideal_all_hbm_step_ms"],
        color=C_DARK,
        linestyle="-.",
        linewidth=1.2,
        label=f"Ideal All-HBM ({breakeven['ideal_all_hbm_step_ms']:.1f} ms)",
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([4, 8, 16, 24, 32, 64, 128])
    ax1.set_xticklabels(["4", "8", "16", "24", "32", "64", "128"])
    ax1.set_xlabel("Assumed Effective CXL Bandwidth (GB/s)")
    ax1.set_ylabel("Est. Decode Step Latency (ms)")
    ax1.set_title("Topology & Overlap Comparison (Setup = 30 us)")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Right: Setup latency sensitivity (5 us vs 30 us vs 100 us) on conservative host-staged serial
    lat_styles = {
        5.0: (C_GREEN, "o-", "Setup = 5 us / block"),
        30.0: (C_BLUE, "s--", "Setup = 30 us / block (default)"),
        100.0: (C_RED, "^:", "Setup = 100 us / block (high overhead)"),
    }
    for setup_us, (color, fmt, label) in lat_styles.items():
        sub = sorted(
            [
                r
                for r in rows
                if r["transfer_mode"] == "host_staged_serial"
                and abs(float(r["assumed_cxl_setup_us"]) - setup_us) < 1e-6
            ],
            key=lambda r: float(r["assumed_cxl_bw_gbps"]),
        )
        xs = [float(r["assumed_cxl_bw_gbps"]) for r in sub]
        ys = [float(r["cxl_transfer_ms"]) for r in sub]
        ax2.plot(xs, ys, fmt, color=color, linewidth=2.1, markersize=6, label=label)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 8, 16, 24, 32, 64, 128])
    ax2.set_xticklabels(["4", "8", "16", "24", "32", "64", "128"])
    ax2.set_xlabel("Assumed Effective CXL Bandwidth (GB/s)")
    ax2.set_ylabel("CXL Reload Transfer Time (ms for 4 GiB)")
    ax2.set_title("Setup Latency Sensitivity (2048 x 2 MiB blocks)")
    ax2.annotate(
        "At high BW, per-block setup\nlatency becomes visible\n(2048 ops x 100 us = 205 ms)",
        xy=(128, 439),
        xytext=(20, 920),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        fontsize=8.2,
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=C_RED, lw=0.8),
    )
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Figure 3: Assumed CXL Bandwidth & Setup Latency vs. Decode Step Latency (ctx=8192, B=16, 4 GiB CXL Spill)\n"
        "[Analytical Estimate — Literature/Assumed Parameters, NOT Measured CXL Hardware]",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = fig_dir / "fig3_cxl_bw_vs_decode_latency.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig4_policy_comparison(sim_dir: Path, fig_dir: Path) -> Path:
    rows = _read_csv(sim_dir / "exp_d_policy_comparison.csv")
    scenarios = [
        ("dram_pressure", "S1: Moderate\n(20 reqs, 10 GiB)"),
        ("cxl_capacity_spill", "S2: High Conc.\n(24 reqs, 24 GiB)"),
        ("shared_prefix_rag", "S3: Shared Prefix\n(24 reqs, 50% shared)"),
    ]
    policies = [
        ("hbm_only", "HBM-only", C_BLUE),
        ("hbm_dram", "HBM+DRAM", C_ORANGE),
        ("hbm_dram_cxl", "HBM+DRAM+CXL", C_RED),
        ("hbm_dram_cxl_prefix", "Tiering+Prefix", C_GREEN),
    ]

    lookup = {(r["scenario_key"], r["policy"]): r for r in rows}
    x = np.arange(len(scenarios))
    width = 0.19

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    ax_adm, ax_kv, ax_xfer, ax_lat = axes.flat

    for idx, (pk, plabel, color) in enumerate(policies):
        offset = (idx - 1.5) * width
        admitted = [int(lookup[(sk, pk)]["requests_admitted"]) for sk, _ in scenarios]
        kv_gib = [float(lookup[(sk, pk)]["allocated_kv_gib"]) for sk, _ in scenarios]
        xfer_gib = [float(lookup[(sk, pk)]["transferred_gib"]) for sk, _ in scenarios]
        lat_ms = [float(lookup[(sk, pk)]["est_decode_round_ms"]) for sk, _ in scenarios]

        b1 = ax_adm.bar(x + offset, admitted, width, color=color, label=plabel)
        b2 = ax_kv.bar(x + offset, kv_gib, width, color=color, label=plabel)
        b3 = ax_xfer.bar(x + offset, xfer_gib, width, color=color, label=plabel)
        ax_lat.bar(x + offset, lat_ms, width, color=color, label=plabel)

        for rect, val in zip(b1, admitted):
            ax_adm.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.4,
                str(val),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        for rect, val in zip(b2, kv_gib):
            ax_kv.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.4,
                f"{val:.1f}".rstrip("0").rstrip("."),
                ha="center",
                va="bottom",
                fontsize=7.1,
            )
        for rect, val in zip(b3, xfer_gib):
            if val > 0:
                ax_xfer.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 1.5,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                )

    ax_adm.set_title("(a) Admitted Concurrent Requests (Higher = More Capacity)")
    ax_adm.set_ylabel("Requests Admitted")
    ax_adm.set_ylim(0, 29)
    ax_adm.legend(loc="upper left", fontsize=8.0)

    ax_kv.set_title("(b) Allocated KV Cache Across All Tiers (GiB)")
    ax_kv.set_ylabel("Allocated KV (GiB)")
    ax_kv.set_ylim(0, 28.5)

    ax_xfer.set_title("(c) Total Offload + Reload Traffic (GiB)")
    ax_xfer.set_ylabel("Transferred Bytes (GiB)")
    ax_xfer.set_ylim(0, ax_xfer.get_ylim()[1] * 1.14)

    ax_lat.set_title("(d) Est. Decode Round Latency (ms, Admitted Subset Only)")
    ax_lat.set_ylabel("Est. Round Latency (ms)")
    ax_lat.set_yscale("log")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels([slabel for _, slabel in scenarios], fontsize=9.2)

    fig.suptitle(
        "Figure 4: Memory Tiering Policy Comparison (Real C++17 KVBlockManager Trace Replay)\n"
        "[Simulated Result — Transfer times use assumed conservative PCIe 24 GB/s + CXL 16 GB/s host-staged model]",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = fig_dir / "fig4_policy_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig5_roofline(sim_dir: Path, fig_dir: Path) -> Path:
    rows = _read_csv(sim_dir / "roofline_points.csv")
    peak_tflops = float(rows[0]["peak_tflops"])
    bw_gbps = float(rows[0]["hbm_bw_gbps"])
    ridge = float(rows[0]["ridge_point"])

    ai_grid = np.logspace(-0.5, 3.3, 400)
    roof = np.minimum(peak_tflops, (bw_gbps * 1e9 * ai_grid) / 1e12)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.loglog(ai_grid, roof, color=C_DARK, linewidth=2.6, label=f"Roofline (Peak={peak_tflops:.0f} TF/s, BW={bw_gbps:.0f} GB/s)")
    ax.axvline(ridge, color=C_GRAY, linestyle="--", linewidth=1.2, label=f"Ridge Point = {ridge:.1f} FLOPs/B")

    v_styles = {
        "MHA": (C_RED, "o", "Decode MHA (B=1..32, ctx=4K)"),
        "GQA": (C_BLUE, "s", "Decode GQA (B=1..32, ctx=4K)"),
        "MQA": (C_GREEN, "^", "Decode MQA (B=1..32, ctx=4K)"),
    }
    for v, (color, marker, label) in v_styles.items():
        sub = sorted(
            [r for r in rows if r["phase"] == "decode" and r["attention_variant"] == v],
            key=lambda r: int(r["batch_size"]),
        )
        xs = [float(r["arithmetic_intensity"]) for r in sub]
        ys = [float(r["attainable_tflops"]) for r in sub]
        ax.loglog(xs, ys, marker=marker, color=color, linewidth=1.4, markersize=7, label=label)
        ax.annotate(
            f"{v} B=32",
            xy=(xs[-1], ys[-1]),
            xytext=(8, -11 if v in ("MHA", "GQA") else 5),
            textcoords="offset points",
            fontsize=8.2,
            color=color,
            fontweight="bold",
        )

    pre = [r for r in rows if r["phase"] == "prefill_reference"][0]
    ax.scatter(
        [float(pre["arithmetic_intensity"])],
        [float(pre["attainable_tflops"])],
        color=C_ORANGE,
        marker="*",
        s=240,
        zorder=5,
        label="Prefill Reference (GQA, B=1, ctx=2K — Compute-Bound)",
    )

    ax.text(2.2, 70, "MEMORY-BOUND\nREGION\n(All Decode Points)", fontsize=9.5, color=C_RED, fontweight="bold")
    ax.text(350, 70, "COMPUTE-BOUND\nREGION", fontsize=9.5, color=C_GREEN, fontweight="bold")
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte Moved)")
    ax.set_ylabel("Attainable Performance (TFLOP/s)")
    ax.set_ylim(0.5, 320)
    ax.set_title(
        "Figure 5: Analytical Roofline Model — LLM Decode vs. Prefill Reference\n"
        "[Analytical Estimate — Llama-3-8B-like FP16; Prefill shown for AI contrast, NOT TTFT]",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8.3)
    fig.tight_layout()
    out = fig_dir / "fig5_decode_roofline.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig6_measured_cpu_cache_cliff(meas_dir: Path, fig_dir: Path) -> Optional[Path]:
    csv_path = meas_dir / "cpu_memory_benchmark.csv"
    if not csv_path.exists():
        return None
    rows = _read_csv(csv_path)

    seq = [r for r in rows if r["benchmark"] == "sequential_read"]
    chase = [r for r in rows if r["benchmark"] == "random_pointer_chase"]
    mcpy = [r for r in rows if r["benchmark"] == "memcpy_bandwidth"]
    lkp_4k = [
        r for r in rows if r["benchmark"].startswith("block_lookup_") and "4096" in r["label"]
    ]
    lkp_32k = [
        r for r in rows if r["benchmark"].startswith("block_lookup_") and "32768" in r["label"]
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7))

    # Panel 1: Random Pointer-Chasing Latency Cliff
    labels_c = [r["label"] for r in chase]
    med_c = [float(r["median"]) for r in chase]
    iqr_c = [float(r["iqr"]) / 2.0 for r in chase]
    bars = ax1.bar(np.arange(len(labels_c)), med_c, yerr=iqr_c, capsize=3, color=C_RED, alpha=0.88)
    for b, val in zip(bars, med_c):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f} ns", ha="center", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(np.arange(len(labels_c)))
    ax1.set_xticklabels(labels_c, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Median Latency (ns / 64B access)")
    ax1.set_title("(a) Random Pointer Chase\n(L1d -> L2 -> L3 -> DRAM Cliff)")
    ax1.set_ylim(0, max(med_c) * 1.18)

    # Panel 2: Sequential Read & memcpy Bandwidth
    seq_kb = [int(r["working_set_bytes"]) / 1024.0 for r in seq]
    seq_bw = [float(r["median"]) for r in seq]
    mcpy_kb = [int(r["working_set_bytes"]) / 1024.0 for r in mcpy]
    mcpy_bw = [float(r["median"]) for r in mcpy]
    ax2.plot(seq_kb, seq_bw, "o-", color=C_BLUE, linewidth=2.2, label="Sequential Read (GB/s)")
    ax2.plot(mcpy_kb, mcpy_bw, "s--", color=C_ORANGE, linewidth=2.2, label="std::memcpy Payload (GB/s)")
    ax2.axvline(32, color=C_GRAY, linestyle=":", lw=1.0)
    ax2.axvline(512, color=C_GRAY, linestyle=":", lw=1.0)
    ax2.axvline(32768, color=C_DARK, linestyle="--", lw=1.2, label="L3 Size = 32 MiB")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([16, 256, 4096, 32768, 131072])
    ax2.set_xticklabels(["16K", "256K", "4M", "32M", "128M"])
    ax2.set_xlabel("Total Working Set Size")
    ax2.set_ylabel("Median Bandwidth (GB/s)")
    ax2.set_title("(b) Single-Thread CPU Bandwidth\n(Sequential Read vs. memcpy)")
    ax2.legend(loc="lower left", fontsize=8.0)

    # Panel 3: KVBlockManager Lookup Overhead (LRU OFF vs ON)
    modes = [
        ("block_lookup_seq_lru_off", "Seq\nLRU Off"),
        ("block_lookup_seq_lru_on", "Seq\nLRU On"),
        ("block_lookup_rand_lru_off", "Rand\nLRU Off"),
        ("block_lookup_rand_lru_on", "Rand\nLRU On"),
    ]
    map_4k = {r["benchmark"]: float(r["median"]) for r in lkp_4k}
    map_32k = {r["benchmark"]: float(r["median"]) for r in lkp_32k}
    mx = np.arange(len(modes))
    w = 0.36
    vals_4k = [map_4k.get(k, 0.0) for k, _ in modes]
    vals_32k = [map_32k.get(k, 0.0) for k, _ in modes]
    b4 = ax3.bar(mx - w / 2, vals_4k, w, color=C_GREEN, label="4,096 blocks")
    b32 = ax3.bar(mx + w / 2, vals_32k, w, color=C_PURPLE, label="32,768 blocks")
    for b, val in list(zip(b4, vals_4k)) + list(zip(b32, vals_32k)):
        if val > 0:
            ax3.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(mx)
    ax3.set_xticklabels([lbl for _, lbl in modes], fontsize=8.5)
    ax3.set_ylabel("Median Latency (ns / lookup)")
    ax3.set_title("(c) C++ KVBlockManager Lookup\n(O(1) std::list LRU Pointer-Chase Cost)")
    ax3.set_ylim(0, max(vals_4k + vals_32k) * 1.18)
    ax3.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Figure 6: REAL Measured Host CPU Microbenchmark (AMD Ryzen 5 5600, MSVC 19.33 Release x64, 11 repeats)\n"
        "[MEASURED RESULT — Local Host CPU/DRAM ONLY; Strictly Separate from Simulated GPU/CXL Models]",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = fig_dir / "fig6_measured_cpu_cache_cliff.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_all_figures(
    sim_dir: Path = SIM_DIR,
    meas_dir: Path = MEAS_DIR,
    fig_dir: Path = FIG_DIR,
) -> list[Path]:
    _apply_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = [
        plot_fig1_context_vs_kv_size(sim_dir, fig_dir),
        plot_fig2_batch_vs_memory_capacity(sim_dir, fig_dir),
        plot_fig3_cxl_bw_vs_decode_latency(sim_dir, fig_dir),
        plot_fig4_policy_comparison(sim_dir, fig_dir),
        plot_fig5_roofline(sim_dir, fig_dir),
    ]
    fig6 = plot_fig6_measured_cpu_cache_cliff(meas_dir, fig_dir)
    if fig6 is not None:
        generated.append(fig6)
    return generated


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate analysis figures in results/figures/")
    parser.add_argument("--sim-dir", type=Path, default=SIM_DIR)
    parser.add_argument("--meas-dir", type=Path, default=MEAS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args(argv)

    paths = generate_all_figures(args.sim_dir, args.meas_dir, args.fig_dir)
    for p in paths:
        print(f"Generated figure -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
