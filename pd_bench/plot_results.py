"""Generate publication-quality figures for the 4xRTX 3090 PD disaggregation report.

Reads per-request raw JSONL files (for ITL CDFs) and aggregate metrics from the
4xRTX 3090 results directory, writing crisp PNG charts to docs/figures/.

    uv run --offline --with matplotlib --with numpy python pd_bench/plot_results.py \
        --raw-dir /home/yanf-wu/oss-check/rental_results2/results \
        --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean, colorblind-friendly palette
C_BLUE = "#2563EB"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_GREEN = "#059669"
C_PURPLE = "#7C3AED"
C_AMBER = "#D97706"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.fontsize": 9.2,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
    })


def load_itls_ms(raw_dir: str, setup: str, rate: str) -> np.ndarray:
    vals = []
    pattern = os.path.join(raw_dir, setup, f"rate{rate}_seed*.jsonl")
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        if not recs:
            continue
        rec = recs[-1]
        errors = rec.get("errors") or [""] * len(rec["itls"])
        for seq, err in zip(rec["itls"], errors):
            if not err and seq:
                vals.extend(v * 1e3 for v in seq)
    return np.sort(np.asarray(vals, dtype=float))


def load_goodput_tier(raw_dir: str, setup: str, rate: str, ttft_ms: float, tpot_ms: float) -> tuple[float, float]:
    gs = []
    pattern = os.path.join(raw_dir, setup, f"rate{rate}_seed*.jsonl")
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        if not recs:
            continue
        d = recs[-1]
        ttft = np.array([t if t is not None else np.nan for t in d["ttfts"]], dtype=float) * 1e3
        errors = d.get("errors") or [""] * len(ttft)
        ok = np.array([not e for e in errors]) & ~np.isnan(ttft) & (ttft > 0)
        tpot = np.array([np.mean(x) * 1e3 if len(x) else 0.0 for x in d["itls"]])
        good = ok & (ttft <= ttft_ms) & (tpot <= tpot_ms)
        gs.append(float(good.sum()) / float(d["duration"]))
    if not gs:
        return 0.0, 0.0
    mean = float(np.mean(gs))
    std = float(np.std(gs, ddof=1)) if len(gs) > 1 else 0.0
    return mean, std


def plot_kv_transfer(out_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=200)

    # Panel A: Single-request extra TTFT over colocated (median ms), 4x3090 Qwen3-4B
    lens = [512, 1024, 2048, 4096, 8192]
    x = np.arange(len(lens))
    tcp = [87.8, 110.3, 194.7, 192.4, 360.4]
    slice4m = [84.5, 113.8, 173.9, 170.4, 232.7]
    hs = [30.7, 33.8, 39.4, 37.5, 45.1]

    ax1.plot(x, tcp, marker="o", lw=2.3, ms=6.5, color=C_RED, label="Mooncake TCP (default)")
    ax1.plot(x, slice4m, marker="s", lw=2.2, ms=6.0, color=C_AMBER, label="Mooncake TCP (4 MiB slice)")
    ax1.plot(x, hs, marker="D", lw=2.6, ms=6.8, color=C_BLUE, label="Hoststage (ours)")

    for i, (yt, yh) in enumerate(zip(tcp, hs)):
        ax1.annotate(f"+{yt:.0f}", (x[i], yt), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.8, color=C_RED, fontweight="bold")
        ax1.annotate(f"+{yh:.0f}", (x[i], yh), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8.8, color=C_BLUE, fontweight="bold")
    ax1.annotate("8.0x lower\nextra TTFT", xy=(4, 45.1), xytext=(2.85, 115),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                 fontsize=9, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(l) for l in lens])
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("Extra TTFT over Colocated (ms, median)")
    ax1.set_ylim(0, 415)
    ax1.set_title("(a) Per-Request KV Transfer Overhead (Qwen3-4B)")
    ax1.legend(loc="upper left")

    # Panel B: Connector Send Bandwidth + PyTorch staged reference
    labels = ["Mooncake TCP\n(default)", "Mooncake TCP\n(4 MiB slice)", "Hoststage\n(double-buf)"]
    bws = [1.1, 1.3, 12.7]
    exposed = [175.3, 154.1, 19.4]
    colors = [C_RED, C_AMBER, C_BLUE]
    bx = np.arange(len(labels))
    bars = ax2.bar(bx, bws, width=0.52, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    ax2.axhline(11.3, color=C_GRAY, ls="--", lw=1.6, zorder=4)
    ax2.text(-0.38, 11.65, "PyTorch single-stream staged GPU0→1 (11.3 GB/s)",
             fontsize=8.5, color=C_DARK, fontweight="bold")

    for b, bw, exp in zip(bars, bws, exposed):
        ax2.text(b.get_x() + b.get_width() / 2, bw + 0.35,
                 f"{bw:.1f} GB/s\n(exposed p50: {exp:.0f} ms)",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_DARK)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Measured Connector Send Bandwidth (GB/s)")
    ax2.set_ylim(0, 15.8)
    ax2.set_title("(b) Real Transfer Throughput (4x RTX 3090, PCIe 4.0 x16)")

    fig.suptitle("KV Transfer Bottleneck & Host-Staged Double-Buffered Pipeline (P=GPU0, D=GPU1)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "kv_transfer_comparison.png"))
    plt.close(fig)


def plot_slo_goodput(raw_dir: str, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=200)

    # Panel A: 2 GPUs Qwen3-4B, TTFT <= 1s, TPOT <= 30ms (rate 1.3) vs TPOT <= 20ms (rate 2.3)
    ax = axes[0]
    setups_2g = [
        ("c2_default", "Coloc x2\n(default)", C_GRAY),
        ("c2_mixed512", "Coloc x2\n(mixed512)", "#94A3B8"),
        ("pd11_tcp", "1P1D\nTCP", C_RED),
        ("pd11_slice4m", "1P1D\nSlice4M", C_AMBER),
        ("pd11_hs", "1P1D\nHoststage", C_BLUE),
    ]
    x = np.arange(len(setups_2g))
    w = 0.36
    v_loose = [load_goodput_tier(raw_dir, s, "1.3", 1000, 30)[0] for s, _, _ in setups_2g]
    v_tight = [load_goodput_tier(raw_dir, s, "2.3", 1000, 20)[0] for s, _, _ in setups_2g]

    b1 = ax.bar(x - w / 2, v_loose, width=w, color="#93C5FD", edgecolor=C_BLUE, lw=0.8,
                label="Rate 1.3 | TPOT ≤ 30 ms")
    b2 = ax.bar(x + w / 2, v_tight, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.8,
                label="Rate 2.3 | TPOT ≤ 20 ms")

    for b, v in zip(b1, v_loose):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, v_tight):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=C_DARK)

    ax.annotate("3.6x vs TCP\n(same rate 1.3)", xy=(4 - w / 2, v_loose[4]), xytext=(1.75, 1.44),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_RED)
    ax.annotate("3.6x vs mixed512\n(TPOT ≤ 20 ms)", xy=(4 + w / 2, v_tight[4]), xytext=(1.75, 0.92),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_BLUE, alpha=0.9, lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in setups_2g], fontsize=8.8)
    ax.set_ylabel("Goodput (req/s, TTFT ≤ 1 s)")
    ax.set_ylim(0, 1.72)
    ax.set_title("(a) 2 GPUs: Transport & Tight SLO (4B)")
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel B: 4 GPUs Qwen3-4B across TPOT SLO tiers (15, 20, 25, 30 ms), TTFT <= 1s, rate 4.7 & 6.0
    ax = axes[1]
    tpots = [15, 20, 25, 30]
    tx = np.arange(len(tpots))
    coloc_47 = [load_goodput_tier(raw_dir, "x4_coloc_mixed512", "4.7", 1000, t)[0] for t in tpots]
    pd_47 = [load_goodput_tier(raw_dir, "x4_pd2p2d", "4.7", 1000, t)[0] for t in tpots]
    coloc_60 = [load_goodput_tier(raw_dir, "x4_coloc_mixed512", "6", 1000, t)[0] for t in tpots]
    pd_60 = [load_goodput_tier(raw_dir, "x4_pd2p2d", "6", 1000, t)[0] for t in tpots]

    ax.plot(tx, pd_47, marker="D", lw=2.5, ms=6.5, color=C_BLUE, label="2P2D Hoststage (4.7 req/s)")
    ax.plot(tx, coloc_47, marker="o", lw=2.1, ms=6.0, ls="--", color=C_GRAY, label="Coloc x4 mixed512 (4.7 req/s)")
    ax.plot(tx, pd_60, marker="^", lw=2.3, ms=6.5, color=C_GREEN, label="2P2D Hoststage (6.0 req/s)")
    ax.plot(tx, coloc_60, marker="s", lw=2.0, ms=5.8, ls="--", color=C_ORANGE, label="Coloc x4 mixed512 (6.0 req/s)")

    ax.annotate("3.1x (2.67 vs 0.86)", xy=(1, pd_47[1]), xytext=(0.15, 2.88),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                fontsize=8.6, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_BLUE, lw=0.7))
    ax.annotate("6.0 req/s: 1.99 vs 0.28\n(2 seeds, high variance)", xy=(1, pd_60[1]), xytext=(1.25, 1.25),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2),
                fontsize=8.1, fontweight="bold", color=C_GREEN,
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_GREEN, lw=0.7))

    ax.set_xticks(tx)
    ax.set_xticklabels([f"≤ {t} ms" for t in tpots])
    ax.set_xlabel("TPOT SLO Limit (ms/token)")
    ax.set_ylabel("Goodput (req/s, TTFT ≤ 1 s)")
    ax.set_ylim(0, 3.25)
    ax.set_title("(b) 4 GPUs: Goodput vs TPOT SLO (4B)")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: 2 GPUs Qwen3-8B + FP8 KV at rate 1.2 req/s
    ax = axes[2]
    tiers_8b = [
        ("TTFT≤1s\nTPOT≤25", 1000, 25),
        ("TTFT≤1s\nTPOT≤30", 1000, 30),
        ("TTFT≤2s\nTPOT≤25", 2000, 25),
        ("TTFT≤2s\nTPOT≤30", 2000, 30),
    ]
    cx = np.arange(len(tiers_8b))
    c_8b = [load_goodput_tier(raw_dir, "c2_8b_fp8_mixed512", "1.2", tt, tp)[0] for _, tt, tp in tiers_8b]
    p_8b = [load_goodput_tier(raw_dir, "pd11_8b_fp8_hs", "1.2", tt, tp)[0] for _, tt, tp in tiers_8b]

    b1 = ax.bar(cx - w / 2, c_8b, width=w, color=C_GRAY, label="Coloc x2 mixed512 (8B FP8)")
    b2 = ax.bar(cx + w / 2, p_8b, width=w, color=C_PURPLE, label="1P1D Hoststage (8B FP8)")

    for i, (vc, vp) in enumerate(zip(c_8b, p_8b)):
        ax.text(cx[i] - w / 2, vc + 0.015, f"{vc:.2f}", ha="center", va="bottom", fontsize=8)
        ratio = vp / vc if vc > 0 else 0
        ax.text(cx[i] + w / 2, vp + 0.015, f"{vp:.2f}\n({ratio:.1f}x)", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(cx)
    ax.set_xticklabels([t[0] for t in tiers_8b], fontsize=8.6)
    ax.set_ylabel("Goodput (req/s, rate = 1.2 req/s)")
    ax.set_ylim(0, 0.96)
    ax.set_title("(c) 2 GPUs: Qwen3-8B + FP8 KV")
    ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("SLO-Tier Goodput on 4x RTX 3090: PD Wins Strongly Under Strict Interactive TPOT SLOs",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "slo_goodput_4x3090.png"))
    plt.close(fig)


def plot_itl_cdf_and_xpyd(raw_dir: str, out_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)

    # Panel A: Per-token ITL CDF at high load from raw JSONLs
    curves = [
        ("x4_pd2p2d", "6", "4 GPU: 2P2D Hoststage (6 req/s)", C_BLUE, "-", 2.5),
        ("pd11_hs", "3", "2 GPU: 1P1D Hoststage (3 req/s)", C_GREEN, "--", 2.2),
        ("x4_coloc_mixed512", "6", "4 GPU: Coloc x4 mixed512 (6 req/s)", C_ORANGE, "-", 2.3),
        ("c2_default", "3", "2 GPU: Coloc x2 default (3 req/s)", C_RED, "-", 2.2),
    ]
    for setup, rate, label, color, ls, lw in curves:
        vals = load_itls_ms(raw_dir, setup, rate)
        if len(vals) == 0:
            continue
        # Subsample quantiles smoothly for crisp CDF plotting
        qs = np.concatenate([np.linspace(0, 0.95, 250), np.linspace(0.95, 0.999, 250)])
        xs = np.quantile(vals, qs)
        p99 = float(np.percentile(vals, 99))
        ax1.plot(xs, qs * 100, color=color, ls=ls, lw=lw, label=f"{label}  [p99={p99:.0f} ms]")

    ax1.axhline(99, color=C_GRAY, ls=":", lw=1.1)
    ax1.text(11.5, 99.4, "P99", fontsize=8.5, color=C_DARK, fontweight="bold")
    ax1.axvline(30, color=C_DARK, ls="--", lw=1.0, alpha=0.55)
    ax1.text(31.5, 18, "30 ms", fontsize=8.5, color=C_DARK, rotation=90)

    ax1.set_xscale("log")
    ax1.set_xlim(10, 900)
    ax1.set_ylim(0, 101.5)
    ax1.set_xticks([10, 20, 30, 50, 100, 200, 500])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Decode Inter-Token Latency (ms, log scale)")
    ax1.set_ylabel("Cumulative Percentile (%)")
    ax1.set_title("(a) Decode ITL CDF Under High Load (Raw Per-Token Data)")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Panel B: 4-GPU xPyD ratio trade-off at 4.7 req/s (Goodput TPOT<=20 vs TPOT<=30 + ITL p99)
    configs = [
        ("x4_coloc_mixed512", "Coloc x4\n(mixed512)"),
        ("x4_pd1p3d", "1P3D\n(prefill-bound)"),
        ("x4_pd2p2d", "2P2D\n(balanced)"),
        ("x4_pd3p1d", "3P1D\n(decode-bound)"),
    ]
    bx = np.arange(len(configs))
    w = 0.34
    g20 = [load_goodput_tier(raw_dir, s, "4.7", 1000, 20)[0] for s, _ in configs]
    g30 = [load_goodput_tier(raw_dir, s, "4.7", 1000, 30)[0] for s, _ in configs]
    itl99 = [float(np.percentile(load_itls_ms(raw_dir, s, "4.7"), 99)) for s, _ in configs]

    b1 = ax2.bar(bx - w / 2, g20, width=w, color=C_BLUE, label="Goodput (TPOT ≤ 20 ms)")
    b2 = ax2.bar(bx + w / 2, g30, width=w, color="#93C5FD", edgecolor=C_BLUE, lw=0.8,
                 label="Goodput (TPOT ≤ 30 ms)")
    for b, v in zip(b1, g20):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=C_BLUE)
    for b, v in zip(b2, g30):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=8.3, color=C_DARK)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(bx, itl99, color=C_RED, marker="o", lw=2.2, ms=6.5, label="Decode ITL P99 (ms)", zorder=5)
    offsets = [(-22, 8), (0, 10), (0, -15), (-22, -15)]
    for i, (v, off) in enumerate(zip(itl99, offsets)):
        ax2_r.annotate(f"{v:.0f} ms", (bx[i], v), textcoords="offset points", xytext=off,
                       ha="center", fontsize=8.5, fontweight="bold", color=C_RED,
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl in configs], fontsize=9)
    ax2.set_ylabel("Goodput (req/s, TTFT ≤ 1 s, rate = 4.7)")
    ax2.set_ylim(0, 3.65)
    ax2_r.set_ylabel("Decode ITL P99 (ms)", color=C_RED)
    ax2_r.set_ylim(0, 138)
    ax2_r.tick_params(axis="y", colors=C_RED)
    ax2.set_title("(b) 4-GPU xPyD Ratio Balance & Tail Latency")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.9, columnspacing=0.9)

    fig.suptitle("Decode Tail Latency Isolation & 4-GPU xPyD Ratio Analysis (4x RTX 3090, Qwen3-4B)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "decode_itl_tail_cdf.png"))
    plt.close(fig)


def plot_hostfirst_5070(out_dir):
    """Fig 4: Host-First PD one-hop direct write bandwidth + chunked restore ITL spike (RTX 5070)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 128 MiB scattered transfer bandwidth (bench_hostfirst_direct.py on RTX 5070)
    labels = ["2 KiB\n(64K blks)", "4 KiB\n(32K blks)", "64 KiB\n(2K blks)", "128 KiB\n(1K blks)", "4 MiB\n(32 blks)"]
    slab_bw = [1.06, 1.92, 7.40, 8.13, 9.89]
    direct_bw = [11.82, 14.85, 14.50, 21.17, 36.54]
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, slab_bw, width=w, color=C_GRAY, label="2-Hop Host-Staged Slab (D2H→SHM→H2D)")
    b2 = ax1.bar(x + w / 2, direct_bw, width=w, color=C_BLUE, label="One-Hop Direct Write (P GPU → D Shared Host Pool)")
    ax1.axhline(38.9, color=C_ORANGE, ls="--", lw=1.3, label="RTX 5070 PCIe D2H Ceiling (38.9 GB/s)")

    for b, v in zip(b1, slab_bw):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v, vs in zip(b2, direct_bw, slab_bw):
        y_off = 3.2 if v > 35 else 0.7
        ax1.text(b.get_x() + b.get_width() / 2, v + y_off, f"{v:.2f}\n({v/vs:.1f}x)",
                 ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Effective Bandwidth (GB/s, 128 MiB payload)")
    ax1.set_ylim(0, 48.0)
    ax1.set_title("(a) One-Hop Direct Write vs 2-Hop Slab (Scattered Blocks)")
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Active-decode ITL during 8192-tok Host-First restore (live 1P1D Qwen3-0.6B, 5070)
    modes = ["One-Shot Restore\n(chunk = 0)", "Bounded Chunked\n(chunk = 1024)"]
    p50_ms = [3.56, 3.68]
    max_ms = [23.31, 15.31]
    bx = np.arange(len(modes))
    w2 = 0.32

    m1 = ax2.bar(bx - w2 / 2, p50_ms, width=w2, color="#93C5FD", edgecolor=C_BLUE, lw=0.8, label="Active Decode ITL p50 (ms)")
    m2 = ax2.bar(bx + w2 / 2, max_ms, width=w2, color=C_RED, alpha=0.85, label="Active Decode ITL Max Spike (ms)")

    for b, v in zip(m1, p50_ms):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(m2, max_ms):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f} ms", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=C_RED)

    ax2.annotate("-34.3% max ITL spike\n(live 1P1D, 8192-tok restore)",
                 xy=(1 + w2 / 2, 17.4), xytext=(0.48, 22.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3),
                 fontsize=8.3, fontweight="bold", color=C_GREEN,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_GREEN, lw=0.7))

    ax2.set_xticks(bx)
    ax2.set_xticklabels(modes, fontsize=9)
    ax2.set_ylabel("Active Decode ITL (ms)")
    ax2.set_ylim(0, 32.0)
    ax2.set_title("(b) 8192-Tok Host Restore ITL Spike (Live 1P1D)")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Host-First PD on SGLang main: One-Hop Direct Write & Bounded Chunked Restore (RTX 5070)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "hostfirst_direct_write_5070.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/home/yanf-wu/oss-check/rental_results2/results")
    ap.add_argument("--out-dir", default="docs/figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    setup_style()
    plot_kv_transfer(a.out_dir)
    plot_slo_goodput(a.raw_dir, a.out_dir)
    plot_itl_cdf_and_xpyd(a.raw_dir, a.out_dir)
    plot_hostfirst_5070(a.out_dir)
    print(f"Wrote 4 figures to {a.out_dir}")


if __name__ == "__main__":
    main()
