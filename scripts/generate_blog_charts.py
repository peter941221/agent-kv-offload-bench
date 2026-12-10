"""Generate hardcore systems-engineering JetBrains Mono figures for the blog."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


BG = "#FFFFFF"
LANE_BG = "#F8FAFC"
INK = "#0F172A"
SLATE = "#475569"
MUTED = "#64748B"
LINE = "#E2E8F0"
GRID = "#F1F5F9"
RED = "#DC2626"
AMBER = "#D97706"
BLUE = "#2563EB"
TEAL = "#0D9488"
FONT = "JetBrainsMonoNL NFM"


def configure_style():
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": [FONT, "DejaVu Sans Mono", "monospace"],
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "agent-kv-offload-bench",
    })


def add_header(fig, kicker, title, subtitle):
    fig.text(0.05, 0.940, kicker, fontsize=8.0, fontweight="bold", color=MUTED)
    fig.text(0.05, 0.893, title, fontsize=13.2, fontweight="bold", color=INK)
    fig.text(0.05, 0.854, subtitle, fontsize=8.2, color=SLATE)
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.828, 0.828], color=INK, linewidth=1.0, transform=fig.transFigure))


def add_footer(fig, source_text):
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.064, 0.064], color=LINE, linewidth=0.75, transform=fig.transFigure))
    fig.text(0.05, 0.030, source_text, fontsize=7.2, color=MUTED)


def save_figure(fig, out_dir, stem):
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    svg = out_dir / f"{stem}.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def extract_swimlane(cursor, win_lo=-25.0, win_hi=315.0):
    """Extract Host API, H2D memcpy, and compute kernel bursts from Nsight SQLite."""
    hs, he, _ = cursor.execute(
        "SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY bytes DESC LIMIT 1"
    ).fetchone()
    api = cursor.execute(
        """
        SELECT (r.start - ?) / 1e6, (r.end - ?) / 1e6
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON m.correlationId = r.correlationId
        WHERE m.copyKind = 1
        ORDER BY m.bytes DESC LIMIT 1
        """,
        (hs, hs),
    ).fetchone()
    ks = cursor.execute(
        """
        SELECT (k.start - ?) / 1e6, (k.end - ?) / 1e6, k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        WHERE (k.end - ?) / 1e6 >= ? AND (k.start - ?) / 1e6 <= ?
        ORDER BY k.start
        """,
        (hs, hs, hs, win_lo, hs, win_hi),
    ).fetchall()
    bursts = []
    for s, e, st in ks:
        if (e - s) < 0.05:
            continue
        if not bursts or s - bursts[-1][1] > 0.35 or st != bursts[-1][2]:
            bursts.append([max(s, win_lo), min(e, win_hi), st])
        else:
            bursts[-1][1] = min(max(bursts[-1][1], e), win_hi)
    return {
        "h2d": (0.0, (he - hs) / 1e6),
        "api": (max(api[0], win_lo), min(api[1], win_hi)),
        "compute": [(s, e) for s, e, _ in bursts],
    }


def make_fig1(out_dir, data):
    """Fig 01: Real Nsight Systems swimlanes (Pageable 006 vs Pinned 022) + 4-path summary."""
    sw_pg = data["swimlanes"]["006"]
    sw_pin = data["swimlanes"]["022"]
    durations = data["copy_duration_ms"]

    fig = plt.figure(figsize=(12.0, 6.7))
    add_header(
        fig,
        "01 / NSIGHT SYSTEMS EXECUTION TRACE (CUDA CUPTI + RUNTIME)",
        "KV reload and model compute ran in separate windows in these traces",
        "Real Nsight SQLite timelines aligned to H2D start (t = 0 ms) | FP8 2.36 GB reload during active 32K Decode",
    )

    # Top: Nsight Swimlanes (same x-axis -25..315 ms)
    ax_s = fig.add_axes([0.21, 0.42, 0.74, 0.36])
    ax_s.set_xlim(-25, 315)
    ax_s.set_ylim(-0.6, 5.9)
    ax_s.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_s.axvline(0, color=MUTED, linestyle="--", linewidth=0.8, zorder=1)

    # Lane rows: 5,4,3 = Pageable (006); 2,1,0 = Pinned (022)
    for yy in [0, 1, 2, 3, 4, 5]:
        ax_s.axhspan(yy - 0.38, yy + 0.38, color=LANE_BG, zorder=0)
    ax_s.axhline(2.5, color=LINE, linewidth=1.0, zorder=1)

    def draw_seg(y, s, e, col, alpha=1.0):
        w = e - s
        ax_s.broken_barh([(s, w)], (y - 0.25, 0.50), facecolors=col, edgecolors="none", alpha=alpha, zorder=3)

    # Pageable 006
    draw_seg(5, *sw_pg["api"], SLATE, 0.80)
    draw_seg(4, *sw_pg["h2d"], AMBER, 0.95)
    for cs, ce in sw_pg["compute"]:
        draw_seg(3, cs, ce, INK, 0.90)
    ax_s.text(sw_pg["h2d"][1] + 4, 4.0, "279.2 ms (~8.5 GB/s)", va="center", fontsize=7.6, color=AMBER, fontweight="bold")
    ax_s.text(sw_pg["api"][1] + 4, 5.0, "279.4 ms host block", va="center", fontsize=7.5, color=SLATE)
    copy_start, copy_end = sw_pg["h2d"]
    ax_s.annotate("", xy=(copy_end, 3.0), xytext=(copy_start, 3.0),
                  arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0), zorder=4)
    ax_s.text((copy_start + copy_end) / 2, 3.16,
              f"{copy_end - copy_start:.1f} ms H2D with no captured kernel overlap",
              ha="center", va="bottom", fontsize=7.5, color=RED, fontweight="bold")

    # Pinned 022
    draw_seg(2, *sw_pin["api"], SLATE, 0.80)
    draw_seg(1, *sw_pin["h2d"], BLUE, 0.95)
    for cs, ce in sw_pin["compute"]:
        draw_seg(0, cs, ce, INK, 0.90)
    ax_s.text(sw_pin["api"][1] + 5, 2.0, "37.5 ms host cuMemcpyBatchAsync", va="center", fontsize=7.5, color=SLATE)
    ax_s.text(sw_pin["h2d"][1] + 5, 1.0, "42.9 ms (~55.0 GB/s)", va="center", fontsize=7.6, color=BLUE, fontweight="bold")
    ax_s.annotate(
        "Compute resumes +0.11 ms post-H2D\n(0.007 ms bookkeeping overlap)",
        xy=(43.2, 0.28), xytext=(155, 1.45),
        fontsize=7.4, color=INK, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.8, connectionstyle="angle,angleA=180,angleB=90,rad=4"),
        linespacing=1.3,
    )

    ax_s.set_yticks([0, 1, 2, 3, 4, 5])
    ax_s.set_yticklabels([
        "Pinned 022 | Compute (st 7)",
        "Pinned 022 | H2D DMA (st 33)",
        "Pinned 022 | Host API",
        "Page.  006 | Compute (st 7)",
        "Page.  006 | H2D DMA (st 29)",
        "Page.  006 | Host API",
    ], fontsize=7.8, color=INK)
    ax_s.set_xlabel("Time relative to H2D transfer start (ms)", fontsize=8.2, color=SLATE)
    ax_s.tick_params(axis="y", length=0, pad=6)
    ax_s.tick_params(axis="x", labelsize=7.8)
    ax_s.spines["left"].set_color(LINE)
    ax_s.set_title("Nsight Systems hardware/CPU swimlanes (identical 2.36 GB FP8 reload)", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=6)

    # Bottom: 4-path duration summary + microbenchmark baseline
    ax_b = fig.add_axes([0.21, 0.14, 0.74, 0.19])
    paths = [
        ("Pinned FP8 (022, alias)", durations["022"], BLUE, "42.9 ms | ~55 GB/s | overlap 0.007 ms"),
        ("LMCache BF16 (125 kernels)", 61.23, TEAL, "61.2 ms | NVTX 63.4 ms | overlap 0.000 ms"),
        ("Pageable FP8 (006)", durations["006"], AMBER, "279.2 ms | ~8.5 GB/s | overlap 0.000 ms"),
        ("Pageable BF16 (native-02)", durations["native-02"], RED, "920.4 ms | ~5.1 GB/s | overlap 0.000 ms"),
    ]
    yb = np.arange(len(paths))
    ax_b.barh(yb, [x[1] for x in paths], height=0.50, color=[x[2] for x in paths], zorder=3)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in paths], fontsize=7.8, color=INK)
    ax_b.set_xlim(0, 1520)
    ax_b.xaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax_b.tick_params(axis="y", length=0, pad=6)
    ax_b.tick_params(axis="x", labelsize=7.8)
    ax_b.spines["left"].set_color(LINE)
    ax_b.set_xlabel("GPU KV reload span (ms) across all four profiled paths", fontsize=8.1, color=SLATE)
    for idx, (_, v, c, note) in enumerate(paths):
        ax_b.text(v + 18, idx, note, va="center", fontsize=7.6, color=c if c in (RED, BLUE) else INK, fontweight="bold" if c in (RED, BLUE) else "normal")

    slowdown_pct = (data["gemv_concurrent_slowdown_ratio"] - 1.0) * 100.0
    ax_b.set_title(
        f"Four captured paths  |  Microbenchmark: co-submitted H2D+D2H increased GEMV time per operation by {slowdown_pct:.1f}%",
        loc="left", fontsize=8.2, fontweight="bold", color=SLATE, pad=5,
    )

    add_footer(
        fig,
        "source: overlap-wsl.md, wsl-pinned-memory.md, pcie-microbenchmark.md | plot data: trace-data.json",
    )
    save_figure(fig, out_dir, "fig1_nsys_serialization")


def load_aligned_itl(probe_dir):
    short = json.loads((probe_dir / "short_overlap.json").read_text(encoding="utf-8"))
    long_path = probe_dir / ("reload_a.json" if (probe_dir / "reload_a.json").exists() else "recompute_a.json")
    long_req = json.loads(long_path.read_text(encoding="utf-8"))

    t0 = short["started_unix_seconds"]
    arrivals = [t0 + ev["arrival_seconds"] for ev in short["token_events"]]
    long_start = long_req["started_unix_seconds"]
    itls = [v * 1000.0 for v in short["token_inter_arrival_seconds"]]
    anchor = next(i for i, t in enumerate(arrivals[1:]) if t >= long_start)
    return {"anchor": anchor, "intervals_ms": itls}


def make_fig2(out_dir, data):
    """Fig 02: Oscilloscope-clean Decode ITL traces with baseline reference & anomaly markers."""
    cases = [
        ("022", "Pinned Reload (WSL alias)", BLUE, "req: 0.380 s  |  spikes(>30ms): 1  |  p99: 19.4 ms"),
        ("006", "Pageable Reload (default)", AMBER, "req: 0.649 s  |  spikes(>30ms): 1  |  p99: 20.7 ms"),
        ("024", "Recompute Prefill (chunk=4096)", RED, "req: 4.204 s  |  spikes(>30ms): 8  |  p99: 419.1 ms"),
    ]

    fig = plt.figure(figsize=(11.8, 7.0))
    add_header(
        fig,
        "02 / CONCURRENT DECODE IMPACT (DUAL-32K FP8)",
        "One 56 ms token gap during pinned reload vs. eight 291-658 ms gaps during recompute",
        "Active 32K Decode inter-token latency (ITL, ms) aligned to the client start of the 2nd request | Markers show ITL > 30 ms",
    )

    axes = [
        fig.add_axes([0.085, 0.585, 0.865, 0.155]),
        fig.add_axes([0.085, 0.360, 0.865, 0.155]),
        fig.add_axes([0.085, 0.135, 0.865, 0.155]),
    ]

    for idx, (ax, (run, title, color, badge)) in enumerate(zip(axes, cases)):
        series = data["decode"][run]
        itls = np.array(series["intervals_ms"])
        rel_x = np.arange(len(itls)) - series["anchor"]
        mask = (rel_x >= -15) & (rel_x <= 55)
        x = rel_x[mask]
        y = itls[mask]

        ax.axhline(13.0, color=LINE, linestyle=":", linewidth=1.0, zorder=1)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=0.85, zorder=1)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.plot(x, y, color=color, linewidth=1.45, zorder=3)
        ax.fill_between(x, 13.0, np.maximum(y, 13.0), color=color, alpha=0.08, zorder=2)

        sp = y > 30.0
        ax.scatter(x[sp], y[sp], color=BG, edgecolor=color, s=26, linewidth=1.5, zorder=4)

        ax.set_xlim(-15, 55)
        ax.set_ylim(0, 760)
        ax.set_yticks([0, 250, 500, 750])
        ax.tick_params(axis="both", labelsize=7.9)
        ax.spines["left"].set_color(LINE)
        ax.spines["bottom"].set_color(INK if idx == 2 else LINE)
        if idx < 2:
            ax.set_xticklabels([])

        ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", color=color, pad=5)
        ax.set_title(badge, loc="right", fontsize=7.9, color=INK, pad=5)

        pk = np.argmax(y)
        if idx == 0:
            ax.annotate(f"single spike {y[pk]:.1f} ms", xy=(x[pk], y[pk]), xytext=(x[pk] + 4, 210),
                        fontsize=7.8, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
            ax.text(0.8, 560, "2nd 32K req starts (index 0)", fontsize=7.5, color=MUTED)
            ax.text(-14.2, 55, "baseline p50 ~13 ms", fontsize=7.2, color=MUTED)
        elif idx == 1:
            ax.annotate(f"single cliff {y[pk]:.1f} ms", xy=(x[pk], y[pk]), xytext=(x[pk] + 4, 410),
                        fontsize=7.8, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
        else:
            ax.annotate(f"peak gap {y[pk]:.1f} ms\n(eight consecutive gaps over 30 ms)",
                        xy=(x[pk], y[pk]), xytext=(14, 380),
                        fontsize=7.8, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
                        linespacing=1.35)

    axes[1].set_ylabel("Decode ITL (ms)", fontsize=8.4, color=SLATE, labelpad=8)
    axes[2].set_xlabel("Token index relative to 2nd 32K client request start", fontsize=8.4, color=SLATE, labelpad=6)

    add_footer(
        fig,
        "source: wsl-pinned-memory.md | one run per path | 022 and 024 use async_alias | both reloads differed from cold output",
    )
    save_figure(fig, out_dir, "fig2_decode_itl_spikes")


def make_fig3(out_dir):
    """Fig 03: N=4 & N=3 wall time + Queue/Prefill/Decode phase decomposition."""
    fig = plt.figure(figsize=(12.4, 6.3))
    add_header(
        fig,
        "03 / 3-4 AGENT CLOSED-LOOP REPLAY & PHASE BREAKDOWN",
        "Pageable offload lost at N=4, and FP8 fit two running requests",
        "6-turn fixed-input replay (32K -> 35.8K) | 5.25 GiB GPU KV (BF16: 38,224 tok, FP8: 76,448 tok)",
    )

    ax_l = fig.add_axes([0.175, 0.24, 0.23, 0.50])
    ax_m = fig.add_axes([0.465, 0.24, 0.19, 0.50])
    ax_r = fig.add_axes([0.755, 0.24, 0.20, 0.50])

    # Panel A: N=4 Wall time
    l_labels = [
        "FP8 GPU-only\nn=1 | max_run=2",
        "BF16 GPU-only\nn=2 | max_run=1",
        "LMCache 16G\nn=1 | 0 hits",
        "Native 16G\nn=2 | 406.7K hits",
    ]
    l_vals = [143.66, 198.85, 199.82, 270.81]
    l_cols = [BLUE, INK, MUTED, RED]
    l_x = [143.66 + 8, 206.61 + 10, 199.82 + 8, 286.54 + 10]
    l_notes = ["143.7 s (-28%)", "198.9 s\n[191.1, 206.6]", "199.8 s (miss)", "270.8 s (+36%)\n[255.1, 286.5]"]
    ax_l.barh(np.arange(4), l_vals, height=0.46, color=l_cols, zorder=3)
    ax_l.scatter([191.08, 206.61], [1, 1], color=BG, edgecolor=INK, s=24, linewidth=1.2, zorder=5)
    ax_l.scatter([255.07, 286.54], [3, 3], color=BG, edgecolor=RED, s=24, linewidth=1.2, zorder=5)
    ax_l.set_yticks(np.arange(4))
    ax_l.set_yticklabels(l_labels, fontsize=7.7, color=INK)
    ax_l.set_xlim(0, 445)
    ax_l.set_title("N=4 wall time (24 req)", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax_l.set_xlabel("Wall time (s)", fontsize=8.0, color=SLATE)
    ax_l.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_l.tick_params(axis="y", length=0, pad=5)
    ax_l.tick_params(axis="x", labelsize=7.6)
    for i, (lx, note, c) in enumerate(zip(l_x, l_notes, l_cols)):
        ax_l.text(lx, i, note, va="center", fontsize=7.4, color=c if c in (BLUE, RED) else INK,
                  fontweight="bold" if c in (BLUE, RED) else "normal", linespacing=1.25)

    # Panel B: N=4 Per-request server phase average (Queue / Prefill / Decode)
    # GPU mean (runs 001, 004): Queue (22.32+20.71)/2=21.52, Prefill (4.39+4.09)/2=4.24, Decode (4.22+3.87)/2=4.05
    # Native mean (runs 002, 003): Queue (30.44+27.06)/2=28.75, Prefill (7.66+6.32)/2=6.99, Decode (3.92+3.92)/2=3.92
    cats = ["Queue\navg", "Prefill\navg", "Decode\navg"]
    gpu_ph = [21.52, 4.24, 4.05]
    nat_ph = [28.75, 6.99, 3.92]
    xm = np.arange(len(cats))
    w = 0.34
    ax_m.bar(xm - w / 2, gpu_ph, width=w, color=INK, label="BF16 GPU-only", zorder=3)
    ax_m.bar(xm + w / 2, nat_ph, width=w, color=RED, label="BF16 Native 16G", zorder=3)
    ax_m.set_xticks(xm)
    ax_m.set_xticklabels(cats, fontsize=7.8, color=INK)
    ax_m.set_ylim(0, 36)
    ax_m.set_title("N=4 phase avg (s/req)", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax_m.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_m.tick_params(axis="y", labelsize=7.6)
    ax_m.legend(frameon=False, fontsize=7.2, loc="upper right")
    for i, (g, n) in enumerate(zip(gpu_ph, nat_ph)):
        ax_m.text(i - w / 2, g + 0.6, f"{g:.1f}", ha="center", fontsize=7.2, color=INK)
        ax_m.text(i + w / 2, n + 0.6, f"{n:.1f}", ha="center", fontsize=7.2, color=RED, fontweight="bold")

    # Panel C: N=3 Wall time
    r_labels = [
        "LMCache 16G\nn=1 | 473K hits",
        "FP8 GPU-only\nn=1 | max_run=2",
        "Native 16G\nn=2 | 473K hits",
        "BF16 GPU-only\nn=2 | max_run=1",
    ]
    r_vals = [84.46, 93.29, 131.02, 148.55]
    r_cols = [TEAL, BLUE, AMBER, INK]
    r_x = [84.46 + 5, 93.29 + 5, 139.94 + 7, 154.61 + 7]
    r_notes = ["84.5 s (bad QA)", "93.3 s (2x conc.)", "131.0 s\n[122.1, 139.9]", "148.6 s\n[142.5, 154.6]"]
    ax_r.barh(np.arange(4), r_vals, height=0.46, color=r_cols, zorder=3)
    ax_r.scatter([122.10, 139.94], [2, 2], color=BG, edgecolor=AMBER, s=24, linewidth=1.2, zorder=5)
    ax_r.scatter([142.49, 154.61], [3, 3], color=BG, edgecolor=INK, s=24, linewidth=1.2, zorder=5)
    ax_r.set_yticks(np.arange(4))
    ax_r.set_yticklabels(r_labels, fontsize=7.7, color=INK)
    ax_r.set_xlim(0, 265)
    ax_r.set_title("N=3 wall time (18 req)", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax_r.set_xlabel("Wall time (s)", fontsize=8.0, color=SLATE)
    ax_r.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_r.tick_params(axis="y", length=0, pad=5)
    ax_r.tick_params(axis="x", labelsize=7.6)
    for i, (rx, note, c) in enumerate(zip(r_x, r_notes, r_cols)):
        ax_r.text(rx, i, note, va="center", fontsize=7.4, color=c if c in (BLUE, TEAL) else INK,
                  fontweight="bold" if c in (BLUE, TEAL) else "normal", linespacing=1.25)

    fig.add_artist(plt.Line2D([0.05, 0.95], [0.132, 0.132], color=LINE, linewidth=0.75, transform=fig.transFigure))
    fig.text(
        0.05, 0.086,
        "N=4: Decode averaged 4.05 s vs. 3.92 s, while Native had longer Queue (+34%) and Prefill (+65%). Running counts are sampled.\n"
        "CAPACITY CLIFF (exploratory N=4): Shrinking CPU pool from 16 GiB to 12 GiB dropped external hits from 406,720 to 0 (~350 s -> ~536 s).",
        fontsize=7.6, color=SLATE, linespacing=1.45,
    )

    add_footer(
        fig,
        "source: docs/fixed-input-comparison.md, docs/multi-agent-explore.md (n4-paired-002, multi-arm-002, multi-arm-003); WSL 2 pageable Native",
    )
    save_figure(fig, out_dir, "fig3_multi_agent_capacity")


def make_fig4(out_dir):
    """Fig 04: LongBench v2 accuracy collapse, logprob tie-break drift, and gate matrix."""
    fig = plt.figure(figsize=(12.2, 6.2))
    add_header(
        fig,
        "04 / CORRECTNESS, DETERMINISM & LOGPROB MICRO-DRIFT",
        "Throughput without correctness: LMCache revisit accuracy & prefix output drift",
        "Left: LongBench v2 (n=6, 24K-32K tok, greedy A-D) | Top-right: logprob drift on GPU-only tok #2 | Bottom-right: 32K gate",
    )

    # Left: LongBench v2 dumbbell
    ax_l = fig.add_axes([0.145, 0.18, 0.255, 0.56])
    backends = ["LMCache\n(in-process)", "FP8 KV\n(GPU-only)", "Native\n(CPU offload)", "GPU-only\n(BF16 base)"]
    first_scores = [3, 3, 3, 3]
    revisit_scores = [0, 3, 3, 3]
    same_ans = ["2/6 same", "6/6 same", "6/6 same", "6/6 same"]

    y = np.arange(len(backends))
    for i, (f, r, sa) in enumerate(zip(first_scores, revisit_scores, same_ans)):
        if f != r:
            ax_l.plot([f, r], [i, i], color=RED, linewidth=2.4, zorder=2)
            ax_l.scatter([f], [i], color=BG, edgecolor=INK, s=75, linewidth=1.6, zorder=4)
            ax_l.scatter([r], [i], color=RED, edgecolor=RED, s=80, zorder=5)
            ax_l.text(1.5, i + 0.24, "3/6 -> 0/6 (collapse)", ha="center", fontsize=7.7, fontweight="bold", color=RED)
            ax_l.text(3.25, i, sa, va="center", fontsize=7.7, color=RED, fontweight="bold")
        else:
            ax_l.scatter([r], [i], color=BLUE if i == 1 else INK, s=75, zorder=4)
            ax_l.text(3.25, i, f"3/6 -> 3/6 ({sa})", va="center", fontsize=7.7, color=INK)

    ax_l.set_yticks(y)
    ax_l.set_yticklabels(backends, fontsize=7.9, color=INK)
    ax_l.set_xlim(-0.4, 6.2)
    ax_l.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_l.set_title("LongBench v2 correct (out of 6)", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax_l.set_xlabel("Correct answers (o initial  * revisit)", fontsize=7.8, color=SLATE)
    ax_l.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", labelsize=7.7)

    # Top-right: Logprob tie-break visualization (cache-gate.md)
    ax_lp = fig.add_axes([0.545, 0.56, 0.405, 0.18])
    ax_lp.set_title("GPU-only 32K token #2 logprob tie-break flip (cache-gate.md)", loc="left", fontsize=8.5, fontweight="bold", pad=8)
    ax_lp.scatter([-2.619], [1], color=INK, s=65, zorder=4)
    ax_lp.scatter([-2.744], [1], color=BG, edgecolor=MUTED, s=65, linewidth=1.4, zorder=4)
    ax_lp.plot([-2.744, -2.619], [1, 1], color=LINE, linewidth=1.8, zorder=2)
    ax_lp.text(-2.613, 1.0, "tok '5' (-2.619) wins", va="center", fontsize=7.3, color=INK, fontweight="bold")
    ax_lp.text(-2.750, 1.0, "tok '0' (-2.744)", va="center", ha="right", fontsize=7.1, color=MUTED)

    ax_lp.scatter([-2.636], [0], color=RED, s=65, zorder=4)
    ax_lp.text(-2.630, 0.0, "tok '0' ~ '5' (-2.636) -> flips '0'", va="center", fontsize=7.3, color=RED, fontweight="bold")

    ax_lp.set_yticks([0, 1])
    ax_lp.set_yticklabels(["Hot A (GPU hit)", "Cold A (miss)"], fontsize=7.7, color=INK)
    ax_lp.set_xlim(-2.88, -2.36)
    ax_lp.set_ylim(-0.55, 1.55)
    ax_lp.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_lp.tick_params(axis="y", length=0, pad=5)
    ax_lp.tick_params(axis="x", labelsize=7.4)
    ax_lp.spines["left"].set_color(LINE)
    ax_lp.set_xlabel("Candidate log-probability", fontsize=7.6, color=SLATE)

    # Bottom-right: 32K exact-match matrix
    ax_r = fig.add_axes([0.545, 0.14, 0.405, 0.30])
    ax_r.set_axis_off()
    ax_r.text(0.0, 1.02, "32K greedy 16-token exact match matrix", fontsize=8.6, fontweight="bold", color=INK, transform=ax_r.transAxes)

    rows = [
        ("Configuration", "Path", "Exact", "Observation"),
        ("GPU-only (default)", "GPU hit", "FAIL", "Different token #2 on cache hit"),
        ("Native (default)", "CPU load", "FAIL", "Pageable & Pinned diverge"),
        ("GPU-only (no APC)", "Recomp.", "PASS", "3/3 identical responses"),
        ("GPU-only (BatchInv)", "GPU hit", "PASS", "3/3 match (VLLM_BATCH_INVARIANT=1)"),
        ("Native (BatchInv)", "CPU load", "PASS", "Passes A->B->A gate check"),
        ("LMCache (BatchInv)", "CPU load", "FAIL", "55555e -> 844444 (unresolved)"),
    ]
    row_y = np.linspace(0.88, 0.06, len(rows))
    ax_r.add_artist(plt.Line2D([0, 1], [0.96, 0.96], color=INK, linewidth=1.0, transform=ax_r.transAxes))
    for idx, (c1, c2, c3, c4) in enumerate(rows):
        yy = row_y[idx]
        if idx == 0:
            ax_r.add_artist(plt.Line2D([0, 1], [yy - 0.055, yy - 0.055], color=INK, linewidth=0.8, transform=ax_r.transAxes))
            col_status = INK
        else:
            ax_r.add_artist(plt.Line2D([0, 1], [yy - 0.055, yy - 0.055], color=LINE, linewidth=0.55, transform=ax_r.transAxes))
            col_status = RED if c3 == "FAIL" else BLUE
        ax_r.text(0.005, yy, c1, fontsize=7.4, fontweight="bold" if idx == 0 else "normal", color=INK, transform=ax_r.transAxes)
        ax_r.text(0.35, yy, c2, fontsize=7.4, fontweight="bold" if idx == 0 else "normal", color=SLATE, transform=ax_r.transAxes)
        ax_r.text(0.49, yy, c3, fontsize=7.4, fontweight="bold", color=col_status, transform=ax_r.transAxes)
        ax_r.text(0.59, yy, c4, fontsize=7.2, fontweight="bold" if idx == 0 else "normal", color=SLATE, transform=ax_r.transAxes)

    add_footer(
        fig,
        "source: docs/fixed-input-comparison.md (results/multi-arm-003 LongBench v2, n=6), docs/consistency-capacity.md, docs/cache-gate.md",
    )
    save_figure(fig, out_dir, "fig4_quality_engineering_pitfalls")


def export_part2(results_dir):
    overlap = results_dir / "exp-002-cudagraph-001"
    traces = {}
    for label, arm in (("eager", "eager-pinned"), ("graph", "pinned")):
        folder = overlap / arm
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        path = folder / "nsys" / "overlap.sqlite"
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            start, end, device, context, pid, correlation = db.execute(
                "SELECT start,end,deviceId,contextId,globalPid,correlationId "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY bytes DESC LIMIT 1"
            ).fetchone()
            api = db.execute(
                "SELECT a.start,a.end FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s "
                "ON s.id=a.nameId WHERE a.correlationId=? AND (a.globalTid >> 24)=? "
                "AND s.value='cuMemcpyBatchAsync'", (correlation, pid >> 24)
            ).fetchone()
            lanes = {"host": [[(t-start)/1e6 for t in api]], "copy": [[0, (end-start)/1e6]]}
            for key, table in (("kernels", "KERNEL"), ("graphs", "GRAPH_TRACE")):
                lanes[key] = []
                if key == "graphs" and label == "eager":
                    continue
                ranges = db.execute(
                    f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} "
                    "WHERE deviceId=? AND contextId=? AND globalPid=? AND start<? AND end>? "
                    "ORDER BY start", (device, context, pid, end+10_000_000, start-10_000_000)
                )
                for lo, hi in ranges:
                    lo, hi = (lo-start)/1e6, (hi-start)/1e6
                    if lanes[key] and lo <= lanes[key][-1][1]:
                        lanes[key][-1][1] = max(hi, lanes[key][-1][1])
                    else:
                        lanes[key].append([lo, hi])
        probe = json.loads((folder / "probe" / "summary.json").read_text(encoding="utf-8"))
        traces[label] = {
            "lanes": lanes, "kernel_overlap_ms": audit["kernel_overlap_ms"],
            "graph_overlap_ms": audit["graph_gpu_overlap_ms"],
            "event_gap": audit["event_gap"], "event_sizes": audit["event_sizes"],
            "baseline_p50_ms": [1000*r["p50"] for r in probe["short_baseline_intervals"]],
            "revisit_seconds": probe["long_elapsed_seconds"],
        }
    summary = json.loads((results_dir / "exp-003-001" / "summary.json").read_text(encoding="utf-8"))
    return {"overlap": traces, "replays": {key: row for key, row in summary.items()
                                          if row["arm"] != "reference"}}


# The editorial style is scoped to Part 2 so Figures 01–04 remain unchanged.
EDITORIAL_BG = "#FAFAF8"
BASELINE = "#334155"
ORANGE = "#EA580C"
MONO = "DejaVu Sans Mono"


def editorial_header(fig, kicker, title, subtitle):
    fig.patch.set_facecolor(EDITORIAL_BG)
    fig.text(.05, .955, kicker, fontfamily=MONO, fontsize=9, fontweight="bold", color=TEAL, va="top")
    fig.text(.05, .897, title, fontfamily="DejaVu Sans", fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(.05, .839, subtitle, fontfamily="DejaVu Sans", fontsize=11, color=SLATE, va="top")


def editorial_footer(fig, lines):
    fig.add_artist(plt.Line2D([.05, .95], [.075, .075], color=LINE, linewidth=.8, transform=fig.transFigure))
    fig.text(.05, .058, lines, fontfamily="DejaVu Sans", fontsize=8.4, color=SLATE, va="top", linespacing=1.35)


def editorial_axes(ax):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(LINE)
        spine.set_linewidth(.7)
    ax.tick_params(colors=SLATE, labelsize=9, length=0, pad=5)
    ax.set_axisbelow(True)


def make_fig5(out_dir, data):
    fig = plt.figure(figsize=(12.8, 8))
    editorial_header(fig, "FIGURE 05 · MATCHED BUILD", "Copies and compute overlap, even without CUDA Graph",
                     "RTX 5090 / WSL 2  |  #61054  |  2.36 GB H2D  |  one capture per mode")
    traces = data["overlap"]
    earliest_call = min(row["lanes"]["host"][0][0] for row in traces.values())
    for i, (key, title) in enumerate((("eager", "Eager"), ("graph", "CUDA Graph"))):
        row = traces[key]
        ax = fig.add_axes([.18, .605-i*.217, .76, .135])
        editorial_axes(ax)
        copy_end = row["lanes"]["copy"][0][1]
        ax.axvspan(0, copy_end, color=BLUE if key == "eager" else TEAL, alpha=.09, zorder=0)
        for y, name, color in ((3, "host", BASELINE), (2, "copy", BLUE),
                               (1, "graphs", ORANGE), (0, "kernels", TEAL)):
            ax.broken_barh([(lo, hi-lo) for lo, hi in row["lanes"][name]],
                           (y-.24, .48), facecolors=color, zorder=3)
        overlap = (f'{row["kernel_overlap_ms"]:.2f} ms individual kernel overlap' if key == "eager"
                   else f'{row["graph_overlap_ms"]:.2f} ms graph interval overlap  ·  '
                        f'{row["kernel_overlap_ms"]:.2f} ms individual kernel overlap')
        ax.set_title(f"{title}   |   {overlap}", loc="left", fontsize=10.5,
                     fontweight="bold", color=INK, pad=7)
        ax.text(4, 1 if key == "eager" else 3,
                f'{row["kernel_overlap_ms"]:.2f} ms kernel overlap' if key == "eager"
                else f'{row["graph_overlap_ms"]:.2f} ms graph overlap',
                fontsize=8.5, fontweight="bold", color=TEAL if key == "eager" else ORANGE,
                va="center")
        ax.set(yticks=[0, 1, 2, 3], yticklabels=["GPU kernels", "GPU graph", "H2D", "Host API"],
               xlim=(min(-8, earliest_call-1), 55), ylim=(-.5, 3.5))
        ax.grid(axis="x", color=GRID, linewidth=.8)
        if i == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time relative to H2D start (ms)", fontsize=9, color=SLATE, labelpad=4)

    ax = fig.add_axes([.18, .139, .76, .16])
    editorial_axes(ax)
    ax.set_title("Client intervals: solo ITL and observed event gaps", loc="left", fontsize=10.5,
                 fontweight="bold", color=INK, pad=8)
    for y, (key, color) in enumerate((("graph", BLUE), ("eager", TEAL))):
        row = traces[key]
        baselines = row["baseline_p50_ms"]
        p99, maximum = row["event_gap"]["p99_ms"], row["event_gap"]["max_ms"]
        ax.plot([min(baselines), maximum], [y, y], color=LINE, lw=1.6, zorder=1)
        ax.scatter(baselines, [y, y], marker="o", s=34, color=color, zorder=3)
        ax.scatter([p99], [y], marker="D", s=35, color=ORANGE, zorder=4)
        ax.scatter([maximum], [y], marker="s", s=40, color=BASELINE, zorder=4)
        # Two independent baseline measurements are close together: list both above the marker.
        ax.annotate(' / '.join(f'{v:.1f}' for v in baselines) + ' ms', (np.mean(baselines), y),
                    xytext=(-5, 12), textcoords="offset points", ha="right", fontsize=8.5,
                    fontfamily=MONO, color=color)
        ax.annotate(f'{p99:.1f} ms', (p99, y), xytext=(-5, 12), textcoords="offset points",
                    ha="right", fontsize=8.5, fontfamily=MONO, color=ORANGE)
        suffix = "  (2-token coalesced)" if key == "graph" else ""
        ax.annotate(f'{maximum:.1f} ms{suffix}', (maximum, y),
                    xytext=((-3 if key == "graph" else 4), 12), textcoords="offset points",
                    ha="right" if key == "graph" else "left", fontsize=8.5, fontfamily=MONO, color=BASELINE)
    ax.set(yticks=[0, 1], yticklabels=["CUDA Graph", "Eager"], xlim=(0, 92), ylim=(-.42, 1.55),
           xlabel="Client interval (ms)    ● solo ITL p50 (two runs)    ◆ event p99    ■ event max")
    ax.xaxis.label.set_fontsize(9)
    ax.xaxis.label.set_color(SLATE)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    editorial_footer(fig, "CUDA Graph had one two-token event. Graph intervals may include idle gaps.\n"
                          "Solo p50 values are separate baselines; event gaps are not always per-token latencies.")
    save_figure(fig, out_dir, "fig5_eager_cuda_graph_overlap")


def make_fig6(out_dir, data):
    fig = plt.figure(figsize=(13.5, 6.8))
    editorial_header(fig, "FIGURE 06 · CONCURRENCY", "Pinned Native pulls ahead when GPU KV is oversubscribed",
                     "Fixed six-turn replay  |  5.25 GiB FP8 GPU KV  |  Native 24 GiB CPU KV  |  two runs per arm")
    ns = np.array([2, 4, 6, 8])
    for left, metric, title in ((.075, "tokens_per_s", "Output tokens / s"),
                                (.565, "wall_s", "Wall time (s)")):
        ax = fig.add_axes([left, .235, .37, .46])
        editorial_axes(ax)
        vals = {}
        for arm, color in (("gpu", BASELINE), ("pinned", TEAL)):
            values = [[r[metric] for r in data["replays"].values()
                       if r["arm"] == arm and r["n"] == n] for n in ns]
            vals[arm] = np.array([np.mean(v) for v in values])
            for n, points in zip(ns, values):
                ax.scatter([n-.04, n+.04], points, facecolors="white", edgecolors=color,
                           alpha=.45, s=30, linewidth=.8, zorder=2)
            ax.plot(ns, vals[arm], "o-", color=color, lw=2.4, ms=5, zorder=3)
        ax.fill_between(ns[1:], vals["gpu"][1:], vals["pinned"][1:], color=TEAL, alpha=.13, zorder=1)
        ax.axvline(3, color="#CBD5E1", linestyle="--", linewidth=1)
        ax.set(xticks=ns, xlim=(1.65, 9.9), xlabel="Concurrent agents", title=title)
        ax.title.set_fontsize(12)
        ax.title.set_fontweight("bold")
        ax.title.set_color(INK)
        ax.title.set_position((0, 1.02))
        ax.title.set_horizontalalignment("left")
        ax.xaxis.label.set_color(SLATE)
        ax.xaxis.label.set_fontsize(10)
        ax.grid(axis="y", color=GRID, linewidth=.9)
        ax.text(.01, 1.13, "GPU KV fits 2 agents", transform=ax.transAxes, fontsize=9, color=SLATE)
        ax.text(.43, 1.13, "Oversubscribed: observed N ≥ 4", transform=ax.transAxes, fontsize=9, color=TEAL)
        ax.text(8.15, vals["gpu"][-1], "GPU-only", color=BASELINE, fontsize=9, va="center")
        ax.text(8.15, vals["pinned"][-1], "Pinned Native", color=TEAL, fontsize=9, va="center")
        if metric == "tokens_per_s":
            ax.set_ylim(0, 125)
            for arm, idx, dy in (("gpu", 0, 8), ("pinned", 1, 7), ("pinned", 3, 7), ("gpu", 3, -12)):
                ax.annotate(f'{vals[arm][idx]:.1f}', (ns[idx], vals[arm][idx]), xytext=(0,dy),
                            textcoords="offset points", ha="center", fontsize=9, fontfamily=MONO,
                            color=BASELINE if arm == "gpu" else TEAL)
            badge = f'~{np.mean(vals["pinned"][1:] / vals["gpu"][1:]):.1f}× throughput'
            ax.text(5.35, 68, badge, ha="center", color=TEAL, fontsize=11, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=.45", fc="#CCFBF1", ec="none"))
        else:
            ax.set_ylim(0, 330)
            for arm, idx, dx, dy in (("gpu", 0, 0, 9), ("gpu", 1, 0, 9), ("pinned", 1, 0, -15),
                                     ("gpu", 3, 0, 9), ("pinned", 3, 0, -15)):
                ax.annotate(f'{vals[arm][idx]:.1f}s', (ns[idx], vals[arm][idx]), xytext=(dx,dy),
                            textcoords="offset points", ha="center", fontsize=9, fontfamily=MONO,
                            color=BASELINE if arm == "gpu" else TEAL)
            reduction = (1 - vals["pinned"][-1] / vals["gpu"][-1]) * 100
            ax.text(5.8, 215, f'-{reduction:.0f}% wall time', ha="center", color=TEAL, fontsize=11,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=.45", fc="#CCFBF1", ec="none"))
    editorial_footer(fig, "Lines: two-run means; hollow points: individual replays. N=3 was not tested.\n"
                          "At N=8, GPU-only vs Native outputs matched token-for-token in 30/48 requests in each pair.")
    save_figure(fig, out_dir, "fig6_agent_concurrency_crossover")


def make_fig7(out_dir, data):
    fig = plt.figure(figsize=(12.8, 8))
    editorial_header(fig, "FIGURE 07 · CAPACITY × ADMISSION", "The CPU cache working-set cliff at eight agents",
                     "Same trace and GPU capacity  |  one run per cell  |  wall time and external-hit tokens")
    rows = sorted((r for r in data["replays"].values() if r["arm"] == "policy"),
                  key=lambda r: (r["cpu_gib"], r["threshold"]))
    reference = rows[0]["wall_s"]
    regression = (rows[3]["wall_s"] / rows[2]["wall_s"] - 1) * 100
    badges = [(RED, "#FEE2E2", "THRASHING · 0 EXTERNAL HITS"),
              (AMBER, "#FEF3C7", "STILL 0 EXTERNAL HITS"),
              (TEAL, "#CCFBF1", f'BEST · {reference/rows[2]["wall_s"]:.1f}× VS 10 GiB'),
              (ORANGE, "#FFEDD5", f'REGRESSION · +{regression:.1f}%')]
    for i, row in enumerate(rows):
        x, y = .05+(i%2)*.46, .478-(i//2)*.305
        color, tint, badge = badges[i]
        ax = fig.add_axes([x, y, .44, .27])
        editorial_axes(ax)
        ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
        if i == 2:
            for spine in ax.spines.values():
                spine.set_color(TEAL)
                spine.set_linewidth(1.2)
        ax.add_patch(mpatches.Rectangle((0, .977), 1, .023, transform=ax.transAxes, color=color, linewidth=0))
        ax.text(.035, .88, f'{row["cpu_gib"]} GiB  /  threshold={row["threshold"]}',
                fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.text(.965, .88, badge, ha="right", va="center", fontsize=8, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=.35", fc=tint, ec="none"))
        ax.text(.035, .61, f'{row["wall_s"]:.2f} s', fontfamily=MONO, fontsize=22,
                fontweight="bold", color=color if i == 2 else INK, va="center")
        ax.text(.965, .61, "WALL TIME", fontsize=9, color=MUTED, va="center", ha="right")
        ax.add_patch(mpatches.Rectangle((.035, .455), .93, .055, color=GRID, lw=0))
        ax.add_patch(mpatches.Rectangle((.035, .455), .93 * row["wall_s"] / reference, .055, color=color, lw=0))
        m = row["metrics"]
        ax.text(.035, .32, f'{m["external_hits"]["delta"]:,.0f} external-hit tokens', fontsize=10.5,
                fontfamily=MONO, fontweight="bold", color=color, va="center")
        def gb(key):
            value = m[key]["delta"]
            if value is not None:
                return f"{value/1e9:.2f} GB"
            value = m[key]["after"]
            return f"{value/1e9:.2f} GB*" if value is not None else "unreported"
        ax.text(.035, .13, f'D2H {gb("d2h_bytes")}   /   H2D {gb("h2d_bytes")}',
                fontsize=9.5, fontfamily=MONO, color=SLATE, va="center")
    editorial_footer(fig, "* Counter first exported during replay; initial value and measured delta are unknown. GB is decimal.\n"
                          "At 24 GiB, threshold 2 increased wall time 25.4%. Best comparison: 10 GiB, threshold 0; one run per cell.")
    save_figure(fig, out_dir, "fig7_cpu_cache_policy_matrix")


def export_trace_data(results_dir, data_path):
    pageable = results_dir / "pinned-wsl-20261205-006" / "long-trace"
    pinned = results_dir / "pinned-wsl-investigation-022" / "long-trace"
    recompute = results_dir / "pinned-wsl-investigation-024" / "long-trace"
    sources = {"006": pageable, "022": pinned}
    swimlanes = {}
    for run, source in sources.items():
        database = source / "nsys" / "overlap.sqlite"
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            swimlanes[run] = extract_swimlane(connection.cursor())
    copies = {**sources, "native-02": results_dir / "nsys-overlap-native-02"}
    durations = {}
    for run, source in copies.items():
        analysis = json.loads((source / "overlap-analysis.json").read_text(encoding="utf-8"))
        durations[run] = analysis["copies"][0]["duration_ms"]
    pcie = json.loads((results_dir / "pcie-wsl.json").read_text(encoding="utf-8"))
    data = {
        "swimlanes": swimlanes,
        "copy_duration_ms": durations,
        "gemv_concurrent_slowdown_ratio": pcie["gemv_concurrent_slowdown_ratio"],
        "decode": {run: load_aligned_itl(source / "probe")
                   for run, source in {**sources, "024": recompute}.items()},
        "part2": export_part2(results_dir),
    }
    data_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-trace-data", type=Path, metavar="RESULTS_DIR",
                        help="refresh the bundled plot data from the original capture tree")
    args = parser.parse_args()
    configure_style()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "trace-data.json"
    if args.export_trace_data is not None:
        export_trace_data(args.export_trace_data, data_path)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    make_fig1(out_dir, data)
    make_fig2(out_dir, data)
    make_fig3(out_dir)
    make_fig4(out_dir)
    with mpl.rc_context({"font.family": "DejaVu Sans", "savefig.facecolor": EDITORIAL_BG}):
        make_fig5(out_dir, data["part2"])
        make_fig6(out_dir, data["part2"])
        make_fig7(out_dir, data["part2"])
    print(f"Generated 7 charts in {out_dir}")


if __name__ == "__main__":
    main()
