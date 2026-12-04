"""Generate English JetBrains Mono figures for the WSL2 RTX 5090 KV offload blog."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# Clean community systems-engineering palette (light canvas, crisp ink, zero fluff)
BG = "#FFFFFF"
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
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "path",
    })


def add_header(fig, kicker, title, subtitle):
    fig.text(0.05, 0.935, kicker, fontsize=8.0, fontweight="bold", color=MUTED)
    fig.text(0.05, 0.888, title, fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.05, 0.848, subtitle, fontsize=8.4, color=SLATE)
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.822, 0.822], color=INK, linewidth=1.0, transform=fig.transFigure))


def add_footer(fig, source_text):
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.068, 0.068], color=LINE, linewidth=0.8, transform=fig.transFigure))
    fig.text(0.05, 0.033, source_text, fontsize=7.4, color=MUTED)


def save_figure(fig, out_dir, stem):
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


def make_fig1(out_dir, root):
    """Fig 01: Nsight Systems H2D transfer duration & zero real Decode overlap."""
    p_bf16 = json.loads((root / "results/nsys-overlap-native-02/overlap-analysis.json").read_text(encoding="utf-8"))
    p_fp8_pg = json.loads((root / "results/pinned-wsl-20261205-006/long-trace/overlap-analysis.json").read_text(encoding="utf-8"))
    p_fp8_pin = json.loads((root / "results/pinned-wsl-investigation-022/long-trace/overlap-analysis.json").read_text(encoding="utf-8"))
    pcie = json.loads((root / "results/pcie-wsl.json").read_text(encoding="utf-8"))

    bf16_ms = p_bf16["copies"][0]["duration_ms"]
    fp8_pg_ms = p_fp8_pg["copies"][0]["duration_ms"]
    fp8_pin_ms = p_fp8_pin["copies"][0]["duration_ms"]
    lmcache_ms = 61.23  # 125 load_and_reshape_multi_layer_kernel span

    fig = plt.figure(figsize=(11.6, 5.8))
    add_header(
        fig,
        "01 / NSIGHT SYSTEMS TIMELINE",
        "H2D KV reload does not contend with Decode; it serializes it",
        "RTX 5090 (WSL 2) | Qwen3-8B | 32K reload concurrent with Decode | Same-context kernel overlap",
    )

    ax = fig.add_axes([0.27, 0.25, 0.68, 0.51])
    labels = [
        "Native Pinned (WSL alias)\nFP8  | 2.36 GB | ~55 GB/s",
        "LMCache (in-process)\nBF16 | 125 custom kernels",
        "Native Pageable (default)\nFP8  | 2.36 GB | ~8.5 GB/s",
        "Native Pageable (default)\nBF16 | 4.68 GB | ~5.1 GB/s",
    ]
    values = [fp8_pin_ms, lmcache_ms, fp8_pg_ms, bf16_ms]
    colors = [BLUE, SLATE, AMBER, RED]
    notes = [
        f"{fp8_pin_ms:5.1f} ms   overlap: 0.007 ms (2 bookkeeping kernels)",
        f"{lmcache_ms:5.1f} ms   overlap: 0.000 ms (63.4 ms NVTX retrieve)",
        f"{fp8_pg_ms:5.1f} ms   overlap: 0.000 ms",
        f"{bf16_ms:5.1f} ms   overlap: 0.000 ms\n           (cuMemcpyBatchAsync blocked until end)",
    ]

    y = np.arange(len(labels))
    bars = ax.barh(y, values, height=0.46, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color=INK)
    ax.set_xlim(0, 1580)
    ax.set_xlabel("GPU KV transfer window (ms)", fontsize=8.5, color=SLATE, labelpad=6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=8.0)

    for bar, note, val, col in zip(bars, notes, values, colors):
        ax.text(
            val + 18,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if col in (RED, BLUE) else "normal",
            color=col if col in (RED, BLUE) else INK,
            linespacing=1.3,
        )

    standalone_gemv = pcie["median_operations_per_second"]["gemv"]["gemv"]
    concurrent_gemv = pcie["median_operations_per_second"]["concurrent"]["gemv"]
    slowdown_pct = (pcie["gemv_concurrent_slowdown_ratio"] - 1.0) * 100.0
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.145, 0.145], color=LINE, linewidth=0.8, transform=fig.transFigure))
    fig.text(
        0.05, 0.092,
        f"MICROBENCHMARK CONTROL (pcie-wsl.json): 64 MiB pinned H2D+D2H concurrent with FP16 GEMV on separate streams\n"
        f"slows GEMV by only {slowdown_pct:.1f}% ({standalone_gemv:,.0f} -> {concurrent_gemv:,.0f} ops/s). Hardware bandwidth is not the stall; vLLM V1 serialization is.",
        fontsize=7.9, color=SLATE, linespacing=1.45,
    )

    add_footer(
        fig,
        "source: results/nsys-overlap-native-02, results/nsys-overlap-lmcache-01, results/pinned-wsl-20261205-006, results/pinned-wsl-investigation-022, results/pcie-wsl.json",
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
    rel_x = np.arange(len(itls)) - anchor
    return rel_x, np.array(itls)


def make_fig2(out_dir, root):
    """Fig 02: Token-by-token ITL comparison across Pinned Reload, Pageable Reload, Recompute."""
    cases = [
        ("Pinned Reload (022, WSL alias)", root / "results/pinned-wsl-investigation-022/long-trace/probe", BLUE, "req: 0.380 s  |  1 spike: 56.4 ms  |  all-stream p99: 19.4 ms"),
        ("Pageable Reload (006, default)", root / "results/pinned-wsl-20261205-006/long-trace/probe", AMBER, "req: 0.649 s  |  1 spike: 297.1 ms |  all-stream p99: 20.7 ms"),
        ("Recompute Prefill (024, chunk=4096)", root / "results/pinned-wsl-investigation-024/long-trace/probe", RED, "req: 4.204 s  |  8 stalls: 291-658 ms |  all-stream p99: 419.1 ms"),
    ]

    fig = plt.figure(figsize=(11.6, 7.0))
    add_header(
        fig,
        "02 / CONCURRENT DECODE IMPACT (DUAL-32K FP8)",
        "One 43 ms Pinned stall vs. eight 291-658 ms Chunked-Prefill freezes",
        "Inter-token latency (ITL, ms) of an active 32K Decode stream (512 out) when a second 32K request enters at t = 0",
    )

    axes = [
        fig.add_axes([0.09, 0.585, 0.86, 0.155]),
        fig.add_axes([0.09, 0.360, 0.86, 0.155]),
        fig.add_axes([0.09, 0.135, 0.86, 0.155]),
    ]

    for idx, (ax, (title, pdir, color, badge)) in enumerate(zip(axes, cases)):
        rel_x, itls = load_aligned_itl(pdir)
        mask = (rel_x >= -15) & (rel_x <= 55)
        x = rel_x[mask]
        y = itls[mask]

        ax.axvline(0, color=MUTED, linestyle="--", linewidth=0.9, zorder=1)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.plot(x, y, color=color, linewidth=1.4, marker="o", markersize=2.5, zorder=3)
        ax.fill_between(x, 0, y, color=color, alpha=0.07, zorder=2)

        ax.set_xlim(-15, 55)
        ax.set_ylim(0, 760)
        ax.set_yticks([0, 250, 500, 750])
        ax.tick_params(axis="both", labelsize=8.0)
        ax.spines["left"].set_color(LINE)
        ax.spines["bottom"].set_color(INK if idx == 2 else LINE)
        if idx < 2:
            ax.set_xticklabels([])

        ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", color=color, pad=5)
        ax.set_title(badge, loc="right", fontsize=8.0, color=INK, pad=5)

        pk = np.argmax(y)
        if idx == 0:
            ax.annotate(f"peak {y[pk]:.1f} ms", xy=(x[pk], y[pk]), xytext=(x[pk] + 5, 220),
                        fontsize=7.9, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
            ax.text(0.8, 520, "2nd 32K req enters (t = 0)", fontsize=7.6, color=MUTED)
        elif idx == 1:
            ax.annotate(f"peak {y[pk]:.1f} ms", xy=(x[pk], y[pk]), xytext=(x[pk] + 5, 420),
                        fontsize=7.9, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
        else:
            ax.annotate(f"peak {y[pk]:.1f} ms\n(8 prefill chunks, ~3.94 s total)",
                        xy=(x[pk], y[pk]), xytext=(14, 380),
                        fontsize=7.9, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
                        linespacing=1.35)

    axes[1].set_ylabel("Decode ITL (ms)", fontsize=8.6, color=SLATE, labelpad=8)
    axes[2].set_xlabel("Token index relative to 2nd 32K request arrival", fontsize=8.6, color=SLATE, labelpad=6)

    add_footer(
        fig,
        "source: results/pinned-wsl-investigation-022, results/pinned-wsl-20261205-006, results/pinned-wsl-investigation-024 (FP8 KV, max_num_batched_tokens=4096; 022/024 use async_alias)",
    )
    save_figure(fig, out_dir, "fig2_decode_itl_spikes")


def make_fig3(out_dir):
    """Fig 03: 3-4 closed-loop agent wall-time comparison & capacity concurrency cliff."""
    fig = plt.figure(figsize=(12.2, 6.0))
    add_header(
        fig,
        "03 / 3-4 AGENT CLOSED-LOOP REPLAY (6 TURNS, 32K -> 35.8K)",
        "Pageable offload lost by 36% at N=4; FP8 KV won by doubling concurrency",
        "Fixed-input closed-loop replay | 5.25 GiB GPU KV (BF16: 38,224 tok, FP8: 76,448 tok) | Open circles = n=2 replicates",
    )

    ax_l = fig.add_axes([0.19, 0.24, 0.28, 0.50])
    ax_r = fig.add_axes([0.67, 0.24, 0.28, 0.50])

    l_labels = [
        "FP8 KV (GPU-only)\nn=1 | max_run = 2",
        "BF16 GPU-only\nn=2 | max_run = 1",
        "LMCache 16 GiB (BF16)\nn=1 | 0 ext hits",
        "Native 16 GiB (BF16)\nn=2 | 406.7K ext hits",
    ]
    l_vals = [143.66, 198.85, 199.82, 270.81]
    l_cols = [BLUE, INK, MUTED, RED]
    l_label_x = [143.66 + 8, 206.61 + 10, 199.82 + 8, 286.54 + 10]
    l_notes = [
        "143.7 s (-28%)",
        "198.9 s\n[191.1, 206.6]",
        "199.8 s (miss)",
        "270.8 s (+36%)\n[255.1, 286.5]",
    ]

    y_l = np.arange(len(l_labels))
    ax_l.barh(y_l, l_vals, height=0.46, color=l_cols, zorder=3)
    ax_l.scatter([191.08, 206.61], [1, 1], color=BG, edgecolor=INK, s=28, linewidth=1.2, zorder=5)
    ax_l.scatter([255.07, 286.54], [3, 3], color=BG, edgecolor=RED, s=28, linewidth=1.2, zorder=5)

    ax_l.set_yticks(y_l)
    ax_l.set_yticklabels(l_labels, fontsize=8.0, color=INK)
    ax_l.set_xlim(0, 445)
    ax_l.set_title("4 concurrent agents (24 requests)", fontsize=9.4, fontweight="bold", loc="left", pad=10, color=INK)
    ax_l.set_xlabel("Wall time (s)", fontsize=8.4, color=SLATE)
    ax_l.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", labelsize=8.0)
    for idx, (lx, note, c) in enumerate(zip(l_label_x, l_notes, l_cols)):
        ax_l.text(lx, idx, note, va="center", fontsize=7.8,
                  fontweight="bold" if c in (BLUE, RED) else "normal",
                  color=c if c in (BLUE, RED) else INK, linespacing=1.25)

    r_labels = [
        "LMCache 16 GiB (BF16)\nn=1 | 473.0K ext hits",
        "FP8 KV (GPU-only)\nn=1 | max_run = 2",
        "Native 16 GiB (BF16)\nn=2 | 473.0K ext hits",
        "BF16 GPU-only\nn=2 | max_run = 1",
    ]
    r_vals = [84.46, 93.29, 131.02, 148.55]
    r_cols = [TEAL, BLUE, AMBER, INK]
    r_label_x = [84.46 + 6, 93.29 + 6, 139.94 + 8, 154.61 + 8]
    r_notes = [
        "84.5 s (failed QA)",
        "93.3 s (2x conc.)",
        "131.0 s\n[122.1, 139.9]",
        "148.6 s\n[142.5, 154.6]",
    ]

    y_r = np.arange(len(r_labels))
    ax_r.barh(y_r, r_vals, height=0.46, color=r_cols, zorder=3)
    ax_r.scatter([122.10, 139.94], [2, 2], color=BG, edgecolor=AMBER, s=28, linewidth=1.2, zorder=5)
    ax_r.scatter([142.49, 154.61], [3, 3], color=BG, edgecolor=INK, s=28, linewidth=1.2, zorder=5)

    ax_r.set_yticks(y_r)
    ax_r.set_yticklabels(r_labels, fontsize=8.0, color=INK)
    ax_r.set_xlim(0, 260)
    ax_r.set_title("3 concurrent agents (18 requests)", fontsize=9.4, fontweight="bold", loc="left", pad=10, color=INK)
    ax_r.set_xlabel("Wall time (s)", fontsize=8.4, color=SLATE)
    ax_r.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_r.tick_params(axis="y", length=0, pad=6)
    ax_r.tick_params(axis="x", labelsize=8.0)
    for idx, (rx, note, c) in enumerate(zip(r_label_x, r_notes, r_cols)):
        ax_r.text(rx, idx, note, va="center", fontsize=7.8,
                  fontweight="bold" if c in (BLUE, TEAL) else "normal",
                  color=c if c in (BLUE, TEAL) else INK, linespacing=1.25)

    fig.add_artist(plt.Line2D([0.05, 0.95], [0.135, 0.135], color=LINE, linewidth=0.8, transform=fig.transFigure))
    fig.text(
        0.05, 0.088,
        "CAPACITY CLIFF (exploratory N=4): Reducing CPU pool from 16 GiB to 12 GiB dropped external hits from 406,720 to 0 tokens (~350 s -> ~536 s).\n"
        "On 5.25 GiB GPU KV, BF16 queues all 4 agents behind max_running=1, whereas FP8 doubles GPU token capacity and enables max_running=2.",
        fontsize=7.8, color=SLATE, linespacing=1.45,
    )

    add_footer(
        fig,
        "source: docs/fixed-input-comparison.md, docs/multi-agent-explore.md (results/n4-paired-002, results/multi-arm-002, results/multi-arm-003); WSL 2 pageable Native",
    )
    save_figure(fig, out_dir, "fig3_multi_agent_capacity")


def make_fig4(out_dir):
    """Fig 04: Quality & determinism audit scorecard (LongBench v2 + 32K token equality)."""
    fig = plt.figure(figsize=(11.8, 5.6))
    add_header(
        fig,
        "04 / CORRECTNESS & DETERMINISM AUDIT",
        "Throughput without correctness: LMCache retrieval collapse & prefix drift",
        "Left: LongBench v2 (n=6, 24K-32K tok, greedy A-D) initial vs. post-eviction revisit | Right: 32K greedy 16-tok equality",
    )

    ax_l = fig.add_axes([0.16, 0.19, 0.30, 0.54])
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
            ax_l.text(1.5, i + 0.24, "3/6 -> 0/6 (collapse)", ha="center", fontsize=7.9, fontweight="bold", color=RED)
            ax_l.text(3.25, i, sa, va="center", fontsize=7.9, color=RED, fontweight="bold")
        else:
            ax_l.scatter([r], [i], color=BLUE if i == 1 else INK, s=75, zorder=4)
            ax_l.text(3.25, i, f"3/6 -> 3/6 ({sa})", va="center", fontsize=7.9, color=INK)

    ax_l.set_yticks(y)
    ax_l.set_yticklabels(backends, fontsize=8.2, color=INK)
    ax_l.set_xlim(-0.4, 5.9)
    ax_l.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_l.set_title("LongBench v2 correct (out of 6)", fontsize=9.2, fontweight="bold", loc="left", pad=10)
    ax_l.set_xlabel("Correct answers (o initial  * revisit)", fontsize=8.0, color=SLATE)
    ax_l.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", labelsize=8.0)

    ax_r = fig.add_axes([0.51, 0.19, 0.44, 0.54])
    ax_r.set_axis_off()
    ax_r.text(0.0, 1.045, "32K greedy 16-token exact match", fontsize=9.2, fontweight="bold", color=INK, transform=ax_r.transAxes)

    rows = [
        ("Configuration", "Path", "Exact", "Observation"),
        ("GPU-only (default)", "GPU hit", "FAIL", "Logprob drift flips tok #2"),
        ("Native (default)", "CPU load", "FAIL", "Pageable & Pinned diverge"),
        ("GPU-only (no APC)", "Recomp.", "PASS", "3/3 identical responses"),
        ("GPU-only (BatchInv)", "GPU hit", "PASS", "3/3 match (VLLM_BATCH_INVARIANT=1)"),
        ("Native (BatchInv)", "CPU load", "PASS", "Passes A->B->A gate check"),
        ("LMCache (BatchInv)", "CPU load", "FAIL", "55555e -> 844444 (unresolved)"),
    ]
    row_y = np.linspace(0.91, 0.10, len(rows))
    ax_r.add_artist(plt.Line2D([0, 1], [0.98, 0.98], color=INK, linewidth=1.1, transform=ax_r.transAxes))
    for idx, (c1, c2, c3, c4) in enumerate(rows):
        yy = row_y[idx]
        if idx == 0:
            ax_r.add_artist(plt.Line2D([0, 1], [yy - 0.045, yy - 0.045], color=INK, linewidth=0.8, transform=ax_r.transAxes))
            col_status = INK
        else:
            ax_r.add_artist(plt.Line2D([0, 1], [yy - 0.045, yy - 0.045], color=LINE, linewidth=0.6, transform=ax_r.transAxes))
            col_status = RED if c3 == "FAIL" else BLUE
        ax_r.text(0.005, yy, c1, fontsize=7.6, fontweight="bold" if idx == 0 else "normal", color=INK, transform=ax_r.transAxes)
        ax_r.text(0.35, yy, c2, fontsize=7.6, fontweight="bold" if idx == 0 else "normal", color=SLATE, transform=ax_r.transAxes)
        ax_r.text(0.49, yy, c3, fontsize=7.6, fontweight="bold", color=col_status, transform=ax_r.transAxes)
        ax_r.text(0.59, yy, c4, fontsize=7.4, fontweight="bold" if idx == 0 else "normal", color=SLATE, transform=ax_r.transAxes)

    add_footer(
        fig,
        "source: docs/fixed-input-comparison.md (results/multi-arm-003 LongBench v2, n=6), docs/consistency-capacity.md, docs/cache-gate.md",
    )
    save_figure(fig, out_dir, "fig4_quality_engineering_pitfalls")


def main():
    configure_style()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(out_dir, root)
    make_fig2(out_dir, root)
    make_fig3(out_dir)
    make_fig4(out_dir)
    print(f"Generated 4 English JetBrains Mono charts in {out_dir}")


if __name__ == "__main__":
    main()
