"""
Plot the memory benchmark produced by memory_tests.py.

Usage:
    python plot_memory_results.py [path/to/memory.json] [--trace baseline]

Defaults to the most recent results/memory_*.json. Saves plot_memory_results.png next to
this script. Panels:
  a  peak host RSS per configuration (what --mem must cover), with the recommended --mem
  b  peak GPU memory per configuration: torch reserved + CUDA context
  c  host RSS over time for one configuration (--trace), shaded by phase
  d  GPU memory over time for the same configuration
  e  host memory per event for the many-events run (leak check)
"""

import sys, os, glob, json, argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
GB = 1024.0

INK     = "#0b0b0b"
INK2    = "#52514e"
MUTED   = "#8a8984"
GRID    = "#e4e4e4"
SURFACE = "#fcfcfb"

HOST = "#2a78d6"
GPU  = "#1baf7a"
CTX  = "#c9c8c3"

# Phase shading in the time traces
PHASE_STYLE = {
    "import":    ("Import",            "#e4e4e4"),
    "cuda_init": ("CUDA init",         "#d4d3ce"),
    "load_ldm":  ("Load LDM",          "#eda100"),
    "load_data": ("Load data",         "#4a3aa7"),
    "sgd":       ("Inference (SGD)",   "#2a78d6"),
    "plots":     ("Per-event plots",   "#eb6834"),
    "summary":   ("Summary plots",     "#e87ba4"),
}


def load_results(path=None):
    if path is None:
        path = sorted(glob.glob(os.path.join(HERE, "results", "memory_*.json")))[-1]
    with open(path) as f:
        return json.load(f), path


def style_axis(ax, grid_axis="both"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def bar_rows(runs):
    """y positions with a gap between groups; returns (ys, labels)."""
    ys, labels, y, prev = [], [], 0.0, None
    for r in runs:
        if prev is not None and r["group"] != prev:
            y += 0.6
        ys.append(y)
        labels.append(r["label"])
        prev = r["group"]
        y += 1.0
    return np.array(ys), labels


def panel_host_peaks(ax, runs, current_mem_gb):
    ys, labels = bar_rows(runs)
    for y, r in zip(ys, runs):
        if "error" in r:
            ax.text(0.05, y, f"failed: {r['error']}", va="center", fontsize=8, color=MUTED)
            continue
        peak, anon = r["peak_host_mb"] / GB, r["peak_anon_mb"] / GB
        ax.barh(y, peak, height=0.62, color=HOST, zorder=3)
        ax.plot([anon], [y], marker="D", markersize=6, color=INK, markeredgecolor=SURFACE,
                markeredgewidth=1.5, linestyle="none", zorder=4)
        ax.text(peak + 0.08, y, f"{peak:.2f} GB  →  --mem={r['recommended_mem_gb']}G",
                va="center", fontsize=8.5, color=INK)
    ok = [r for r in runs if "error" not in r]
    xmax = max([r["peak_host_mb"] / GB for r in ok] + [current_mem_gb or 0]) * 1.35
    if current_mem_gb:
        ax.axvline(current_mem_gb, color=INK2, linestyle="--", linewidth=1.2, zorder=2)
        ax.text(current_mem_gb, ys[-1] + 0.9, f"current --mem={current_mem_gb:g}G ",
                ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Host memory (GB)", fontsize=10, color=INK)
    ax.set_title("a   Peak host RSS of the inference process", loc="left", fontsize=11, color=INK)
    ax.legend(handles=[Patch(color=HOST, label="Peak RSS (what --mem must cover)"),
                       Line2D([], [], marker="D", color=INK, linestyle="none",
                              label="Peak anonymous RSS (not reclaimable)")],
              loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=8.5, frameon=False, ncol=2)
    style_axis(ax, "x")


def panel_gpu_peaks(ax, runs):
    ys, labels = bar_rows(runs)
    gpu_total = None
    for y, r in zip(ys, runs):
        if "error" in r:
            continue
        resv, ctx = r["peak_gpu_reserved_mb"] / GB, (r.get("cuda_context_mb") or 0.0) / GB
        alloc = r["peak_gpu_alloc_mb"] / GB
        ax.barh(y, resv, height=0.62, color=GPU, zorder=3)
        ax.barh(y, ctx, left=resv + 0.02, height=0.62, color=CTX, zorder=3)
        ax.plot([alloc], [y], marker="D", markersize=6, color=INK, markeredgecolor=SURFACE,
                markeredgewidth=1.5, linestyle="none", zorder=4)
        ax.text(resv + ctx + 0.1, y, f"{resv + ctx:.1f} GB", va="center", fontsize=8.5, color=INK)
        gpu_total = gpu_total or (r.get("gpu_total_mb") or 0) / GB
    ok = [r for r in runs if "error" not in r]
    xmax = max((r["peak_gpu_reserved_mb"] + (r.get("cuda_context_mb") or 0)) / GB for r in ok) * 1.2
    if gpu_total and gpu_total < xmax * 1.6:
        ax.axvline(gpu_total, color=INK2, linestyle="--", linewidth=1.2, zorder=2)
        ax.text(gpu_total, ys[-1] + 0.9, f"GPU total {gpu_total:.0f} GB ",
                ha="right", va="bottom", fontsize=8.5, color=INK2)
        xmax = max(xmax, gpu_total * 1.05)
    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    gpu_name = next((r.get("gpu_name") for r in ok if r.get("gpu_name")), "GPU")
    ax.set_xlabel(f"GPU memory (GB, {gpu_name})", fontsize=10, color=INK)
    ax.set_title("b   Peak GPU memory", loc="left", fontsize=11, color=INK)
    ax.legend(handles=[Patch(color=GPU, label="torch reserved (peak)"),
                       Patch(color=CTX, label="CUDA context"),
                       Line2D([], [], marker="D", color=INK, linestyle="none",
                              label="torch allocated (peak)")],
              loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=8.5, frameon=False, ncol=2)
    style_axis(ax, "x")


def shade_phases(ax, run):
    seen = set()
    for p in run["phases"]:
        name, color = PHASE_STYLE.get(p["kind"], (p["kind"], CTX))
        ax.axvspan(p["t_start"], p["t_end"], color=color, alpha=0.13, linewidth=0, zorder=1)
        seen.add(p["kind"])
    return [Patch(color=PHASE_STYLE[k][1], alpha=0.35, label=PHASE_STYLE[k][0])
            for k in PHASE_STYLE if k in seen]


def panel_host_trace(ax, run):
    s = run["samples"]
    t = np.array([x["t"] for x in s])
    phase_handles = shade_phases(ax, run)
    ax.plot(t, [x["rss"] / GB for x in s], color=HOST, linewidth=2, zorder=3)
    ax.plot(t, [x["anon"] / GB for x in s], color=INK, linewidth=1.5, linestyle="--", zorder=3)
    # Exact per-phase peaks (VmHWM) as short bars, so spikes between samples still show
    for p in run["phases"]:
        ax.hlines(p["host_peak"] / GB, p["t_start"], p["t_end"], color=HOST, linewidth=1,
                  linestyle=":", zorder=3)
    peak = run["peak_host_mb"] / GB
    ax.annotate(f"peak {peak:.2f} GB", xy=(t[np.argmax([x['rss'] for x in s])], peak),
                xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_ylim(0, peak * 1.2)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("Host memory (GB)", fontsize=10, color=INK)
    ax.set_title(f"c   Host memory over time: {run['label']}", loc="left", fontsize=11, color=INK)
    ax.legend(handles=[Line2D([], [], color=HOST, linewidth=2, label="RSS"),
                       Line2D([], [], color=INK, linewidth=1.5, linestyle="--", label="Anonymous RSS"),
                       Line2D([], [], color=HOST, linewidth=1, linestyle=":", label="Phase peak (exact)")]
              + phase_handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=False)
    style_axis(ax, "y")


def panel_gpu_trace(ax, run):
    s = run["samples"]
    t = np.array([x["t"] for x in s])
    shade_phases(ax, run)
    ax.plot(t, [x["gpu_reserved"] / GB for x in s], color=GPU, linewidth=2, zorder=3)
    ax.plot(t, [x["gpu_alloc"] / GB for x in s], color=INK, linewidth=1.5, linestyle="--", zorder=3)
    for p in run["phases"]:
        ax.hlines(p["gpu_peak_alloc"] / GB, p["t_start"], p["t_end"], color=INK, linewidth=1,
                  linestyle=":", zorder=3)
    top = max(run["peak_gpu_reserved_mb"], 1.0) / GB
    ax.set_ylim(0, top * 1.2)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time (s)", fontsize=10, color=INK)
    ax.set_ylabel("GPU memory (GB)", fontsize=10, color=INK)
    ax.set_title("d   GPU memory over time (sampled; dotted = exact phase peak of allocated)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(handles=[Line2D([], [], color=GPU, linewidth=2, label="torch reserved"),
                       Line2D([], [], color=INK, linewidth=1.5, linestyle="--", label="torch allocated")],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=False)
    style_axis(ax, "y")


def panel_per_event(ax, runs):
    run = next((r for r in runs if r["name"] == "many_events" and "error" not in r), None)
    if run is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "many_events not run", ha="center", va="center", color=MUTED)
        return
    by_event = {}
    for p in run["phases"]:
        if p["event"] is not None:
            e = by_event.setdefault(p["event"], {})
            e[p["kind"]] = p
    ev = sorted(by_event)
    sgd_peak = [by_event[i]["sgd"]["host_peak"] / GB for i in ev]
    plot_peak = [by_event[i]["plots"]["host_peak"] / GB if "plots" in by_event[i] else np.nan for i in ev]
    rss_end = [(by_event[i].get("plots") or by_event[i]["sgd"])["rss_end"] / GB for i in ev]
    ax.plot(ev, sgd_peak, color=HOST, marker="o", markersize=8, linewidth=2, label="Peak during SGD")
    ax.plot(ev, plot_peak, color=PHASE_STYLE["plots"][1], marker="s", markersize=8, linewidth=2,
            label="Peak during plots")
    ax.plot(ev, rss_end, color=INK, marker="^", markersize=8, linewidth=1.5, linestyle="--",
            label="RSS after the event")
    if len(ev) > 2:
        slope = np.polyfit(ev, rss_end, 1)[0] * 1024
        ax.text(0.01, 0.04, f"RSS drift after each event: {slope:+.1f} MB / event",
                transform=ax.transAxes, fontsize=9, color=INK)
    lo = min(min(sgd_peak), min(rss_end))
    hi = max(max(sgd_peak), np.nanmax(plot_peak) if not np.all(np.isnan(plot_peak)) else 0)
    pad = max(0.1, (hi - lo) * 0.3)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(ev)
    ax.set_xlabel("Event index", fontsize=10, color=INK)
    ax.set_ylabel("Host memory (GB)", fontsize=10, color=INK)
    ax.set_title(f"e   Host memory per event, {len(ev)} events (leak check)", loc="left",
                 fontsize=11, color=INK)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=3)
    style_axis(ax, "y")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", default=None)
    p.add_argument("--trace", default="baseline", help="configuration shown in the time traces")
    p.add_argument("--current_mem", type=float, default=12.0,
                   help="--mem (GB) the study submit scripts request now, drawn for reference")
    p.add_argument("--output", default=os.path.join(HERE, "plot_memory_results.png"))
    args = p.parse_args()

    data, path = load_results(args.path)
    runs = data["runs"]
    ok = [r for r in runs if "error" not in r]
    if not ok:
        sys.exit(f"No successful runs in {path}")
    trace = next((r for r in ok if r["name"] == args.trace), ok[0])

    n = len(runs)
    heights = [0.6 + 0.32 * n, 3.2, 2.4, 2.8]
    fig = plt.figure(figsize=(15, sum(heights) + 3), facecolor=SURFACE)
    gs = fig.add_gridspec(4, 2, height_ratios=heights, width_ratios=[1.45, 1],
                          hspace=0.5, wspace=0.05, top=0.95, bottom=0.04, right=0.84)
    panel_host_peaks(fig.add_subplot(gs[0, 0]), runs, args.current_mem)
    panel_gpu_peaks(fig.add_subplot(gs[0, 1]), runs)
    ax_c = fig.add_subplot(gs[1, :])
    panel_host_trace(ax_c, trace)
    panel_gpu_trace(fig.add_subplot(gs[2, :], sharex=ax_c), trace)
    panel_per_event(fig.add_subplot(gs[3, :]), runs)

    s = data["settings"]
    fig.suptitle(f"Inference memory per configuration  ·  {s['n_events']} events × "
                 f"{ok[0]['n_iterations']} iterations each  ·  {data.get('hostname', '')}",
                 x=0.06, ha="left", fontsize=13, color=INK, y=0.985)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"Saved {args.output}  (from {path})")


if __name__ == "__main__":
    main()
