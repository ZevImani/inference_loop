"""
Plot the inference-step timing breakdown produced by time_inference.py.

Usage:
    python plot_timing_results.py [path/to/timings.json]

Defaults to the most recent results/timings_*.json. Saves plot_timing_results.png
next to this script.
"""

import sys, os, glob, json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

INK     = "#0b0b0b"
INK2    = "#52514e"
MUTED   = "#8a8984"
GRID    = "#e4e4e4"
SURFACE = "#fcfcfb"

# Stage colours: categorical slots 1-5 in fixed order
STAGE_STYLE = {
    "generate": ("Generate (DDIM + decode)", "#2a78d6"),
    "loss":     ("Loss",                     "#eb6834"),
    "backward": ("Backward",                 "#1baf7a"),
    "encode":   ("Renoise encode",           "#eda100"),
    "update":   ("Optimizer update",         "#e87ba4"),
}
LOSS_LABELS = {"emd": "Sinkhorn EMD", "sw": "Sliced Wasserstein"}
LOSS_LINE   = {"emd": dict(color=INK, marker="o", linestyle="-"),
               "sw":  dict(color=INK2, marker="s", linestyle="--")}

# Presets shown in the per-iteration panel (dynamic schedules + the default reference);
# categorical slots 6-8 so they don't reuse the stage hues
TRACE_STYLE = {
    "default":             dict(color=MUTED, linestyle="--", linewidth=1.5),
    "renoise_step":        dict(color="#008300", linestyle="-", linewidth=2),
    "renoise_lr":          dict(color="#4a3aa7", linestyle="-", linewidth=2),
    "renoise_step_scaled": dict(color="#e34948", linestyle="-", linewidth=2),
    "combined":            dict(color=INK, linestyle="-", linewidth=2),
}


def load_results(path=None):
    if path is None:
        path = sorted(glob.glob(os.path.join(HERE, "results", "timings_*.json")))[-1]
    with open(path) as f:
        return json.load(f), path


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def fmt_time(s):
    if s < 1e-3:
        return f"{s*1e6:.0f} µs"
    if s < 1:
        return f"{s*1e3:.0f} ms"
    if s < 60:
        return f"{s:.2f} s"
    return f"{s/60:.1f} min"


def stacked_rows(ax, rows, stages):
    """rows: list of (y, stage means dict, total mean, total std, annotation)."""
    xmax = max(t + s for _, _, t, s, _ in rows)
    for y, st, tot, std, note in rows:
        left = 0.0
        for s in stages:
            w = st[s]
            if w <= 0:
                continue
            ax.barh(y, w, left=left, height=0.66, color=STAGE_STYLE[s][1],
                    edgecolor=SURFACE, linewidth=1.5, zorder=2)
            left += w
        ax.errorbar(tot, y, xerr=std, fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
        ax.text(tot + std + 0.01 * xmax, y, note, va="center", ha="left", fontsize=8, color=INK)
    return xmax


def panel_presets(ax, R):
    """Per-step stage breakdown for every preset (mean over all iterations and events)."""
    P = R["presets"]
    stages = R["stages"]
    rows = []
    for y, p in enumerate(P):
        ps, pr = p["per_step"], p["per_run"]
        note = (f"{fmt_time(ps['total']['mean'])}/step  ·  {fmt_time(pr['run_s']['mean'])}/run "
                f"({p['n_iterations']} steps)")
        if pr["early_stop_iter"]["mean"] < p["n_iterations"]:
            note += f"  ·  {fmt_time(pr['early_stop_s']['mean'])} w/ early stop"
        rows.append((y, {s: ps["stages"][s]["mean"] for s in stages},
                     ps["total"]["mean"], ps["total"]["std"], note))
    xmax = stacked_rows(ax, rows, stages)

    ax.set_yticks(range(len(P)))
    ax.set_yticklabels([f"{p['name']}  ({p['label']})" for p in P], fontsize=8.5)
    for tick, p in zip(ax.get_yticklabels(), P):
        if p["name"] == "default":
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.55)
    ax.set_xlabel("Wall-clock time per inference step [s]  (mean over all iterations and events)")
    ax.grid(False, axis="y")
    n_ev = len(P[0]["runs"]) if P else 0
    ax.set_title(f"(a) Study configurations  ·  batch {R.get('batch_size_default', 32)}, 1 track, "
                 f"{n_ev} event{'s' if n_ev != 1 else ''}", loc="left", fontsize=11, color=INK)

    handles = [plt.Rectangle((0, 0), 1, 1, color=STAGE_STYLE[s][1]) for s in stages]
    ax.legend(handles, [STAGE_STYLE[s][0] for s in stages], loc="lower center",
              bbox_to_anchor=(0.5, 1.07), ncol=len(stages), fontsize=8.5, frameon=False,
              handlelength=1.2, columnspacing=1.4)


def panel_trace(ax, R):
    """Step time over a run for the dynamic schedules, mean over events."""
    for p in R["presets"]:
        if p["name"] not in TRACE_STYLE:
            continue
        n = p["n_iterations"]
        T = np.array([[rec["total"] for rec in run["records"]] for run in p["runs"]])  # [events, n]
        x = np.arange(1, n + 1)
        ax.plot(x, T.mean(0), label=p["name"], zorder=3, **TRACE_STYLE[p["name"]])
        if T.shape[0] > 1:
            ax.fill_between(x, T.min(0), T.max(0), color=TRACE_STYLE[p["name"]]["color"],
                            alpha=0.12, linewidth=0, zorder=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Time per inference step [s]")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom for the legend
    ax.set_title("(b) Step time over a run", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=3)


def panel_sweep(ax, R):
    """Total step time vs. DDIM steps in the gradient chain (constant renoise, scale_steps)."""
    steps = R.get("sweep", [])
    if not steps:
        ax.text(0.5, 0.5, "sweep skipped", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_axis_off()
        return
    for loss in dict.fromkeys(r["loss"] for r in steps):
        st = LOSS_LINE.get(loss, dict(color=INK, marker="o", linestyle="-"))
        renoised = [r for r in steps if r["loss"] == loss and r["renoise_frac"] > 0]
        # Several configs can share a step count (full chain vs. scaled); average them for the line
        by_n = {}
        for r in renoised:
            by_n.setdefault(r["ddim_steps"], []).append(r["total"])
        x = np.array(sorted(by_n))
        m = np.array([np.mean([t["mean"] for t in by_n[n]]) for n in x])
        s = np.array([np.mean([t["std"] for t in by_n[n]]) for n in x])
        ax.errorbar(x, m, yerr=s, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                    markersize=7, linewidth=2, capsize=3, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=f"{LOSS_LABELS.get(loss, loss)}, renoise")
        base = [r for r in steps if r["loss"] == loss and r["renoise_frac"] == 0]
        if base:
            b = base[0]
            ax.plot(b["ddim_steps"], b["total"]["mean"], marker=st["marker"], markersize=9,
                    markerfacecolor="none", markeredgecolor=st["color"], markeredgewidth=1.5,
                    linestyle="none", zorder=4, label=f"{LOSS_LABELS.get(loss, loss)}, no renoise")

    ns = sorted({r["ddim_steps"] for r in steps})
    ax.set_xticks(ns)
    ax.set_xlim(min(ns) - 0.6, max(ns) + 0.6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("DDIM steps in gradient chain")
    ax.set_ylabel("Time per inference step [s]")
    ax.set_title("(c) Step time vs. renoise DDIM steps", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")


def panel_loss_only(ax, R):
    """Loss forward+backward on a fixed batch."""
    L = R.get("loss_only", {})
    rows = [("emd_loop",   "EMD, per-sample loop"),
            ("sw_loop",    "SW, per-sample loop"),
            ("sw_batched", "SW, one batched call")]
    rows = [(k, lbl) for k, lbl in rows if k in L]
    y = np.arange(len(rows))
    m = np.array([L[k]["mean"] for k, _ in rows])
    s = np.array([L[k]["std"] for k, _ in rows])
    ax.barh(y, m, height=0.6, color=STAGE_STYLE["loss"][1], edgecolor=SURFACE, linewidth=1.5, zorder=2)
    ax.errorbar(m, y, xerr=[np.minimum(s, m * 0.999), s], fmt="none", ecolor=INK,
                elinewidth=1, capsize=2, zorder=3)
    for yi, (mi, si) in enumerate(zip(m, s)):
        ax.text((mi + si) * 1.3, yi, fmt_time(mi), va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(m.min() * 0.3, (m + s).max() * 6)
    ax.set_xlabel("Loss forward + backward [s]")
    ax.set_title(f"(d) Loss cost, batch {R['settings']['batch_size']}",
                 loc="left", fontsize=11, color=INK)
    ax.grid(False, axis="y")


def main():
    R, path = load_results(sys.argv[1] if len(sys.argv) > 1 else None)

    n_rows = len(R["presets"])
    fig = plt.figure(figsize=(16, 5.2 + 0.32 * n_rows), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.32 * n_rows + 0.8, 3.8],
                          hspace=0.5, wspace=0.42)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axis(ax)

    panel_presets(ax_a, R)
    panel_trace(ax_b, R)
    panel_sweep(ax_c, R)
    panel_loss_only(ax_d, R)

    gpu = R.get("gpu_name") or R.get("device", "")
    one = R.get("one_time", {})
    notes = []
    if "init_generation" in one:
        notes.append(f"per event: initial no-grad 50-DDIM image {fmt_time(one['init_generation']['mean'])}")
    if "load_ldm_s" in one:
        notes.append(f"one-time: LDM load {fmt_time(one['load_ldm_s'])}")
    fig.suptitle(f"Inference step timing  ·  {gpu}", fontsize=12, color=INK, y=0.995)
    fig.text(0.99, 0.005, "Error bars: ±1 std over steps; bands in (b): min–max over events.  "
             + "  ·  ".join(notes), ha="right", fontsize=7, color=MUTED)

    out = os.path.join(HERE, "plot_timing_results.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"Saved {out}  (from {os.path.basename(path)})")


if __name__ == "__main__":
    main()
