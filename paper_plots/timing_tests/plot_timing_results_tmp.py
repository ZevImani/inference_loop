"""
Temporary: panel (a) wall-clock breakdown for only default, sw, combined.
Reuses plot_timing_results.py on the saved JSON, no rerun needed.

Usage:
    python plot_timing_results_tmp.py [path/to/timings.json]
"""

import sys, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_timing_results import HERE, SURFACE, INK, load_results, style_axis, panel_presets

KEEP = ["default", "sw", "combined"]


def main():
    R, path = load_results(sys.argv[1] if len(sys.argv) > 1 else None)
    by_name = {p["name"]: p for p in R["presets"]}
    R["presets"] = [by_name[n] for n in KEEP if n in by_name]

    fig, ax = plt.subplots(figsize=(12, 0.32 * len(R["presets"]) + 2.2), facecolor=SURFACE)
    style_axis(ax)
    panel_presets(ax, R)
    ax.set_title(ax.get_title().replace("(a) Study configurations", "Wall-clock time per step"),
                 loc="left", fontsize=11, color=INK)

    out = os.path.join(HERE, "plot_timing_results_tmp.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"Saved {out}  (from {os.path.basename(path)})")


if __name__ == "__main__":
    main()
