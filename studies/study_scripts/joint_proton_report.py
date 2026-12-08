"""
Pick one proton config for val AND kinked (submit_proton_joint.sh): loss x renoise x init, paired.

Both roots hold runs tagged <loss>-<renoise>[-<extra>] (e.g. sw-none, suw1_l3-s10_e04-pmag) on the same
events of each dataset, seed 0, min_distance=0. For each config and dataset, at the final step (or
--est best), this computes the tuning_report.py metrics with the pz sign folded (|Δp|, |Δp|/|p|, 3D angle,
|p| bias, @bound), and:
  Δref     paired mean of metric(config) − metric(ref) ± SEM over events (ref = current default sw-s10_e01)
  regret   mean metric / best config's mean metric − 1, per dataset
  worst    max regret over the two datasets: the config to use for both minimises this
  P(win)   fraction of paired bootstrap resamples of the events (each dataset resampled on its own, every
           config on the same resampled events) in which the config has the smallest worst regret
Configs are ranked by worst regret, then mean regret. Only configs finished on both datasets are ranked.

Metric (--metric): dp = |Δp| in MeV/c (default; it contains both the direction and |p|), ang3 = 3D angle.
The early-stop threshold is tuned afterwards for the chosen config with tuning_report.py.

CPU only, reads numpy files; fine on a login node:
    python studies/study_scripts/joint_proton_report.py studies/results/val256_joint studies/results/kinked256_joint
Writes joint_report.txt, plot_joint_heatmap.png, plot_joint_pareto.png to --out
(default studies/study_plots/joint_proton/).
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tuning_report import find_runs, trim, metrics, at   # noqa: E402

STUDIES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENOISE_ORDER = ['none', 'c10', 's10_e07', 's10_e05', 's10_e04', 's10_e03', 's10_e02', 's10_e01']
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']   # categorical, fixed order
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
DIVERGING = LinearSegmentedColormap.from_list('bgr', ['#2a78d6', '#f0efec', '#d6453d'])  # better | worse
METRIC_LABEL = {'dp': '|Δp| (MeV/c)', 'ang3': '3D angle (°)'}


def parse(tag):
    """'suw1_l3-s10_e04-pmag' -> ('suw1_l3-pmag', 's10_e04'): row label (loss + extras), renoise."""
    parts = tag.split('-')
    if len(parts) < 2:
        return tag, '?'
    return '-'.join([parts[0]] + parts[2:]), parts[1]


def load(root, est, metric):
    runs = find_runs(root)
    if not runs:
        raise SystemExit(f"{root}: no finished runs with events/")
    n = trim(runs)
    out = {}
    for r in runs:
        m = metrics(at(r, est), r)
        out[r['name']] = dict(x=m[metric], ang3=m['ang3'], pbias=m['pbias'], bound=m['bound'],
                              s_ev=r['s_per_event'])
    return out, n


def worst_regret(means):
    """means: (n_datasets, n_configs) -> worst and mean regret per config."""
    reg = means / means.min(axis=1, keepdims=True) - 1
    return reg.max(axis=0), reg.mean(axis=0), reg


def bootstrap_wins(mats, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    wins = np.zeros(mats[0].shape[0])
    for _ in range(n_boot):
        means = np.array([M[:, rng.integers(0, M.shape[1], M.shape[1])].mean(axis=1) for M in mats])
        wins[np.argmin(worst_regret(means)[0])] += 1
    return wins / n_boot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('val_root')
    ap.add_argument('kinked_root')
    ap.add_argument('--ref', default='sw-s10_e01', help='paired reference config (default: current default)')
    ap.add_argument('--est', default='final', choices=['final', 'best'])
    ap.add_argument('--metric', default='dp', choices=['dp', 'ang3'])
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--out', default=os.path.join(STUDIES_DIR, 'study_plots', 'joint_proton'))
    args = ap.parse_args()

    names_ds = ['val', 'kinked']
    data, ns = zip(*(load(r, args.est, args.metric) for r in (args.val_root, args.kinked_root)))
    common = sorted(set(data[0]) & set(data[1]))
    if not common:
        raise SystemExit("no config finished on both datasets")
    ref = args.ref if args.ref in common else common[0]
    mats = [np.array([d[c]['x'] for c in common]) for d in data]          # (configs, events) per dataset
    means = np.array([M.mean(axis=1) for M in mats])
    worst, mean_reg, reg = worst_regret(means)
    pwin = bootstrap_wins(mats, args.n_boot)
    order = np.lexsort((mean_reg, worst))

    def paired(d, c):
        diff = d[c]['x'] - d[ref]['x']
        return diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))

    unit = 'MeV' if args.metric == 'dp' else '°'
    lines = [f"Joint proton config: {args.val_root} ({ns[0]} ev) + {args.kinked_root} ({ns[1]} ev)",
             f"metric: mean {METRIC_LABEL[args.metric]} at the {args.est} step, pz folded; Δref = paired vs {ref}"
             f" ± SEM; regret vs the best config on each dataset; P(win) over {args.n_boot} paired bootstraps",
             f"configs finished on one dataset only (not ranked): "
             f"{', '.join(sorted(set(data[0]) ^ set(data[1]))) or 'none'}", ""]
    head = (f"{'config':26s} | " + " | ".join(
        f"{ds + ' mean':>11s} {'Δref':>14s} {'3D':>6s} {'bias':>6s} {'@bnd':>5s} {'s/ev':>5s}" for ds in names_ds)
        + f" | {'worst':>6s} {'mean':>6s} {'P(win)':>6s}")
    lines += [head, '-' * len(head)]
    for i in order:
        c = common[i]
        cells = []
        for k, d in enumerate(data):
            mu, se = paired(d, c)
            s_ev = d[c]['s_ev']
            cells.append(f"{means[k, i]:11.2f} {mu:+7.2f} ±{se:5.2f} {np.median(d[c]['ang3']):5.1f}°"
                         f" {np.median(d[c]['pbias']):+6.3f} {np.mean(d[c]['bound']):5.1%}"
                         f" {s_ev if s_ev else float('nan'):5.0f}")
        lines.append(f"{c:26s} | " + " | ".join(cells) +
                     f" | {worst[i]:6.1%} {mean_reg[i]:6.1%} {pwin[i]:6.1%}")
    lines += ["", f"Pick: {common[order[0]]} (worst regret {worst[order[0]]:.1%}, P(win) {pwin[order[0]]:.0%}).",
              "If P(win) is low, the top few are statistically tied: prefer the cheapest (s/ev) among them,",
              f"then confirm on held-out events. Units of mean and Δref: {unit}."]
    os.makedirs(args.out, exist_ok=True)
    txt = os.path.join(args.out, 'joint_report.txt')
    with open(txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"saved {txt}")

    # ── Heatmaps: paired Δref, rows = loss (+extras), cols = renoise, one panel per dataset ──
    rows = sorted({parse(c)[0] for c in common}, key=lambda s: (s.count('-'), s != 'sw', s))
    cols = [r for r in RENOISE_ORDER if any(parse(c)[1] == r for c in common)]
    cols += sorted({parse(c)[1] for c in common} - set(cols))
    fig, axes = plt.subplots(1, 2, figsize=(1.35 * len(cols) * 2 + 3, 0.6 * len(rows) + 2.0))
    grids = []
    for d in data:
        G = np.full((len(rows), len(cols), 2), np.nan)
        for c in common:
            rl, rn = parse(c)
            G[rows.index(rl), cols.index(rn)] = paired(d, c)
        grids.append(G)
    vmax = np.nanmax([np.nanmax(np.abs(G[..., 0])) for G in grids]) or 1.0
    for ax, G, ds, n in zip(axes, grids, names_ds, ns):
        im = ax.imshow(G[..., 0], cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect='auto')
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(G[i, j, 0]):
                    ax.text(j, i, f"{G[i, j, 0]:+.1f}\n±{G[i, j, 1]:.1f}", ha='center', va='center',
                            fontsize=7, color='#1a1a19')
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.set_xlabel('renoise (none | step start→end)')
        ax.set_title(f"{ds} ({n} events)", fontsize=9)
    fig.suptitle(f"paired Δ{METRIC_LABEL[args.metric]} vs {ref}, {args.est} step (mean ± SEM)", fontsize=10)
    fig.subplots_adjust(wspace=0.45)
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"Δ {unit} (blue = better)")
    hm = os.path.join(args.out, 'plot_joint_heatmap.png')
    fig.savefig(hm, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {hm}")

    # ── Pareto: paired Δref on val vs kinked; color = loss row, marker = renoise ──
    fig, ax = plt.subplots(figsize=(7.5, 6))
    pts = np.array([[paired(d, c)[0] for d in data] for c in common])
    errs = np.array([[paired(d, c)[1] for d in data] for c in common])
    pareto = [i for i in range(len(common))
              if not any(np.all(pts[j] <= pts[i]) and np.any(pts[j] < pts[i]) for j in range(len(common)))]
    for i, c in enumerate(common):
        rl, rn = parse(c)
        k = rows.index(rl)
        color = SERIES[k % len(SERIES)] if k < len(SERIES) else '#7a7a74'
        ax.errorbar(pts[i, 0], pts[i, 1], xerr=errs[i, 0], yerr=errs[i, 1], fmt=MARKERS[cols.index(rn) % len(MARKERS)],
                    color=color, ms=8, mec='#fcfcfb', mew=1.5, elinewidth=1, capsize=0, zorder=3)
        if i in pareto or i == order[0]:
            ax.annotate(c, pts[i], textcoords='offset points', xytext=(6, 4), fontsize=7, color='#3d3d3a')
    front = sorted(pareto, key=lambda i: pts[i, 0])
    ax.plot(pts[front, 0], pts[front, 1], color='#7a7a74', lw=1, ls='--', zorder=1, label='Pareto front')
    ax.axhline(0, color='#c3c2b7', lw=0.8, zorder=0)
    ax.axvline(0, color='#c3c2b7', lw=0.8, zorder=0)
    for k, rl in enumerate(rows[:len(SERIES)]):
        ax.plot([], [], 'o', color=SERIES[k], label=rl)
    for j, rn in enumerate(cols):
        ax.plot([], [], MARKERS[j % len(MARKERS)], color='#7a7a74', label=rn)
    ax.set_xlabel(f"val: paired Δ{METRIC_LABEL[args.metric]} vs {ref}")
    ax.set_ylabel(f"kinked: paired Δ{METRIC_LABEL[args.metric]} vs {ref}")
    ax.set_title("lower-left is better on both; labelled = Pareto front + pick", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2, loc='best')
    fig.tight_layout()
    pp = os.path.join(args.out, 'plot_joint_pareto.png')
    fig.savefig(pp, dpi=130)
    plt.close(fig)
    print(f"saved {pp}")


if __name__ == '__main__':
    main()
