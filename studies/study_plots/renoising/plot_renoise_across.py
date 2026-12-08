"""
Which renoising config works best across datasets (val, kinked, dual val, dual kinked)?

For every config run on two or more datasets, the paired change in each dataset's accuracy metric vs
its own no-renoise run (|Δp_xy| for xy fits, |Δp| for dual fits; see renoise_runs.primary_metric) is
put on a common scale as a percentage of that no-renoise mean error, and the cost as the ratio of time
per event to no renoise. Configs are ranked by their worst dataset (the robust choice), then by the mean.

Writes into this folder:
    renoise_across.txt                  coverage per dataset, then every shared config, robust-best first
    plot_renoise_across.png             shared configs: relative Δ accuracy and time ratio per dataset
    plot_renoise_across_scatter.png     relative Δ on one dataset vs another, per pair of datasets

    python studies/study_plots/renoising/plot_renoise_across.py
    python studies/study_plots/renoising/plot_renoise_across.py val512 kinked512 dual_val256 --top 25
"""
import argparse
import itertools
import os

import numpy as np

from renoise_runs import (FAMILY_STYLE, HERE, METRICS, REF_COLOR, available_datasets, dataset_label, label,
                          load_dataset, mean_sem, paired, primary_metric, ref_of, style_ax)

DEFAULT_CFG = ('step', 1.0, 0.1, 2)
# Datasets are the series in these plots: reference categorical slots 1-4 in fixed order, plus markers.
DATASET_STYLE = [('#2a78d6', 'o'), ('#eb6834', 's'), ('#1baf7a', '^'), ('#eda100', 'D')]


def relative(prefix, runs):
    """{cfg: (rel Δ %, SEM %, time ratio)} vs this dataset's no-renoise run."""
    ref = ref_of(runs)
    if ref is None:
        return {}
    prim = primary_metric(ref['dual'])
    base = mean_sem(METRICS[prim][0](ref))[0]
    t_ref = ref['elapsed'].mean()
    out = {}
    for c, r in runs.items():
        if c[0] == 'none':
            continue
        d, s = paired(r, ref, prim)
        if np.isfinite(d):
            out[c] = (100 * d / base, 100 * s / base, r['elapsed'].mean() / t_ref)
    return out


def coverage(prefix, runs):
    by = lambda f, ms=None: sum(c[0] == f and (ms is None or c[3] == ms) for c in runs)
    mss = sorted({c[3] for c in runs if c[0] != 'none'})
    ref = ref_of(runs)
    prim = primary_metric(ref['dual']) if ref is not None else '?'
    return (f"  {prefix:16s} {dataset_label(prefix):26s} ranked on {METRICS.get(prim, ('', prim))[1]:8s} "
            f"no renoise: {'yes' if ref is not None else 'NO '}  at ms2: constant {by('constant', 2):2d}/10, "
            f"step {by('step', 2):2d}/45, lr {by('lr', 2):2d}/45;  "
            f"min_steps run: {', '.join(map(str, mss))}")


def write_table(prefixes, rel, shared, cov_lines):
    hdr = f"{'config':24s} {'worst %':>8s} {'mean %':>7s} " + ' '.join(f'{p[:15]:>23s}' for p in prefixes)
    lines = ["Renoising configs across datasets",
             "Δ% = paired change in the dataset's accuracy metric vs its own no-renoise run, as % of that run's",
             "mean error (negative = better), ± paired SEM; tN.NN = time per event / no renoise (packing-",
             "dependent). Ranked by the worst dataset, then the mean, over the datasets each config was run on.",
             "", "Coverage (what has finished):", *cov_lines, "",
             "Configs run on at least 2 datasets (those on more datasets first):",
             hdr, '-' * len(hdr)]
    for c in shared:
        vals = [rel[p][c][0] for p in prefixes if c in rel[p]]
        cells = [f"{rel[p][c][0]:+6.1f} ± {rel[p][c][1]:3.1f} t{rel[p][c][2]:4.2f}" if c in rel[p] else '—'
                 for p in prefixes]
        lines.append(f"{label(c):24s} {max(vals):+8.1f} {np.mean(vals):+7.1f} " + ' '.join(f'{x:>23s}' for x in cells)
                     + ('   <- current default' if c == DEFAULT_CFG else ''))
    text = '\n'.join(lines)
    out = os.path.join(HERE, 'renoise_across.txt')
    with open(out, 'w') as f:
        f.write(text + '\n')
    print(text if len(lines) < 60 else '\n'.join(lines[:60]) + f'\n... ({len(lines) - 60} more rows)')
    print(f"Saved {out}")


def _shared(prefixes, rel):
    """Configs on >= 2 datasets: those on more datasets first, then by worst Δ%, then mean Δ%."""
    cfgs = {c for p in prefixes for c in rel[p]}
    out = []
    for c in cfgs:
        vals = [rel[p][c][0] for p in prefixes if c in rel[p]]
        if len(vals) >= 2:
            out.append((-len(vals), max(vals), np.mean(vals), c))
    return [c for *_, c in sorted(out)]


def plot_forest(prefixes, rel, shared, top):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    show = shared[:top] + [c for c in [DEFAULT_CFG] if c in shared[top:]]
    y = np.arange(len(show))[::-1]
    off = np.linspace(-0.22, 0.22, len(prefixes)) if len(prefixes) > 1 else [0.0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.42 * len(show) + 2.4), sharey=True,
                             gridspec_kw=dict(width_ratios=[2, 1]))
    for k, p in enumerate(prefixes):
        color, marker = DATASET_STYLE[k % len(DATASET_STYLE)]
        for yi, c in zip(y, show):
            if c not in rel[p]:
                continue
            d, s, t = rel[p][c]
            axes[0].errorbar(d, yi + off[k], xerr=s, color=color, lw=2, capsize=3, fmt='none', zorder=3)
            axes[0].plot(d, yi + off[k], marker=marker, ms=7, color=color, ls='none', zorder=4)
            axes[1].plot(t, yi + off[k], marker=marker, ms=7, color=color, ls='none', zorder=4)
    axes[0].axvline(0, color=REF_COLOR, lw=1.5, ls='--', zorder=2)
    axes[1].axvline(1, color=REF_COLOR, lw=1.5, ls='--', zorder=2)
    axes[0].set_xlabel('Δ accuracy vs no renoise (% of no-renoise mean error; left = better)')
    axes[1].set_xlabel('Time per event / no renoise (left = faster)')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(c) + (' (default)' if c == DEFAULT_CFG else '') for c in show], fontsize=9)
    for ax in axes:
        style_ax(ax)
    handles = [mlines.Line2D([], [], color=DATASET_STYLE[k % 4][0], marker=DATASET_STYLE[k % 4][1], ms=7, ls='none',
                             label=dataset_label(p)) for k, p in enumerate(prefixes)]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc='best')
    fig.suptitle(f'Renoising configs shared across datasets ({len(show)} of {len(shared)}), ordered by worst '
                 f'dataset (paired mean ± SEM; dashed = no renoise)', fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, 'plot_renoise_across.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def plot_scatter(prefixes, rel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    pairs = [(a, b) for a, b in itertools.combinations(prefixes, 2) if len(set(rel[a]) & set(rel[b])) >= 3]
    if not pairs:
        print("No pair of datasets shares 3+ configs yet; skipping the scatter plot")
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 5.4), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        common = sorted(set(rel[a]) & set(rel[b]))
        xa = np.array([rel[a][c][0] for c in common])
        yb = np.array([rel[b][c][0] for c in common])
        for c, xi, yi in zip(common, xa, yb):
            color, marker = FAMILY_STYLE[c[0]]
            ax.errorbar(xi, yi, xerr=rel[a][c][1], yerr=rel[b][c][1], color=color, lw=1, capsize=0,
                        fmt='none', alpha=0.6, zorder=3)
            ax.plot(xi, yi, marker=marker, ms=7, color=color, mfc='white' if c[3] != 2 else color, mew=2,
                    ls='none', zorder=4)
        # the configs that win on both get named
        both = [i for i in np.argsort(np.maximum(xa, yb))[:4]]
        for i in both:
            ax.annotate(label(common[i]), (xa[i], yb[i]), xytext=(5, -10), textcoords='offset points',
                        fontsize=7.5, color='#3d3d3a')
        ax.axhline(0, color=REF_COLOR, lw=1, ls='--', zorder=1)
        ax.axvline(0, color=REF_COLOR, lw=1, ls='--', zorder=1)
        ax.set_xlabel(f'{dataset_label(a)}: Δ % vs no renoise')
        ax.set_ylabel(f'{dataset_label(b)}: Δ % vs no renoise')
        ax.set_title(f'{len(common)} shared configs, Spearman ρ = {_spearman(xa, yb):.2f}\n'
                     f'lower-left = better than no renoise on both', fontsize=10)
        style_ax(ax)
    handles = [mlines.Line2D([], [], color=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1], ms=7, mew=2, ls='none',
                             label=f) for f in FAMILY_STYLE if any(c[0] == f for p in prefixes for c in rel[p])]
    handles.append(mlines.Line2D([], [], color=REF_COLOR, marker='o', ms=7, mew=2, mfc='white', ls='none',
                                 label='open = min_steps > 2'))
    axes[0][-1].legend(handles=handles, frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    out = os.path.join(HERE, 'plot_renoise_across_scatter.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='*', help=f'dataset prefixes (default: {available_datasets()})')
    ap.add_argument('--top', type=int, default=30, help='configs on the forest plot')
    args = ap.parse_args()
    prefixes = args.datasets or available_datasets()
    all_runs = {p: load_dataset(p) for p in prefixes}
    prefixes = [p for p in prefixes if all_runs[p]]
    rel = {p: relative(p, all_runs[p]) for p in prefixes}
    shared = _shared(prefixes, rel)
    write_table(prefixes, rel, shared, [coverage(p, all_runs[p]) for p in prefixes])
    if shared:
        plot_forest(prefixes, rel, shared, args.top)
        plot_scatter(prefixes, rel)


if __name__ == '__main__':
    main()
