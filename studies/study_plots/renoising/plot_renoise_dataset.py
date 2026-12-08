"""
Compare every renoising config run on one dataset: constant, step (|Δp|-driven) and lr (cosine-LR-
driven) schedules over the start x end grid, at every renoise.min_steps run, against no renoising.
Runs are found by renoise_runs.load_dataset (all <prefix>_renoise_window/_lr[_msN] and _min_steps roots).

Configs are ranked on the paired per-event change in the dataset's accuracy metric vs no renoising
(negative = better): |Δp_xy| for single-projection fits, where pz is barely constrained, and |Δp| for
dual xy+xz fits. The other residual, steps and time are shown alongside.

Writes into this folder, per dataset prefix P:
    renoise_P.txt                         every config, best first, with paired Δ ± SEM
    plot_renoise_leaderboard_P.png        top configs (+ the current default): Δ accuracy, steps, time
    plot_renoise_heatmap_P[_msN].png      start x end grids of paired Δ per schedule, and lr − step
    plot_renoise_pareto_P.png             accuracy vs time per event and vs optimizer steps

    python studies/study_plots/renoising/plot_renoise_dataset.py                 # every dataset found
    python studies/study_plots/renoising/plot_renoise_dataset.py val512 kinked512 --top 25
"""
import argparse
import re
import os

import numpy as np

from renoise_runs import (FAMILY_STYLE, HERE, METRICS, REF_COLOR, SURFACE, available_datasets,
                          dataset_label, diverging_cmap, label, load_dataset, mean_sem, paired, primary_metric, ref_of,
                          style_ax)

DEFAULT_CFG = ('step', 1.0, 0.1, 2)   # configs/inference/default.yaml


def _metrics_for(dual):
    """(primary, secondary) accuracy metrics."""
    return ('dp', 'dpxy') if dual else ('dpxy', 'dp')


def _ranked(runs, ref, prim):
    cfgs = [c for c in runs if c[0] != 'none']
    return sorted(cfgs, key=lambda c: (np.nan_to_num(paired(runs[c], ref, prim)[0], nan=np.inf),
                                       mean_sem(METRICS[prim][0](runs[c]))[0]))


def _packing(run):
    """'4 runs per GPU' etc. from the queue's wall_time.txt, or '' if absent."""
    p = os.path.join(run['path'], 'wall_time.txt')
    if not os.path.exists(p):
        return ''
    m = re.search(r'(\d+) runs (?:per|sharing the) GPU', open(p).read())
    return f'{m.group(1)} per GPU' if m else ''


def write_table(prefix, runs, ref, prim, sec):
    _, plab, _ = METRICS[prim]
    _, slab, _ = METRICS[sec]
    hdr = (f"{'rank':>4s} {'config':24s} {'n':>4s} {'mean ' + plab:>13s} {'Δ ' + plab + ' vs ref':>17s} "
           f"{'Δ ' + slab + ' vs ref':>17s} {'mean|Δpz|':>9s} {'medEMD':>7s} {'steps':>5s} {'s/ev':>5s} {'packing':>9s}")
    lines = [f"Renoising configs on {prefix} ({dataset_label(prefix)}), {len(runs)} runs",
             f"Ranked on the paired per-event change in {plab} vs no renoising (negative = better).",
             "* = |Δ| > 2 paired SEM.  medEMD scores the best image of the run's own (renoised) chain, so it",
             "    favours renoising and is not a fair cross-config accuracy measure.",
             "s/ev depends on how many runs shared the GPU (packing column); compare it within one packing.",
             "", hdr, '-' * len(hdr)]

    def row(rank, c, r):
        m, sem = mean_sem(METRICS[prim][0](r))
        cells = []
        for k in (prim, sec):
            d, ds = paired(r, ref, k)
            cells.append('' if c[0] == 'none' else
                         f"{d:+7.1f} ± {ds:4.1f}{'*' if abs(d) > 2 * ds else ' '}" if np.isfinite(d) else 'not paired')
        emd = np.nanmedian(r['emd']) if np.isfinite(r['emd']).any() else np.nan
        return (f"{rank:>4s} {label(c):24s} {len(r['resid']):4d} {m:7.1f} ± {sem:3.1f} {cells[0]:>17s} {cells[1]:>17s} "
                f"{np.abs(r['resid'][:, 2]).mean():9.1f} {emd:7.4f} {r['n_steps'].mean():5.1f} "
                f"{r['elapsed'].mean():5.1f} {_packing(r):>9s}")

    if ref is not None:
        lines.append(row('ref', ('none', 0.0, 0.0, 0), ref))
    for i, c in enumerate(_ranked(runs, ref, prim)):
        lines.append(row(str(i + 1), c, runs[c]) + ('   <- current default' if c == DEFAULT_CFG else ''))
    text = '\n'.join(lines)
    out = os.path.join(HERE, f'renoise_{prefix}.txt')
    with open(out, 'w') as f:
        f.write(text + '\n')
    print('\n'.join(lines[:20]) + (f"\n... ({len(lines) - 20} more rows)" if len(lines) > 20 else ''))
    print(f"Saved {out}")


def _marker(ax, x, y, c, xerr=None, size=8):
    color, marker = FAMILY_STYLE[c[0]]
    if xerr is not None:
        ax.errorbar(x, y, xerr=xerr, color=color, lw=2, capsize=3, fmt='none', zorder=3)
    ax.plot(x, y, marker=marker, ms=size, color=color, mfc=SURFACE if c[3] != 2 else color,
            mew=2, ls='none', zorder=4)


def _family_legend(ax, families, loc='lower right'):
    import matplotlib.lines as mlines
    h = [mlines.Line2D([], [], color=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1], ms=8, mew=2, ls='none',
                       label=f) for f in ('constant', 'step', 'lr') if f in families]
    h.append(mlines.Line2D([], [], color=REF_COLOR, marker='o', ms=8, mew=2, mfc=SURFACE, ls='none',
                           label='open = min_steps > 2'))
    ax.legend(handles=h, frameon=False, fontsize=8, loc=loc)


def plot_leaderboard(prefix, runs, ref, prim, sec, top):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ranked = _ranked(runs, ref, prim)
    show = ranked[:top] + [c for c in [DEFAULT_CFG] if c in runs and c not in ranked[:top]]
    show += [c for c in ranked[-3:] if c not in show]          # the worst few, for scale
    y = np.arange(len(show))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(17, 0.32 * len(show) + 2.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.6, 1.6, 1, 1]))
    panels = [(prim, True), (sec, True), ('n_steps', False), ('elapsed', False)]
    for ax, (k, delta) in zip(axes, panels):
        for yi, c in zip(y, show):
            m, s = paired(runs[c], ref, k) if delta else mean_sem(METRICS[k][0](runs[c]))
            _marker(ax, m, yi, c, xerr=s)
        if delta:
            ax.axvline(0, color=REF_COLOR, lw=1.5, ls='--', zorder=2)
            ax.set_xlabel(f'Δ mean {METRICS[k][1]} vs no renoise (MeV)')
        else:
            if ref is not None:
                m, s = mean_sem(METRICS[k][0](ref))
                ax.axvline(m, color=REF_COLOR, lw=1.5, ls='--', zorder=2)
                ax.axvspan(m - s, m + s, color=REF_COLOR, alpha=0.12, lw=0, zorder=1)
            ax.set_xlabel(f'Mean {METRICS[k][2].lower()}' if k == 'n_steps' else 'Mean s/event')
        style_ax(ax)
    # a gap line between the top configs and the worst few
    n_top = len(show) - len([c for c in ranked[-3:] if c in show and c not in ranked[:top]])
    if n_top < len(show):
        for ax in axes:
            ax.axhline(y[n_top - 1] - 0.5, color='#b4b4af', lw=1, ls=':')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(c) + (' (default)' if c == DEFAULT_CFG else '') for c in show], fontsize=9)
    axes[0].set_title(f'Ranking metric: {METRICS[prim][1]} (left of 0 = better)', fontsize=10)
    axes[1].set_title(f'{METRICS[sec][1]}', fontsize=10)
    axes[2].set_title('Optimizer steps', fontsize=10)
    axes[3].set_title('Time (packing-dependent)', fontsize=10)
    _family_legend(axes[0], {c[0] for c in show})
    fig.suptitle(f'{dataset_label(prefix)}: top {min(top, len(ranked))} of {len(ranked)} renoising configs, '
                 f'then the worst 3 (paired mean ± SEM over events; dashed = no renoise)', fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, f'plot_renoise_leaderboard_{prefix}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_heatmaps(prefix, runs, ref, prim, sec, ms):
    """Rows: paired Δ primary, Δ secondary, mean steps. Columns: step, lr, lr − step (where present).
    The diagonal (start == end) is the constant run in every schedule column."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scheds = [s for s in ('step', 'lr') if sum(c[0] == s and c[3] == ms for c in runs) >= 3]
    if not scheds:
        return
    grid = lambda sched, s, e: runs.get(('constant', s, s, ms) if s == e else (sched, s, e, ms))
    fr = sorted({c[1] for c in runs if c[3] == ms and c[0] != 'none'} | {c[2] for c in runs if c[3] == ms and c[0] != 'none'})
    starts, ends = fr[::-1], fr
    cols = scheds + (['lr − step'] if len(scheds) == 2 else [])
    rows = [(prim, 'delta'), (sec, 'delta'), ('n_steps', 'mean')]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(5.6 * len(cols) + 1, 4.6 * len(rows)), squeeze=False)
    div = diverging_cmap()

    for ri, (k, kind) in enumerate(rows):
        Ms, Ss = [], []
        for col in cols:
            M, S = np.full((len(starts), len(ends)), np.nan), np.full((len(starts), len(ends)), np.nan)
            for i, s in enumerate(starts):
                for j, e in enumerate(ends):
                    if e > s:
                        continue
                    if col == 'lr − step':
                        a, b = grid('lr', s, e), grid('step', s, e)
                        if a is not None and b is not None and s != e:
                            if kind == 'mean':
                                M[i, j] = mean_sem(METRICS[k][0](a) - METRICS[k][0](b))[0]
                            else:
                                M[i, j], S[i, j] = paired(a, b, k)
                        continue
                    r = grid(col, s, e)
                    if r is None:
                        continue
                    if kind == 'delta':
                        M[i, j], S[i, j] = paired(r, ref, k)
                    else:
                        M[i, j] = mean_sem(METRICS[k][0](r))[0]
            Ms.append(M)
            Ss.append(S)
        # One color scale per row, shared by the schedule columns so they compare directly. Diverging
        # scales saturate at the 75th percentile of |Δ| (min 3) so the near-zero configs keep
        # contrast; the printed numbers are exact. The lr − step column gets its own symmetric scale.
        sched_vals = np.concatenate([M[np.isfinite(M)] for M, c in zip(Ms, cols) if c != 'lr − step'] + [[np.nan]])
        for ci, (col, M, S) in enumerate(zip(cols, Ms, Ss)):
            ax = axes[ri, ci]
            is_diff_col = col == 'lr − step'
            if is_diff_col:
                v = max(1.0, np.nanpercentile(np.abs(M), 90)) if np.isfinite(M).any() else 1.0
                im = ax.imshow(M, cmap=div, vmin=-v, vmax=v, aspect='auto')
                cb_label = f'Δ {METRICS[k][1]}'
            elif kind == 'delta':
                v = max(3.0, np.nanpercentile(np.abs(sched_vals), 75))
                im = ax.imshow(M, cmap=div, vmin=-v, vmax=v, aspect='auto')
                cb_label = f'Δ {METRICS[k][1]} (MeV)'
            else:
                im = ax.imshow(M, cmap='Blues', vmin=np.nanmin(sched_vals), vmax=np.nanmax(sched_vals), aspect='auto')
                cb_label = METRICS[k][1]
            for i in range(len(starts)):
                for j in range(len(ends)):
                    if np.isfinite(M[i, j]):
                        sig = np.isfinite(S[i, j]) and abs(M[i, j]) > 2 * S[i, j]
                        lo, hi = im.get_clim()
                        frac = (M[i, j] - lo) / (hi - lo + 1e-12)
                        dark = frac > 0.72 or (im.cmap is div and frac < 0.28)
                        ax.text(j, i, f'{M[i, j]:+.1f}' if kind == 'delta' or is_diff_col else f'{M[i, j]:.1f}',
                                ha='center', va='center', fontsize=7.5, color='white' if dark else '#1c1c1c',
                                fontweight='bold' if sig else 'normal')
            ax.set_xticks(range(len(ends)))
            ax.set_xticklabels([f'{e:.1f}' for e in ends])
            ax.set_yticks(range(len(starts)))
            ax.set_yticklabels([f'{s:.1f}' for s in starts])
            ax.set_xlabel('End fraction')
            ax.set_ylabel('Start fraction')
            what = (f'Δ {METRICS[k][1]} vs no renoise' if kind == 'delta' else f'mean {METRICS[k][1]}')
            if is_diff_col:
                what = f'{METRICS[k][1]}: lr − step (paired)'
            ax.set_title(f'{col}: {what}' if not is_diff_col else what, fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.06, label=cb_label)
    ms_txt = '' if ms == 2 else f', min_steps {ms}'
    fig.suptitle(f'{dataset_label(prefix)}{ms_txt}\ndiagonal = constant renoising; blue = better than the reference\n'
                 f'bold = |Δ| > 2 paired SEM; colors saturate, numbers are exact', fontsize=10)
    fig.tight_layout()
    out = os.path.join(HERE, f'plot_renoise_heatmap_{prefix}{"" if ms == 2 else f"_ms{ms}"}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def _pareto(xs, ys):
    """Indices on the lower-left front (lower is better on both), in increasing x."""
    order = np.argsort(xs)
    front, best = [], np.inf
    for i in order:
        if ys[i] < best:
            front.append(i)
            best = ys[i]
    return front


def plot_pareto(prefix, runs, ref, prim):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfgs = [c for c in runs if c[0] != 'none']
    y = np.array([mean_sem(METRICS[prim][0](runs[c]))[0] for c in cfgs])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, k in zip(axes, ('elapsed', 'n_steps')):
        x = np.array([mean_sem(METRICS[k][0](runs[c]))[0] for c in cfgs])
        for xi, yi, c in zip(x, y, cfgs):
            _marker(ax, xi, yi, c, size=7)
        front = _pareto(x, y)
        ax.plot(x[front], y[front], color='#1c1c1c', lw=1.2, zorder=2, drawstyle='steps-post')
        # label front points, skipping any that would land on an already-labelled one
        dx, dy, placed = np.ptp(x) + 1e-9, np.ptp(y) + 1e-9, []
        for i in front:
            if all(abs(x[i] - px) / dx > 0.12 or abs(y[i] - py) / dy > 0.04 for px, py in placed):
                ax.annotate(label(cfgs[i]), (x[i], y[i]), xytext=(6, 4), textcoords='offset points',
                            fontsize=8, color='#3d3d3a')
                placed.append((x[i], y[i]))
        if ref is not None:
            rx, ry = mean_sem(METRICS[k][0](ref))[0], mean_sem(METRICS[prim][0](ref))[0]
            ax.plot(rx, ry, marker='*', ms=15, color=REF_COLOR, ls='none', zorder=5)
            ax.annotate('no renoise', (rx, ry), xytext=(6, -12), textcoords='offset points', fontsize=8, color=REF_COLOR)
            ax.axhline(ry, color=REF_COLOR, lw=1, ls='--', zorder=1)
        ax.set_xlabel(METRICS[k][2])
        style_ax(ax)
    axes[0].set_ylabel(f'Mean {METRICS[prim][2]}')
    # The worst low-fraction runs sit far above everything else; cap the y-range at the 85th percentile
    # (always keeping no renoise) so the competitive configs near the bottom keep their resolution.
    ry = mean_sem(METRICS[prim][0](ref))[0] if ref is not None else y.min()
    lo, hi = min(y.min(), ry), max(np.percentile(y, 85), ry)
    axes[0].set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    _family_legend(axes[1], {c[0] for c in cfgs}, loc='upper right')
    fig.suptitle(f'{dataset_label(prefix)}: accuracy vs cost (black = Pareto front, lower-left is better; '
                 f'time depends on GPU packing; y-range capped, worst runs off the top)', fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, f'plot_renoise_pareto_{prefix}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='*',
                    help=f'dataset prefixes (default: every current-config one found: {available_datasets()}; '
                         f'legacy val128 / kinked64 only when named)')
    ap.add_argument('--top', type=int, default=20, help='configs on the leaderboard plot')
    args = ap.parse_args()
    for prefix in args.datasets or available_datasets():
        runs = load_dataset(prefix)
        if not runs:
            print(f"[{prefix}] no finished runs")
            continue
        ref = ref_of(runs)
        if ref is None:
            print(f"[{prefix}] no norenoise run: paired Δ columns will be empty")
        dual = next(iter(runs.values()))['dual']
        prim, sec = _metrics_for(dual)
        print(f"\n[{prefix}] {len(runs)} runs, ranking on {METRICS[prim][1]}")
        write_table(prefix, runs, ref, prim, sec)
        plot_leaderboard(prefix, runs, ref, prim, sec, args.top)
        for ms in sorted({c[3] for c in runs if c[0] != 'none'}):
            plot_heatmaps(prefix, runs, ref, prim, sec, ms)
        plot_pareto(prefix, runs, ref, prim)


if __name__ == '__main__':
    main()
