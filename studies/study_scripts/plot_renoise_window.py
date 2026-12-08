"""
Summarise a renoise-window study (archive/submit_renoise_window.sh, archive/submit_val512_renoise_window.sh,
and the *_renoise_window / *_renoise_lr roots of submit_val512_renoise_sweep.sh /
submit_kinked512_renoise_sweep.sh / submit_dual_val256_renoise_sweep.sh).

Each run sSS_eEE goes from start = SS/10 to end = EE/10 with the root's renoise schedule, read from
the runs' config.yaml:
    step  frac = end + (start - end) * clip(|Δp| / step_ref, 0, 1)
    lr    frac = end + (start - end) * (lr - lr_min) / (lr_max - lr_min)   (cosine LR: start -> end at iteration 40)
start == end is constant renoising.  The `norenoise` run is drawn as a dashed gray reference.

Writes into <results_root>/:
    renoise_window.txt           table of every run
    plot_renoise_window.png      metric vs start fraction, one line per end fraction (mean ± SEM)
    plot_renoise_window_heatmap.png   the same metrics as start x end grids (means)

    python studies/study_scripts/plot_renoise_window.py studies/results/val128_renoise_window
    python studies/study_scripts/plot_renoise_window.py studies/results/kinked64_renoise_window
    python studies/study_scripts/plot_renoise_window.py studies/results/val512_renoise_window
"""
import argparse
import glob
import os
import re

import numpy as np
import yaml

TAG_RE = re.compile(r'^s(\d\d)_e(\d\d)$')
# End fraction is ordered, so one-hue blue ramp (light -> dark = low -> high end), not categorical hues.
# Steps 250-700 of the sequential blue ramp; spread over however many end values are present.
END_RAMP = ['#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6',
            '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
REF_COLOR = '#6b6b66'

# schedule of the off-diagonal runs -> (title phrase, start-fraction axis label)
SCHEDULE_TEXT = {
    'step': ('step renoise window', 'Start fraction (|Δp| ≥ step_ref)'),
    'lr':   ('LR-tracking renoise window', 'Start fraction (first step, lr = lr_max)'),
}

# key -> (per-event array from a run, panel label). resid uses |pz| unless the run is a dual xy + xz fit.
METRICS = {
    'dp':      (lambda r: np.linalg.norm(r['resid'], axis=1), '|p_reco − p_true| (MeV), |pz| unless dual'),
    'dpx':     (lambda r: np.abs(r['resid'][:, 0]),           '|Δpx| (MeV)'),
    'dpy':     (lambda r: np.abs(r['resid'][:, 1]),           '|Δpy| (MeV)'),
    'dpz':     (lambda r: np.abs(r['resid'][:, 2]),           '|Δ|pz|| (MeV), signed pz if dual'),
    'sw':      (lambda r: r['sw'],                            'Final SW loss'),
    'emd':     (lambda r: r['emd'],                           'Re-scored Sinkhorn EMD'),
    'n_steps': (lambda r: r['n_steps'],                       'Optimizer steps per event'),
    'elapsed': (lambda r: r['elapsed'],                       'Inference time per event (s)'),
}


def _load_run(run_dir):
    z = np.load(os.path.join(run_dir, 'summary', 'summary.npz'))
    n = len(z['elapsed'])
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    final = z['final_momentum'].reshape(n, 3).astype(float)
    truth = z['truth_momentum'].reshape(n, 3).astype(float)
    if not str(cfg.get('study')).startswith('dual'):   # single view: pz sign unmeasurable, use |pz|
        final[:, 2], truth[:, 2] = np.abs(final[:, 2]), np.abs(truth[:, 2])
    r = dict(
        name    = os.path.basename(run_dir),
        resid   = final - truth,
        sw      = z['final_emds'],     # final value of the run's loss (sw)
        n_steps = z['n_steps'],
        elapsed = z['elapsed'],
    )
    ev = os.path.join(run_dir, 'summary', 'eval.npz')
    r['emd'] = np.load(ev)['emd'] if os.path.exists(ev) else np.full(n, np.nan)
    r['schedule'] = cfg['inference']['renoise']['schedule']
    return r


def _schedule(grid):
    """Renoise schedule of the off-diagonal runs (the start == end diagonal is constant renoising)."""
    return next((r['schedule'] for (s, e), r in grid.items() if s != e), 'step')


def _mean_sem(v):
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def load_study(root):
    grid, ref = {}, None
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        if not os.path.exists(os.path.join(d, 'summary', 'summary.npz')):
            continue
        name = os.path.basename(d)
        m = TAG_RE.match(name)
        if m:
            grid[(int(m.group(1)) / 10, int(m.group(2)) / 10)] = _load_run(d)
        elif name == 'norenoise':
            ref = _load_run(d)
    if not grid:
        raise RuntimeError(f"No finished sSS_eEE runs under {root}")
    return grid, ref


def write_table(grid, ref, root):
    hdr = (f"{'run':10s} {'start':>5s} {'end':>4s} {'n':>4s} {'mean|Δp|':>9s} {'med|Δp|':>8s} "
           f"{'mean|Δpz|':>9s} {'medSW':>7s} {'medEMD':>7s} {'steps':>6s} {'s/ev':>6s}")
    lines = [f"Renoise-window study: {os.path.abspath(root)}", "", hdr, '-' * len(hdr)]

    def row(name, s, e, r):
        dp = np.linalg.norm(r['resid'], axis=1)
        return (f"{name:10s} {s:>5s} {e:>4s} {len(dp):4d} {dp.mean():9.1f} {np.median(dp):8.1f} "
                f"{np.abs(r['resid'][:, 2]).mean():9.1f} {np.median(r['sw']):7.3f} "
                f"{np.nanmedian(r['emd']) if np.isfinite(r['emd']).any() else np.nan:7.4f} "
                f"{r['n_steps'].mean():6.1f} {r['elapsed'].mean():6.1f}")

    for (s, e) in sorted(grid, key=lambda k: (-k[0], k[1])):
        lines.append(row(grid[(s, e)]['name'], f"{s:.1f}", f"{e:.1f}", grid[(s, e)]))
    if ref is not None:
        lines.append(row('norenoise', '—', '—', ref))
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(root, 'renoise_window.txt'), 'w') as f:
        f.write(text + '\n')


def _style(ax):
    ax.grid(color='#e4e4e0', linewidth=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot_lines(grid, ref, root, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sched_title, start_label = SCHEDULE_TEXT[_schedule(grid)]
    starts = sorted({s for s, _ in grid})
    ends = sorted({e for _, e in grid})
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, (key, (fn, label)) in zip(axes.flat, METRICS.items()):
        idx = np.round(np.linspace(0, len(END_RAMP) - 1, len(ends))).astype(int)
        for j, e in enumerate(ends):
            xs = [s for s in starts if (s, e) in grid]
            ms = np.array([_mean_sem(fn(grid[(s, e)])) for s in xs])
            ax.errorbar(xs, ms[:, 0], yerr=ms[:, 1], color=END_RAMP[idx[j]], marker='o',
                        ms=6, lw=2, capsize=3, label=f'end = {e:.1f}', zorder=3)
        if ref is not None:
            m, sem = _mean_sem(fn(ref))
            if np.isfinite(m):
                ax.axhline(m, color=REF_COLOR, ls='--', lw=1.5, label='no renoise', zorder=2)
                ax.axhspan(m - sem, m + sem, color=REF_COLOR, alpha=0.12, lw=0, zorder=1)
        ax.set_xlabel(start_label)
        ax.set_ylabel(f'Mean {label}')
        ax.set_xticks(starts)
        _style(ax)
    axes.flat[0].legend(frameon=False, fontsize=8, ncol=2 if len(ends) > 5 else 1)
    fig.suptitle(f'{title}: {sched_title} (mean ± SEM over events; end = start is constant renoising)')
    fig.tight_layout()
    out = os.path.join(root, 'plot_renoise_window.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_heatmaps(grid, root, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    starts = sorted({s for s, _ in grid}, reverse=True)
    ends = sorted({e for _, e in grid})
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, (key, (fn, label)) in zip(axes.flat, METRICS.items()):
        M = np.full((len(starts), len(ends)), np.nan)
        for i, s in enumerate(starts):
            for j, e in enumerate(ends):
                if (s, e) in grid:
                    M[i, j] = _mean_sem(fn(grid[(s, e)]))[0]
        im = ax.imshow(M, cmap='Blues_r', aspect='auto')   # light = high (worse / slower)
        if np.isfinite(M).any():
            best = np.unravel_index(np.nanargmin(M), M.shape)
            for i in range(len(starts)):
                for j in range(len(ends)):
                    if np.isfinite(M[i, j]):
                        fmt = f'{M[i, j]:.3f}' if key in ('sw', 'emd') else f'{M[i, j]:.1f}'
                        dark = M[i, j] < np.nanmin(M) + 0.5 * (np.nanmax(M) - np.nanmin(M) + 1e-12)
                        ax.text(j, i, fmt, ha='center', va='center', fontsize=8,
                                color='white' if dark else '#1c1c1c',
                                fontweight='bold' if (i, j) == best else 'normal')
        ax.set_xticks(range(len(ends)))
        ax.set_xticklabels([f'{e:.1f}' for e in ends])
        ax.set_yticks(range(len(starts)))
        ax.set_yticklabels([f'{s:.1f}' for s in starts])
        ax.set_xlabel('End fraction')
        ax.set_ylabel('Start fraction')
        ax.set_title(f'Mean {label}', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.08)
    fig.suptitle(f'{title}: {SCHEDULE_TEXT[_schedule(grid)][0]} (bold = lowest; diagonal = constant)')
    fig.tight_layout()
    out = os.path.join(root, 'plot_renoise_window_heatmap.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results_root')
    args = ap.parse_args()
    root = args.results_root
    title = os.path.basename(os.path.normpath(root))
    grid, ref = load_study(root)
    write_table(grid, ref, root)
    plot_lines(grid, ref, root, title)
    plot_heatmaps(grid, root, title)


if __name__ == '__main__':
    main()
