"""
Summarise the min_steps study (submit_scripts/archive/submit_min_steps512.sh).

Each view folder holds links sSS_eEE_msNN -> the run at renoise fraction start SS/10 -> end EE/10
(start == end: constant renoising) with renoise.min_steps = NN, plus `norenoise` as the reference.
With scale_steps a renoised chain gets max(min_steps, ~10 x frac) gradient DDIM steps, so a
min_steps at or below a constant run's own step count is the same run as min_steps 2 (open marker).

Writes into each view folder (or into --out_dir, with _<dataset> appended, e.g. plot_min_steps_val512.png):
    min_steps.txt                 table; Δ = paired mean difference vs the same config at min_steps 2
    plot_min_steps.png            metric vs min_steps, one line per renoise config (mean ± SEM)
    plot_min_steps_paired.png     paired Δ|p_reco − p_true| vs min_steps 2 (mean ± paired SEM)

    python studies/study_scripts/plot_min_steps.py studies/results/val512_min_steps studies/results/kinked512_min_steps
    python studies/study_scripts/plot_min_steps.py studies/results/{val,kinked}512_min_steps --out_dir studies/study_plots/min_steps
"""
import argparse
import glob
import math
import os
import re

import numpy as np

from plot_renoise_window import METRICS, REF_COLOR, _load_run, _mean_sem, _style

TAG_RE = re.compile(r'^s(\d\d)_e(\d\d)_ms(\d\d)$')
# Color follows the config, so a view without some configs keeps the same colors
# (reference categorical palette, slots 1-5 in order). Markers differ too, since slots 3-5 are
# below 3:1 contrast on white.
STYLE = {
    (0.1, 0.1): ('#2a78d6', 'o'),
    (0.2, 0.2): ('#eb6834', 's'),
    (0.3, 0.3): ('#1baf7a', '^'),
    (0.5, 0.5): ('#eda100', 'D'),
    (1.0, 0.1): ('#e87ba4', 'v'),
}
SURFACE = 'white'


def base_steps(frac, full=10, t_max=999):
    """Gradient DDIM steps at this fraction with min_steps 2 (protoninfer.optimize._renoise_ddim_steps)."""
    t = max(1, int(frac * t_max))
    return min(full, max(2, math.ceil((full - 1) * t / t_max) + 1))


def label(s, e):
    return f'constant {s:.1f}' if s == e else f'step {s:.1f} → {e:.1f}'


def load_view(root):
    runs, ref = {}, None
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        if not os.path.exists(os.path.join(d, 'summary', 'summary.npz')):
            continue
        name = os.path.basename(d)
        m = TAG_RE.match(name)
        if m:
            s, e, ms = int(m.group(1)) / 10, int(m.group(2)) / 10, int(m.group(3))
            runs.setdefault((s, e), {})[ms] = _load_run(d)
        elif name == 'norenoise':
            ref = _load_run(d)
    if not runs:
        raise RuntimeError(f"No finished sSS_eEE_msNN runs under {root}")
    return runs, ref


def _out(root, name, out_dir=None):
    """<root>/<name>, or <out_dir>/<stem>_<dataset><ext> (dataset = view name minus _min_steps)."""
    if out_dir is None:
        return os.path.join(root, name)
    stem, ext = os.path.splitext(name)
    tag = re.sub(r'_min_steps$', '', os.path.basename(os.path.normpath(root)))
    return os.path.join(out_dir, f'{stem}_{tag}{ext}')


def _dp(r):
    return np.linalg.norm(r['resid'], axis=1)


def _paired(r, base):
    """Paired mean difference of |Δp| (r − base) and its SEM over events both runs share."""
    if base is None or len(_dp(r)) != len(_dp(base)):
        return np.nan, np.nan
    return _mean_sem(_dp(r) - _dp(base))


def _same_as_ms2(s, e, ms):
    return ms <= base_steps(e)


def write_table(runs, ref, root, out_dir=None):
    hdr = (f"{'config':18s} {'min_steps':>9s} {'DDIM':>5s} {'n':>4s} {'mean|Δp|':>14s} {'Δ vs ms 2':>14s} "
           f"{'mean|Δpz|':>9s} {'medSW':>6s} {'medEMD':>7s} {'steps':>5s} {'s/ev':>5s}")
    lines = [f"min_steps study: {os.path.abspath(root)}",
             "DDIM = gradient DDIM steps per optimizer step (step schedule: from min_steps up to 10);",
             "Δ = paired mean difference of |Δp| vs the same config at min_steps 2 (negative = better);",
             "'same run' = min_steps at or below the config's own step count, identical to min_steps 2.",
             "", hdr, '-' * len(hdr)]

    def row(name, ms, ddim, r, delta):
        m, sem = _mean_sem(_dp(r))
        return (f"{name:18s} {ms:>9s} {ddim:>5s} {len(_dp(r)):4d} {m:8.1f} ± {sem:3.1f} {delta:>14s} "
                f"{np.abs(r['resid'][:, 2]).mean():9.1f} {np.median(r['sw']):6.3f} "
                f"{np.nanmedian(r['emd']) if np.isfinite(r['emd']).any() else np.nan:7.4f} "
                f"{r['n_steps'].mean():5.1f} {r['elapsed'].mean():5.1f}")

    for (s, e) in sorted(runs, key=lambda k: (k[0] != k[1], k[0])):
        base = runs[(s, e)].get(2)
        for ms in sorted(runs[(s, e)]):
            r = runs[(s, e)][ms]
            ddim = str(max(ms, base_steps(s))) if s == e else f"{max(ms, 2)}-10"
            if ms == 2:
                delta = 'base'
            elif _same_as_ms2(s, e, ms):
                delta = 'same run'
            else:
                d, sem = _paired(r, base)
                delta = f"{d:+6.1f} ± {sem:3.1f}" if np.isfinite(d) else 'no ms 2 run'
            lines.append(row(label(s, e), str(ms), ddim, r, delta))
    if ref is not None:
        lines.append(row('norenoise', '—', '10', ref, ''))
    text = '\n'.join(lines)
    print(text)
    with open(_out(root, 'min_steps.txt', out_dir), 'w') as f:
        f.write(text + '\n')


def _x(all_ms):
    """Evenly spaced x positions for the min_steps values present."""
    return {ms: i for i, ms in enumerate(all_ms)}


def _draw_config(ax, xs, ys, errs, open_mask, color, marker, lab):
    ax.errorbar(xs, ys, yerr=errs, color=color, lw=2, capsize=3, zorder=3, fmt='-', label=None)
    for x, y, hollow in zip(xs, ys, open_mask):
        ax.plot(x, y, marker=marker, ms=8, color=color, mfc=SURFACE if hollow else color,
                mew=2, zorder=4, ls='none')
    ax.plot([], [], color=color, marker=marker, ms=8, lw=2, label=lab)   # legend entry


def plot_metrics(runs, ref, root, title, out_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    all_ms = sorted({ms for v in runs.values() for ms in v})
    X = _x(all_ms)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, (key, (fn, lab)) in zip(axes.flat, METRICS.items()):
        for (s, e) in sorted(runs, key=lambda k: (k[0] != k[1], k[0])):
            color, marker = STYLE.get((s, e), ('#6b6b66', 'x'))
            mss = sorted(runs[(s, e)])
            ms_ = np.array([_mean_sem(fn(runs[(s, e)][ms])) for ms in mss])
            _draw_config(ax, [X[ms] for ms in mss], ms_[:, 0], ms_[:, 1],
                         [ms != 2 and _same_as_ms2(s, e, ms) for ms in mss], color, marker, label(s, e))
        if ref is not None:
            m, sem = _mean_sem(fn(ref))
            if np.isfinite(m):
                ax.axhline(m, color=REF_COLOR, ls='--', lw=1.5, label='no renoise', zorder=2)
                ax.axhspan(m - sem, m + sem, color=REF_COLOR, alpha=0.12, lw=0, zorder=1)
        ax.set_xticks(range(len(all_ms)))
        ax.set_xticklabels([str(ms) for ms in all_ms])
        ax.set_xlabel('renoise.min_steps')
        ax.set_ylabel(f'Mean {lab}')
        _style(ax)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'{title}: effect of renoise.min_steps (mean ± SEM over events; '
                 f'open marker = same run as min_steps 2)')
    fig.tight_layout()
    out = _out(root, 'plot_min_steps.png', out_dir)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_paired(runs, root, title, out_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    all_ms = sorted({ms for v in runs.values() for ms in v})
    X = _x(all_ms)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axhline(0, color=REF_COLOR, lw=1.2, zorder=2)
    for (s, e) in sorted(runs, key=lambda k: (k[0] != k[1], k[0])):
        base = runs[(s, e)].get(2)
        if base is None:
            continue
        color, marker = STYLE.get((s, e), ('#6b6b66', 'x'))
        mss = sorted(runs[(s, e)])
        d = np.array([(0.0, 0.0) if ms == 2 else _paired(runs[(s, e)][ms], base) for ms in mss])
        _draw_config(ax, [X[ms] for ms in mss], d[:, 0], d[:, 1],
                     [ms != 2 and _same_as_ms2(s, e, ms) for ms in mss], color, marker, label(s, e))
    ax.set_xticks(range(len(all_ms)))
    ax.set_xticklabels([str(ms) for ms in all_ms])
    ax.set_xlabel('renoise.min_steps')
    ax.set_ylabel('Δ mean |p_reco − p_true| vs min_steps 2 (MeV)')
    ax.set_title(f'{title}: paired change (mean ± paired SEM; below 0 = better)', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    out = _out(root, 'plot_min_steps_paired.png', out_dir)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('views', nargs='+', help='view folders, e.g. studies/results/val512_min_steps')
    ap.add_argument('--out_dir', help='write here instead of into each view folder')
    args = ap.parse_args()
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    for root in args.views:
        title = os.path.basename(os.path.normpath(root))
        try:
            runs, ref = load_view(root)
        except RuntimeError as err:
            print(err)
            continue
        write_table(runs, ref, root, args.out_dir)
        plot_metrics(runs, ref, root, title, args.out_dir)
        plot_paired(runs, root, title, args.out_dir)


if __name__ == '__main__':
    main()
