#!/usr/bin/env python3
"""
Two-proton report (ROADMAP P6): how well the 2-track fit recovers both protons vs their 3D opening
angle, and whether renoising (whose clean latent is encoded from the summed image and shared by both
tracks, protoninfer/optimize.py) helps or hurts compared with no renoise, paired event by event.

Each run is a results folder <root>/<arm>-seed<N> from submit_proton_pairs.sh (study multi_proton on
datasets/multi_proton/p2_val.npz). Arms are compared paired (same events, same seed) against --ref.

Metrics, per event, single view so pz is folded (|pz|) on both fit and truth (CLAUDE.md):
  fitted tracks are matched to the true tracks by the permutation with the smaller summed folded
  |Δp| (2 tracks: identity or swap). Then per event: mean over the two tracks of folded |Δp| (MeV/c),
  folded 3D angle and xy angle (deg), and the worse track's 3D angle. "init" is each run's step-0 guess
  (the hull), matched the same way.
Rows: all events and 3D opening-angle bins (the file has 16 pairs per degree below 10°, 12 per 10°
above). Paired Δ = arm − ref, mean ± SEM, with a paired-bootstrap P(arm better).

Login node or CPU (reads summary.npz and events.tar.gz, seconds):
  python studies/study_scripts/proton_pairs_report.py studies/results/pp256
  -> studies/study_plots/proton_pairs/{proton_pairs.txt, plot_proton_pairs_report.png}
"""
import argparse
import glob
import io
import os
import re
import tarfile
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO_ROOT, 'studies', 'study_plots', 'proton_pairs')
ANGLE_BINS = [(0, 2), (2, 5), (5, 10), (10, 30), (30, 90)]
N_BOOT = 10000


def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def angle(a, b):
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def matched_metrics(fit, truth):
    """fit, truth (N, 2, 3) -> per-event dict, tracks matched by the cheaper permutation (folded)."""
    f, t = fold(fit), fold(truth)
    straight = np.linalg.norm(f - t, axis=-1).sum(1)
    swapped = np.linalg.norm(f[:, ::-1] - t, axis=-1).sum(1)
    f = np.where((swapped < straight)[:, None, None], f[:, ::-1], f)
    dp = np.linalg.norm(f - t, axis=-1)                  # (N, 2)
    a3 = angle(f, t)
    axy = angle(f[..., :2], t[..., :2])
    return dict(dp=dp.mean(1), ang3=a3.mean(1), xy=axy.mean(1), worst3=a3.max(1))


def read_init(run_dir, n):
    """Step-0 momenta (n, 2, 3) and truth from events.tar.gz (or events/), in event order."""
    init, truth = [None] * n, [None] * n
    tar_path = os.path.join(run_dir, 'events.tar.gz')
    if os.path.exists(tar_path):
        with tarfile.open(tar_path) as tar:
            for m in tar.getmembers():
                g = re.search(r'event_(\d+)/data_files/(mom_path|truth_mom)\.npy$', m.name)
                if g and int(g.group(1)) < n:
                    arr = np.load(io.BytesIO(tar.extractfile(m).read()))
                    if g.group(2) == 'mom_path':
                        init[int(g.group(1))] = arr.reshape(len(arr), -1, 3)[0]
                    else:
                        truth[int(g.group(1))] = arr.reshape(-1, 3)
    elif not os.path.isdir(os.path.join(run_dir, 'events')):
        return None, None
    else:
        for i in range(n):
            d = os.path.join(run_dir, 'events', f'event_{i:03d}', 'data_files')
            arr = np.load(os.path.join(d, 'mom_path.npy'))
            init[i] = arr.reshape(len(arr), -1, 3)[0]
            truth[i] = np.load(os.path.join(d, 'truth_mom.npy')).reshape(-1, 3)
    if any(x is None for x in init):
        return None, None
    return np.array(init), (np.array(truth) if all(x is not None for x in truth) else None)


def load_runs(roots):
    runs = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, '*'))):
            s = os.path.join(d, 'summary', 'summary.npz')
            if not os.path.exists(s):
                if os.path.isdir(d):
                    print(f"[skip] {d}: no summary/summary.npz (unfinished?)")
                continue
            z = np.load(s)
            fit, truth = z['final_momentum'].reshape(-1, 2, 3), z['truth_momentum'].reshape(-1, 2, 3)
            init, t2 = read_init(d, len(fit))
            if t2 is not None and not np.allclose(t2, truth):
                raise RuntimeError(f"{d}: events/ truth differs from summary.npz (event order?)")
            name = os.path.basename(d)
            m = re.match(r'(.*)-seed(\d+)$', name)
            runs.append(dict(name=name, arm=m.group(1) if m else name, seed=int(m.group(2)) if m else 0,
                             fit=fit, truth=truth, init=init, angle=z['angles'],
                             s_ev=float(np.median(z['elapsed'])) if 'elapsed' in z.files else np.nan))
    if not runs:
        raise SystemExit(f"no finished runs under {roots}")
    ref_truth = runs[0]['truth']
    for r in runs:
        if r['truth'].shape != ref_truth.shape or not np.allclose(r['truth'], ref_truth):
            raise RuntimeError(f"{r['name']}: different events from {runs[0]['name']}; runs don't pair")
    return runs


def boot_p(x, rng):
    """Paired bootstrap P(mean of x < 0), i.e. P(arm better) for a lower-is-better Δ."""
    idx = rng.integers(len(x), size=(N_BOOT, len(x)))
    return float((x[idx].mean(1) < 0).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--ref', default='pp-suw1_l3-s10_e04', help='reference arm (renoised final config)')
    ap.add_argument('--out_dir', default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    runs = load_runs(args.roots)
    ang = runs[0]['angle']
    xy_open = angle(runs[0]['truth'][:, 0, :2], runs[0]['truth'][:, 1, :2])
    lines = [f"proton_pairs_report.py  {time.strftime('%Y-%m-%d %H:%M')}",
             f"roots: {' '.join(args.roots)}; {len(ang)} pairs; 3D opening angle {ang.min():.2f}-{ang.max():.1f}°, "
             f"xy opening angle median {np.median(xy_open):.1f}°",
             "Metrics: tracks matched by permutation; pz folded; per event = mean over the two tracks.", ""]
    for r in runs:
        r['m'] = matched_metrics(r['fit'], r['truth'])
        r['mi'] = matched_metrics(r['init'], r['truth']) if r['init'] is not None else None

    bins = [('all', np.ones(len(ang), bool))] + [(f'{lo}-{hi}°', (ang >= lo) & (ang < hi)) for lo, hi in ANGLE_BINS]
    keys = [('dp', '|Δp| MeV/c'), ('ang3', '3D °'), ('xy', 'xy °'), ('worst3', 'worse-track 3D °')]

    lines.append("Per run: mean ± SEM (median) per angle bin")
    for r in runs:
        lines.append(f"  {r['name']}   (median {r['s_ev']:.0f} s/event)")
        for est, m in (('fit', r['m']), ('init', r['mi'])):
            if m is None:
                continue
            for b, sel in bins:
                cells = [f"{lab} {m[k][sel].mean():6.1f} ± {m[k][sel].std(ddof=1) / np.sqrt(sel.sum()):4.1f} "
                         f"({np.median(m[k][sel]):5.1f})" for k, lab in keys]
                lines.append(f"    {est:4s} {b:7s} n={sel.sum():3d}  " + "  ".join(cells))
    lines.append("")

    ref = {r['seed']: r for r in runs if r['arm'] == args.ref}
    arms = sorted({r['arm'] for r in runs} - {args.ref})
    if not ref:
        lines.append(f"(no runs of the reference arm {args.ref}; no paired comparison)")
    for arm in arms:
        lines.append(f"Paired {arm} − {args.ref} (negative = {arm} better), per seed and seed-averaged")
        pairs = [(r, ref[r['seed']]) for r in runs if r['arm'] == arm and r['seed'] in ref]
        for b, sel in bins:
            for k, lab in keys:
                cells = []
                for r, rr in pairs:
                    d = (r['m'][k] - rr['m'][k])[sel]
                    cells.append(f"s{r['seed']} {d.mean():+6.1f} ± {d.std(ddof=1) / np.sqrt(len(d)):4.1f} "
                                 f"P {boot_p(d, rng):.2f}")
                if len(pairs) > 1:
                    d = np.mean([(r['m'][k] - rr['m'][k])[sel] for r, rr in pairs], axis=0)
                    cells.append(f"avg {d.mean():+6.1f} ± {d.std(ddof=1) / np.sqrt(len(d)):4.1f} P {boot_p(d, rng):.2f}")
                lines.append(f"  {b:7s} {lab:17s} " + "   ".join(cells))
        lines.append("")

    by_arm = {}
    for r in runs:
        by_arm.setdefault(r['arm'], []).append(r)
    for arm, rs in by_arm.items():
        if len(rs) > 1:
            c = np.corrcoef(rs[0]['m']['dp'], rs[1]['m']['dp'])[0, 1]
            lines.append(f"Seed agreement {arm}: per-event |Δp| correlation seed {rs[0]['seed']} vs {rs[1]['seed']} r = {c:.2f}")

    # Figure: binned means vs 3D opening angle, fit per arm (seed-averaged) and init.
    edges = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 50, 90])
    centers = 0.5 * (edges[1:] + edges[:-1])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for ax, (k, lab) in zip(axes, keys[:2] + keys[3:]):
        for i, (arm, rs) in enumerate(sorted(by_arm.items())):
            v = np.mean([r['m'][k] for r in rs], axis=0)
            y = [v[(ang >= lo) & (ang < hi)].mean() if ((ang >= lo) & (ang < hi)).any() else np.nan
                 for lo, hi in zip(edges[:-1], edges[1:])]
            ax.plot(centers, y, 'o-', color=colors[i % len(colors)], label=f"{arm} (fit)")
        if runs[0]['mi'] is not None:
            v = runs[0]['mi'][k]
            y = [v[(ang >= lo) & (ang < hi)].mean() if ((ang >= lo) & (ang < hi)).any() else np.nan
                 for lo, hi in zip(edges[:-1], edges[1:])]
            ax.plot(centers, y, 's--', color='gray', label='initial guess (hull)')
        ax.set_xscale('symlog', linthresh=10)
        ax.set_xlabel('true 3D opening angle (deg)')
        ax.set_ylabel(f"mean {lab}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle('Two-proton fits vs opening angle (tracks matched, pz folded)')
    fig.tight_layout()
    png = os.path.join(args.out_dir, 'plot_proton_pairs_report.png')
    fig.savefig(png, dpi=130)
    txt = os.path.join(args.out_dir, 'proton_pairs.txt')
    with open(txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"Wrote {txt}, {png}")


if __name__ == '__main__':
    main()
