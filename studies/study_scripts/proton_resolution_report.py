#!/usr/bin/env python3
"""
Single-proton resolution by kinetic energy and by dip, and whether the fit can flag its own failures (ROADMAP P4, P10).

Uses the finished held-out fits only (no model, no new inference; login node, seconds): heldout_val256 (val 512-767)
and heldout_kinked256 (kinked512 256-511), final config, seeds 0 and 1, plus the hull guess and the reco ResNet on the
same events. Loading, pairing checks and metrics come from paper_plots/single_proton/single_proton_paper.py, so the
numbers match tab:single: single-view, hull and ResNet errors are pz-folded, two-projection errors are signed.

Part 1. Median |Δp|, 3D angle and |p| bias in bins of true KE and of dip |pz|/|p| (0 = in the image plane). Fits: mean
        over the two seeds of each per-seed median; the error is a bootstrap over events (both seeds move together).
Part 2. Two per-event flags that need no truth:
          loss    the fit's own final loss (summary.npz final_emds; SUW1 for these runs), mean of the two seeds
          spread  |p_seed0 - p_seed1| (pz-folded for a single view): do two runs of the same event agree?
        For each: Spearman rank correlation with the event's error (seed average of |Δp|), the AUC for picking out bad
        fits (|Δp|/|p| > BAD), and the mean |Δp| left after dropping the DROP fraction with the highest flag, next to
        dropping the truly worst events (the ceiling). Dropping events at random changes nothing on average.
        Rank correlations are also given at fixed KE and at fixed dip, since flag and error can both depend on them.
Part 3. Restarts: keep whichever of the two seeds ended at the lower loss, paired against the seed average (what one
        run gives on average) and against always picking the better seed (the ceiling).
Part 4. Two projections, tracks along one axis (|p_i|/|p| > 0.8). Tracks along y and along z are mirror images under the
        swap of the two views (the images are equivalent: xz_view_check.py), so converged fits should reach the same loss
        and error. A higher final loss along one axis means those fits got stuck.

  python studies/study_scripts/proton_resolution_report.py
      -> studies/study_plots/proton_resolution/{proton_resolution.txt, plot_proton_resolution_report.png}
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'paper_plots', 'single_proton'))
import single_proton_paper as spp   # noqa: E402

OUT = os.path.join(ROOT, 'studies', 'study_plots', 'proton_resolution')
KE_BINS = [50, 60, 70, 80, 90, 100]
DIP_BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
ESTS = [('hull', 'initial guess', '#9a9a9a'), ('suw1', 'single view SUW1', '#2a78d6'),
        ('dual', 'two projections', '#d1652b'), ('reco', 'ResNet', '#3a8f5c')]
BAD = 0.2            # |Δp|/|p| above this is a bad fit
DROP = (0.1, 0.2)
MIN_N = 8
NBOOT = 2000


def boot_median(vals, rng):
    """vals (seeds, events): mean over seeds of the per-seed median, and its bootstrap SE over events."""
    n = vals.shape[1]
    idx = rng.integers(0, n, (NBOOT, n))
    b = np.median(vals[:, idx], axis=2).mean(0)
    return np.median(vals, axis=1).mean(), b.std()


def auc(flag, bad):
    """P(flag of a bad fit > flag of a good one)."""
    r, n1, n0 = rankdata(flag), bad.sum(), (~bad).sum()
    return np.nan if n1 == 0 or n0 == 0 else (r[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def partial_spearman(a, b, c):
    """Rank correlation of a and b with the (linear-in-rank) dependence on c removed."""
    ra, rb, rc = (rankdata(v) for v in (a, b, c))
    res = [v - np.polyval(np.polyfit(rc, v, 1), rc) for v in (ra, rb)]
    return np.corrcoef(*res)[0, 1]


def part1(ds, M, ke, dip, curves, rng):
    L = []
    for name, x, bins in (('KE (MeV)', ke, KE_BINS), ('dip |pz|/|p|', dip, DIP_BINS)):
        L.append(f'\nBinned by {name}: median ± bootstrap SE (|Δp| in MeV/c, 3D angle in deg, |p| bias in %)')
        L.append(f"  {'bin':<10}{'n':>4}  " + ''.join(f'{lab:<44}' for _, lab, _ in ESTS))
        for lo, hi in zip(bins[:-1], bins[1:]):
            k = (x >= lo) & ((x <= hi) if hi == bins[-1] else (x < hi))
            row = f"  {f'{lo:g}-{hi:g}':<10}{k.sum():>4}  "
            for est, _, _ in ESTS:
                if k.sum() < MIN_N:
                    row += f"{'(too few)':<44}"
                    continue
                v = {m: boot_median(np.stack([s[m][k] for s in M[est]]), rng) for m in ('dp', 'ang3', 'pbias')}
                curves.setdefault((ds, name, est), []).append(((lo + hi) / 2, *v['dp'], *v['ang3']))
                cell = (f"{v['dp'][0]:.1f} ± {v['dp'][1]:.1f}, {v['ang3'][0]:.1f} ± {v['ang3'][1]:.1f}, "
                        f"{100 * v['pbias'][0]:+.1f} ± {100 * v['pbias'][1]:.1f}")
                row += f'{cell:<44}'
            L.append(row)
    return L


def part2(ds, root, d, M, ke, dip, flags_out, rng):
    L = [f'\nFlags without truth. Bad fit: seed-average |Δp|/|p| > {BAD}']
    for est, tag, signed in (('suw1', 'single-suw1_l3-s10_e04-seed{}', False),
                             ('dual', 'dual-suw1_l3-s10_e04-seed{}', True)):
        loss = np.mean([np.load(os.path.join(ROOT, 'studies/results', root, tag.format(s), 'summary',
                                             'summary.npz'))['final_emds'] for s in spp.SEEDS], axis=0)
        p0, p1 = d[est] if signed else [spp.fold(p) for p in d[est]]
        err = np.mean([m['dp'] for m in M[est]], axis=0)
        bad = np.mean([m['frac'] for m in M[est]], axis=0) > BAD
        L.append(f'  {est}: {bad.sum()} bad of {len(bad)} ({bad.mean():.0%}); mean |Δp| {err.mean():.1f} MeV/c')
        for fname, f in (('loss', loss), ('spread', np.linalg.norm(p0 - p1, axis=1))):
            flags_out[(ds, est, fname)] = (f, err)
            rho, pv = spearmanr(f, err)
            order, worst = np.argsort(-f), np.argsort(-err)
            a_bs = np.array([auc(f[j], bad[j]) for j in rng.integers(0, len(f), (NBOOT, len(f)))])
            cut = '; '.join(f'drop {q:.0%}: {err[order[int(q * len(f)):]].mean():.1f}'
                            f' (ceiling {err[worst[int(q * len(f)):]].mean():.1f})' for q in DROP)
            L.append(f'    {fname:<7} Spearman {rho:+.2f} (p = {pv:.1g}; at fixed KE {partial_spearman(f, err, ke):+.2f}, '
                     f'at fixed dip {partial_spearman(f, err, dip):+.2f}); AUC {auc(f, bad):.2f} '
                     f'[{np.nanpercentile(a_bs, 2.5):.2f}, {np.nanpercentile(a_bs, 97.5):.2f}]; mean |Δp| after {cut}')
    return L


def part3(M, flags_loss):
    L = ['\nRestarts: lower-loss seed - seed average (mean ± SEM; negative = better)']
    for est in ('suw1', 'dual'):
        loss, n = flags_loss[est], np.arange(flags_loss[est].shape[1])
        pick = loss.argmin(0)
        for met, unit in (('dp', 'MeV/c'), ('ang3', 'deg')):
            v = np.stack([m[met] for m in M[est]])
            diff = v[pick, n] - v.mean(0)
            L.append(f'  {est:<5}{met:<5}{diff.mean():+.2f} ± {diff.std(ddof=1) / len(diff) ** 0.5:.2f} {unit} '
                     f'(ceiling {(v.min(0) - v.mean(0)).mean():+.2f}; picks the better seed in '
                     f'{np.mean(v[pick, n] <= v[1 - pick, n]):.0%}); mean {v.mean():.1f} -> {v[pick, n].mean():.1f}')
    return L


def part4(d, loss):
    t = d['truth']
    u = np.abs(t) / np.linalg.norm(t, axis=1, keepdims=True)
    start, ang = spp.angle(d['hull'], t), np.stack([spp.angle(p, t) for p in d['dual']])
    dp = np.stack([np.linalg.norm(p - t, axis=1) for p in d['dual']])
    L = ['\nTwo projections, tracks along one axis (|p_i|/|p| > 0.8); medians, fits pooled over seeds']
    for i, ax in enumerate('xyz'):
        k = u[:, i] > 0.8
        if k.sum() < MIN_N:
            continue
        L.append(f'  along {ax}: n {k.sum():>3}, start 3D error {np.median(start[k]):5.1f} deg; final loss '
                 f'{np.median(loss[:, k].mean(0)):.3f}; |Δp| {np.median(dp[:, k]):5.1f} MeV/c, 3D {np.median(ang[:, k]):4.1f} '
                 f'deg, fits > 10 deg off {np.mean(ang[:, k] > 10):.0%}')
    ky, kz = u[:, 1] > 0.8, u[:, 2] > 0.8
    if kz.sum() >= MIN_N:
        bad = ang[:, kz] > 10
        L.append(f'  final loss along z vs along y: Mann-Whitney p = '
                 f'{mannwhitneyu(loss[:, kz].mean(0), loss[:, ky].mean(0)).pvalue:.1g}; along z, fits > 10 deg off '
                 f'{np.median(loss[:, kz][bad]):.3f}, others {np.median(loss[:, kz][~bad]):.3f}; '
                 f'both seeds off {bad.all(0).mean():.0%}')
        rest = ~kz
        L.append(f'  mean |Δp|, all events {dp.mean():.1f}; without tracks along z {dp[:, rest].mean():.1f} MeV/c')
    return L


def plot(curves, flags_out, path):
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6))
    for r, (ds, _, label) in enumerate(spp.DATASETS):
        for c, (name, met) in enumerate((('KE (MeV)', 1), ('dip |pz|/|p|', 1), ('dip |pz|/|p|', 3))):
            a = ax[r, c]
            for j, (est, lab, col) in enumerate(ESTS):
                if (ds, name, est) not in curves:
                    continue
                v = np.array(curves[(ds, name, est)])
                off = (j - 1.5) * (0.6 if c == 0 else 0.012)
                a.errorbar(v[:, 0] + off, v[:, met], v[:, met + 1], marker='o', ms=4, lw=1.6, color=col, label=lab)
            a.set_yscale('log')
            a.set_xlabel('true ' + name)
            a.set_ylabel(f"{label}: median {'|Δp| (MeV/c)' if met == 1 else '3D angle error (deg)'}")
        a = ax[r, 3]
        for est, lab, col in ESTS:
            if (ds, est, 'spread') in flags_out:
                f, err = flags_out[(ds, est, 'spread')]
                a.plot(np.maximum(f, 0.5), err, '.', ms=5, color=col, alpha=0.6, label=lab)
        a.set_xscale('log')
        a.set_yscale('log')
        a.set_xlabel('|p(seed 0) − p(seed 1)| (MeV/c)')
        a.set_ylabel(f'{label}: |Δp| (MeV/c)')
    for a in ax.flat:
        a.grid(alpha=0.25, lw=0.6)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    ax[0, 0].legend(frameon=False, fontsize=8)
    ax[0, 3].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    data, sources = spp.load()
    L = ['proton_resolution_report.py: held-out single-proton resolution and bad-fit flags', 'Sources:']
    L += [f'  {s}' for s in sources] + ['']
    curves, flags_out = {}, {}
    for ds, root, label in spp.DATASETS:
        d, M = data[ds], spp.all_metrics(data[ds])
        pm = np.linalg.norm(d['truth'], axis=1)
        ke = np.sqrt(pm ** 2 + spp.M_P ** 2) - spp.M_P
        dip = np.abs(d['truth'][:, 2]) / pm
        L += ['=' * 110, f'{label} ({root}, {len(pm)} events; KE {ke.min():.1f}-{ke.max():.1f} MeV)', '=' * 110]
        L += part1(ds, M, ke, dip, curves, rng)
        L += part2(ds, root, d, M, ke, dip, flags_out, rng)
        loss = {est: np.stack([np.load(os.path.join(ROOT, 'studies/results', root, spp.RUNS[est].format(s), 'summary',
                                                    'summary.npz'))['final_emds'] for s in spp.SEEDS])
                for est in ('suw1', 'dual')}
        L += part3(M, loss) + part4(d, loss['dual']) + ['']
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(OUT, 'proton_resolution.txt'), 'w') as f:
        f.write(txt + '\n')
    plot(curves, flags_out, os.path.join(OUT, 'plot_proton_resolution_report.png'))


if __name__ == '__main__':
    main()
