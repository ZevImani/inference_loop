#!/usr/bin/env python3
"""
Direct regression on two overlapping protons (Zev, 2026-12-14): what does the single-proton reco ResNet
return when the image holds two protons from one vertex, and could it tell that there are two?

The ResNet (Proton64_Reco_Model ResNet50, checkpoint ResNet50_edep_v4/ResNet50_epoch100.pt, the baseline of
baselines_report.py) was trained on single protons and returns one momentum (px, py, |p|; pz >= 0). We run it
on the held-out multi-proton sets datasets/multi_proton/p{1,2,3}_val.npz ('images': plain sums of the uncut
>= 0.005 MeV per-track images, the input the ResNet was trained on) and compare its one answer with:
  - the nearer true track (its best case: the other track is simply missed),
  - the summed momentum p1 + p2 (what a "one particle" answer might represent),
and, from runs already on disk (no new fits):
  - the LDM two-track fit, per track (pp256/pp-suw1_l3-none-seed{0,1}, seed average), and
  - the LDM one-track fit to the same pairs (model_order/p2-h1, the 1-track hypothesis; nearer track).
Two extra ResNet inputs (2026-12-14): the summed image scaled to 1/k brightness (k protons), a crude stand-in
for energy-matched events (at full brightness the pairs are outside the ResNet's range and it fails on
direction too), and each track's own image (a sanity check). Halving a pair is not a real energy-matched pair
(that would be two shorter tracks); it only removes the out-of-range intensity.
The plot's left panel uses the half-brightness pairs; the full-brightness numbers are in the .txt.
Counting: can the ResNet's own output flag a pair? We cut on its predicted |p| (calibrated on even events,
tested on odd, balanced accuracy over 1 / 2 / 3 protons as in model_order_paper.py). Single protons have
KE <= 100 MeV, so |p| <= 444.6 MeV/c; a predicted |p| above that is outside the training range.
All metrics fold pz (single view). Opening-angle bins as fig:multi.

Run the ResNet on a compute node (CPU is enough: ResNet50 on 640 64x64 images, ~1-2 min incl. imports):
  srun --jobid=<ID> --overlap -n1 python studies/study_scripts/resnet_pairs_report.py
Redraw from the cached predictions (login node):
  python studies/study_scripts/resnet_pairs_report.py --replot
Outputs: studies/study_plots/resnet_pairs/{resnet_pairs.npz, resnet_pairs.txt, plot_resnet_pairs_report.png}
"""
import argparse
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'studies', 'study_scripts'))
OUT_DIR = os.path.join(REPO_ROOT, 'studies', 'study_plots', 'resnet_pairs')
DATA = os.path.join(REPO_ROOT, 'datasets', 'multi_proton', 'p{}_val.npz')
PAIRS_FIT = os.path.join(REPO_ROOT, 'studies', 'results', 'pp256', 'pp-suw1_l3-none-seed{}', 'summary', 'summary.npz')
ONE_TRACK = os.path.join(REPO_ROOT, 'studies', 'results', 'model_order', 'p2-h1', 'events')
ANGLE_BINS = [(0, 2), (2, 5), (5, 10), (10, 30), (30, 90)]
P_MAX_SINGLE = np.sqrt(100.0 ** 2 + 2 * 100.0 * 938.272)    # |p| of a 100 MeV KE proton

INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
BLUE, ORANGE, PURPLE, GRAY = '#257de0', '#f47230', '#8e5bd1', '#9a9a94'


def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def compute():
    from baselines_report import run_reco
    out = {}
    for k in (1, 2, 3):
        z = np.load(DATA.format(k))
        out[f'p{k}_reco'] = run_reco(z['images'].astype(np.float32))
        out[f'p{k}_mom'] = z['mom']
        out[f'p{k}_angle'] = z['angle3d'] if k > 1 else np.full(len(z['mom']), np.nan)
        if k > 1:   # brightness matched to one proton: the summed image at 1/k intensity
            out[f'p{k}_reco_scaled'] = run_reco((z['images'] / k).astype(np.float32))
    z = np.load(DATA.format(2))
    out['p2_reco_track'] = np.stack([run_reco(z['img'][:, i].astype(np.float32)) for i in (0, 1)], axis=1)
    return out


def one_track_fit(n):
    """Final momentum of the 1-track LDM fit to each pair (model_order/p2-h1), (n, 3)."""
    return np.stack([np.load(os.path.join(ONE_TRACK, f'event_{i:03d}', 'data_files', 'mom_path.npy'))
                     .reshape(-1, 3)[-1] for i in range(n)])


def balanced_cut(x, true, idx):
    """Threshold on x (call >= 2 if x >= thr) chosen on even events, balanced accuracy on odd events."""
    cal, test = idx % 2 == 0, idx % 2 == 1

    def bacc(sel, thr):
        c = np.where(x[sel] >= thr, 2, 1)
        t = true[sel]
        return np.mean([np.mean(c[t == 1] == 1)] + [np.mean(c[t == k] == 2) for k in (2, 3)])
    thrs = np.quantile(x[cal], np.linspace(0.01, 0.99, 99))
    accs = [bacc(cal, t) for t in thrs]
    thr = thrs[int(np.argmax(accs))]
    return thr, max(accs), bacc(test, thr)


def report(d):
    L = [f"resnet_pairs_report.py  {time.strftime('%Y-%m-%d %H:%M')}",
         "ResNet50_edep_v4 (single-proton regression) on datasets/multi_proton/p{1,2,3}_val.npz; pz folded.", ""]
    t1 = fold(d['p1_mom'][:, 0]); r1 = fold(d['p1_reco'])
    dp1 = np.linalg.norm(r1 - t1, axis=1)
    L.append(f"Single protons (n={len(t1)}): ResNet |Δp| mean {dp1.mean():.1f} ± {dp1.std(ddof=1) / np.sqrt(len(dp1)):.1f}"
             f" (median {np.median(dp1):.1f}) MeV/c; predicted |p| max {np.linalg.norm(r1, axis=1).max():.0f} "
             f"(true max {np.linalg.norm(t1, axis=1).max():.0f}; KE 100 MeV -> {P_MAX_SINGLE:.0f} MeV/c)")
    T = fold(d['p2_mom']); R = fold(d['p2_reco']); ang = d['p2_angle']
    near = np.linalg.norm(R[:, None] - T, axis=-1).min(1)
    far = np.linalg.norm(R[:, None] - T, axis=-1).max(1)
    S = fold(d['p2_mom'].sum(1))                        # fold after summing the signed momenta
    to_sum = np.linalg.norm(R - S, axis=1)
    pm = np.linalg.norm(R, axis=1)
    # LDM fits
    fits = []
    for s in (0, 1):
        z = np.load(PAIRS_FIT.format(s))
        if not np.allclose(z['truth_momentum'].reshape(-1, 2, 3), d['p2_mom']):
            raise RuntimeError('pp256 run events differ from p2_val order')
        F = fold(z['final_momentum'].reshape(-1, 2, 3))
        a = np.linalg.norm(F - T, axis=-1); b = np.linalg.norm(F[:, ::-1] - T, axis=-1)
        fits.append(np.where((b.sum(1) < a.sum(1))[:, None], b, a).mean(1))
    ldm2 = np.mean(fits, axis=0)
    O = fold(one_track_fit(len(T)))
    ldm1_near = np.linalg.norm(O[:, None] - T, axis=-1).min(1)
    H = fold(d['p2_reco_scaled'])
    h_near = np.linalg.norm(H[:, None] - T, axis=-1).min(1)
    h_far = np.linalg.norm(H[:, None] - T, axis=-1).max(1)
    series = {'resnet_near': near, 'resnet_far': far, 'resnet_sum': to_sum, 'ldm2_track': ldm2,
              'ldm1_near': ldm1_near, 'half_near': h_near, 'half_far': h_far}
    names = {'resnet_near': 'ResNet vs nearer true track', 'resnet_far': 'ResNet vs farther true track',
             'resnet_sum': 'ResNet vs summed momentum p1+p2', 'ldm2_track': 'LDM two-track fit, per track',
             'ldm1_near': 'LDM one-track fit vs nearer track',
             'half_near': 'ResNet, half brightness, nearer track', 'half_far': 'ResNet, half brightness, farther'}
    L.append(f"Pairs (n={len(T)}): |Δp| (MeV/c) mean ± SEM (median), by 3D opening angle")
    for key, v in series.items():
        cells = [f"all {v.mean():6.1f} ± {v.std(ddof=1) / np.sqrt(len(v)):4.1f} ({np.median(v):5.1f})"]
        for lo, hi in ANGLE_BINS:
            s = (ang >= lo) & (ang < hi)
            cells.append(f"{lo}-{hi}° {v[s].mean():6.1f} ± {v[s].std(ddof=1) / np.sqrt(s.sum()):4.1f}")
        L.append(f"  {names[key]:36s} " + "; ".join(cells))
    tm = np.linalg.norm(T, axis=-1)
    L.append(f"  ResNet predicted |p|: median {np.median(pm):.0f} MeV/c; fraction above the single-proton maximum "
             f"{P_MAX_SINGLE:.0f}: {np.mean(pm > P_MAX_SINGLE):.2f}. Ratio predicted / larger true |p| median "
             f"{np.median(pm / tm.max(1)):.2f}; / |p1+p2| median {np.median(pm / np.linalg.norm(S, axis=1)):.2f}")
    def xyang(u, v):
        c = (u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    L.append("")
    L.append("Direction (xy angle to the nearer true track, median) and predicted |p| (median), by opening angle:")
    for lab, P in (('full brightness', R), ('half brightness', H)):
        a = np.minimum(xyang(P[:, :2], T[:, 0, :2]), xyang(P[:, :2], T[:, 1, :2]))
        q = np.linalg.norm(P, axis=1)
        L.append(f"  {lab}: " + "; ".join(
            f"{lo}-{hi}° {np.median(a[(ang >= lo) & (ang < hi)]):5.1f}° |p| {np.median(q[(ang >= lo) & (ang < hi)]):4.0f}"
            for lo, hi in ANGLE_BINS))
    for i in (0, 1):
        P = fold(d['p2_reco_track'][:, i])
        L.append(f"  sanity, track {i + 1} of each pair alone: |Δp| median {np.median(np.linalg.norm(P - T[:, i], axis=1)):.1f}"
                 f" MeV/c, xy angle median {np.median(xyang(P[:, :2], T[:, i, :2])):.2f}°")
    L.append(f"  true |p| medians: larger track {np.median(tm.max(1)):.0f}, smaller {np.median(tm.min(1)):.0f} MeV/c")
    xh = [np.linalg.norm(fold(d['p1_reco']), axis=1), np.linalg.norm(H, axis=1),
          np.linalg.norm(fold(d['p3_reco_scaled']), axis=1)]
    th, ac, at = balanced_cut(np.concatenate(xh), np.concatenate([np.full(len(x), k) for k, x in zip((1, 2, 3), xh)]),
                              np.concatenate([np.arange(len(x)) for x in xh]))
    L.append(f"Counting from predicted |p| with pairs/triplets at 1/k brightness: threshold {th:.0f}, calibration {ac:.3f}, "
             f"test balanced accuracy {at:.3f}; calling every event \"2 or more\" scores 0.667.")
    # counting from the ResNet's own output
    xs = [np.linalg.norm(fold(d[f'p{k}_reco']), axis=1) for k in (1, 2, 3)]
    true = np.concatenate([np.full(len(x), k) for k, x in zip((1, 2, 3), xs)])
    idx = np.concatenate([np.arange(len(x)) for x in xs])
    thr, acal, atest = balanced_cut(np.concatenate(xs), true, idx)
    L.append("")
    L.append(f"Counting from the ResNet's predicted |p| (cut chosen on even events): threshold {thr:.0f} MeV/c, "
             f"calibration {acal:.3f}, test balanced accuracy {atest:.3f}. Predicted |p| median: singles "
             f"{np.median(xs[0]):.0f}, pairs {np.median(xs[1]):.0f}, triplets {np.median(xs[2]):.0f} MeV/c.")
    L.append("  (Like the total-energy cut, this works only because contained single protons are capped at KE "
             "100 MeV; it is a proxy for the deposited energy, not a test of two tracks.)")
    return L, dict(series=series, ang=ang, pm=pm, xs=xs, dp1=dp1)


def plot(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.28))
    ax = axes[0]
    x = np.arange(len(ANGLE_BINS))
    st = [('ldm2_track', 'LDM two-track fit, per track', BLUE, 'o', '-'),
          ('half_near', 'ResNet, half brightness, nearer track', ORANGE, 's', '-'),
          ('half_far', 'ResNet, half brightness, farther track', ORANGE, 's', ':'),
          ('ldm1_near', 'LDM one-track fit, nearer track', PURPLE, 'D', '--')]
    for i, (k, lab, c, m, ls) in enumerate(st):
        v = res['series'][k]
        mu = [v[(res['ang'] >= lo) & (res['ang'] < hi)].mean() for lo, hi in ANGLE_BINS]
        se = [v[(res['ang'] >= lo) & (res['ang'] < hi)].std(ddof=1) / np.sqrt(((res['ang'] >= lo) & (res['ang'] < hi)).sum())
              for lo, hi in ANGLE_BINS]
        ax.errorbar(x + (i - 1.5) * 0.06, mu, yerr=se, color=c, marker=m, ls=ls, ms=3.5, lw=1.3, capsize=1.5,
                    label=lab)
    ax.axhline(res['dp1'].mean(), color=GRAY, lw=1, ls='--')
    ax.text(len(x) - 0.6, res['dp1'].mean(), 'ResNet on single protons', ha='right', va='bottom', fontsize=7,
            color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([f'{a}–{b}' for a, b in ANGLE_BINS])
    ax.set_xlabel('true 3D opening angle (deg)'); ax.set_ylabel(r'$|\Delta\mathbf{p}|$ (MeV/$c$)')
    ax.set_ylim(0, None); ax.legend(fontsize=6.5, frameon=False, loc='upper left')
    ax.grid(True, axis='y', color=GRID, lw=0.5)
    ax = axes[1]
    bins = np.linspace(0, max(x.max() for x in res['xs']) * 1.05, 40)
    for k, c in zip((1, 2, 3), (BLUE, ORANGE, PURPLE)):
        ax.hist(res['xs'][k - 1], bins=bins, histtype='step', color=c, lw=1.2, label=f'{k} proton' + 's' * (k > 1))
    ax.axvline(P_MAX_SINGLE, color=INK, ls='--', lw=0.9)
    ax.text(P_MAX_SINGLE, ax.get_ylim()[1] * 0.95, ' single-proton max', fontsize=6.5, va='top', color=INK)
    ax.set_xlabel(r'ResNet predicted $|\mathbf{p}|$ (MeV/$c$)'); ax.set_ylabel('events')
    ax.legend(fontsize=6.5, frameon=False, loc='upper right')
    for a in axes:
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replot', action='store_true', help='reuse resnet_pairs.npz (no model)')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, 'resnet_pairs.npz')
    if args.replot:
        d = dict(np.load(cache))
    else:
        d = compute()
        np.savez(cache, **d)
    L, res = report(d)
    with open(os.path.join(OUT_DIR, 'resnet_pairs.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    plot(res, os.path.join(OUT_DIR, 'plot_resnet_pairs_report.png'))
    print('saved', OUT_DIR)


if __name__ == '__main__':
    main()
