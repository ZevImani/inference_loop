#!/usr/bin/env python3
"""
pe_vs_photon_report.py: can the inference tell a photon from a proton + electron (p+e)?

Reads four results roots of one loss arm, each already rescored by hypothesis_rescore.py:
    --pe-hpe  p+e overlays (pe study, all 128, offset 0) fitted as p+e   (tracks=[proton,electron])
    --pe-hg   the same events fitted as a photon                         (particle=photon, tracks=[photon])
    --g-hpe   SW1-matched photons (pe_photons study) fitted as p+e
    --g-hg    the same photons fitted as a photon
and datasets/pe_dataset/pe_photon_matches.npz for the photon <-> p+e pairing.

Decision statistic per event and score: ΔL = L(γ fit) − L(p+e fit), from fresh samples at each
hypothesis's best momenta (rescore.npz, best-of-B and mean-of-B). ΔL > 0 → call it p+e.
    sw       : SW1 on normalised images (shape only; the headline, user decision 2026-12-08)
    suw1_l10 : shape + energy (photons deposit far less than p+e, so expect easy separation)
Reports
  - AUC (Mann–Whitney) of ΔL: co-linear p+e (3D < 10°) vs matched γ; also all p+e vs matched γ;
  - accuracy at ΔL = 0 (no calibration) and the pairwise correct-ordering rate over matched pairs;
  - ΔL vs 3D opening angle (p+e) with the matched photons at their partner's angle;
  - p+e fit accuracy on p+e events (init vs fit; pz folded, single view): per particle |Δp|/|p|
    and 3D angle, by opening-angle bin;
  - example grid: target | p+e fit | γ fit (the chains' best images).
Writes studies/study_plots/pe_vs_photon/<label>/ : pe_vs_photon.txt, plot_pe_vs_photon_*.png

CPU, seconds:
    python studies/study_scripts/pe_vs_photon_report.py --label sw --pe-hpe ... --pe-hg ... --g-hpe ... --g-hg ...
"""
import argparse
import os

import numpy as np
from omegaconf import OmegaConf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCORES = ('sw', 'suw1_l3', 'suw1_l10')
ANGLE_BINS = [(0, 10), (10, 30), (30, 90.01)]


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie): Mann–Whitney AUC."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def folded_angle(a, b):
    a, b = np.array(a, float), np.array(b, float)
    a[..., 2], b[..., 2] = np.abs(a[..., 2]), np.abs(b[..., 2])
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def load_root(root):
    r = dict(np.load(os.path.join(root, 'rescore.npz'), allow_pickle=True))
    r['root'] = root
    return r


def event_moms(root, i):
    dd = os.path.join(root, 'events', f'event_{i:03d}', 'data_files')
    mp = np.load(os.path.join(dd, 'mom_path.npy'))
    dist = np.load(os.path.join(dd, 'dist_path.npy'))
    mp = mp.reshape(len(mp), -1, 3)
    return mp[0], mp[int(np.argmin(dist))]


def dataset_ids(root, n, pe_angles=None):
    """Dataset index of each of a run's n events, from its config.yaml (data.indices, angle_max, event_offset)."""
    cfg = OmegaConf.load(os.path.join(root, 'config.yaml'))
    data = cfg.get('data', {})
    if data.get('indices') is not None:
        keep = np.asarray(list(data.indices), dtype=int)
    elif pe_angles is not None and data.get('angle_max') is not None:
        keep = np.flatnonzero(pe_angles < data.angle_max)
    else:
        keep = np.arange(10**6)
    off = int(cfg.get('event_offset', 0) or 0)
    return keep[off:off + n]


def best_img(root, i):
    return np.load(os.path.join(root, 'events', f'event_{i:03d}', 'data_files', 'best_img.npy'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('pe-hpe', 'pe-hg', 'g-hpe', 'g-hg'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--label', required=True, help='output subfolder, e.g. the loss arm (sw, suw1_l10)')
    ap.add_argument('--pe', default=os.path.join(REPO, 'datasets/pe_dataset/pe_val.npz'))
    ap.add_argument('--matches', default=os.path.join(REPO, 'datasets/pe_dataset/pe_photon_matches.npz'))
    ap.add_argument('--stat', default='best', choices=('best', 'mean'))
    args = ap.parse_args()
    out_dir = os.path.join(REPO, 'studies', 'study_plots', 'pe_vs_photon', args.label)
    os.makedirs(out_dir, exist_ok=True)

    pe, mt = np.load(args.pe), np.load(args.matches)
    R = {k: load_root(getattr(args, k.replace('-', '_'))) for k in ('pe-hpe', 'pe-hg', 'g-hpe', 'g-hg')}
    if R['pe-hpe']['hypothesis'] != 'proton+electron' or R['pe-hg']['hypothesis'] != 'photon':
        raise ValueError(f"unexpected hypotheses: {R['pe-hpe']['hypothesis']}, {R['pe-hg']['hypothesis']}")
    # dataset index of every fitted event, per run, so runs over different event subsets line up
    for k, r in R.items():
        r['ids'] = dataset_ids(r['root'], len(r['fit_sw_best']), pe['angle3d'] if k.startswith('pe') else None)
        r['pos'] = {int(d): i for i, d in enumerate(r['ids'])}
    C_pe = np.array(sorted(set(R['pe-hpe']['pos']) & set(R['pe-hg']['pos'])), dtype=int)
    C_g = np.array(sorted(set(R['g-hpe']['pos']) & set(R['g-hg']['pos'])), dtype=int)
    a3 = pe['angle3d'][C_pe]
    pairs = [(int(k), int(mt['pe_index'][k])) for k in C_g if int(mt['pe_index'][k]) in set(C_pe.tolist())]

    def per_event(key, which, ids):
        h1, h2 = ('pe-hpe', 'pe-hg') if which == 'pe' else ('g-hpe', 'g-hg')
        return np.array([R[h2][key][R[h2]['pos'][d]] - R[h1][key][R[h1]['pos'][d]] for d in ids])

    L = []
    def emit(s=''):
        L.append(s); print(s)
    emit(f"γ vs p+e hypothesis test — arm '{args.label}', {args.stat}-of-B fresh samples (hypothesis_rescore.py)")
    for k, r in R.items():
        emit(f"  {k:<7} {r['root']}  ({len(r['ids'])} events, B={int(r['B'])})")
    emit(f"  p+e: {args.pe}; matches: {args.matches}")
    emit(f"  events with both hypotheses: {len(C_pe)} p+e ({(a3 < 10).sum()} co-linear), {len(C_g)} photons, "
         f"{len(pairs)} photon/p+e pairs")
    emit("")
    emit("ΔL = L(γ) − L(p+e); ΔL > 0 calls p+e.  co-linear = p+e with 3D angle < 10°")
    emit(f"{'score':<9} {'AUC col':>8} {'AUC all':>8} {'acc p+e col':>12} {'acc γ':>7} {'pair ok':>8}   "
         f"median ΔL: p+e col / p+e wide / γ")
    dl = {}
    col = a3 < 10
    for s in SCORES:
        key = f'fit_{s}_{args.stat}'
        d_pe, d_g = per_event(key, 'pe', C_pe), per_event(key, 'g', C_g)
        dl[s] = (d_pe, d_g)
        dpe_of = dict(zip(C_pe.tolist(), d_pe)); dg_of = dict(zip(C_g.tolist(), d_g))
        pair = float(np.mean([dpe_of[j] > dg_of[k] for k, j in pairs])) if pairs else float('nan')
        med = lambda v: f"{np.median(v):+.4f}" if len(v) else "   n/a"  # noqa: E731
        emit(f"{s:<9} {auc(d_pe[col], d_g):8.3f} {auc(d_pe, d_g):8.3f} {np.mean(d_pe[col] > 0):12.2f} "
             f"{np.mean(d_g < 0):7.2f} {pair:8.2f}   {med(d_pe[col])} / {med(d_pe[~col])} / {med(d_g)}")
    emit("")
    emit("Loss at truth under the true hypothesis (floor), median: "
         + ", ".join(f"{s}: p+e {np.nanmedian(R['pe-hpe'].get(f'truth_{s}_{args.stat}', np.nan)):.4f}"
                     f" γ {np.nanmedian(R['g-hg'].get(f'truth_{s}_{args.stat}', np.nan)):.4f}" for s in ('sw', 'suw1_l10')))
    emit("")

    # ── p+e fit accuracy on p+e events (every event of the pe-hpe run) ──
    ids_fit = R['pe-hpe']['ids']
    a3_fit = pe['angle3d'][ids_fit]
    acc = {w: {f'{t}_{k}': [] for t in 'pe' for k in ('rel', 'ang', 'xy')} for w in ('init', 'fit')}
    for i, d in enumerate(ids_fit):
        init, fit = event_moms(R['pe-hpe']['root'], i)
        truth = np.stack([pe['mom_p'][d], pe['mom_e'][d]])
        for w, m in (('init', init), ('fit', fit)):
            for t, name in enumerate(('p', 'e')):
                acc[w][f'{name}_rel'].append(abs(np.linalg.norm(m[t]) / np.linalg.norm(truth[t]) - 1))
                acc[w][f'{name}_ang'].append(folded_angle(m[t], truth[t]))
                acc[w][f'{name}_xy'].append(folded_angle(np.r_[m[t][:2], 0.0], np.r_[truth[t][:2], 0.0]))
    acc = {w: {k: np.array(v) for k, v in dd.items()} for w, dd in acc.items()}
    emit("p+e fit accuracy on p+e events (medians; pz folded, single view): init → fit")
    emit(f"{'3D angle':<12} {'n':>3}  {'p ||p|/t−1|':>16} {'p xy°':>14} {'p 3D°':>14} "
         f"{'e ||p|/t−1|':>16} {'e xy°':>14} {'e 3D°':>14}")
    for lo, hi in ANGLE_BINS + [(0, 90.01)]:
        m = (a3_fit >= lo) & (a3_fit < hi)
        if not m.any():
            continue
        cells = [f"{np.median(acc['init'][k][m]):6.2f} → {np.median(acc['fit'][k][m]):5.2f}" if 'rel' in k else
                 f"{np.median(acc['init'][k][m]):5.1f} → {np.median(acc['fit'][k][m]):5.1f}"
                 for k in ('p_rel', 'p_xy', 'p_ang', 'e_rel', 'e_xy', 'e_ang')]
        emit(f"[{lo:>3.0f}, {hi:>3.0f})  {m.sum():4d}  {cells[0]:>16} {cells[1]:>14} {cells[2]:>14} "
             f"{cells[3]:>16} {cells[4]:>14} {cells[5]:>14}")
    with open(os.path.join(out_dir, 'pe_vs_photon.txt'), 'w') as f:
        f.write('\n'.join(L) + '\n')

    # ── plots ──
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True)
    for c, name in enumerate(('p', 'e')):
        for r_, (k, lab) in enumerate(((f'{name}_xy', 'xy (in-image) direction error (deg)'),
                                       (f'{name}_ang', '3D direction error (deg, pz folded)'),
                                       (f'{name}_rel', '| |p| / truth − 1 |'))):
            ax = axes[r_, c]
            for i in range(len(ids_fit)):
                ax.plot([a3_fit[i]] * 2, [acc['init'][k][i], acc['fit'][k][i]], color='0.75', lw=0.8, zorder=1)
            ax.scatter(a3_fit, acc['init'][k], s=16, facecolor='none', edgecolor='0.4', label='initial guess (pe)')
            ax.scatter(a3_fit, acc['fit'][k], s=18, color='tab:blue' if name == 'p' else 'tab:red', label='p+e fit')
            ax.set_xscale('symlog', linthresh=10); ax.set_ylabel(lab)
            if r_ == 0:
                ax.set_title('proton' if name == 'p' else 'electron')
            if r_ == 2:
                ax.set_xlabel('p+e 3D opening angle (deg)')
            ax.legend(fontsize=7)
    fig.suptitle(f'p+e fit vs opening angle ({len(ids_fit)} events, {args.label})')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_fit_accuracy.png'), dpi=120)

    show = np.linspace(0, len(ids_fit) - 1, min(8, len(ids_fit))).astype(int)
    fig, axes = plt.subplots(len(show), 2, figsize=(6.4, 3.0 * len(show)))
    axes = np.atleast_2d(axes)
    for r_, i in enumerate(show):
        d = ids_fit[i]
        for c, img in enumerate((pe['images'][d], best_img(R['pe-hpe']['root'], i))):
            ax = axes[r_, c]
            ax.imshow(np.where(img > 0, img, np.nan), origin='lower', cmap='viridis',
                      norm=LogNorm(vmin=0.005, vmax=max(float(np.max(img)), 0.01)), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
        axes[r_, 0].set_ylabel(f"{a3_fit[i]:.1f}°", fontsize=9)
        axes[r_, 1].set_ylabel(f"p {acc['fit']['p_ang'][i]:.0f}°, {100 * acc['fit']['p_rel'][i]:.0f}%\n"
                               f"e {acc['fit']['e_ang'][i]:.0f}°, {100 * acc['fit']['e_rel'][i]:.0f}%", fontsize=8)
    axes[0, 0].set_title('target p+e'); axes[0, 1].set_title('best p+e fit (errors: 3D angle, |p|)')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_fit_examples.png'), dpi=100)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, s in zip(axes, ('sw', 'suw1_l10')):
        d_pe, d_g = dl[s]
        ax.scatter(a3, d_pe, s=16, color='tab:blue', label='p+e events')
        ax.scatter(mt['pe_angle3d'][C_g], d_g, s=16, color='tab:orange', marker='^', label='matched γ (at partner angle)')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xscale('symlog', linthresh=10); ax.set_xlabel('p+e 3D opening angle (deg)')
        ax.set_ylabel(f'ΔL = L(γ) − L(p+e)  [{s}, {args.stat}-of-B]'); ax.set_title(s)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_delta.png'), dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, s in zip(axes, ('sw', 'suw1_l10')):
        d_pe, d_g = dl[s]
        bins = np.linspace(min(d_pe.min(), d_g.min()), max(d_pe.max(), d_g.max()), 30)
        ax.hist(d_pe[col], bins, alpha=0.6, label='co-linear p+e')
        ax.hist(d_g, bins, alpha=0.6, label='matched γ')
        ax.axvline(0, color='k', lw=0.8); ax.set_xlabel(f'ΔL [{s}]'); ax.legend(fontsize=8)
        ax.set_title(f"{s}: AUC {auc(d_pe[col], d_g):.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_hist.png'), dpi=120)

    if not pairs:
        print(f"Saved report and plots in {out_dir} (no fitted photon/p+e pairs: example grid skipped)")
        return
    show = [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(6, len(pairs))).astype(int)]
    dsw_pe = dict(zip(C_pe.tolist(), dl['sw'][0])); dsw_g = dict(zip(C_g.tolist(), dl['sw'][1]))
    fig, axes = plt.subplots(2 * len(show), 3, figsize=(7.5, 5 * len(show)))
    for r_, (k, j) in enumerate(show):
        rows = ((pe['images'][j], best_img(R['pe-hpe']['root'], R['pe-hpe']['pos'][j]),
                 best_img(R['pe-hg']['root'], R['pe-hg']['pos'][j]), f"p+e {pe['angle3d'][j]:.1f}°", dsw_pe[j]),
                (mt['images'][k], best_img(R['g-hpe']['root'], R['g-hpe']['pos'][k]),
                 best_img(R['g-hg']['root'], R['g-hg']['pos'][k]), 'matched γ', dsw_g[k]))
        for row, (tgt, hp, hg, lab, d) in enumerate(rows):
            for c, img in enumerate((tgt, hp, hg)):
                ax = axes[2 * r_ + row, c]
                ax.imshow(np.where(img > 0, img, np.nan), origin='lower', cmap='viridis',
                          norm=LogNorm(vmin=0.005, vmax=max(float(np.max(img)), 0.01)), interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
            axes[2 * r_ + row, 0].set_ylabel(f"{lab}\nΔL_sw {d:+.3f}", fontsize=8)
    for c, t in enumerate(('target', 'p+e fit', 'γ fit')):
        axes[0, c].set_title(t)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_examples.png'), dpi=100)
    print(f"Saved report and plots in {out_dir}")


if __name__ == '__main__':
    main()
