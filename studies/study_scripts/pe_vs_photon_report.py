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
    n_pe, n_g = len(R['pe-hpe']['fit_sw_best']), len(R['g-hpe']['fit_sw_best'])
    pe_idx = mt['pe_index'][:n_g]                       # p+e partner of each matched photon
    paired = np.flatnonzero(pe_idx < n_pe)              # photons whose partner was fitted (all, in full runs)
    a3 = pe['angle3d'][:n_pe]
    if R['pe-hpe']['hypothesis'] != 'proton+electron' or R['pe-hg']['hypothesis'] != 'photon':
        raise ValueError(f"unexpected hypotheses: {R['pe-hpe']['hypothesis']}, {R['pe-hg']['hypothesis']}")

    L = []
    def emit(s=''):
        L.append(s); print(s)
    emit(f"γ vs p+e hypothesis test — arm '{args.label}', {args.stat}-of-B fresh samples (hypothesis_rescore.py)")
    for k, r in R.items():
        emit(f"  {k:<7} {r['root']}  ({len(r['fit_sw_best'])} events, B={int(r['B'])})")
    emit(f"  p+e: {args.pe} ({n_pe} events); matches: {args.matches} ({n_g} photons)")
    emit("")
    emit("ΔL = L(γ) − L(p+e); ΔL > 0 calls p+e.  co-linear = p+e with 3D angle < 10°")
    emit(f"{'score':<9} {'AUC col':>8} {'AUC all':>8} {'acc p+e':>8} {'acc γ':>7} {'pair ok':>8}   "
         f"median ΔL: p+e col / γ")
    dl = {}
    for s in SCORES:
        key = f'fit_{s}_{args.stat}'
        d_pe = R['pe-hg'][key] - R['pe-hpe'][key]
        d_g = R['g-hg'][key] - R['g-hpe'][key]
        dl[s] = (d_pe, d_g)
        col = a3 < 10
        pair = float(np.mean(d_pe[pe_idx[paired]] > d_g[paired])) if len(paired) else float('nan')
        emit(f"{s:<9} {auc(d_pe[col], d_g):8.3f} {auc(d_pe, d_g):8.3f} {np.mean(d_pe[col] > 0):8.2f} "
             f"{np.mean(d_g < 0):7.2f} {pair:8.2f}   {np.median(d_pe[col]):+.4f} / {np.median(d_g):+.4f}")
    emit("")
    emit("Loss at truth under the true hypothesis (floor), median: "
         + ", ".join(f"{s}: p+e {np.nanmedian(R['pe-hpe'].get(f'truth_{s}_{args.stat}', np.nan)):.4f}"
                     f" γ {np.nanmedian(R['g-hg'].get(f'truth_{s}_{args.stat}', np.nan)):.4f}" for s in ('sw', 'suw1_l10')))
    emit("")

    # ── p+e fit accuracy on p+e events ──
    acc = {w: {'p_rel': [], 'e_rel': [], 'p_ang': [], 'e_ang': []} for w in ('init', 'fit')}
    for i in range(n_pe):
        init, fit = event_moms(R['pe-hpe']['root'], i)
        truth = np.stack([pe['mom_p'][i], pe['mom_e'][i]])
        for w, m in (('init', init), ('fit', fit)):
            for t, name in enumerate(('p', 'e')):
                acc[w][f'{name}_rel'].append(abs(np.linalg.norm(m[t]) / np.linalg.norm(truth[t]) - 1))
                acc[w][f'{name}_ang'].append(folded_angle(m[t], truth[t]))
    acc = {w: {k: np.array(v) for k, v in d.items()} for w, d in acc.items()}
    emit("p+e fit accuracy on p+e events (medians; pz folded, single view): init → fit")
    emit(f"{'3D angle':<12} {'n':>3}  {'p ||p|/t−1|':>16} {'p 3D°':>14} {'e ||p|/t−1|':>16} {'e 3D°':>14}")
    for lo, hi in ANGLE_BINS + [(0, 90.01)]:
        m = (a3 >= lo) & (a3 < hi)
        cells = [f"{np.median(acc['init'][k][m]):6.2f} → {np.median(acc['fit'][k][m]):5.2f}" if 'rel' in k else
                 f"{np.median(acc['init'][k][m]):5.1f} → {np.median(acc['fit'][k][m]):5.1f}"
                 for k in ('p_rel', 'p_ang', 'e_rel', 'e_ang')]
        emit(f"[{lo:>3.0f}, {hi:>3.0f})  {m.sum():4d}  {cells[0]:>16} {cells[1]:>14} {cells[2]:>16} {cells[3]:>14}")
    with open(os.path.join(out_dir, 'pe_vs_photon.txt'), 'w') as f:
        f.write('\n'.join(L) + '\n')

    # ── plots ──
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, s in zip(axes, ('sw', 'suw1_l10')):
        d_pe, d_g = dl[s]
        ax.scatter(a3, d_pe, s=14, color='tab:blue', label='p+e events')
        ax.scatter(mt['pe_angle3d'][:n_g], d_g, s=14, color='tab:orange', marker='^', label='matched γ (at partner angle)')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xscale('symlog', linthresh=10); ax.set_xlabel('p+e 3D opening angle (deg)')
        ax.set_ylabel(f'ΔL = L(γ) − L(p+e)  [{s}, {args.stat}-of-B]'); ax.set_title(s)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_delta.png'), dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, s in zip(axes, ('sw', 'suw1_l10')):
        d_pe, d_g = dl[s]
        bins = np.linspace(min(d_pe.min(), d_g.min()), max(d_pe.max(), d_g.max()), 30)
        ax.hist(d_pe[a3 < 10], bins, alpha=0.6, label='co-linear p+e')
        ax.hist(d_g, bins, alpha=0.6, label='matched γ')
        ax.axvline(0, color='k', lw=0.8); ax.set_xlabel(f'ΔL [{s}]'); ax.legend(fontsize=8)
        ax.set_title(f"{s}: AUC {auc(d_pe[a3 < 10], d_g):.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_hist.png'), dpi=120)

    show = paired[np.linspace(0, len(paired) - 1, min(6, len(paired))).astype(int)] if len(paired) else []
    if not len(show):
        print(f"Saved report and plots in {out_dir} (no fitted photon/p+e pairs: example grid skipped)")
        return
    fig, axes = plt.subplots(2 * len(show), 3, figsize=(7.5, 5 * len(show)))
    for r, k in enumerate(show):
        for row, (tgt, hp, hg, lab) in enumerate((
                (pe['images'][pe_idx[k]], best_img(R['pe-hpe']['root'], pe_idx[k]), best_img(R['pe-hg']['root'], pe_idx[k]),
                 f"p+e {a3[pe_idx[k]]:.1f}°"),
                (mt['images'][k], best_img(R['g-hpe']['root'], k), best_img(R['g-hg']['root'], k), 'matched γ'))):
            ev = pe_idx[k] if row == 0 else k
            d = dl['sw'][row][ev]
            for c, img in enumerate((tgt, hp, hg)):
                ax = axes[2 * r + row, c]
                ax.imshow(np.where(img > 0, img, np.nan), origin='lower', cmap='viridis',
                          norm=LogNorm(vmin=0.005, vmax=max(float(np.max(img)), 0.01)), interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
            axes[2 * r + row, 0].set_ylabel(f"{lab}\nΔL_sw {d:+.3f}", fontsize=8)
    for c, t in enumerate(('target', 'p+e fit', 'γ fit')):
        axes[0, c].set_title(t)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'plot_pe_vs_photon_examples.png'), dpi=100)
    print(f"Saved report and plots in {out_dir}")


if __name__ == '__main__':
    main()
