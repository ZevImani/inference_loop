"""
pe_vs_photon_paper.py: paper figure `fig:pe` (proton + electron vs photon hypothesis test).

Energy-matched set (FINDINGS §5, 2026-12-09 and 2026-12-10, job 829433, SW arm): 128 proton + electron
overlays (`pe_val_ematched`, 64 co-linear with 3D opening angle < 10°, 64 at 10–90°) and 64 photons with
the same deposited energy (±5%) that are the SW1-nearest look-alikes of the co-linear overlays
(`pe_photon_matches_ematched`). Every event was fitted under both hypotheses with SW1, then rescored with
SW1 as the best of 64 fresh LDM samples at each hypothesis's best momenta. ΔL = L(γ) − L(p+e); ΔL > 0
calls p+e. Shape only (SW1 fit and score), the headline of FINDINGS.

(a) ΔL vs the p+e 3D opening angle for the co-linear p+e events (< 10°) and their matched photons, each
    photon at its partner's angle. The 64 wide-angle p+e events have no matched photon and are left out of
    the figure (Zev, 2026-12-14: the section is the 1e1p vs 1γ test); their ΔL stays in the .txt report.
(b) One co-linear p+e event and its matched photon: target image, the p+e fit and the photon fit (the
    fit chains' best images, `best_img.npy`). Among pairs with opening angle < 5°, the 16 whose two ΔL
    ranks are jointly closest to their group medians are candidates (typical, not picked on the outcome); photon
    33 was picked from them by eye as a single shower (EX_PHOTON; the closest, photon 7, looks like two particles).
(c) ROC curves, co-linear p+e (positive) vs matched photons, for SW1 ΔL and three conventional dE/dx
    benchmarks scored on the same events (studies/study_scripts/dedx_benchmark.py --tag ematched):
    V3 trunk dE/dx on the xy image of p+e summed (single view, like ΔL), V1 trunk dE/dx in 2 views of
    the electron alone (assumes ideal p/e separation), V6 boosted ring classifier (ceiling).

Inputs (read only):
    studies/results/pe_vs_photon_ematched/pe_sw_{pe128,g64}_{hpe,hg}/rescore.npz
    studies/results/pe_vs_photon_ematched/pe_sw_{pe128,g64}_{hpe,hg}/events/event_NNN/data_files/best_img.npy (2 events)
    datasets/pe_dataset/pe_val_ematched.npz, datasets/pe_dataset/pe_photon_matches_ematched.npz
    studies/study_plots/pe_vs_photon/dedx_ematched/dedx_benchmark_scores.npz
CPU, a few seconds:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ldm && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
    python paper_plots/pe_vs_photon/pe_vs_photon_paper.py
Outputs:
    paper/images/plot_pe_vs_photon_paper.pdf              (7.0 in, double column)
    paper_plots/pe_vs_photon/plot_pe_vs_photon_paper.png
    paper_plots/pe_vs_photon/plot_pe_vs_photon_paper.txt  (every plotted number, with sources)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_pe_vs_photon_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_pe_vs_photon_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_pe_vs_photon_paper.txt')

RES = os.path.join(ROOT, 'studies', 'results', 'pe_vs_photon_ematched')
RUNS = {k: os.path.join(RES, f'pe_sw_{k}') for k in ('pe128_hpe', 'pe128_hg', 'g64_hpe', 'g64_hg')}
PE = os.path.join(ROOT, 'datasets', 'pe_dataset', 'pe_val_ematched.npz')
MT = os.path.join(ROOT, 'datasets', 'pe_dataset', 'pe_photon_matches_ematched.npz')
DEDX = os.path.join(ROOT, 'studies', 'study_plots', 'pe_vs_photon', 'dedx_ematched', 'dedx_benchmark_scores.npz')
SCORE = 'fit_sw_best'
COLIN = 10.0
EX_MAX_ANGLE = 5.0   # example pair: partner opening angle below this (clearly co-linear)
EX_PHOTON = 33   # example photon, picked by eye among the 16 pairs closest to
    # the group medians (photon 7, the closest, looks like two particles; Zev, 2026-12-14). None = the closest.
N_BOOT = 4000

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#c8c8c2', '#000000'])
BENCH = [('V3', '$dE/dx$, p+e sum', GREEN, (0, (4, 1.6))),
         ('V1', '$dE/dx$, $e$ alone', PURPLE, (0, (1.2, 1.2))),
         ('V6', 'rings, boosted', INK2, (0, (5, 1.5, 1.2, 1.5)))]

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def boot_ci(pos, neg, seed=0):
    rng = np.random.default_rng(seed)
    a = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
         for _ in range(N_BOOT)]
    return np.percentile(a, [2.5, 97.5])


def roc(pos, neg):
    thr = np.r_[np.inf, np.sort(np.unique(np.r_[pos, neg]))[::-1], -np.inf]
    tpr = np.array([(pos >= t).mean() for t in thr])
    fpr = np.array([(neg >= t).mean() for t in thr])
    return fpr, tpr


def best_img(run, i):
    return np.load(os.path.join(RUNS[run], 'events', f'event_{i:03d}', 'data_files', 'best_img.npy'))


def main():
    pe, mt, dx = np.load(PE), np.load(MT), np.load(DEDX)
    R = {k: np.load(os.path.join(v, 'rescore.npz'), allow_pickle=True) for k, v in RUNS.items()}
    assert str(R['pe128_hpe']['hypothesis']) == 'proton+electron' and str(R['pe128_hg']['hypothesis']) == 'photon'
    assert str(R['g64_hpe']['hypothesis']) == 'proton+electron' and str(R['g64_hg']['hypothesis']) == 'photon'
    # all four runs: event_offset 0, no index list, so event i = dataset index i (checked in config.yaml)
    a3 = pe['angle3d'].astype(float)
    pidx = mt['pe_index'].astype(int)
    d_pe = R['pe128_hg'][SCORE] - R['pe128_hpe'][SCORE]
    d_g = R['g64_hg'][SCORE] - R['g64_hpe'][SCORE]
    col = a3 < COLIN
    assert np.allclose(mt['pe_angle3d'], a3[pidx]) and np.allclose(dx['angle3d'], a3) and (dx['pe_index'] == pidx).all()
    assert col[pidx].all()

    L = []
    emit = L.append
    emit('pe_vs_photon_paper.py: fig:pe, energy-matched set, SW1 fit + SW1 score (best of 64 fresh samples).')
    emit(f'ΔL = L(γ) − L(p+e) = {RUNS["pe128_hg"]}/rescore.npz[{SCORE}] − {RUNS["pe128_hpe"]}/rescore.npz[{SCORE}]')
    emit(f'     (photons: pe_sw_g64_hg − pe_sw_g64_hpe). Events: {len(d_pe)} p+e ({col.sum()} co-linear < {COLIN:.0f}°), '
         f'{len(d_g)} matched photons ({MT}).')
    emit('')
    A = auc(d_pe[col], d_g)
    ci = boot_ci(d_pe[col], d_g)
    emit(f'AUC co-linear p+e vs γ: {A:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] (95% bootstrap, {N_BOOT} resamples, seed 0); '
         f'all p+e vs γ {auc(d_pe, d_g):.3f}')
    emit(f'paired ordering (ΔL of each γ < ΔL of its own p+e partner): {np.mean(d_pe[pidx] > d_g):.2f}')
    emit(f'accuracy at ΔL = 0: co-linear p+e {np.mean(d_pe[col] > 0):.2f}, γ {np.mean(d_g < 0):.2f}')
    emit(f'median ΔL: co-linear p+e {np.median(d_pe[col]):+.3f}, wide p+e {np.median(d_pe[~col]):+.3f}, γ {np.median(d_g):+.3f}')
    emit('')
    emit('(a) per event: kind, dataset index, 3D opening angle (deg; photons at their partner), ΔL')
    for i in np.argsort(a3):
        emit(f'    p+e {i:3d} {a3[i]:6.2f} {d_pe[i]:+.4f}')
    for k in np.argsort(a3[pidx]):
        emit(f'    γ   {k:3d} {a3[pidx[k]]:6.2f} {d_g[k]:+.4f}   (partner p+e {pidx[k]})')

    # example pair: jointly closest to the group medians (rank distance)
    rk_pe = np.argsort(np.argsort(d_pe[pidx])) / (len(pidx) - 1)
    rk_g = np.argsort(np.argsort(d_g)) / (len(d_g) - 1)
    cost = np.abs(rk_pe - 0.5) + np.abs(rk_g - 0.5) + np.where(a3[pidx] < EX_MAX_ANGLE, 0, 9)
    k_ex = int(np.argmin(cost)) if EX_PHOTON is None else EX_PHOTON
    assert cost[k_ex] < 9, 'example photon must have a partner below EX_MAX_ANGLE'
    j_ex = int(pidx[k_ex])
    emit('')
    emit(f'(b) example photon {"picked by eye (EX_PHOTON)" if EX_PHOTON is not None else "closest to medians"}; '
         f'rank cost {cost[k_ex]:.2f} (minimum {cost.min():.2f}, photon {int(np.argmin(cost))})')
    emit(f'(b) example: p+e {j_ex} (3D opening angle {a3[j_ex]:.1f}°, ΔL {d_pe[j_ex]:+.3f}, rank {rk_pe[k_ex]:.2f} among '
         f'co-linear) and its matched photon {k_ex} (ΔL {d_g[k_ex]:+.3f}, rank {rk_g[k_ex]:.2f}); match SW1 {mt["sw1"][k_ex]:.2f}; '
         f'deposits p+e {pe["edep_p"][j_ex] + pe["edep_e"][j_ex]:.1f} MeV, γ {mt["edep"][k_ex]:.1f} MeV')
    for kind, idx, r in (('p+e', j_ex, 'pe128'), ('γ', k_ex, 'g64')):
        emit(f'    {kind}: best-of-64 SW1 under p+e {R[r + "_hpe"][SCORE][idx]:.3f}, under γ {R[r + "_hg"][SCORE][idx]:.3f}; '
             f'images from {RUNS[r + "_hpe"]} and {RUNS[r + "_hg"]} event_{idx:03d}/best_img.npy')
    emit('')
    emit(f'(c) ROC, co-linear p+e vs matched γ (benchmarks from {DEDX}; larger score calls p+e):')
    curves = [('ΔL', r'$\Delta L$ (SW$_1$)', BLUE, '-', d_pe[col], d_g)]
    for key, lab, c, ls in BENCH:
        curves.append((key, lab, c, ls, dx[f'{key}_pe'][col], dx[f'{key}_g']))
    rocs = {}
    for key, lab, c, ls, pos, neg in curves:
        a, (lo, hi) = auc(pos, neg), boot_ci(pos, neg)
        rocs[key] = (roc(pos, neg), a)
        fpr, tpr = rocs[key][0]
        emit(f'    {key:3s} AUC {a:.3f} [{lo:.2f}, {hi:.2f}]; TPR at FPR ≤ 0.1: {tpr[fpr <= 0.1].max():.2f}, '
             f'at FPR ≤ 0.3: {tpr[fpr <= 0.3].max():.2f}')
    emit('    (benchmark AUCs as dedx_benchmark.txt; bootstrap here uses seed 0, so CIs can differ in the 2nd decimal)')

    plot(a3, col, pidx, d_pe, d_g, j_ex, k_ex, curves, rocs)
    emit('')
    emit(f'Outputs: {OUT_PDF}, {OUT_PNG}')
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(l for l in L if not l.startswith('    p+e ') and not l.startswith('    γ   ')))


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot(a3, col, pidx, d_pe, d_g, j_ex, k_ex, curves, rocs):
    pe, mt = np.load(PE), np.load(MT)
    fig = plt.figure(figsize=(7.0, 2.3))
    b, h = 0.17, 0.76

    # (a) ΔL vs angle
    ax = fig.add_axes([0.062, b, 0.255, h])
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.scatter(a3[col], d_pe[col], s=11, color=BLUE, edgecolor='white', linewidth=0.4, zorder=3,
               label='proton + electron')
    ax.scatter(a3[pidx], d_g, s=13, marker='^', color=ORANGE, edgecolor='white', linewidth=0.4, zorder=3,
               label='photon (at partner angle)')
    ax.set_xscale('log')
    ax.set_xlim(0.3, 11)
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10'])
    ax.set_xlabel(r'p+e 3D opening angle ($^\circ$)')
    ax.set_ylabel(r'$\Delta L = L(\gamma) - L(p{+}e)$')
    lo, hi = min(d_pe[col].min(), d_g.min()), max(d_pe[col].max(), d_g.max())
    ax.set_ylim(lo - 0.3, hi + 1.0)
    ax.legend(loc='upper left', frameon=False, fontsize=6.5, handletextpad=0.1, borderaxespad=0.1,
              labelspacing=0.3, markerscale=1.2)
    style(ax)
    ax.grid(False, which='minor')
    ax.text(-0.02, 1.02, '(a)', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK)

    # (b) example images: rows = p+e event, matched photon; cols = target, p+e fit, γ fit
    rows = [(pe['images'][j_ex], best_img('pe128_hpe', j_ex), best_img('pe128_hg', j_ex), d_pe[j_ex],
             'proton + electron'),
            (mt['images'][k_ex], best_img('g64_hpe', k_ex), best_img('g64_hg', k_ex), d_g[k_ex], 'photon')]
    x0, w, gap = 0.383, 0.104, 0.005
    hh = w * 7.0 / 2.3
    vgap = 0.075
    ytop = b + h - 0.045
    for r_, (tgt, hp, hg, d, lab) in enumerate(rows):
        vmax = max(float(tgt.max()), 0.05)
        norm = LogNorm(vmin=0.02, vmax=vmax)
        y = ytop - (r_ + 1) * hh - r_ * vgap
        for c_, img in enumerate((tgt, hp, hg)):
            axi = fig.add_axes([x0 + c_ * (w + gap), y, w, hh])
            axi.imshow(np.ma.masked_less_equal(img, 0.02), cmap=TRACK_CMAP, norm=norm, interpolation='nearest')
            axi.set_facecolor('white')
            axi.set_xticks([]); axi.set_yticks([])
            for s in axi.spines.values():
                s.set_color(INK if c_ == 0 else GRID); s.set_linewidth(0.8)
            if r_ == 0:
                axi.set_title(('event', 'fit as p+e', r'fit as $\gamma$')[c_], fontsize=7.5, color=INK, pad=2.5)
            if c_ == 0:
                axi.set_ylabel(lab, fontsize=7, color=INK, labelpad=9)
                axi.plot([-0.07], [0.5], transform=axi.transAxes, clip_on=False, ls='none',
                         marker='o' if r_ == 0 else '^', ms=4, color=BLUE if r_ == 0 else ORANGE, mec='white', mew=0.4)
                if r_ == 0:
                    axi.text(-0.02, 1.16, '(b)', transform=axi.transAxes, ha='right', va='bottom', fontsize=8,
                             color=INK)
        fig.text(x0 + 1.5 * w + gap, y - 0.01, rf'$\Delta L = {d:+.2f}$', ha='center', va='top',
                 fontsize=7, color=INK)

    # (c) ROC
    ax = fig.add_axes([0.778, b, 0.212, h])
    for key, lab, c, ls, pos, neg in reversed(curves):
        (fpr, tpr), a = rocs[key]
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.6 if key == 'ΔL' else 1.2, drawstyle='steps-post',
                zorder=4 if key == 'ΔL' else 3, label=f'{lab}  {a:.2f}')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('photons called p+e')
    ax.set_ylabel('co-linear p+e called p+e', labelpad=1)
    hnd, lab = ax.get_legend_handles_labels()
    ax.legend(hnd[::-1], lab[::-1], loc='lower right', frameon=False, fontsize=6, handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25, title='AUC', title_fontsize=6,
              alignment='right')
    style(ax)
    ax.text(-0.02, 1.02, '(c)', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)


if __name__ == '__main__':
    main()
