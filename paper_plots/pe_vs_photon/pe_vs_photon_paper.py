"""
pe_vs_photon_paper.py: paper figure `fig:pe` (proton + electron vs photon hypothesis test).

Energy-matched set (FINDINGS section 5, 2026-12-17; photon pool job 2975836, fits 2975849): 256 co-linear
proton + electron overlays (`pe_val_ematched256`, 3D opening angle < 10°) and 256 newly simulated photons with
the same deposited energy (±5%) that are their SW1-nearest look-alikes (`pe_photon_matches_ematched256`).
Every event was fitted under both hypotheses with SW1, with two seeds, then rescored with SW1 as the best of
64 fresh LDM samples at each hypothesis's best momenta. ΔL = L(γ) − L(p+e); ΔL > 0 calls p+e. Shape only
(SW1 fit and score). The score is the fit's own loss, not min(fit, initial guess) (Zev, 2026-12-17: the latter
leans on the initial guess, so it does not test the inference).
(Until 2026-12-17 the figure showed the 64-pair set of job 829433: AUC 0.84.)

(a) ΔL vs the p+e 3D opening angle for the p+e events and their matched photons, each photon at its
    partner's angle; seed PRIMARY_SEED.
(b) One p+e event and its matched photon: target image, the p+e fit and the photon fit (the fit chains' best
    images, `best_img.npy`); seed PRIMARY_SEED. Among pairs with opening angle < 5°, the 16 whose two ΔL ranks
    are jointly closest to their group medians are candidates (typical, not picked on the outcome); EX_PHOTON
    was picked from them by eye as a photon that looks like a single shower.
(c) ROC curves, p+e (positive) vs matched photons, for SW1 ΔL (mean of the two seeds' curves, so the area is the
    mean AUC) and three conventional dE/dx benchmarks scored on the same events
    (studies/study_scripts/dedx_benchmark.py; they don't depend on the fit seed):
    V3 trunk dE/dx on the xy image of p+e summed (single view, like ΔL), V1 trunk dE/dx in 2 views of
    the electron alone (assumes ideal p/e separation), V6 boosted ring classifier (ceiling).

Inputs (read only):
    studies/results/pe_vs_photon_ematched256_seed{0,1}/pe_sw_{pe256,g256}_{hpe,hg}/rescore.npz
    the same runs of PRIMARY_SEED: events/event_NNN/data_files/best_img.npy (2 events)
    datasets/pe_dataset/pe_val_ematched256.npz, datasets/pe_dataset/pe_photon_matches_ematched256.npz
    studies/study_plots/pe_vs_photon/dedx_ematched256_seed0/dedx_benchmark_scores.npz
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_pe_vs_photon_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_pe_vs_photon_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_pe_vs_photon_paper.txt')

SEEDS = (0, 1)
PRIMARY_SEED = 0     # panels (a), (b)
RES = os.path.join(ROOT, 'studies', 'results', 'pe_vs_photon_ematched256_seed{}')
RUN_KEYS = ('pe256_hpe', 'pe256_hg', 'g256_hpe', 'g256_hg')
PE = os.path.join(ROOT, 'datasets', 'pe_dataset', 'pe_val_ematched256.npz')
MT = os.path.join(ROOT, 'datasets', 'pe_dataset', 'pe_photon_matches_ematched256.npz')
DEDX = os.path.join(ROOT, 'studies', 'study_plots', 'pe_vs_photon', 'dedx_ematched256_seed0',
                    'dedx_benchmark_scores.npz')
SCORE = 'fit_sw_best'
COLIN = 10.0
EX_MAX_ANGLE = 5.0   # example pair: partner opening angle below this (clearly co-linear)
EX_PHOTON = 109      # example photon, picked by eye among the 16 pairs closest to the group medians
    # (looks like one shower; Zev, 2026-12-14, asked for that). None = the closest pair.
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


def run_dir(key, seed):
    return os.path.join(RES.format(seed), f'pe_sw_{key}')


def best_img(key, i):
    return np.load(os.path.join(run_dir(key, PRIMARY_SEED), 'events', f'event_{i:03d}', 'data_files',
                                'best_img.npy'))


def auc(pos, neg):
    """P(pos > neg) + P(tie) / 2."""
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')
    return float(below.mean() / (2 * len(neg)))


def roc(pos, neg):
    thr = np.r_[np.inf, np.sort(np.unique(np.r_[pos, neg]))[::-1], -np.inf]
    return np.array([(neg >= t).mean() for t in thr]), np.array([(pos >= t).mean() for t in thr])


def mean_roc(curves):
    """Vertical average of step ROC curves on the photon grid k / n, which keeps the area at the mean AUC."""
    n = len(curves[0][1])
    fpr = np.arange(n + 1) / n
    tprs = []
    for pos, neg in curves:
        f, t = roc(pos, neg)
        tprs.append([t[f <= x + 1e-9].max() for x in fpr])
    return fpr, np.mean(tprs, 0)


def load():
    pe, mt, dx = np.load(PE), np.load(MT), np.load(DEDX)
    a3, pidx = pe['angle3d'].astype(float), mt['pe_index'].astype(int)
    assert (a3 < COLIN).all() and np.allclose(mt['pe_angle3d'], a3[pidx])
    assert np.allclose(dx['angle3d'], a3) and (dx['pe_index'] == pidx).all()
    L = {}
    for s in SEEDS:
        for k in RUN_KEYS:
            z = np.load(os.path.join(run_dir(k, s), 'rescore.npz'), allow_pickle=True)
            assert str(z['hypothesis']) == ('proton+electron' if k.endswith('hpe') else 'photon')
            L[s, k] = z[SCORE]
            assert len(L[s, k]) == len(a3)      # event i = dataset index i (event_offset 0, no index list)
    d_pe = {s: L[s, 'pe256_hg'] - L[s, 'pe256_hpe'] for s in SEEDS}
    d_g = {s: L[s, 'g256_hg'] - L[s, 'g256_hpe'] for s in SEEDS}
    return pe, mt, dx, a3, pidx, L, d_pe, d_g


def main():
    pe, mt, dx, a3, pidx, LS, d_pe, d_g = load()
    out = []
    emit = out.append
    emit('pe_vs_photon_paper.py: fig:pe, energy-matched 256-pair set, SW1 fit + SW1 score (best of 64 fresh samples).')
    emit(f'ΔL = L(γ) − L(p+e) from {os.path.relpath(RES, ROOT)}/pe_sw_{{pe256,g256}}_{{hg,hpe}}/rescore.npz [{SCORE}], '
         f'seeds {SEEDS}.')
    emit(f'Events: {len(a3)} p+e (3D opening angle {a3.min():.2f}–{a3.max():.2f}°), {len(pidx)} matched photons '
         f'({os.path.relpath(MT, ROOT)}). (a), (b): seed {PRIMARY_SEED}; (c): mean over the seeds.')
    emit('')

    # AUCs, 95% bootstrap over events; the two seeds share the events, so they share the resampled indices
    scores = {f'ΔL seed {s}': (d_pe[s], d_g[s]) for s in SEEDS}
    scores.update({key: (dx[f'{key}_pe'], dx[f'{key}_g']) for key, *_ in BENCH})
    names = list(scores)
    rng = np.random.default_rng(0)
    n1, n2 = len(a3), len(pidx)
    boot = np.empty((N_BOOT, len(names)))
    for b in range(N_BOOT):
        i, j = rng.integers(0, n1, n1), rng.integers(0, n2, n2)
        boot[b] = [auc(scores[k][0][i], scores[k][1][j]) for k in names]
    val = np.array([auc(*scores[k]) for k in names])
    ns = len(SEEDS)
    emit(f'AUC, p+e vs matched γ (95% bootstrap over events, {N_BOOT} resamples; larger score calls p+e):')

    def line(label, v, b):
        lo, hi = np.quantile(b, [0.025, 0.975])
        emit(f'  {label:22s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    for k, v, b in zip(names, val, boot.T):
        line(k, v, b)
    mean_auc, mean_boot = val[:ns].mean(), boot[:, :ns].mean(1)
    line('ΔL mean of seeds', mean_auc, mean_boot)
    emit('  paired differences, mean ΔL AUC minus benchmark:')
    for q, (key, *_) in enumerate(BENCH):
        line(f'  ΔL − {key}', mean_auc - val[ns + q], mean_boot - boot[:, ns + q])
    emit(f'  (benchmarks from {os.path.relpath(DEDX, ROOT)})')
    # p+e kept when 10% of photons are called p+e, same bootstrap scheme (the AUC alone hides this region)
    keep = lambda pos, neg: float((pos > np.quantile(neg, 0.9)).mean())  # noqa: E731
    rng = np.random.default_rng(0)
    kb = np.empty((N_BOOT, len(names)))
    for b in range(N_BOOT):
        i, j = rng.integers(0, n1, n1), rng.integers(0, n2, n2)
        kb[b] = [keep(scores[k][0][i], scores[k][1][j]) for k in names]
    kv = np.array([keep(*scores[k]) for k in names])
    emit('p+e kept at 10% photon misidentification:')
    line('ΔL mean of seeds', kv[:ns].mean(), kb[:, :ns].mean(1))
    for q, (key, *_) in enumerate(BENCH):
        line(key, kv[ns + q], kb[:, ns + q])
        line(f'ΔL − {key}', kv[:ns].mean() - kv[ns + q], kb[:, :ns].mean(1) - kb[:, ns + q])
    emit('')
    for s in SEEDS:
        emit(f'seed {s}: right at ΔL = 0: p+e {np.mean(d_pe[s] > 0):.3f}, γ {np.mean(d_g[s] < 0):.3f}; median ΔL p+e '
             f'{np.median(d_pe[s]):+.3f}, γ {np.median(d_g[s]):+.3f}; pair order (γ below its own p+e) '
             f'{np.mean(d_pe[s][pidx] > d_g[s]):.2f}')
    emit(f'seed-to-seed correlation of ΔL: p+e {np.corrcoef(d_pe[0], d_pe[1])[0, 1]:.2f}, '
         f'γ {np.corrcoef(d_g[0], d_g[1])[0, 1]:.2f}')
    emit('')

    # example pair: candidates are jointly closest to the group medians (rank distance)
    dp, dg = d_pe[PRIMARY_SEED], d_g[PRIMARY_SEED]
    rk_pe = np.argsort(np.argsort(dp[pidx])) / (len(pidx) - 1)
    rk_g = np.argsort(np.argsort(dg)) / (len(dg) - 1)
    cost = np.abs(rk_pe - 0.5) + np.abs(rk_g - 0.5) + np.where(a3[pidx] < EX_MAX_ANGLE, 0, 9)
    k_ex = int(np.argmin(cost)) if EX_PHOTON is None else EX_PHOTON
    assert cost[k_ex] < 9, 'example photon must have a partner below EX_MAX_ANGLE'
    j_ex = int(pidx[k_ex])
    emit(f'(b) example photon {"picked by eye (EX_PHOTON)" if EX_PHOTON is not None else "closest to medians"}; '
         f'rank cost {cost[k_ex]:.2f}, place {int((cost < cost[k_ex]).sum()) + 1} of {len(cost)} '
         f'(minimum {cost.min():.2f}, photon {int(np.argmin(cost))})')
    emit(f'(b) example: p+e {j_ex} (3D opening angle {a3[j_ex]:.1f}°, ΔL {dp[j_ex]:+.3f}, rank {rk_pe[k_ex]:.2f}) and '
         f'its matched photon {k_ex} (ΔL {dg[k_ex]:+.3f}, rank {rk_g[k_ex]:.2f}); match SW1 {mt["sw1"][k_ex]:.2f}; '
         f'deposits p+e {pe["edep_p"][j_ex] + pe["edep_e"][j_ex]:.1f} MeV, γ {mt["edep"][k_ex]:.1f} MeV')
    for kind, idx, r in (('p+e', j_ex, 'pe256'), ('γ', k_ex, 'g256')):
        emit(f'  {kind}: best-of-64 SW1 under p+e {LS[PRIMARY_SEED, r + "_hpe"][idx]:.3f}, under γ '
             f'{LS[PRIMARY_SEED, r + "_hg"][idx]:.3f}')
    emit('')

    curves = [('ΔL', r'$\Delta L$ (SW$_1$)', BLUE, '-', mean_roc([(d_pe[s], d_g[s]) for s in SEEDS]), mean_auc)]
    for q, (key, lab, c, ls) in enumerate(BENCH):
        curves.append((key, lab, c, ls, roc(*scores[key]), val[ns + q]))
    emit('(c) ROC points:')
    for key, _, _, _, (fpr, tpr), a in curves:
        emit(f'  {key:3s} AUC {a:.3f}; p+e kept at 10% photon misidentification {tpr[fpr <= 0.1].max():.2f}, '
             f'at 30% {tpr[fpr <= 0.3].max():.2f}')
    emit('')

    emit('(a) per event: kind, dataset index, 3D opening angle (deg; photons at their partner), ΔL per seed')
    for i in np.argsort(a3):
        emit(f'    p+e {i:3d} {a3[i]:6.2f} ' + ' '.join(f'{d_pe[s][i]:+.4f}' for s in SEEDS))
    for k in np.argsort(a3[pidx]):
        emit(f'    γ   {k:3d} {a3[pidx[k]]:6.2f} ' + ' '.join(f'{d_g[s][k]:+.4f}' for s in SEEDS)
             + f'   (partner p+e {pidx[k]})')

    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(l for l in out if not l.startswith(('    p+e', '    γ'))))
    plot(pe, mt, a3, pidx, dp, dg, j_ex, k_ex, curves)


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot(pe, mt, a3, pidx, d_pe, d_g, j_ex, k_ex, curves):
    fig = plt.figure(figsize=(7.0, 2.3))
    b, h = 0.17, 0.76

    # (a) ΔL vs angle
    ax = fig.add_axes([0.062, b, 0.255, h])
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.scatter(a3, d_pe, s=7, color=BLUE, edgecolor='white', linewidth=0.25, alpha=0.85, zorder=3,
               label='proton + electron')
    ax.scatter(a3[pidx], d_g, s=8, marker='^', color=ORANGE, edgecolor='white', linewidth=0.25, alpha=0.85,
               zorder=3, label='photon (at partner angle)')
    ax.set_xlim(-0.2, 10.2)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel(r'p+e 3D opening angle ($^\circ$)')
    ax.set_ylabel(r'$\Delta L = L(\gamma) - L(p{+}e)$')
    lo, hi = min(d_pe.min(), d_g.min()), max(d_pe.max(), d_g.max())
    ax.set_ylim(lo - 0.3, hi + 0.22 * (hi - lo))
    ax.legend(loc='upper left', frameon=False, fontsize=6.5, handletextpad=0.1, borderaxespad=0.1,
              labelspacing=0.3, markerscale=1.5)
    style(ax)
    ax.text(-0.02, 1.02, '(a)', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK)

    # (b) example images: rows = p+e event, matched photon; cols = target, p+e fit, γ fit
    rows = [(pe['images'][j_ex], best_img('pe256_hpe', j_ex), best_img('pe256_hg', j_ex), d_pe[j_ex],
             'proton + electron'),
            (mt['images'][k_ex], best_img('g256_hpe', k_ex), best_img('g256_hg', k_ex), d_g[k_ex], 'photon')]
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
    for key, lab, c, ls, (fpr, tpr), a in reversed(curves):
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.6 if key == 'ΔL' else 1.2, drawstyle='steps-post',
                zorder=4 if key == 'ΔL' else 3, label=f'{lab}  {a:.3f}')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('photons called p+e')
    ax.set_ylabel('p+e called p+e', labelpad=1)
    hnd, lab = ax.get_legend_handles_labels()
    ax.legend(hnd[::-1], lab[::-1], loc='lower right', frameon=False, fontsize=6, handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25, title='AUC', title_fontsize=6,
              alignment='right')
    style(ax)
    ax.text(-0.02, 1.02, '(c)', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
