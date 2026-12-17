"""
em_paper.py: paper figure `fig:em` (single electrons and photons).

The message: for showers the vertex initial guess already sits at the floor set by shower-to-shower
fluctuations, the image loss cannot tell the guess from the truth, and what the fit adds is recovering
the direction from poor starts.

(a) Vertex-guess error |Δp|/|p| (p_z folded), cumulative over events, for electrons and photons:
    on the real val events (the fits' starting points) and on independent Geant4 (edep-sim) showers
    simulated at each event's true momentum (32 per event, studies/edep_bench/). The Geant4 curve is
    the error the guess would make from shower randomness alone.
(b) Percentage of events where the loss is lower at the guess (fit) than at the truth, ± binomial SE, under SUW1 (λ = 10;
    the fits' loss; SW1 is in the .txt report only); guess and fit are the same events, joined by a line;
    scored with 32 fresh LDM samples per momentum (filled; paper_plots/loss_at_truth/) and with 32
    independent Geant4 showers per momentum (open; studies/edep_bench/oracle_report.txt, which keeps only
    the per-case mean, SEM and fraction). Fits: suw1 λ10 + const05 renoise runs, vertex start.
(c, d) Median 3D angle error (p_z folded) vs iteration for electrons (c) and photons (d), from the
    vertex guess, from a perturbed guess (direction rotated by N(0, 30°), |p| scaled by exp N(0, 0.5))
    and from a random start; suw1 λ10, default step renoise, seed 0, 40 iterations. The band is the
    median 3D error of the vertex guess on Geant4 showers at the true momentum (the floor of (a)).

All panels: the first 128 val events of each particle, keeping events with deposited fraction
Σ pixels / |p| ≥ 0.1 (127 e, 115 γ; the same cut as FINDINGS §4).

Inputs (read only):
    paper_plots/loss_at_truth/loss_at_truth_{electron,photon}.npz   (truth / init / fit momenta, LDM losses, deposited fraction)
    studies/edep_bench/data/{electron,photon}_truth/batch{,_mom}_*.npy  (Geant4 showers at the truth, 77 MB)
    studies/edep_bench/oracle_report.txt                              (Geant4 and LDM mean log ratios)
    studies/results/electron_val128_weak_init/suw1_l10-{vertex,ang30_pm05,random}/events/*/data_files/mom_path.npy
    studies/results/photon_val128_init/suw1_l10-{vertex,ang30_pm05,random}/events/*/data_files/mom_path.npy
The 768 momentum paths and the Geant4 vertex guesses are cached in em_paper_cache.npz on the first run
(~30 s on a login node, numpy only); later runs read the cache. --rebuild forces a rebuild.

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ldm && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
    python paper_plots/electron_photon/em_paper.py [--rebuild]
Outputs:
    paper/images/plot_em_paper.pdf                       (7.0 in, double column)
    paper_plots/electron_photon/plot_em_paper.png
    paper_plots/electron_photon/plot_em_paper.txt        (every plotted number, with sources)
    paper_plots/electron_photon/em_paper_cache.npz
"""
import glob
import os
import re
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_em_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_em_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_em_paper.txt')
CACHE = os.path.join(HERE, 'em_paper_cache.npz')

PARTICLES = ('electron', 'photon')
LAT = {p: os.path.join(ROOT, 'paper_plots', 'loss_at_truth', f'loss_at_truth_{p}.npz') for p in PARTICLES}
G4 = {p: os.path.join(ROOT, 'studies', 'edep_bench', 'data', f'{p}_truth') for p in PARTICLES}
ORACLE = os.path.join(ROOT, 'studies', 'edep_bench', 'oracle_report.txt')
INIT_ROOT = {'electron': 'studies/results/electron_val128_weak_init',
             'photon': 'studies/results/photon_val128_init'}
STARTS = ('vertex', 'ang30_pm05', 'random')
N_EV = 128
DEP_CUT = 0.1

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
PCOLOR = {'electron': BLUE, 'photon': ORANGE}
PLABEL = {'electron': 'electron', 'photon': 'photon'}
START_LS = {'vertex': '-', 'ang30_pm05': (0, (4, 1.6)), 'random': (0, (1, 1.3))}
START_LABEL = {'vertex': 'vertex guess', 'ang30_pm05': 'perturbed guess', 'random': 'random start'}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def angle(a, b):
    c = np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def build_cache():
    from protoninfer.initial_guess import vertex_initial_guess
    t0 = time.time()
    out = {}
    for p in PARTICLES:
        lat = np.load(LAT[p])
        truth = lat['moms'][:, 0]
        # Geant4 showers at the truth: per-shower vertex-guess error (as studies/edep_bench/edep_bench_report.py)
        files = sorted(glob.glob(os.path.join(G4[p], 'batch_mom_*.npy')), key=lambda f: int(f.rsplit('_', 1)[1][:-4]))
        smoms = np.concatenate([np.load(f) for f in files]).astype(float)
        simgs = np.concatenate([np.load(f.replace('batch_mom_', 'batch_')) for f in files]).astype(np.float32)
        owner = np.full(len(smoms), -1)
        for i in range(N_EV):
            owner[np.abs(smoms - truth[i]).max(1) < 1e-2] = i
        g_ev, g_frac, g_ang, n_fail = [], [], [], 0
        for s in range(len(smoms)):
            i = owner[s]
            if i < 0:
                continue
            g = vertex_initial_guess(simgs[s], particle=p)
            if g is None:
                n_fail += 1
                continue
            G, T = fold(np.array(g[0])), fold(truth[i])
            g_ev.append(i)
            g_frac.append(np.linalg.norm(G - T) / np.linalg.norm(truth[i]))
            g_ang.append(angle(G, T))
        out[f'{p}_g4_event'] = np.array(g_ev)
        out[f'{p}_g4_frac'] = np.array(g_frac)
        out[f'{p}_g4_ang'] = np.array(g_ang)
        out[f'{p}_g4_nfail'] = n_fail
        out[f'{p}_g4_nshowers'] = int((owner >= 0).sum())
        # momentum paths of the init-robustness runs
        for st in STARTS:
            r = os.path.join(ROOT, INIT_ROOT[p], f'suw1_l10-{st}')
            P = np.stack([np.load(f'{r}/events/event_{i:03d}/data_files/mom_path.npy').reshape(-1, 3)
                          for i in range(N_EV)])
            T = np.load(f'{r}/summary/summary.npz')['truth_momentum']
            if np.abs(T - truth).max() > 1e-3:
                raise ValueError(f'{r}: events differ from {LAT[p]}')
            out[f'{p}_path_{st}'] = P
    np.savez(CACHE, **out)
    print(f'cache built in {time.time() - t0:.1f} s')


def parse_oracle():
    """{(particle, score, scorer, which): (mean, sem, frac_lower, n)} from oracle_report.txt."""
    res, part, n = {}, None, None
    score = None
    for line in open(ORACLE):
        m = re.match(r'^(electron|photon): (\d+) events', line)
        if m:
            part, n = m.group(1), int(m.group(2))
            continue
        m = re.match(r'^\s+(\w+)?\s+(Geant4|LDM):\s+init vs truth ([+-][\d.]+) ± ([\d.]+) \(first lower in (\d+)%\);'
                     r'\s+fit vs truth ([+-][\d.]+) ± ([\d.]+) \(first lower in (\d+)%\)', line)
        if m and part:
            if m.group(1):
                score = m.group(1)
            sc = m.group(2)
            res[(part, score, sc, 'init')] = (float(m.group(3)), float(m.group(4)), int(m.group(5)) / 100, n)
            res[(part, score, sc, 'fit')] = (float(m.group(6)), float(m.group(7)), int(m.group(8)) / 100, n)
    return res


def main():
    if '--rebuild' in sys.argv or not os.path.exists(CACHE):
        build_cache()
    C = np.load(CACHE)
    oracle = parse_oracle()
    L = []

    def emit(s=''):
        L.append(s)

    emit('em_paper.py: fig:em (single electrons and photons). Every plotted number; pz folded throughout.')
    emit(f'Events: first {N_EV} val events per particle, deposited fraction >= {DEP_CUT}.')
    emit('')
    D = {}
    for p in PARTICLES:
        lat = np.load(LAT[p])
        keep = lat['dep'] >= DEP_CUT
        truth, init, fit = (fold(lat['moms'][:, j]) for j in range(3))
        pt = np.linalg.norm(truth, axis=1)
        real_frac = np.linalg.norm(init - truth, axis=1) / pt
        real_ang = angle(init, truth)
        ev = C[f'{p}_g4_event']
        g_keep = keep[ev]
        d = dict(keep=keep, real_frac=real_frac[keep], real_ang=real_ang[keep],
                 g4_frac=C[f'{p}_g4_frac'][g_keep], g4_ang=C[f'{p}_g4_ang'][g_keep])
        # LDM loss ratios (all events passing the cut; the oracle LDM lines use a ≥ 8-shower subset)
        for s in ('sw', 'suw1_l10'):
            Lm = lat[f'loss_{s}'].mean(-1)[keep]
            for j, w in ((1, 'init'), (2, 'fit')):
                r = np.log(Lm[:, j] / Lm[:, 0])
                d[f'ldm_{s}_{w}'] = r
        # paths
        for st in STARTS:
            P = fold(C[f'{p}_path_{st}'][keep])
            d[f'path_{st}'] = np.median(angle(P, truth[keep][:, None, :]), axis=0)
            d[f'pathfrac_{st}'] = np.median(np.linalg.norm(P - truth[keep][:, None, :], axis=-1)
                                            / pt[keep][:, None], axis=0)
        D[p] = d

        emit(f'── {p} ({keep.sum()} events; {LAT[p]}) ──')
        emit('(a) vertex-guess |Δp|/|p| and 3D angle, medians:')
        emit(f'    real val events (init = mom_path[0] of {lat["root"]}): {np.median(d["real_frac"]):.3f}, '
             f'{np.median(d["real_ang"]):.1f}°  (N = {len(d["real_frac"])})')
        emit(f'    Geant4 showers at the true momentum ({G4[p]}): {np.median(d["g4_frac"]):.3f}, '
             f'{np.median(d["g4_ang"]):.1f}°  (N = {len(d["g4_frac"])} showers; guess failed on '
             f'{int(C[f"{p}_g4_nfail"])} of {int(C[f"{p}_g4_nshowers"])} matched showers, all events)')
        q = (10, 25, 50, 75, 90)
        emit(f'    quantiles {q} |Δp|/|p|: real {np.percentile(d["real_frac"], q).round(3).tolist()}, '
             f'Geant4 {np.percentile(d["g4_frac"], q).round(3).tolist()}')
        emit('(b) mean log L(x)/L(truth) ± SEM (fraction of events with L(x) < L(truth)):')
        for s in ('sw', 'suw1_l10'):
            for w in ('init', 'fit'):
                r = d[f'ldm_{s}_{w}']
                emit(f'    {s:9s} {w:4s} LDM (this script, N={len(r)}): {r.mean():+.3f} ± {r.std(ddof=1) / np.sqrt(len(r)):.3f} '
                     f'({np.mean(r < 0):.2f}); per-event quantiles 10/50/90 {np.percentile(r, [10, 50, 90]).round(2).tolist()}')
                for sc in ('LDM', 'Geant4'):
                    m, e, f, n = oracle[(p, s, sc, w)]
                    emit(f'    {"":9s} {"":4s} {sc} (oracle_report.txt, N={n}): {m:+.3f} ± {e:.3f} ({f:.2f})'
                         + ('   <- plotted' if sc == 'Geant4' else ''))
        emit('(c/d) median 3D angle (deg) and |Δp|/|p| along the fit, start → iter 10 → 20 → final (iter 39):')
        for st in STARTS:
            a, fr = d[f'path_{st}'], d[f'pathfrac_{st}']
            emit(f'    {st:11s} ({INIT_ROOT[p]}/suw1_l10-{st}): 3D {a[0]:.1f} → {a[10]:.1f} → {a[20]:.1f} → {a[-1]:.1f}°; '
                 f'|Δp|/|p| {fr[0]:.3f} → {fr[-1]:.3f}')
        emit(f'    band: Geant4 vertex-guess median 3D angle {np.median(d["g4_ang"]):.1f}°')
        emit('')

    plot(D, oracle)
    emit('Plotted in (b): LDM points use all events passing the cut (this script); Geant4 points are the oracle_report.txt')
    emit('means (126 e / 114 γ events with ≥ 8 showers at each of truth / init / fit). The oracle LDM lines on that subset')
    emit('agree with this script to ≤ 0.01.')
    emit(f'Outputs: {OUT_PDF}, {OUT_PNG}')
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot(D, oracle):
    fig = plt.figure(figsize=(7.0, 2.25))
    b, h = 0.175, 0.76
    ax_a = fig.add_axes([0.068, b, 0.20, h])
    ax_b = fig.add_axes([0.352, b, 0.215, h])
    ax_c = fig.add_axes([0.655, b, 0.162, h])
    ax_d = fig.add_axes([0.830, b, 0.162, h], sharey=ax_c)

    # (a) CDFs
    for p in PARTICLES:
        d = D[p]
        for key, ls, lw in (('real_frac', '-', 1.4), ('g4_frac', (0, (3.5, 1.5)), 1.2)):
            v = np.sort(d[key])
            ax_a.plot(np.r_[0, v], np.r_[0, np.arange(1, len(v) + 1) / len(v)], color=PCOLOR[p], ls=ls, lw=lw,
                      drawstyle='steps-post')
    ax_a.set_xlim(0, 1.2)
    ax_a.set_ylim(0, 1.0)
    ax_a.set_xlabel(r'vertex-guess error $|\Delta \vec p|/|\vec p|$')
    ax_a.set_ylabel('fraction of events')
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=BLUE, lw=1.4), Line2D([], [], color=ORANGE, lw=1.4),
            Line2D([], [], color=INK2, lw=1.4), Line2D([], [], color=INK2, lw=1.2, ls=(0, (3.5, 1.5)))]
    ax_a.legend(hand, ['electron', 'photon', 'validation event', 'Geant4 at true $\\vec p$'], loc='lower right',
                frameon=False, fontsize=6.5, handlelength=2.0, borderaxespad=0.2, labelspacing=0.3)
    style(ax_a)

    # (b) % of events where the loss is lower at the guess / fit than at the truth (SUW1 λ10, the fits' loss).
    # Guess and fit are the same events, so each image source is a line from guess to fit.
    ax_b.axhline(50, color=INK2, lw=0.8, zorder=1)
    s = 'suw1_l10'
    for x0, p in ((0, 'electron'), (2, 'photon')):
        for src, dx, ls, mfc in (('LDM', -0.05, '-', None), ('Geant4', 0.05, (0, (3, 1.5)), 'white')):
            fs, es = [], []
            for w in ('init', 'fit'):
                if src == 'LDM':
                    r = D[p][f'ldm_{s}_{w}']
                    f, n = np.mean(r < 0), len(r)
                else:
                    _, _, f, n = oracle[(p, s, 'Geant4', w)]
                fs.append(100 * f)
                es.append(100 * np.sqrt(f * (1 - f) / n))
            xs = np.array([x0, x0 + 1]) + dx
            ax_b.plot(xs, fs, color=PCOLOR[p], ls=ls, lw=1.1, zorder=2)
            ax_b.errorbar(xs, fs, yerr=es, fmt='o', ms=4.2, color=PCOLOR[p], mec=PCOLOR[p],
                          mfc=mfc if mfc else PCOLOR[p], mew=1.0, elinewidth=1.0, capsize=0, zorder=3)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels(['guess', 'fit', 'guess', 'fit'])
    ax_b.tick_params(axis='x', length=0)
    for gi, p in ((0.5, 'electron'), (2.5, 'photon')):
        ax_b.text(gi, -0.118, PLABEL[p], transform=ax_b.get_xaxis_transform(), ha='center', va='top',
                  fontsize=8, color=INK)
    ax_b.axvline(1.5, color=GRID, lw=0.8)
    ax_b.set_xlim(-0.6, 3.6)
    ax_b.set_ylim(25, 85)
    ax_b.set_ylabel('events with lower loss\nthan at the truth (%)', linespacing=1.0)
    ax_b.legend([Line2D([], [], marker='o', ls='-', color=INK2, ms=4.2, lw=1.1),
                 Line2D([], [], marker='o', ls=(0, (3, 1.5)), color=INK2, mfc='white', ms=4.2, lw=1.1)],
                ['LDM images', 'Geant4 showers'], loc='lower left', frameon=False, fontsize=6.5, handlelength=2.4,
                handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
    style(ax_b)
    ax_b.grid(False, axis='x')

    # (c, d) median 3D angle vs iteration
    it = np.arange(40)
    for ax, p in ((ax_c, 'electron'), (ax_d, 'photon')):
        floor = np.median(D[p]['g4_ang'])
        ax.axhline(floor, color=INK2, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        for st in STARTS:
            ax.plot(it, D[p][f'path_{st}'], color=PCOLOR[p], ls=START_LS[st], lw=1.4, zorder=3)
        ax.set_xlim(0, 39)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel('iteration')
        ax.text(0.97, 0.97, PLABEL[p], transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK)
        style(ax)
    ax_c.set_ylim(0, 80)
    ax_c.set_ylabel(r'median 3D angle error ($^\circ$)')
    plt.setp(ax_d.get_yticklabels(), visible=False)
    # legend of the starts (line style; color is the particle)
    ax_d.legend([Line2D([], [], color=INK2, ls=START_LS[st], lw=1.4) for st in STARTS]
                + [Line2D([], [], color=INK2, ls=(0, (1, 1.5)), lw=0.8)],
                ['vertex guess', 'perturbed guess', 'random start', 'vertex guess\non Geant4'],
                loc='upper right', bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=6.0, handlelength=2.2,
                handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)

    for ax, lab in ((ax_a, '(a)'), (ax_b, '(b)'), (ax_c, '(c)'), (ax_d, '(d)')):
        ax.text(-0.02 if ax is not ax_d else 0.02, 1.02, lab, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=8, color=INK)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)


if __name__ == '__main__':
    main()
