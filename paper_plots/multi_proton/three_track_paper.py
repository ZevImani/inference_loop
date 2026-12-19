"""
three_track_paper.py: paper figure `fig:three_track` (appendix: counting up to three protons).

What it shows: the loss ratio L2/L3 (best 2-track fit over best 3-track fit; > 1 means a third track explains
the image better) for the 256 held-out pairs and 128 triplets of fig:model_order, seed 0. Each loss is the
best of B = 64 fresh pure-noise LDM samples at the fit's best momenta (rescore.npz fit_<score>). The 3-track
fit starts from the event's 2-track fit plus a third track along the energy that fit leaves unexplained
(protoninfer.initial_guess.add_residual_track); the dashed histograms score that start, before any fitting
(rescore.npz init_<score> of p<k>-h3).
  (a) SW1 arm: fitted and scored with SW1, shape only;
  (b) SUW1 arm (lambda = 3): sees the total energy, which alone separates pairs from triplets.
The .txt gives the AUCs of L2/L3 (bootstrap over events), the paired fit-minus-start AUC change, the fraction
of events whose loss drops, the three-way counts (1, 2 or 3 protons) with the elbow rule of
model_order_report.py, and the total-deposit baseline.

Three-way rule: choose the smallest n whose ratio L_n/L_{n+1} is below its threshold t_n (else 3). The two
thresholds are calibrated jointly (99 x 99 quantile grid) for the best balanced accuracy over 1, 2 and 3 true
protons, two-fold as in fig:model_order: each half of the events (even / odd index) is called with the
thresholds of the other half. Single protons have no 3-track fit; L3 = L2 for them (no drop), which can only
matter after a 1 -> 2 miscount (model_order_report.py explains why).

Inputs: studies/results/model_order_{sw_pt,pt}_seed0/p1-h{1,2}, p{2,3}-h{1,2,3}/rescore.npz (jobs 2925249,
3279534); datasets/multi_proton/p{2,3}_val.npz for the deposit baseline. One seed (Zev, 2026-12-17).
Login node (small npz files, ~1 min). Run from the repo root:
    python paper_plots/multi_proton/three_track_paper.py
Outputs:
    paper/images/plot_three_track_paper.pdf
    paper_plots/multi_proton/plot_three_track_paper.png
    paper_plots/multi_proton/plot_three_track_paper.txt
"""
import itertools
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'study_scripts'))
from model_order_report import choose, balanced_acc  # noqa: E402

RES = os.path.join(ROOT, 'studies', 'results')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_three_track_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_three_track_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_three_track_paper.txt')

ARMS = {'sw': ('model_order_sw_pt_seed0', 'sw_best'),          # arm: (results root, score of its own loss)
        'suw1': ('model_order_pt_seed0', 'suw1_l3_best')}
HYPS = {1: (1, 2), 2: (1, 2, 3), 3: (1, 2, 3)}                 # true protons k -> fitted hypotheses
N_BOOT = 4000
TRIPLET_BINS = [(0, 10), (10, 30), (30, 90)]                   # smallest pairwise 3D angle

ORANGE, PURPLE = '#f47230', '#8e5bd1'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
ORDER_COLORS = {2: ORANGE, 3: PURPLE}
ORDER_LABELS = {2: '2 protons', 3: '3 protons'}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def load_root(root):
    """{k: {n: npz dict}}; all hypotheses of a set must cover the same events."""
    sets = {}
    for k, hyps in HYPS.items():
        files = {n: os.path.join(RES, root, f'p{k}-h{n}', 'rescore.npz') for n in hyps}
        missing = [os.path.relpath(f, ROOT) for f in files.values() if not os.path.exists(f)]
        if missing:
            raise SystemExit(f"missing: {missing}")
        sets[k] = {n: dict(np.load(f, allow_pickle=True)) for n, f in files.items()}
        for n in hyps[1:]:
            if not np.allclose(sets[k][1]['angles'], sets[k][n]['angles'], equal_nan=True):
                raise RuntimeError(f"{root} p{k}: h1 and h{n} cover different events")
    return sets


def auc(neg, pos):
    """P(pos > neg) + P(tie) / 2."""
    neg = np.sort(neg)
    return float((np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')).mean() / (2 * len(neg)))


def ratio23(sets, score, when='fit'):
    """log(L2/L3) for pairs and triplets; L3 from the 3-track fit or its start (when='init')."""
    return {k: np.log(sets[k][2]['fit_' + score] / sets[k][3][f'{when}_' + score]) for k in (2, 3)}


def table(sets, score):
    """(true, L (N, 3), event index, triplet smallest angle) over all sets; singles get L3 = L2."""
    true, L, idx, ang = [], [], [], []
    for k, hyps in HYPS.items():
        cols = [sets[k][n]['fit_' + score] for n in hyps]
        if len(cols) == 2:
            cols.append(cols[-1])
        Lk = np.maximum(np.column_stack(cols), 1e-9)
        true.append(np.full(len(Lk), k)); L.append(Lk); idx.append(np.arange(len(Lk)))
        ang.append(sets[k][1]['angles'])
    return tuple(map(np.concatenate, (true, L, idx, ang)))


def calibrate(true, L):
    drops = np.log(L[:, :-1] / L[:, 1:])
    grids = [np.quantile(drops[:, j], np.linspace(0.01, 0.99, 99)) for j in range(2)]
    best_thr, best_acc = None, -1
    for thr in itertools.product(*grids):
        thr = np.array(thr)
        acc = balanced_acc(true, choose(L, thr), 3)
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    return best_thr, best_acc


def twofold(sets, score):
    """Every event called with the thresholds calibrated on the other half."""
    true, L, idx, ang = table(sets, score)
    chosen = np.zeros(len(true), int)
    thrs = []
    for cal in (idx % 2 == 0, idx % 2 == 1):
        thr, acc = calibrate(true[cal], L[cal])
        thrs.append((thr, acc))
        chosen[~cal] = choose(L[~cal], thr)
    return true, chosen, ang, thrs


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def report(data):
    rng = np.random.default_rng(0)
    L = [f"three_track_paper.py  {time.strftime('%Y-%m-%d %H:%M')}  (figure fig:three_track, appendix)",
         "Seed 0, rescore B = 64 (best of B), seed 1000. r = log(L2/L3), > 0 when the third track lowers the loss.",
         "'start' = the unfitted 3-track start (2-track fit + residual track), scored the same way.", ""]
    for arm, (root, sc) in ARMS.items():
        sets = data[arm]
        L.append(f"== {arm} arm ({root}), fitted and scored with {sc} ==")
        rf, ri = ratio23(sets, sc, 'fit'), ratio23(sets, sc, 'init')
        n2, n3 = len(rf[2]), len(rf[3])
        boot = np.empty((N_BOOT, 2))
        for b in range(N_BOOT):
            i, j = rng.integers(0, n2, n2), rng.integers(0, n3, n3)
            boot[b] = auc(rf[2][i], rf[3][j]), auc(ri[2][i], ri[3][j])
        a_fit, a_ini = auc(rf[2], rf[3]), auc(ri[2], ri[3])
        q = lambda x: np.quantile(x, [0.025, 0.975])  # noqa: E731
        L.append(f"  AUC of L2/L3, {n2} pairs vs {n3} triplets: fit {a_fit:.3f} [{q(boot[:, 0])[0]:.3f}, "
                 f"{q(boot[:, 0])[1]:.3f}]; start {a_ini:.3f} [{q(boot[:, 1])[0]:.3f}, {q(boot[:, 1])[1]:.3f}]; "
                 f"fit - start {a_fit - a_ini:+.3f} [{q(boot[:, 0] - boot[:, 1])[0]:+.3f}, "
                 f"{q(boot[:, 0] - boot[:, 1])[1]:+.3f}] (paired over events)")
        for k in (2, 3):
            L.append(f"  {k} true: L3 < L2 in {(rf[k] > 0).sum()}/{len(rf[k])} = {(rf[k] > 0).mean():.3f} "
                     f"(start {(ri[k] > 0).mean():.3f}); median L2/L3 fit {np.exp(np.median(rf[k])):.3f}, "
                     f"start {np.exp(np.median(ri[k])):.3f}")
        true, chosen, ang, thrs = twofold(sets, sc)
        for h, (thr, acc) in zip(('even', 'odd'), thrs):
            L.append(f"  thresholds calibrated on the {h} events: L1/L2 {np.exp(thr[0]):.3f}, L2/L3 "
                     f"{np.exp(thr[1]):.3f} (calibration balanced accuracy {acc:.3f})")
        accs = []
        L.append("  two-fold three-way counts, rows true, columns chosen 1 2 3:")
        for k in (1, 2, 3):
            sel = true == k
            row = [int((chosen[sel] == n).sum()) for n in (1, 2, 3)]
            ok = row[k - 1]
            lo, hi = wilson(ok, sel.sum())
            accs.append(ok / sel.sum())
            L.append(f"    true {k}: {row}  correct {ok}/{sel.sum()} = {ok / sel.sum():.3f} [{lo:.2f}, {hi:.2f}]")
        L.append(f"  two-fold balanced accuracy (1, 2, 3) {np.mean(accs):.3f}")
        for a, b in TRIPLET_BINS:
            sel = (true == 3) & (ang >= a) & (ang < b)
            L.append(f"    triplets, smallest angle {a}-{b} deg: called 3 in {(chosen[sel] == 3).sum()}/{sel.sum()}")
        L.append("")
    E = {k: np.load(os.path.join(ROOT, 'datasets', 'multi_proton', f'p{k}_val.npz'))['images'].sum((1, 2))
         for k in (2, 3)}
    L.append(f"Baseline, total deposit of the image (no fit): pairs {E[2].min():.1f}-{E[2].max():.1f} MeV, triplets "
             f"{E[3].min():.1f}-{E[3].max():.1f} MeV; AUC pairs vs triplets {auc(E[2], E[3]):.3f}.")
    return L


def plot(data):
    fig = plt.figure(figsize=(3.4, 3.3))
    gs = fig.add_gridspec(2, 1, left=0.15, right=0.975, top=0.94, bottom=0.135, hspace=0.38)
    bins = np.exp(np.arange(-4.0, 4.0 + 1e-9, 0.125))
    panels = [('sw', 'SW$_1$ (shape only)'), ('suw1', 'SUW$_1$ (shape and energy)')]
    axs = []
    for j, (arm, title) in enumerate(panels):
        sets = data[arm]
        sc = ARMS[arm][1]
        rf, ri = ratio23(sets, sc, 'fit'), ratio23(sets, sc, 'init')
        ax = fig.add_subplot(gs[j], sharex=axs[0] if axs else None)
        axs.append(ax)
        for k in (2, 3):
            x = np.exp(rf[k])
            ax.hist(x, bins=bins, histtype='stepfilled', color=ORDER_COLORS[k], alpha=0.22, lw=0)
            ax.hist(x, bins=bins, histtype='step', color=ORDER_COLORS[k], lw=1.1)
            ax.hist(np.exp(ri[k]), bins=bins, histtype='step', color=ORDER_COLORS[k], lw=0.8, ls=(0, (2.5, 1.5)))
        ax.axvline(1.0, color=INK2, lw=0.6, ls=':')
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.15)
        ax.set_title('(' + 'ab'[j] + ') ' + title, loc='left', fontsize=7, color=INK, pad=2)
        if j == 0:
            ax.plot([], [], color=INK2, lw=1.1, label='fit')
            ax.plot([], [], color=INK2, lw=0.8, ls=(0, (2.5, 1.5)), label='start, before fitting')
            ax.legend(fontsize=6.2, frameon=False, loc='upper right', handlelength=2.0, labelspacing=0.3)
        else:                     # direct labels beside the well-separated fitted distributions of (b)
            ax.text(0.022, ymax * 0.55, ORDER_LABELS[2], ha='left', va='center', fontsize=7, color=ORDER_COLORS[2])
            ax.text(12, ymax * 0.75, ORDER_LABELS[3], ha='left', va='center', fontsize=7, color=ORDER_COLORS[3])
        ax.set_ylabel('events')
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    axs[0].set_xscale('log')
    axs[0].set_xlim(bins[0], bins[-1])
    for ax in axs:
        ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10'])
    axs[0].tick_params(labelbottom=False)
    axs[1].set_xlabel(r'loss ratio $L_2/L_3$ (two tracks / three tracks)')
    fig.align_ylabels()
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


def main():
    data = {arm: load_root(root) for arm, (root, _) in ARMS.items()}
    L = report(data)
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    plot(data)


if __name__ == '__main__':
    main()
