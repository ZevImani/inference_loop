"""
model_order_paper.py: paper figure `fig:model_order` (counting protons from the loss).

What it shows: the loss ratio L1/L2 (best 1-track fit over best 2-track fit; > 1 means two tracks explain
the image better) for held-out events with 1, 2 and 3 true protons (256 / 256 / 128). Each loss is re-scored
with B = 64 fresh pure-noise LDM samples at the fit's best momenta and the best of the 64 is kept (rescore.npz
fit_<score>; the fits themselves all used SUW1 lambda = 3). The threshold is calibrated on the even-indexed
events (grid search for the best balanced accuracy, as studies/study_scripts/model_order_report.py, whose
functions this script imports) and the confusion matrix is reported on the odd-indexed events. With
hypotheses 1 and 2 only, the test is 1 vs >= 2 protons (a triplet is correct when 2 is chosen).
(a) histograms of L1/L2 scored with SUW1 (shape and energy), with the threshold;
(b) the same scored with SW1 (mass-normalized, shape only);
(c) fraction of pairs called >= 2 by 3D opening angle, out of sample by two-fold calibration (each half's
    threshold from the other half), for SUW1 and SW1 after the fit and for SW1 on the hull guess alone.
Why SW1 (Zev, 2026-12-14): a total-energy cut separates these sets perfectly (contained protons, KE <= 100 MeV,
so 1-proton deposits <= 100 MeV and pairs >= 119 MeV; computed in the .txt). Larger images would allow
energy-matched singles and pairs; the shape-only score stands in for that case.
The .txt also gives the other scores, and the same rule applied to the unfitted convex-hull initial guess
(rescore.npz init_* keys).

Inputs: studies/results/model_order/p{1,2,3}-h{1,2}/rescore.npz (seed 0; p2-h2 is a link to
pp256/pp-suw1_l3-s10_e04-seed0) and, for each further seed N, studies/results/model_order_seed<N>/ —
a seed is used only when all six rescore.npz files exist, and is then added to the .txt automatically.
The figure shows seed 0 (PRIMARY_SEED).
Login node (reads six to twelve small npz files, seconds). Run from the repo root:
    python paper_plots/multi_proton/model_order_paper.py
Outputs:
    paper/images/plot_model_order_paper.pdf
    paper_plots/multi_proton/plot_model_order_paper.png
    paper_plots/multi_proton/plot_model_order_paper.txt
"""
import glob
import itertools
import os
import re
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
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_model_order_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_model_order_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_model_order_paper.txt')

SCORE = 'suw1_l3_best'          # the score FINDINGS quotes (balanced accuracy 0.995)
OTHER_SCORES = ('suw1_l3_mean', 'suw1_l10_best', 'suw1_l10_mean', 'sw_best', 'sw_mean')
PRIMARY_SEED = 0
SETS = (1, 2, 3)
HYPS = (1, 2)
ANGLE_BINS = [(0, 5), (5, 10), (10, 30), (30, 90)]
PAIR_BINS = [(0, 2), (2, 5), (5, 10), (10, 30), (30, 90)]   # panel (c), as fig:multi

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
GRAY = '#9a9a94'
ORDER_COLORS = {1: BLUE, 2: ORANGE, 3: PURPLE}
ORDER_LABELS = {1: '1 proton', 2: '2 protons', 3: '3 protons'}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def seed_roots():
    roots = {0: os.path.join(RES, 'model_order')}
    for d in sorted(glob.glob(os.path.join(RES, 'model_order_seed*'))):
        m = re.match(r'model_order_seed(\d+)$', os.path.basename(d))
        if m:
            roots[int(m.group(1))] = d
    return roots


def load_seed(root):
    """{k: {n: npz dict}} if all six rescore.npz exist, else (None, list of missing)."""
    files = {(k, n): os.path.join(root, f'p{k}-h{n}', 'rescore.npz') for k in SETS for n in HYPS}
    missing = [os.path.relpath(f, ROOT) for f in files.values() if not os.path.exists(f)]
    if missing:
        return None, missing
    sets = {k: {n: dict(np.load(files[k, n], allow_pickle=True)) for n in HYPS} for k in SETS}
    for k in SETS:
        if not np.allclose(sets[k][1]['angles'], sets[k][2]['angles'], equal_nan=True):
            raise RuntimeError(f"{root} p{k}: h1 and h2 cover different events")
    return sets, files


def evaluate(sets, key):
    """Calibrate on even events, test on odd. key e.g. 'fit_suw1_l3_best' or 'init_suw1_l3_best'."""
    true, L, ang, idx = [], [], [], []
    for k in SETS:
        Lk = np.column_stack([sets[k][n][key] for n in HYPS])
        true.append(np.full(len(Lk), k)); L.append(Lk)
        ang.append(sets[k][1]['angles']); idx.append(np.arange(len(Lk)))
    true, L, ang, idx = map(np.concatenate, (true, L, ang, idx))
    L = np.maximum(L, 1e-9)
    cal, test = idx % 2 == 0, idx % 2 == 1
    r = np.log(L[:, 0] / L[:, 1])
    H = len(HYPS)
    best_thr, best_acc = None, -1
    for thr in itertools.product(np.quantile(r[cal], np.linspace(0.01, 0.99, 99))):
        thr = np.array(thr)
        acc = balanced_acc(true[cal], choose(L[cal], thr), H)
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    chosen = choose(L, best_thr)
    conf = {k: [int((chosen[test & (true == k)] == n).sum()) for n in HYPS] for k in SETS}
    return dict(true=true, r=r, ang=ang, cal=cal, test=test, thr=float(best_thr[0]), acc_cal=best_acc,
                acc_test=balanced_acc(true[test], chosen[test], H), chosen=chosen, conf=conf)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def describe(e, lines, indent='  '):
    H = len(HYPS)
    lines.append(f"{indent}threshold log(L1/L2) = {e['thr']:.3f}; balanced accuracy calibration (even) "
                 f"{e['acc_cal']:.3f}, test (odd) {e['acc_test']:.3f}")
    lines.append(f"{indent}test confusion, rows true order, columns chosen {list(HYPS)}:")
    for k in SETS:
        n = sum(e['conf'][k])
        ok = e['conf'][k][0] if k == 1 else sum(e['conf'][k][H - 1:])
        lo, hi = wilson(ok, n)
        lines.append(f"{indent}  true {k}: {e['conf'][k]}  n={n}  correct {ok}/{n} = {ok / n:.3f} "
                     f"(95% Wilson {lo:.3f}–{hi:.3f})")


def main():
    roots = seed_roots()
    seeds, skipped = {}, {}
    for s, root in sorted(roots.items()):
        sets, info = load_seed(root)
        if sets is None:
            skipped[s] = info
        else:
            seeds[s] = (sets, info)
    if PRIMARY_SEED not in seeds:
        raise SystemExit(f"seed {PRIMARY_SEED} incomplete: {skipped.get(PRIMARY_SEED)}")

    L = [f"model_order_paper.py  {time.strftime('%Y-%m-%d %H:%M')}  (figure fig:model_order)",
         "Statistic r = log(L1/L2), L_n = rescored loss of the n-track fit (rescore.npz fit_<score>; B fresh "
         "pure-noise LDM samples at the fit's best momenta). Rule: choose 1 track if r < threshold, else 2. "
         "Threshold: grid search (99 quantiles of r on the calibration events) for the best balanced accuracy "
         "on even-indexed events; reported on odd-indexed events. Balanced accuracy = mean over true orders "
         "1, 2, 3 of the fraction correct (3 is correct when 2 is chosen).",
         f"Plotted score: {SCORE} (SUW1 lambda = 3, best of B), seed {PRIMARY_SEED}.", ""]
    for s, (sets, files) in sorted(seeds.items()):
        B = int(sets[1][1]['B'])
        L.append(f"Seed {s} (complete; B = {B}, rescore seed {int(sets[1][1]['seed'])}): "
                 + ", ".join(f"p{k} {len(sets[k][1]['angles'])} events" for k in SETS))
        for (k, n), f in sorted(files.items()):
            real = os.path.realpath(f)
            L.append(f"  p{k}-h{n}: {os.path.relpath(f, ROOT)}"
                     + (f"  (-> {os.path.relpath(real, ROOT)})" if real != os.path.abspath(f) else ''))
    for s, miss in sorted(skipped.items()):
        L.append(f"Seed {s}: INCOMPLETE, not used (missing {len(miss)} of 6: {', '.join(miss)})")
    L.append("")

    evals = {}
    for s, (sets, _) in sorted(seeds.items()):
        L.append(f"== seed {s} ==")
        for sc in (SCORE,) + OTHER_SCORES:
            e = evaluate(sets, f'fit_{sc}')
            evals[s, 'fit', sc] = e
            L.append(f" fit, score {sc}" + ("   <- plotted" if sc == SCORE and s == PRIMARY_SEED else ''))
            if sc == SCORE:
                describe(e, L)
                for lo, hi in ANGLE_BINS:
                    sel = e['test'] & (e['true'] == 2) & (e['ang'] >= lo) & (e['ang'] < hi)
                    L.append(f"    pairs {lo}-{hi}°: correct {(e['chosen'][sel] == 2).mean():.2f} (n={sel.sum()})")
            else:
                L.append(f"  threshold {e['thr']:.3f}; test balanced accuracy {e['acc_test']:.3f}; "
                         f"confusion {[e['conf'][k] for k in SETS]}")
        L.append(" initial guess only (hull, unfitted; rescore.npz init_<score>):")
        for sc in (SCORE,) + OTHER_SCORES:
            e = evaluate(sets, f'init_{sc}')
            evals[s, 'init', sc] = e
            L.append(f"  {sc}: threshold {e['thr']:.3f}; calibration {e['acc_cal']:.3f}, test balanced accuracy "
                     f"{e['acc_test']:.3f}; confusion {[e['conf'][k] for k in SETS]}")
        L.append("")
    if len(seeds) > 1:
        accs = [evals[s, 'fit', SCORE]['acc_test'] for s in sorted(seeds)]
        L.append(f"Across seeds {sorted(seeds)}: test balanced accuracy ({SCORE}) {np.round(accs, 3).tolist()}, "
                 f"mean {np.mean(accs):.3f}")
        L.append("")

    e = evals[PRIMARY_SEED, 'fit', SCORE]
    L.append(f"Plotted values (seed {PRIMARY_SEED}, {SCORE}), r = log(L1/L2):")
    for k in SETS:
        r = e['r'][e['true'] == k]
        L.append(f"  {k} true: n={len(r)}  min {r.min():.3f}  5% {np.quantile(r, 0.05):.3f}  median "
                 f"{np.median(r):.3f}  95% {np.quantile(r, 0.95):.3f}  max {r.max():.3f}")
    sel1 = e['true'] == 1
    L.append(f"  margin: largest single {e['r'][sel1].max():.3f}, smallest pair "
             f"{e['r'][e['true'] == 2].min():.3f}, smallest triplet {e['r'][e['true'] == 3].min():.3f}; "
             f"threshold {e['thr']:.3f}")
    sel2 = e['true'] == 2
    rho = np.corrcoef(np.log(e['ang'][sel2]), e['r'][sel2])[0, 1]
    L.append(f"  pairs: Pearson correlation of r with log(opening angle) {rho:+.2f}; median r by angle bin: "
             + "; ".join(f"{lo}-{hi}° {np.median(e['r'][sel2 & (e['ang'] >= lo) & (e['ang'] < hi)]):.2f}"
                         for lo, hi in ANGLE_BINS))
    L.append("  per-event r values (true order, event index, opening angle, r) for every event:")
    for k in SETS:
        sel = np.where(e['true'] == k)[0]
        for j, i in enumerate(sel):
            L.append(f"    {k} {j:3d} {e['ang'][i]:7.2f} {e['r'][i]:+.4f}")
    sets0 = seeds[PRIMARY_SEED][0]
    L.append("")
    energy_baseline(L)
    L.append("")
    L.append("Panel (c): pairs called >= 2 by opening angle, two-fold (each half's threshold calibrated on the other "
             f"half), all 256 pairs; Wilson 95% intervals; the figure shows seed {PRIMARY_SEED}:")
    for s, (sets, _) in sorted(seeds.items()):
        L.append(f" seed {s}:")
        for key in ('fit_' + SCORE, 'fit_sw_best', 'init_' + SCORE, 'init_sw_best'):
            e2 = twofold(sets, key)
            cells = []
            for a, b in PAIR_BINS:
                sel = (e2['true'] == 2) & (e2['ang'] >= a) & (e2['ang'] < b)
                ok, n = int((e2['chosen2'][sel] == 2).sum()), int(sel.sum())
                l, h = wilson(ok, n)
                cells.append(f"{a}-{b}° {ok}/{n} = {ok / n:.3f} [{l:.2f}, {h:.2f}]")
            s1 = e2['chosen2'][e2['true'] == 1] == 1
            s3 = e2['chosen2'][e2['true'] == 3] == 2
            L.append(f"  {key}: " + "; ".join(cells) + f"; singles called single {s1.sum()}/{len(s1)}; "
                     f"triplets called >= 2 {s3.sum()}/{len(s3)}")
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join([l for l in L if not l.startswith('    ')]))
    plot(sets0)


def twofold(sets, key):
    """Each half's threshold is calibrated on the other half, so every event gets an out-of-sample call."""
    e = evaluate(sets, key)
    r, true, idx_even = e['r'], e['true'], e['cal']
    chosen = np.zeros(len(r), int)
    for cal in (idx_even, ~idx_even):
        best_thr, best_acc = None, -1
        for thr in np.quantile(r[cal], np.linspace(0.01, 0.99, 99)):
            acc = balanced_acc(true[cal], np.where(r[cal] < thr, 1, 2), len(HYPS))
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        chosen[~cal] = np.where(r[~cal] < best_thr, 1, 2)
    return dict(e, chosen2=chosen)


def energy_baseline(lines):
    """Total deposited energy of the summed image, same calibration/test split."""
    E, true = [], []
    for k in SETS:
        z = np.load(os.path.join(ROOT, 'datasets', 'multi_proton', f'p{k}_val.npz'))
        E.append(z['images'].reshape(len(z['images']), -1).sum(1)); true.append(np.full(len(E[-1]), k))
    idx = np.concatenate([np.arange(len(x)) for x in E])
    E, true = np.concatenate(E), np.concatenate(true)
    cal, test = idx % 2 == 0, idx % 2 == 1
    best_thr, best_acc = None, -1
    for thr in np.quantile(E[cal], np.linspace(0.01, 0.99, 99)):
        acc = balanced_acc(true[cal], np.where(E[cal] < thr, 1, 2), len(HYPS))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    acc_t = balanced_acc(true[test], np.where(E[test] < best_thr, 1, 2), len(HYPS))
    lines.append("Baseline, total deposited energy of the summed image (no fit): "
                 + "; ".join(f"{k} proton(s) {E[true == k].min():.1f}–{E[true == k].max():.1f} MeV" for k in SETS)
                 + f". Cut {best_thr:.1f} MeV (calibration {best_acc:.3f}), test balanced accuracy {acc_t:.3f}. "
                 "The classes don't overlap because the protons are contained (deposit = KE <= 100 MeV).")


def plot(sets):
    fig = plt.figure(figsize=(3.4, 4.4))
    gs_h = fig.add_gridspec(2, 1, left=0.15, right=0.975, top=0.955, bottom=0.45, hspace=0.32)
    gs_c = fig.add_gridspec(1, 1, left=0.15, right=0.975, top=0.33, bottom=0.085)
    gs = [gs_h[0], gs_h[1], gs_c[0]]
    lo, hi = -4.75, 4.0
    bins = np.exp(np.arange(lo, hi + 1e-9, 0.125))
    panels = [('fit_' + SCORE, 'SUW$_1$ (shape and energy)'), ('fit_sw_best', 'SW$_1$ (shape only)')]
    axh = []
    for j, (key, title) in enumerate(panels):
        e = evaluate(sets, key)
        ax = fig.add_subplot(gs[j], sharex=axh[0] if axh else None)
        axh.append(ax)
        ratio = np.exp(e['r'])
        for k in SETS:
            x = ratio[e['true'] == k]
            ax.hist(x, bins=bins, histtype='stepfilled', color=ORDER_COLORS[k], alpha=0.22, lw=0)
            ax.hist(x, bins=bins, histtype='step', color=ORDER_COLORS[k], lw=1.1)
        ax.axvline(np.exp(e['thr']), color=INK, ls='--', lw=0.9)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.18)
        ax.set_title('(' + 'ab'[j] + ') ' + title, loc='left', fontsize=7, color=INK, pad=2)
        if j == 1:
            ax.text(np.exp(e['thr']) * 0.9, ymax * 1.1, 'threshold', ha='right', va='top', fontsize=6.5,
                    color=INK)
        if j == 0:
            for k in SETS:      # direct labels at each distribution's peak
                x = ratio[e['true'] == k]
                h, _ = np.histogram(x, bins=bins)
                i = int(np.argmax(h))
                xk = np.sqrt(bins[i] * bins[i + 1])
                ax.annotate(ORDER_LABELS[k], (xk, h[i]), xytext=({1: 0, 2: 6, 3: 0}[k], 2),
                            textcoords='offset points', ha={1: 'center', 2: 'left', 3: 'center'}[k],
                            va='bottom', fontsize=7, color=ORDER_COLORS[k])
        ax.set_ylabel('events')
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    axh[0].set_xscale('log')
    axh[0].set_xlim(bins[0], bins[-1])
    ticks = [0.01, 0.1, 1, 10]
    for ax in axh:
        ax.set_xticks(ticks); ax.set_xticklabels(['0.01', '0.1', '1', '10'])
    axh[0].tick_params(labelbottom=False)
    axh[1].set_xlabel(r'loss ratio $L_1/L_2$ (one track / two tracks)')

    # (c) fraction of pairs counted as two or more, by opening angle; two-fold out-of-sample calls
    ax = fig.add_subplot(gs[2])
    xb = np.arange(len(PAIR_BINS))
    series = [('fit_' + SCORE, 'SUW$_1$, fit', ORANGE, 'o', '-'),
              ('fit_sw_best', 'SW$_1$, fit', INK, 's', '-'),
              ('init_sw_best', 'SW$_1$, initial guess only', GRAY, 'v', '--')]
    for i, (key, lab, col, mk, ls) in enumerate(series):
        e = twofold(sets, key)
        p2 = e['true'] == 2
        frac, lo_, hi_ = [], [], []
        for a, b in PAIR_BINS:
            sel = p2 & (e['ang'] >= a) & (e['ang'] < b)
            ok, n = int((e['chosen2'][sel] == 2).sum()), int(sel.sum())
            l, h = wilson(ok, n)
            frac.append(ok / n); lo_.append(max(ok / n - l, 0)); hi_.append(max(h - ok / n, 0))
        single = (e['chosen2'][e['true'] == 1] == 1).mean()
        off = (i - 1) * 0.1
        ax.errorbar(xb + off, frac, yerr=[lo_, hi_], color=col, marker=mk, ms=3.6, lw=1.3, ls=ls, capsize=1.5,
                    elinewidth=0.8, mec='white', mew=0.5, label=f'{lab} (singles {100 * single:.0f}%)')
    ax.set_xticks(xb); ax.set_xticklabels([f'{a}–{b}' for a, b in PAIR_BINS])
    ax.set_xlim(-0.4, len(PAIR_BINS) - 0.6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('true 3D opening angle of the pair (deg)')
    ax.set_ylabel('fraction')
    ax.legend(fontsize=6.2, frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.53), handlelength=1.8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title('(c) pairs counted correctly', loc='left', fontsize=7, color=INK, pad=2)
    fig.align_ylabels()

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
