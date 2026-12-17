"""
model_order_paper.py: paper figure `fig:model_order` (counting protons from the loss).

What it shows: the loss ratio L1/L2 (best 1-track fit over best 2-track fit; > 1 means two tracks explain
the image better) for held-out events with 1, 2 and 3 true protons (256 / 256 / 128). Each loss is re-scored
with B = 64 fresh pure-noise LDM samples at the fit's best momenta and the best of the 64 is kept (rescore.npz
fit_<score>). With hypotheses 1 and 2 only, the test is 1 vs >= 2 protons (a triplet is correct when 2 is
chosen). Two arms, each fitted and scored with the same loss:
  suw1  SUW1 lambda = 3, which sees shape and energy;
  sw    SW1, mass-normalized: neither the fit nor the score sees the total energy (shape only).
(Until 2026-12-16 the SW1 panel scored the SUW1 fits, so energy entered through the fitted momenta;
docs/FINDINGS.md section 5, 2026-12-17.)
(a) histograms of L1/L2 for the suw1 arm, PRIMARY_SEED, with the threshold;
(b) the same for the sw arm;
(c) fraction of pairs called >= 2 by 3D opening angle, averaged over the seeds, for both arms and for SW1 on
    the hull guess alone. Out of sample by two-fold calibration (each half's threshold from the other half).
    The seeds share the events, so the Wilson intervals use the number of events, not events x seeds.
Thresholds: grid search for the best balanced accuracy over 1, 2 and 3 protons, with the functions of
studies/study_scripts/model_order_report.py.
Why SW1 (Zev, 2026-12-14): a total-energy cut separates these sets perfectly (contained protons, KE <= 100 MeV,
so 1-proton deposits <= 100 MeV and pairs >= 119 MeV; computed in the .txt). Larger images would allow
energy-matched singles and pairs; the shape-only score stands in for that case.
The .txt also gives the AUCs (bootstrap over events), the other scores, and the same rule applied to the
unfitted convex-hull initial guess (rescore.npz init_* keys).

Inputs: studies/results/model_order_pt_seed{0,1}/ (suw1 arm) and model_order_sw_pt_seed{0,1}/ (sw arm),
p{1,2,3}-h{1,2}/rescore.npz; per-track renoising (jobs 2925249, 2925252). All 24 files must exist.
Login node (small npz files, seconds). Run from the repo root:
    python paper_plots/multi_proton/model_order_paper.py
Outputs:
    paper/images/plot_model_order_paper.pdf
    paper_plots/multi_proton/plot_model_order_paper.png
    paper_plots/multi_proton/plot_model_order_paper.txt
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
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_model_order_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_model_order_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_model_order_paper.txt')

ARMS = {'suw1': ('model_order_pt_seed{}', 'suw1_l3_best'),     # arm: (results root, score of its own loss)
        'sw': ('model_order_sw_pt_seed{}', 'sw_best')}
SCORES = ('suw1_l3_best', 'suw1_l3_mean', 'suw1_l10_best', 'suw1_l10_mean', 'sw_best', 'sw_mean')
SEEDS = (0, 1)
PRIMARY_SEED = 0                # panels (a), (b)
N_BOOT = 4000
SETS = (1, 2, 3)
HYPS = (1, 2)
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


def load_root(root):
    """{k: {n: npz dict}}; every set must have both hypotheses, on the same events."""
    files = {(k, n): os.path.join(root, f'p{k}-h{n}', 'rescore.npz') for k in SETS for n in HYPS}
    missing = [os.path.relpath(f, ROOT) for f in files.values() if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"missing: {missing}")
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


def counts(e):
    """Two-fold calls: {group: (called correctly, n)} for singles, pairs (all and by angle) and triplets."""
    ok = np.where(e['true'] == 1, e['chosen2'] == 1, e['chosen2'] == 2)
    groups = {'singles': e['true'] == 1, 'pairs': e['true'] == 2, 'triplets': e['true'] == 3}
    for a, b in PAIR_BINS + [(0, 10), (10, 90)]:
        groups[f'{a}-{b}°'] = (e['true'] == 2) & (e['ang'] >= a) & (e['ang'] < b)
    return {g: (int(ok[sel].sum()), int(sel.sum())) for g, sel in groups.items()}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def auc(neg, pos):
    """P(pos > neg) + P(tie) / 2."""
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')
    return float(below.mean() / (2 * len(neg)))


def auc_line(data, arm, key, max_angle=None):
    """AUC of r, one proton vs two, per seed and seed-averaged; bootstrap over events (the seeds share them)."""
    rs = []
    for s in SEEDS:
        e = evaluate(data[arm, s][0], key)
        two = e['true'] == 2
        if max_angle:
            two = two & (e['ang'] < max_angle)
        rs.append((e['r'][e['true'] == 1], e['r'][two]))
    rng = np.random.default_rng(0)
    n1, n2 = len(rs[0][0]), len(rs[0][1])
    boot = np.empty((N_BOOT, len(SEEDS)))
    for b in range(N_BOOT):
        i, j = rng.integers(0, n1, n1), rng.integers(0, n2, n2)
        boot[b] = [auc(one[i], two[j]) for one, two in rs]
    val = [auc(one, two) for one, two in rs]
    ci = np.quantile(np.column_stack([boot, boot.mean(1)]), [0.025, 0.975], axis=0)
    names = [f'seed {s}' for s in SEEDS] + ['mean']
    cells = [f"{nm} {v:.3f} [{lo:.3f}, {hi:.3f}]" for nm, v, lo, hi in zip(names, val + [np.mean(val)], *ci)]
    sel = f" below {max_angle}°" if max_angle else ''
    return f"  {arm} arm, {key}, {n1} singles vs {n2} pairs{sel}: " + "; ".join(cells)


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


def report(data):
    plotted = ', '.join(f'{a}: {sc}' for a, (_, sc) in ARMS.items())
    L = [f"model_order_paper.py  {time.strftime('%Y-%m-%d %H:%M')}  (figure fig:model_order)",
         "Statistic r = log(L1/L2), L_n = rescored loss of the n-track fit (rescore.npz fit_<score>; B fresh "
         "pure-noise LDM samples at the fit's best momenta). Rule: choose 1 track if r < threshold, else 2. "
         "Threshold: grid search (99 quantiles of r on the calibration events) for the best balanced accuracy "
         "= mean over true orders 1, 2, 3 of the fraction correct (3 is correct when 2 is chosen).",
         f"Plotted: each arm scored with its own loss ({plotted}); (a), (b) seed {PRIMARY_SEED}; (c) mean over "
         f"seeds {SEEDS}.", ""]
    for (arm, s), (sets, files) in data.items():
        L.append(f"{arm} arm, seed {s} (B = {int(sets[1][1]['B'])}, rescore seed {int(sets[1][1]['seed'])}): "
                 + ", ".join(f"p{k} {len(sets[k][1]['angles'])} events" for k in SETS))
        for (k, n), f in sorted(files.items()):
            real = os.path.realpath(f)
            L.append(f"  p{k}-h{n}: {os.path.relpath(f, ROOT)}"
                     + (f"  (-> {os.path.relpath(real, ROOT)})" if real != os.path.abspath(f) else ''))

    L += ["", f"AUC of L1/L2, one proton vs two (95% bootstrap over events, {N_BOOT} resamples):"]
    for arm, (_, sc) in ARMS.items():
        L += [auc_line(data, arm, 'fit_' + sc), auc_line(data, arm, 'fit_' + sc, max_angle=10),
              auc_line(data, arm, 'init_' + sc)]
    L.append("")

    for (arm, s), (sets, _) in data.items():
        L.append(f"== {arm} arm, seed {s}: threshold from the even events, tested on the odd ==")
        for sc in SCORES:
            e = evaluate(sets, f'fit_{sc}')
            own = sc == ARMS[arm][1]
            L.append(f" fit, score {sc}" + ("   <- the arm's own loss" if own else ''))
            if own:
                describe(e, L)
            else:
                L.append(f"  threshold {e['thr']:.3f}; test balanced accuracy {e['acc_test']:.3f}; "
                         f"confusion {[e['conf'][k] for k in SETS]}")
        L.append(" initial guess only (hull, unfitted; rescore.npz init_<score>):")
        for sc in SCORES:
            e = evaluate(sets, f'init_{sc}')
            L.append(f"  {sc}: threshold {e['thr']:.3f}; calibration {e['acc_cal']:.3f}, test balanced accuracy "
                     f"{e['acc_test']:.3f}; confusion {[e['conf'][k] for k in SETS]}")
        L.append("")

    energy_baseline(L)
    L += ["", "Two-fold counts and panel (c) (each half's threshold calibrated on the other half, so every event is "
          "out of sample): called correctly / n per seed, then the seed mean with the 95% Wilson interval for n "
          "events:"]
    for arm, key in [(a, 'fit_' + sc) for a, (_, sc) in ARMS.items()] + [('sw', 'init_sw_best')]:
        per = [counts(twofold(data[arm, s][0], key)) for s in SEEDS]
        L.append(f" {arm} arm, {key}:")
        for g, (_, n) in per[0].items():
            m = np.mean([c[g][0] for c in per])
            lo, hi = wilson(m, n)
            L.append(f"  {g:9s} " + "  ".join(f"{c[g][0]}/{n}" for c in per)
                     + f"   mean {m / n:.3f} [{lo:.2f}, {hi:.2f}]")
    L.append("")

    for arm, (_, sc) in ARMS.items():
        e = evaluate(data[arm, PRIMARY_SEED][0], 'fit_' + sc)
        L.append(f"Histogram values, {arm} arm, seed {PRIMARY_SEED}, {sc}, r = log(L1/L2), threshold {e['thr']:.3f}:")
        for k in SETS:
            r = e['r'][e['true'] == k]
            L.append(f"  {k} true: n={len(r)}  min {r.min():.3f}  5% {np.quantile(r, 0.05):.3f}  median "
                     f"{np.median(r):.3f}  95% {np.quantile(r, 0.95):.3f}  max {r.max():.3f}")
        L.append("  per event (true order, event index, opening angle, r):")
        for k in SETS:
            for j, i in enumerate(np.where(e['true'] == k)[0]):
                L.append(f"    {k} {j:3d} {e['ang'][i]:7.2f} {e['r'][i]:+.4f}")
    return L


def plot(data):
    fig = plt.figure(figsize=(3.4, 4.85))
    gs_h = fig.add_gridspec(2, 1, left=0.15, right=0.975, top=0.96, bottom=0.50, hspace=0.32)
    gs_c = fig.add_gridspec(1, 1, left=0.15, right=0.975, top=0.39, bottom=0.185)
    gs = [gs_h[0], gs_h[1], gs_c[0]]
    lo, hi = -4.75, 4.0
    bins = np.exp(np.arange(lo, hi + 1e-9, 0.125))
    panels = [('suw1', 'SUW$_1$ (shape and energy)'), ('sw', 'SW$_1$ (shape only)')]
    axh = []
    for j, (arm, title) in enumerate(panels):
        e = evaluate(data[arm, PRIMARY_SEED][0], 'fit_' + ARMS[arm][1])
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
            ax.text(np.exp(e['thr']) * 1.1, ymax * 1.1, 'threshold', ha='left', va='top', fontsize=6.5,
                    color=INK)
        if j == 0:
            for k in SETS:      # direct labels at each distribution's peak
                x = ratio[e['true'] == k]
                h, _ = np.histogram(x, bins=bins)
                i = int(np.argmax(h))
                xk = np.sqrt(bins[i] * bins[i + 1])
                ax.annotate(ORDER_LABELS[k], (xk, h[i]), xytext=({1: 0, 2: 0, 3: -8}[k], 2),
                            textcoords='offset points', ha={1: 'center', 2: 'center', 3: 'left'}[k],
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

    # (c) fraction of pairs counted as two or more, by opening angle; two-fold calls, mean over the seeds
    ax = fig.add_subplot(gs[2])
    xb = np.arange(len(PAIR_BINS))
    series = [('suw1', 'fit_suw1_l3_best', 'SUW$_1$, fit', ORANGE, 'o', '-'),
              ('sw', 'fit_sw_best', 'SW$_1$, fit', INK, 's', '-'),
              ('sw', 'init_sw_best', 'SW$_1$, initial guess only', GRAY, 'v', '--')]
    for i, (arm, key, lab, col, mk, ls) in enumerate(series):
        per = [counts(twofold(data[arm, s][0], key)) for s in SEEDS]
        frac, err = [], []
        for a, b in PAIR_BINS:
            n = per[0][f'{a}-{b}°'][1]
            m = np.mean([c[f'{a}-{b}°'][0] for c in per])
            l, h = wilson(m, n)
            frac.append(m / n); err.append((max(m / n - l, 0), max(h - m / n, 0)))
        single = np.mean([c['singles'][0] / c['singles'][1] for c in per])
        off = (i - 1) * 0.1
        ax.errorbar(xb + off, frac, yerr=np.transpose(err), color=col, marker=mk, ms=3.6, lw=1.3, ls=ls,
                    capsize=1.5, elinewidth=0.8, mec='white', mew=0.5,
                    label=f'{lab} (singles {100 * single:.0f}%)')
    ax.set_xticks(xb); ax.set_xticklabels([f'{a}–{b}' for a, b in PAIR_BINS])
    ax.set_xlim(-0.4, len(PAIR_BINS) - 0.6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('true 3D opening angle of the pair (deg)')
    ax.set_ylabel('fraction')
    ax.legend(fontsize=6.2, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.40), handlelength=1.8,
              labelspacing=0.3)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title('(c) pairs counted correctly', loc='left', fontsize=7, color=INK, pad=2)
    fig.align_ylabels()

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


def main():
    data = {(arm, s): load_root(os.path.join(RES, root.format(s))) for arm, (root, _) in ARMS.items()
            for s in SEEDS}
    L = report(data)
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(l for l in L if not l.startswith('    ')))
    plot(data)


if __name__ == '__main__':
    main()
