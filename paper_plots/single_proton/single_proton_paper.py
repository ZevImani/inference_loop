"""
single_proton_paper.py: paper figure `fig:single` and table `tab:single` (single-proton fits on held-out events).

What it shows. Final-config proton fits (renoise 1.0 -> 0.4, 40 steps, `target_threshold=0.05`) on 256
held-out validation events (val 512-767) and 256 held-out kinked-track events (kinked512 256-511), two
seeds each, against the geometric initial guess (convex hull, each fit's step 0) and direct regression
(the Proto64 ResNet50, `ResNet50_edep_v4/ResNet50_epoch100.pt`, trained on the same simulation).
  (a) fitted vs true |p| on validation: initial guess (faint), single view SUW1, two projections SUW1.
  (d) fitted vs true p_z on validation, both signed: a single xy view picks the p_z sign at random, so its
      points fill both diagonals; the two-projection fit (xy + xz) lies on the diagonal.
  (b, e) cumulative distribution of |Δp| on validation (b) and kinked (e).
  (c, f) cumulative distribution of the 3D angle error on validation (c) and kinked (f).
  Estimators in (b, c, e, f): initial guess, single view SW1, single view SUW1, two projections SUW1,
  direct regression (ResNet). Single-view, initial-guess and ResNet errors are p_z-folded (|p_z| for fit
  and truth: one view can't give the sign; the ResNet and the hull output p_z >= 0). Two-projection
  errors are scored signed (a wrong p_z sign counts).
Seeds: the figure pools both seeds (each event twice), so each CDF is the average of the two seeds' CDFs
and each scatter shows both seeds' fits. The table averages each statistic over the seeds (mean of the
per-seed medians, mean of the per-seed means); the SEM is that of the per-event seed-averaged values.

Inputs (all cached; no model is loaded):
  studies/results/{heldout_val256,heldout_kinked256}/{single,dual}-{suw1_l3,sw}-s10_e04-seed{0,1}/summary/summary.npz
      (jobs 1104297 singles, 892386 duals; submit_dual_vs_single.sh)
  studies/study_plots/baselines/baselines.npz  (truth, ResNet `reco`, hull = initial guess; job 2145433)
The script asserts that every run's truth equals baselines.npz's and that the single-view SUW1 fits equal
its fit0/fit1. The two-projection runs start from the same initial guess (checked 2026-12-14 from
dual-suw1_l3 seed 0's events.tar.gz: identical to hull0).

Run (login node is fine: reads 14 small npz files, a few seconds), from the repo root:
    python paper_plots/single_proton/single_proton_paper.py
Outputs:
    paper/images/plot_single_proton_paper.pdf                  (double column, 7.0 in)
    paper_plots/single_proton/plot_single_proton_paper.png
    paper_plots/single_proton/plot_single_proton_paper.txt     (table body for tab:single, every plotted number)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_single_proton_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_single_proton_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_single_proton_paper.txt')

BASELINES = 'studies/study_plots/baselines/baselines.npz'
DATASETS = [('val', 'heldout_val256', 'validation'), ('kinked', 'heldout_kinked256', 'scattered')]  # label: Zev 2026-12-18
RUNS = {'sw': 'single-sw-s10_e04-seed{}', 'suw1': 'single-suw1_l3-s10_e04-seed{}',
        'dual': 'dual-suw1_l3-s10_e04-seed{}'}
SEEDS = (0, 1)
PZ_MIN = 20.0                       # MeV/c, for the p_z-sign accuracy
M_P, KE_MIN = 938.272, 40.0         # proton mass; ke_min in configs/inference/default.yaml (MeV)
P_KE_MIN = float(np.sqrt(KE_MIN ** 2 + 2 * KE_MIN * M_P))   # 276.9 MeV/c, the fit's lower |p| bound
P_KE_MAX = float(np.sqrt(110.0 ** 2 + 2 * 110.0 * M_P))     # 467.5 MeV/c (ke_max 110 MeV)

BLUE, ORANGE = '#257de0', '#f47230'
GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GRAY = '#a3a29b'

# estimator key -> (label, color, linestyle)
EST = {
    'hull': ('initial guess', GRAY, '-'),
    'sw': (r'single view, SW$_1$', PURPLE, '-'),
    'suw1': (r'single view, SUW$_1$', BLUE, '-'),
    'dual': (r'two projections, SUW$_1$', ORANGE, '-'),
    'reco': ('direct regression (ResNet)', GREEN, (0, (4, 1.5))),
}
FITS = ('sw', 'suw1', 'dual')

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


# ── data and metrics ──────────────────────────────────────────────────────────

def fold(v):
    v = np.array(v, dtype=float)
    v[:, 2] = np.abs(v[:, 2])
    return v


def angle(a, b):
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def metrics(p, t, signed=False):
    """Per-event errors. signed=False folds p_z on both; signed=True keeps the sign (two projections)."""
    p, t = (np.asarray(p, float), np.asarray(t, float)) if signed else (fold(p), fold(t))
    pm, tm = np.linalg.norm(p, axis=1), np.linalg.norm(t, axis=1)
    dp = np.linalg.norm(p - t, axis=1)
    return dict(dp=dp, frac=dp / tm, pbias=(pm - tm) / tm, xy=angle(p[:, :2], t[:, :2]), ang3=angle(p, t))


def load():
    b = np.load(os.path.join(ROOT, BASELINES))
    data, sources = {}, [BASELINES]
    for ds, root, _ in DATASETS:
        t = b[f'{ds}_truth'].astype(float)
        d = {'truth': t, 'hull': b[f'{ds}_hull0'].astype(float), 'reco': b[f'{ds}_reco'].astype(float)}
        assert np.allclose(b[f'{ds}_hull0'], b[f'{ds}_hull1'])
        for key, tag in RUNS.items():
            d[key] = []
            for s in SEEDS:
                rel = f'studies/results/{root}/{tag.format(s)}/summary/summary.npz'
                z = np.load(os.path.join(ROOT, rel))
                assert np.allclose(z['truth_momentum'], t), rel
                if key == 'suw1':
                    assert np.allclose(z['final_momentum'], b[f'{ds}_fit{s}']), rel
                d[key].append(z['final_momentum'].astype(float))
                sources.append(rel)
        data[ds] = d
    return data, sources


def all_metrics(d):
    """m[est] = list of per-seed metric dicts (one entry for hull/reco); dual also gets 'dual_fold'."""
    t = d['truth']
    m = {'hull': [metrics(d['hull'], t)], 'reco': [metrics(d['reco'], t)]}
    for k in FITS:
        m[k] = [metrics(p, t, signed=(k == 'dual')) for p in d[k]]
    m['dual_fold'] = [metrics(p, t) for p in d['dual']]
    return m


def stat(ms, key, fn):
    return float(np.mean([fn(x[key]) for x in ms]))


def sem(ms, key):
    v = np.mean([x[key] for x in ms], axis=0)      # per-event seed average
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def sign_acc(fits, t):
    k = np.abs(t[:, 2]) > PZ_MIN
    accs = [float((np.sign(p[k, 2]) == np.sign(t[k, 2])).mean()) for p in fits]
    return float(np.mean(accs)), accs, int(k.sum())


# ── report ────────────────────────────────────────────────────────────────────

def _deg(v):
    return f"${v:.1f}^\\circ$" if v >= 1 else f"${v:.2f}^\\circ$"


def at_bound(p):
    pm = np.linalg.norm(p, axis=1)
    return float(((pm < P_KE_MIN + 0.5) | (pm > P_KE_MAX - 0.5)).mean())


def table_body(data, M):
    cols = ('hull', 'sw', 'suw1', 'dual', 'reco')
    rows = [r" & \multicolumn{5}{c}{Validation} & \multicolumn{5}{c}{Scattered} \\",
            " & " + ' & '.join([r"Guess & SW$_1$ & SUW$_1$ & Two proj. & ResNet"] * 2) + r" \\",
            r"\hline"]

    def row(label, cells):
        rows.append(f"{label} & " + ' & '.join(cells) + r' \\')

    def cells(fn):
        return [fn(ds, c) for ds, _, _ in DATASETS for c in cols]

    def mean_sem(ds, c):
        m, e = stat(M[ds][c], 'dp', np.mean), sem(M[ds][c], 'dp')
        return f"${m:.0f}\\pm{e:.0f}$" if m >= 100 else f"${m:.1f}\\pm{e:.1f}$"

    def bound(ds, c):
        if c == 'reco':
            return '--'
        ps = [data[ds]['hull']] if c == 'hull' else data[ds][c]
        return f"{100 * np.mean([at_bound(p) for p in ps]):.1f}\\%"

    row(r'Median $|\Delta\mathbf{p}|/|\mathbf{p}|$', cells(lambda ds, c: f"{stat(M[ds][c], 'frac', np.median):.3f}"))
    row(r'Mean $|\Delta\mathbf{p}|$ (MeV/$c$)', cells(mean_sem))
    row(r'Median $|\mathbf{p}|$ bias', cells(lambda ds, c: f"${100 * stat(M[ds][c], 'pbias', np.median):+.1f}\\%$"))
    row(r'Median $xy$ angle', cells(lambda ds, c: _deg(stat(M[ds][c], 'xy', np.median))))
    row(r'Median 3D angle, $p_z$ folded',
        cells(lambda ds, c: _deg(stat(M[ds]['dual_fold' if c == 'dual' else c], 'ang3', np.median))))
    row(r'Median 3D angle, $p_z$ signed',
        cells(lambda ds, c: _deg(stat(M[ds]['dual'], 'ang3', np.median)) if c == 'dual' else '--'))
    row(rf'$p_z$ sign right ($|p_z|>{PZ_MIN:.0f}$ MeV/$c$)',
        cells(lambda ds, c: f"{100 * sign_acc(data[ds]['dual'], data[ds]['truth'])[0]:.1f}\\%"
              if c == 'dual' else '--'))
    row(r'At a KE bound', cells(bound))
    head = ("% \\begin{tabular}{l" + 'c' * 10 + "}  (table*; 11 columns)\n"
            "% columns: validation {initial guess, SW1, SUW1, two projections (SUW1), ResNet} | kinked {same}\n"
            "% single-view, initial-guess and ResNet columns p_z-folded; the two-projection column is scored signed\n"
            "%   (|Δp|, |Δp|/|p| with the p_z sign) except the 'p_z folded' 3D row; |p| bias and xy angle don't\n"
            "%   depend on the sign. Fits: mean over seeds 0, 1 of each per-seed statistic; SEM of the per-event\n"
            "%   seed average. 'At a KE bound': |p| within 0.5 MeV/c of 276.9 (T = 40 MeV) or 467.5 (T = 110 MeV).")
    return head + '\n' + '\n'.join(rows)


def write_txt(data, M, sources):
    L = ["single_proton_paper.py: fig:single and tab:single (single-proton fits, held-out events).",
         "Sources:"] + [f"  {s}" for s in sources] + [
        "Events: validation = heldout_val256 (val 512-767), kinked = heldout_kinked256 (kinked512 256-511), "
        "256 each, same events in every run (asserted).",
        "Scoring: single view, initial guess and ResNet p_z-folded (|p_z| for estimate and truth); two projections "
        "signed unless marked 'folded'. |p| bias = (|p_fit| - |p_true|)/|p_true|. xy angle = angle between "
        "(px, py) vectors. 3D angle between momentum vectors.",
        "Seeds: table = mean over seeds 0, 1 of each per-seed statistic; SEM from the per-event seed-averaged "
        "values. Figure = both seeds pooled (512 entries per fit curve; = average of the two per-seed CDFs).", ""]

    L += ["=" * 100, "TABLE BODY for tab:single (LaTeX, inside ruledtabular/tabular; header rows included)", "=" * 100,
          table_body(data, M), "=" * 100, ""]

    names = {'hull': 'initial guess', 'sw': 'single SW1', 'suw1': 'single SUW1', 'dual': 'two proj. SUW1 (signed)',
             'dual_fold': 'two proj. SUW1 (folded)', 'reco': 'ResNet'}
    keys = [('frac', '|Δp|/|p|', 1), ('dp', '|Δp| MeV/c', 1), ('pbias', '|p| bias %', 100),
            ('xy', 'xy angle °', 1), ('ang3', '3D angle °', 1)]
    for ds, root, lab in DATASETS:
        t = data[ds]['truth']
        L.append(f"== {lab} ({root}, 256 events): median true |p| {np.median(np.linalg.norm(t, axis=1)):.0f} "
                 f"MeV/c, median |p_z| {np.median(np.abs(t[:, 2])):.0f}, |p_z| > {PZ_MIN:.0f}: "
                 f"{int((np.abs(t[:, 2]) > PZ_MIN).sum())} events ==")
        L.append("Per estimator and seed: median (mean ± SEM)")
        for e in ('hull', 'sw', 'suw1', 'dual', 'dual_fold', 'reco'):
            for i, x in enumerate(M[ds][e]):
                tag = f"{names[e]}" + (f" s{i}" if e not in ('hull', 'reco') else '')
                parts = [f"{kl} {sc * np.median(x[k]):.4g} ({sc * x[k].mean():.4g} ± "
                         f"{sc * x[k].std(ddof=1) / np.sqrt(len(x[k])):.2g})" for k, kl, sc in keys]
                L.append(f"  {tag:28s} " + '  '.join(parts))
        acc, accs, n = sign_acc(data[ds]['dual'], t)
        L.append(f"  p_z sign, |p_z| > {PZ_MIN:.0f} (n = {n}): two proj. s0 {100 * accs[0]:.1f}%, s1 "
                 f"{100 * accs[1]:.1f}%, avg {100 * acc:.1f}%;  single SUW1 (chance reference) "
                 + ', '.join(f"s{i} {100 * a:.1f}%" for i, a in enumerate(sign_acc(data[ds]['suw1'], t)[1])))
        # headline ratios
        hd, fd = stat(M[ds]['hull'], 'dp', np.mean), stat(M[ds]['suw1'], 'dp', np.mean)
        hm, fm = stat(M[ds]['hull'], 'dp', np.median), stat(M[ds]['suw1'], 'dp', np.median)
        dd = stat(M[ds]['dual'], 'dp', np.mean)
        rd = stat(M[ds]['reco'], 'dp', np.mean)
        L.append(f"  ratios (seed-avg): hull/single-SUW1 |Δp| mean {hd / fd:.2f}, median {hm / fm:.2f}; "
                 f"single/two-proj mean |Δp| {fd / dd:.2f}; single-SUW1/ResNet mean |Δp| {fd / rd:.2f}")
        for a, bb in (('dual', 'reco'), ('suw1', 'hull'), ('dual', 'suw1')):
            parts = []
            for k, kl in (('dp', '|Δp| MeV/c'), ('ang3', '3D °')):
                dlt = np.mean([x[k] for x in M[ds][a]], axis=0) - np.mean([x[k] for x in M[ds][bb]], axis=0)
                parts.append(f"{kl} {dlt.mean():+.2f} ± {dlt.std(ddof=1) / np.sqrt(len(dlt)):.2f} "
                             f"(A better on {100 * (dlt < 0).mean():.0f}% of events)")
            L.append(f"  paired A − B, seed-avg per event, A = {names[a]}, B = {names[bb]}: " + ';  '.join(parts))
        on = lambda v: int((np.linalg.norm(v, axis=1) < P_KE_MIN + 0.5).sum())  # noqa: E731
        L.append(f"  on the |p| = {P_KE_MIN:.1f} MeV/c (T = {KE_MIN:.0f} MeV) lower bound: initial guess "
                 f"{on(data[ds]['hull'])}; " + '; '.join(f"{names[k]} " + '/'.join(str(on(p)) for p in data[ds][k])
                                                         for k in FITS) + " (seed 0/1)")
        L.append("")

    # every plotted number: per event
    L += ["Per-event values plotted (event index = order in the results root).",
          "Scatter (a, d) uses validation only: |p| and p_z of the truth, the initial guess, single SUW1 s0/s1, "
          "two proj. s0/s1. CDFs (b, c, e, f) use |Δp| (MeV/c) and 3D angle (°) of every estimator, scored as above.",
          ""]
    for ds, root, lab in DATASETS:
        d, m = data[ds], M[ds]
        if ds == 'val':
            L.append(f"-- {lab}: scatter values (MeV/c) --")
            L.append("ev  |p|true  |p|hull |p|suw1s0 |p|suw1s1 |p|dual0 |p|dual1   pz_true pz_suw1s0 pz_suw1s1 "
                     "pz_dual0 pz_dual1")
            pm = lambda v: np.linalg.norm(v, axis=1)  # noqa: E731
            for i in range(len(d['truth'])):
                L.append(f"{i:3d} {pm(d['truth'])[i]:7.1f} {pm(d['hull'])[i]:7.1f} " +
                         ' '.join(f"{pm(p)[i]:8.1f}" for p in d['suw1'] + d['dual']) +
                         f"  {d['truth'][i, 2]:8.1f} " + ' '.join(f"{p[i, 2]:9.1f}" for p in d['suw1'] + d['dual']))
            L.append("")
        L.append(f"-- {lab}: CDF values, |Δp| (MeV/c) | 3D angle (°) --")
        cols = [('hull', 0), ('sw', 0), ('sw', 1), ('suw1', 0), ('suw1', 1), ('dual', 0), ('dual', 1), ('reco', 0)]
        L.append("ev  " + ' '.join(f"{(k + str(s)) if k in FITS else k:>7s}" for k, s in cols) + " | "
                 + ' '.join(f"{(k + str(s)) if k in FITS else k:>7s}" for k, s in cols))
        for i in range(len(d['truth'])):
            L.append(f"{i:3d} " + ' '.join(f"{m[k][s]['dp'][i]:7.1f}" for k, s in cols) + " | "
                     + ' '.join(f"{m[k][s]['ang3'][i]:7.2f}" for k, s in cols))
        L.append("")
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


# ── figure ────────────────────────────────────────────────────────────────────

def _style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def _letter(ax, s, x):
    ax.text(x, 1.045, s, transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK,
            fontweight='bold')


def _cdf(ax, v, **kw):
    x = np.sort(v)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(np.r_[x[0], x], np.r_[0, y], where='post', **kw)


def plot(data, M):
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.975, bottom=0.095, top=0.875, wspace=0.34, hspace=0.42)
    d = data['val']
    t = d['truth']
    pm = lambda v: np.linalg.norm(v, axis=1)  # noqa: E731
    ms, alpha = 4, 0.45

    # (a) |p|
    ax = fig.add_subplot(gs[0, 0])
    _style(ax)
    lo, hi = 260, 480
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(pm(t), pm(d['hull']), s=ms, color=GRAY, alpha=0.35, lw=0, zorder=2, rasterized=True)
    for k in ('suw1', 'dual'):
        col = EST[k][1]
        for p in d[k]:
            ax.scatter(pm(t), pm(p), s=ms, color=col, alpha=alpha, lw=0, zorder=3 if k == 'suw1' else 4,
                       rasterized=True)
    ax.text(hi - 4, P_KE_MIN - 4, r'KE = 40 MeV bound', ha='right', va='top', fontsize=6.5, color=INK2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xticks([300, 350, 400, 450]); ax.set_yticks([300, 350, 400, 450])
    ax.set_xlabel(r'true $|\mathbf{p}|$ (MeV/$c$)')
    ax.set_ylabel(r'estimated $|\mathbf{p}|$ (MeV/$c$)')
    _letter(ax, '(a)', -0.33)

    # (d) p_z, signed
    ax = fig.add_subplot(gs[1, 0])
    _style(ax)
    lim = 480
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for k in ('suw1', 'dual'):
        for p in d[k]:
            ax.scatter(t[:, 2], p[:, 2], s=ms, color=EST[k][1], alpha=alpha, lw=0, zorder=3 if k == 'suw1' else 4,
                       rasterized=True)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
    ax.set_xticks([-400, -200, 0, 200, 400]); ax.set_yticks([-400, -200, 0, 200, 400])
    ax.set_xlabel(r'true $p_z$ (MeV/$c$)')
    ax.set_ylabel(r'fitted $p_z$ (MeV/$c$)')
    _letter(ax, '(d)', -0.33)

    # CDFs
    order = ('hull', 'sw', 'suw1', 'dual', 'reco')
    panels = [(0, 1, 'val', 'dp', '(b)'), (0, 2, 'val', 'ang3', '(c)'),
              (1, 1, 'kinked', 'dp', '(e)'), (1, 2, 'kinked', 'ang3', '(f)')]
    xl = {'dp': (r'$|\Delta\mathbf{p}|$ (MeV/$c$)', (2, 1000)), 'ang3': (r'3D angle error (degrees)', (0.1, 100))}
    for r, c, ds, key, letter in panels:
        ax = fig.add_subplot(gs[r, c])
        _style(ax)
        for k in order:
            v = np.concatenate([x[key] for x in M[ds][k]])
            lab, col, ls = EST[k]
            _cdf(ax, v, color=col, ls=ls, lw=1.3, zorder=3)
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlim(*xl[key][1]); ax.set_ylim(0, 1.0)
        ax.set_xlabel(xl[key][0])
        if c == 1:
            ax.set_ylabel('fraction of events')
        ax.text(0.04, 0.95, dict(DATASETS_LABEL)[ds], transform=ax.transAxes, ha='left', va='top', fontsize=8,
                color=INK)
        _letter(ax, letter, -0.27 if c == 1 else -0.15)

    handles = [Line2D([], [], color=EST[k][1], ls=EST[k][2], lw=1.5, label=EST[k][0]) for k in order]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995),
               handlelength=1.8, handletextpad=0.5, columnspacing=1.1, fontsize=7.5)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=200)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


DATASETS_LABEL = [(ds, lab) for ds, _, lab in DATASETS]


def main():
    data, sources = load()
    M = {ds: all_metrics(data[ds]) for ds, _, _ in DATASETS}
    write_txt(data, M, sources)
    print(open(OUT_TXT).read().split('Per-event values')[0])
    plot(data, M)


if __name__ == '__main__':
    main()
