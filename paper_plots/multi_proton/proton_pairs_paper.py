"""
proton_pairs_paper.py: paper figure `fig:multi` (two protons from a common vertex).

What it shows: per-track momentum error |Δp| and 3D angle error of 2-track fits to 256 held-out proton
pairs, as a function of the pair's true 3D opening angle (bins 0–2, 2–5, 5–10, 10–30, 30–90°). Series:
the convex-hull initial guess (gray), the fit with no renoising (blue, seed average, the headline: flat
in opening angle), and, lighter, the fit with shared-latent renoising (one latent encoded from the
summed image) and with per-track renoising (one latent per track image; plotted because it has ≥ 2
finished seeds since 2026-12-16, job 2417123). Top: one example pair at a small opening angle,
shown as the full 64x64 image (vertex at the center): the smallest 3D opening angle among the 0–2° pairs whose
tracks both extend >= 15 px (2026-12-14, Zev asked for the full image and a longer track; the longest pairs
are ~25 px since the protons have KE <= 100 MeV). Panels: the two true tracks in two colors, the target (their
sum) and the best fitted 2-track image (no renoising, lowest seed).

Metrics as studies/study_scripts/proton_pairs_report.py: fitted tracks matched to true tracks by the
permutation with the smaller summed |Δp|; p_z folded (single view); per event = mean over the two tracks.
Points are means ± SEM over events; for fit arms the per-event value is first averaged over seeds.

Inputs (finished runs only, i.e. with summary/summary.npz; new seeds are picked up automatically):
    studies/results/pp256/pp-suw1_l3-{none,s10_e04,s10_e04pt}-seed<N>/summary/summary.npz
    initial guess: step 0 of events/event_*/data_files/mom_path.npy of one run (the hull start is the same
        for every run); read once and cached in proton_pairs_paper_init.npz next to this script.
    example panel: target_img.npy, best_img.npy of the one event shown, and its per-track images from
        datasets/multi_proton/p2_val.npz ('img'; checked against the run's truth and target).
Login node (a few npz files, < 5 s). Run from the repo root:
    python paper_plots/multi_proton/proton_pairs_paper.py
Outputs:
    paper/images/plot_proton_pairs_paper.pdf
    paper_plots/multi_proton/plot_proton_pairs_paper.png
    paper_plots/multi_proton/plot_proton_pairs_paper.txt   (every plotted number + paired comparisons)
"""
import glob
import os
import re
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RES = os.path.join(ROOT, 'studies', 'results', 'pp256')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_proton_pairs_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_proton_pairs_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_proton_pairs_paper.txt')
INIT_CACHE = os.path.join(HERE, 'proton_pairs_paper_init.npz')
DATASET = os.path.join(ROOT, 'datasets', 'multi_proton', 'p2_val.npz')   # per-track images, example panel

ANGLE_BINS = [(0, 2), (2, 5), (5, 10), (10, 30), (30, 90)]
HEADLINE, SHARED, PERTRACK = 'pp-suw1_l3-none', 'pp-suw1_l3-s10_e04', 'pp-suw1_l3-s10_e04pt'
EXAMPLE_BIN = (0, 2)
EXAMPLE_MIN_EXTENT = 15.0     # px; both tracks at least this long, so the overlap is visible

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GREEN, PURPLE, GOLD = '#2a9d5c', '#8e5bd1', '#d99a00'
GRAY = '#9a9a94'
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#8c8c86', '#000000'])

# arm -> (label, color, marker, alpha, min seeds to plot)
ARMS = {
    HEADLINE: ('no renoising', BLUE, 'o', 1.0, 1),
    SHARED: ('shared-latent renoising', ORANGE, 's', 0.55, 1),
    PERTRACK: ('per-track renoising', GREEN, 'D', 0.8, 2),
}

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
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def matched(fit, truth):
    """fit, truth (N, 2, 3) -> per-event mean-over-tracks |Δp| and 3D angle (folded, permutation-matched)."""
    f, t = fold(fit), fold(truth)
    straight = np.linalg.norm(f - t, axis=-1).sum(1)
    swapped = np.linalg.norm(f[:, ::-1] - t, axis=-1).sum(1)
    f = np.where((swapped < straight)[:, None, None], f[:, ::-1], f)
    return dict(dp=np.linalg.norm(f - t, axis=-1).mean(1), ang3=angle(f, t).mean(1))


def load_runs():
    runs = {}
    for d in sorted(glob.glob(os.path.join(RES, 'pp-*-seed*'))):
        s = os.path.join(d, 'summary', 'summary.npz')
        if not os.path.exists(s):
            print(f"[skip] {os.path.relpath(d, ROOT)}: no summary/summary.npz (unfinished)")
            continue
        m = re.match(r'(.*)-seed(\d+)$', os.path.basename(d))
        z = np.load(s)
        runs.setdefault(m.group(1), {})[int(m.group(2))] = dict(
            dir=d, fit=z['final_momentum'].reshape(-1, 2, 3), truth=z['truth_momentum'].reshape(-1, 2, 3),
            angles=z['angles'], s_ev=float(np.median(z['elapsed'])))
    ref = runs[HEADLINE][min(runs[HEADLINE])]
    for arm, seeds in runs.items():
        for seed, r in seeds.items():
            if not np.allclose(r['truth'], ref['truth']):
                raise RuntimeError(f"{arm} seed {seed}: different events; runs don't pair")
            r['m'] = matched(r['fit'], r['truth'])
    return runs, ref


def load_init(ref):
    """Hull initial guess (N, 2, 3): step 0 of mom_path.npy; cached (identical for every run)."""
    if os.path.exists(INIT_CACHE):
        z = np.load(INIT_CACHE)
        if np.allclose(z['truth'], ref['truth']):
            return z['init'], str(z['source'])
    ev = os.path.join(ref['dir'], 'events')
    init = np.stack([np.load(os.path.join(ev, f'event_{i:03d}', 'data_files', 'mom_path.npy'))[0].reshape(2, 3)
                     for i in range(len(ref['truth']))])
    truth = np.stack([np.load(os.path.join(ev, f'event_{i:03d}', 'data_files', 'truth_mom.npy')).reshape(2, 3)
                      for i in range(len(ref['truth']))])
    if not np.allclose(truth, ref['truth']):
        raise RuntimeError('events/ truth differs from summary.npz (event order?)')
    src = os.path.relpath(ev, ROOT) + '/event_*/data_files/mom_path.npy [step 0]'
    np.savez(INIT_CACHE, init=init, truth=truth, source=src)
    return init, src


def mean_sem(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    runs, ref = load_runs()
    ang = ref['angles']
    init, init_src = load_init(ref)
    mi = matched(init, ref['truth'])
    bins = [(lo, hi, (ang >= lo) & (ang < hi)) for lo, hi in ANGLE_BINS]
    allsel = np.ones(len(ang), bool)

    # seed-averaged per-event metrics for each arm
    avg = {arm: {k: np.mean([r['m'][k] for r in seeds.values()], axis=0) for k in ('dp', 'ang3')}
           for arm, seeds in runs.items()}
    plotted = [a for a in ARMS if a in runs and len(runs[a]) >= ARMS[a][4]]

    # ── numbers ──
    L = [f"proton_pairs_paper.py  {time.strftime('%Y-%m-%d %H:%M')}  (figure fig:multi)",
         f"Events: {len(ang)} pairs (datasets/multi_proton/p2_val.npz), 3D opening angle "
         f"{ang.min():.2f}–{ang.max():.1f}°. Metrics: tracks matched by permutation, p_z folded, per event = "
         "mean of the two tracks; fit arms averaged over seeds per event; mean ± SEM over events.",
         "Sources:"]
    for arm, seeds in sorted(runs.items()):
        for seed, r in sorted(seeds.items()):
            L.append(f"  {arm} seed {seed}: {os.path.relpath(r['dir'], ROOT)}/summary/summary.npz "
                     f"(median {r['s_ev']:.0f} s/event)")
    L.append(f"  initial guess (hull): {init_src} (cached in {os.path.basename(INIT_CACHE)})")
    L.append("Plotted: initial guess, " + ", ".join(f"{ARMS[a][0]} [{a}, seeds {sorted(runs[a])}]"
                                                     for a in plotted))
    for a in ARMS:
        if a in runs and a not in plotted:
            L.append(f"NOT plotted (fewer than {ARMS[a][4]} finished seeds): {ARMS[a][0]} [{a}, seeds "
                     f"{sorted(runs[a])}]; numbers below.")
    L.append("")
    series = [('initial guess', mi)] + [(f"{ARMS[a][0]} [{a}, seeds {sorted(runs[a])}]", avg[a])
                                        for a in ARMS if a in runs]
    for k, lab in (('dp', '|Δp| (MeV/c)'), ('ang3', '3D angle (deg)')):
        L.append(f"Per-track {lab}: mean ± SEM (median), by 3D opening-angle bin")
        for name, m in series:
            L.append(f"  {name}")
            for b, sel in [('all', allsel)] + [(f'{lo}-{hi}°', s) for lo, hi, s in bins]:
                mu, se = mean_sem(m[k][sel])
                L.append(f"    {b:8s} n={sel.sum():3d}  {mu:7.2f} ± {se:5.2f}  ({np.median(m[k][sel]):6.2f})")
        L.append("")
    L.append("Per seed, all events: mean ± SEM |Δp| (MeV/c), 3D (deg)")
    for arm, seeds in sorted(runs.items()):
        for seed, r in sorted(seeds.items()):
            (a, b), (c, d) = mean_sem(r['m']['dp']), mean_sem(r['m']['ang3'])
            L.append(f"  {arm} seed {seed}: |Δp| {a:.1f} ± {b:.1f}, 3D {c:.2f} ± {d:.2f}")
    L.append("")
    # paired comparisons on common seeds (per-event seed average over the seeds both arms have)
    L.append("Paired Δ = arm − reference on the seeds both have (per-event seed average), mean ± SEM; "
             "negative = arm better")

    def paired(arm, refarm):
        common = sorted(set(runs[arm]) & set(runs[refarm]))
        if not common:
            return
        for k, lab in (('dp', '|Δp|'), ('ang3', '3D')):
            d = np.mean([runs[arm][s]['m'][k] - runs[refarm][s]['m'][k] for s in common], axis=0)
            cells = []
            for b, sel in [('all', allsel)] + [(f'{lo}-{hi}°', s) for lo, hi, s in bins]:
                mu, se = mean_sem(d[sel])
                cells.append(f"{b} {mu:+.1f} ± {se:.1f}")
            L.append(f"  {arm} − {refarm} [seeds {common}] {lab}: " + "; ".join(cells))

    for k, lab in (('dp', '|Δp|'), ('ang3', '3D')):
        d = avg[HEADLINE][k] - mi[k]
        mu, se = mean_sem(d)
        L.append(f"  {HEADLINE} − initial guess {lab}: {mu:+.1f} ± {se:.1f}")
    for arm in (SHARED, PERTRACK):
        if arm in runs:
            paired(arm, HEADLINE)
    if SHARED in runs and PERTRACK in runs:
        paired(PERTRACK, SHARED)
    # flatness of the headline
    lo_m, lo_s = mean_sem(avg[HEADLINE]['dp'][bins[0][2]])
    hi_m, hi_s = mean_sem(avg[HEADLINE]['dp'][bins[-1][2]])
    L.append(f"  flatness, {HEADLINE}: |Δp| 0–2° {lo_m:.1f} ± {lo_s:.1f} vs 30–90° {hi_m:.1f} ± {hi_s:.1f} "
             f"(difference {lo_m - hi_m:+.1f} ± {np.hypot(lo_s, hi_s):.1f}, unpaired events)")
    if len(runs[HEADLINE]) > 1:
        s = sorted(runs[HEADLINE])
        L.append(f"  seed agreement {HEADLINE}: per-event |Δp| r = "
                 f"{np.corrcoef(runs[HEADLINE][s[0]]['m']['dp'], runs[HEADLINE][s[1]]['m']['dp'])[0, 1]:.2f}")
    L.append("")

    # example event: in EXAMPLE_BIN, the pair whose no-warm-start |Δp| (seed average) is nearest the bin median
    zd = np.load(DATASET)
    sel = np.where((ang >= EXAMPLE_BIN[0]) & (ang < EXAMPLE_BIN[1]))[0]
    v = avg[HEADLINE]['dp'][sel]
    long_ = sel[zd['extent'][sel].min(1) >= EXAMPLE_MIN_EXTENT]
    ex = int(long_[np.argmin(ang[long_])])
    ex_seed = min(runs[HEADLINE])
    ex_dir = os.path.join(runs[HEADLINE][ex_seed]['dir'], 'events', f'event_{ex:03d}', 'data_files')
    target = np.load(os.path.join(ex_dir, 'target_img.npy'))
    best = np.load(os.path.join(ex_dir, 'best_img.npy'))
    t = ref['truth'][ex]
    f = runs[HEADLINE][ex_seed]['fit'][ex]
    em = matched(f[None], t[None])
    L.append(f"Example panel: event {ex}, the smallest 3D opening angle among the {EXAMPLE_BIN[0]}–{EXAMPLE_BIN[1]}° "
             f"pairs whose tracks both extend >= {EXAMPLE_MIN_EXTENT:.0f} px (extent "
             f"{np.round(zd['extent'][ex], 1).tolist()} px; seed-avg |Δp| {v[sel == ex][0]:.1f} MeV/c)")
    L.append(f"  (3D opening angle {ang[ex]:.2f}°; no renoising, seed {ex_seed}: "
             f"|Δp| {em['dp'][0]:.1f} MeV/c, 3D {em['ang3'][0]:.2f}° per track; bin median "
             f"{np.median(v):.1f} MeV/c seed-avg); files {os.path.relpath(ex_dir, ROOT)}/{{target_img,best_img}}.npy")
    L.append(f"  truth  p1 {np.round(t[0], 1).tolist()}  p2 {np.round(t[1], 1).tolist()}  (MeV/c)")
    L.append(f"  fit    p1 {np.round(f[0], 1).tolist()}  p2 {np.round(f[1], 1).tolist()}  (unfolded, unmatched)")
    L.append(f"  initial guess p1 {np.round(init[ex][0], 1).tolist()}  p2 {np.round(init[ex][1], 1).tolist()}")

    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))

    if not np.allclose(zd['mom'][ex], ref['truth'][ex]) or not np.allclose(zd['images'][ex], target, atol=0.1):   # saved target differs by <= 0.05 (preprocessing)
        raise RuntimeError(f'{DATASET}: event {ex} does not match the run (event order?)')
    plot(mi, avg, runs, plotted, bins, zd['img'][ex], target, best, ang[ex])


def plot(mi, avg, runs, plotted, bins, tracks, target, best, ex_ang):
    direct = PERTRACK not in plotted          # 3 series: direct labels; 4: a two-row legend, which needs a gap
    fig = plt.figure(figsize=(3.4, 3.9 if direct else 4.1))
    # top: example pair (true tracks, target, fit); below: two metric panels sharing x
    L_, R_ = 0.155, 0.985
    gs_top = fig.add_gridspec(1, 3, left=0.02, right=0.98, top=0.995, bottom=0.735, wspace=0.05)
    gs = fig.add_gridspec(2, 1, left=L_, right=R_, top=0.685 if direct else 0.655, bottom=0.095, hspace=0.12)

    crop = (slice(0, 64), slice(0, 64))      # full image; every track starts at the center
    vmax = max(target.max(), best.max())
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    # true tracks: each pixel colored by the track that deposits more there, shaded by the summed deposit
    # (same gamma as the gray panels), so the overlap of the two tracks stays readable
    tot = tracks.sum(0)
    w = np.clip(tot / vmax, 0, 1) ** 0.5 * 0.8 + (tot > 0) * 0.2
    cols = np.array([matplotlib.colors.to_rgb(c) for c in (GOLD, PURPLE)])[np.argmax(tracks, 0)]   # track colors distinct from the series below
    rgb = 1 - w[..., None] * (1 - cols)
    panels = [(rgb, 'true tracks'), (np.ma.masked_equal(target, 0), 'target'),
              (np.ma.masked_equal(best, 0), 'fit (no renoising)')]
    for j, (im, lab) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, j])
        if j == 0:
            ax.imshow(im[crop], interpolation='nearest')
        else:
            ax.imshow(im[crop], cmap=TRACK_CMAP, norm=norm, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(INK if j == 1 else GRID); s.set_linewidth(0.8)
        ax.text(0.05, 0.95, lab, transform=ax.transAxes, ha='left', va='top', fontsize=7, color=INK)
        if j == 0:
            ax.text(0.05, 0.05, f"opening angle {ex_ang:.1f}°", transform=ax.transAxes, ha='left',
                    va='bottom', fontsize=6.5, color=INK2)

    x = np.arange(len(bins))
    xt = [f"{lo}–{hi}" for lo, hi, _ in bins]
    offs = np.linspace(-0.1, 0.1, len(plotted) + 1)
    axes = [fig.add_subplot(gs[0]), None]
    axes[1] = fig.add_subplot(gs[1], sharex=axes[0])
    ylabs = {'dp': r'$|\Delta\mathbf{p}|$ (MeV/$c$)', 'ang3': '3D angle (deg)'}
    for ax, k in zip(axes, ('dp', 'ang3')):
        ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        order = [('init', 'initial guess', GRAY, 'v', 1.0, mi[k])] + \
                [(a, ARMS[a][0], ARMS[a][1], ARMS[a][2], ARMS[a][3], avg[a][k]) for a in plotted]
        for i, (key, lab, col, mk, al, v) in enumerate(order):
            mu = np.array([v[s].mean() for _, _, s in bins])
            se = np.array([v[s].std(ddof=1) / np.sqrt(s.sum()) for _, _, s in bins])
            ax.errorbar(x + offs[i], mu, yerr=se, color=col, marker=mk, ms=3.6,
                        lw=1.6 if key == HEADLINE else 1.1, ls='--' if key == 'init' else '-', capsize=1.5,
                        elinewidth=0.8, alpha=al, mec='white', mew=0.5, zorder=4 if key == HEADLINE else 3,
                        label=lab)
            if direct and k == 'dp':          # direct labels between the 2nd and 3rd bins
                ymid = 0.5 * (mu[1] + mu[2])
                dy = {'init': -9, HEADLINE: -10, SHARED: 6}.get(key, 6)
                ax.annotate(lab, (1.5, ymid), xytext=(0, dy), textcoords='offset points', ha='center',
                            va='top' if dy < 0 else 'bottom', fontsize=7,
                            color=INK if key == HEADLINE else INK2)
        ax.set_ylabel(ylabs[k])
        ax.set_ylim(0, None)
    if not direct:
        axes[0].legend(fontsize=6.5, frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xticks(x); axes[1].set_xticklabels(xt)
    axes[1].set_xlabel('true 3D opening angle (deg)')
    axes[1].set_xlim(-0.4, len(bins) - 0.6)
    fig.align_ylabels(axes)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
