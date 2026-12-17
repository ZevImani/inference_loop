"""
two_track_example_paper.py: paper figure `fig:two_track_example` (how a two-track fit works; an
illustration, not a statistic).

One held-out proton pair at a small opening angle, fitted with two tracks and per-track renoising
(studies/results/pp256/pp-suw1_l3-s10_e04pt-seed0; the no-renoising run until 2026-12-17). Top row, each the full 64x64 image (vertex at the center):
  (a) the target, each pixel colored by the true track that deposits more there, with the true
      momenta drawn as arrows from the vertex;
  (b) the target in gray with the convex-hull initial guess (two arrows);
  (c) the best fitted two-track image (the lowest-loss sample of the run), with the fitted momenta
      (final step) as arrows.
Bottom: the in-plane error |(Δpx, Δpy)| of each track vs iteration (tracks matched to the truth by
permutation at the final step). p_z is left out: a single view barely constrains it, and its wandering hid the
in-plane convergence in |Δp| (Zev, 2026-12-14). The .txt also lists |Δp| with p_z folded.

Arrows are the momentum projected on the image plane: px along rows, py along columns (the mapping of
protoninfer/initial_guess.py), from the vertex at pixel (32, 32) where every proton of the dataset starts,
with length |p_T| / 16.5 MeV/c per pixel (the hull calibration, particles.py hull_scale), so the guess
arrows end at the hull tips. The per-event folders hold the target, the best summed image and the momentum
and loss paths, but no per-track fitted images, so the fitted tracks are shown as arrows.

Event choice (illustration, 2026-12-14, made on the no-renoising run and kept): among pairs with xy opening angle 2.5–15° (visibly two tracks),
both tracks >= 12 px, both hull guesses > 40 MeV/c off in-plane and both fits < 25 MeV/c, event 71 has the
largest initial errors (106, 153 MeV/c) relative to the iteration-to-iteration wobble that every fit shows
(each iteration draws new noise). Not a typical event: chosen to show the mechanism. The .txt lists the
candidates of the older |Δp|-based rule.

Inputs: summary/summary.npz of the run, events/event_<EVENT>/data_files/{target_img, best_img, mom_path,
dist_path, truth_mom}.npy, and datasets/multi_proton/p2_val.npz (per-track true images, event order
checked against the run). Login node, < 5 s. Run from the repo root:
    python paper_plots/multi_proton/two_track_example_paper.py [--event N]
Outputs:
    paper/images/plot_two_track_example_paper.pdf
    paper_plots/multi_proton/plot_two_track_example_paper.png
    paper_plots/multi_proton/plot_two_track_example_paper.txt   (true, guess and fitted momenta per track)
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RUN = os.path.join(ROOT, 'studies', 'results', 'pp256', 'pp-suw1_l3-s10_e04pt-seed0')
DATASET = os.path.join(ROOT, 'datasets', 'multi_proton', 'p2_val.npz')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_two_track_example_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_two_track_example_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_two_track_example_paper.txt')

EVENT = 71
ANGLE_RANGE = (1.5, 8.0)
VERTEX = (32.0, 32.0)             # (row, col): every proton in the dataset starts here
HULL_SCALE = 16.5                 # MeV/c of |p_T| per pixel (particles.py, proton hull_scale)

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
GRAY = '#9a9a94'
TRACK_COLORS = (GREEN, PURPLE)
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#8c8c86', '#000000'])
FAINT_CMAP = LinearSegmentedColormap.from_list('faint', ['#e4e3dc', '#a9a8a0'])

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


def match_perm(fit, truth):
    """fit, truth (..., 2, 3) -> bool (...): True if swapping the fitted tracks matches better (folded)."""
    f, t = fold(fit), fold(truth)
    straight = np.linalg.norm(f - t, axis=-1).sum(-1)
    swapped = np.linalg.norm(f[..., ::-1, :] - t, axis=-1).sum(-1)
    return swapped < straight


def tip(p):
    """(px, py) -> (col, row) of the arrow tip from the vertex."""
    return VERTEX[1] + p[1] / HULL_SCALE, VERTEX[0] + p[0] / HULL_SCALE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', type=int, default=EVENT)
    ev = ap.parse_args().event

    s = np.load(os.path.join(RUN, 'summary', 'summary.npz'))
    fit_all, truth_all, ang = s['final_momentum'], s['truth_momentum'], s['angles']
    sw = match_perm(fit_all, truth_all)
    fm = np.where(sw[:, None, None], fit_all[:, ::-1], fit_all)
    dp_all = np.linalg.norm(fold(fm) - fold(truth_all), axis=-1)            # (N, 2)
    med_trk = float(np.median(dp_all))
    cands = np.where((ang >= ANGLE_RANGE[0]) & (ang < ANGLE_RANGE[1]) & (dp_all.max(1) < med_trk))[0]

    d = os.path.join(RUN, 'events', f'event_{ev:03d}', 'data_files')
    target = np.load(os.path.join(d, 'target_img.npy'))
    best = np.load(os.path.join(d, 'best_img.npy'))
    path = np.load(os.path.join(d, 'mom_path.npy')).reshape(-1, 2, 3)      # (K+1, 2, 3); step 0 = guess
    dist = np.load(os.path.join(d, 'dist_path.npy'))
    truth = np.load(os.path.join(d, 'truth_mom.npy')).reshape(2, 3)
    if not np.allclose(truth, truth_all[ev]) or not np.allclose(path[-1], fit_all[ev], atol=0.05):
        raise RuntimeError(f'event {ev}: events/ files disagree with summary.npz')
    zd = np.load(DATASET)
    if not np.allclose(zd['mom'][ev], truth) or not np.allclose(zd['images'][ev], target, atol=0.1):
        raise RuntimeError(f'{DATASET}: event {ev} does not match the run')
    tracks = zd['img'][ev]
    # align the fitted (and guess) track order with the true one, using the final step
    if match_perm(path[-1], truth):
        path = path[:, ::-1]
    dp_path = np.linalg.norm(fold(path) - fold(truth)[None], axis=-1)       # (K+1, 2)
    dpt_path = np.linalg.norm(path[..., :2] - truth[None, :, :2], axis=-1)  # (K+1, 2) in-plane (px, py) error
    a3_path = angle(fold(path), fold(truth)[None])
    k_best = int(np.argmin(dist))

    # ── numbers ──
    L = [f"two_track_example_paper.py  {time.strftime('%Y-%m-%d %H:%M')}  (figure fig:two_track_example)",
         f"Run: {os.path.relpath(RUN, ROOT)} (per-track renoising, SUW1 lambda = 3, hull initial guess, seed 0).",
         f"Event {ev}: 3D opening angle {ang[ev]:.2f}°, xy opening angle {zd['angle_xy'][ev]:.2f}°; "
         f"deposited energy per track {np.round(zd['edep'][ev], 1).tolist()} MeV, extent "
         f"{np.round(zd['extent'][ev], 1).tolist()} px.",
         f"Files: {os.path.relpath(d, ROOT)}/{{target_img, best_img, mom_path, dist_path, truth_mom}}.npy; "
         f"per-track true images from {os.path.relpath(DATASET, ROOT)} ['img'][{ev}].",
         f"Best image = lowest loss, step {k_best} of {len(dist) - 1} (loss {dist[k_best]:.4f}); the arrows "
         f"and the numbers below use the final step {len(dist) - 1} (loss {dist[-1]:.4f}), the run's "
         "reported fit.",
         f"Arrows: (px, py) from the vertex (row, col) = {VERTEX}, px along rows, py along columns, "
         f"length |p_T| / {HULL_SCALE} px.", "",
         "Momenta (MeV/c), fitted tracks matched to the true ones; |Δp| and 3D angle with p_z folded:"]
    for k in range(2):
        t, g, f = truth[k], path[0, k], path[-1, k]
        L.append(f"  track {k + 1} ({'green' if k == 0 else 'purple'}):")
        L.append(f"    true          ({t[0]:7.1f}, {t[1]:7.1f}, {t[2]:7.1f})  |p| {np.linalg.norm(t):6.1f}  "
                 f"|p_T| {np.linalg.norm(t[:2]):6.1f}")
        L.append(f"    initial guess ({g[0]:7.1f}, {g[1]:7.1f}, {g[2]:7.1f})  |p| {np.linalg.norm(g):6.1f}  "
                 f"|Δp| {dp_path[0, k]:6.1f}  3D {a3_path[0, k]:5.1f}°")
        L.append(f"    fit           ({f[0]:7.1f}, {f[1]:7.1f}, {f[2]:7.1f})  |p| {np.linalg.norm(f):6.1f}  "
                 f"|Δp| {dp_path[-1, k]:6.1f}  3D {a3_path[-1, k]:5.1f}°")
    L.append(f"  per-track |Δp| median over all 512 tracks of this run: {med_trk:.1f} MeV/c "
             f"(per-event mean of the two: {np.median(dp_all.mean(1)):.1f})")
    L.append("")
    L.append("Per-iteration in-plane error |(Δpx, Δpy)| (plotted) and |Δp| (p_z folded), MeV/c, track 1 / track 2, "
             "and loss (dist_path):")
    for k in range(len(dist)):
        L.append(f"  {k:2d}  in-plane {dpt_path[k, 0]:6.1f} / {dpt_path[k, 1]:6.1f}   |Δp| {dp_path[k, 0]:6.1f} / "
                 f"{dp_path[k, 1]:6.1f}   loss {dist[k]:.4f}")
    L.append("")
    L.append(f"Candidates (3D angle {ANGLE_RANGE[0]}–{ANGLE_RANGE[1]}°, both tracks below the per-track median): "
             "event, 3D angle, xy angle, |Δp| per track, |p_T| per track, extent per track")
    for i in cands:
        L.append(f"  {i:3d}  {ang[i]:5.2f}°  {zd['angle_xy'][i]:5.2f}°  {np.round(dp_all[i], 1).tolist()}  "
                 f"{np.round(np.linalg.norm(truth_all[i, :, :2], axis=-1), 0).tolist()}  "
                 f"{np.round(zd['extent'][i], 1).tolist()}" + ('   <- shown' if i == ev else ''))
    if ev not in cands:
        L.append(f"  NOTE: event {ev} is not among the candidates.")
    with open(OUT_TXT, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L[:20]))

    plot(target, best, tracks, truth, path, dpt_path, k_best, ang[ev])


def plot(target, best, tracks, truth, path, dp_path, k_best, ex_ang):
    fig = plt.figure(figsize=(3.4, 2.55))
    gs_top = fig.add_gridspec(1, 3, left=0.02, right=0.98, top=0.995, bottom=0.53, wspace=0.05)
    gs_bot = fig.add_gridspec(1, 1, left=0.145, right=0.98, top=0.49, bottom=0.145)

    x0, y0, side = -0.5, -0.5, 64.0          # full 64x64 image; every track starts at the center

    vmax = max(target.max(), best.max())
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    tot = tracks.sum(0)
    w = np.clip(tot / vmax, 0, 1) ** 0.5 * 0.8 + (tot > 0) * 0.2
    cols = np.array([matplotlib.colors.to_rgb(c) for c in TRACK_COLORS])[np.argmax(tracks, 0)]
    rgb = 1 - w[..., None] * (1 - cols)

    def arrow(ax, p, color, ls='-', lw=1.2, alpha=1.0):
        (c1, r1) = tip(p)
        ax.annotate('', xy=(c1, r1), xytext=(VERTEX[1], VERTEX[0]),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, alpha=alpha,
                                    shrinkA=0, shrinkB=0, mutation_scale=7))

    titles = ('target, truth', 'initial guess', 'fit')
    for j in range(3):
        ax = fig.add_subplot(gs_top[0, j])
        if j == 0:
            ax.imshow(rgb, interpolation='nearest')
            for k in range(2):
                arrow(ax, truth[k], TRACK_COLORS[k])
        elif j == 1:
            ax.imshow(np.ma.masked_equal(target, 0), cmap=FAINT_CMAP, norm=norm, interpolation='nearest')
            for k in range(2):
                arrow(ax, path[0, k], INK2)
        else:
            ax.imshow(np.ma.masked_equal(best, 0), cmap=FAINT_CMAP, norm=norm, interpolation='nearest')
            for k in range(2):
                arrow(ax, path[-1, k], TRACK_COLORS[k])
        ax.set_xlim(x0, x0 + side); ax.set_ylim(y0 + side, y0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID); sp.set_linewidth(0.8)
        ax.text(0.04, 0.96, titles[j], transform=ax.transAxes, ha='left', va='top', fontsize=6.5, color=INK)
        ax.text(0.04, 0.04, '(' + 'abc'[j] + ')', transform=ax.transAxes, ha='left', va='bottom', fontsize=7,
                color=INK2)
        if j == 0:
            ax.text(0.96, 0.04, f'{ex_ang:.1f}°', transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=6.5, color=INK2)

    ax = fig.add_subplot(gs_bot[0, 0])
    it = np.arange(len(dp_path))
    for k in range(2):
        ax.plot(it, dp_path[:, k], color=TRACK_COLORS[k], lw=1.3, label=f'track {k + 1}')
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel('iteration')
    ax.set_ylabel(r'$|(\Delta p_x, \Delta p_y)|$ (MeV/$c$)')
    ax.set_xlim(0, len(it) - 1)
    ax.set_ylim(0, None)
    ax.legend(fontsize=6.5, frameon=False, loc='upper right', handlelength=1.5)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
