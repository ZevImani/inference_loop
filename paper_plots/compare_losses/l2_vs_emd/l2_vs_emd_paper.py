"""
l2_vs_emd_paper.py: paper figure `fig:l2_vs_emd` (pixel-wise L2 vs EMD along a direction sweep).

Same setup as l2_vs_emd.py (June 2026): one proton target, an LDM image at p = (300, 300, 100) MeV/c,
and hypotheses that keep pz and |p_T| and rotate the in-plane direction toward the truth. Every image,
target included, is generated with the same noise (seed 7, 50 DDIM timesteps), so only the momentum
changes between them.

Top row: the target and the 9 hypotheses of the original strip (180° to 2° from the truth, 22.25° apart),
each hypothesis drawn over a faint copy of the target. Bottom: L2 and EMD (Sinkhorn W1, as in the
original) divided by their value at 180°, on a dense grid (every 2.5°, plus the strip angles). The
curve's x-axis is aligned with the panels above it. SW1 and SUW1 (λ = 3) are computed too and written
to the .txt, not plotted.

GPU (loads the proton LDM; ~80 generations). Run from the repo root:
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_paper.py            # GPU, ~4 min
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_paper.py --replot   # restyle from the cache, CPU
Outputs:
    paper/images/plot_l2_vs_emd_paper.pdf                      (the draft includes this)
    paper_plots/compare_losses/l2_vs_emd/plot_l2_vs_emd_paper.png
    paper_plots/compare_losses/l2_vs_emd/plot_l2_vs_emd_paper.txt  (every loss value)
    paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_paper_cache.npz (images + values, for --replot)

Note (2026-12-11): at 15° and 12.5° this noise draw gives a shorter track (69 vs 93 MeV deposited) with
three stray deposits 20–30 px from it, so EMD and SW1 rise there; SUW1 (λ = 3) doesn't, since it removes
the stray energy at cost λ instead of moving it (probe: studies/temp_plots/l2_probe/bump.py).
"""
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, ListedColormap, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'latent-diffusion'))

from protoninfer.model import load_ldm, DifferentiableLDMGenerator  # noqa: E402
from protoninfer.losses import get_loss_fn  # noqa: E402

OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_l2_vs_emd_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_l2_vs_emd_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_l2_vs_emd_paper.txt')
CACHE = os.path.join(HERE, 'l2_vs_emd_paper_cache.npz')

TRUE_MOM = (300.0, 300.0, 100.0)
NOISE_SEED = 7
DDIM_STEPS = 50
PT = float(np.hypot(TRUE_MOM[0], TRUE_MOM[1]))
PHI_TRUE = np.degrees(np.arctan2(TRUE_MOM[1], TRUE_MOM[0]))          # 45°
STRIP_ANGLES = np.linspace(180.0, 2.0, 9)                             # as the original strip
DENSE_ANGLES = np.arange(180.0, -0.01, -2.5)
LOSS_KEYS = ('L2', 'EMD (Sinkhorn)', 'SW1', 'SUW1 l3')

BLUE, ORANGE = '#257de0', '#f47230'          # categorical slots 1, 2 (dataviz reference palette)
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
TARGET_TINT = '#d6d5cc'                        # faint target under each hypothesis
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#8c8c86', '#000000'])

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def momentum_at(angle_from_truth):
    phi = np.radians(PHI_TRUE + angle_from_truth)
    return (PT * np.cos(phi), PT * np.sin(phi), TRUE_MOM[2])


def generate(gen, mom):
    torch.manual_seed(NOISE_SEED)
    with torch.no_grad():
        return gen(*[float(v) for v in mom]).detach().float()


def main():
    if '--replot' in sys.argv:
        z = np.load(CACHE)
        angles, target = z['angles'], z['target']
        vals = {k: z['val_' + k.replace(' ', '_').replace('(', '').replace(')', '')] for k in LOSS_KEYS}
        images = {round(float(a), 2): im for a, im in zip(z['strip_angles'], z['strip_images'])}
        return plot(angles, vals, images, target)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        sys.exit('needs a GPU (run on a compute node)')
    ldm = load_ldm(device)
    gen = DifferentiableLDMGenerator(ldm, device=device, ddim_steps_standard=DDIM_STEPS)

    losses = {  # keys must match LOSS_KEYS
        'L2': lambda a, b: torch.sqrt(((a - b) ** 2).sum()),
        'EMD (Sinkhorn)': get_loss_fn('emd'),
        'SW1': get_loss_fn('sw'),
        'SUW1 l3': lambda a, b: get_loss_fn('suw1')(a, b, lam=3.0),
    }

    target = generate(gen, TRUE_MOM)
    angles = np.unique(np.concatenate([DENSE_ANGLES, STRIP_ANGLES]))[::-1]
    images, vals = {}, {k: [] for k in losses}
    for i, a in enumerate(angles):
        img = generate(gen, momentum_at(a))
        if np.any(np.isclose(a, STRIP_ANGLES)):
            images[round(float(a), 2)] = img.cpu().numpy()
        for k, f in losses.items():
            vals[k].append(float(f(img, target)))
        print(f"[{i + 1}/{len(angles)}] {a:6.2f}°  " + '  '.join(f"{k}={vals[k][-1]:.4f}" for k in losses),
              flush=True)
    vals = {k: np.array(v) for k, v in vals.items()}
    target = target.cpu().numpy()
    np.savez(CACHE, angles=angles, target=target, strip_angles=STRIP_ANGLES,
             strip_images=np.stack([images[round(float(a), 2)] for a in STRIP_ANGLES]),
             **{'val_' + k.replace(' ', '_').replace('(', '').replace(')', ''): v for k, v in vals.items()})

    # ── numbers ──
    i180 = int(np.argmin(np.abs(angles - 180)))
    with open(OUT_TXT, 'w') as fh:
        fh.write(f"L2 vs EMD direction sweep (l2_vs_emd_paper.py). Target p = {TRUE_MOM} MeV/c, LDM image, "
                 f"seed {NOISE_SEED}, {DDIM_STEPS} DDIM timesteps; hypotheses keep pz and |p_T| = {PT:.1f} and "
                 f"rotate the xy direction. Same noise for every image. L2 = ||x_hat - x||_2; EMD = Sinkhorn W1 "
                 f"(geomloss, blur 0.01); SW1 64 projections; SUW1 lambda = 3.\n\n")
        fh.write(f"{'angle':>7s} " + ' '.join(f"{k:>14s}" for k in losses) + ' '
                 + ' '.join(f"{k + ' /180':>16s}" for k in ('L2', 'EMD (Sinkhorn)')) + '\n')
        for j, a in enumerate(angles):
            fh.write(f"{a:7.2f} " + ' '.join(f"{vals[k][j]:14.5f}" for k in losses) + ' '
                     + ' '.join(f"{vals[k][j] / vals[k][i180]:16.4f}" for k in ('L2', 'EMD (Sinkhorn)')) + '\n')
        l2n = vals['L2'] / vals['L2'][i180]
        far = angles >= 20
        fh.write("\nSummary:\n")
        for k in losses:
            v = vals[k]
            mono = bool(np.all(np.diff(v) <= 1e-9))           # angles run 180 -> 0, so v should fall
            fh.write(f"  {k:15s} monotonically non-increasing toward the truth: {mono}\n")
        fh.write(f"  L2/L2(180°) range for angle >= 20°: {l2n[far].min():.3f} – {l2n[far].max():.3f}\n")
        for thr in (0.95, 0.9, 0.5):
            idx = np.where(l2n < thr)[0]
            fh.write(f"  L2 first below {thr:.2f} of its 180° value at {angles[idx[0]]:.1f}° from the truth\n"
                     if len(idx) else f"  L2 never below {thr:.2f}\n")
    print(open(OUT_TXT).read().split('Summary:')[1])
    plot(angles, vals, images, target)


def plot(angles, vals, images, target):
    i180 = int(np.argmin(np.abs(angles - 180)))
    # ── figure (PRD two-column width) ──
    strip = [('target', target)] + [(f"{a:.0f}°", images[round(float(a), 2)]) for a in STRIP_ANGLES]
    vmax = max(im.max() for _, im in strip)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    tint = ListedColormap(['#ffffff00', TARGET_TINT])

    fig = plt.figure(figsize=(7.0, 2.95))
    n = len(strip)
    left, right, gap_truth, gap = 0.075, 0.99, 0.022, 0.006
    w = (right - left - gap_truth - (n - 2) * gap) / n
    top, h_img = 0.90, w * 7.0 / 2.95
    xs = [left] + [left + w + gap_truth + i * (w + gap) for i in range(n - 1)]
    for x0, (lab, im) in zip(xs, strip):
        ax = fig.add_axes([x0, top - h_img, w, h_img])
        if lab != 'target':
            ax.imshow((target > 0).astype(float), cmap=tint, vmin=0, vmax=1, interpolation='nearest')
        ax.imshow(np.ma.masked_equal(im, 0), cmap=TRACK_CMAP, norm=norm, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(INK if lab == 'target' else GRID); s.set_linewidth(0.8)
        ax.set_title(lab, fontsize=7.5, color=INK, pad=2.5, fontweight='bold' if lab == 'target' else 'normal')

    # curve axes aligned with hypothesis panels: panel centres <-> their angles
    c1, c9 = xs[1] + w / 2, xs[-1] + w / 2
    slope = (STRIP_ANGLES[-1] - STRIP_ANGLES[0]) / (c9 - c1)           # degrees per figure unit
    ax_l, ax_r = xs[1], xs[-1] + w
    xlim = (STRIP_ANGLES[0] + (ax_l - c1) * slope, STRIP_ANGLES[0] + (ax_r - c1) * slope)
    ax = fig.add_axes([ax_l, 0.13, ax_r - ax_l, top - h_img - 0.13 - 0.085])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.04, 1.12)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    series = [('L2', ORANGE, 'o', r'pixel-wise $L_2$'), ('EMD (Sinkhorn)', BLUE, 's', 'EMD')]
    for k, col, mk, lab in series:
        y = vals[k] / vals[k][i180]
        ax.plot(angles, y, color=col, lw=1.6, zorder=3)
        on = np.isin(np.round(angles, 2), np.round(STRIP_ANGLES, 2))
        ax.plot(angles[on], y[on], ls='none', marker=mk, ms=4.5, color=col, mec='white', mew=0.8, zorder=4)
    # direct labels where the two curves are far apart
    for k, col, mk, lab in series:
        j = int(np.argmin(np.abs(angles - (102.5 if k == 'L2' else 75))))
        y = vals[k][j] / vals[k][i180]
        ax.annotate(lab, (angles[j], y), xytext=(0, 5 if k == 'L2' else -11), textcoords='offset points',
                    ha='center', fontsize=8, color=INK)
    ax.set_xlabel(r'in-plane angle between hypothesis and truth (degrees)')
    ax.set_ylabel('loss / loss at 180°')
    ax.set_xticks([180, 150, 120, 90, 60, 30, 0])

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=200)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
