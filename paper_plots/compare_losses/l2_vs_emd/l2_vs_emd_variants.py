"""
l2_vs_emd_variants.py: candidate versions of the paper figure `fig:l2_vs_emd`, for Zev to choose from
(2026-12-14). The current figure is made by l2_vs_emd_paper.py (one noise draw, L2 vs Sinkhorn EMD).

Same setup as l2_vs_emd_paper.py: target p = (300, 300, 100) MeV/c; hypotheses keep pz and |p_T| and rotate
the in-plane direction toward the truth. Variants:

  suw1      (login node, from l2_vs_emd_paper_cache.npz) The current figure with SW1 and SUW1 (lambda = 3)
            added to the curve. Same single noise draw (seed 7, 50 DDIM timesteps).
  noiseavg  (GPU) Average over N noise draws (default 16; seeds 7, 8, ...). In each draw the target and every
            hypothesis share the same noise, as in the current figure, so only the momentum changes within a
            draw. Curves: mean over draws of loss / loss at 180 degrees, with a 16-84% band.
  objective (GPU) What the fit actually sees: the target is fixed (the seed-7 image of the current figure)
            and each hypothesis is scored by the mean over B = 32 fresh, independent noise draws with
            n = 10 DDIM timesteps, as in the objective J(p) of the paper (Eq. objective). Curves: mean-of-B
            loss / its value at 180 degrees, with the 16-84% band over the B samples.

The curve grid is every 5 degrees plus the 9 strip angles (GPU variants). Losses: L2 = ||x_hat - x||_2,
EMD = Sinkhorn W1 (as in the current figure), SW1 (64 projections), SUW1 (lambda = 3).

Run from the repo root:
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_variants.py suw1                 # login node, s
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_variants.py noiseavg [--n 16]    # GPU, ~5 min
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_variants.py objective [--B 32]   # GPU, ~3 min
    python paper_plots/compare_losses/l2_vs_emd/l2_vs_emd_variants.py <variant> --replot   # restyle from cache
Zev chose `noiseavg` for the draft (2026-12-14): it also writes paper/images/plot_l2_vs_emd_variants_noiseavg.pdf.
Outputs (in this folder):
    plot_l2_vs_emd_variants_<variant>.png / .pdf, plot_l2_vs_emd_variants_<variant>.txt,
    l2_vs_emd_variants_<variant>_cache.npz (GPU variants)
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l2_vs_emd_paper as base  # noqa: E402  (rcParams, palette, geometry, generator helpers)

GREEN, PURPLE = '#2a9d5c', '#8e5bd1'
SERIES = [  # (cache key, color, marker, label)
    ('L2', base.ORANGE, 'o', r'pixel-wise $L_2$'),
    ('EMD (Sinkhorn)', base.BLUE, 's', 'EMD'),
    ('SW1', PURPLE, '^', r'SW$_1$'),
    ('SUW1 l3', GREEN, 'D', r'SUW$_1$ ($\lambda=3$)'),
]
PAPER_VARIANT = 'noiseavg'   # chosen by Zev 2026-12-14 for fig:l2_vs_emd
PAPER_PDF = os.path.join(base.ROOT, 'paper', 'images', 'plot_l2_vs_emd_variants_noiseavg.pdf')
GRID_ANGLES = np.unique(np.concatenate([np.arange(180.0, -0.01, -5.0), base.STRIP_ANGLES]))[::-1]


def out(variant, ext):
    stem = 'l2_vs_emd_variants_' + variant
    return os.path.join(HERE, (stem + '_cache.npz') if ext == 'cache' else f'plot_{stem}.{ext}')


def key(k):
    return k.replace(' ', '_').replace('(', '').replace(')', '')


# ── GPU part ──────────────────────────────────────────────────────────────────────────────────────
def loss_fns():
    import torch
    from protoninfer.losses import get_loss_fn
    return {
        'L2': lambda a, b: torch.sqrt(((a - b) ** 2).sum()),
        'EMD (Sinkhorn)': get_loss_fn('emd'),
        'SW1': get_loss_fn('sw'),
        'SUW1 l3': lambda a, b: get_loss_fn('suw1')(a, b, lam=3.0),
    }


def batch_images(gen, mom, n, seed):
    """n images at momentum `mom`, noise seeded by `seed` (same seed -> same noise set for any momentum)."""
    import torch
    torch.manual_seed(seed)
    p = [torch.tensor(float(v), device=gen.device, requires_grad=True) for v in mom]
    with torch.no_grad():                       # batch path needs requires_grad inputs; no graph is built
        img = gen(*p, batch_size=n)
    return img.detach().float().reshape(n, 64, 64)


def run_gpu(variant, n_draws, B):
    import torch
    from protoninfer.model import load_ldm, DifferentiableLDMGenerator
    if not torch.cuda.is_available():
        sys.exit('needs a GPU (run on a compute node)')
    ldm = load_ldm('cuda')
    losses = loss_fns()
    if variant == 'noiseavg':
        # one batch of n_draws per momentum; the same seed for every momentum, so draw d shares its noise
        gen = DifferentiableLDMGenerator(ldm, device='cuda', ddim_steps_standard=base.DDIM_STEPS,
                                         ddim_steps_gradient=base.DDIM_STEPS)
        targets = batch_images(gen, base.TRUE_MOM, n_draws, base.NOISE_SEED)
        target_show = targets[0]
    else:
        gen50 = DifferentiableLDMGenerator(ldm, device='cuda', ddim_steps_standard=base.DDIM_STEPS)
        target_show = base.generate(gen50, base.TRUE_MOM)               # the current figure's target
        gen = DifferentiableLDMGenerator(ldm, device='cuda', ddim_steps_gradient=10)
    vals = {k: np.zeros((len(GRID_ANGLES), n_draws if variant == 'noiseavg' else B)) for k in losses}
    strip = {}
    for i, a in enumerate(GRID_ANGLES):
        mom = base.momentum_at(a)
        if variant == 'noiseavg':
            imgs = batch_images(gen, mom, n_draws, base.NOISE_SEED)
            pairs = list(zip(imgs, targets))
        else:
            imgs = batch_images(gen, mom, B, 1000 + i)                 # fresh noise at every angle
            pairs = [(im, target_show) for im in imgs]
        if np.any(np.isclose(a, base.STRIP_ANGLES)):
            strip[round(float(a), 2)] = imgs[0].cpu().numpy()
        for k, f in losses.items():
            vals[k][i] = [float(f(x, t)) for x, t in pairs]
        print(f'[{i + 1}/{len(GRID_ANGLES)}] {a:6.2f}  ' + '  '.join(f'{k}={vals[k][i].mean():.4f}' for k in losses),
              flush=True)
    np.savez(out(variant, 'cache'), angles=GRID_ANGLES, target=target_show.cpu().numpy(),
             strip_angles=base.STRIP_ANGLES, strip_images=np.stack([strip[round(float(a), 2)] for a in base.STRIP_ANGLES]),
             **{'val_' + key(k): v for k, v in vals.items()})


# ── numbers and figure ────────────────────────────────────────────────────────────────────────────
def load(variant):
    if variant == 'suw1':
        z = np.load(os.path.join(HERE, 'l2_vs_emd_paper_cache.npz'))
        vals = {k: z['val_' + key(k)][:, None] for k, *_ in SERIES}     # one draw
    else:
        z = np.load(out(variant, 'cache'))
        vals = {k: z['val_' + key(k)] for k, *_ in SERIES}
    images = {round(float(a), 2): im for a, im in zip(z['strip_angles'], z['strip_images'])}
    return z['angles'], vals, images, z['target']


def curves(variant, angles, vals):
    """Normalized mean curve and 16-84% band per loss."""
    i180 = int(np.argmin(np.abs(angles - 180)))
    res = {}
    for k, v in vals.items():
        if variant == 'objective':              # mean over the B samples, normalized by its 180-degree value
            m = v.mean(1)
            res[k] = (m / m[i180], np.percentile(v, 16, 1) / m[i180], np.percentile(v, 84, 1) / m[i180])
        else:                                   # each draw normalized by its own 180-degree value
            r = v / v[i180]
            res[k] = (r.mean(1), np.percentile(r, 16, 1), np.percentile(r, 84, 1))
    return res


def write_txt(variant, angles, vals, cur):
    with open(out(variant, 'txt'), 'w') as fh:
        fh.write(f'l2_vs_emd_variants.py, variant "{variant}". Target p = {base.TRUE_MOM} MeV/c; in-plane rotation.\n')
        n = next(iter(vals.values())).shape[1]
        fh.write({'suw1': 'One noise draw (seed 7), shared by target and hypotheses, 50 DDIM timesteps.\n',
                  'noiseavg': f'{n} noise draws, each shared by target and hypotheses, 50 DDIM timesteps; '
                              'mean of per-draw normalized curves, band 16-84%.\n',
                  'objective': f'Fixed target (seed 7, 50 timesteps); hypotheses: mean over B = {n} independent '
                               'draws, 10 DDIM timesteps; band = 16-84% of the B samples.\n'}[variant])
        fh.write(f"\n{'angle':>7s} " + ' '.join(f'{k:>16s}' for k in cur) + '   (normalized mean)\n')
        for j, a in enumerate(angles):
            fh.write(f'{a:7.2f} ' + ' '.join(f'{cur[k][0][j]:16.4f}' for k in cur) + '\n')
        fh.write('\nSummary:\n')
        far = angles >= 20
        for k, (m, lo, hi) in cur.items():
            ups = [(angles[j], angles[j + 1], m[j + 1] - m[j]) for j in range(len(m) - 1) if m[j + 1] > m[j] + 0.01]
            fh.write(f'  {k:15s} range for angle >= 20: {m[far].min():.3f} - {m[far].max():.3f}; '
                     f'rises > 0.01 toward the truth: {len(ups)}'
                     + (' (' + ', '.join(f'{a0:.1f}->{a1:.1f}: +{d:.3f}' for a0, a1, d in ups[:6]) + ')' if ups else '')
                     + '\n')
        l2 = cur['L2'][0]
        for thr in (0.95, 0.9, 0.5):
            idx = np.where(l2 < thr)[0]
            fh.write(f'  L2 first below {thr:.2f} at {angles[idx[0]]:.1f} deg\n' if len(idx) else f'  L2 never below {thr}\n')


def plot(variant, angles, cur, images, target):
    strip = [('target', target)] + [(f'{a:.0f}°', images[round(float(a), 2)]) for a in base.STRIP_ANGLES]
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=max(im.max() for _, im in strip))
    tint = ListedColormap(['#ffffff00', base.TARGET_TINT])
    fig = plt.figure(figsize=(7.0, 3.1))
    n = len(strip)
    left, right, gap_truth, gap = 0.075, 0.99, 0.022, 0.006
    w = (right - left - gap_truth - (n - 2) * gap) / n
    top, h_img = 0.90, w * 7.0 / 3.1
    xs = [left] + [left + w + gap_truth + i * (w + gap) for i in range(n - 1)]
    for x0, (lab, im) in zip(xs, strip):
        ax = fig.add_axes([x0, top - h_img, w, h_img])
        if lab != 'target':
            ax.imshow((target > 0).astype(float), cmap=tint, vmin=0, vmax=1, interpolation='nearest')
        ax.imshow(np.ma.masked_equal(im, 0), cmap=base.TRACK_CMAP, norm=norm, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(base.INK if lab == 'target' else base.GRID); s.set_linewidth(0.8)
        ax.set_title(lab, fontsize=7.5, color=base.INK, pad=2.5, fontweight='bold' if lab == 'target' else 'normal')
    c1, c9 = xs[1] + w / 2, xs[-1] + w / 2
    slope = (base.STRIP_ANGLES[-1] - base.STRIP_ANGLES[0]) / (c9 - c1)
    ax_l, ax_r = xs[1], xs[-1] + w
    ax = fig.add_axes([ax_l, 0.13, ax_r - ax_l, top - h_img - 0.13 - 0.085])
    ax.set_xlim(base.STRIP_ANGLES[0] + (ax_l - c1) * slope, base.STRIP_ANGLES[0] + (ax_r - c1) * slope)
    ax.grid(True, color=base.GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    on = np.isin(np.round(angles, 2), np.round(base.STRIP_ANGLES, 2))
    for k, col, mk, lab in SERIES:
        m, lo, hi = cur[k]
        if variant != 'suw1':
            ax.fill_between(angles, lo, hi, color=col, alpha=0.13, lw=0, zorder=2)
        ax.plot(angles, m, color=col, lw=1.4, zorder=3, label=lab, ls='--' if k == 'SW1' else '-')
        ax.plot(angles[on], m[on], ls='none', marker=mk, ms=3.8, color=col, mec='white', mew=0.7, zorder=4)
    ax.legend(loc='lower left', fontsize=7, frameon=False, ncol=2, handlelength=1.6)
    ax.set_ylim(-0.04, 1.15 if variant == 'suw1' else None)
    ax.set_xlabel('in-plane angle between hypothesis and truth (degrees)')
    ax.set_ylabel('loss / loss at 180°')
    ax.set_xticks([180, 150, 120, 90, 60, 30, 0])
    fig.savefig(out(variant, 'pdf'))
    fig.savefig(out(variant, 'png'), dpi=200)
    if variant == PAPER_VARIANT:                # the version in the draft (Zev, 2026-12-14)
        fig.savefig(PAPER_PDF)
        print('saved', PAPER_PDF)
    print('saved', out(variant, 'png'), out(variant, 'txt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=['suw1', 'noiseavg', 'objective'])
    ap.add_argument('--n', type=int, default=16, help='noise draws (noiseavg)')
    ap.add_argument('--B', type=int, default=32, help='samples per hypothesis (objective)')
    ap.add_argument('--replot', action='store_true')
    a = ap.parse_args()
    if a.variant != 'suw1' and not a.replot:
        run_gpu(a.variant, a.n, a.B)
    angles, vals, images, target = load(a.variant)
    cur = curves(a.variant, angles, vals)
    write_txt(a.variant, angles, vals, cur)
    plot(a.variant, angles, cur, images, target)


if __name__ == '__main__':
    main()
