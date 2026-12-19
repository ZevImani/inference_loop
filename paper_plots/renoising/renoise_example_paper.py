"""
renoise_example_paper.py: paper figure `fig:renoise_example` (a kinked track renoised at increasing noise fraction f).

What it shows
    Kinked proton event 18 of datasets/kinked_tracks/kinked_tracks (kink 39.6 deg, p = (-365, -159, 158) MeV/c;
    the event of fig:renoise_kinked). Its image (cut at 0.05 MeV, as the fit's target) is encoded to the LDM
    latent, noised to t* = f (T - 1) and denoised at the true momentum with the fit's sampler: the gradient-path
    DDIM with n = 10 and the shortened chain of Eq. (renoise_steps) (n_min = 2), exactly as renoising in
    protoninfer/optimize.py. Top: the target and N_SHOW samples at each f in F_SHOW, the same noise in each row,
    drawn over a faint copy of the target, with each sample's kink angle. Bottom: fraction of B samples that
    keep the kink (two-segment kink angle >= KINK_MIN deg with the kink within KINK_DIST px of the target's),
    on a grid of f, with binomial errors; the dotted line marks f_min = 0.4 of the final schedule.
    At f = 1 the sample is an ordinary draw from noise at the true momentum.

Inputs: datasets/kinked_tracks/kinked_tracks/kinked512{,_mom}.npy; the proton LDM (GPU mode only).

Run from the repo root:
    python paper_plots/renoising/renoise_example_paper.py            # GPU: ~1 min of sampling + model load
    python paper_plots/renoising/renoise_example_paper.py --replot   # CPU, from the cache (< 30 s)
Outputs
    paper/images/plot_renoise_example_paper.pdf
    paper_plots/renoising/plot_renoise_example_paper.png
    paper_plots/renoising/plot_renoise_example_paper.txt   (every plotted number)
    paper_plots/renoising/renoise_example_paper_cache.npz  (samples, for --replot)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, ListedColormap, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'latent-diffusion'))
sys.path.insert(0, os.path.join(ROOT, 'datasets', 'kinked_tracks', 'val_kinked_tracks'))
from make_kinked_dataset import compute_track_stats  # noqa: E402

OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_renoise_example_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_renoise_example_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_renoise_example_paper.txt')
CACHE = os.path.join(HERE, 'renoise_example_paper_cache.npz')
DATA = os.path.join(ROOT, 'datasets', 'kinked_tracks', 'kinked_tracks')

EVENT = 18
TARGET_CUT = 0.05           # MeV, inference.target_threshold
F_GRID = np.round(np.arange(0.1, 1.001, 0.1), 2)
F_SHOW = (0.1, 0.3, 0.5, 0.8, 1.0)
F_MIN = 0.4                 # end of the final step schedule
B = 64                      # samples per f (same noise seed for every f)
N_SHOW = 3
SEED = 0
DDIM_N, DDIM_NMIN = 10, 2   # sampling.ddim_steps_gradient, renoise.min_steps
KINK_MIN, KINK_DIST = 20.0, 4.0
SHOW_FULL = True            # panels show the full 64 x 64 image, vertex at the center (Zev, 2026-12-18; was a
FULL = (slice(0, 64), slice(0, 64))   # crop of >= 34 px around the track, crop_box())

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
TARGET_TINT = '#d6d5cc'
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#8c8c86', '#000000'])

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def load_target():
    img = np.load(os.path.join(DATA, 'kinked512.npy'), mmap_mode='r')[EVENT].astype(np.float32)
    img = img * (img >= TARGET_CUT)
    mom = np.load(os.path.join(DATA, 'kinked512_mom.npy'))[EVENT].astype(np.float64)
    return img, mom


def run_gpu():
    import torch
    from protoninfer.model import load_ldm, DifferentiableLDMGenerator
    from protoninfer.optimize import _renoise_ddim_steps
    if not torch.cuda.is_available():
        sys.exit('needs a GPU (run on a compute node), or use --replot')
    device = 'cuda'
    target, mom = load_target()
    ldm = load_ldm(device)
    gen = DifferentiableLDMGenerator(ldm, device=device, ddim_steps_standard=50, ddim_steps_gradient=DDIM_N)
    t_max = ldm.num_timesteps - 1
    mom_norm = torch.tensor(mom[None], dtype=torch.float32, device=device) / gen.particle.mom_scale
    with torch.no_grad():
        x = torch.tensor(target, device=device).reshape(1, 1, 64, 64)
        z_clean = ldm.get_first_stage_encoding(ldm.encode_first_stage(x))
        recon = ldm.decode_first_stage(z_clean).squeeze().float()
        recon = (recon * (recon >= gen.particle.pixel_threshold)).cpu().numpy()
        samples, t_used, n_used = [], [], []
        for f in F_GRID:
            t = max(1, int(f * t_max))                       # as optimize.py
            n = _renoise_ddim_steps(t, t_max, DDIM_N, DDIM_NMIN)
            torch.manual_seed(SEED)                          # same noise for every f
            imgs = gen._generate_with_gradients(mom_norm, batch_size=B, z_clean=z_clean, t_renoise=t,
                                                renoise_steps=n)
            samples.append(imgs.float().cpu().numpy()); t_used.append(t); n_used.append(n)
            print(f"f = {f:.1f}: t* = {t}, {n} DDIM steps", flush=True)
    np.savez_compressed(CACHE, f=F_GRID, t=np.array(t_used), n_steps=np.array(n_used),
                        samples=np.stack(samples).astype(np.float32), target=target, mom=mom, recon=recon,
                        seed=SEED, event=EVENT)


def kink_stats(img):
    s = compute_track_stats(np.asarray(img, float))
    if s is None:
        return np.nan, np.nan, np.nan
    return float(s[0]), float(s[1]), float(s[2])


def crop_box(target, margin=5, min_size=34):
    ys, xs = np.nonzero(target > 0)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    size = int(max(min_size, ys.max() - ys.min() + 2 * margin, xs.max() - xs.min() + 2 * margin))
    y0 = int(np.clip(round(cy - size / 2), 0, 64 - size)); x0 = int(np.clip(round(cx - size / 2), 0, 64 - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def draw(ax, img, target, norm, box, is_target=False):
    if not is_target:
        ax.imshow((target[box] > 0).astype(float), cmap=ListedColormap(['#ffffff00', TARGET_TINT]),
                  vmin=0, vmax=1, interpolation='nearest')
    ax.imshow(np.ma.masked_less_equal(img[box], 0), cmap=TRACK_CMAP, norm=norm, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK if is_target else GRID); s.set_linewidth(0.8)


def plot():
    z = np.load(CACHE)
    fgrid, samples, target, mom = z['f'], z['samples'], z['target'], z['mom']
    k_t, r_t, c_t = kink_stats(target)
    stats = np.array([[kink_stats(im) for im in samples[i]] for i in range(len(fgrid))])   # (f, B, 3)
    ang, dist = stats[..., 0], np.hypot(stats[..., 1] - r_t, stats[..., 2] - c_t)
    kept = (ang >= KINK_MIN) & (dist <= KINK_DIST)
    anyk = ang >= KINK_MIN
    frac = kept.mean(1); err = np.sqrt(frac * (1 - frac) / B)

    box = FULL if SHOW_FULL else crop_box(target)
    show = [int(np.argmin(np.abs(fgrid - f))) for f in F_SHOW]
    vmax = max(target.max(), max(samples[i, :N_SHOW].max() for i in show))
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)

    W = 3.4
    n = len(F_SHOW)
    x0, gap, gap_t = 0.05, 0.035, 0.10
    w = (W - x0 - 0.03 - gap_t - (n - 1) * gap) / (n + 1)
    rowh = w + 0.12
    H_img = 0.20 + N_SHOW * rowh
    H_curve, b_curve = 0.95, 0.33
    H = H_img + 0.14 + H_curve + b_curve
    fig = plt.figure(figsize=(W, H))

    def add(x, y, ww, hh):
        return fig.add_axes([x / W, y / H, ww / W, hh / H])

    def kink_label(ax, k):
        ax.text(0.5, -0.03, '–' if np.isnan(k) else f'{k:.0f}°', transform=ax.transAxes, ha='center', va='top',
                fontsize=6, color=INK2)

    y_rows = [H - 0.20 - w - r * rowh for r in range(N_SHOW)]
    ax = add(x0, (y_rows[0] + y_rows[-1]) / 2, w, w)
    draw(ax, target, target, norm, box, is_target=True); kink_label(ax, k_t)
    ax.set_title('target', fontsize=7.5, color=INK, pad=2, fontweight='bold')
    xs = [x0 + w + gap_t + c * (w + gap) for c in range(n)]
    for c, i in enumerate(show):
        for r in range(N_SHOW):
            ax = add(xs[c], y_rows[r], w, w)
            draw(ax, samples[i, r], target, norm, box)
            kink_label(ax, ang[i, r])
            if r == 0:
                ax.set_title(f'$f = {fgrid[i]:g}$', fontsize=7, color=INK, pad=1.5)

    ax = add(0.47, b_curve, W - 0.47 - 0.08, H_curve)
    ax.axvline(F_MIN, color=INK2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.text(F_MIN + 0.015, 0.97, r'$f_{\min}$', transform=ax.get_xaxis_transform(), ha='left', va='top',
            fontsize=7, color=INK2)
    ax.errorbar(fgrid, frac, yerr=err, color=BLUE, lw=1.4, marker='o', ms=3.5, mec='white', mew=0.6,
                capsize=0, elinewidth=0.8, zorder=3)
    ax.set_xlim(0.05, 1.03); ax.set_ylim(0, 1.03)
    ax.set_xticks(np.arange(0.1, 1.01, 0.1)); ax.set_xticklabels([f'{v:g}' for v in np.round(np.arange(0.1, 1.01, 0.1), 1)])
    ax.set_xlabel(r'noise fraction $f$', labelpad=1.5)
    ax.set_ylabel('fraction kink kept')
    ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)

    with open(OUT_TXT, 'w') as fh:
        fh.write(f"Kinked track renoised at noise fraction f and denoised at its true momentum "
                 f"(renoise_example_paper.py).\nSource: {os.path.relpath(CACHE, ROOT)}; event {int(z['event'])} of "
                 f"datasets/kinked_tracks/kinked_tracks, p = ({mom[0]:.1f}, {mom[1]:.1f}, {mom[2]:.1f}) MeV/c; target "
                 f"cut at {TARGET_CUT} MeV; B = {B} samples per f, seed {int(z['seed'])} (same noise for every f); "
                 f"gradient-path DDIM, n = {DDIM_N}, n_min = {DDIM_NMIN}.\n")
        fh.write(f"Target kink: {k_t:.1f} deg at (row, col) = ({r_t:.1f}, {c_t:.1f}). Autoencoder reconstruction "
                 f"(f -> 0) kink: {kink_stats(z['recon'])[0]:.1f} deg.\n")
        fh.write(f"'kink kept' = kink angle >= {KINK_MIN:g} deg and kink within {KINK_DIST:g} px of the target's; "
                 f"error = binomial sqrt(p(1-p)/B).\n\n")
        fh.write(f"{'f':>5s} {'t*':>4s} {'n':>3s} {'kept':>6s} {'err':>6s} {'any>=20':>8s} {'med angle':>10s} "
                 f"{'no track':>9s}\n")
        for i, f in enumerate(fgrid):
            fh.write(f"{f:5.1f} {int(z['t'][i]):4d} {int(z['n_steps'][i]):3d} {frac[i]:6.3f} {err[i]:6.3f} "
                     f"{anyk[i].mean():8.3f} {np.nanmedian(ang[i]):10.1f} {np.isnan(ang[i]).mean():9.3f}\n")
        fh.write("\nShown samples (rows 0..%d), kink angle (deg):\n" % (N_SHOW - 1))
        for c, i in enumerate(show):
            fh.write(f"  f = {fgrid[i]:.1f}: " + ', '.join(f"{a:.1f}" for a in ang[i, :N_SHOW]) + '\n')
    print(open(OUT_TXT).read())
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


def main():
    if '--replot' not in sys.argv:
        run_gpu()
    plot()


if __name__ == '__main__':
    main()
