#!/usr/bin/env python3
"""
plot_pmag_est_vs_true.py — Compare image-sum pmag estimate to ground-truth |p|.

Iterates over the validation dataset, computes pmag_est = sum(pixels > thr) * energy_scale
for each event, and plots it against true |p| = sqrt(px^2 + py^2 + pz^2).

Outputs
-------
plot_pmag_est_vs_true.png  — scatter + ratio histogram
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_DATASET    = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val'
DEFAULT_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ENERGY_SCALE = 5.15
_BACKGROUND_THR      = 0.05


def pmag_est(img, energy_scale):
    return float(img[img > _BACKGROUND_THR].sum()) * energy_scale


def load_all_batches(dataset_dir, max_batches=None):
    """Load images and momenta from batch_N.npy / batch_mom_N.npy files."""
    batch_files = sorted(
        [f for f in os.listdir(dataset_dir) if f.startswith('batch_') and 'mom' not in f],
        key=lambda f: int(f.split('_')[1].split('.')[0]),
    )
    if max_batches is not None:
        batch_files = batch_files[:max_batches]

    all_imgs  = []
    all_moms  = []
    for bf in batch_files:
        idx      = bf.split('_')[1].split('.')[0]
        mom_file = f'batch_mom_{idx}.npy'
        imgs = np.load(os.path.join(dataset_dir, bf)).astype(np.float32)
        moms = np.load(os.path.join(dataset_dir, mom_file)).astype(np.float32)
        all_imgs.append(imgs)
        all_moms.append(moms)
        print(f'  loaded batch {idx} ({len(imgs)} events)', end='\r', flush=True)

    print()
    return np.concatenate(all_imgs), np.concatenate(all_moms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default=DEFAULT_DATASET,
                        help='Validation dataset directory')
    parser.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR,
                        help='Where to save plots')
    parser.add_argument('--energy_scale', type=float, default=DEFAULT_ENERGY_SCALE,
                        help='MeV per unit pixel sum (default: 3.5)')
    parser.add_argument('--max_batches', type=int, default=24,
                        help='Limit number of batches loaded (default: all)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f'Loading batches from {args.dataset} ...')
    imgs, moms = load_all_batches(args.dataset, max_batches=args.max_batches)
    n_events = len(imgs)
    print(f'Loaded {n_events} events.')

    true_pmag = np.sqrt((moms ** 2).sum(axis=1))

    print('Computing pmag_est ...')
    est = np.array([pmag_est(img, args.energy_scale) for img in imgs])

    # Count low-pmag_est events before dropping outliers so the legend is honest
    n_low_total = int((est < 250).sum())

    # Drop the 10 lowest-est events before any analysis or plotting
    bottom10 = np.argsort(est)[:10]
    keep = np.ones(len(est), dtype=bool)
    keep[bottom10] = False
    imgs, moms, est, true_pmag = imgs[keep], moms[keep], est[keep], true_pmag[keep]
    n_events = len(est)

    ratio = est / true_pmag

    optimal_energy_scale = args.energy_scale / float(np.median(ratio))

    print(f'  energy_scale used    : {args.energy_scale:.3f}')
    print(f'  median ratio         : {np.median(ratio):.3f}')
    print(f'  std(ratio)           : {np.std(ratio):.3f}')
    print(f'  optimal energy_scale : {optimal_energy_scale:.3f}')

    # Best-fit line (unconstrained)
    slope, intercept = np.polyfit(true_pmag, est, 1)

    # Power-law calibration: fit log(true_pmag) = exponent*log(pixel_sum) + log(scale)
    pixel_sums = est / args.energy_scale
    log_fit = np.polyfit(np.log(pixel_sums), np.log(true_pmag), 1)
    pl_exponent = log_fit[0]
    pl_scale    = np.exp(log_fit[1])
    est_pl      = pl_scale * pixel_sums ** pl_exponent

    print(f'\nPower-law fit: pmag = {pl_scale:.4f} * pixel_sum^{pl_exponent:.4f}')
    pl_ratio = est_pl / true_pmag
    print(f'  median ratio (power-law) : {np.median(pl_ratio):.3f}')
    print(f'  std(ratio)   (power-law) : {np.std(pl_ratio):.3f}')

    buf = 0.05 * (max(true_pmag.max(), est.max()) - min(true_pmag.min(), est.min()))
    axis_min = min(true_pmag.min(), est.min()) - buf
    axis_max = max(true_pmag.max(), est.max()) + buf
    pmag_range = [axis_min, axis_max]

    low  = est < 250
    high = ~low

    # ── Save low-pmag_est event images ───────────────────────────────────────────
    low_dir = os.path.join(args.output_dir, 'low_pmag_est_events')
    os.makedirs(low_dir, exist_ok=True)
    low_indices = np.where(low)[0]
    print(f'Saving {len(low_indices)} low-pmag_est event images to {low_dir} ...')
    for i in low_indices:
        fig_ev, ax_ev = plt.subplots(figsize=(3, 3), dpi=100)
        ax_ev.imshow(imgs[i], origin='lower', cmap='gray', aspect='equal')
        ax_ev.set_title(f'evt {i}  pmag_est={est[i]:.1f}  |p|={true_pmag[i]:.1f}', fontsize=7)
        ax_ev.axis('off')
        fig_ev.savefig(os.path.join(low_dir, f'plot_evt_{i:05d}.png'),
                       bbox_inches='tight', dpi=100)
        plt.close(fig_ev)
    print(f'  done.')

    # ── Scatter plot ──────────────────────────────────────────────────────────────
    _, ax = plt.subplots(figsize=(6, 5), dpi=150)

    ax.scatter(true_pmag[high], est[high], s=4, alpha=0.3, color='steelblue',
               edgecolors='none', rasterized=True)
    ax.scatter(true_pmag[low], est[low], s=6, alpha=0.6, color='darkorange',
               edgecolors='none', rasterized=True, label=f'pmag_est < 250  (N={n_low_total})')
    ax.plot(pmag_range, pmag_range, 'r--', lw=1.2)
    ax.scatter([], [], s=0, label=f'fit: slope={slope:.3f}, intercept={intercept:.1f}')
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_xlabel('True |p|  [MeV/c]', fontsize=11)
    ax.set_ylabel('pmag_est  [MeV/c]', fontsize=11)
    ax.set_title(f'pmag_est vs true |p|  (energy_scale={args.energy_scale})', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(args.output_dir, 'plot_pmag_est_vs_true.png')
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f'Saved → {out_path}')

    print(f'\nTo make median(ratio)=1, set energy_scale ≈ {optimal_energy_scale:.3f}')

    # ── Power-law scatter plot ────────────────────────────────────────────────────
    pl_low  = est_pl < 250
    pl_high = ~pl_low

    buf_pl   = 0.05 * (max(true_pmag.max(), est_pl.max()) - min(true_pmag.min(), est_pl.min()))
    pl_min   = min(true_pmag.min(), est_pl.min()) - buf_pl
    pl_max   = max(true_pmag.max(), est_pl.max()) + buf_pl
    pl_range = [pl_min, pl_max]

    pl_slope, pl_intercept = np.polyfit(true_pmag, est_pl, 1)

    _, ax2 = plt.subplots(figsize=(6, 5), dpi=150)
    ax2.scatter(true_pmag[pl_high], est_pl[pl_high], s=4, alpha=0.3, color='steelblue',
                edgecolors='none', rasterized=True)
    ax2.scatter(true_pmag[pl_low], est_pl[pl_low], s=6, alpha=0.6, color='darkorange',
                edgecolors='none', rasterized=True, label=f'pmag_est < 250  (N={n_low_total})')
    ax2.plot(pl_range, pl_range, 'r--', lw=1.2)
    ax2.scatter([], [], s=0, label=f'fit: slope={pl_slope:.3f}, intercept={pl_intercept:.1f}')
    ax2.scatter([], [], s=0,
                label=f'power law: scale={pl_scale:.3f}, exp={pl_exponent:.3f}')
    ax2.set_xlim(pl_min, pl_max)
    ax2.set_ylim(pl_min, pl_max)
    ax2.set_xlabel('True |p|  [MeV/c]', fontsize=11)
    ax2.set_ylabel('pmag_est (power-law)  [MeV/c]', fontsize=11)
    ax2.set_title('Power-law calibrated pmag_est vs true |p|', fontsize=11)
    ax2.legend(fontsize=8, loc='upper left')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    pl_path = os.path.join(args.output_dir, 'plot_pmag_est_powerlaw.png')
    plt.savefig(pl_path, bbox_inches='tight')
    plt.close()
    print(f'Saved → {pl_path}')


if __name__ == '__main__':
    main()
