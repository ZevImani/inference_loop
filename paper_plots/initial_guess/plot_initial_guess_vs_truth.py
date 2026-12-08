#!/usr/bin/env python3
"""
Plot initial guess vs truth momentum for each initial-guess method,
in the same 1x4 scatter format as plot_recovered_vs_truth.png from run_test.py.

Method:
  hull_pmag — convex hull (px, py) + power-law |p| estimate for pz

Output:
  plot_initial_guess_vs_truth_hull_pmag.png
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, INFERENCE_DIR)

from helper_inference import convex_hull_initial_guess

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_DATASET = (
    '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets'
    '/edep_protons64_v2/edep_val'
)


def _count_batches(dataset_dir):
    return sum(
        1 for f in os.listdir(dataset_dir)
        if f.startswith('batch_') and not f.startswith('batch_mom_') and f.endswith('.npy')
    )


# ── Data loading ──────────────────────────────────────────────────────────────

def load_validation_events(dataset_dir, n_batches):
    events = []
    for b_idx in range(n_batches):
        img_batch = np.load(os.path.join(dataset_dir, f'batch_{b_idx}.npy'))
        mom_batch = np.load(os.path.join(dataset_dir, f'batch_mom_{b_idx}.npy'))
        for e_idx in range(len(img_batch)):
            raw_img       = img_batch[e_idx].astype(np.float32)
            true_momentum = tuple(float(v) for v in mom_batch[e_idx])
            events.append((raw_img, true_momentum))
    return events


# ── Initial-guess computation ─────────────────────────────────────────────────

def compute_hull_guesses(events, use_pmag, momentum_scale=None):
    """Returns only events where the hull succeeds (no random fallback)."""
    guesses, truths = [], []
    n_failed = 0

    for img, true_mom in events:
        result = convex_hull_initial_guess(img, n_tracks=1, use_pmag_estimate=use_pmag,
                                           momentum_scale=momentum_scale)
        if result is None:
            n_failed += 1
            continue
        guesses.append(result[0])
        truths.append(true_mom)

    frac = n_failed / len(events) * 100
    print(f'  Hull failed (skipped): {n_failed}/{len(events)} ({frac:.1f}%)')
    return np.array(guesses, dtype=np.float32), np.array(truths, dtype=np.float32)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_initial_vs_truth(guess_mom, truth_mom, suptitle, out_path, abs_ref_panels=()):
    """
    abs_ref_panels: indices of panels where the reference line should be y = |x|
    instead of y = x (used for pz when the guess is constrained to be non-negative).
    """
    mag_guess = np.linalg.norm(guess_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)

    cols   = [truth_mom[:, 0], truth_mom[:, 1], truth_mom[:, 2], mag_truth]
    rows   = [guess_mom[:, 0], guess_mom[:, 1], guess_mom[:, 2], mag_guess]
    labels = [r'$p_x$', r'$p_y$', r'$p_z$', r'$|\mathbf{p}|$']

    n_pz_near_zero = int((guess_mom[:, 2] < 10).sum())

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (ax, xdata, ydata, lbl) in enumerate(zip(axes, cols, rows, labels)):
        ax.scatter(xdata, ydata, s=20, alpha=0.5, rasterized=True)
        if i == 2:
            ax.legend([f'pz < 10: {n_pz_near_zero}'], fontsize=9, loc='upper left')
        if i in abs_ref_panels:
            xs = np.linspace(xdata.min(), xdata.max(), 300)
            ax.plot(xs, np.abs(xs), 'r--', lw=1.2)
        else:
            lo = min(xdata.min(), ydata.min())
            hi = max(xdata.max(), ydata.max())
            ax.plot([lo, hi], [lo, hi], 'r--', lw=1.2)
        corr = np.corrcoef(xdata, ydata)[0, 1] if len(xdata) > 1 else float('nan')
        ax.set_xlabel(f'Truth {lbl}  [MeV]', fontsize=11)
        ax.set_ylabel(f'Initial guess {lbl}  [MeV]', fontsize=11)
        ax.set_title(f'r = {corr:.3f}', fontsize=12)
        ax.grid(True, alpha=0.3)

    fig.suptitle(suptitle, y=1.01, fontsize=14)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Plot initial guess vs truth for each initialisation method.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATASET,
                        help='Path to validation dataset directory')
    parser.add_argument('--n_batches', type=int, default=None,
                        help='Number of batches to load (default: all batches in dataset)')
    parser.add_argument('--out_dir', type=str, default=SCRIPT_DIR,
                        help='Directory to write output PNGs')
    parser.add_argument('--momentum_scale', type=float, default=None,
                        help='Single hull momentum scale in MeV/pixel; overrides sweep')
    parser.add_argument('--scale_min', type=float, default=15.0,
                        help='Sweep start scale in MeV/pixel')
    parser.add_argument('--scale_max', type=float, default=20.0,
                        help='Sweep end scale in MeV/pixel (inclusive)')
    parser.add_argument('--scale_step', type=float, default=0.5,
                        help='Sweep increment in MeV/pixel')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.momentum_scale is not None:
        scales = [args.momentum_scale]
    else:
        n_steps = round((args.scale_max - args.scale_min) / args.scale_step)
        scales  = [args.scale_min + i * args.scale_step for i in range(n_steps + 1)]

    n_batches = args.n_batches if args.n_batches is not None else _count_batches(args.dataset)
    print(f'Loading {n_batches} batches from {args.dataset}')
    events = load_validation_events(args.dataset, n_batches)
    print(f'Loaded {len(events)} events.\n')

    for scale in scales:
        print(f'--- scale={scale} MeV/px ---')
        guess_mom, truth_mom = compute_hull_guesses(events, use_pmag=True, momentum_scale=scale)
        out_path = os.path.join(args.out_dir, f'init_vs_true_hull_pmag_scale{scale}.png')
        title    = f'Convex hull initial guess  (pmag estimate)  [{scale} MeV/px]'
        plot_initial_vs_truth(guess_mom, truth_mom, title, out_path, abs_ref_panels=(2,))
        print()


if __name__ == '__main__':
    main()
