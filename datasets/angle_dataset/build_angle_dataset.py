#!/usr/bin/env python3
"""
build_angle_dataset.py

Creates a dual-track dataset from the single-track validation set.
Each event's PCA direction is extracted via Proton64_Analysis.
Events are then paired to span target separation angles from 0-90 degrees.
Output format matches angle_separated_pairs_with_emd.npy so angle_sweep.py
can consume it directly via --pairs-path.

Usage:
    cd /n/home11/zimani/inference_loop
    python angle_test/build_angle_dataset.py
    python angle_test/build_angle_dataset.py --max-batches 50 --pairs-per-bin 8
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import os
import sys
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(INFERENCE_DIR, 'Proton64_Analysis'))

from single_proton64_analysis import analyse_event

SINGLE_TRACK_DATASET = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
DEFAULT_OUTPUT       = os.path.join(SCRIPT_DIR, "angle_pairs_val.npy")

# Separation bins: 0-90° in 1° steps
ANGLE_BINS = np.arange(0, 46, 1, dtype=float)
BIN_TOL    = 0.5   # ± degrees around each target separation


MIN_TRACK_LENGTH = 10  # pixels


def angle_separation(a1_deg, a2_deg):
    """
    Opening angle between two directed track axes (degrees), result in [0, 180].
    Both angles must be oriented (pointing from vertex toward tip), as returned
    by analyse_event.  Using % 180 here would wrongly map anti-parallel tracks
    (180° apart) to 0°.
    """
    diff = abs(a1_deg - a2_deg) % 360
    return 360.0 - diff if diff > 180.0 else diff


def load_events(max_batches=None):
    """
    Load images + momenta from the val dataset and extract PCA angles.
    The reco model is not needed here — we only need the PCA direction,
    so analyse_event is called with reco_model=None (proj_scale=1.0).
    """
    events = []
    batch_idx = 0

    # Count available batches first so tqdm can show a total
    print(f"Reading from {SINGLE_TRACK_DATASET}")
    n_batches = 0
    while os.path.exists(os.path.join(SINGLE_TRACK_DATASET, f"batch_{n_batches}.npy")):
        n_batches += 1
    if max_batches is not None:
        n_batches = min(n_batches, max_batches)

    with tqdm(total=n_batches, unit='batch', desc='Loading events') as pbar:
        while batch_idx < n_batches:
            img_path = os.path.join(SINGLE_TRACK_DATASET, f"batch_{batch_idx}.npy")
            mom_path = os.path.join(SINGLE_TRACK_DATASET, f"batch_mom_{batch_idx}.npy")

            img_batch = np.load(img_path)
            mom_batch = np.load(mom_path)

            for img, mom in zip(img_batch, mom_batch):
                length, width, rad_angle, _, _ = analyse_event(None, img.copy())
                if rad_angle is None or length < MIN_TRACK_LENGTH:
                    continue
                events.append({
                    'image':    img.astype(np.float32),
                    'momentum': mom.astype(np.float32),
                    'angle':    float(np.rad2deg(rad_angle)),
                })

            batch_idx += 1
            pbar.update(1)
            pbar.set_postfix(valid=len(events))

    print(f"Finished: {batch_idx} batches → {len(events)} valid events")
    return events


def build_pairs(events, pairs_per_bin, seed):
    """
    For each target separation angle, find `pairs_per_bin` event pairs
    whose PCA opening angle falls within BIN_TOL of the target.
    Each event is used at most once across all bins to keep pairs independent.
    """
    rng = np.random.default_rng(seed)
    angles = np.array([e['angle'] for e in events])
    n = len(events)

    # Precompute all pairwise separations is O(n^2) — too large for 25k events.
    # Instead, for each target bin, shuffle candidates and greedily pair.
    used_globally = set()
    pairs = []

    with tqdm(total=len(ANGLE_BINS) * pairs_per_bin, unit='pair', desc='Building pairs') as pbar:
        for target_sep in ANGLE_BINS:
            found = 0
            used_this_bin = set()

            order = rng.permutation(n)

            for i in order:
                if found >= pairs_per_bin:
                    break
                if i in used_globally or i in used_this_bin:
                    continue

                ai = angles[i]
                candidates = []
                for j in order:
                    if j == i or j in used_globally or j in used_this_bin:
                        continue
                    sep = angle_separation(ai, angles[j])
                    if abs(sep - target_sep) <= BIN_TOL:
                        candidates.append((j, sep))

                if not candidates:
                    continue

                j, actual_sep = min(candidates, key=lambda x: abs(x[1] - target_sep))
                used_this_bin.add(i)
                used_this_bin.add(j)

                pairs.append({
                    'event1':     events[i],
                    'event2':     events[j],
                    'separation': actual_sep,
                    'sum_image':  (events[i]['image'] + events[j]['image']).astype(np.float32),
                })
                found += 1
                pbar.update(1)
                pbar.set_postfix(bin=f'{target_sep:.0f}°', found=found)

            used_globally.update(used_this_bin)
            # Advance pbar to the bin boundary even if we fell short
            shortfall = pairs_per_bin - found
            if shortfall:
                pbar.update(shortfall)

    return pairs


def save_small_angle_validation(pairs, out_path, n=16, max_sep=5.0):
    """
    Save a grid of small-angle pairs for visual validation.
    Each row: track 1 | track 2 | sum image, annotated with PCA angles and separation.
    """
    small = [p for p in pairs if p['separation'] <= max_sep]
    small = sorted(small, key=lambda p: p['separation'])[:n]

    if not small:
        print(f"No pairs with separation ≤ {max_sep}° — skipping validation plot.")
        return

    ncols = 3
    nrows = len(small)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.8, nrows * 2.8))
    if nrows == 1:
        axes = [axes]

    col_titles = ['Track 1', 'Track 2', 'Sum']
    for col, title in enumerate(col_titles):
        axes[0][col].set_title(title, fontsize=11, fontweight='bold')

    for row, pair in enumerate(small):
        images = [pair['event1']['image'], pair['event2']['image'], pair['sum_image']]
        a1 = pair['event1']['angle']
        a2 = pair['event2']['angle']
        sep = pair['separation']

        for col, img in enumerate(images):
            ax = axes[row][col]
            ax.imshow(img, origin='lower', cmap='gray', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])

        # Angle annotations on individual tracks
        axes[row][0].text(0.04, 0.04, f'{a1:.1f}°', transform=axes[row][0].transAxes,
                          fontsize=8, color='cyan', va='bottom',
                          bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.5))
        axes[row][1].text(0.04, 0.04, f'{a2:.1f}°', transform=axes[row][1].transAxes,
                          fontsize=8, color='cyan', va='bottom',
                          bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.5))
        axes[row][2].text(0.04, 0.04, f'sep={sep:.1f}°', transform=axes[row][2].transAxes,
                          fontsize=8, color='yellow', va='bottom',
                          bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.5))

    plt.suptitle(f'Small-angle pairs (sep ≤ {max_sep}°) — visual validation', fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"Validation plot saved → {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Build dual-track angle dataset from validation set'
    )
    parser.add_argument('--max-batches', type=int, default=None,
                        help='Max batches to load from val set (default: all ~200)')
    parser.add_argument('--pairs-per-bin', type=int, default=4,
                        help='Target pairs per 1° separation bin (default: 4)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT,
                        help=f'Output .npy path (default: {DEFAULT_OUTPUT})')
    args = parser.parse_args()

    print("=" * 60)
    print("Building dual-track angle dataset from validation set")
    print(f"  pairs-per-bin : {args.pairs_per_bin}")
    print(f"  max-batches   : {args.max_batches or 'all'}")
    print(f"  seed          : {args.seed}")
    print(f"  output        : {args.output}")
    print("=" * 60)

    events = load_events(max_batches=args.max_batches)

    if len(events) < 2:
        print("Not enough valid events — check dataset path.")
        return

    angle_arr = np.array([e['angle'] for e in events])
    print(f"\nAngle distribution: mean={angle_arr.mean():.1f}°  "
          f"std={angle_arr.std():.1f}°  "
          f"range=[{angle_arr.min():.1f}°, {angle_arr.max():.1f}°]")

    print(f"\nPairing events (bins: 0–45° in 1° steps, tol=±{BIN_TOL}°)...")
    pairs = build_pairs(events, pairs_per_bin=args.pairs_per_bin, seed=args.seed)

    print(f"\nTotal pairs: {len(pairs)}")
    if pairs:
        seps = np.array([p['separation'] for p in pairs])
        print(f"Separation range: {seps.min():.1f}° – {seps.max():.1f}°")

    np.save(args.output, np.array(pairs, dtype=object))
    print(f"\nSaved → {args.output}")
    print("Pass to angle_sweep.py with:  --pairs-path", args.output)

    val_plot = os.path.splitext(args.output)[0] + "_validation.png"
    save_small_angle_validation(pairs, val_plot)


if __name__ == '__main__':
    main()
