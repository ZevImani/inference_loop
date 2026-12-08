#!/usr/bin/env python3
"""
plot_edepsim_kinked.py — Aggregate plots for an edep-sim re-simulation of a single
line-kinked event (N images at a fixed momentum).

Produces the same plots as line_kinked_ldm_gen.py so the edep-sim spread can be
compared directly against the LDM pure / renoise passes:
    plot_true_image.png, plot_aggregate.png, plot_whitened.png,
    plot_hit_count.png, plot_length.png, plot_angle.png  (+ angles.npy, true_angle.npy)

Usage:
    python plot_edepsim_kinked.py --event_idx 8 \
        --images /n/home11/zimani/edep-sim/nutufts_edep_sim/simpledet/test/output_data/line_kinked_8/merged_512.npy
"""

import argparse
import os
import numpy as np

from line_kinked_ldm_gen import (
    SCRIPT_DIR, INFERENCE_DIR, analyse_images, analyse_event, plot_true_image, save_plots,
)

DEFAULT_DATASET = os.path.join(
    INFERENCE_DIR, 'datasets', 'kinked_tracks', 'line_kinked_old', 'line_kinked_tracks_64.npz'
)


def parse_args():
    p = argparse.ArgumentParser(
        description='Aggregate plots for edep-sim re-simulated kinked event',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--images', type=str, required=True,
                   help='Path to merged_N.npy (N, 64, 64); merged_mom_N.npy is read alongside')
    p.add_argument('--event_idx', type=int, default=8,
                   help='Index of the source event in --dataset_path (for the true image/angle)')
    p.add_argument('--dataset_path', type=str, default=DEFAULT_DATASET,
                   help='Line-kinked .npz holding the source event')
    p.add_argument('--n_bins', type=int, default=30)
    p.add_argument('--outdir', type=str, default=None,
                   help='Output directory (default: plots/kinked_<idx>_edepsim)')
    return p.parse_args()


def main():
    args = parse_args()

    images = np.load(args.images).astype(np.float32)
    mom_path = args.images.replace('merged_', 'merged_mom_')
    moms = np.load(mom_path)
    px, py, pz = moms[0]
    mom_label = f'px={px:.1f}, py={py:.1f}, pz={pz:.1f} MeV/c'
    print(f'Loaded {len(images)} edep-sim images from {args.images}  ({mom_label})')

    data = np.load(args.dataset_path)
    true_img = data['images'][args.event_idx].astype(np.float32)
    true_mom = data['momenta'][args.event_idx]
    if not np.allclose(true_mom, moms[0], atol=1.0):
        print(f'[warn] source event momentum {true_mom} differs from edep-sim momentum {moms[0]}')
    _, _, true_rad_angle, _, _ = analyse_event(None, true_img.copy())
    true_angle = np.rad2deg(true_rad_angle) if true_rad_angle is not None else None
    if true_angle is not None:
        print(f'True event angle: {true_angle:.2f} deg')

    outdir = args.outdir or os.path.join(SCRIPT_DIR, 'plots', f'kinked_{args.event_idx}_edepsim')
    os.makedirs(outdir, exist_ok=True)
    plot_true_image(true_img, mom_label, os.path.join(outdir, 'plot_true_image.png'))

    lengths, angles, sum_img, white_img = analyse_images(images)
    print(f'Analysed {len(lengths)}/{len(images)} images successfully.')
    save_plots(lengths, angles, sum_img, white_img,
               outdir, mom_label, 'edep-sim', args.n_bins, true_angle=true_angle)
    print(f'  Length: mean={lengths.mean():.2f}  std={lengths.std():.2f}  '
          f'[{lengths.min():.2f}, {lengths.max():.2f}] px')
    print(f'  Angle:  mean={angles.mean():.2f}  std={angles.std():.2f}  '
          f'[{angles.min():.2f}, {angles.max():.2f}] deg')


if __name__ == '__main__':
    main()
