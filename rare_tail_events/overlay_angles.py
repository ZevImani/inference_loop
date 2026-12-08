#!/usr/bin/env python3
"""
overlay_angles.py — Overlay angle histograms from multiple line_kinked_ldm_gen.py runs.

Each positional argument is either:
  - a directory containing angles.npy  (output dir from line_kinked_ldm_gen.py)
  - a direct path to an angles.npy file

If a directory also contains true_angle.npy the true-event line is drawn
automatically (taken from the first directory that has one, or overridden
with --true_angle).

The first path is treated as the "pure" baseline and drawn in black.
All subsequent paths are coloured with a gradient from --cmap.

Usage:
    python overlay_angles.py plots/kinked_0_pure/ plots/kinked_0_renoise_0p50/
    python overlay_angles.py plots/kinked_0_pure/ plots/kinked_1_pure/ \\
        --labels "event 0" "event 1"
    python overlay_angles.py dir1/ dir2/ --out my_overlay.png --n_bins 25 --xlim 100 175
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(
        description='Overlay angle histograms from multiple generation runs',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('paths', nargs='+',
                   help='Directories (containing angles.npy) or direct .npy file paths')
    p.add_argument('--labels', nargs='+', default=None,
                   help='Legend label for each path (default: directory/file name)')
    p.add_argument('--n_bins', type=int, default=30,
                   help='Number of histogram bins')
    p.add_argument('--xlim', type=float, nargs=2, default=None,
                   metavar=('XMIN', 'XMAX'),
                   help='x-axis limits and bin range in degrees (e.g. --xlim 100 175)')
    p.add_argument('--cmap', type=str, default='plasma',
                   help='Matplotlib colormap for the renoised series (default: plasma)')
    p.add_argument('--true_angle', type=float, default=None,
                   help='Override true-event angle (deg) for the reference line; '
                        'auto-loaded from true_angle.npy when omitted')
    p.add_argument('--no_true_angle', action='store_true', default=False,
                   help='Suppress the true-event reference line even if true_angle.npy exists')
    p.add_argument('--out', type=str, default='plot_angle_overlay.png',
                   help='Output file path')
    return p.parse_args()


def resolve_angles_path(path):
    """Return (angles_path, true_angle_path) for a given directory or .npy path."""
    if path.endswith('.npy'):
        d = os.path.dirname(path) or '.'
        return path, os.path.join(d, 'true_angle.npy')
    return os.path.join(path, 'angles.npy'), os.path.join(path, 'true_angle.npy')


def default_label(path):
    if path.endswith('.npy'):
        return os.path.splitext(os.path.basename(path))[0]
    return os.path.basename(os.path.normpath(path))


def main():
    args = parse_args()

    if args.labels and len(args.labels) != len(args.paths):
        print(f'[error] --labels has {len(args.labels)} entries but {len(args.paths)} paths given',
              file=sys.stderr)
        sys.exit(1)

    # Load all angle arrays
    all_angles = []
    labels     = []
    for i, path in enumerate(args.paths):
        angles_path, _ = resolve_angles_path(path)
        if not os.path.exists(angles_path):
            print(f'[error] angles.npy not found: {angles_path}', file=sys.stderr)
            sys.exit(1)
        angles = np.load(angles_path)
        all_angles.append(angles)
        labels.append(args.labels[i] if args.labels else default_label(path))
        print(f'  loaded {len(angles)} angles from {angles_path}')

    # Resolve true angle
    true_angle = None
    if not args.no_true_angle:
        if args.true_angle is not None:
            true_angle = args.true_angle
        else:
            for path in args.paths:
                _, true_angle_path = resolve_angles_path(path)
                if os.path.exists(true_angle_path):
                    true_angle = float(np.load(true_angle_path))
                    print(f'  true angle {true_angle:.2f} deg loaded from {true_angle_path}')
                    break

    # Bin edges: use xlim range if given, otherwise data range
    if args.xlim:
        xmin, xmax = args.xlim
    else:
        all_vals = np.concatenate(all_angles)
        xmin, xmax = all_vals.min(), all_vals.max()
    bin_edges = np.linspace(xmin, xmax, args.n_bins + 1)

    # Colors: default blue for a single series, gradient from cmap for multiple
    n = len(all_angles)
    if n == 1:
        colors = ['steelblue']
    else:
        cmap = plt.get_cmap(args.cmap)
        colors = [cmap(0.9 - 0.75 * i / max(n - 1, 1)) for i in range(n)]

    fig, ax = plt.subplots()
    for angles, label, color in zip(all_angles, labels, colors):
        ax.hist(angles, bins=bin_edges, histtype='step', linewidth=1.5,
                color=color, label=f'{label}')

    if true_angle is not None:
        ax.axvline(true_angle, color='red', linestyle='--', linewidth=1.5,
                   label=f'true event ({true_angle:.2f}°)')

    if args.xlim:
        ax.set_xlim(xmin, xmax)

    ax.set_xlabel('Angle (degrees)')
    ax.set_ylabel('Number of events')
    ax.set_title('Track Angle — overlay')
    ax.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
