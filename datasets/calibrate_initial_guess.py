"""
Calibrate the convex-hull initial guess for one particle's dataset.

Fits the constants that protoninfer/particles.py stores per particle:
  hull_scale         MeV/c per pixel of hull tip length, so |pT| ≈ hull_scale * tip_length
  pmag_pl_scale/exp  |p| ≈ scale * pixel_sum ** exp  (log-log least squares)
and reports how well the hull direction matches the true (px, py) direction
for several pixel thresholds.

    python datasets/calibrate_initial_guess.py --particle electron --n_batches 16
    python datasets/calibrate_initial_guess.py --particle photon --n_batches 16
    python datasets/calibrate_initial_guess.py --particle proton              # reproduce the proton values
"""
import argparse
import os

import numpy as np

from protoninfer.initial_guess import _hull_guess_pixels
from protoninfer.paths import load_paths, resolve_path

DATASET_KEYS = {'proton': 'val', 'electron': 'electron_val', 'photon': 'photon_val'}


def load(dataset_dir, n_batches):
    imgs = np.concatenate([np.load(os.path.join(dataset_dir, f'batch_{b}.npy')) for b in range(n_batches)])
    moms = np.concatenate([np.load(os.path.join(dataset_dir, f'batch_mom_{b}.npy')) for b in range(n_batches)])
    return imgs.astype(np.float32), moms.astype(np.float64)


def hull_stats(imgs, moms, thr):
    """Per event: angle error (deg) between hull and true pT direction, tip length (px), true |pT|."""
    angle_err, tip_len, pt_true = [], [], []
    for img, p in zip(imgs, moms):
        r = _hull_guess_pixels(img, momentum_scale=1.0, threshold=thr)
        if r is None:
            continue
        g = r['guess1'] if np.linalg.norm(r['dir1']) >= np.linalg.norm(r['dir2']) else r['guess2']
        pt = np.hypot(p[0], p[1])
        L = np.linalg.norm(g)
        if pt == 0 or L == 0:
            continue
        cos = np.dot(g, p[:2]) / (L * pt)
        angle_err.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        tip_len.append(L)
        pt_true.append(pt)
    return np.array(angle_err), np.array(tip_len), np.array(pt_true)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--particle', default='electron', choices=list(DATASET_KEYS))
    parser.add_argument('--dataset', default=None, help='batch_N.npy / batch_mom_N.npy directory')
    parser.add_argument('--n_batches', type=int, default=16)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[0.005, 0.02, 0.05, 0.1, 0.2])
    args = parser.parse_args()

    dataset = args.dataset or resolve_path(load_paths().datasets[DATASET_KEYS[args.particle]])
    imgs, moms = load(dataset, args.n_batches)
    pmag = np.linalg.norm(moms, axis=1)
    print(f"{args.particle}: {len(imgs)} events from {dataset}")
    print(f"|p| range {pmag.min():.1f}–{pmag.max():.1f} MeV/c, median {np.median(pmag):.1f}\n")

    print("Hull direction and length (single-track guess):")
    print(f"{'thr':>7} {'ok':>6} {'med angle err':>14} {'<15deg':>7} {'scale=med(pT/L)':>16} {'corr(L,pT)':>11}")
    for thr in args.thresholds:
        err, L, pt = hull_stats(imgs, moms, thr)
        print(f"{thr:7.3f} {len(err)/len(imgs):6.1%} {np.median(err):12.1f}° {np.mean(err < 15):7.1%} "
              f"{np.median(pt / L):16.2f} {np.corrcoef(L, pt)[0, 1]:11.3f}")

    print("\n|p| from pixel sum, |p| = scale * sum ** exp (log-log fit):")
    print(f"{'thr':>7} {'scale':>9} {'exp':>7} {'std(ratio)':>11} {'med|ratio-1|':>13}")
    for thr in args.thresholds:
        s = np.array([img[img > thr].sum() for img in imgs])
        ok = s > 0
        b, log_a = np.polyfit(np.log(s[ok]), np.log(pmag[ok]), 1)
        ratio = np.exp(log_a) * s[ok] ** b / pmag[ok]
        print(f"{thr:7.3f} {np.exp(log_a):9.3f} {b:7.4f} {ratio.std():11.3f} {np.median(abs(ratio - 1)):13.3f}")


if __name__ == '__main__':
    main()
