#!/usr/bin/env python3
"""
save_hard_events.py

Reads angle_sweep_summary.npy, selects all events with final_emd > emd_threshold,
and saves them as a single .npy dataset of dicts for later testing.

Each entry in the saved list contains:
    angle         float   opening angle (deg)
    final_emd     float   EMD after gradient-guided inference
    baseline_emd  float   pair baseline EMD
    target_img    (H,W)   summed input image
    final_img     (H,W)   model image at final inference step
    truth_mom     (2,3)   ground-truth momenta
    mom_path      (T,2,3) momentum trajectory
    dist_path     (T,)    EMD trajectory
    lr_path       (T,)    learning-rate trajectory

Usage:
    cd /n/home11/zimani/inference_loop
    python angle_test/save_hard_events.py                    # default threshold 0.1
    python angle_test/save_hard_events.py --emd-threshold 0.05
    python angle_test/save_hard_events.py --emd-threshold 0.1 --out hard_events_01.npy
"""

import argparse
import os
import sys
import numpy as np

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "results")
ANGLES_DIR   = os.path.join(OUTPUT_DIR, "angles")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "angle_sweep_summary.npy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--emd-threshold', type=float, default=0.1,
                        help='Events with final EMD above this are "hard" (default: 0.1)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output .npy path (default: results/hard_events_<threshold>.npy)')
    args = parser.parse_args()

    if args.out is None:
        tag = f"{args.emd_threshold:.2f}".replace('.', 'p')
        args.out = os.path.join(OUTPUT_DIR, f"hard_events_{tag}.npy")

    d = np.load(SUMMARY_PATH, allow_pickle=True).item()
    angles       = np.array(d['angles'],       dtype=float)
    final_emds   = np.array(d['final_emds'],   dtype=float)
    baseline_emds = np.array(d['baseline_emds'], dtype=float)

    mask = final_emds > args.emd_threshold
    n_hard = mask.sum()
    print(f"Threshold: EMD > {args.emd_threshold}")
    print(f"Total events: {len(angles)}  |  Hard events: {n_hard}")

    hard_events = []
    missing = []

    for i in np.where(mask)[0]:
        angle     = angles[i]
        run_name  = f"angle_{angle:.2f}deg"
        data_dir  = os.path.join(ANGLES_DIR, run_name)

        needed = ["target_img.npy", "final_img.npy", "truth_mom.npy",
                  "mom_path.npy", "dist_path.npy", "lr_path.npy"]
        if not all(os.path.exists(os.path.join(data_dir, f)) for f in needed):
            missing.append(run_name)
            continue

        entry = {
            'angle':        float(angle),
            'final_emd':    float(final_emds[i]),
            'baseline_emd': float(baseline_emds[i]),
            'target_img':   np.load(os.path.join(data_dir, "target_img.npy")),
            'final_img':    np.load(os.path.join(data_dir, "final_img.npy")),
            'truth_mom':    np.load(os.path.join(data_dir, "truth_mom.npy")),
            'mom_path':     np.load(os.path.join(data_dir, "mom_path.npy")),
            'dist_path':    np.load(os.path.join(data_dir, "dist_path.npy")),
            'lr_path':      np.load(os.path.join(data_dir, "lr_path.npy")),
        }
        hard_events.append(entry)
        print(f"  angle={angle:.2f}°  final_emd={final_emds[i]:.4f}")

    if missing:
        print(f"\nWarning: {len(missing)} events had incomplete data and were skipped:")
        for m in missing:
            print(f"  {m}")

    hard_events.sort(key=lambda e: e['angle'])
    np.save(args.out, np.array(hard_events, dtype=object))
    print(f"\nSaved {len(hard_events)} hard events → {args.out}")


if __name__ == '__main__':
    main()
