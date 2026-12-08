#!/usr/bin/env python3
"""
Plot convex-hull px/py initial guess vs truth on the edep validation set.

Loads batch_N.npy + batch_mom_N.npy from the edep_protons64_v2 val directory,
applies convex_hull_initial_guess() (single-track mode, n_tracks=1) to each
event, collects the (px, py) guesses, and produces true-vs-pred scatter plots.
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
VAL_DIR     = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
INFER_DIR   = "/n/home11/zimani/inference_loop"
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))

N_BATCHES   = 10   # number of batch files to process (~1 280 events)

sys.path.insert(0, INFER_DIR)
from helper_inference import convex_hull_initial_guess

# ── Load and process ───────────────────────────────────────────────────────────
px_true_all, py_true_all = [], []
px_pred_all, py_pred_all = [], []
n_failed = 0

for b in range(N_BATCHES):
    img_path = os.path.join(VAL_DIR, f"batch_{b}.npy")
    mom_path = os.path.join(VAL_DIR, f"batch_mom_{b}.npy")
    if not os.path.exists(img_path):
        print(f"  batch {b} not found, stopping.")
        break

    imgs = np.load(img_path)    # (N, 64, 64)
    moms = np.load(mom_path)    # (N, 3)

    for img, mom in zip(imgs, moms):
        guess = convex_hull_initial_guess(img.astype(np.float32), n_tracks=1)
        if guess is None:
            n_failed += 1
            continue
        px_pred, py_pred, _ = guess[0]
        px_true_all.append(float(mom[0]))
        py_true_all.append(float(mom[1]))
        px_pred_all.append(px_pred)
        py_pred_all.append(py_pred)

    print(f"Batch {b}: {len(imgs)} events, running total {len(px_true_all)} good")

px_true = np.array(px_true_all)
py_true = np.array(py_true_all)
px_pred = np.array(px_pred_all)
py_pred = np.array(py_pred_all)

print(f"\nTotal events: {len(px_true) + n_failed}  |  good: {len(px_true)}  |  hull-failed: {n_failed}")

# ── Plot ───────────────────────────────────────────────────────────────────────
lim = np.abs(np.concatenate([px_true, py_true, px_pred, py_pred])).max() * 1.05

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

for ax, true, pred, label in zip(
    axes,
    [px_true, py_true],
    [px_pred, py_pred],
    ['px', 'py'],
):
    ax.scatter(true, pred, s=5, alpha=0.35, color='steelblue', rasterized=True)
    ax.plot([-lim, lim], [-lim, lim], 'r--', lw=1.2, label='y = x')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel(f'True {label} (MeV)')
    ax.set_ylabel(f'Hull guess {label} (MeV)')
    ax.set_title(f'{label}: hull guess vs truth')

    resid = pred - true
    ax.text(0.04, 0.96,
            f'N = {len(true)}\nbias = {resid.mean():+.1f} MeV\nRMS  = {resid.std():.1f} MeV',
            transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

fig.suptitle('Convex-hull initial guess vs truth  (edep val set, single-track)', fontsize=11)
plt.tight_layout()

out = os.path.join(OUT_DIR, 'plot_hull_vs_truth.png')
plt.savefig(out, dpi=140, bbox_inches='tight')
plt.close()
print(f"\nSaved → {out}")
