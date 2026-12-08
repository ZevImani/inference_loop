#!/usr/bin/env python3
"""
build_simple_kinked_tracks.py

Scans the edep validation dataset and selects the 128 events where the
convex-hull (px, py) initial guess deviates most from the true momentum
— i.e. the events furthest from the y = x line in the true-vs-pred plots.

The "hull error" used for ranking is the Euclidean distance between the
hull guess and the truth in transverse momentum space:
    hull_error = sqrt((px_hull - px_true)^2 + (py_hull - py_true)^2)

Events where the hull fails to produce a guess are skipped.

Output (simple_kinked_tracks.npz):
    images        (128, 64, 64)  float32  — true detector images
    momenta       (128,  3)      float32  — true momenta [px, py, pz] in MeV/c
    hull_px       (128,)         float32  — hull-guessed px in MeV/c
    hull_py       (128,)         float32  — hull-guessed py in MeV/c
    hull_errors   (128,)         float32  — Euclidean hull error in MeV/c
    batch_indices (128,)         int32    — source batch index in val dataset
    event_indices (128,)         int32    — source event index within batch

Usage:
    cd /n/home11/zimani/inference_loop
    python datasets/simple_kinked_tracks/build_simple_kinked_tracks.py
    python datasets/simple_kinked_tracks/build_simple_kinked_tracks.py --n-top 256
    python datasets/simple_kinked_tracks/build_simple_kinked_tracks.py --max-batches 50
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import heapq
import os
import sys

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR  = os.path.dirname(SCRIPT_DIR)
INFERENCE_DIR = os.path.dirname(DATASETS_DIR)

sys.path.insert(0, INFERENCE_DIR)
from helper_inference import convex_hull_initial_guess

# ── Paths ─────────────────────────────────────────────────────────────────────
VAL_DATASET = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
OUTPUT_NPZ  = os.path.join(SCRIPT_DIR, "simple_kinked_tracks.npz")


def count_batches():
    n = 0
    while os.path.exists(os.path.join(VAL_DATASET, f"batch_{n}.npy")):
        n += 1
    return n


def main():
    parser = argparse.ArgumentParser(
        description="Build simple_kinked_tracks dataset via convex-hull error sweep"
    )
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Max validation batches to process (default: all)")
    parser.add_argument("--n-top", type=int, default=128,
                        help="Number of highest-error events to save (default: 128)")
    args = parser.parse_args()

    n_batches_total = count_batches()
    n_batches = n_batches_total if args.max_batches is None else min(args.max_batches, n_batches_total)
    print(f"Validation dataset: {n_batches_total} batches found, will process {n_batches}")

    N_TOP = args.n_top

    # Min-heap of (hull_error, b_idx, e_idx, stored_idx).
    # Keeps the N_TOP largest errors with O(log N) inserts.
    heap = []

    stored_images   = []   # list of (64, 64) float32 arrays
    stored_momenta  = []   # list of (3,) float32 arrays
    stored_hull_px  = []   # list of float
    stored_hull_py  = []   # list of float

    n_processed = 0
    n_failed    = 0

    for b_idx in range(n_batches):
        img_path = os.path.join(VAL_DATASET, f"batch_{b_idx}.npy")
        mom_path = os.path.join(VAL_DATASET, f"batch_mom_{b_idx}.npy")

        imgs = np.load(img_path)   # (N, 64, 64)
        moms = np.load(mom_path)   # (N, 3)

        for e_idx in range(len(imgs)):
            img = imgs[e_idx].astype(np.float32)
            mom = moms[e_idx].astype(np.float32)

            guess = convex_hull_initial_guess(img, n_tracks=1)
            if guess is None:
                n_failed += 1
                continue

            px_hull, py_hull, _ = guess[0]
            px_true, py_true    = float(mom[0]), float(mom[1])

            hull_error = float(np.sqrt((px_hull - px_true)**2 + (py_hull - py_true)**2))

            stored_idx = len(stored_images)
            stored_images.append(img)
            stored_momenta.append(mom)
            stored_hull_px.append(px_hull)
            stored_hull_py.append(py_hull)

            entry = (hull_error, b_idx, e_idx, stored_idx)
            if len(heap) < N_TOP:
                heapq.heappush(heap, entry)
            elif hull_error > heap[0][0]:
                heapq.heapreplace(heap, entry)

            n_processed += 1

        if (b_idx + 1) % 20 == 0 or b_idx == n_batches - 1:
            heap_min = f"{heap[0][0]:.1f}" if heap else "n/a"
            print(f"  batch {b_idx + 1}/{n_batches}  "
                  f"processed={n_processed}  failed={n_failed}  "
                  f"heap_min={heap_min} MeV")

    print(f"\nSweep complete: {n_processed} events processed, {n_failed} hull failures")

    # ── Final selection ───────────────────────────────────────────────────────
    print(f"Selecting top {N_TOP} events by hull error...")

    top_entries    = sorted(heap, key=lambda x: x[0], reverse=True)[:N_TOP]
    top_images     = np.array([stored_images[e[3]]  for e in top_entries], dtype=np.float32)
    top_momenta    = np.array([stored_momenta[e[3]] for e in top_entries], dtype=np.float32)
    top_hull_px    = np.array([stored_hull_px[e[3]] for e in top_entries], dtype=np.float32)
    top_hull_py    = np.array([stored_hull_py[e[3]] for e in top_entries], dtype=np.float32)
    top_errors     = np.array([e[0]                 for e in top_entries], dtype=np.float32)
    top_batch_idxs = np.array([e[1]                 for e in top_entries], dtype=np.int32)
    top_event_idxs = np.array([e[2]                 for e in top_entries], dtype=np.int32)

    print(f"Hull error range in top-{N_TOP}: "
          f"{top_errors.min():.1f} – {top_errors.max():.1f} MeV  "
          f"(mean={top_errors.mean():.1f} MeV)")

    np.savez(
        OUTPUT_NPZ,
        images=top_images,
        momenta=top_momenta,
        hull_px=top_hull_px,
        hull_py=top_hull_py,
        hull_errors=top_errors,
        batch_indices=top_batch_idxs,
        event_indices=top_event_idxs,
    )
    print(f"Saved {len(top_entries)} events → {OUTPUT_NPZ}")
    print("Keys: images, momenta, hull_px, hull_py, hull_errors, "
          "batch_indices, event_indices")


if __name__ == "__main__":
    main()
