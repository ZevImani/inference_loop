#!/usr/bin/env python3
"""
make_kinked_dataset.py

Scans the validation dataset and extracts events whose track is kinked, ranked
by the angle between two straight segments fitted to the track's pixels.

Algorithm:
  For each event:
    1. Background threshold: zero pixels below BACKGROUND_THRESHOLD (absolute,
       same cut as protoninfer.model.BACKGROUND_THRESHOLD in the inference loop).
    2. Keep only the largest 8-connected group of lit pixels, so isolated noise
       pixels away from the track do not count.
    3. Path distance: find one end of the track (the pixel farthest from an
       arbitrary start, measured along the pixel group), then the distance of
       every pixel from that end, measured along the group.  This follows hooks
       and sharp turns.  Track length = the largest path distance.
    4. Two-segment fit: try split points every SPLIT_STEP px along the track
       (each segment at least MIN_SEGMENT_LENGTH px), fit an intensity-weighted
       straight line to the pixels on each side, and keep the split with the
       smallest total perpendicular residual.  Fitting whole pixel bands
       averages over the 2-3 px track width, so width does not look like bending.
       Kink angle = angle between the two segment directions, in degrees
       (0 = straight, 90 = right-angle turn).  Straight tracks give a few
       degrees from pixelisation, occasionally ~20 deg for wide tracks.
    Events with too few lit pixels or a track shorter than --min-length are skipped.
  Save the N events with the largest kink angles.

Output (in this directory):
  kinked_tracks_top{N}.npz        — top --n-top events (default 64 → kinked_tracks_top64.npz)
  kinked_tracks_angle{T}.npz      — instead, when --min-angle T is given
  dual_kinked_tracks_top{N}.npz   — with --dual-proj (same naming for --min-angle)

  --dual-proj reads the xy + xz dataset (DUAL_PROJ_DATASET: batch_N.npy = xy,
  batch_xz_N.npy = xz, batch_mom_N.npy), ranks events by the kink angle of the
  xy projection only, and saves both projections of the selected events.

  Keys:
    images          (N, 64, 64)  — true detector images (raw, not thresholded); xy with --dual-proj
    images_xz       (N, 64, 64)  — xz projection of the same events (--dual-proj only)
    momenta         (N, 3)       — true momenta [px, py, pz] in MeV/c
    kink_angles     (N,)         — two-segment kink angle in degrees (ranking key)
    kink_positions  (N, 2)       — (row, col) of the kink point (split between the two segments)
    kink_fractions  (N, 2)       — fraction of the track length in segment 1 and segment 2 (sum to 1);
                                   kink_fractions[:, 0] is where the kink sits along the track
    segment_lengths (N, 2)       — path length of segment 1 and segment 2, in pixels
    segment_starts  (N, 2)       — (row, col) of the track end where segment 1 starts; which end
                                   is "first" is arbitrary (set by the path-distance search)
    line_scores     (N,)         — old line-fit score sqrt(λ_min / λ_max), for comparison
    track_lengths   (N,)         — track length along the pixel group, in pixels
    batch_indices   (N,)         — source batch index
    event_indices   (N,)         — source event index within batch

Usage:
    cd /n/home11/zimani/inference_loop
    python datasets/kinked_tracks/make_kinked_dataset.py                # kinked_tracks_top64.npz
    python datasets/kinked_tracks/make_kinked_dataset.py --n-top 512    # kinked_tracks_top512.npz
    python datasets/kinked_tracks/make_kinked_dataset.py --min-length 15
    python datasets/kinked_tracks/make_kinked_dataset.py --min-angle 20
    python datasets/kinked_tracks/make_kinked_dataset.py --dual-proj    # dual_kinked_tracks_top64.npz
"""

import argparse
import os

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from tqdm import tqdm

VAL_DATASET = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
DUAL_PROJ_DATASET = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz"
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_NAME = "kinked_tracks"

BACKGROUND_THRESHOLD = 5e-2   # absolute pixel cut; matches protoninfer.model.BACKGROUND_THRESHOLD
MIN_TRACK_PIXELS     = 10     # minimum number of pixels in the largest group to attempt a fit
MIN_TRACK_LENGTH     = 12.0   # minimum track length in pixels
MIN_SEGMENT_LENGTH   = 6.0    # minimum length of each segment in the two-segment fit, px
SPLIT_STEP           = 0.5    # spacing of candidate split points along the track, px
END_CAP              = 2.0    # distances are measured from all pixels within this of the track end, px

# Forward half of the 8-neighbourhood: (drow, dcol); edges are made symmetric in dijkstra
_NEIGHBOURS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def largest_group(image: np.ndarray):
    """Return (rows, cols) of the largest 8-connected group of lit pixels, or None."""
    labels, n_groups = ndimage.label(image >= BACKGROUND_THRESHOLD, structure=np.ones((3, 3)))
    if n_groups == 0:
        return None
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return np.where(labels == largest)


def line_score(ys, xs, w) -> float:
    """Old score: sqrt(λ_min / λ_max) of the intensity-weighted pixel covariance."""
    dx = xs - (w * xs).sum() / w.sum()
    dy = ys - (w * ys).sum() / w.sum()
    cov = np.cov(np.stack([dx, dy]), aweights=w, bias=True)
    lam = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(lam[0], 0.0) / lam[1])) if lam[1] > 0 else 0.0


def path_distance(ys, xs, shape):
    """
    Distance of every pixel from one end of the track, measured along the
    8-connected pixel group (diagonal steps count √2), so hooks and sharp turns
    are followed rather than folded together.

    The end is the pixel farthest from an arbitrary start.  Distances are then
    re-measured from the whole end cap (pixels within END_CAP px of that end),
    which keeps equal-distance contours roughly straight across the track width.

    Returns (distances from the end cap, track length measured from the end pixel).
    """
    n = len(ys)
    index = -np.ones(shape, dtype=int)
    index[ys, xs] = np.arange(n)

    src, dst, dist = [], [], []
    for dr, dc in _NEIGHBOURS:
        r2, c2 = ys + dr, xs + dc
        ok = (r2 < shape[0]) & (c2 >= 0) & (c2 < shape[1])
        j = index[r2[ok], c2[ok]]
        hit = j >= 0
        src.append(np.arange(n)[ok][hit])
        dst.append(j[hit])
        dist.append(np.full(hit.sum(), np.hypot(dr, dc)))
    graph = coo_matrix((np.concatenate(dist), (np.concatenate(src), np.concatenate(dst))),
                       shape=(n, n)).tocsr()

    end = int(np.argmax(dijkstra(graph, directed=False, indices=0)))
    d_end = dijkstra(graph, directed=False, indices=end)
    cap = np.where(d_end <= END_CAP)[0]
    return dijkstra(graph, directed=False, indices=cap, min_only=True), float(d_end.max())


def _fit_segment(pts, w, d):
    """
    Intensity-weighted straight-line fit to a band of pixels.

    Returns (unit direction pointing towards increasing path distance,
    weighted sum of squared perpendicular residuals).
    """
    centre = (w[:, None] * pts).sum(axis=0) / w.sum()
    q = pts - centre
    cov = np.einsum('n,ni,nj->ij', w, q, q) / w.sum()
    lam, vecs = np.linalg.eigh(cov)
    u = vecs[:, 1]
    if np.sum(w * (q @ u) * (d - d.mean())) < 0:
        u = -u
    return u, lam[0] * w.sum()


def two_segment_kink(pts, w, d, min_seg: float = MIN_SEGMENT_LENGTH):
    """
    Best two-segment fit: split the pixels at path distance s, fit a line to
    each side, and keep the s with the smallest total residual.  Fitting whole
    pixel bands (not a thin centre line) averages over the 2-3 px track width.

    Returns (kink_angle_deg, kink_point (row, col), segment_lengths (L1, L2),
    start_point (row, col)), or None if the track is too short to hold two
    segments of min_seg px each.  Segment 1 runs from start_point (the track
    end at d = 0) to the kink; L1 + L2 = d.max().
    """
    best = None
    for s in np.arange(min_seg, d.max() - min_seg + 1e-9, SPLIT_STEP):
        a = d < s
        u1, r1 = _fit_segment(pts[a], w[a], d[a])
        u2, r2 = _fit_segment(pts[~a], w[~a], d[~a])
        if best is None or r1 + r2 < best[0]:
            best = (r1 + r2, u1, u2, s)
    if best is None:
        return None
    _, u1, u2, s = best
    angle = float(np.degrees(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0))))
    near = np.abs(d - s) <= 1.0
    kink_point = (w[near, None] * pts[near]).sum(axis=0) / w[near].sum()
    start = d <= 1.0
    start_point = (w[start, None] * pts[start]).sum(axis=0) / w[start].sum()
    return angle, kink_point, (float(s), float(d.max() - s)), start_point


def compute_track_stats(image: np.ndarray, min_pixels: int = MIN_TRACK_PIXELS):
    """
    Return (kink_angle, kink_row, kink_col, seg1_length, seg2_length,
    seg1_fraction, start_row, start_col, line_score, track_length) for the
    largest pixel group of the background-thresholded image, or None if it has
    too few pixels.  All kink fields are NaN when the track is too short to
    hold two MIN_SEGMENT_LENGTH segments.  track_length must stay last.
    """
    group = largest_group(image)
    if group is None or len(group[0]) < min_pixels:
        return None
    ys, xs = group
    w = image[ys, xs].astype(np.float64)

    d, length = path_distance(ys, xs, image.shape)
    pts = np.stack([ys, xs], axis=1).astype(np.float64)
    kink = two_segment_kink(pts, w, d)
    if kink is None:   # too short for two segments; the caller's min-length cut rejects it
        return (*[np.nan] * 8, line_score(ys, xs, w), length)
    angle, (k_row, k_col), (l1, l2), (s_row, s_col) = kink
    return (angle, float(k_row), float(k_col), l1, l2, l1 / (l1 + l2),
            float(s_row), float(s_col), line_score(ys, xs, w), length)


def count_batches(data_dir: str) -> int:
    n = 0
    while os.path.exists(os.path.join(data_dir, f"batch_{n}.npy")):
        n += 1
    return n


def save_npz(path, selected, images, momenta, images_xz=None):
    extra = {} if images_xz is None else {"images_xz": images_xz}
    np.savez(
        path,
        images=images,
        **extra,
        momenta=momenta,
        kink_angles=selected["angle"].astype(np.float32),
        kink_positions=np.stack([selected["krow"], selected["kcol"]], axis=1).astype(np.float32),
        kink_fractions=np.stack([selected["frac1"], 1.0 - selected["frac1"]], axis=1).astype(np.float32),
        segment_lengths=np.stack([selected["len1"], selected["len2"]], axis=1).astype(np.float32),
        segment_starts=np.stack([selected["srow"], selected["scol"]], axis=1).astype(np.float32),
        line_scores=selected["line"].astype(np.float32),
        track_lengths=selected["length"].astype(np.float32),
        batch_indices=selected["bidx"].astype(np.int32),
        event_indices=selected["eidx"].astype(np.int32),
    )
    print(f"Saved {len(selected)} events → {path}")


def main():
    parser = argparse.ArgumentParser(description="Extract kinked tracks via a two-segment kink-angle fit")
    parser.add_argument("--n-top",       type=int,   default=64,
                        help="Number of largest-kink-angle events to save (default: 64)")
    parser.add_argument("--min-angle",   type=float, default=None,
                        help="Keep all events with kink angle above this (degrees) instead of top-N")
    parser.add_argument("--min-length",  type=float, default=MIN_TRACK_LENGTH,
                        help=f"Minimum track length in pixels (default: {MIN_TRACK_LENGTH})")
    parser.add_argument("--min-pixels",  type=int,   default=MIN_TRACK_PIXELS,
                        help=f"Minimum number of lit pixels (default: {MIN_TRACK_PIXELS})")
    parser.add_argument("--max-batches", type=int,   default=None,
                        help="Max validation batches to process (default: all)")
    parser.add_argument("--max-pz",      type=float, default=200.0,
                        help="Skip events with |pz| > this value in MeV/c (default: 200)")
    parser.add_argument("--output-dir",  type=str,   default=SCRIPT_DIR,
                        help="Directory for the output .npz file (default: this directory)")
    parser.add_argument("--dual-proj",   action="store_true",
                        help="Use the xy + xz dataset: rank by the xy kink angle, save both projections")
    args = parser.parse_args()

    data_dir    = DUAL_PROJ_DATASET if args.dual_proj else VAL_DATASET
    output_name = f"dual_{OUTPUT_NAME}" if args.dual_proj else OUTPUT_NAME

    n_batches_total = count_batches(data_dir)
    n_batches = n_batches_total if args.max_batches is None else min(args.max_batches, n_batches_total)
    print(f"Dataset {data_dir}: {n_batches_total} batches found, processing {n_batches}")
    print(f"Background threshold: {BACKGROUND_THRESHOLD}  min length: {args.min_length} px  "
          f"min pixels: {args.min_pixels}")

    # Pass 1: score every event, store only the scores and (batch_idx, event_idx)
    scored = []
    n_short = 0
    n_too_short_to_split = 0

    with tqdm(range(n_batches), desc="Scoring", unit="batch") as pbar:
        for b_idx in pbar:
            imgs = np.load(os.path.join(data_dir, f"batch_{b_idx}.npy"))
            moms = np.load(os.path.join(data_dir, f"batch_mom_{b_idx}.npy"))

            for e_idx in range(len(imgs)):
                if abs(float(moms[e_idx, 2])) > args.max_pz:
                    continue
                stats = compute_track_stats(imgs[e_idx], args.min_pixels)
                if stats is None:
                    continue
                if stats[-1] < args.min_length:
                    n_short += 1
                    continue
                if np.isnan(stats[0]):
                    n_too_short_to_split += 1
                    continue
                scored.append((*stats, b_idx, e_idx))

            pbar.set_postfix(scored=len(scored))

    scored_arr = np.array(scored, dtype=[("angle", "f4"), ("krow", "f4"), ("kcol", "f4"),
                                         ("len1", "f4"), ("len2", "f4"), ("frac1", "f4"),
                                         ("srow", "f4"), ("scol", "f4"),
                                         ("line", "f4"), ("length", "f4"),
                                         ("bidx", "i4"), ("eidx", "i4")])
    scored_arr.sort(order="angle")   # ascending; we take from the end

    angles_all = scored_arr["angle"]
    print(f"\nScored {len(angles_all)} events ({n_short} rejected by min length, "
          f"{n_too_short_to_split} too short to split into two {MIN_SEGMENT_LENGTH:g} px segments)")
    print(f"Kink angle (deg): min={angles_all.min():.1f}  "
          f"p50={np.percentile(angles_all, 50):.1f}  "
          f"p95={np.percentile(angles_all, 95):.1f}  "
          f"max={angles_all.max():.1f}")

    # Select events to save (largest angles first)
    if args.min_angle is not None:
        selected = scored_arr[angles_all > args.min_angle][::-1]
        out_name = f"{output_name}_angle{args.min_angle:g}.npz"
        print(f"Min angle {args.min_angle:g} deg: {len(selected)} events selected")
    else:
        n_keep = min(args.n_top, len(scored_arr))
        selected = scored_arr[-n_keep:][::-1]
        out_name = f"{output_name}_top{n_keep}.npz"
        print(f"Top-{n_keep}: kink angle >= {selected['angle'].min():.1f} deg")

    # Pass 2: reload only the selected events
    print(f"Loading {len(selected)} selected events...")
    out_images  = np.empty((len(selected), 64, 64), dtype=np.float32)
    out_momenta = np.empty((len(selected), 3),      dtype=np.float32)
    out_xz      = np.empty((len(selected), 64, 64), dtype=np.float32) if args.dual_proj else None

    # Group by batch to minimise file reads
    batch_to_rows: dict[int, list[int]] = {}
    for row_i, ev in enumerate(selected):
        batch_to_rows.setdefault(int(ev["bidx"]), []).append(row_i)

    for b_idx, rows in tqdm(sorted(batch_to_rows.items()), desc="Loading", unit="batch"):
        imgs = np.load(os.path.join(data_dir, f"batch_{b_idx}.npy"))
        moms = np.load(os.path.join(data_dir, f"batch_mom_{b_idx}.npy"))
        xz   = np.load(os.path.join(data_dir, f"batch_xz_{b_idx}.npy")) if args.dual_proj else None
        for row_i in rows:
            e_idx = int(selected[row_i]["eidx"])
            out_images[row_i]  = imgs[e_idx]
            out_momenta[row_i] = moms[e_idx]
            if xz is not None:
                out_xz[row_i] = xz[e_idx]

    os.makedirs(args.output_dir, exist_ok=True)
    save_npz(os.path.join(args.output_dir, out_name), selected, out_images, out_momenta, out_xz)
    print("Keys: images, " + ("images_xz, " if args.dual_proj else "") + "momenta, kink_angles, kink_positions, "
          "kink_fractions, segment_lengths, segment_starts, line_scores, track_lengths, batch_indices, event_indices")


if __name__ == "__main__":
    main()
