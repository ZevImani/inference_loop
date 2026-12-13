#!/usr/bin/env python3
"""
Build 1-, 2- and 3-proton events from held-out proton val events, for the two-proton study (ROADMAP P6)
and the proton model-order study (P9). Each event is a plain sum of 1-3 val proton images; every val
proton starts at the image centre, so the tracks share a vertex. Each source proton is used once
across all three files.

Sources: edep_protons64_v2/edep_val batches 140-199 by default (inference studies use batches 0-7,
the p+e overlays 100-139). Proton images keep pixels >= 0.005 MeV; the sum is not cut here. Fits
apply target_threshold 0.05 (the proton default) to the summed image, which differs from cutting each
image first only on pixels where two tracks overlap.

Track quality cut (--min-extent, default 10 px): each source proton must reach at least this far from
the vertex (pixels > 0.05 MeV, distance from (31.5, 31.5)), roughly the angle_pairs builder's PCA
length >= 10 px. This drops steep (high |pz|) protons, which project to blobs whose tracks can't be
counted in one view; say so when quoting results. 0 disables it.

Outputs, next to this script (sorted by angle, as the p+e set):
  p1_val.npz   --n1 single protons (angle = NaN)
  p2_val.npz   pairs, stratified on the true 3D opening angle: --n2-small over 0-10 deg in 1-deg bins,
               --n2-wide over 10-90 deg in 10-deg bins
  p3_val.npz   triplets, stratified on the smallest pairwise 3D angle: --n3 over 0-10, 10-20, 20-40,
               40-90 deg
  keys: images (N,64,64) summed image, img (N,k,64,64) per-track images, mom (N,k,3) MeV/c,
        src (N,k) [batch, index] pairs as batch*128 + index, angle3d (N,) the pair's 3D angle or the
        triplet's smallest pairwise angle, angle_xy (N,) same in the xy projection, extent (N,k) px,
        edep (N,k) MeV
  build_multi_proton.txt  the counts, bins and settings

CPU, ~1 min (reads 60 batch files, ~130 MB):
  python datasets/multi_proton/build_multi_proton.py
"""
import argparse
import os
import time

import numpy as np

DATA_ROOT = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets"
PROTON_DIR = os.path.join(DATA_ROOT, "edep_protons64_v2/edep_val")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH = 128
PIXEL_CUT = 0.05


def load_batches(d, first, n):
    imgs, moms, src = [], [], []
    for b in range(first, first + n):
        imgs.append(np.load(os.path.join(d, f"batch_{b}.npy")).astype(np.float32))
        moms.append(np.load(os.path.join(d, f"batch_mom_{b}.npy")).astype(np.float64))
        src.append(b * BATCH + np.arange(len(moms[-1])))
    return np.concatenate(imgs), np.concatenate(moms), np.concatenate(src)


def extent(imgs):
    yy, xx = np.mgrid[:64, :64]
    rad = np.hypot(yy - 31.5, xx - 31.5)
    return np.where(imgs > PIXEL_CUT, rad, 0).max((1, 2))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_deg(u, v):
    return np.degrees(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1, 1)))


def split(total, k):
    """total spread over k bins as evenly as possible."""
    return np.array([total // k + (i < total % k) for i in range(k)])


def draw(rng, free, mom, k, lo, hi, max_tries=20000):
    """k free indices whose smallest pairwise 3D angle lies in [lo, hi); None if not found."""
    dirs = unit(mom)
    for _ in range(max_tries):
        a = rng.choice(free)
        if k == 1:
            return [a]
        ang = np.degrees(np.arccos(np.clip(dirs[free] @ dirs[a], -1, 1)))
        cand = free[(ang >= lo) & (ang < hi) & (free != a)]
        if not len(cand):
            continue
        b = rng.choice(cand)
        if k == 2:
            return [a, b]
        # third track: at least lo from both, so the smallest pairwise angle stays in [lo, hi)
        ok = ((np.degrees(np.arccos(np.clip(dirs[free] @ dirs[a], -1, 1))) >= lo)
              & (np.degrees(np.arccos(np.clip(dirs[free] @ dirs[b], -1, 1))) >= lo)
              & (free != a) & (free != b))
        cand = free[ok]
        if len(cand):
            return [a, b, rng.choice(cand)]
    return None


def build(rng, used, mom, k, bins, per_bin):
    events = []
    for (lo, hi), n in zip(bins, per_bin):
        for _ in range(n):
            free = np.flatnonzero(~used)
            pick = draw(rng, free, mom, k, lo, hi)
            if pick is None:
                raise RuntimeError(f"k={k}: no free event set with angle in [{lo}, {hi}) deg; "
                                   "use more batches or fewer events")
            used[pick] = True
            events.append(pick)
    return events


def save(path, idx, imgs, mom, src, ext):
    idx = np.array(idx)                                   # (N, k)
    m = mom[idx]
    k = idx.shape[1]
    if k == 1:
        a3 = axy = np.full(len(idx), np.nan)
    else:
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        a3 = np.min([angle_deg(m[:, i], m[:, j]) for i, j in pairs], axis=0)
        axy = np.min([angle_deg(m[:, i, :2], m[:, j, :2]) for i, j in pairs], axis=0)
    out = dict(img=imgs[idx], mom=m, src=src[idx], extent=ext[idx], edep=imgs[idx].sum((2, 3)),
               angle3d=a3, angle_xy=axy)
    out['images'] = out['img'].sum(1)
    order = np.argsort(a3, kind='stable') if k > 1 else np.arange(len(idx))
    out = {key: v[order] for key, v in out.items()}
    np.savez_compressed(path, **out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--first-batch', type=int, default=140)
    ap.add_argument('--n-batches', type=int, default=60)
    ap.add_argument('--min-extent', type=float, default=10.0, help='px; 0 disables')
    ap.add_argument('--n1', type=int, default=256)
    ap.add_argument('--n2-small', type=int, default=160, help='pairs at 0-10 deg (1-deg bins)')
    ap.add_argument('--n2-wide', type=int, default=96, help='pairs at 10-90 deg (10-deg bins)')
    ap.add_argument('--n3', type=int, default=128, help='triplets over 4 bins of the smallest pairwise angle')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', default=SCRIPT_DIR)
    args = ap.parse_args()

    imgs, mom, src = load_batches(PROTON_DIR, args.first_batch, args.n_batches)
    ext = extent(imgs)
    used = ext < args.min_extent        # failing the quality cut = never drawn
    lines = [f"build_multi_proton.py  {time.strftime('%Y-%m-%d %H:%M')}  seed {args.seed}",
             f"sources: {PROTON_DIR} batches {args.first_batch}-{args.first_batch + args.n_batches - 1}: "
             f"{len(imgs)} protons, {int((~used).sum())} pass extent >= {args.min_extent} px"]
    rng = np.random.default_rng(args.seed)

    # Rarest bins first (pairs at small angles), so they get the most candidates.
    b2 = [(a, a + 1) for a in range(10)] + [(a, a + 10) for a in range(10, 90, 10)]
    n2 = np.concatenate([split(args.n2_small, 10), split(args.n2_wide, 8)])
    b3 = [(0, 10), (10, 20), (20, 40), (40, 90)]
    n3 = split(args.n3, 4)
    p2 = build(rng, used, mom, 2, b2, n2)
    p3 = build(rng, used, mom, 3, b3, n3)
    p1 = build(rng, used, mom, 1, [(0, 180)], [args.n1])

    for name, idx, bins, per in (('p1_val', p1, None, None), ('p2_val', p2, b2, n2), ('p3_val', p3, b3, n3)):
        out = save(os.path.join(args.out_dir, f'{name}.npz'), idx, imgs, mom, src, ext)
        lines.append(f"{name}.npz: {len(idx)} events, {np.array(idx).shape[1]} track(s); "
                     f"summed deposit median {np.median(out['edep'].sum(1)):.1f} MeV")
        if bins is not None:
            lines.append("  bins (deg): " + ", ".join(f"{lo}-{hi}: {n}" for (lo, hi), n in zip(bins, per)))
            lines.append(f"  3D angle {out['angle3d'].min():.2f}-{out['angle3d'].max():.1f} deg; "
                         f"xy angle median {np.median(out['angle_xy']):.1f} deg")
    lines.append(f"{int(used.sum())} of {len(imgs)} protons used or cut; all sources distinct")
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(args.out_dir, 'build_multi_proton.txt'), 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    main()
