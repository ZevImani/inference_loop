#!/usr/bin/env python3
"""
build_pe_dataset.py: proton + electron (p+e) overlay events from a common vertex.

Both val sets put the particle's start at the image centre (pixel corner 31.5, 31.5), use the same
(px -> row, py -> col) axes and store energy deposits in MeV (checked 2026-12-08), so the sum of a
proton image and an electron image is a p+e event from one vertex.

Pairs are chosen on the true 3D opening angle between the two momenta, stratified:
  --n-colinear events in [0, 10) deg (1-deg bins) and --n-wide events in [10, 90] deg (10-deg bins).
Sources are val batches >= --first-batch (held out from all tuning, which used the first 512 events);
each source event is used at most once.

--max-edep-sum E keeps only pairs whose summed deposit (proton + electron, MeV in the crop) is <= E, for an
energy-matched photon comparison: a p+e deposits >= ~62 MeV (proton KE 50-100 MeV, fully contained) and a
10-100 MeV photon at most ~95, so the two only overlap at 62-95 MeV. With --tag T the outputs are
pe_val_T.npz, build_pe_dataset_T.txt and plot_build_pe_dataset_T.png (the defaults stay pe_val.npz etc.).

--exclude F [F ...] drops the source protons and electrons of earlier sets (their src_p, src_e), so a new set
shares no event with them.

Output (.npz):
  images (N,64,64) sum   img_p, img_e (N,64,64)   mom_p, mom_e (N,3) MeV
  angle3d (N,) deg       angle_xy (N,) projected opening angle in the xy image, deg
  edep_p, edep_e (N,)    src_p, src_e (N,2) (batch, index)
Also writes plot_build_pe_dataset.png (p | e | sum for events across the angle range) and
build_pe_dataset.txt (counts and energy table).

Usage (seconds, login node is fine):
    python datasets/pe_dataset/build_pe_dataset.py
    python datasets/pe_dataset/build_pe_dataset.py --max-edep-sum 85 --tag ematched   # energy-matched set
    # 256 new co-linear energy-matched events for the paper (2026-12-16), none used in the two sets above:
    python datasets/pe_dataset/build_pe_dataset.py --max-edep-sum 85 --tag ematched256 --n-colinear 256 --n-wide 0 \
        --exclude datasets/pe_dataset/pe_val.npz datasets/pe_dataset/pe_val_ematched.npz
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

DATA_ROOT = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets"
PROTON_DIR = os.path.join(DATA_ROOT, "edep_protons64_v2/edep_val")
ELECTRON_DIR = os.path.join(DATA_ROOT, "electrons64/val")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_batches(d, first, n):
    imgs, moms, src = [], [], []
    for b in range(first, first + n):
        im = np.load(os.path.join(d, f"batch_{b}.npy")).astype(np.float32)
        imgs.append(im)
        moms.append(np.load(os.path.join(d, f"batch_mom_{b}.npy")).astype(np.float32))
        src.append(np.stack([np.full(len(im), b), np.arange(len(im))], 1))
    return np.concatenate(imgs), np.concatenate(moms), np.concatenate(src)


def unused(src, used):
    """Mask of the (batch, index) rows of src that are not in any of the arrays in `used`."""
    if not used:
        return np.ones(len(src), bool)
    key = lambda s: s[:, 0].astype(np.int64) * 10**6 + s[:, 1]  # noqa: E731
    return ~np.isin(key(src), key(np.concatenate(used)))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_deg(u, v):
    return np.degrees(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1.0, 1.0)))


def build_pairs(mom_p, mom_e, bins, per_bin, rng, edep_p=None, edep_e=None, max_sum=None):
    """For each angle bin, pair random unused electrons with an unused proton whose 3D angle falls in it.
    With max_sum (and edep_p, edep_e), the proton must also keep edep_p + edep_e <= max_sum."""
    up, ue = unit(mom_p), unit(mom_e)
    free_p = np.ones(len(up), bool)
    free_e = np.ones(len(ue), bool)
    pairs = []
    for (lo, hi), n in zip(bins, per_bin):
        found = 0
        for ie in rng.permutation(len(ue)):
            if found == n:
                break
            if not free_e[ie]:
                continue
            ang = np.degrees(np.arccos(np.clip(up @ ue[ie], -1.0, 1.0)))
            ok = free_p & (ang >= lo) & (ang < hi)
            if max_sum is not None:
                ok &= edep_p + edep_e[ie] <= max_sum
            cand = np.flatnonzero(ok)
            if len(cand) == 0:
                continue
            ip = int(rng.choice(cand))
            free_p[ip] = free_e[ie] = False
            pairs.append((ip, int(ie)))
            found += 1
        if found < n:
            print(f"[warn] bin [{lo}, {hi}) deg: only {found}/{n} pairs")
    return pairs


def split(total, k):
    base = np.full(k, total // k)
    base[: total % k] += 1
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--first-batch', type=int, default=100)
    ap.add_argument('--n-batches', type=int, default=40)
    ap.add_argument('--n-colinear', type=int, default=64)
    ap.add_argument('--n-wide', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-edep-sum', type=float, default=None,
                    help='keep pairs with proton + electron deposit <= this (MeV); default: no cut')
    ap.add_argument('--exclude', nargs='+', default=[], metavar='NPZ',
                    help='earlier sets (pe_val*.npz) whose source protons and electrons must not be reused')
    ap.add_argument('--tag', default='', help='output suffix: pe_val_<tag>.npz, build_pe_dataset_<tag>.txt/png')
    ap.add_argument('--output', default=None, help='default: pe_val[_<tag>].npz next to this script')
    args = ap.parse_args()
    sfx = f'_{args.tag}' if args.tag else ''
    if args.output is None:
        args.output = os.path.join(SCRIPT_DIR, f'pe_val{sfx}.npz')

    img_p, mom_p, src_p = load_batches(PROTON_DIR, args.first_batch, args.n_batches)
    img_e, mom_e, src_e = load_batches(ELECTRON_DIR, args.first_batch, args.n_batches)
    print(f"{len(img_p)} protons, {len(img_e)} electrons from batches "
          f"{args.first_batch}-{args.first_batch + args.n_batches - 1}")

    if args.exclude:
        old = [np.load(f) for f in args.exclude]
        kp, ke = unused(src_p, [d['src_p'] for d in old]), unused(src_e, [d['src_e'] for d in old])
        img_p, mom_p, src_p = img_p[kp], mom_p[kp], src_p[kp]
        img_e, mom_e, src_e = img_e[ke], mom_e[ke], src_e[ke]
        print(f"excluded {(~kp).sum()} protons and {(~ke).sum()} electrons used in {', '.join(args.exclude)}")

    bins = [(a, a + 1) for a in range(10)] + [(a, a + 10) for a in range(10, 90, 10)]
    bins[-1] = (80, 90.0001)
    per_bin = np.concatenate([split(args.n_colinear, 10), split(args.n_wide, 8)])
    pairs = build_pairs(mom_p, mom_e, bins, per_bin, np.random.default_rng(args.seed),
                        img_p.sum((1, 2)), img_e.sum((1, 2)), args.max_edep_sum)
    ip, ie = map(np.array, zip(*pairs))

    out = dict(
        img_p=img_p[ip], img_e=img_e[ie], mom_p=mom_p[ip], mom_e=mom_e[ie],
        src_p=src_p[ip], src_e=src_e[ie],
    )
    out['images'] = out['img_p'] + out['img_e']
    out['angle3d'] = angle_deg(out['mom_p'], out['mom_e'])
    out['angle_xy'] = angle_deg(out['mom_p'][:, :2], out['mom_e'][:, :2])
    out['edep_p'] = out['img_p'].sum((1, 2))
    out['edep_e'] = out['img_e'].sum((1, 2))
    order = np.argsort(out['angle3d'], kind='stable')
    out = {k: v[order] for k, v in out.items()}
    np.savez_compressed(args.output, **out)
    print(f"Saved {len(order)} events -> {args.output}")

    # ── report ──
    a3, axy = out['angle3d'], out['angle_xy']
    ep, ee = out['edep_p'], out['edep_e']
    lines = [
        f"p+e overlay dataset: {args.output}",
        f"sources: {PROTON_DIR} + {ELECTRON_DIR}, batches {args.first_batch}-{args.first_batch + args.n_batches - 1}, seed {args.seed}",
        f"events: {len(a3)}  (3D angle < 10 deg: {(a3 < 10).sum()}, >= 10 deg: {(a3 >= 10).sum()})",
        f"proton + electron deposit cut: {'<= %g MeV' % args.max_edep_sum if args.max_edep_sum else 'none'}",
        f"source events excluded (used in): {', '.join(args.exclude) if args.exclude else 'none'}",
        f"projected xy angle <= 10 deg: {(axy <= 10).sum()}  (of which 3D < 10: {((axy <= 10) & (a3 < 10)).sum()})",
        "",
        "edep (MeV)     p5     p50    p95",
    ]
    for name, v in (('proton', ep), ('electron', ee), ('sum', ep + ee)):
        q = np.percentile(v, [5, 50, 95])
        lines.append(f"{name:<12} {q[0]:6.1f} {q[1]:6.1f} {q[2]:6.1f}")
    lines += ["", "3D angle bin    n   median xy angle"]
    for lo, hi in bins:
        m = (a3 >= lo) & (a3 < hi)
        lines.append(f"[{lo:>4.0f}, {hi:>3.0f})  {m.sum():4d}   {np.median(axy[m]) if m.any() else float('nan'):6.1f}")
    txt = os.path.join(SCRIPT_DIR, f'build_pe_dataset{sfx}.txt')
    with open(txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    show = np.unique(np.searchsorted(a3, [0.5, 2, 4, 6, 8, 9.5, 20, 45, 80]).clip(0, len(a3) - 1))
    fig, axes = plt.subplots(len(show), 3, figsize=(7.5, 2.5 * len(show)))
    norm = LogNorm(vmin=0.005, vmax=float(out['images'][show].max()))
    for r, k in enumerate(show):
        for c, (key, title) in enumerate((('img_p', 'proton'), ('img_e', 'electron'), ('images', 'sum'))):
            ax = axes[r, c]
            ax.imshow(np.where(out[key][k] > 0, out[key][k], np.nan), origin='lower', cmap='viridis',
                      norm=norm, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
        axes[r, 0].set_ylabel(f"3D {a3[k]:.1f}°\nxy {axy[k]:.1f}°", fontsize=9)
    fig.suptitle('p+e overlays (log colour, MeV)', y=1.0)
    fig.tight_layout()
    png = os.path.join(SCRIPT_DIR, f'plot_build_pe_dataset{sfx}.png')
    fig.savefig(png, dpi=110, bbox_inches='tight')
    print(f"Saved {png}")


if __name__ == '__main__':
    main()
