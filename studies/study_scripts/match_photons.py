#!/usr/bin/env python3
"""
match_photons.py: for each co-linear p+e overlay, the photons64 val event that looks most like it.

"Looks like" = smallest SW1 between the normalised images (protoninfer.losses.sliced_wasserstein_loss,
n_proj 64): a shape match. Total energy is ignored on purpose (a p+e deposits 73–149 MeV, a photon
< ~70 MeV); the energy ratio of each match is recorded instead. Each photon is used at most once:
p+e events take their nearest unused photon in order of their best distance. Photons that deposit
< --min-edep MeV are skipped (near-empty Compton events).

Inputs : datasets/pe_dataset/pe_val.npz (build_pe_dataset.py), photons64 val (paths.yaml photon_val)
Outputs: datasets/pe_dataset/pe_photon_matches.npz
           images, mom (matched photons), sw1, edep, src (batch, index), pe_index, pe_angle3d,
           pe_angle_xy, pe_edep, sw1_top5, sw1_random_median (each p+e vs 512 random photons),
           sw1_pe_vs_electron (each p+e vs its own electron image, for scale)
         studies/study_plots/pe_vs_photon/plot_match_photons.png, match_photons.txt

GPU (or CPU node); ~1–2 min on a MIG slice:
    python studies/study_scripts/match_photons.py [--angle-max 10]
"""
import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from protoninfer.losses import sliced_wasserstein_loss  # noqa: E402
from protoninfer.paths import resolve_path, load_paths  # noqa: E402

OUT_PLOTS = os.path.join(REPO, 'studies', 'study_plots', 'pe_vs_photon')


def load_photons(d):
    n = len([f for f in os.listdir(d) if f.startswith('batch_mom_')])
    imgs, moms, src = [], [], []
    for b in range(n):
        im = np.load(os.path.join(d, f'batch_{b}.npy')).astype(np.float32)
        imgs.append(im)
        moms.append(np.load(os.path.join(d, f'batch_mom_{b}.npy')).astype(np.float32))
        src.append(np.stack([np.full(len(im), b), np.arange(len(im))], 1))
    return np.concatenate(imgs), np.concatenate(moms), np.concatenate(src)


@torch.no_grad()
def sw1_to_all(target, cands, chunk):
    out = []
    for i in range(0, len(cands), chunk):
        out.append(sliced_wasserstein_loss(cands[i:i + chunk], target))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pe', default=os.path.join(REPO, 'datasets/pe_dataset/pe_val.npz'))
    ap.add_argument('--output', default=os.path.join(REPO, 'datasets/pe_dataset/pe_photon_matches.npz'))
    ap.add_argument('--angle-max', type=float, default=10.0, help='match p+e events with 3D angle below this (deg)')
    ap.add_argument('--min-edep', type=float, default=5.0)
    ap.add_argument('--chunk', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pe = np.load(args.pe)
    sel = np.flatnonzero(pe['angle3d'] < args.angle_max)
    photon_dir = resolve_path(load_paths()['datasets']['photon_val'])
    g_img, g_mom, g_src = load_photons(photon_dir)
    g_edep = g_img.sum((1, 2))
    ok = np.flatnonzero(g_edep >= args.min_edep)
    print(f"{len(sel)} p+e events (3D angle < {args.angle_max}°); {len(ok)}/{len(g_img)} photons with "
          f"edep >= {args.min_edep} MeV from {photon_dir}; device {dev}")

    cands = torch.tensor(g_img[ok], device=dev)
    rng = np.random.default_rng(args.seed)
    rand_idx = torch.tensor(rng.choice(len(ok), 512, replace=False), device=dev)
    D = np.empty((len(sel), len(ok)), dtype=np.float32)
    rand_med, pe_vs_e = [], []
    for r, k in enumerate(sel):
        tgt = torch.tensor(pe['images'][k], device=dev)
        D[r] = sw1_to_all(tgt, cands, args.chunk).cpu().numpy()
        rand_med.append(float(np.median(D[r][rand_idx.cpu().numpy()])))
        pe_vs_e.append(float(sliced_wasserstein_loss(torch.tensor(pe['img_e'][k], device=dev), tgt)))
        if (r + 1) % 16 == 0:
            print(f"  {r + 1}/{len(sel)}")

    # greedy unique assignment, most confident p+e first
    used, match = set(), np.empty(len(sel), dtype=int)
    for r in np.argsort(D.min(1)):
        for j in np.argsort(D[r]):
            if j not in used:
                used.add(j); match[r] = j
                break
    gi = ok[match]
    out = dict(
        images=g_img[gi], mom=g_mom[gi], src=g_src[gi], edep=g_edep[gi],
        sw1=D[np.arange(len(sel)), match], sw1_top5=np.sort(D, 1)[:, :5],
        sw1_random_median=np.array(rand_med), sw1_pe_vs_electron=np.array(pe_vs_e),
        pe_index=sel, pe_angle3d=pe['angle3d'][sel], pe_angle_xy=pe['angle_xy'][sel],
        pe_edep=pe['images'][sel].sum((1, 2)),
    )
    np.savez_compressed(args.output, **out)
    print(f"Saved -> {args.output}")

    # ── report ──
    os.makedirs(OUT_PLOTS, exist_ok=True)
    gE = np.linalg.norm(out['mom'], axis=1)
    ratio = out['edep'] / out['pe_edep']
    q = lambda v: "  ".join(f"{x:.3f}" for x in np.percentile(v, [10, 50, 90]))  # noqa: E731
    lines = [
        f"SW1 look-alike photons for {len(sel)} p+e overlays (3D angle < {args.angle_max}°)",
        f"p+e: {args.pe}", f"photons: {photon_dir} ({len(ok)} with edep >= {args.min_edep} MeV)",
        f"output: {args.output}", "",
        "                                   p10    p50    p90",
        f"SW1(p+e, matched photon)         {q(out['sw1'])}",
        f"SW1(p+e, its 5th-nearest photon) {q(out['sw1_top5'][:, 4])}",
        f"SW1(p+e, random photon) median   {q(out['sw1_random_median'])}",
        f"SW1(p+e, its own electron alone) {q(out['sw1_pe_vs_electron'])}",
        f"photon edep / p+e edep           {q(ratio)}",
        f"matched photon E (MeV)           {'  '.join(f'{x:.1f}' for x in np.percentile(gE, [10, 50, 90]))}",
        f"matched photon edep (MeV)        {'  '.join(f'{x:.1f}' for x in np.percentile(out['edep'], [10, 50, 90]))}",
        f"p+e edep (MeV)                   {'  '.join(f'{x:.1f}' for x in np.percentile(out['pe_edep'], [10, 50, 90]))}",
    ]
    with open(os.path.join(OUT_PLOTS, 'match_photons.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    show = np.linspace(0, len(sel) - 1, min(12, len(sel))).astype(int)
    fig, axes = plt.subplots(len(show), 2, figsize=(5.2, 2.5 * len(show)))
    for r, k in enumerate(show):
        for c, img in enumerate((pe['images'][sel[k]], out['images'][k])):
            ax = axes[r, c]
            ax.imshow(np.where(img > 0, img, np.nan), origin='lower', cmap='viridis',
                      norm=LogNorm(vmin=0.005, vmax=max(float(img.max()), 0.01)), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(f"{out['pe_angle3d'][k]:.1f}°, {out['pe_edep'][k]:.0f} MeV", fontsize=8)
        axes[r, 1].set_ylabel(f"SW1 {out['sw1'][k]:.2f}, E={gE[k]:.0f}, dep {out['edep'][k]:.0f}", fontsize=8)
    axes[0, 0].set_title('p+e (log colour)'); axes[0, 1].set_title('SW1-nearest photon')
    fig.tight_layout()
    png = os.path.join(OUT_PLOTS, 'plot_match_photons.png')
    fig.savefig(png, dpi=110, bbox_inches='tight')
    print(f"Saved {png}")


if __name__ == '__main__':
    main()
