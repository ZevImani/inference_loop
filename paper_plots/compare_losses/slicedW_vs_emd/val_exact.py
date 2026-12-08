"""
val_exact.py

Exact EMD (POT network simplex) vs the approximations on val pairs: Sinkhorn EMD
(emd_loss_with_gradients, blur=0.01) and sliced Wasserstein at several L.  Same
N_TARGETS × N_OTHERS val pairs as section 2 of slicedW_vs_emd.py.

Usage
  python val_exact.py              # compute + plot (GPU)
  python val_exact.py --plot-only  # replot from val_exact_results.npz

Outputs (written next to this script)
  plot_val_exact.png
  val_exact_results.npz
"""

import os
import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from sweeps_nproj import exact_emd

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))
VAL_DIR    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
RESULTS    = os.path.join(OUT_DIR, "val_exact_results.npz")

SW_NPROJ   = [4, 16, 64, 256]  # projection counts computed and saved
SW_PLOT    = 64                # n_proj shown in the plot
N_TARGETS  = 8                 # same pairs as section 2 of slicedW_vs_emd.py
N_OTHERS   = 128
N_LOAD     = 136               # = n_needed in slicedW_vs_emd.py, so indices match


# ── Compute ────────────────────────────────────────────────────────────────────
def run():
    import torch
    from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    imgs, moms, i = [], [], 0
    while sum(len(x) for x in imgs) < N_LOAD:
        imgs.append(np.load(os.path.join(VAL_DIR, f"batch_{i}.npy")))
        moms.append(np.load(os.path.join(VAL_DIR, f"batch_mom_{i}.npy")))
        i += 1
    val_imgs = np.concatenate(imgs).astype(np.float32)
    val_moms = np.concatenate(moms).astype(np.float32)
    nonempty = val_imgs.reshape(len(val_imgs), -1).sum(1) > 0               # drop empty images
    val_imgs, val_moms = val_imgs[nonempty], val_moms[nonempty]
    val_t = torch.tensor(val_imgs, device=device)

    n_pairs = N_TARGETS * N_OTHERS
    exact, sink = np.zeros(n_pairs), np.zeros(n_pairs)
    sw = np.zeros((len(SW_NPROJ), n_pairs))
    pair_idx = np.zeros((n_pairs, 2), int)                                  # (target, other) val index
    k = 0
    with torch.no_grad():
        for ti in range(N_TARGETS):
            tgt = val_t[ti]
            for oi in range(N_TARGETS, N_TARGETS + N_OTHERS):
                x = val_t[oi]
                exact[k] = exact_emd(x, tgt)
                sink[k]  = float(emd_loss_with_gradients(x, tgt))
                for li, n in enumerate(SW_NPROJ):
                    sw[li, k] = float(sliced_wasserstein_loss(x, tgt, n_proj=n))
                pair_idx[k] = ti, oi
                k += 1
            print(f"  target {ti + 1}/{N_TARGETS} done")

    for name, v in [('Sinkhorn EMD', sink)] + [(f'SW L={n}', sw[li]) for li, n in enumerate(SW_NPROJ)]:
        r = v / np.maximum(exact, 1e-12)
        print(f"  {name:<13s} vs exact:  Spearman = {spearmanr(exact, v)[0]:.4f}   ratio median = "
              f"{np.median(r):.3f}  10–90% = [{np.percentile(r, 10):.3f}, {np.percentile(r, 90):.3f}]")

    np.savez(RESULTS, exact=exact, sinkhorn=sink, sw=sw, sw_nproj=np.array(SW_NPROJ),
             pair_idx=pair_idx, dp=np.linalg.norm(val_moms[pair_idx[:, 1]] - val_moms[pair_idx[:, 0]], axis=1))
    return exact, sink, sw, np.array(SW_NPROJ)


# ── Plot ───────────────────────────────────────────────────────────────────────
def plot(exact, sink, sw, sw_nproj):
    sw_p = sw[list(sw_nproj).index(SW_PLOT)]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(exact, sink, s=6, alpha=0.5, color='tab:red',
               label=f'Sinkhorn EMD   ρ_s = {spearmanr(exact, sink)[0]:.3f}')
    ax.scatter(exact, sw_p, s=6, alpha=0.5, color='tab:blue',
               label=f'SW (L={SW_PLOT})   ρ_s = {spearmanr(exact, sw_p)[0]:.3f}')
    lim = [0, max(exact.max(), sink.max(), sw_p.max()) * 1.05]
    ax.plot(lim, lim, 'k--', lw=0.8, label='y = x')
    ax.plot(lim, [2 / np.pi * l for l in lim], 'k:', lw=0.8, label='y = (2/π)x')
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('exact EMD (W1, network simplex)')
    ax.set_ylabel('approximate EMD')
    ax.set_title(f"Val pairs: {N_TARGETS} targets × {N_OTHERS} images", fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_val_exact.png"), dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == "__main__":
    if '--plot-only' in sys.argv:
        r = np.load(RESULTS)
        exact, sink, sw, sw_nproj = r['exact'], r['sinkhorn'], r['sw'], r['sw_nproj']
    else:
        print("── Val pairs: exact EMD vs Sinkhorn EMD vs SW ──")
        exact, sink, sw, sw_nproj = run()
    plot(exact, sink, sw, sw_nproj)
    print(f"\nSaved plot + results to {OUT_DIR}")
