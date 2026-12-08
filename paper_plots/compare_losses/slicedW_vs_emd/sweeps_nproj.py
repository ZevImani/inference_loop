"""
sweeps_nproj.py

Re-run of section 3 of slicedW_vs_emd.py (LDM momentum sweeps) without L2 and with
sliced Wasserstein at several projection counts L.  Same val events (same SEED and
val loading as slicedW_vs_emd.py), same fixed noise, same sweep grid.

Usage
  python sweeps_nproj.py              # generate + plot (GPU)
  python sweeps_nproj.py --plot-only  # replot from sweeps_nproj_results.npz

Outputs (written next to this script)
  plot_ldm_sweeps_nproj.png
  sweeps_nproj_results.npz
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

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
VAL_DIR     = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
RESULTS     = os.path.join(OUT_DIR, "sweeps_nproj_results.npz")
SEED        = 0

SW_NPROJ    = [4, 16, 64, 256]  # projection counts to compare
N_EVENTS    = 4                 # val momenta to sweep around
SWEEP_RANGE = 300.0             # MeV/c, ± around truth
N_SWEEP     = 25
DDIM_STEPS  = 50
NOISE_SEED  = 7
N_LOAD      = 136               # = n_needed in slicedW_vs_emd.py, so event_ids match

LOSS_NAMES  = ['EMD exact', 'EMD'] + [f'SW L={n}' for n in SW_NPROJ]
L_COLORS    = {'EMD exact': 'k', 'EMD': 'tab:red',
               **{f'SW L={n}': plt.cm.Blues(c) for n, c in zip(SW_NPROJ, np.linspace(0.35, 0.95, len(SW_NPROJ)))}}


def exact_emd(generated_img, target_img):
    """Exact W1 (POT network simplex) on the same normalized pixel-grid weights and
    Euclidean cost as emd_loss_with_gradients, restricted to each image's support."""
    import ot
    g = generated_img.detach().double().cpu().numpy().ravel()
    t = target_img.detach().double().cpu().numpy().ravel()
    H, W = generated_img.shape[-2:]
    pos = np.stack(np.meshgrid(np.arange(H), np.arange(W), indexing='ij'), -1).reshape(-1, 2).astype(np.float64)
    gi, ti = g > 0, t > 0
    a, b = g[gi] / g[gi].sum(), t[ti] / t[ti].sum()
    M = ot.dist(pos[gi], pos[ti], metric='euclidean')
    return ot.emd2(a, b, M, numItermax=10_000_000)


# ── Generate sweeps ────────────────────────────────────────────────────────────
def run_sweeps():
    import torch
    from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss
    from protoninfer.model import DifferentiableLDMGenerator, load_ldm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    imgs, moms, i = [], [], 0
    while sum(len(x) for x in imgs) < N_LOAD:
        imgs.append(np.load(os.path.join(VAL_DIR, f"batch_{i}.npy")))
        moms.append(np.load(os.path.join(VAL_DIR, f"batch_mom_{i}.npy")))
        i += 1
    val_imgs = np.concatenate(imgs).astype(np.float32)
    val_moms = np.concatenate(moms).astype(np.float32)
    val_moms = val_moms[val_imgs.reshape(len(val_imgs), -1).sum(1) > 0]   # drop empty images

    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=device, ddim_steps_standard=DDIM_STEPS)

    def generate(p):
        torch.manual_seed(NOISE_SEED)
        with torch.no_grad():
            return generator(*[float(v) for v in p]).float()

    losses = {'EMD exact': exact_emd, 'EMD': lambda x, y: emd_loss_with_gradients(x, y)}
    for n in SW_NPROJ:
        losses[f'SW L={n}'] = lambda x, y, n=n: sliced_wasserstein_loss(x, y, n_proj=n)

    deltas    = np.linspace(-SWEEP_RANGE, SWEEP_RANGE, N_SWEEP)
    event_ids = np.random.default_rng(SEED).choice(len(val_moms), size=N_EVENTS, replace=False)
    sweep     = np.zeros((N_EVENTS, 3, len(losses), N_SWEEP))  # [event, axis, loss, step]
    tgt_imgs  = np.zeros((N_EVENTS, 64, 64), np.float32)
    gen_imgs  = np.zeros((N_EVENTS, 3, N_SWEEP, 64, 64), np.float32)

    for ei, idx in enumerate(event_ids):
        p_true = val_moms[idx]
        tgt = generate(p_true)
        tgt_imgs[ei] = tgt.squeeze().cpu().numpy()
        print(f"  event {ei}: p = ({p_true[0]:+.0f}, {p_true[1]:+.0f}, {p_true[2]:+.0f})")
        for ax_i in range(3):
            for si, d in enumerate(deltas):
                p = p_true.copy(); p[ax_i] += d
                gen = generate(p)
                gen_imgs[ei, ax_i, si] = gen.squeeze().cpu().numpy()
                for li, fn in enumerate(losses.values()):
                    sweep[ei, ax_i, li, si] = float(fn(gen, tgt))
            argmins = {name: deltas[np.argmin(sweep[ei, ax_i, li])] for li, name in enumerate(losses)}
            print(f"    {'xyz'[ax_i]}-sweep argmin Δ: " +
                  "  ".join(f"{k}={v:+.0f}" for k, v in argmins.items()))

    ex = sweep[:, :, 0]
    nz = ex > 1e-6
    for li, name in enumerate(losses):
        if li:
            r = sweep[:, :, li][nz] / ex[nz]
            print(f"  {name:<10s} / EMD exact   median = {np.median(r):.3f}   10–90% = "
                  f"[{np.percentile(r, 10):.3f}, {np.percentile(r, 90):.3f}]")

    np.savez(RESULTS, sweep=sweep, sweep_deltas=deltas, sweep_losses=np.array(LOSS_NAMES),
             sweep_moms=val_moms[event_ids], tgt_imgs=tgt_imgs, gen_imgs=gen_imgs)
    return sweep, deltas, val_moms[event_ids]


# ── Plot ───────────────────────────────────────────────────────────────────────
def plot(sweep, deltas, sweep_moms):
    fig, axes = plt.subplots(N_EVENTS, 3, figsize=(14, 3.1 * N_EVENTS), squeeze=False)
    for ei, p_true in enumerate(sweep_moms):
        for ax_i in range(3):
            ax = axes[ei, ax_i]
            for li, name in enumerate(LOSS_NAMES):
                c = sweep[ei, ax_i, li]
                emd = name.startswith('EMD')
                ax.plot(deltas, c / max(c.max(), 1e-12), color=L_COLORS[name], lw=1.8 if emd else 1.4,
                        ls='--' if name == 'EMD exact' else '-', marker='o', markersize=3 if emd else 2,
                        label=name, zorder=3 if emd else 2)
            ax.axvline(0, color='k', lw=0.8, ls='--')
            ax.set_ylim(0, 1.05)
            if ei == 0:
                ax.set_title(f"sweep p{'xyz'[ax_i]}", fontsize=11, fontweight='bold')
            if ei == N_EVENTS - 1:
                ax.set_xlabel('Δ from truth (MeV/c)')
            if ax_i == 0:
                ax.set_ylabel(f"({p_true[0]:+.0f}, {p_true[1]:+.0f}, {p_true[2]:+.0f})\nloss / max", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Exact EMD vs Sinkhorn EMD vs sliced Wasserstein (L projections) along single-component momentum offsets"
                 "  (LDM target at truth, fixed noise)", fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_ldm_sweeps_nproj.png"), dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == "__main__":
    if '--plot-only' in sys.argv:
        r = np.load(RESULTS)
        sweep, deltas, sweep_moms = r['sweep'], r['sweep_deltas'], r['sweep_moms']
    else:
        print("── LDM momentum sweeps (EMD + SW at several L) ──")
        sweep, deltas, sweep_moms = run_sweeps()
    plot(sweep, deltas, sweep_moms)
    print(f"\nSaved plot + results to {OUT_DIR}")
