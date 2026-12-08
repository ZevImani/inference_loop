"""
01_loss_surface_slice.py

Compute the EMD loss on a 2D grid sweeping px and py around the truth
momentum (pz fixed at truth).  No gradient computation — pure forward
passes.  Reveals whether the surface is convex, flat, or multimodal.

N_AVG samples are averaged per grid point to reduce diffusion noise.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os
import torch
import warnings
warnings.filterwarnings("ignore")

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")
sys.path.append("/n/home11/zimani/inference_loop")

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from gradient_guided.gradient_mcmc_production import (
    DifferentiableLDMGenerator, emd_loss_with_gradients,
)


class _Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


OUT_DIR     = os.path.join(os.path.dirname(__file__), "outputs", "01_loss_surface_slice")
SAMPLE_PATH = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
TRUTH_MOM   = (-391.2, -99.7, -217.9)   # MeV
INIT_MOM    = (150.0, -80.0, 200.0)     # SGD starting point

N_GRID  = 10     # grid points per axis (10×10 = 100 evaluations)
N_AVG   = 3      # LDM samples averaged per grid point
RANGE   = 400.0  # ± MeV around truth for each axis


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_file = open(os.path.join(OUT_DIR, "run.log"), "w")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    try:
        _main()
    finally:
        sys.stdout = sys.__stdout__
        log_file.close()


def _main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    raw_img    = np.load(SAMPLE_PATH, allow_pickle=True).item()['image']
    target_img = torch.tensor(raw_img, dtype=torch.float32).to(device)

    print("Loading LDM...")
    config = OmegaConf.load(CONFIG_PATH)
    pl_sd  = torch.load(CKPT_PATH, map_location="cpu")
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd["state_dict"], strict=False)
    ldm.to(device).eval()
    # Fewer DDIM steps for speed; no gradients needed here
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                            ddim_steps_standard=20,
                                            ddim_steps_gradient=10)
    print("LDM loaded.\n")

    px_truth, py_truth, pz_truth = TRUTH_MOM
    px_vals = np.linspace(px_truth - RANGE, px_truth + RANGE, N_GRID)
    py_vals = np.linspace(py_truth - RANGE, py_truth + RANGE, N_GRID)

    loss_grid = np.zeros((N_GRID, N_GRID))
    total = N_GRID * N_GRID
    for i, px in enumerate(px_vals):
        for j, py in enumerate(py_vals):
            samples = []
            for _ in range(N_AVG):
                with torch.no_grad():
                    img  = generator(float(px), float(py), float(pz_truth))
                    loss = emd_loss_with_gradients(img, target_img).item()
                samples.append(loss)
            loss_grid[i, j] = float(np.mean(samples))
            done = i * N_GRID + j + 1
            print(f"  [{done:3d}/{total}]  px={px:+.0f}  py={py:+.0f}"
                  f"  → loss={loss_grid[i,j]:.4f}")

    np.save(os.path.join(OUT_DIR, "loss_grid.npy"), loss_grid)
    np.save(os.path.join(OUT_DIR, "px_vals.npy"), px_vals)
    np.save(os.path.join(OUT_DIR, "py_vals.npy"), py_vals)

    # ── Plot ──────────────────────────────────────────────────────────────────
    PY, PX = np.meshgrid(py_vals, px_vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"EMD loss surface — px vs py  (pz={pz_truth:.0f} MeV fixed,  avg {N_AVG} samples/pt)\n"
        f"truth={TRUTH_MOM}  start={INIT_MOM}",
        fontsize=10,
    )

    ax = axes[0]
    im = ax.imshow(
        loss_grid,
        origin='lower',
        extent=[py_vals[0], py_vals[-1], px_vals[0], px_vals[-1]],
        aspect='auto',
        cmap='viridis',
    )
    plt.colorbar(im, ax=ax, label='EMD loss')
    ax.scatter([py_truth], [px_truth], color='red',   marker='*', s=250, zorder=5, label='truth')
    ax.scatter([INIT_MOM[1]], [INIT_MOM[0]], color='white', marker='o', s=80, zorder=5, label='start')
    ax.set_xlabel("py (MeV)")
    ax.set_ylabel("px (MeV)")
    ax.set_title("Heatmap")
    ax.legend()

    ax = axes[1]
    cs = ax.contourf(PY, PX, loss_grid, levels=15, cmap='viridis')
    plt.colorbar(cs, ax=ax, label='EMD loss')
    ax.contour(PY, PX, loss_grid, levels=15, colors='white', linewidths=0.4, alpha=0.5)
    ax.scatter([py_truth], [px_truth], color='red',   marker='*', s=250, zorder=5, label='truth')
    ax.scatter([INIT_MOM[1]], [INIT_MOM[0]], color='white', marker='o', s=80, zorder=5, label='start')
    ax.set_xlabel("py (MeV)")
    ax.set_ylabel("px (MeV)")
    ax.set_title("Contours")
    ax.legend()

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "loss_surface_slice.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
