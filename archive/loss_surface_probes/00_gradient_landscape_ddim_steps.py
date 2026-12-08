"""
00_gradient_landscape_ddim_steps.py

Gradient magnitude vs. ddim_steps_gradient.

Sweeps the number of DDIM steps used during backprop and measures the
resulting gradient norms on (px, py, pz) at a fixed starting momentum.
Each value is evaluated N_REPEATS times with fresh noise to characterise
both the mean signal and the stochastic variance.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os
import torch

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")
sys.path.append("/n/home11/zimani/inference_loop")

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config

from gradient_guided.gradient_mcmc_production import (
    DifferentiableLDMGenerator,
    emd_loss_with_gradients,
)

OUT_DIR         = os.path.join(os.path.dirname(__file__), "outputs", "00_gradient_landscape_ddim_steps")
CONFIG_PATH     = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CHECKPOINT_PATH = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
SAMPLE_PATH     = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
TRUTH_MOM       = (-391.2, -99.7, -217.9)   # MeV

METAPARAM_NAME   = "ddim_steps_gradient"
METAPARAM_VALUES = [5, 10, 15, 20, 25, 30, 40, 50]
N_REPEATS        = 5
INIT_MOM         = (150.0, -80.0, 200.0)   # MeV
SCALE            = 500.0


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


def compute_gradients(generator, px_val, py_val, pz_val, target_img, device):
    """One gradient evaluation. Returns (gx, gy, gz, grad_norm, loss)."""
    px = torch.tensor(px_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(py_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(pz_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)

    img  = generator(px * SCALE, py * SCALE, pz * SCALE, fixed_z=False)
    loss = emd_loss_with_gradients(img, target_img)
    loss.backward()

    gx    = px.grad.item() if px.grad is not None else 0.0
    gy    = py.grad.item() if py.grad is not None else 0.0
    gz    = pz.grad.item() if pz.grad is not None else 0.0
    gnorm = float(np.sqrt(gx**2 + gy**2 + gz**2))
    return gx, gy, gz, gnorm, loss.item()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_file = open(os.path.join(OUT_DIR, "run.log"), "w")
    sys.stdout = _Tee(sys.__stdout__, log_file)

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")

        raw_img    = np.load(SAMPLE_PATH, allow_pickle=True).item()['image']
        target_img = torch.tensor(raw_img, dtype=torch.float32).to(device)
        print(f"Target: {SAMPLE_PATH}")
        print(f"Truth momentum : {TRUTH_MOM} MeV")
        print(f"Start momentum : {INIT_MOM} MeV")
        print(f"Momentum error : {np.linalg.norm(np.array(INIT_MOM) - np.array(TRUTH_MOM)):.1f} MeV\n")

        print("Loading LDM...")
        config = OmegaConf.load(CONFIG_PATH)
        pl_sd  = torch.load(CHECKPOINT_PATH, map_location="cpu")
        ldm    = instantiate_from_config(config.model)
        ldm.load_state_dict(pl_sd["state_dict"], strict=False)
        ldm.to(device).eval()
        print("LDM loaded.\n")

        generator = DifferentiableLDMGenerator(
            ldm, device=str(device),
            ddim_steps_standard=50,
            ddim_steps_gradient=10,
        )

        results = {}
        for val in METAPARAM_VALUES:
            generator.ddim_steps_gradient = val
            print(f"{METAPARAM_NAME}={val:3d}  ({N_REPEATS} reps)")
            runs = []
            for rep in range(N_REPEATS):
                row = compute_gradients(generator, *INIT_MOM, target_img, device)
                runs.append(row)
                print(f"  rep {rep+1}: loss={row[4]:.5f}  |g|={row[3]:.4f}"
                      f"  (gx={row[0]:.4f}, gy={row[1]:.4f}, gz={row[2]:.4f})")
            results[val] = runs

        vals   = METAPARAM_VALUES
        norms  = np.array([[r[3] for r in results[v]] for v in vals])
        gx_arr = np.array([[r[0] for r in results[v]] for v in vals])
        gy_arr = np.array([[r[1] for r in results[v]] for v in vals])
        gz_arr = np.array([[r[2] for r in results[v]] for v in vals])

        np.save(os.path.join(OUT_DIR, f"gradient_landscape_{METAPARAM_NAME}_data.npy"), results)

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle(
            f"Gradient magnitude vs. {METAPARAM_NAME}\n"
            f"start: {INIT_MOM} MeV    truth: {TRUTH_MOM} MeV    "
            f"|Δp|={np.linalg.norm(np.array(INIT_MOM)-np.array(TRUTH_MOM)):.0f} MeV",
            fontsize=11,
        )

        panel_data = [
            (axes[0, 0], norms,           "|∇p| (total)", "steelblue"),
            (axes[0, 1], np.abs(gx_arr),  "|∂L/∂px|",    "tomato"),
            (axes[1, 0], np.abs(gy_arr),  "|∂L/∂py|",    "seagreen"),
            (axes[1, 1], np.abs(gz_arr),  "|∂L/∂pz|",    "mediumpurple"),
        ]

        for ax, arr, label, color in panel_data:
            mean = arr.mean(axis=1)
            std  = arr.std(axis=1)
            ax.errorbar(vals, mean, yerr=std, fmt='o-', capsize=5, color=color, linewidth=1.5)
            for v, reps in zip(vals, arr):
                ax.scatter([v] * len(reps), reps, color=color, alpha=0.35, s=18, zorder=3)
            ax.set_xlabel(METAPARAM_NAME)
            ax.set_ylabel(label)
            ax.set_title(f"{label}  (mean ± std, n={N_REPEATS})")
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_png = os.path.join(OUT_DIR, f"gradient_landscape_{METAPARAM_NAME}.png")
        plt.savefig(out_png, dpi=150)
        print(f"\nPlot saved: {out_png}")
        print(f"Raw data saved: {OUT_DIR}/gradient_landscape_{METAPARAM_NAME}_data.npy")

    finally:
        sys.stdout = sys.__stdout__
        log_file.close()


if __name__ == "__main__":
    main()
