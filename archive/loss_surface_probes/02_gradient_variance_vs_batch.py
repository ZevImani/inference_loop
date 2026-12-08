"""
02_gradient_variance_vs_batch.py

Sweeps avg_grad_batch_size and measures the coefficient of variation
(std/mean) of the gradient norm at a fixed starting momentum.

The ideal 1/√B scaling is plotted as a reference.  If the measured CV
falls faster than 1/√B the gradients are correlated within a batch;
slower than 1/√B means the variance has a floor independent of batch size.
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


OUT_DIR     = os.path.join(os.path.dirname(__file__), "outputs", "02_gradient_variance_vs_batch")
SAMPLE_PATH = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
TRUTH_MOM   = (-391.2, -99.7, -217.9)

INIT_MOM    = (150.0, -80.0, 200.0)
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
N_OUTER     = 8     # independent gradient estimates per batch size
SCALE       = 500.0


def grad_for_batch(generator, batch_size, px_val, py_val, pz_val, target_img, device):
    """Returns (gx, gy, gz, gnorm, loss) for a single averaged-batch gradient step."""
    px = torch.tensor(px_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(py_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(pz_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)

    if batch_size == 1:
        img  = generator(px * SCALE, py * SCALE, pz * SCALE, fixed_z=False)
        loss = emd_loss_with_gradients(img, target_img)
    else:
        imgs   = generator(px * SCALE, py * SCALE, pz * SCALE, batch_size=batch_size)
        losses = torch.stack([emd_loss_with_gradients(imgs[i], target_img)
                              for i in range(batch_size)])
        loss   = losses.mean()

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
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                            ddim_steps_standard=50,
                                            ddim_steps_gradient=10)
    print("LDM loaded.\n")

    # results[bs] = list of (gx, gy, gz, gnorm, loss)
    results = {}
    for bs in BATCH_SIZES:
        print(f"batch_size={bs}  ({N_OUTER} outer reps)")
        runs = []
        for rep in range(N_OUTER):
            row = grad_for_batch(generator, bs, *INIT_MOM, target_img, device)
            runs.append(row)
            print(f"  rep {rep+1}: loss={row[4]:.4f}  |g|={row[3]:.4f}"
                  f"  (gx={row[0]:.4f}, gy={row[1]:.4f}, gz={row[2]:.4f})")
        results[bs] = runs

    np.save(os.path.join(OUT_DIR, "results.npy"), results)

    # ── Arrays ─────────────────────────────────────────────────────────────────
    norms  = np.array([[r[3] for r in results[bs]] for bs in BATCH_SIZES])
    gx_arr = np.array([[r[0] for r in results[bs]] for bs in BATCH_SIZES])
    gy_arr = np.array([[r[1] for r in results[bs]] for bs in BATCH_SIZES])
    gz_arr = np.array([[r[2] for r in results[bs]] for bs in BATCH_SIZES])

    mean_norm = norms.mean(axis=1)
    std_norm  = norms.std(axis=1)
    cv_norm   = std_norm / (mean_norm + 1e-8)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Gradient variance vs batch size  |  start={INIT_MOM} MeV\n"
        f"truth={TRUTH_MOM} MeV",
        fontsize=10,
    )

    ax = axes[0]
    ax.errorbar(BATCH_SIZES, mean_norm, yerr=std_norm, fmt='o-', capsize=5,
                color='steelblue', linewidth=1.5, label='mean ± std')
    for bs, reps in zip(BATCH_SIZES, norms):
        ax.scatter([bs] * len(reps), reps, color='steelblue', alpha=0.35, s=18, zorder=3)
    ax.set_xscale('log', base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("|∇p| (normalized units)")
    ax.set_title("Gradient norm (mean ± std)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(BATCH_SIZES, cv_norm, 'o-', color='tomato', linewidth=1.5, label='measured CV')
    # 1/√B ideal scaling anchored at batch_size=1
    cv_1  = cv_norm[0]
    ideal = [cv_1 / np.sqrt(bs) for bs in BATCH_SIZES]
    ax.plot(BATCH_SIZES, ideal, '--', color='gray', linewidth=1.5, label='1/√B  (ideal i.i.d.)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("std / mean")
    ax.set_title("Coefficient of variation\n(lower = less noisy gradient)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    for arr, label, color in [
        (np.abs(gx_arr), "|∂L/∂px|", 'tomato'),
        (np.abs(gy_arr), "|∂L/∂py|", 'seagreen'),
        (np.abs(gz_arr), "|∂L/∂pz|", 'mediumpurple'),
    ]:
        means = arr.mean(axis=1)
        stds  = arr.std(axis=1)
        ax.errorbar(BATCH_SIZES, means, yerr=stds, fmt='o-', capsize=4,
                    color=color, label=label, linewidth=1.5)
    ax.set_xscale('log', base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Component magnitude")
    ax.set_title("Per-component gradient magnitudes")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "gradient_variance_vs_batch.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
