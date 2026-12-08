"""
04_loss_vs_distance.py

Sample random momenta at concentric shells of distance from the truth
momentum and compute the EMD loss at each.  A monotone relationship is
a necessary (not sufficient) condition for SGD to converge reliably.

Deviation from monotonicity — high loss at small distances or low loss at
large distances — indicates multimodality or a loss landscape that isn't
well-correlated with the physical distance metric.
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


OUT_DIR     = os.path.join(os.path.dirname(__file__), "outputs", "04_loss_vs_distance")
SAMPLE_PATH = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
TRUTH_MOM   = np.array([-391.2, -99.7, -217.9])

SHELLS      = [50, 100, 150, 200, 300, 400, 500]   # MeV
N_PER_SHELL = 10   # random directions per shell
N_AVG       = 2    # LDM samples averaged per point (reduces diffusion noise)
RNG         = np.random.default_rng(42)


def random_unit_vector(rng):
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)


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
                                            ddim_steps_standard=20,
                                            ddim_steps_gradient=10)
    print("LDM loaded.\n")

    all_distances = []
    all_losses    = []
    shell_means   = {}
    shell_stds    = {}

    # Distance = 0: the truth momentum itself
    truth_losses = []
    print(f"r=0 (truth)  ({N_AVG * 2} samples)")
    for _ in range(N_AVG * 2):
        with torch.no_grad():
            img  = generator(*TRUTH_MOM.tolist())
            loss = emd_loss_with_gradients(img, target_img).item()
        truth_losses.append(loss)
    all_distances.extend([0.0] * len(truth_losses))
    all_losses.extend(truth_losses)
    shell_means[0] = float(np.mean(truth_losses))
    shell_stds[0]  = float(np.std(truth_losses))
    print(f"  loss = {shell_means[0]:.5f} ± {shell_stds[0]:.5f}")

    for shell_r in SHELLS:
        losses_shell = []
        print(f"\nr={shell_r} MeV  ({N_PER_SHELL} directions × {N_AVG} samples each)")
        for _ in range(N_PER_SHELL):
            p = TRUTH_MOM + shell_r * random_unit_vector(RNG)
            samples = []
            for _ in range(N_AVG):
                with torch.no_grad():
                    img  = generator(*p.tolist())
                    loss = emd_loss_with_gradients(img, target_img).item()
                samples.append(loss)
            mean_loss = float(np.mean(samples))
            losses_shell.append(mean_loss)
            all_distances.append(float(shell_r))
            all_losses.append(mean_loss)
            print(f"  p=({p[0]:+.0f},{p[1]:+.0f},{p[2]:+.0f})  loss={mean_loss:.5f}")
        shell_means[shell_r] = float(np.mean(losses_shell))
        shell_stds[shell_r]  = float(np.std(losses_shell))

    all_distances = np.array(all_distances)
    all_losses    = np.array(all_losses)
    np.save(os.path.join(OUT_DIR, "distances.npy"), all_distances)
    np.save(os.path.join(OUT_DIR, "losses.npy"),    all_losses)

    r_vals    = [0] + SHELLS
    mean_vals = np.array([shell_means[r] for r in r_vals])
    std_vals  = np.array([shell_stds.get(r, 0.0) for r in r_vals])

    # Pearson correlation: positive = loss grows with distance (desired)
    corr = float(np.corrcoef(all_distances, all_losses)[0, 1])
    print(f"\nPearson r(distance, loss) = {corr:.4f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"EMD loss vs distance from truth momentum\n"
        f"truth={TRUTH_MOM.tolist()} MeV  |  {N_PER_SHELL} directions × {N_AVG} samples per shell",
        fontsize=10,
    )

    ax = axes[0]
    ax.scatter(all_distances, all_losses, alpha=0.45, s=25, color='steelblue',
               label='individual points', zorder=2)
    ax.errorbar(r_vals, mean_vals, yerr=std_vals, fmt='o-', color='tomato',
                capsize=5, linewidth=2, label='shell mean ± std', zorder=3)
    ax.set_xlabel("|p − p_truth| (MeV)")
    ax.set_ylabel("EMD loss")
    ax.set_title("Loss vs distance  (scatter + shell mean)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.fill_between(r_vals, mean_vals - std_vals, mean_vals + std_vals,
                    alpha=0.25, color='tomato')
    ax.plot(r_vals, mean_vals, 'o-', color='tomato', linewidth=2)
    ax.set_xlabel("|p − p_truth| (MeV)")
    ax.set_ylabel("Mean EMD loss per shell")
    ax.set_title(f"Shell-averaged loss\nPearson r = {corr:.3f}  (1.0 = perfectly monotone)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "loss_vs_distance.png")
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
