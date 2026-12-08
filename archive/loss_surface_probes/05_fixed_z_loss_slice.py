"""
05_fixed_z_loss_slice.py

With fixed_z=True the loss becomes a deterministic function of momentum
for a given noise draw.  Sweeps px along a 1D slice through truth
(py=py_truth, pz=pz_truth) for N_Z_DRAWS independent z draws, and
computes both the loss and ∂L/∂px at each point.

Shows:
  - Whether the per-draw surface has a minimum near truth
  - How much the shape varies between noise draws (landscape roughness)
  - Whether the mean gradient changes sign at the right place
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


OUT_DIR     = os.path.join(os.path.dirname(__file__), "outputs", "05_fixed_z_loss_slice")
SAMPLE_PATH = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
TRUTH_MOM   = (-391.2, -99.7, -217.9)

N_PX       = 30     # points along the px slice
PX_RANGE   = 400.0  # ± MeV around truth_px
N_Z_DRAWS  = 4      # independent fixed-z realizations
SCALE      = 500.0


def eval_point_with_grad(generator, px_val, py_val, pz_val, target_img, device):
    """Loss and ∂L/∂px at one point with the generator's current fixed z."""
    px  = torch.tensor(px_val / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    img = generator(px * SCALE, float(py_val), float(pz_val), fixed_z=True)
    loss = emd_loss_with_gradients(img, target_img)
    loss.backward()
    gx = px.grad.item() if px.grad is not None else 0.0
    return loss.item(), gx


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
    # More DDIM steps here for smoother per-draw surfaces
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                            ddim_steps_standard=50,
                                            ddim_steps_gradient=15)
    print("LDM loaded.\n")

    px_truth, py_truth, pz_truth = TRUTH_MOM
    px_vals = np.linspace(px_truth - PX_RANGE, px_truth + PX_RANGE, N_PX)

    all_losses = []   # [N_Z_DRAWS, N_PX]
    all_grads  = []   # [N_Z_DRAWS, N_PX]

    for z_idx in range(N_Z_DRAWS):
        generator._fixed_z = None   # force a new noise draw for this curve
        print(f"\nFixed-z draw {z_idx + 1}/{N_Z_DRAWS}")
        losses_z = []
        grads_z  = []
        for px_val in px_vals:
            loss, gx = eval_point_with_grad(
                generator, px_val, py_truth, pz_truth, target_img, device
            )
            losses_z.append(loss)
            grads_z.append(gx)
            print(f"  px={px_val:+.0f}  loss={loss:.5f}  ∂L/∂px={gx:+.5f}")
        all_losses.append(losses_z)
        all_grads.append(grads_z)

    all_losses = np.array(all_losses)   # [N_Z_DRAWS, N_PX]
    all_grads  = np.array(all_grads)
    np.save(os.path.join(OUT_DIR, "px_vals.npy"),    px_vals)
    np.save(os.path.join(OUT_DIR, "all_losses.npy"), all_losses)
    np.save(os.path.join(OUT_DIR, "all_grads.npy"),  all_grads)

    mean_loss = all_losses.mean(axis=0)
    std_loss  = all_losses.std(axis=0)
    mean_grad = all_grads.mean(axis=0)

    # ── Plot ──────────────────────────────────────────────────────────────────
    colors = plt.cm.tab10(np.linspace(0, 0.5, N_Z_DRAWS))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Fixed-z 1D loss slice along px  (py={py_truth:.0f}, pz={pz_truth:.0f} MeV fixed)\n"
        f"truth px={px_truth:.1f} MeV    ddim_steps_gradient=15    {N_Z_DRAWS} noise draws",
        fontsize=10,
    )

    # Panel 1: individual loss curves per noise draw
    ax = axes[0]
    for z_idx, (losses_z, color) in enumerate(zip(all_losses, colors)):
        ax.plot(px_vals, losses_z, '-o', color=color, markersize=3,
                linewidth=1.5, label=f"z draw {z_idx + 1}")
    ax.axvline(px_truth, color='red', linestyle='--', linewidth=1.5, label='px truth')
    ax.set_xlabel("px (MeV)")
    ax.set_ylabel("EMD loss")
    ax.set_title("Loss per noise draw\n(shows landscape roughness)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: mean loss ± std + zero-crossing of mean gradient
    ax = axes[1]
    ax.fill_between(px_vals, mean_loss - std_loss, mean_loss + std_loss,
                    alpha=0.3, color='steelblue', label='±1 std across draws')
    ax.plot(px_vals, mean_loss, '-', color='steelblue', linewidth=2, label='mean loss')
    ax.axvline(px_truth, color='red', linestyle='--', linewidth=1.5, label='px truth')
    ax.set_xlabel("px (MeV)")
    ax.set_ylabel("EMD loss")
    ax.set_title("Mean loss ± std across noise draws")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: mean gradient ∂L/∂px — should cross zero at truth if surface is correct
    ax = axes[2]
    ax2 = ax.twinx()
    ax.fill_between(px_vals, mean_loss - std_loss, mean_loss + std_loss,
                    alpha=0.2, color='steelblue')
    ax.plot(px_vals, mean_loss, '-', color='steelblue', linewidth=1.5, label='mean loss')
    ax2.plot(px_vals, mean_grad, '--', color='tomato', linewidth=1.8, label='mean ∂L/∂px')
    ax2.axhline(0, color='tomato', alpha=0.4, linewidth=0.8)
    ax2.axvline(px_truth, color='red', linestyle='--', linewidth=1.5)
    ax.set_xlabel("px (MeV)")
    ax.set_ylabel("EMD loss", color='steelblue')
    ax2.set_ylabel("∂L/∂px (mean)", color='tomato')
    ax.set_title("Mean loss + gradient\n(gradient should cross 0 at truth)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fixed_z_loss_slice.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
