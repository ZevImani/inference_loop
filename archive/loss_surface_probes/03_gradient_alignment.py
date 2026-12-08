"""
03_gradient_alignment.py

Runs a short SGD loop and at each step records the angle between
−∇L (the update direction) and the vector pointing from the current
momentum toward the truth.

If the angle stays below 90°, EMD is a reliable proxy for momentum
recovery at that point in the trajectory.  Angles > 90° mean the
optimizer is being pushed away from truth.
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


OUT_DIR     = os.path.join(os.path.dirname(__file__), "outputs", "03_gradient_alignment")
SAMPLE_PATH = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
TRUTH_MOM   = np.array([-391.2, -99.7, -217.9])
INIT_MOM    = np.array([150.0, -80.0, 200.0])

N_ITER        = 30
LEARNING_RATE = 0.1      # normalized space — matches run_sgd.py
LR_MIN        = 0.001
GRAD_CLIP     = 1.0      # normalized — matches run_sgd.py
BATCH_SIZE    = 8        # smaller than run_sgd.py default for speed
SCALE         = 500.0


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
    print(f"Start: {INIT_MOM} MeV   Truth: {TRUTH_MOM} MeV")
    print(f"Initial error: {np.linalg.norm(INIT_MOM - TRUTH_MOM):.1f} MeV\n")

    px = torch.tensor(INIT_MOM[0] / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(INIT_MOM[1] / SCALE, dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(INIT_MOM[2] / SCALE, dtype=torch.float32, requires_grad=True, device=device)

    optimizer = torch.optim.SGD([px, py, pz], lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_ITER, eta_min=LR_MIN)

    losses      = []
    errors      = []      # |p − p_truth| in MeV
    angles_deg  = []      # angle between −∇L and direction toward truth
    grad_norms  = []
    mom_history = []

    for it in range(N_ITER):
        optimizer.zero_grad()
        # Mirror the dynamic DDIM ramp from run_sgd.py
        frac = it / N_ITER
        generator.ddim_steps_gradient = int(10 + frac * 20)

        if BATCH_SIZE > 1:
            imgs   = generator(px * SCALE, py * SCALE, pz * SCALE, batch_size=BATCH_SIZE)
            losses_b = torch.stack([emd_loss_with_gradients(imgs[i], target_img)
                                    for i in range(BATCH_SIZE)])
            loss = losses_b.mean()
        else:
            img  = generator(px * SCALE, py * SCALE, pz * SCALE)
            loss = emd_loss_with_gradients(img, target_img)

        loss.backward()

        # Raw gradient in MeV (un-normalize for geometric interpretation)
        gx_raw = (px.grad.item() if px.grad is not None else 0.0) / SCALE
        gy_raw = (py.grad.item() if py.grad is not None else 0.0) / SCALE
        gz_raw = (pz.grad.item() if pz.grad is not None else 0.0) / SCALE
        grad_vec = np.array([gx_raw, gy_raw, gz_raw])
        gnorm_raw = float(np.linalg.norm(grad_vec))

        # Direction from current momentum toward truth
        current_mom = np.array([px.item() * SCALE, py.item() * SCALE, pz.item() * SCALE])
        to_truth    = TRUTH_MOM - current_mom
        dist        = float(np.linalg.norm(to_truth))

        # Angle between −∇L (the step direction) and the to-truth vector
        if gnorm_raw > 1e-10 and dist > 1e-2:
            cos_a = float(np.dot(-grad_vec, to_truth)) / (gnorm_raw * dist)
            cos_a = float(np.clip(cos_a, -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cos_a)))
        else:
            angle = float('nan')

        # Gradient clipping in normalized space
        gnorm_norm = float(np.sqrt(sum(
            (p.grad.item() ** 2 if p.grad is not None else 0.0) for p in [px, py, pz]
        )))
        if gnorm_norm > GRAD_CLIP:
            scale = GRAD_CLIP / gnorm_norm
            for p in [px, py, pz]:
                if p.grad is not None:
                    p.grad.data.mul_(scale)

        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        errors.append(dist)
        angles_deg.append(angle)
        grad_norms.append(gnorm_raw * SCALE)
        mom_history.append(current_mom.copy())

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Iter {it+1:3d}: loss={loss.item():.5f}  |Δp|={dist:.1f} MeV  "
              f"angle={angle:5.1f}°  |g|={gnorm_raw*SCALE:.2f} MeV  lr={current_lr:.5f}")

    np.save(os.path.join(OUT_DIR, "losses.npy"),      np.array(losses))
    np.save(os.path.join(OUT_DIR, "errors.npy"),      np.array(errors))
    np.save(os.path.join(OUT_DIR, "angles_deg.npy"),  np.array(angles_deg))
    np.save(os.path.join(OUT_DIR, "mom_history.npy"), np.array(mom_history))

    iters = np.arange(1, N_ITER + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Gradient alignment with truth  |  batch_size={BATCH_SIZE}\n"
        f"start={INIT_MOM.tolist()} MeV    truth={TRUTH_MOM.tolist()} MeV",
        fontsize=10,
    )

    ax = axes[0, 0]
    ax.plot(iters, angles_deg, 'o-', color='darkorange', linewidth=1.5)
    ax.axhline(90, linestyle='--', color='gray', linewidth=1.2, label='90° (perpendicular)')
    ax.fill_between(iters, 0, 90, alpha=0.07, color='seagreen', label='pointing toward truth')
    ax.fill_between(iters, 90, 180, alpha=0.07, color='tomato', label='pointing away from truth')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Angle (degrees)")
    ax.set_title("Angle between −∇L and direction to truth\n(<90° = update moves toward truth)")
    ax.set_ylim(0, 180)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(iters, losses, 'o-', color='steelblue', linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("EMD loss")
    ax.set_title("Loss vs iteration")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(iters, errors, 'o-', color='seagreen', linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("|p − p_truth| (MeV)")
    ax.set_title("Momentum error vs iteration")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    mom_arr = np.array(mom_history)
    for k, (label, color) in enumerate(
        [('px', 'tomato'), ('py', 'seagreen'), ('pz', 'mediumpurple')]
    ):
        ax.plot(iters, mom_arr[:, k], '-o', color=color, markersize=3,
                linewidth=1.5, label=label)
        ax.axhline(TRUTH_MOM[k], linestyle='--', color=color, alpha=0.5,
                   label=f"{label} truth")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Momentum (MeV)")
    ax.set_title("Momentum trajectory vs truth")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "gradient_alignment.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
