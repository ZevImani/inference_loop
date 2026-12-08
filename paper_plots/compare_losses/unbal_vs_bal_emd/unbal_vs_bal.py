"""
momentum_approach.py

Sweeps px, py in a circular arc from (-300, -300) to near (300, 300),
holding pz=100 fixed, and generates an LDM image at each step.

Outputs two files:
  plot_momentum_approach.png       — image strip with Unbal. EMD / Bal. EMD labels
  plot_momentum_approach_curve.png — arc-angle vs distance plot
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from helper_inference import DifferentiableLDMGenerator, emd_loss_with_gradients


def unbalanced_emd(img1_np, img2_np, reg=0.05, reg_m=0.5):
    """Unbalanced EMD (Sinkhorn) between two images using POT."""
    a2d = np.squeeze(img1_np).astype(np.float64)
    b2d = np.squeeze(img2_np).astype(np.float64)
    h, w = a2d.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    coords = np.stack([yy.ravel(), xx.ravel()], axis=1).astype(np.float64)
    M = ot.dist(coords, coords)
    M /= M.max()
    a = np.maximum(a2d.ravel(), 0)
    b = np.maximum(b2d.ravel(), 0)
    return float(ot.unbalanced.sinkhorn_unbalanced2(a, b, M, reg=reg, reg_m=reg_m))

# ── Config ─────────────────────────────────────────────────────────────────────
LDM_CONFIG = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
OUT_STRIP  = "./plot_momentum_approach.png"
OUT_CURVE  = "./plot_momentum_approach_curve.png"

TRUE_MOM   = np.array([300.0, 300.0, 100.0], dtype=np.float32)
N_STEPS    = 9
DDIM_STEPS = 50
NOISE_SEED = 7
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ── Circular arc in the px-py plane ────────────────────────────────────────────
# Radius: r = sqrt(300² + 300²) = 300√2
# Start : 225°  →  (-300, -300)
# End   : 47°   →  close to (300, 300) but not exactly (truth stays distinct)
r           = np.sqrt(300.0**2 + 300.0**2)
theta_start = np.deg2rad(225.0)
theta_end   = np.deg2rad(47.0)       # 47° ≈ (289, 310) — near but not truth
thetas      = np.linspace(theta_start, theta_end, N_STEPS)

momenta = [(float(r * np.cos(t)), float(r * np.sin(t)), float(TRUE_MOM[2]))
           for t in thetas]

# ── Load LDM ───────────────────────────────────────────────────────────────────
print(f"Loading LDM on {DEVICE}...")
config = OmegaConf.load(LDM_CONFIG)
pl_sd  = torch.load(LDM_CKPT, map_location="cpu")
ldm    = instantiate_from_config(config.model)
ldm.load_state_dict(pl_sd["state_dict"], strict=False)
ldm.to(DEVICE).eval()
if hasattr(ldm, 'cond_stage_model') and hasattr(ldm.cond_stage_model, 'device'):
    ldm.cond_stage_model.device = DEVICE
generator = DifferentiableLDMGenerator(ldm, device=DEVICE, ddim_steps_standard=DDIM_STEPS)
print("LDM ready.\n")

# ── Generate truth image ───────────────────────────────────────────────────────
print("Generating truth image...")
torch.manual_seed(NOISE_SEED)
with torch.no_grad():
    truth_gen = generator(*TRUE_MOM.tolist())
truth_img = truth_gen.detach().cpu().numpy() if isinstance(truth_gen, torch.Tensor) else truth_gen
tgt_t = torch.tensor(truth_img, dtype=torch.float32, device=DEVICE)
print(f"  |p| = {np.linalg.norm(TRUE_MOM):.1f} MeV/c\n")

# ── Sweep ──────────────────────────────────────────────────────────────────────
gen_imgs   = []
unemd_vals = []
emd_vals   = []

for i, (px, py, pz) in enumerate(momenta):
    dp = np.linalg.norm(np.array([px, py, pz]) - TRUE_MOM)
    print(f"[{i+1}/{N_STEPS}] θ={np.rad2deg(thetas[i]):+.1f}°  "
          f"p=({px:+.0f}, {py:+.0f}, {pz:.0f})  |Δp|={dp:.1f} MeV/c")

    torch.manual_seed(NOISE_SEED)
    with torch.no_grad():
        gen = generator(px, py, pz)

    gen_np = gen.detach().cpu().numpy() if isinstance(gen, torch.Tensor) else gen
    gen_imgs.append(gen_np)

    gen_t = torch.tensor(gen_np, dtype=torch.float32, device=DEVICE)

    unemd = unbalanced_emd(gen_np, truth_img)
    unemd_vals.append(unemd)

    gen_t_emd = gen_t.detach().requires_grad_(True)
    emd = float(emd_loss_with_gradients(gen_t_emd, tgt_t))
    emd_vals.append(emd)

    print(f"         Unbal.EMD = {unemd:.4f}   Bal.EMD = {emd:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — image strip
# ══════════════════════════════════════════════════════════════════════════════
print("\nRendering image strip...")

ncols = N_STEPS + 1
fig, axes = plt.subplots(1, ncols, figsize=(2.4 * ncols, 3.8))
fig.patch.set_facecolor('white')

vmax = max(truth_img.max(), max(g.max() for g in gen_imgs))

# Truth panel
ax = axes[0]
ax.imshow(truth_img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
ax.set_title("TRUTH\n(300, 300, 100)", color='black', fontsize=8,
             fontweight='bold', pad=5, fontfamily='monospace')
ax.axis('off')
for sp in ax.spines.values():
    sp.set_edgecolor('black')
    sp.set_linewidth(2)
    sp.set_visible(True)

# Sweep panels
for i, (px, py, pz) in enumerate(momenta):
    ax = axes[i + 1]
    ax.imshow(gen_imgs[i], cmap='gray', vmin=0, vmax=vmax, origin='upper')
    ax.axis('off')
    ax.set_title(
        f"UB  = {unemd_vals[i]:.4f}\nBal = {emd_vals[i]:.4f}",
        color='black', fontsize=8, pad=4, fontfamily='monospace'
    )

fig.subplots_adjust(top=0.82, bottom=0.02, left=0.01, right=0.99, wspace=0.06)
fig.suptitle(
    "(px, py) sweeps from (−300, −300) → near (300, 300) along circle  |  pz = 100\n"
    "UB = unbalanced EMD   Bal = balanced EMD",
    color='black', fontsize=11, fontweight='bold', y=0.97
)

plt.savefig(OUT_STRIP, dpi=140, bbox_inches='tight', facecolor='white')
print(f"Saved → {OUT_STRIP}")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — arc vs distance curve
# ══════════════════════════════════════════════════════════════════════════════
print("Rendering distance curve...")

theta_truth  = np.deg2rad(45.0)                          # angle of truth (300, 300)
angle_from_truth = np.rad2deg(np.abs(thetas - theta_truth))  # ~178° → ~2°

fig2, ax2 = plt.subplots(figsize=(7, 4))
fig2.patch.set_facecolor('white')
ax2.set_facecolor('white')

unemd_n = np.array(unemd_vals) / unemd_vals[0]
emd_n   = np.array(emd_vals)   / emd_vals[0]

ax2.plot(angle_from_truth, unemd_n, color='tab:red',  lw=2, marker='o', markersize=6,
         label='Unbalanced EMD (normalised)')
ax2.plot(angle_from_truth, emd_n,   color='tab:blue', lw=2, marker='s', markersize=6,
         label='Balanced EMD (normalised)')

ax2.set_xlabel('Angle from truth (°)    [180° = start (−300,−300)   →   0° = truth (300,300)]',
               color='black', fontsize=10)
ax2.set_ylabel('Normalised distance to truth', color='black', fontsize=10)
ax2.set_xlim(angle_from_truth[0] + 5, -3)   # decreasing left→right toward truth at 0°
ax2.tick_params(colors='black', labelsize=9)
for sp in ax2.spines.values():
    sp.set_color('black')
ax2.legend(fontsize=10, frameon=True, edgecolor='black')
ax2.set_title("Unbalanced EMD vs Balanced EMD as momentum approaches truth", color='black',
              fontsize=11, fontweight='bold')

fig2.tight_layout()
plt.savefig(OUT_CURVE, dpi=140, bbox_inches='tight', facecolor='white')
print(f"Saved → {OUT_CURVE}")
