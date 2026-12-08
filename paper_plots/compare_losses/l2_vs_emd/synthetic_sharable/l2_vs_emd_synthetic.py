"""
l2_vs_emd_synthetic.py

Same sweep as l2_vs_emd.py — px,py along a circular arc from (-300,-300)
toward (300,300), pz=100 fixed — but images are synthetic Gaussian-blurred
lines instead of LDM samples. No GPU or LDM needed.

EMD implementation copied verbatim from helper_inference.py (Sinkhorn
Wasserstein-1 via geomloss SamplesLoss). L2 and calling convention match
the original script exactly.

Outputs:
  plot_l2_vs_emd_synthetic.png       — image strip with L2 / EMD labels
  plot_l2_vs_emd_synthetic_curve.png — arc-angle vs distance plot
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from geomloss import SamplesLoss

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
OUT_STRIP = os.path.join(OUT_DIR, "plot_l2_vs_emd_synthetic.png")
OUT_CURVE = os.path.join(OUT_DIR, "plot_l2_vs_emd_synthetic_curve.png")

IMG_SIZE   = 64
BLUR_SIGMA = 0.0
N_STEPS    = 9
TRUE_MOM   = np.array([300.0, 300.0, 100.0], dtype=np.float32)
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ── Circular arc (same as original) ────────────────────────────────────────────
r           = np.sqrt(300.0**2 + 300.0**2)
theta_start = np.deg2rad(225.0)
theta_end   = np.deg2rad(47.0)
thetas      = np.linspace(theta_start, theta_end, N_STEPS)

momenta = [(float(r * np.cos(t)), float(r * np.sin(t)), float(TRUE_MOM[2]))
           for t in thetas]


# ── Synthetic image generator ───────────────────────────────────────────────────
def make_line_image(px, py, size=IMG_SIZE, sigma=BLUR_SIGMA):
    """Draw a Gaussian-blurred line from center in direction (px, py).
    Line length scales with transverse momentum magnitude."""
    img = np.zeros((size, size), dtype=np.float32)
    pt = np.sqrt(px**2 + py**2)
    if pt == 0:
        return img

    dx, dy = px / pt, py / pt
    length = (pt / r) * (size * 0.44)

    n_pts = max(int(length * 4), 2)
    for k in range(n_pts + 1):
        t = k / n_pts
        xi = int(round(size / 2 + dx * length * t))
        yi = int(round(size / 2 + dy * length * t))
        if 0 <= xi < size and 0 <= yi < size:
            img[yi, xi] = 1.0

    img = gaussian_filter(img, sigma=sigma)
    if img.max() > 0:
        img /= img.max()
    return img


# ── EMD — copied verbatim from helper_inference.py ─────────────────────────────
def _prepare_distributions(generated_img, target_img):
    """Flatten images into normalized weight vectors over a shared pixel coordinate grid."""
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    H, W = generated_img.shape
    tgt_sum = target_img.detach().sum()

    ys = torch.arange(H, dtype=torch.float32, device=generated_img.device)
    xs = torch.arange(W, dtype=torch.float32, device=generated_img.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    all_pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=1)  # [H*W, 2]

    gen_w = generated_img.flatten() / (generated_img.flatten().sum() + 1e-8)
    tgt_w = target_img.flatten().detach() / (tgt_sum + 1e-8)

    return gen_w, tgt_w, all_pos, tgt_sum


def emd_loss_with_gradients(generated_img, target_img, reg=0.01):
    """
    Sinkhorn EMD (Wasserstein-1) via geomloss SamplesLoss, maintaining gradients
    through generated_img.

    Both images are treated as weighted distributions over a shared pixel
    coordinate grid.  Every pixel's intensity is a weight, so gradients reach
    all pixels — including currently-dark ones that should be lit — giving the
    optimizer a full spatial signal rather than only an intensity signal at
    already-nonzero locations.

    Uses geomloss rather than ot.sinkhorn2 because POT's sinkhorn2 does not
    reliably propagate autograd gradients through the distribution weights.

    Parameters
    ----------
    reg : float — entropic regularisation (geomloss `blur`); default 0.01
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("sinkhorn", p=1, blur=reg)(gen_w, all_pos, tgt_w, all_pos)


# ── Generate images and compute losses ─────────────────────────────────────────
print("Generating truth image...")
truth_img = make_line_image(*TRUE_MOM[:2])
tgt_t = torch.tensor(truth_img, dtype=torch.float32, device=DEVICE)
print(f"  truth p = ({TRUE_MOM[0]:.0f}, {TRUE_MOM[1]:.0f}, {TRUE_MOM[2]:.0f}) MeV/c\n")

gen_imgs = []
l2_vals  = []
emd_vals = []

for i, (px, py, pz) in enumerate(momenta):
    dp = np.linalg.norm(np.array([px, py, pz]) - TRUE_MOM)

    print(f"[{i+1}/{N_STEPS}] θ={np.rad2deg(thetas[i]):+.1f}°  "
          f"p=({px:+.0f}, {py:+.0f}, {pz:.0f})  |Δp|={dp:.1f} MeV/c")

    gen_np = make_line_image(px, py)
    gen_imgs.append(gen_np)

    gen_t = torch.tensor(gen_np, dtype=torch.float32, device=DEVICE)

    l2 = float(((gen_t - tgt_t) ** 2).sum().sqrt())
    l2_vals.append(l2)

    gen_t_emd = gen_t.detach().requires_grad_(True)
    emd = float(emd_loss_with_gradients(gen_t_emd, tgt_t))
    emd_vals.append(emd)

    print(f"         L2 = {l2:.2f}   EMD = {emd:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — image strip
# ══════════════════════════════════════════════════════════════════════════════
print("\nRendering image strip...")

ncols = N_STEPS + 1
fig, axes = plt.subplots(1, ncols, figsize=(2.4 * ncols, 3.8))
fig.patch.set_facecolor('white')

vmax = max(truth_img.max(), max(g.max() for g in gen_imgs))

ax = axes[0]
ax.imshow(truth_img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
ax.set_title("TRUTH\n(300, 300, 100)", color='black', fontsize=8,
             fontweight='bold', pad=5, fontfamily='monospace')
ax.axis('off')
for sp in ax.spines.values():
    sp.set_edgecolor('black'); sp.set_linewidth(2); sp.set_visible(True)

for i, (px, py, pz) in enumerate(momenta):
    ax = axes[i + 1]
    ax.imshow(gen_imgs[i], cmap='gray', vmin=0, vmax=vmax, origin='upper')
    ax.axis('off')
    ax.set_title(
        f"L2  = {l2_vals[i]:.1f}\nEMD = {emd_vals[i]:.4f}",
        color='black', fontsize=8, pad=4, fontfamily='monospace'
    )

fig.subplots_adjust(top=0.82, bottom=0.02, left=0.01, right=0.99, wspace=0.06)
fig.suptitle(
    "(px, py) sweeps from (−300, −300) → near (300, 300) along circle  |  pz = 100  [synthetic lines]",
    color='black', fontsize=11, fontweight='bold', y=0.97
)

plt.savefig(OUT_STRIP, dpi=140, bbox_inches='tight', facecolor='white')
print(f"Saved → {OUT_STRIP}")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — arc vs distance curve
# ══════════════════════════════════════════════════════════════════════════════
print("Rendering distance curve...")

theta_truth      = np.deg2rad(45.0)
angle_from_truth = np.rad2deg(np.abs(thetas - theta_truth))

l2_n  = np.array(l2_vals)  / l2_vals[0]
emd_n = np.array(emd_vals) / emd_vals[0]

fig2, ax2 = plt.subplots(figsize=(7, 4))
fig2.patch.set_facecolor('white')
ax2.set_facecolor('white')

ax2.plot(angle_from_truth, l2_n,  color='tab:red',  lw=2, marker='o', markersize=6,
         label='L2 (normalised)')
ax2.plot(angle_from_truth, emd_n, color='tab:blue', lw=2, marker='s', markersize=6,
         label='EMD (normalised)')

ax2.set_xlabel(
    'Angle from truth (°)    [180° = start (−300,−300)   →   0° = truth (300,300)]',
    color='black', fontsize=10)
ax2.set_ylabel('Normalised distance to truth', color='black', fontsize=10)
ax2.set_xlim(angle_from_truth[0] + 5, -3)
ax2.tick_params(colors='black', labelsize=9)
for sp in ax2.spines.values():
    sp.set_color('black')
ax2.legend(fontsize=10, frameon=True, edgecolor='black')
ax2.set_title("L2 vs EMD as momentum approaches truth  [synthetic lines]",
              color='black', fontsize=11, fontweight='bold')

fig2.tight_layout()
plt.savefig(OUT_CURVE, dpi=140, bbox_inches='tight', facecolor='white')
print(f"Saved → {OUT_CURVE}")
