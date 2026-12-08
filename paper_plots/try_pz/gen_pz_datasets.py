"""
gen_pz_datasets.py

Generates three small datasets (~1000 events each) saved as .npy files,
plus diagnostic plots showing how pz affects LDM-generated images.

Datasets (saved to OUT_DIR):
  dataset_A_images.npy   / dataset_A_momenta.npy  — fixed px, py+pz sampled
  dataset_B_images.npy   / dataset_B_momenta.npy  — fixed py, px+pz sampled
  dataset_C_images.npy   / dataset_C_momenta.npy  — fixed px+py, pz sampled

Plots (saved to OUT_DIR):
  plot_pz_sweep_strip.png  — image grid: rows=noise seeds, cols=pz values
  plot_pz_emd_curve.png    — EMD vs |Δpz| from reference
  plot_pz_diff_images.png  — pixel-difference images relative to reference pz

Flags:
  --plots-only   Skip dataset generation; load LDM and remake plots only.
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from helper_inference import DifferentiableLDMGenerator, emd_loss_with_gradients

# ── Args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--plots-only', action='store_true',
                    help='Skip dataset generation; only remake plots.')
args = parser.parse_args()

# ── Config ─────────────────────────────────────────────────────────────────────
LDM_CONFIG  = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
OUT_DIR     = "/n/home11/zimani/inference_loop/paper_plots/try_pz"

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# Fixed momentum components for each dataset
FIXED_PX    = 300.0   # MeV/c
FIXED_PY    = 200.0   # MeV/c

# Sampling ranges (dataset energy range: -350 to +350 MeV/c)
FREE_RANGE  = (-350.0, 350.0)   # MeV/c, for unconstrained px or py
PZ_RANGE    = (-350.0, 350.0)   # MeV/c, always sampled for all datasets

N_EVENTS    = 1000              # events per dataset
DDIM_DATA   = 20                # DDIM steps for dataset generation (speed)
DDIM_VIZ    = 50                # DDIM steps for visualisation plots (quality)
NOISE_SEED  = 42

# Visualisation: pz sweep
PZ_SWEEP    = np.array([-300, -200, -100, 0, 100, 200, 300], dtype=np.float32)
REF_PZ      = 0.0           # reference for EMD curve and diff images
# Each row: (px, py, noise_seed) — different transverse momentum per row
SWEEP_ROWS  = [
    (300.0,  200.0, 42),
    (  0.0,  300.0,  7),
    (-200.0, -100.0, 13),
]

os.makedirs(OUT_DIR, exist_ok=True)


# ── Load LDM ───────────────────────────────────────────────────────────────────
print(f"Loading LDM on {DEVICE}...")
config = OmegaConf.load(LDM_CONFIG)
pl_sd  = torch.load(LDM_CKPT, map_location="cpu")
ldm    = instantiate_from_config(config.model)
ldm.load_state_dict(pl_sd["state_dict"], strict=False)
ldm.to(DEVICE).eval()
if hasattr(ldm, 'cond_stage_model') and hasattr(ldm.cond_stage_model, 'device'):
    ldm.cond_stage_model.device = DEVICE
print("LDM ready.\n")


# ── Helper ─────────────────────────────────────────────────────────────────────
def generate_dataset(name, momenta, ddim_steps):
    """Generate LDM images for an array of momenta [N, 3]."""
    gen = DifferentiableLDMGenerator(ldm, device=DEVICE,
                                     ddim_steps_standard=ddim_steps,
                                     ddim_steps_gradient=10)
    N = len(momenta)
    images = np.empty((N, 64, 64), dtype=np.float32)
    for i, (px, py, pz) in enumerate(momenta):
        if i % 100 == 0:
            print(f"  [{name}] {i}/{N}  p=({px:+.0f}, {py:+.0f}, {pz:.0f})")
        with torch.no_grad():
            img = gen(float(px), float(py), float(pz))
        images[i] = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else img
    return images


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset generation (skipped with --plots-only)
# ═══════════════════════════════════════════════════════════════════════════════
if not args.plots_only:
    rng = np.random.default_rng(NOISE_SEED)

    py_A  = rng.uniform(*FREE_RANGE, size=N_EVENTS).astype(np.float32)
    pz_A  = rng.uniform(*PZ_RANGE,   size=N_EVENTS).astype(np.float32)
    mom_A = np.column_stack([np.full(N_EVENTS, FIXED_PX, np.float32), py_A, pz_A])

    px_B  = rng.uniform(*FREE_RANGE, size=N_EVENTS).astype(np.float32)
    pz_B  = rng.uniform(*PZ_RANGE,   size=N_EVENTS).astype(np.float32)
    mom_B = np.column_stack([px_B, np.full(N_EVENTS, FIXED_PY, np.float32), pz_B])

    pz_C  = rng.uniform(*PZ_RANGE, size=N_EVENTS).astype(np.float32)
    mom_C = np.column_stack([
        np.full(N_EVENTS, FIXED_PX, np.float32),
        np.full(N_EVENTS, FIXED_PY, np.float32),
        pz_C,
    ])

    for tag, mom in [("A", mom_A), ("B", mom_B), ("C", mom_C)]:
        print(f"\nGenerating dataset {tag} ({N_EVENTS} events)...")
        imgs = generate_dataset(tag, mom, DDIM_DATA)
        np.save(os.path.join(OUT_DIR, f"dataset_{tag}_images.npy"),  imgs)
        np.save(os.path.join(OUT_DIR, f"dataset_{tag}_momenta.npy"), mom)
        print(f"  Saved dataset_{tag}_images.npy  shape={imgs.shape}")
        print(f"  Saved dataset_{tag}_momenta.npy shape={mom.shape}")

    print("\nAll datasets saved.")
else:
    print("--plots-only: skipping dataset generation.\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Visualisation 1 — sweep strip: rows = (px,py) pairs, cols = pz values
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating pz sweep strip...")
viz_gen = DifferentiableLDMGenerator(ldm, device=DEVICE,
                                     ddim_steps_standard=DDIM_VIZ,
                                     ddim_steps_gradient=10)

N_STRIP  = len(PZ_SWEEP)
N_ROWS   = len(SWEEP_ROWS)
# all_imgs[row_idx][pz_idx] = np.array [64,64]
all_imgs = []
for px, py, seed in SWEEP_ROWS:
    row = []
    torch.manual_seed(seed)
    for pz in PZ_SWEEP:
        with torch.no_grad():
            img = viz_gen(px, py, float(pz), fixed_z=True)
        row.append(img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else img)
        print(f"  px={px:+.0f} py={py:+.0f}  pz={pz:+.0f}  max={row[-1].max():.3f}")
    all_imgs.append(row)

vmax = max(im.max() for row in all_imgs for im in row)

fig, axes = plt.subplots(N_ROWS, N_STRIP, figsize=(2.3 * N_STRIP, 2.6 * N_ROWS))
fig.patch.set_facecolor('white')
if N_ROWS == 1:
    axes = axes[np.newaxis, :]

for r, ((px, py, seed), row) in enumerate(zip(SWEEP_ROWS, all_imgs)):
    for c, (img, pz) in enumerate(zip(row, PZ_SWEEP)):
        ax = axes[r, c]
        ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
        ax.axis('off')
        if r == 0:
            ax.set_title(f"pz = {pz:+.0f}", fontsize=9, color='black',
                         fontfamily='monospace')
    axes[r, 0].set_ylabel(f"px={px:+.0f}\npy={py:+.0f}", fontsize=8, color='black',
                          rotation=90, labelpad=4, va='center')

fig.suptitle(
    "pz sweep  |  fixed noise per row  |  columns: pz (MeV/c)",
    fontsize=11, fontweight='bold', color='black',
)
fig.tight_layout()
strip_path = os.path.join(OUT_DIR, "plot_pz_sweep_strip.png")
plt.savefig(strip_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved → {strip_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Visualisation 2 — EMD vs |Δpz| from reference (averaged over seeds)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nComputing EMD vs pz...")

ref_idx  = int(np.argmin(np.abs(PZ_SWEEP - REF_PZ)))
delta_pz = PZ_SWEEP - REF_PZ

emd_per_row = []
colors = ['tab:blue', 'tab:orange', 'tab:green']
for r, ((px, py, seed), row) in enumerate(zip(SWEEP_ROWS, all_imgs)):
    ref_t = torch.tensor(row[ref_idx], dtype=torch.float32, device=DEVICE)
    vals  = []
    for img_np in row:
        gen_t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE).requires_grad_(True)
        vals.append(float(emd_loss_with_gradients(gen_t, ref_t)))
    emd_per_row.append(vals)

emd_arr  = np.array(emd_per_row)   # [N_ROWS, N_STRIP]
emd_mean = emd_arr.mean(axis=0)

fig2, ax2 = plt.subplots(figsize=(7, 4))
fig2.patch.set_facecolor('white')
ax2.set_facecolor('white')
for r, ((px, py, seed), vals) in enumerate(zip(SWEEP_ROWS, emd_per_row)):
    ax2.plot(delta_pz, vals, color=colors[r % len(colors)], lw=1.5, marker='o',
             markersize=5, label=f'px={px:+.0f}, py={py:+.0f}')
ax2.plot(delta_pz, emd_mean, color='black', lw=2.5, marker='o', markersize=7,
         label='mean', zorder=5)
ax2.axvline(0, color='tab:red', lw=1.5, linestyle='--',
            label=f'reference pz={REF_PZ:+.0f}')
ax2.set_xlabel('Δpz  (MeV/c)', color='black', fontsize=11)
ax2.set_ylabel('EMD to reference image', color='black', fontsize=11)
ax2.set_title(
    "EMD sensitivity to pz  |  each line = different (px, py)",
    color='black', fontsize=11, fontweight='bold',
)
ax2.tick_params(colors='black')
for sp in ax2.spines.values():
    sp.set_color('black')
ax2.legend(fontsize=10, edgecolor='black')
fig2.tight_layout()
emd_path = os.path.join(OUT_DIR, "plot_pz_emd_curve.png")
plt.savefig(emd_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved → {emd_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Visualisation 3 — difference images relative to reference pz (first seed)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nRendering difference images...")

ref_img_np = all_imgs[0][ref_idx]
sweep_imgs = all_imgs[0]
_px0, _py0, _ = SWEEP_ROWS[0]
diffs      = [im - ref_img_np for im in sweep_imgs]
abs_max    = max(abs(d).max() for d in diffs if abs(d).max() > 0) + 1e-8

fig3, axes3 = plt.subplots(2, N_STRIP, figsize=(2.3 * N_STRIP, 5.0))
fig3.patch.set_facecolor('white')

for col, (img, diff, pz) in enumerate(zip(sweep_imgs, diffs, PZ_SWEEP)):
    ax_top = axes3[0, col]
    ax_top.imshow(img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
    ax_top.set_title(f"pz={pz:+.0f}", fontsize=9, color='black', fontfamily='monospace')
    ax_top.axis('off')
    if col == ref_idx:
        for sp in ax_top.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor('red')
            sp.set_linewidth(2.5)

    ax_bot = axes3[1, col]
    im_obj = ax_bot.imshow(diff, cmap='bwr', vmin=-abs_max, vmax=abs_max, origin='upper')
    ax_bot.set_xticks([])
    ax_bot.set_yticks([])
    for sp in ax_bot.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor('black')
        sp.set_linewidth(1.2)
    if col == ref_idx:
        ax_bot.set_title("REF", fontsize=8, color='red', fontfamily='monospace')

axes3[0, 0].set_ylabel("image", fontsize=9, color='black')
axes3[1, 0].set_ylabel("diff vs ref", fontsize=9, color='black')
fig3.colorbar(im_obj, ax=axes3[1, :], orientation='horizontal',
              fraction=0.03, pad=0.04, label=f'pixel diff  (ref = pz={REF_PZ:+.0f}, red border)')
fig3.suptitle(
    f"px={_px0:+.0f}, py={_py0:+.0f} MeV/c  |  pz sweep  |  diff vs pz={REF_PZ:+.0f}",
    fontsize=11, fontweight='bold', color='black',
)
fig3.tight_layout()
diff_path = os.path.join(OUT_DIR, "plot_pz_diff_images.png")
plt.savefig(diff_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved → {diff_path}")

print("\nDone.")
