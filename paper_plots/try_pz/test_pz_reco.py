"""
test_pz_reco.py

Tests whether the reco model can break the pz/pt degeneracy.

Observation: increasing pz has a visually similar effect to increasing both px
and py simultaneously (longer projected track length). This creates a potential
degeneracy where two physically distinct momentum vectors produce similar images.

We generate two families of events with a fixed (px, py) direction:
  pz_family:  (PX_REF, PY_REF, pz)     for pz in PZ_VALUES        (vary depth)
  pt_family:  (PX_REF*k, PY_REF*k, 0)  for k  in PT_SCALES        (vary transverse)

For each pz event we find the pt event with minimum EMD — the "degenerate partner".
The reco model is then run on all images. If it can break the degeneracy, its
predictions for matched pairs will differ significantly; if confused, they will agree.

Outputs (all saved to OUT_DIR):
  plot_pz_reco_strip.png     — image grid: top=pz family, bottom=pt family
  plot_pz_reco_pairs.png     — matched degenerate pairs: image | truth | reco
  plot_pz_reco_scatter.png   — true vs predicted for each component (both families)
  pz_reco_data.npz           — all raw images, momenta, predictions, EMD matrix
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from helper_inference import DifferentiableLDMGenerator, emd_loss_with_gradients
from ResNet import ResNet50

# ── Paths ──────────────────────────────────────────────────────────────────────
LDM_CONFIG  = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
RECO_CKPT   = "/n/home11/zimani/reco_model/checkpoints/ResNet50_edep_v4/ResNet50_epoch100.pt"
OUT_DIR     = "/n/home11/zimani/inference_loop/paper_plots/try_pz"
NPZ_PATH    = os.path.join(OUT_DIR, "pz_reco_data.npz")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Event families ─────────────────────────────────────────────────────────────
PX_REF  = 300.0   # MeV/c  — reference transverse direction
PY_REF  = 200.0   # MeV/c

# pz_family: fixed (px, py) = (PX_REF, PY_REF), vary pz
PZ_VALUES  = np.array([0, 60, 120, 180, 240, 300], dtype=np.float32)

# pt_family: pz = 0, scale both px and py by k to vary track length
PT_SCALES  = np.linspace(0.80, 1.45, 18).astype(np.float32)

DDIM_STEPS = 50
NOISE_SEED = 42   # used for fixed_z generation to keep noise consistent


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

gen = DifferentiableLDMGenerator(ldm, device=DEVICE,
                                  ddim_steps_standard=DDIM_STEPS,
                                  ddim_steps_gradient=10)


def generate_image(px, py, pz):
    """Generate one LDM image with fixed noise (fixed_z=True for consistent comparison)."""
    torch.manual_seed(NOISE_SEED)
    with torch.no_grad():
        img = gen(float(px), float(py), float(pz), fixed_z=True)
    arr = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
    return arr.squeeze().astype(np.float32)


# ── Generate pz family ─────────────────────────────────────────────────────────
print("Generating pz_family images...")
pz_momenta = np.column_stack([
    np.full(len(PZ_VALUES), PX_REF, np.float32),
    np.full(len(PZ_VALUES), PY_REF, np.float32),
    PZ_VALUES,
])
pz_images = np.empty((len(PZ_VALUES), 64, 64), np.float32)
for i, (px, py, pz) in enumerate(pz_momenta):
    pz_images[i] = generate_image(px, py, pz)
    print(f"  pz={pz:+.0f}  max={pz_images[i].max():.3f}")

# ── Generate pt family ─────────────────────────────────────────────────────────
print("\nGenerating pt_family images...")
pt_momenta = np.column_stack([
    PX_REF * PT_SCALES,
    PY_REF * PT_SCALES,
    np.zeros(len(PT_SCALES), np.float32),
])
pt_images = np.empty((len(PT_SCALES), 64, 64), np.float32)
for i, (px, py, pz) in enumerate(pt_momenta):
    pt_images[i] = generate_image(px, py, pz)
    k = PT_SCALES[i]
    print(f"  k={k:.2f}  |pt|={np.hypot(px, py):.0f}  max={pt_images[i].max():.3f}")


# ── Load reco model ────────────────────────────────────────────────────────────
print("\nLoading reco model...")
reco = ResNet50(num_classes=3, channels=1, norm='batch')
reco.load_state_dict(torch.load(RECO_CKPT, weights_only=True)['model_state_dict'])
reco.to(DEVICE).eval()
print("Reco model ready.\n")


def reco_predict(img_np):
    """Run reco model on a [64, 64] numpy image; returns [px, py, pz] in MeV/c."""
    t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        pred = reco(t)
    return (pred.squeeze().cpu().numpy() * 500.0).tolist()


# ── Run reco on both families ──────────────────────────────────────────────────
print("Running reco on pz_family...")
pz_reco = np.array([reco_predict(img) for img in pz_images], dtype=np.float32)  # [N_PZ, 3]

print("Running reco on pt_family...")
pt_reco = np.array([reco_predict(img) for img in pt_images], dtype=np.float32)  # [N_PT, 3]


# ── Compute pairwise EMD: pz_family vs pt_family ───────────────────────────────
print("\nComputing pairwise EMD matrix...")
N_PZ = len(PZ_VALUES)
N_PT = len(PT_SCALES)
emd_matrix = np.zeros((N_PZ, N_PT), dtype=np.float32)  # [N_PZ, N_PT]

for i, img_pz in enumerate(pz_images):
    t_pz = torch.tensor(img_pz, device=DEVICE)
    for j, img_pt in enumerate(pt_images):
        t_pt = torch.tensor(img_pt, device=DEVICE)
        emd_matrix[i, j] = float(emd_loss_with_gradients(t_pz, t_pt))
    print(f"  pz row {i+1}/{N_PZ} done  best match: k={PT_SCALES[emd_matrix[i].argmin()]:.2f}  EMD={emd_matrix[i].min():.4f}")

# Best-matching pt event for each pz event
best_pt_idx  = emd_matrix.argmin(axis=1)          # [N_PZ]
best_emd     = emd_matrix[np.arange(N_PZ), best_pt_idx]


# ── Save all data ──────────────────────────────────────────────────────────────
np.savez(NPZ_PATH,
         pz_momenta=pz_momenta, pz_images=pz_images, pz_reco=pz_reco,
         pt_momenta=pt_momenta, pt_images=pt_images, pt_reco=pt_reco,
         emd_matrix=emd_matrix,
         best_pt_idx=best_pt_idx, best_emd=best_emd)
print(f"\nSaved data → {NPZ_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1: image strip (pz family top, pt family bottom)
# ══════════════════════════════════════════════════════════════════════════════
vmax = max(pz_images.max(), pt_images.max())

fig1, axes1 = plt.subplots(2, max(N_PZ, N_PT), figsize=(2.2 * max(N_PZ, N_PT), 5.0))
fig1.patch.set_facecolor('white')

for ax in axes1.flat:
    ax.axis('off')

# pz row
for j, (img, pz) in enumerate(zip(pz_images, PZ_VALUES)):
    ax = axes1[0, j]
    ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
    ax.set_title(f"pz={pz:+.0f}\n|pt|={np.hypot(PX_REF, PY_REF):.0f}",
                 fontsize=8, color='black', fontfamily='monospace')
    ax.axis('on'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor('tab:blue'); sp.set_linewidth(1.5)
axes1[0, 0].set_ylabel("pz family\n(pz varies)", fontsize=9, color='tab:blue', labelpad=4)

# pt row
for j, (img, k) in enumerate(zip(pt_images, PT_SCALES)):
    ax = axes1[1, j]
    ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
    pt_mag = np.hypot(PX_REF * k, PY_REF * k)
    ax.set_title(f"k={k:.2f}\n|pt|={pt_mag:.0f}",
                 fontsize=8, color='black', fontfamily='monospace')
    ax.axis('on'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor('tab:orange'); sp.set_linewidth(1.5)
axes1[1, 0].set_ylabel("pt family\n(pz = 0)", fontsize=9, color='tab:orange', labelpad=4)

fig1.suptitle(
    f"pz/pt degeneracy — image families\n"
    f"Both share direction px:py = {PX_REF:.0f}:{PY_REF:.0f} MeV/c",
    fontsize=11, fontweight='bold', color='black')
fig1.tight_layout()
strip_path = os.path.join(OUT_DIR, "plot_pz_reco_strip.png")
fig1.savefig(strip_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print(f"Saved → {strip_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 2: matched degenerate pairs
# ══════════════════════════════════════════════════════════════════════════════
# For each pz event, show: [pz image | pt matched image] + truth/reco labels

n_pairs = N_PZ
fig2, axes2 = plt.subplots(n_pairs, 2, figsize=(8, 2.8 * n_pairs))
fig2.patch.set_facecolor('white')
if n_pairs == 1:
    axes2 = axes2[np.newaxis, :]

for row, (pz_i, pt_j) in enumerate(zip(range(N_PZ), best_pt_idx)):
    img_pz  = pz_images[pz_i]
    img_pt  = pt_images[pt_j]
    mom_pz  = pz_momenta[pz_i]
    mom_pt  = pt_momenta[pt_j]
    rec_pz  = pz_reco[pz_i]
    rec_pt  = pt_reco[pt_j]
    emd_val = best_emd[pz_i]

    pair_vmax = max(img_pz.max(), img_pt.max())

    # Left: pz event
    ax_l = axes2[row, 0]
    ax_l.imshow(img_pz, cmap='gray', vmin=0, vmax=pair_vmax, origin='upper')
    ax_l.set_xticks([]); ax_l.set_yticks([])
    for sp in ax_l.spines.values():
        sp.set_edgecolor('tab:blue'); sp.set_linewidth(2)
    truth_str = f"truth:  px={mom_pz[0]:.0f}  py={mom_pz[1]:.0f}  pz={mom_pz[2]:.0f}"
    reco_str  = f"reco:   px={rec_pz[0]:.0f}  py={rec_pz[1]:.0f}  pz={rec_pz[2]:.0f}"
    ax_l.set_title(f"pz event (pz={mom_pz[2]:.0f})\n{truth_str}\n{reco_str}",
                   fontsize=7.5, color='black', fontfamily='monospace',
                   loc='left', pad=4)

    # Right: matched pt event
    ax_r = axes2[row, 1]
    ax_r.imshow(img_pt, cmap='gray', vmin=0, vmax=pair_vmax, origin='upper')
    ax_r.set_xticks([]); ax_r.set_yticks([])
    for sp in ax_r.spines.values():
        sp.set_edgecolor('tab:orange'); sp.set_linewidth(2)
    truth_str2 = f"truth:  px={mom_pt[0]:.0f}  py={mom_pt[1]:.0f}  pz={mom_pt[2]:.0f}"
    reco_str2  = f"reco:   px={rec_pt[0]:.0f}  py={rec_pt[1]:.0f}  pz={rec_pt[2]:.0f}"
    ax_r.set_title(f"pt event (k={PT_SCALES[pt_j]:.2f}, |pt|={np.hypot(*mom_pt[:2]):.0f})\n"
                   f"{truth_str2}\n{reco_str2}\n  ← EMD to left = {emd_val:.4f}",
                   fontsize=7.5, color='black', fontfamily='monospace',
                   loc='left', pad=4)

fig2.suptitle(
    "Degenerate pairs: best-matching pz event (blue) ↔ pt event (orange)\n"
    "Can the reco model tell them apart?",
    fontsize=11, fontweight='bold', color='black')
fig2.tight_layout()
pairs_path = os.path.join(OUT_DIR, "plot_pz_reco_pairs.png")
fig2.savefig(pairs_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print(f"Saved → {pairs_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 3: scatter — true vs predicted for each component
# ══════════════════════════════════════════════════════════════════════════════
labels   = ['px (MeV/c)', 'py (MeV/c)', 'pz (MeV/c)']
all_tru  = np.vstack([pz_momenta, pt_momenta])   # [N_PZ+N_PT, 3]
all_rec  = np.vstack([pz_reco,    pt_reco   ])

# Color: pz_family = blue, pt_family = orange
colors = (['tab:blue'] * N_PZ) + (['tab:orange'] * N_PT)

fig3, axes3 = plt.subplots(1, 3, figsize=(14, 4.5))
fig3.patch.set_facecolor('white')

for col, (ax, label) in enumerate(zip(axes3, labels)):
    ax.set_facecolor('white')
    ax.scatter(all_tru[:N_PZ, col], all_rec[:N_PZ, col],
               c='tab:blue', s=60, zorder=5, label='pz family', edgecolors='black', lw=0.4)
    ax.scatter(all_tru[N_PZ:, col], all_rec[N_PZ:, col],
               c='tab:orange', s=60, zorder=5, label='pt family (pz=0)',
               marker='D', edgecolors='black', lw=0.4)

    # Draw matched-pair connecting lines (pz event → matched pt event)
    for pz_i, pt_j in enumerate(best_pt_idx):
        x1, y1 = pz_momenta[pz_i, col], pz_reco[pz_i, col]
        x2, y2 = pt_momenta[pt_j,  col], pt_reco[pt_j, col]
        ax.plot([x1, x2], [y1, y2], color='gray', lw=1.0, alpha=0.5, zorder=3)

    lims = [min(all_tru[:, col].min(), all_rec[:, col].min()) - 30,
            max(all_tru[:, col].max(), all_rec[:, col].max()) + 30]
    ax.plot(lims, lims, 'k--', lw=1.2, alpha=0.6, label='y = x')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(f"True {label}", fontsize=10)
    ax.set_ylabel(f"Predicted {label}", fontsize=10)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.tick_params(colors='black')
    for sp in ax.spines.values():
        sp.set_color('black')
    if col == 0:
        ax.legend(fontsize=8, edgecolor='black')

fig3.suptitle(
    "Reco model: true vs predicted for pz/pt degenerate families\n"
    "Gray lines connect matched pairs (similar images, different truth)",
    fontsize=11, fontweight='bold', color='black')
fig3.tight_layout()
scatter_path = os.path.join(OUT_DIR, "plot_pz_reco_scatter.png")
fig3.savefig(scatter_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close(fig3)
print(f"Saved → {scatter_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 4: reco pz prediction vs true pz (pz family only) + matched pt reco pz
# Directly shows whether the reco model tracks the true pz along the curve
# ══════════════════════════════════════════════════════════════════════════════
fig4, ax4 = plt.subplots(figsize=(7, 4.5))
fig4.patch.set_facecolor('white')
ax4.set_facecolor('white')

# pz family: true pz vs reco pz
ax4.plot(PZ_VALUES, pz_reco[:, 2], 'o-', color='tab:blue', lw=2, ms=8,
         label='pz family: reco pz', zorder=5)
ax4.plot(PZ_VALUES, PZ_VALUES, 'k--', lw=1.5, alpha=0.7, label='y = x (perfect)', zorder=4)

# Matched pt events: show what the reco model predicts for pz
matched_pt_reco_pz  = pt_reco[best_pt_idx, 2]
matched_pt_true_pz  = pt_momenta[best_pt_idx, 2]   # all 0 for pt family
ax4.plot(PZ_VALUES, matched_pt_reco_pz, 's--', color='tab:orange', lw=2, ms=8,
         label='matched pt event: reco pz', zorder=5)
ax4.axhline(0, color='tab:orange', lw=1.0, linestyle=':', alpha=0.6, label='pt family truth pz=0')

# Annotate matched EMD
for i, (pz_val, emd_val) in enumerate(zip(PZ_VALUES, best_emd)):
    ax4.annotate(f"EMD={emd_val:.3f}", xy=(pz_val, pz_reco[i, 2]),
                 xytext=(5, 8), textcoords='offset points',
                 fontsize=7, color='tab:blue', alpha=0.8)

ax4.set_xlabel("True pz of pz-family event (MeV/c)", fontsize=11)
ax4.set_ylabel("Reco predicted pz (MeV/c)", fontsize=11)
ax4.set_title(
    "Can reco model track pz along the degeneracy curve?\n"
    "Blue = pz event reco,  Orange = its visually-matched pt=0 event reco",
    fontsize=10, fontweight='bold')
ax4.tick_params(colors='black')
for sp in ax4.spines.values():
    sp.set_color('black')
ax4.legend(fontsize=9, edgecolor='black')
fig4.tight_layout()
pz_track_path = os.path.join(OUT_DIR, "plot_pz_reco_pztrack.png")
fig4.savefig(pz_track_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close(fig4)
print(f"Saved → {pz_track_path}")


# ── Print summary table ────────────────────────────────────────────────────────
print("\n" + "="*80)
print(f"{'pz_event':>10}  {'matched pt k':>12}  {'EMD':>8}  {'pz truth':>10}  {'pz reco':>10}  {'matched pz reco':>16}")
print("-"*80)
for i in range(N_PZ):
    j    = best_pt_idx[i]
    emd  = best_emd[i]
    pz_t = pz_momenta[i, 2]
    pz_r = pz_reco[i, 2]
    mpr  = pt_reco[j, 2]
    k    = PT_SCALES[j]
    print(f"  pz={pz_t:+5.0f}  k={k:.2f}  EMD={emd:.4f}  truth_pz={pz_t:+6.0f}  reco_pz={pz_r:+6.0f}  matched_reco_pz={mpr:+6.0f}")
print("="*80)
print("\nDone.")
