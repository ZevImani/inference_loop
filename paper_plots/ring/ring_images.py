#!/usr/bin/env python3
"""
ring_images.py
==============
Generate LDM images for momenta arranged in a circle of radius 50 MeV around
the true momentum in the px-py plane, then display each generated image at its
(px, py) position to justify the uncertainty ring in inference plots.

Loads sample4 true image and truth momentum, generates images for N points on
the ring, and composites them on a px-py grid.
"""

import numpy as np
import sys
import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Path setup ──────────────────────────────────────────────────────────────
INFERENCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(INFERENCE_ROOT)
sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append('/n/home11/zimani/latent-diffusion')

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from gradient_guided.gradient_mcmc_production import DifferentiableLDMGenerator

# ── Config ──────────────────────────────────────────────────────────────────
CONFIG_PATH    = '/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml'
CHECKPOINT_PATH = '/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt'

DATA_DIR = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val/'
RANDOM_SEED = 10

RING_RADII  = [25, 50]  # MeV — one ring per radius
N_POINTS    = 8             # images per ring
DDIM_STEPS  = 50

SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ring_images.png')


# ── Helpers ─────────────────────────────────────────────────────────────────

def load_ldm(device):
    print('Loading LDM...')
    config = OmegaConf.load(CONFIG_PATH)
    pl_sd  = torch.load(CHECKPOINT_PATH, map_location='cpu')
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd['state_dict'], strict=False)
    ldm.to(device).eval()
    print('LDM loaded.')
    return ldm


@torch.no_grad()
def generate(generator, px, py, pz):
    return generator(float(px), float(py), float(pz)).cpu().numpy()


def place_image(ax, img, px, py, xlim, ylim, img_frac=0.11, cmap='gray', vmax=None):
    """Place a 64×64 image as an inset at the (px, py) data coordinate."""
    x_frac = (px - xlim[0]) / (xlim[1] - xlim[0])
    y_frac = (py - ylim[0]) / (ylim[1] - ylim[0])
    half   = img_frac / 2.0
    # inset_axes bounds: [left, bottom, width, height] in axes fraction
    ax_ins = ax.inset_axes([x_frac - half, y_frac - half, img_frac, img_frac])
    ax_ins.imshow(img, cmap=cmap, vmin=0, vmax=vmax, origin='upper', aspect='equal')
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    for spine in ax_ins.spines.values():
        spine.set_linewidth(0.6)
        spine.set_edgecolor('#aaaaaa')
    return ax_ins


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load a random event from the dataset
    all_files = sorted(
        int(f[len('batch_'):f.index('.npy')])
        for f in os.listdir(DATA_DIR)
        if f.startswith('batch_') and not f.startswith('batch_mom_') and f.endswith('.npy')
    )
    rng = np.random.default_rng(RANDOM_SEED)
    batch_idx = rng.choice(all_files)
    images  = np.load(os.path.join(DATA_DIR, f'batch_{batch_idx}.npy'))
    momenta = np.load(os.path.join(DATA_DIR, f'batch_mom_{batch_idx}.npy'))[:, :3]
    event_idx = rng.integers(len(images))
    target_img = images[event_idx].astype(np.float32)
    truth_mom  = momenta[event_idx].astype(np.float32)
    TRUTH_PX, TRUTH_PY, TRUTH_PZ = float(truth_mom[0]), float(truth_mom[1]), float(truth_mom[2])
    print(f'Target image: shape={target_img.shape}, max={target_img.max():.3f}')
    print(f'Truth momentum: px={TRUTH_PX}, py={TRUTH_PY}, pz={TRUTH_PZ}')

    # Load LDM and generator
    ldm       = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                           ddim_steps_standard=DDIM_STEPS)

    # Ring points evenly spaced in angle, one set per radius
    angles = np.linspace(0, 2 * np.pi, N_POINTS, endpoint=False)
    rings  = {}   # radius -> {'px', 'py', 'images'}
    for radius in RING_RADII:
        rings[radius] = {
            'px': TRUTH_PX + radius * np.cos(angles),
            'py': TRUTH_PY + radius * np.sin(angles),
        }

    # Generate images for every ring
    total = len(RING_RADII) * N_POINTS
    counter = 0
    for radius, rd in rings.items():
        print(f'\nGenerating {N_POINTS} images for ring R={radius} MeV...')
        imgs = []
        for px, py in zip(rd['px'], rd['py']):
            counter += 1
            print(f'  [{counter}/{total}] px={px:.1f}, py={py:.1f}')
            imgs.append(generate(generator, px, py, TRUTH_PZ))
        rd['images'] = imgs

    # Generate image at truth momentum
    print('\nGenerating truth-momentum image...')
    truth_gen = generate(generator, TRUTH_PX, TRUTH_PY, TRUTH_PZ)

    # Shared colour scale: 99th percentile across all images
    all_imgs = [img for rd in rings.values() for img in rd['images']] + [truth_gen]
    all_vals = np.concatenate([img.ravel() for img in all_imgs])
    vmax = float(np.percentile(all_vals[all_vals > 0], 99)) if (all_vals > 0).any() else 1.0
    print(f'\nvmax (99th pct): {vmax:.4f}')

    # ── Plot ────────────────────────────────────────────────────────────────

    max_radius = max(RING_RADII)
    min_arc_spacing = 2 * min(RING_RADII) * np.sin(np.pi / N_POINTS)

    # Target ~8% of axes width per image; cap at 0.85× arc spacing to avoid
    # overlap on the innermost ring. Then derive the tightest axis range that
    # fits all rings without clipping the outermost images.
    IMG_FRAC_TARGET = 0.08
    img_size_data   = 0.85 * min_arc_spacing           # image width in data units (MeV)
    data_range      = max(img_size_data / IMG_FRAC_TARGET,
                          2 * (max_radius + img_size_data / 2 + 5))
    img_frac        = img_size_data / data_range

    half_range = data_range / 2
    xlim = (TRUTH_PX - half_range, TRUTH_PX + half_range)
    ylim = (TRUTH_PY - half_range, TRUTH_PY + half_range)

    # One colour per ring
    ring_colors = plt.cm.tab10(np.linspace(0, 0.6, len(RING_RADII)))

    fig, ax = plt.subplots(figsize=(12, 12))

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel('$p_x$ (MeV)', fontsize=14)
    ax.set_ylabel('$p_y$ (MeV)', fontsize=14)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3)

    # Draw one circle + scatter per radius
    for (radius, rd), color in zip(rings.items(), ring_colors):
        ring_patch = mpatches.Circle(
            (TRUTH_PX, TRUTH_PY), radius,
            fill=False, edgecolor=color, linewidth=1.5, linestyle='--', zorder=3,
            label=f'R = {radius} MeV',
        )
        ax.add_patch(ring_patch)

        for px, py in zip(rd['px'], rd['py']):
            ax.plot([TRUTH_PX, px], [TRUTH_PY, py],
                    color='#aaaaaa', linewidth=0.5, zorder=2)

        ax.scatter(rd['px'], rd['py'], s=25, color=color, zorder=4,
                   edgecolors='white', linewidths=0.5)

    # Mark truth momentum
    ax.scatter([TRUTH_PX], [TRUTH_PY], s=350, marker='*', color='crimson',
               zorder=2, edgecolors='black', linewidths=0.8,
               label=f'Truth ({TRUTH_PX:.0f}, {TRUTH_PY:.0f})')

    ax.legend(loc='upper right', fontsize=10)

    # Place ring images at their px, py positions
    for rd in rings.values():
        for px, py, img in zip(rd['px'], rd['py'], rd['images']):
            place_image(ax, img, px, py, xlim, ylim, img_frac=img_frac,
                        cmap='gray', vmax=vmax)

    # Place truth-momentum image at the centre
    place_image(ax, truth_gen, TRUTH_PX, TRUTH_PY, xlim, ylim,
                img_frac=img_frac * 1.15, cmap='gray', vmax=vmax)

    radii_str = ', '.join(str(r) for r in RING_RADII)
    ax.set_title(
        f'Ring Radii [{radii_str}] MeV Around '
        f'p = ({TRUTH_PX:.1f}, {TRUTH_PY:.1f}, {TRUTH_PZ:.1f}) MeV',
        fontsize=14, fontweight='bold', pad=10,
    )

    plt.savefig(SAVE_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved: {SAVE_PATH}')


if __name__ == '__main__':
    main()
