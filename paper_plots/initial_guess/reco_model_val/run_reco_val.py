#!/usr/bin/env python3
"""
Runs the reco model on truth images and final LDM images from reparam_test and
unbal_emd_test, then plots truth momentum vs reco momentum for all three
image sets:
  - truth    (black): reco predictions from target_img (truth detector images)
  - reparam  (red):   reco predictions from final_img (best reparam_test LDM image)
  - unbal_emd (green): reco predictions from final_img (best unbal_emd_test LDM image)
"""

import sys
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Path setup ──────────────────────────────────────────────────────────────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
TEST_INF_DIR  = os.path.dirname(SCRIPT_DIR)
INFERENCE_DIR = os.path.dirname(TEST_INF_DIR)

sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, '/n/home11/zimani/reco_model')

from ResNet import ResNet50

# ── Config ──────────────────────────────────────────────────────────────────────
RESULTS_DIR   = os.path.join(TEST_INF_DIR, 'results')
REPARAM_DIR   = os.path.join(RESULTS_DIR, 'reparam_test',   'events')
UNBAL_DIR     = os.path.join(RESULTS_DIR, 'unbal_emd_test', 'events')
RECO_CKPT     = '/n/home11/zimani/reco_model/checkpoints/ResNet50_edep_v4/ResNet50_epoch100.pt'
SCALE         = 500.0
N_EVENTS      = 100


# ── Helpers ─────────────────────────────────────────────────────────────────────

def load_events(events_dir, n_events=N_EVENTS):
    """
    Load truth_mom (3,), target_img (64,64), and final_img (64,64) per event.
    Returns three (N, *) numpy arrays.
    """
    truth_moms, target_imgs, final_imgs = [], [], []
    for i in range(n_events):
        ddir = os.path.join(events_dir, f'event_{i:03d}', 'data_files')
        truth_moms.append(np.load(os.path.join(ddir, 'truth_mom.npy')).squeeze())
        target_imgs.append(np.load(os.path.join(ddir, 'target_img.npy')))
        best = os.path.join(ddir, 'best_img.npy')
        final_imgs.append(np.load(best if os.path.exists(best) else os.path.join(ddir, 'final_img.npy')))
    return (np.array(truth_moms),   # (N, 3)  [px, py, pz] MeV
            np.array(target_imgs),  # (N, 64, 64)
            np.array(final_imgs))   # (N, 64, 64)


def run_reco(model, imgs, device, batch_size=64):
    """
    Run reco model on images.
    imgs: (N, 64, 64) numpy array
    Returns (N, 4) array of [px, py, pz, |p|] in MeV.
    pz is derived from the reco's (px, py, |p|) output.
    """
    preds = []
    with torch.no_grad():
        for start in range(0, len(imgs), batch_size):
            batch = torch.tensor(imgs[start:start + batch_size],
                                 dtype=torch.float32, device=device).unsqueeze(1)
            out = model(batch).cpu().numpy() * SCALE  # (B, 3): px, py, |p|
            px, py, pmag = out[:, 0], out[:, 1], out[:, 2]
            pz = np.sqrt(np.clip(pmag**2 - px**2 - py**2, 0, None))
            preds.append(np.stack([px, py, pz, pmag], axis=1))
    return np.concatenate(preds, axis=0)  # (N, 4)


def to_4mom(moms_3):
    """(N, 3) [px, py, pz] → (N, 4) [px, py, pz, |p|]"""
    pmag = np.linalg.norm(moms_3, axis=1, keepdims=True)
    return np.concatenate([moms_3, pmag], axis=1)


def make_plot(truth4_t, reco_truth,
              truth4_r, reco_reparam,
              truth4_u, reco_unbal,
              out_path):
    """
    4-panel scatter: truth momentum vs reco-predicted momentum.
    truth4_*:   (N, 4) ground-truth [px, py, pz, |p|]
    reco_*:     (N, 4) reco predictions [px, py, pz, |p|]
    """
    component_labels = [r'$p_x$ (MeV)', r'$p_y$ (MeV)',
                        r'$p_z$ (MeV)', r'$|p|$ (MeV)']

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for i, (ax, clabel) in enumerate(zip(axes, component_labels)):
        all_t = np.concatenate([truth4_t[:, i], truth4_r[:, i], truth4_u[:, i]])
        lo, hi = all_t.min(), all_t.max()
        pad = (hi - lo) * 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                'k--', lw=0.8, alpha=0.4, zorder=0)

        ax.scatter(truth4_t[:, i], reco_truth[:, i],
                   c='black', s=10, alpha=0.5, label='truth', zorder=3)
        ax.scatter(truth4_r[:, i], reco_reparam[:, i],
                   c='red',   s=10, alpha=0.5, label='reparam', zorder=2)
        ax.scatter(truth4_u[:, i], reco_unbal[:, i],
                   c='green', s=10, alpha=0.5, label='unbal\_emd', zorder=1)

        ax.set_xlabel(f'truth {clabel}')
        ax.set_ylabel(f'reco {clabel}')
        ax.set_title(clabel)
        if i == 0:
            ax.legend(markerscale=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 1. Load per-event data
    print(f"\nLoading reparam_test events...")
    truth_moms_r, target_imgs_r, final_imgs_r = load_events(REPARAM_DIR)

    print(f"Loading unbal_emd_test events...")
    truth_moms_u, target_imgs_u, final_imgs_u = load_events(UNBAL_DIR)

    # 2. Load reco model
    print(f"\nLoading reco model from {RECO_CKPT}...")
    reco = ResNet50(num_classes=3, channels=1, norm='batch')
    ckpt = torch.load(RECO_CKPT, map_location='cpu', weights_only=True)
    reco.load_state_dict(ckpt['model_state_dict'])
    reco.to(device).eval()
    print("Reco model loaded.")

    # 4. Run reco predictions
    print(f"\nRunning reco on truth images...")
    reco_truth   = run_reco(reco, target_imgs_r, device)

    print(f"Running reco on reparam final images...")
    reco_reparam = run_reco(reco, final_imgs_r, device)

    print(f"Running reco on unbal_emd final images...")
    reco_unbal   = run_reco(reco, final_imgs_u, device)

    # 5. Build 4-momentum truth arrays
    truth4_t = to_4mom(truth_moms_r)   # truth images share events with reparam
    truth4_r = to_4mom(truth_moms_r)
    truth4_u = to_4mom(truth_moms_u)

    # 6. Plot
    out_path = os.path.join(SCRIPT_DIR, 'plot_reco_model_val.png')
    make_plot(truth4_t, reco_truth,
              truth4_r, reco_reparam,
              truth4_u, reco_unbal,
              out_path)

    print("\nDone.")


if __name__ == '__main__':
    main()
