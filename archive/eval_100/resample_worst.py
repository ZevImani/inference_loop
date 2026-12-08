"""
resample_worst.py

Run the LDM conditioned on the truth momentum of one selected worst-loss event
(10 batches of 32 = 320 images total).  Compute EMD against the truth image,
then save:
  - plots/resample_worst<N>_truth.png      — truth image for the selected event
  - plots/resample_worst<N>_best9.png      — 3×3 grid of the 9 best generated images
  - results/resample_worst<N>_320_emds.npz — all generated images + EMD scores

Change WORST_EVENT_RANK to select which of the 10 worst events to use
(0 = single worst, 1 = second worst, …, 9 = tenth worst).
"""

import os
import sys
import time
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append('/n/home11/zimani/latent-diffusion')
sys.path.append('/n/home11/zimani/reco_model/')

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from geomloss import SamplesLoss

# ── Select which of the 10 worst events to process ────────────────────────────
# 0 = worst, 1 = second worst, …, 9 = tenth worst
WORST_EVENT_RANK = 1

HERE         = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR    = os.path.join(HERE, 'plots')
RESULTS_DIR  = os.path.join(HERE, 'results')
WORST_NPZ    = os.path.join(RESULTS_DIR, 'worst_10_events.npz')

CONFIG_PATH  = '/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml'
CKPT_PATH    = '/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt'

BG_THRESH    = 5e-2
DDIM_STEPS   = 50
N_BATCHES    = 100
BATCH_SIZE   = 32          # images per batch  →  N_BATCHES × BATCH_SIZE = 320 total
N_BEST       = 9


# ── EMD ───────────────────────────────────────────────────────────────────────

def _weights_and_positions(img: torch.Tensor):
    pos = torch.nonzero(img, as_tuple=False).float()
    if len(pos) == 0:
        return torch.zeros(1, device=img.device), torch.zeros(1, 2, device=img.device)
    w = img[pos[:, 0].long(), pos[:, 1].long()]
    return w, pos


def compute_emd(gen_img: torch.Tensor, truth_img: torch.Tensor) -> float:
    """EMD between two (H, W) tensors treated as spatial distributions."""
    gen_w,   gen_p   = _weights_and_positions(gen_img)
    truth_w, truth_p = _weights_and_positions(truth_img)
    if gen_w.sum() < 1e-8 or truth_w.sum() < 1e-8:
        return float('inf')
    gen_w   = gen_w   / gen_w.sum()
    truth_w = truth_w / truth_w.sum()
    loss_fn = SamplesLoss('sinkhorn', p=1, blur=0.01)
    return loss_fn(gen_w, gen_p, truth_w, truth_p).item()


# ── LDM helpers ───────────────────────────────────────────────────────────────

def load_ldm(device: torch.device):
    config = OmegaConf.load(CONFIG_PATH)
    pl_sd  = torch.load(CKPT_PATH, map_location='cpu')
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd['state_dict'], strict=False)
    ldm.to(device).eval()
    return ldm


@torch.no_grad()
def generate_batch(ldm, sampler: DDIMSampler,
                   momentum: np.ndarray,
                   batch_size: int,
                   device: torch.device) -> torch.Tensor:
    """
    Generate `batch_size` images conditioned on a single (px, py, pz) momentum.

    Returns
    -------
    imgs : (batch_size, 64, 64) float32 tensor on CPU
    """
    mom_norm = torch.tensor(momentum / 500.0, dtype=torch.float32,
                            device=device).unsqueeze(0)          # [1, 3]

    # conditioning: [1, 3, n_embed] → expand to [batch_size, 3, n_embed]
    cond_single = ldm.get_learned_conditioning(mom_norm)
    cond = cond_single.expand(batch_size, *cond_single.shape[1:]).contiguous()

    shape = [3, 16, 16]
    samples, _ = sampler.sample(
        S=DDIM_STEPS,
        conditioning=cond,
        batch_size=batch_size,
        shape=shape,
        verbose=False,
        eta=0.0,
    )

    decoded = ldm.decode_first_stage(samples)       # [B, 1, 64, 64]
    imgs = decoded.squeeze(1).cpu().float()          # [B, 64, 64]
    imgs[imgs < BG_THRESH] = 0.0
    return imgs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=WORST_EVENT_RANK,
                        help='Which of the 10 worst events to use (0=worst, …, 9=tenth worst)')
    parser.add_argument('--worst-npz', default=WORST_NPZ)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    t_start = time.time()
    rank   = args.rank
    device = torch.device(args.device)
    os.makedirs(PLOTS_DIR,   exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    out_npz       = os.path.join(RESULTS_DIR, f'resample_worst{rank}_320_emds.npz')
    out_plot_best = os.path.join(PLOTS_DIR,   f'resample_worst{rank}_best9.png')
    out_plot_truth = os.path.join(PLOTS_DIR,  f'resample_worst{rank}_truth.png')

    # ── load selected event ───────────────────────────────────────────────────
    print(f'Loading worst events from {args.worst_npz}')
    worst = np.load(args.worst_npz)
    mom   = worst['truth_momentum'][rank]     # (3,)
    truth_img_np = worst['truth_images'][rank]  # (64, 64)
    orig_idx     = int(worst['event_indices'][rank])
    orig_loss    = float(worst['final_loss'][rank])

    print(f'  Using rank-{rank} worst event  '
          f'(original eval idx={orig_idx},  eval loss={orig_loss:.4f})')
    print(f'  Truth momentum: p=({mom[0]:.1f}, {mom[1]:.1f}, {mom[2]:.1f}) MeV  '
          f'|p|={np.linalg.norm(mom):.1f} MeV')

    # ── save truth image ──────────────────────────────────────────────────────
    fig_t, ax_t = plt.subplots(figsize=(4, 4))
    ax_t.imshow(truth_img_np, origin='lower', cmap='gray', aspect='equal')
    ax_t.axis('off')
    ax_t.set_title(
        f'Truth image  (rank-{rank} worst, orig idx {orig_idx})\n'
        f'p=({mom[0]:.0f}, {mom[1]:.0f}, {mom[2]:.0f}) MeV   '
        f'eval EMD={orig_loss:.4f}',
        fontsize=9,
    )
    fig_t.tight_layout()
    fig_t.savefig(out_plot_truth, dpi=150, bbox_inches='tight')
    plt.close(fig_t)
    print(f'  Truth image saved → {out_plot_truth}')

    # ── load LDM ──────────────────────────────────────────────────────────────
    print('Loading LDM…')
    ldm     = load_ldm(device)
    sampler = DDIMSampler(ldm)
    print('LDM loaded.\n')

    tgt = torch.tensor(truth_img_np, dtype=torch.float32, device=device)
    tgt[tgt < BG_THRESH] = 0.0

    # ── generate 10 batches of 32 ─────────────────────────────────────────────
    n_total   = N_BATCHES * BATCH_SIZE
    all_imgs  = np.empty((n_total, 64, 64), dtype=np.float32)
    all_emds  = np.empty(n_total,           dtype=np.float64)

    for b in range(N_BATCHES):
        print(f'  Batch {b+1}/{N_BATCHES}…', end='  ', flush=True)
        imgs = generate_batch(ldm, sampler, mom, BATCH_SIZE, device)  # (32, 64, 64)

        start = b * BATCH_SIZE
        for j in range(BATCH_SIZE):
            all_emds[start + j] = compute_emd(imgs[j].to(device), tgt)
        all_imgs[start:start + BATCH_SIZE] = imgs.numpy()

        batch_emds = all_emds[start:start + BATCH_SIZE]
        print(f'EMD  min={batch_emds.min():.4f}  mean={batch_emds.mean():.4f}  max={batch_emds.max():.4f}')

    print(f'\nAll {n_total} images:  '
          f'EMD min={all_emds.min():.4f}  mean={all_emds.mean():.4f}  max={all_emds.max():.4f}')

    # ── save results ──────────────────────────────────────────────────────────
    np.savez(out_npz,
             gen_images=all_imgs,
             emds=all_emds,
             truth_image=truth_img_np,
             truth_momentum=mom,
             orig_idx=orig_idx,
             orig_loss=orig_loss)
    print(f'Saved → {out_npz}')

    # ── 3×3 grid of 9 best ────────────────────────────────────────────────────
    finite_mask = np.isfinite(all_emds)
    ranked      = np.argsort(all_emds)
    best_idx    = ranked[finite_mask[ranked]][:N_BEST]

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    fig.suptitle(
        f'Best {N_BEST} generated images from {n_total} LDM samples\n'
        f'rank-{rank} worst event (orig idx {orig_idx})  '
        f'p=({mom[0]:.0f},{mom[1]:.0f},{mom[2]:.0f}) MeV',
        fontsize=11, y=1.01,
    )

    for ax, flat_idx in zip(axes.flat, best_idx):
        emd = all_emds[flat_idx]
        ax.imshow(all_imgs[flat_idx], origin='lower', cmap='gray', aspect='equal')
        ax.axis('off')
        ax.set_title(f'EMD={emd:.4f}', fontsize=9)

    fig.tight_layout()
    fig.savefig(out_plot_best, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved → {out_plot_best}')
    print(f'\nTotal time: {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
