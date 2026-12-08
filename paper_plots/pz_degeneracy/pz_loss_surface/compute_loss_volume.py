"""
compute_loss_volume.py

Load a single event from the edep_protons64_v2 validation dataset and evaluate
the EMD loss over a 3D (px, py, pz) grid restricted to the spherical shell
p_min <= |p| <= p_max.  Grid points outside the shell are skipped and stored
as NaN.  Generation is batched across the GPU so many momenta share a single
DDIM forward pass.

Output .npz keys
----------------
  loss_volume  float32 [n_px, n_py, n_pz]  EMD at shell points; NaN elsewhere
  shell_mask   bool    [n_px, n_py, n_pz]  True where loss was evaluated
  px_vals      float32 [n_px]              axis values in MeV/c
  py_vals      float32 [n_py]
  pz_vals      float32 [n_pz]
  truth_mom    float32 [3]                 true (px, py, pz)
  target_img   float32 [64, 64]
  p_min        float32                     inner shell radius (MeV/c)
  p_max        float32                     outer shell radius (MeV/c)
  step         float32                     grid spacing (MeV/c)
  n_avg        int32                       LDM samples averaged per point
  ddim_steps   int32
  batch_idx    int32
  event_idx    int32

Usage
-----
  # default: 50 MeV/c grid, shell 300–450 MeV, gen_batch=16
  python compute_loss_volume.py --batch 0 --event 0

  # finer grid, more averaging
  python compute_loss_volume.py --batch 0 --event 0 --step 25 --n-avg 4

  # coarse quick run
  python compute_loss_volume.py --batch 0 --event 0 --step 75 --ddim-steps 10

  # custom shell
  python compute_loss_volume.py --batch 0 --event 0 --p-min 250 --p-max 500
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import argparse
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from helper_inference import emd_loss_with_gradients

# ── Paths ──────────────────────────────────────────────────────────────────────
LDM_CONFIG = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
VAL_DIR    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))

# Training-distribution momentum bound — don't query outside this
TRAINING_PMAG_MAX = 420.0

# Applied after decode to suppress noise floor (matches helper_inference.py)
BACKGROUND_THRESHOLD = 5e-2


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--batch',         type=int,   default=0,
                   help='Batch file index (loads batch_<N>.npy). Default: 0')
    p.add_argument('--event',         type=int,   default=53,
                   help='Event index within the batch (0–127). Default: 0')
    p.add_argument('--p-min',         type=float, default=300.0,
                   help='Inner shell radius in MeV/c. Default: 300')
    p.add_argument('--p-max',         type=float, default=450.0,
                   help='Outer shell radius in MeV/c. Default: 450')
    p.add_argument('--step',          type=float, default=10.0,
                   help='Grid spacing (coarseness) in MeV/c. Larger = coarser. Default: 10')
    p.add_argument('--n-avg',         type=int,   default=1,
                   help='LDM samples averaged per grid point for noise reduction. Default: 1')
    p.add_argument('--ddim-steps',    type=int,   default=15,
                   help='DDIM denoising steps per generation. Default: 15')
    p.add_argument('--gen-batch-size', type=int,  default=16,
                   help='Number of momenta processed per batched LDM call. Default: 16')
    p.add_argument('--out',           type=str,   default=None,
                   help='Output .npz path. Default: loss_volume_b<B>_e<E>.npz in script dir')
    p.add_argument('--dry-run',       action='store_true',
                   help='Time one batch and print a wall-time estimate without running the full grid.')
    return p.parse_args()


# ── LDM loading ────────────────────────────────────────────────────────────────
def load_ldm(device):
    print(f"Loading LDM on {device}...")
    config = OmegaConf.load(LDM_CONFIG)
    pl_sd  = torch.load(LDM_CKPT, map_location="cpu")
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd["state_dict"], strict=False)
    ldm.to(device).eval()
    if hasattr(ldm, 'cond_stage_model') and hasattr(ldm.cond_stage_model, 'device'):
        ldm.cond_stage_model.device = device
    sampler = DDIMSampler(ldm)
    print("LDM ready.\n")
    return ldm, sampler


# ── Dataset loading ────────────────────────────────────────────────────────────
def load_event(batch_idx, event_idx):
    imgs = np.load(os.path.join(VAL_DIR, f"batch_{batch_idx}.npy"))      # (128, 64, 64)
    moms = np.load(os.path.join(VAL_DIR, f"batch_mom_{batch_idx}.npy"))  # (128, 3)
    return imgs[event_idx].astype(np.float32), moms[event_idx].astype(np.float32)


# ── Batched generation ─────────────────────────────────────────────────────────
def generate_batch(ldm, sampler, ddim_steps, device, momenta_np):
    """
    Generate images for a batch of momenta in a single DDIM forward pass.

    momenta_np : (B, 3) float32 array, (px, py, pz) in MeV/c
    Returns    : (B, H, W) float32 tensor on device, background-thresholded
    """
    B     = len(momenta_np)
    mom_t = torch.tensor(momenta_np, dtype=torch.float32, device=device) / 500.0  # [B, 3]

    with torch.no_grad():
        conditioning = ldm.get_learned_conditioning(mom_t)  # [B, seq, dim]

        C = ldm.model.diffusion_model.in_channels
        S = ldm.model.diffusion_model.image_size

        samples, _ = sampler.sample(
            S=ddim_steps,
            conditioning=conditioning,
            batch_size=B,
            shape=[C, S, S],
            verbose=False,
            eta=0.0,
        )  # [B, C, S, S]

        decoded = ldm.decode_first_stage(samples)  # [B, 1, H, W]
        imgs    = decoded.squeeze(1).clone()        # [B, H, W]
        imgs[imgs < BACKGROUND_THRESHOLD] = 0.0

    return imgs  # [B, H, W]


# ── Batched EMD ────────────────────────────────────────────────────────────────
def emd_for_batch(imgs, target_t, reg=0.01):
    """
    Compute EMD(imgs[i], target_t) for all i in a single SamplesLoss call.

    Uses only the union of non-zero pixels across the batch and target as
    support points, reducing the Sinkhorn cost matrix from [B, N, N] (N=4096)
    to [B, K, K] where K is the number of active pixels (typically 100–500 for
    these sparse detector images).  This keeps time nearly independent of B.

    imgs     : [B, H, W] tensor on device
    target_t : [H, W]   tensor on device
    Returns  : float32 numpy array of shape [B]
    """
    from geomloss import SamplesLoss

    B, H, W = imgs.shape
    N = H * W

    # Pixel coordinate grid
    ys = torch.arange(H, dtype=torch.float32, device=imgs.device)
    xs = torch.arange(W, dtype=torch.float32, device=imgs.device)
    gy, gx  = torch.meshgrid(ys, xs, indexing='ij')
    all_pos = torch.stack([gy.flatten(), gx.flatten()], dim=1)  # [N, 2]

    tgt_flat = target_t.flatten().detach()  # [N]
    gen_flat = imgs.reshape(B, N)           # [B, N]

    # Sparse support: union of non-zero pixels across target and all generated images
    active  = (tgt_flat > 0) | (gen_flat > 0).any(dim=0)  # [N] bool
    pos_k   = all_pos[active]                               # [K, 2]

    tgt_k = tgt_flat[active]
    tgt_k = tgt_k / (tgt_k.sum() + 1e-8)                  # [K] normalised

    gen_k = gen_flat[:, active]                             # [B, K]
    gen_k = gen_k / (gen_k.sum(dim=1, keepdim=True) + 1e-8)  # [B, K] normalised

    # Both sides must be [B, K, ...] — geomloss requires matching batch dim
    pos_b = pos_k.unsqueeze(0).expand(B, -1, -1).contiguous()  # [B, K, 2]
    tgt_b = tgt_k.unsqueeze(0).expand(B, -1).contiguous()      # [B, K]

    with torch.no_grad():
        losses = SamplesLoss("sinkhorn", p=1, blur=reg)(gen_k, pos_b, tgt_b, pos_b)

    return losses.detach().cpu().numpy().astype(np.float32)  # [B]


# ── Grid construction ──────────────────────────────────────────────────────────
def make_shell_grid(p_min, p_max, step):
    """
    Build a Cartesian grid spanning [-axis_max, axis_max]³ at spacing `step`,
    then compute a boolean mask for the shell p_min <= |p| <= p_max.

    axis_max is clamped to TRAINING_PMAG_MAX so we never query outside the
    training distribution.

    Returns
    -------
    px_vals, py_vals, pz_vals : float32 1-D arrays
    shell_mask                : bool array [n_px, n_py, n_pz]
    valid_ijk                 : int array  [N_valid, 3]  indices of shell points
    """
    axis_max = min(p_max, TRAINING_PMAG_MAX)

    # Build symmetric axis: 0, ±step, ±2*step, ... up to axis_max
    n_half  = int(np.floor(axis_max / step))
    one_side = np.arange(0, n_half + 1, dtype=np.float32) * step
    axis     = np.concatenate([-one_side[1:][::-1], one_side])  # symmetric around 0
    axis     = axis[np.abs(axis) <= axis_max + 1e-3]

    px_vals = py_vals = pz_vals = axis

    PX, PY, PZ = np.meshgrid(px_vals, py_vals, pz_vals, indexing='ij')
    pmag       = np.sqrt(PX**2 + PY**2 + PZ**2)
    shell_mask = (pmag >= p_min) & (pmag <= p_max)
    valid_ijk  = np.argwhere(shell_mask)

    return px_vals, py_vals, pz_vals, shell_mask, valid_ijk


# ── Main computation ───────────────────────────────────────────────────────────
def compute_loss_volume(ldm, sampler, target_t, px_vals, py_vals, pz_vals,
                        shell_mask, valid_ijk, gen_batch_size, n_avg,
                        ddim_steps, device):
    """
    Evaluate EMD on all shell grid points using batched LDM generation.

    Returns float32 [n_px, n_py, n_pz] with NaN at out-of-shell points.
    """
    n_px, n_py, n_pz = len(px_vals), len(py_vals), len(pz_vals)
    N_valid  = len(valid_ijk)
    n_batches = (N_valid + gen_batch_size - 1) // gen_batch_size

    print(f"  Grid axes: {n_px} × {n_py} × {n_pz} = {n_px*n_py*n_pz:,} total points")
    print(f"  Shell points: {N_valid:,}  ({100*N_valid/(n_px*n_py*n_pz):.1f}%)")
    print(f"  Batches per avg pass: {n_batches}  (gen_batch_size={gen_batch_size})")
    print(f"  Total LDM forward passes: {n_batches * n_avg}\n")

    accum = np.zeros(N_valid, dtype=np.float64)
    t0    = time.time()

    for avg_i in range(n_avg):
        for b_start in range(0, N_valid, gen_batch_size):
            b_end    = min(b_start + gen_batch_size, N_valid)
            ijk_b    = valid_ijk[b_start:b_end]

            momenta  = np.stack([
                px_vals[ijk_b[:, 0]],
                py_vals[ijk_b[:, 1]],
                pz_vals[ijk_b[:, 2]],
            ], axis=1).astype(np.float32)  # [B, 3]

            imgs   = generate_batch(ldm, sampler, ddim_steps, device, momenta)
            losses = emd_for_batch(imgs, target_t)
            accum[b_start:b_end] += losses

            total_done = avg_i * N_valid + b_end
            total_todo = n_avg * N_valid
            elapsed    = time.time() - t0
            eta        = elapsed / total_done * (total_todo - total_done)
            print(f"  avg {avg_i+1}/{n_avg}  batch {b_end//gen_batch_size}/{n_batches}"
                  f"  ETA {eta/60:.1f} min   ", end='\r')

        print(f"  avg pass {avg_i+1}/{n_avg} complete"
              f"  ({(time.time()-t0)/60:.1f} min elapsed)            ")

    accum /= n_avg

    # Scatter into 3D volume; unvisited points remain NaN
    loss_volume = np.full((n_px, n_py, n_pz), np.nan, dtype=np.float32)
    loss_volume[valid_ijk[:, 0], valid_ijk[:, 1], valid_ijk[:, 2]] = accum.astype(np.float32)

    return loss_volume


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Load event
    print(f"Loading batch {args.batch}, event {args.event}...")
    target_np, truth_mom = load_event(args.batch, args.event)
    tpx, tpy, tpz = truth_mom
    truth_pmag    = float(np.sqrt(tpx**2 + tpy**2 + tpz**2))
    print(f"  Truth: px={tpx:.1f}  py={tpy:.1f}  pz={tpz:.1f}  |p|={truth_pmag:.1f} MeV/c")
    print(f"  Image: min={target_np.min():.3f}  max={target_np.max():.3f}"
          f"  sum={target_np.sum():.1f}\n")

    in_shell = args.p_min <= truth_pmag <= args.p_max
    if not in_shell:
        print(f"  Note: truth |p|={truth_pmag:.1f} is outside shell "
              f"[{args.p_min:.0f}, {args.p_max:.0f}] MeV/c")

    target_t = torch.tensor(target_np, dtype=torch.float32, device=device)

    # Build shell grid
    print(f"Building grid: step={args.step} MeV/c"
          f"  shell=[{args.p_min:.0f}, {args.p_max:.0f}] MeV/c")
    px_vals, py_vals, pz_vals, shell_mask, valid_ijk = make_shell_grid(
        args.p_min, args.p_max, args.step)

    # Load LDM
    ldm, sampler = load_ldm(device)

    # ── Dry run: time one batch, then extrapolate ──────────────────────────────
    if args.dry_run:
        N_valid   = len(valid_ijk)
        n_batches = (N_valid + args.gen_batch_size - 1) // args.gen_batch_size

        # Use the first real batch of momenta so timings reflect actual data
        b_ijk    = valid_ijk[:args.gen_batch_size]
        momenta  = np.stack([
            px_vals[b_ijk[:, 0]],
            py_vals[b_ijk[:, 1]],
            pz_vals[b_ijk[:, 2]],
        ], axis=1).astype(np.float32)

        print("Timing one batch (generation + EMD)...")

        # Warm-up pass so CUDA kernels are compiled before timing
        _ = generate_batch(ldm, sampler, args.ddim_steps, device, momenta)
        if device == "cuda":
            torch.cuda.synchronize()

        t0   = time.time()
        imgs = generate_batch(ldm, sampler, args.ddim_steps, device, momenta)
        if device == "cuda":
            torch.cuda.synchronize()
        t_gen = time.time() - t0

        # Count active (sparse) pixels for this batch
        tgt_flat  = target_t.flatten().detach()
        gen_flat  = imgs.reshape(len(imgs), -1)
        n_active  = int(((tgt_flat > 0) | (gen_flat > 0).any(dim=0)).sum())

        t0     = time.time()
        _      = emd_for_batch(imgs, target_t)
        if device == "cuda":
            torch.cuda.synchronize()
        t_emd = time.time() - t0

        t_batch  = t_gen + t_emd
        t_total  = t_batch * n_batches * args.n_avg

        print(f"\n  Batch size        : {len(b_ijk)} momenta")
        print(f"  Active pixels (K) : {n_active} / {64*64} ({100*n_active/64/64:.1f}%)")
        print(f"  Generation time   : {t_gen:.2f} s")
        print(f"  EMD time          : {t_emd:.2f} s")
        print(f"  Total / batch     : {t_batch:.2f} s")
        print(f"\n  Shell points      : {N_valid:,}")
        print(f"  Batches per pass  : {n_batches}")
        print(f"  Averaging passes  : {args.n_avg}")
        print(f"  Total batches     : {n_batches * args.n_avg:,}")
        print(f"\n  Estimated runtime : {t_total/60:.1f} min  ({t_total/3600:.2f} h)")
        return

    # Compute loss volume
    print("Computing EMD loss volume...")
    t0          = time.time()
    loss_volume = compute_loss_volume(
        ldm, sampler, target_t,
        px_vals, py_vals, pz_vals,
        shell_mask, valid_ijk,
        args.gen_batch_size, args.n_avg,
        args.ddim_steps, device,
    )
    elapsed = time.time() - t0

    valid_losses = loss_volume[shell_mask]
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"Loss over shell: min={np.nanmin(valid_losses):.4f}"
          f"  max={np.nanmax(valid_losses):.4f}"
          f"  mean={np.nanmean(valid_losses):.4f}")

    # Save
    out_path = args.out or os.path.join(
        OUT_DIR, f"loss_volume_b{args.batch}_e{args.event}.npz")
    np.savez(out_path,
             loss_volume=loss_volume,
             shell_mask=shell_mask,
             px_vals=px_vals,
             py_vals=py_vals,
             pz_vals=pz_vals,
             truth_mom=truth_mom,
             target_img=target_np,
             p_min=np.float32(args.p_min),
             p_max=np.float32(args.p_max),
             step=np.float32(args.step),
             n_avg=np.int32(args.n_avg),
             ddim_steps=np.int32(args.ddim_steps),
             batch_idx=np.int32(args.batch),
             event_idx=np.int32(args.event))
    print(f"\nSaved → {out_path}")
    print(f"  loss_volume shape: {loss_volume.shape}")
    print(f"  shell points: {shell_mask.sum():,}")


if __name__ == '__main__':
    main()
