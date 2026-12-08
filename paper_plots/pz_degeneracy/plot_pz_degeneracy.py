#!/usr/bin/env python3
"""
plot_pz_degeneracy.py

Demonstrates pz degeneracy: real detector events with |pz| > 100 MeV/c
look visually indistinguishable from pz = 0 events found via MCMC.

Workflow
--------
1. Scan all validation batches, collect every event with |pz| > 100 MeV/c, then
   randomly sample N_EVENTS from that pool (seed=0 for reproducibility).
2. For each reference, seed MCMC from the reco model prediction with pz = 0.
3. Run random-walk MCMC over (px, py) with pz fixed at 0, using Sinkhorn EMD,
   until EMD < 0.05 (or budget exhausted).  All BATCH_SIZE proposals per
   iteration are generated in a single batched DDIM pass.
4. Plot an N_EVENTS × 2 grid: reference (left) vs MCMC-found pz = 0 (right).

Reco model outputs (px, py, |p|) — the 3rd component is total momentum magnitude,
not pz.  run_reco() returns all three raw predictions directly so the label on
each panel shows what the model actually predicts.

Outputs
-------
  arrays/ref_imgs.npy        — (N, 64, 64) real reference images
  arrays/pz0_imgs.npy        — (N, 64, 64) MCMC-found pz = 0 images
  arrays/ref_moms.npy        — (N, 3) true momenta of reference events
  arrays/pz0_moms.npy        — (N, 3) MCMC-found pz = 0 momenta
  arrays/reco_ref_moms.npy   — (N, 3) reco predictions (px, py, |p|) for reference images
  arrays/reco_pz0_moms.npy   — (N, 3) reco predictions (px, py, |p|) for pz = 0 images
  arrays/emds.npy            — (N,) best EMD per event
  arrays/pz_degeneracy_dataset.npz — all arrays bundled (keys: ref_imgs, pz0_imgs,
                                     ref_moms, pz0_moms, reco_ref_moms, reco_pz0_moms,
                                     emds, unbal_emds)
  plot_pz_degeneracy.png

Usage
-----
  python plot_pz_degeneracy.py              # full run: generation + plot
  python plot_pz_degeneracy.py --plot-only  # reload saved arrays and replot only
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import argparse
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
LDM_CONFIG = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
RECO_CKPT  = "/n/home11/zimani/reco_model/checkpoints/ResNet50_edep_v4/ResNet50_epoch40.pt"
VAL_DIR    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val/"
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))
NPY_DIR    = os.path.join(OUT_DIR, 'arrays')
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

BACKGROUND_THRESHOLD = 5e-2

# ── Config ─────────────────────────────────────────────────────────────────────
N_EVENTS     = 10     # default; overridden by --n-events
EMD_TARGET   = 0.05   # stop when global best EMD drops below this
NUM_ITERS    = 200    # max MCMC iterations per event
BATCH_SIZE   = 16     # proposals per iteration (all in one GPU pass)
MOM_STD_INIT = 80.0   # initial Gaussian proposal std (MeV/c)
MOM_STD_MIN  = 8.0    # final std after cosine annealing
EXPLORE_PROB = 0.05   # probability of accepting a worse state
DDIM_STEPS   = 20     # DDIM steps for generation

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description='pz degeneracy demo: real |pz|>100 events vs MCMC-found pz=0 partners')
parser.add_argument('--plot-only', action='store_true',
                    help='Skip generation; reload saved .npy arrays and replot.')
parser.add_argument('--use-generated', action='store_true',
                    help='Replace the validation reference image with an LDM-generated '
                         'image conditioned on the same truth momentum.')
parser.add_argument('--seed', type=int, default=None,
                    help='RNG seed for sampling validation events. Omit for a random draw.')
parser.add_argument('--save-dataset', action='store_true',
                    help='Save all arrays as a single pz_degeneracy_dataset.npz file.')
parser.add_argument('--n-events', type=int, default=None,
                    help='Number of reference/MCMC pairs to generate (default: 10). '
                         'Plot always shows at most 5.')
args = parser.parse_args()

if args.n_events is not None:
    N_EVENTS = args.n_events

# ──────────────────────────────────────────────────────────────────────────────
if args.plot_only:
    # ── Load saved arrays (no model loading needed) ────────────────────────────
    print(f"Plot-only mode — loading arrays from {NPY_DIR}/")

    def _load(fname):
        return np.load(os.path.join(NPY_DIR, fname))

    ref_imgs_arr   = _load('ref_imgs.npy')
    pz0_imgs_arr   = _load('pz0_imgs.npy')
    ref_moms_arr   = _load('ref_moms.npy')
    pz0_moms_arr   = _load('pz0_moms.npy')
    reco_ref_arr   = _load('reco_ref_moms.npy')
    reco_pz0_arr   = _load('reco_pz0_moms.npy')
    emds_arr       = _load('emds.npy')
    unbal_emds_path = os.path.join(NPY_DIR, 'unbal_emds.npy')
    unbal_emds_arr  = np.load(unbal_emds_path) if os.path.exists(unbal_emds_path) else np.full(len(emds_arr), float('nan'))

    n_loaded = len(ref_imgs_arr)
    results = [
        dict(
            ref_img   = ref_imgs_arr[i],
            ref_mom   = tuple(ref_moms_arr[i].tolist()),
            reco_ref  = tuple(reco_ref_arr[i].tolist()),
            pz0_img   = pz0_imgs_arr[i],
            pz0_mom   = tuple(pz0_moms_arr[i].tolist()),
            reco_pz0  = tuple(reco_pz0_arr[i].tolist()),
            emd       = float(emds_arr[i]),
            unbal_emd = float(unbal_emds_arr[i]),
        )
        for i in range(n_loaded)
    ]
    print(f"Loaded {n_loaded} events.\n")

else:
    # ── Full generation mode ───────────────────────────────────────────────────
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config
    from ldm.models.diffusion.ddim import DDIMSampler
    from helper_inference import emd_loss_with_gradients, unbalanced_emd_loss
    from ResNet import ResNet50

    print(f"Device : {DEVICE}")
    print(f"Events : {N_EVENTS}")
    print(f"MCMC   : {NUM_ITERS} iters × batch {BATCH_SIZE}  |  std {MOM_STD_INIT}→{MOM_STD_MIN} MeV/c\n")

    # ── Load N_EVENTS reference events randomly sampled from all qualifying data ─
    print(f"Scanning validation batches for events with |pz| > 100 MeV/c ...")
    all_candidates = []
    for batch_idx in range(50):
        img_file = os.path.join(VAL_DIR, f"batch_{batch_idx}.npy")
        mom_file = os.path.join(VAL_DIR, f"batch_mom_{batch_idx}.npy")
        if not (os.path.exists(img_file) and os.path.exists(mom_file)):
            continue
        imgs = np.load(img_file)
        moms = np.load(mom_file)
        mask = np.abs(moms[:, 2]) > 100
        for idx in np.where(mask)[0]:
            all_candidates.append({
                'img': imgs[idx].astype(np.float32),
                'mom': tuple(float(v) for v in moms[idx]),
            })
    print(f"Found {len(all_candidates)} qualifying events total.")
    assert len(all_candidates) >= N_EVENTS, \
        f"Only found {len(all_candidates)} qualifying events, need {N_EVENTS}"

    rng_select = np.random.default_rng(seed=args.seed)
    chosen_idxs = rng_select.choice(len(all_candidates), size=N_EVENTS, replace=False)
    ref_events = [all_candidates[i] for i in chosen_idxs]
    print(f"Randomly selected {N_EVENTS} events:")
    for k, ev in enumerate(ref_events):
        m = ev['mom']
        print(f"  [{k+1}] px={m[0]:+.1f}  py={m[1]:+.1f}  pz={m[2]:+.1f}  MeV/c")

    # ── Load LDM ───────────────────────────────────────────────────────────────
    print("\nLoading LDM...")
    config = OmegaConf.load(LDM_CONFIG)
    pl_sd  = torch.load(LDM_CKPT, map_location="cpu")
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd["state_dict"], strict=False)
    ldm.to(DEVICE).eval()
    if hasattr(ldm, 'cond_stage_model') and hasattr(ldm.cond_stage_model, 'device'):
        ldm.cond_stage_model.device = DEVICE
    print("LDM ready.")

    # ── Load reco model ────────────────────────────────────────────────────────
    print("Loading reco model...")
    reco = ResNet50(num_classes=3, channels=1, norm='batch')
    reco.load_state_dict(
        torch.load(RECO_CKPT, map_location='cpu', weights_only=True)['model_state_dict']
    )
    reco.to(DEVICE).eval()
    print("Reco model ready.\n")

    sampler   = DDIMSampler(ldm)
    ldm_shape = [
        ldm.model.diffusion_model.in_channels,
        ldm.model.diffusion_model.image_size,
        ldm.model.diffusion_model.image_size,
    ]

    # ── Helpers ────────────────────────────────────────────────────────────────
    def generate_batch(px_arr, py_arr, pz_val=0.0):
        """
        Generate images for B different (px, py) proposals in a single DDIM pass.
        All momenta are stacked into one [B, 3] conditioning tensor so the LDM
        runs once instead of B times.  Returns numpy array (B, 64, 64).
        """
        B   = len(px_arr)
        pz  = np.full(B, pz_val, dtype=np.float32)
        mom = np.stack([px_arr, py_arr, pz], axis=1).astype(np.float32)
        mom_t = torch.tensor(mom / 500.0, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            cond = ldm.get_learned_conditioning(mom_t)
            samples, _ = sampler.sample(
                S=DDIM_STEPS, conditioning=cond,
                batch_size=B, shape=ldm_shape,
                verbose=False, eta=0.0,
            )
            decoded = ldm.decode_first_stage(samples)
            result  = decoded.squeeze(1)
            result[result < BACKGROUND_THRESHOLD] = 0.0
        return result.cpu().numpy()

    def compute_emd(img_np, ref_np):
        """Sinkhorn EMD between two (64, 64) numpy images."""
        with torch.enable_grad():
            gen_t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE, requires_grad=True)
            ref_t = torch.tensor(ref_np, dtype=torch.float32, device=DEVICE)
            return float(emd_loss_with_gradients(gen_t, ref_t))

    def compute_unbal_emd(img_np, ref_np):
        """Unbalanced Sinkhorn EMD between two (64, 64) numpy images."""
        with torch.no_grad():
            gen_t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE)
            ref_t = torch.tensor(ref_np, dtype=torch.float32, device=DEVICE)
            return float(unbalanced_emd_loss(gen_t, ref_t))

    def run_reco(img_np):
        """
        ResNet50 raw prediction in MeV/c.
        Returns (pred[0], pred[1], pred[2]) directly without any postprocessing.
        Model was trained with targets (px, py, |p|), so pred[2] is the predicted
        total momentum magnitude, not pz.
        """
        t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = reco(t)[0].cpu().numpy() * 500.0
        return float(pred[0]), float(pred[1]), float(pred[2])

    def run_mcmc(ref_img, seed):
        """
        Random-walk MCMC over (px, py) with pz fixed at 0.
        Returns dict with best_img, best_px, best_py, best_emd.
        """
        reco_init = run_reco(ref_img)
        px_cur = float(np.clip(reco_init[0], -400, 400))
        py_cur = float(np.clip(reco_init[1], -400, 400))
        print(f"  Reco seed: px={px_cur:+.1f}  py={py_cur:+.1f}  MeV/c  (pz=0 for generation)")

        img_cur  = generate_batch(np.array([px_cur]), np.array([py_cur]))[0]
        emd_cur  = compute_emd(img_cur, ref_img)
        print(f"  Initial EMD: {emd_cur:.5f}")

        best_px, best_py = px_cur, py_cur
        best_img = img_cur.copy()
        best_emd = emd_cur
        rng      = np.random.default_rng(seed)

        for iteration in range(NUM_ITERS):
            progress = iteration / max(NUM_ITERS - 1, 1)
            std = MOM_STD_MIN + 0.5 * (MOM_STD_INIT - MOM_STD_MIN) * (1 + np.cos(np.pi * progress))

            noise    = rng.normal(0, std, size=(BATCH_SIZE, 2))
            px_props = np.clip(px_cur + noise[:, 0], -400, 400)
            py_props = np.clip(py_cur + noise[:, 1], -400, 400)

            prop_imgs = generate_batch(px_props, py_props)
            prop_emds = [compute_emd(prop_imgs[k], ref_img) for k in range(BATCH_SIZE)]

            best_k        = int(np.argmin(prop_emds))
            emd_best_prop = prop_emds[best_k]

            if emd_best_prop < best_emd:
                best_emd = emd_best_prop
                best_px  = float(px_props[best_k])
                best_py  = float(py_props[best_k])
                best_img = prop_imgs[best_k].copy()

            if emd_best_prop < emd_cur:
                px_cur, py_cur, emd_cur = float(px_props[best_k]), float(py_props[best_k]), emd_best_prop
                status = "ACCEPT"
            elif rng.random() < EXPLORE_PROB:
                rk = int(rng.integers(BATCH_SIZE))
                px_cur, py_cur, emd_cur = float(px_props[rk]), float(py_props[rk]), prop_emds[rk]
                status = "EXPLORE"
            else:
                status = "REJECT "

            print(f"  [{iteration+1:3d}/{NUM_ITERS}]  std={std:5.1f}  "
                  f"prop={emd_best_prop:.5f}  cur={emd_cur:.5f}  "
                  f"best={best_emd:.5f}  {status}")

            if best_emd < EMD_TARGET:
                print(f"  ✓ EMD target {EMD_TARGET} reached")
                break

        print(f"  Done.  Best EMD={best_emd:.5f}  px={best_px:+.1f}  py={best_py:+.1f}  pz=0")
        if best_emd >= EMD_TARGET:
            print(f"  (target {EMD_TARGET} not reached — using best found)")
        return dict(best_img=best_img, best_px=best_px, best_py=best_py, best_emd=best_emd)

    # ── Optionally replace reference images with generated ones ───────────────
    if args.use_generated:
        print("\nGenerating reference images from truth momenta (--use-generated)...")
        for k, ev in enumerate(ref_events):
            px_t, py_t, pz_t = ev['mom']
            gen = generate_batch(
                np.array([px_t], dtype=np.float32),
                np.array([py_t], dtype=np.float32),
                pz_val=float(pz_t),
            )
            ref_events[k]['img'] = gen[0]
            print(f"  [{k+1}] generated image for px={px_t:+.1f}  py={py_t:+.1f}  pz={pz_t:+.1f}  MeV/c")

    # ── Run MCMC for each reference event ─────────────────────────────────────
    results = []
    for i, ev in enumerate(ref_events):
        m = ev['mom']
        print(f"\n{'='*70}")
        print(f"Event {i+1}/{N_EVENTS}: px={m[0]:+.0f}  py={m[1]:+.0f}  pz={m[2]:+.0f}  MeV/c")
        mcmc      = run_mcmc(ev['img'], seed=42 + i)
        reco_ref  = run_reco(ev['img'])
        reco_pz0  = run_reco(mcmc['best_img'])
        unbal_emd = compute_unbal_emd(mcmc['best_img'], ev['img'])
        results.append(dict(
            ref_img   = ev['img'],
            ref_mom   = ev['mom'],
            reco_ref  = reco_ref,
            pz0_img   = mcmc['best_img'],
            pz0_mom   = (mcmc['best_px'], mcmc['best_py'], 0.0),
            reco_pz0  = reco_pz0,
            emd       = mcmc['best_emd'],
            unbal_emd = unbal_emd,
        ))

    # ── Save arrays ────────────────────────────────────────────────────────────
    os.makedirs(NPY_DIR, exist_ok=True)
    np.save(os.path.join(NPY_DIR, 'ref_imgs.npy'),
            np.stack([r['ref_img'] for r in results]))
    np.save(os.path.join(NPY_DIR, 'pz0_imgs.npy'),
            np.stack([r['pz0_img'] for r in results]))
    np.save(os.path.join(NPY_DIR, 'ref_moms.npy'),
            np.array([r['ref_mom'] for r in results], dtype=np.float32))
    np.save(os.path.join(NPY_DIR, 'pz0_moms.npy'),
            np.array([r['pz0_mom'] for r in results], dtype=np.float32))
    np.save(os.path.join(NPY_DIR, 'reco_ref_moms.npy'),
            np.array([r['reco_ref'] for r in results], dtype=np.float32))
    np.save(os.path.join(NPY_DIR, 'reco_pz0_moms.npy'),
            np.array([r['reco_pz0'] for r in results], dtype=np.float32))
    np.save(os.path.join(NPY_DIR, 'emds.npy'),
            np.array([r['emd'] for r in results], dtype=np.float32))
    np.save(os.path.join(NPY_DIR, 'unbal_emds.npy'),
            np.array([r['unbal_emd'] for r in results], dtype=np.float32))

    print(f"\nArrays saved to {NPY_DIR}/")

if args.save_dataset:
    os.makedirs(NPY_DIR, exist_ok=True)
    dataset_path = os.path.join(NPY_DIR, 'pz_degeneracy_dataset.npz')
    np.savez(
        dataset_path,
        ref_imgs      = np.stack([r['ref_img'] for r in results]),
        pz0_imgs      = np.stack([r['pz0_img'] for r in results]),
        ref_moms      = np.array([r['ref_mom'] for r in results], dtype=np.float32),
        pz0_moms      = np.array([r['pz0_mom'] for r in results], dtype=np.float32),
        reco_ref_moms = np.array([r['reco_ref'] for r in results], dtype=np.float32),
        reco_pz0_moms = np.array([r['reco_pz0'] for r in results], dtype=np.float32),
        emds          = np.array([r['emd'] for r in results], dtype=np.float32),
        unbal_emds    = np.array([r['unbal_emd'] for r in results], dtype=np.float32),
    )
    print(f"Dataset saved → {dataset_path}")

# ── Plot ───────────────────────────────────────────────────────────────────────
N_PLOT = min(5, len(results))
plot_results = results[:N_PLOT]

FONT_MONO  = {'family': 'monospace', 'size': 8.0}
FONT_TITLE = {'family': 'monospace', 'size': 8.5, 'weight': 'bold'}
COL_COLORS = ['#1a5276', '#922b21']
COL_LABELS = [
    '   Generated (true pz)' if args.use_generated else '   Validation (|pz| > 100)',
    '   Generated (pz = 0)',
]

fig, axes = plt.subplots(
    N_PLOT, 3,
    figsize=(15, 4.8 * N_PLOT),
    gridspec_kw={'hspace': 0.55, 'wspace': 0.03},
)
fig.patch.set_facecolor('white')
if N_PLOT == 1:
    axes = axes[np.newaxis, :]

for row, r in enumerate(plot_results):
    for col, (img, true_mom, reco_mom, color) in enumerate([
        (r['ref_img'], r['ref_mom'], r['reco_ref'], COL_COLORS[0]),
        (r['pz0_img'], r['pz0_mom'], r['reco_pz0'], COL_COLORS[1]),
    ]):
        ax   = axes[row, col]
        vmax = max(r['ref_img'].max(), r['pz0_img'].max())

        im = ax.imshow(img, cmap='gray', origin='upper', vmin=0, vmax=vmax)
        if col == 0:
            im_gray_0 = im
        elif col == 1:
            im_gray = im
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

        # true_mom = (px, py, pz);  reco_mom = (px, py, |p|) — raw model output
        # Derive reco pz from reco |p|; clamped to 0 when |p|_reco < pT_reco.
        # Showing Δ|p| alongside Δpz exposes cases where clamping hides a bad reco.
        px_r, py_r, pmag_r = reco_mom
        pz_r   = float(np.sqrt(max(0.0, pmag_r ** 2 - px_r ** 2 - py_r ** 2)))
        px_t, py_t, pz_t = true_mom
        pmag_t = float(np.sqrt(px_t ** 2 + py_t ** 2 + pz_t ** 2))

        diff_px   = px_r   - px_t
        diff_py   = py_r   - py_t
        diff_pz   = pz_r   - abs(pz_t)   # pz_r >= 0; compare to |pz_true|
        diff_pmag = pmag_r - pmag_t

        label_lines = (
            f"true = ({px_t:+.0f}, {py_t:+.0f}, {pz_t:+.0f}, {pmag_t:+.0f}) \n"
            f"reco = ({px_r:+.0f}, {py_r:+.0f}, {pz_r:+.0f}, {pmag_r:+.0f}) \n"
            f"diff = ({diff_px:+.0f}, {diff_py:+.0f}, {diff_pz:+.0f}, {diff_pmag:+.0f}) "
        )

        col_header = f"{COL_LABELS[col]}\n" if row == 0 else ""
        ax.set_title(
            col_header + label_lines,
            fontdict={**FONT_TITLE, 'color': color},
            loc='left', pad=6,
        )

        if col == 1:
            ax.text(0.98, 0.98, f"EMD = {r['emd']:.4f}",
                    transform=ax.transAxes, va='top', ha='right',
                    fontdict={'family': 'monospace', 'size': 8, 'color': 'white'},
                    bbox=dict(boxstyle='round,pad=0.3', fc='#444', ec='none', alpha=0.85))
            ax.text(0.98, 0.02, f"uEMD = {r['unbal_emd']:.4f}",
                    transform=ax.transAxes, va='bottom', ha='right',
                    fontdict={'family': 'monospace', 'size': 8, 'color': 'white'},
                    bbox=dict(boxstyle='round,pad=0.3', fc='#444', ec='none', alpha=0.85))

        # axes[row, 0].set_ylabel(f"Event {row + 1}", fontsize=10, color='gray', labelpad=6)

    plt.colorbar(im_gray_0, ax=axes[row, 0], fraction=0.046, pad=0.04)
    plt.colorbar(im_gray, ax=axes[row, 1], fraction=0.046, pad=0.04)

    # ── Difference column ──────────────────────────────────────────────────────
    ax_diff = axes[row, 2]
    diff    = r['ref_img'].astype(np.float32) - r['pz0_img'].astype(np.float32)
    vd      = max(np.abs(diff).max(), 1e-6)
    im      = ax_diff.imshow(diff, cmap='RdBu_r', origin='upper', vmin=-vd, vmax=vd)
    ax_diff.set_xticks([])
    ax_diff.set_yticks([])
    for spine in ax_diff.spines.values():
        spine.set_edgecolor('#555555')
        spine.set_linewidth(2.5)
    if row == 0:
        ax_diff.set_title(
            '   Difference\n(validation − generated)',
            fontdict={**FONT_TITLE, 'color': '#555555'},
            loc='left', pad=6,
        )
    plt.colorbar(im, ax=ax_diff, fraction=0.046, pad=0.04)

_tag = '_generated' if args.use_generated else ''
out_path = os.path.join(OUT_DIR, f'plot_pz_degeneracy{_tag}.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved → {out_path}")
print("Done.")
