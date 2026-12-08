"""
run_pz_inference.py

Loads a few events from each of the three datasets produced by gen_pz_datasets.py,
runs SGD inference on each, then saves per event:

  plot_pz_infer_<DS>_ev<N>.png   — target | initial | final images with EMD labels
  plot_pz_surface_<DS>_ev<N>.png — three 3D EMD loss surfaces: (px,py) | (px,pz) | (py,pz)
                                    with SGD start/end and truth marked
  surf_<DS>_ev<N>.npz            — raw surface arrays + axis values + metadata
"""

import sys
sys.path.insert(0, '/n/home11/zimani/inference_loop')
sys.path.insert(0, '/n/home11/zimani/reco_model')
sys.path.insert(0, '/n/home11/zimani/latent-diffusion')

import warnings
warnings.filterwarnings('ignore')

import argparse, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d  # noqa: F401 — registers 3d projection
from scipy.interpolate import RegularGridInterpolator
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from helper_inference import DifferentiableLDMGenerator, emd_loss_with_gradients
from run_inference import _run_sgd_core, random_momentum_init

# ── Args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--plots-only', action='store_true',
                    help='Skip inference and surface computation; reload saved .npz and remake plots.')
args = parser.parse_args()

# ── Config ─────────────────────────────────────────────────────────────────────
LDM_CONFIG = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT   = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
DATA_DIR   = "/n/home11/zimani/inference_loop/paper_plots/try_pz"
OUT_DIR    = "/n/home11/zimani/inference_loop/paper_plots/try_pz/results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Events to run (0-indexed into each dataset)
EVENT_INDICES   = [0, 1, 2]

# SGD hyperparameters
N_ITER          = 30
LR              = 0.08
LR_MIN          = 0.002
GRAD_CLIP       = 1.0
OPT             = 'adam'
AVG_GRAD_BS     = 8        # batch size for gradient averaging
DDIM_GRAD       = 10       # DDIM steps during inference (gradient path)
DDIM_STD        = 30       # DDIM steps for standard generation (no-grad)

# Loss surface
N_GRID          = 12       # grid resolution per axis
N_AVG_SURF      = 1        # LDM samples averaged per grid point
GRID_RANGE      = 200.0    # MeV/c half-width around each key point
DDIM_SURF       = 15       # DDIM steps for loss surface passes

# Dataset energy bounds to clamp the grid within
PXY_LO, PXY_HI = -400.0, 400.0
PZ_LO,  PZ_HI  = -350.0, 350.0

os.makedirs(OUT_DIR, exist_ok=True)


# ── Load LDM once ──────────────────────────────────────────────────────────────
print(f"Loading LDM on {DEVICE}...")
config = OmegaConf.load(LDM_CONFIG)
pl_sd  = torch.load(LDM_CKPT, map_location="cpu")
ldm    = instantiate_from_config(config.model)
ldm.load_state_dict(pl_sd["state_dict"], strict=False)
ldm.to(DEVICE).eval()
if hasattr(ldm, 'cond_stage_model') and hasattr(ldm.cond_stage_model, 'device'):
    ldm.cond_stage_model.device = DEVICE
print("LDM ready.\n")

gen_infer = DifferentiableLDMGenerator(ldm, device=DEVICE,
                                        ddim_steps_standard=DDIM_STD,
                                        ddim_steps_gradient=DDIM_GRAD)
gen_surf  = DifferentiableLDMGenerator(ldm, device=DEVICE,
                                        ddim_steps_standard=DDIM_SURF,
                                        ddim_steps_gradient=DDIM_GRAD)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _make_axis(center, endpoint, grid_range, lo, hi, n):
    """
    Build a linspace that spans at least [center ± grid_range] AND includes
    the endpoint, then clamps both ends to [lo, hi].
    """
    lo_val = max(min(center, endpoint) - grid_range, lo)
    hi_val = min(max(center, endpoint) + grid_range, hi)
    return np.linspace(lo_val, hi_val, n)


def compute_surface_2d(target_t, gen, ax0_vals, ax1_vals, fixed_val,
                       ax0_name, ax1_name, fixed_name):
    """
    Sweep a 2D grid fixing the third momentum component.
    Returns loss_grid[n_ax0, n_ax1].
    """
    n0, n1 = len(ax0_vals), len(ax1_vals)
    grid   = np.zeros((n0, n1), dtype=np.float32)
    total  = n0 * n1
    t0     = time.time()
    for i, v0 in enumerate(ax0_vals):
        for j, v1 in enumerate(ax1_vals):
            kwargs = {ax0_name: float(v0), ax1_name: float(v1), fixed_name: float(fixed_val)}
            px, py, pz = kwargs['px'], kwargs['py'], kwargs['pz']
            samples = []
            for _ in range(N_AVG_SURF):
                with torch.no_grad():
                    img  = gen(px, py, pz)
                    loss = emd_loss_with_gradients(img, target_t).item()
                samples.append(loss)
            grid[i, j] = float(np.mean(samples))
        done = (i + 1) * n1
        eta  = (time.time() - t0) / max(done, 1) * (total - done)
        print(f"  {ax0_name}/{ax1_name}: {done}/{total}  ETA {eta/60:.1f} min   ", end='\r')
    print()
    return grid


def plot_surface_3d(ax, grid, ax0_vals, ax1_vals,
                    truth_v0, truth_v1, traj_v0, traj_v1,
                    xlabel, ylabel, title):
    """
    3D surface plot of EMD (z-axis) over a 2D momentum plane.
    Draws the full SGD trajectory on the surface and marks
    start (cyan■), end (lime◆), and truth (red★).
    """
    X, Y = np.meshgrid(ax0_vals, ax1_vals, indexing='ij')
    Z    = grid

    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.75, edgecolor='none',
                    rcount=N_GRID, ccount=N_GRID)

    interp = RegularGridInterpolator(
        (ax0_vals, ax1_vals), grid,
        method='linear', bounds_error=False, fill_value=None,
    )
    z_lift = float(Z.max() - Z.min()) * 0.03

    def _z(v0, v1):
        return float(interp([[v0, v1]])[0]) + z_lift

    # Full trajectory path
    traj_pts = np.column_stack([traj_v0, traj_v1])
    traj_z   = interp(traj_pts) + z_lift
    ax.plot(traj_v0, traj_v1, traj_z,
            color='white', lw=1.5, alpha=0.9, zorder=5)

    # Start, end, truth markers
    ax.scatter(traj_v0[0],  traj_v1[0],  _z(traj_v0[0],  traj_v1[0]),
               s=80,  color='cyan',  marker='s', edgecolors='black', lw=0.8,
               zorder=8, label='Start')
    ax.scatter(traj_v0[-1], traj_v1[-1], _z(traj_v0[-1], traj_v1[-1]),
               s=80,  color='lime',  marker='D', edgecolors='black', lw=0.8,
               zorder=8, label='End')
    ax.scatter(truth_v0,    truth_v1,    _z(truth_v0,    truth_v1),
               s=150, color='red',   marker='*', edgecolors='white', lw=0.8,
               zorder=9, label='Truth')

    ax.set_xlabel(xlabel, fontsize=9, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9, labelpad=4)
    ax.set_zlabel('EMD', fontsize=9, labelpad=4)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
    ax.legend(fontsize=7, loc='upper right')
    ax.tick_params(axis='both', labelsize=7)


# ── Shared plot function ───────────────────────────────────────────────────────

def make_plots(ds, ev_idx, d):
    """Render and save both figures from a loaded .npz dict-like object."""
    tpx, tpy, tpz = d['truth_mom']
    fpx, fpy, fpz = d['final_mom']
    init_mom      = d['init_mom']

    # Keys added in the current version; graceful fallback for older .npz files
    mom_arr     = d['mom_arr']     if 'mom_arr'     in d else np.array([d['init_mom'], d['final_mom']])
    dist_path   = d['dist_path']   if 'dist_path'   in d else np.array([0.0, 0.0])
    target_np   = d['target_img']  if 'target_img'  in d else np.zeros((64, 64), np.float32)
    init_img_np = d['init_img']    if 'init_img'    in d else np.zeros((64, 64), np.float32)
    final_img_np= d['final_img']   if 'final_img'   in d else np.zeros((64, 64), np.float32)
    init_emd    = float(d['init_emd'])  if 'init_emd'  in d else 0.0
    final_emd   = float(dist_path[-1])
    px_vals, py_vals, pz_vals = d['px_vals'], d['py_vals'], d['pz_vals']
    surf_pxpy, surf_pxpz, surf_pypz = d['pxpy'], d['pxpz'], d['pypz']

    # Figure 1: target | initial | final
    vmax = max(target_np.max(), init_img_np.max(), final_img_np.max())
    fig1, axes1 = plt.subplots(1, 3, figsize=(11, 4))
    fig1.patch.set_facecolor('white')
    panel_data = [
        (target_np,    f"Target (Truth)\npx={tpx:.0f}  py={tpy:.0f}  pz={tpz:.0f}", 'black'),
        (init_img_np,  f"Initial\nEMD={init_emd:.4f}\npx={init_mom[0]:.0f}  py={init_mom[1]:.0f}  pz={init_mom[2]:.0f}", 'tab:gray'),
        (final_img_np, f"Final\nEMD={final_emd:.4f}\npx={fpx:.0f}  py={fpy:.0f}  pz={fpz:.0f}", 'tab:green'),
    ]
    for ax, (img, title, color) in zip(axes1, panel_data):
        ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, origin='upper')
        ax.set_title(title, fontsize=9, color='black', fontfamily='monospace',
                     fontweight='bold', pad=5)
        ax.axis('off')
        for sp in ax.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(2); sp.set_visible(True)
    fig1.suptitle(f"Dataset {ds} | Event {ev_idx} | {N_ITER} SGD iters ({OPT})",
                  fontsize=11, fontweight='bold', color='black')
    fig1.tight_layout()
    out1 = os.path.join(OUT_DIR, f"plot_pz_infer_{ds}_ev{ev_idx}.png")
    fig1.savefig(out1, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"  Saved → {out1}")

    # Figure 2: three 3D loss surfaces
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': '3d'})
    fig2.patch.set_facecolor('white')
    plot_surface_3d(axes2[0], surf_pxpy, px_vals, py_vals,
                    truth_v0=tpx, truth_v1=tpy,
                    traj_v0=mom_arr[:, 0], traj_v1=mom_arr[:, 1],
                    xlabel='px (MeV/c)', ylabel='py (MeV/c)',
                    title=f'(px, py)  fixed pz={tpz:.0f}')
    plot_surface_3d(axes2[1], surf_pxpz, px_vals, pz_vals,
                    truth_v0=tpx, truth_v1=tpz,
                    traj_v0=mom_arr[:, 0], traj_v1=mom_arr[:, 2],
                    xlabel='px (MeV/c)', ylabel='pz (MeV/c)',
                    title=f'(px, pz)  fixed py={tpy:.0f}')
    plot_surface_3d(axes2[2], surf_pypz, py_vals, pz_vals,
                    truth_v0=tpy, truth_v1=tpz,
                    traj_v0=mom_arr[:, 1], traj_v1=mom_arr[:, 2],
                    xlabel='py (MeV/c)', ylabel='pz (MeV/c)',
                    title=f'(py, pz)  fixed px={tpx:.0f}')
    fig2.suptitle(
        f"EMD Loss Surfaces | Dataset {ds} | Event {ev_idx} | "
        f"truth=({tpx:.0f}, {tpy:.0f}, {tpz:.0f})  final=({fpx:.0f}, {fpy:.0f}, {fpz:.0f})",
        fontsize=11, fontweight='bold', color='black')
    fig2.tight_layout()
    out2 = os.path.join(OUT_DIR, f"plot_pz_surface_{ds}_ev{ev_idx}.png")
    fig2.savefig(out2, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"  Saved → {out2}")


# ── Main loop ─────────────────────────────────────────────────────────────────
DATASETS = ['A', 'B', 'C']

if args.plots_only:
    found = 0
    for ds in DATASETS:
        for ev_idx in EVENT_INDICES:
            npz_path = os.path.join(OUT_DIR, f"surf_{ds}_ev{ev_idx}.npz")
            if not os.path.exists(npz_path):
                print(f"[Skip] {npz_path} not found")
                continue
            print(f"\nRemaking plots for dataset {ds}, event {ev_idx}...")
            make_plots(ds, ev_idx, np.load(npz_path))
            found += 1
    print(f"\nDone. Remade plots for {found} event(s).")
    raise SystemExit(0)

for ds in DATASETS:
    images_path  = os.path.join(DATA_DIR, f"dataset_{ds}_images.npy")
    momenta_path = os.path.join(DATA_DIR, f"dataset_{ds}_momenta.npy")

    if not os.path.exists(images_path):
        print(f"[Skip] Dataset {ds} not found at {images_path}")
        continue

    images  = np.load(images_path)   # [N, 64, 64]
    momenta = np.load(momenta_path)  # [N, 3]
    print(f"\n{'='*70}")
    print(f"Dataset {ds}: {images.shape[0]} events  |  running events {EVENT_INDICES}")

    for ev_idx in EVENT_INDICES:
        if ev_idx >= len(images):
            print(f"  [Skip] event {ev_idx} out of range")
            continue

        target_np = images[ev_idx].astype(np.float32)
        truth_mom = tuple(float(v) for v in momenta[ev_idx])
        tpx, tpy, tpz = truth_mom

        print(f"\n  Event {ev_idx}  truth=({tpx:.1f}, {tpy:.1f}, {tpz:.1f})")
        target_t = torch.tensor(target_np, dtype=torch.float32, device=DEVICE)

        # ── Random initial momentum ────────────────────────────────────────────
        init_mom, init_mag = random_momentum_init(p_min=100, p_max=500, seed=ev_idx)
        print(f"  Init:  ({init_mom[0]:.1f}, {init_mom[1]:.1f}, {init_mom[2]:.1f})  |p|={init_mag:.1f}")

        with torch.no_grad():
            init_img_t = gen_infer(*init_mom)
        init_img_np = _to_np(init_img_t)
        init_emd    = float(emd_loss_with_gradients(
            torch.tensor(init_img_np, device=DEVICE).requires_grad_(True), target_t))

        # ── Run SGD ───────────────────────────────────────────────────────────
        print(f"  Running SGD ({N_ITER} iters, {OPT}, avg_grad_bs={AVG_GRAD_BS})...")
        img_path, dist_path, mom_path, _, lr_path = _run_sgd_core(
            generator=gen_infer,
            target_img=target_t,
            initial_momenta=[init_mom],
            n_iterations=N_ITER,
            learning_rate=LR,
            lr_min=LR_MIN,
            gradient_clip=GRAD_CLIP,
            optimizer_type=OPT,
            avg_grad=True,
            avg_grad_batch_size=AVG_GRAD_BS,
            device=DEVICE,
            verbose=True,
        )

        final_mom    = tuple(float(v) for v in mom_path[-1])
        final_emd    = float(dist_path[-1])
        final_img_np = _to_np(img_path[-1])
        fpx, fpy, fpz = final_mom
        mom_arr      = np.array(mom_path)   # [n_steps, 3]
        print(f"  Final: ({fpx:.1f}, {fpy:.1f}, {fpz:.1f})  EMD={final_emd:.4f}")


        # ── Build grid axes — span truth AND final endpoint ────────────────────
        px_vals = _make_axis(tpx, fpx, GRID_RANGE, PXY_LO, PXY_HI, N_GRID)
        py_vals = _make_axis(tpy, fpy, GRID_RANGE, PXY_LO, PXY_HI, N_GRID)
        pz_vals = _make_axis(tpz, fpz, GRID_RANGE, PZ_LO,  PZ_HI,  N_GRID)

        print(f"  px grid: [{px_vals[0]:.0f}, {px_vals[-1]:.0f}]")
        print(f"  py grid: [{py_vals[0]:.0f}, {py_vals[-1]:.0f}]")
        print(f"  pz grid: [{pz_vals[0]:.0f}, {pz_vals[-1]:.0f}]")

        # ── Compute 3 loss surfaces ────────────────────────────────────────────
        print(f"  Computing (px,py) surface  [fixed pz={tpz:.0f}]...")
        surf_pxpy = compute_surface_2d(target_t, gen_surf,
                                       px_vals, py_vals, tpz,
                                       'px', 'py', 'pz')

        print(f"  Computing (px,pz) surface  [fixed py={tpy:.0f}]...")
        surf_pxpz = compute_surface_2d(target_t, gen_surf,
                                       px_vals, pz_vals, tpy,
                                       'px', 'pz', 'py')

        print(f"  Computing (py,pz) surface  [fixed px={tpx:.0f}]...")
        surf_pypz = compute_surface_2d(target_t, gen_surf,
                                       py_vals, pz_vals, tpx,
                                       'py', 'pz', 'px')

        # ── Save surfaces to .npz ─────────────────────────────────────────────
        npz_path = os.path.join(OUT_DIR, f"surf_{ds}_ev{ev_idx}.npz")
        np.savez(npz_path,
                 px_vals=px_vals, py_vals=py_vals, pz_vals=pz_vals,
                 pxpy=surf_pxpy, pxpz=surf_pxpz, pypz=surf_pypz,
                 truth_mom=np.array(truth_mom, dtype=np.float32),
                 final_mom=np.array(final_mom, dtype=np.float32),
                 init_mom=np.array(init_mom,   dtype=np.float32),
                 mom_arr=mom_arr.astype(np.float32),
                 dist_path=np.array(dist_path, dtype=np.float32),
                 target_img=target_np,
                 init_img=init_img_np,
                 final_img=final_img_np,
                 init_emd=np.float32(init_emd),
                 fixed_pz=np.float32(tpz),
                 fixed_py=np.float32(tpy),
                 fixed_px=np.float32(tpx))
        print(f"  Saved → {npz_path}")
        make_plots(ds, ev_idx, np.load(npz_path))

print("\nDone.")
