#!/usr/bin/env python3
"""
grid_start_search.py

Grid search over initial starting momenta for the gradient-guided inference loop.
Measures how the starting location in momentum space affects the final endpoint
(EMD loss, recovered momentum, convergence) using hard events from save_hard_events.py.

Strategy
--------
For each hard event (2-track, from angle_test):
  1. Track-1 sweep:  grid (px_init, py_init) for track 1 while track 2 starts at truth.
  2. Track-2 sweep:  grid (px_init, py_init) for track 2 while track 1 starts at truth.
  3. Joint random:   N_RANDOM fully-random starts for both tracks simultaneously.

For each grid point / random start, records:
  - initial EMD (before any gradient steps)
  - final best EMD
  - final momentum (both tracks)
  - number of steps taken

Results are saved per-event as .npy dicts; summary plots are produced at the end.

Usage
-----
  cd /n/home11/zimani/inference_loop
  python starting_guess/grid_start_search.py
  python starting_guess/grid_start_search.py --n-events 5 --n-grid 7 --n-random 30
  python starting_guess/grid_start_search.py --hard-events angle_test/results/hard_events_0p10.npy
"""

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

# Path setup — run from /n/home11/zimani/inference_loop
INFERENCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, INFERENCE_ROOT)
sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append('/n/home11/zimani/latent-diffusion')

from run_inference import load_ldm, _run_sgd_core, random_momentum_init
from helper_inference import DifferentiableLDMGenerator

# ── Defaults ───────────────────────────────────────────────────────────────────
HARD_EVENTS_PATH = os.path.join(
    INFERENCE_ROOT, "angle_test", "results", "hard_events_0p10.npy"
)
LDM_CONFIG_PATH  = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
LDM_CKPT_PATH    = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PLOTS_DIR   = os.path.join(SCRIPT_DIR, "plots")

N_EVENTS_DEFAULT   = 3    # hard events to process (each is expensive)
N_GRID_DEFAULT     = 6    # grid points per axis → N_GRID² starts per track sweep
GRID_RANGE_DEFAULT = 300  # ± MeV for px and py sweep
PZ_FIXED_DEFAULT   = 0.0  # pz held constant during 2D sweep
N_RANDOM_DEFAULT   = 25   # fully-random starts for joint distribution
N_ITERATIONS       = 39   # SGD steps per run (matches production default)


# ── Helpers ────────────────────────────────────────────────────────────────────

def truth_mom_to_list(arr):
    """Convert (2,3) numpy array to list of (px,py,pz) tuples."""
    return [tuple(float(v) for v in arr[i]) for i in range(len(arr))]


def run_one(generator, target_tensor, initial_momenta, n_iterations, device):
    """
    Run _run_sgd_core for one set of starting momenta.
    Returns (initial_emd, best_emd, best_mom, steps_taken).
    """
    img_path, dist_path, mom_path, _, _ = _run_sgd_core(
        generator=generator,
        target_img=target_tensor,
        initial_momenta=initial_momenta,
        n_iterations=n_iterations,
        learning_rate=0.1,
        lr_min=0.001,
        gradient_clip=1.0,
        min_distance=0.05,
        optimizer_type='SGD',
        avg_grad=True,
        avg_grad_batch_size=32,
        device=str(device),
        verbose=False,
        loss_type='emd',
    )
    initial_emd = dist_path[0]
    best_idx    = int(np.argmin(dist_path))
    best_emd    = dist_path[best_idx]
    best_mom    = mom_path[best_idx]
    steps_taken = len(dist_path) - 1
    return float(initial_emd), float(best_emd), best_mom, steps_taken


def make_grid(n_grid, grid_range, pz_fixed):
    """Return (px_vals, py_vals) 1D arrays and pz scalar."""
    px_vals = np.linspace(-grid_range, grid_range, n_grid)
    py_vals = np.linspace(-grid_range, grid_range, n_grid)
    return px_vals, py_vals, float(pz_fixed)


# ── Per-event analysis ────────────────────────────────────────────────────────

def process_event(ev_idx, event, generator, device, n_grid, grid_range, pz_fixed, n_random, n_iterations):
    """
    Run the full starting-location experiment for one hard event.
    Returns a results dict ready for numpy saving.
    """
    target_img = event['target_img'].astype(np.float32)
    truth_mom  = event['truth_mom']               # shape (2, 3)
    target_tensor = torch.tensor(target_img, dtype=torch.float32)

    truth_list = truth_mom_to_list(truth_mom)
    px_vals, py_vals, pz = make_grid(n_grid, grid_range, pz_fixed)
    n_pts = n_grid * n_grid

    print(f"\n{'='*70}")
    print(f"Event {ev_idx}  |  angle={event['angle']:.2f}°  "
          f"original_final_emd={event['final_emd']:.4f}")
    print(f"Truth: track1=({truth_mom[0,0]:.1f},{truth_mom[0,1]:.1f},{truth_mom[0,2]:.1f})  "
          f"track2=({truth_mom[1,0]:.1f},{truth_mom[1,1]:.1f},{truth_mom[1,2]:.1f})")
    print(f"Grid: {n_grid}×{n_grid}={n_pts} points, range=±{grid_range} MeV, pz={pz:.0f}")

    # ── Track-1 sweep ─────────────────────────────────────────────────────────
    print(f"\n[Track-1 sweep] {n_pts} starts, track 2 fixed at truth...")
    t1_init_emd  = np.zeros((n_grid, n_grid))
    t1_final_emd = np.zeros((n_grid, n_grid))
    t1_init_mom  = np.zeros((n_grid, n_grid, 3))
    t1_final_mom = np.zeros((n_grid, n_grid, 2, 3))  # 2 tracks
    t1_steps     = np.zeros((n_grid, n_grid), dtype=int)

    for i, px in enumerate(px_vals):
        for j, py in enumerate(py_vals):
            init = [(float(px), float(py), pz), truth_list[1]]
            ie, fe, fm, steps = run_one(generator, target_tensor, init, n_iterations, device)
            t1_init_emd[i, j]    = ie
            t1_final_emd[i, j]   = fe
            t1_init_mom[i, j]    = [px, py, pz]
            if isinstance(fm, tuple) and isinstance(fm[0], tuple):
                t1_final_mom[i, j] = np.array(fm)
            else:
                # Fallback if shape differs
                t1_final_mom[i, j, 0] = fm[0] if hasattr(fm[0], '__len__') else [0,0,0]
                t1_final_mom[i, j, 1] = fm[1] if hasattr(fm[1], '__len__') else [0,0,0]
            t1_steps[i, j] = steps
            done = i * n_grid + j + 1
            print(f"  [{done:3d}/{n_pts}]  "
                  f"start=({px:+.0f},{py:+.0f},{pz:+.0f})  "
                  f"init={ie:.4f}  final={fe:.4f}  steps={steps}")

    # ── Track-2 sweep ─────────────────────────────────────────────────────────
    print(f"\n[Track-2 sweep] {n_pts} starts, track 1 fixed at truth...")
    t2_init_emd  = np.zeros((n_grid, n_grid))
    t2_final_emd = np.zeros((n_grid, n_grid))
    t2_init_mom  = np.zeros((n_grid, n_grid, 3))
    t2_final_mom = np.zeros((n_grid, n_grid, 2, 3))
    t2_steps     = np.zeros((n_grid, n_grid), dtype=int)

    for i, px in enumerate(px_vals):
        for j, py in enumerate(py_vals):
            init = [truth_list[0], (float(px), float(py), pz)]
            ie, fe, fm, steps = run_one(generator, target_tensor, init, n_iterations, device)
            t2_init_emd[i, j]  = ie
            t2_final_emd[i, j] = fe
            t2_init_mom[i, j]  = [px, py, pz]
            if isinstance(fm, tuple) and isinstance(fm[0], tuple):
                t2_final_mom[i, j] = np.array(fm)
            else:
                t2_final_mom[i, j, 0] = fm[0] if hasattr(fm[0], '__len__') else [0,0,0]
                t2_final_mom[i, j, 1] = fm[1] if hasattr(fm[1], '__len__') else [0,0,0]
            t2_steps[i, j] = steps
            done = i * n_grid + j + 1
            print(f"  [{done:3d}/{n_pts}]  "
                  f"start=({px:+.0f},{py:+.0f},{pz:+.0f})  "
                  f"init={ie:.4f}  final={fe:.4f}  steps={steps}")

    # ── Joint random sweep ────────────────────────────────────────────────────
    print(f"\n[Joint random] {n_random} random starts for both tracks...")
    rng = np.random.default_rng(seed=42 + ev_idx)
    rand_init_emd  = np.zeros(n_random)
    rand_final_emd = np.zeros(n_random)
    rand_init_mom  = np.zeros((n_random, 2, 3))
    rand_final_mom = np.zeros((n_random, 2, 3))
    rand_steps     = np.zeros(n_random, dtype=int)
    rand_init_dist = np.zeros(n_random)  # distance from truth in 6D momentum space

    for k in range(n_random):
        p1, _ = random_momentum_init(seed=int(rng.integers(0, 2**31)))
        p2, _ = random_momentum_init(seed=int(rng.integers(0, 2**31)))
        init = [p1, p2]
        ie, fe, fm, steps = run_one(generator, target_tensor, init, n_iterations, device)

        rand_init_emd[k]    = ie
        rand_final_emd[k]   = fe
        rand_init_mom[k, 0] = p1
        rand_init_mom[k, 1] = p2
        if isinstance(fm, tuple) and isinstance(fm[0], tuple):
            rand_final_mom[k] = np.array(fm)
        rand_steps[k]  = steps

        # 6D distance from either truth assignment (Hungarian-style min)
        d_ordered = np.linalg.norm(
            np.array(p1) - truth_mom[0]
        ) + np.linalg.norm(np.array(p2) - truth_mom[1])
        d_swapped = np.linalg.norm(
            np.array(p1) - truth_mom[1]
        ) + np.linalg.norm(np.array(p2) - truth_mom[0])
        rand_init_dist[k] = min(d_ordered, d_swapped)

        print(f"  [{k+1:3d}/{n_random}]  "
              f"p1=({p1[0]:+.0f},{p1[1]:+.0f},{p1[2]:+.0f})  "
              f"p2=({p2[0]:+.0f},{p2[1]:+.0f},{p2[2]:+.0f})  "
              f"init={ie:.4f}  final={fe:.4f}")

    result = {
        'event_idx':      ev_idx,
        'angle':          event['angle'],
        'original_final_emd': event['final_emd'],
        'truth_mom':      truth_mom,
        'px_vals':        px_vals,
        'py_vals':        py_vals,
        'pz_fixed':       pz,
        # Track-1 sweep (track 2 at truth)
        't1_init_emd':    t1_init_emd,
        't1_final_emd':   t1_final_emd,
        't1_init_mom':    t1_init_mom,
        't1_final_mom':   t1_final_mom,
        't1_steps':       t1_steps,
        # Track-2 sweep (track 1 at truth)
        't2_init_emd':    t2_init_emd,
        't2_final_emd':   t2_final_emd,
        't2_init_mom':    t2_init_mom,
        't2_final_mom':   t2_final_mom,
        't2_steps':       t2_steps,
        # Joint random
        'rand_init_emd':  rand_init_emd,
        'rand_final_emd': rand_final_emd,
        'rand_init_mom':  rand_init_mom,
        'rand_final_mom': rand_final_mom,
        'rand_steps':     rand_steps,
        'rand_init_dist': rand_init_dist,
    }
    return result


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_event(result, out_dir):
    ev_idx  = result['event_idx']
    px_vals = result['px_vals']
    py_vals = result['py_vals']
    truth   = result['truth_mom']
    emd_orig = result['original_final_emd']

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        f"Starting location vs inference endpoint — Event {ev_idx}\n"
        f"angle={result['angle']:.1f}°  original_final_emd={emd_orig:.4f}",
        fontsize=13,
    )

    vmax_grid = max(result['t1_final_emd'].max(), result['t2_final_emd'].max())
    cmap = 'RdYlGn_r'

    def _heatmap(ax, emd_grid, title, truth_px, truth_py):
        im = ax.imshow(
            emd_grid.T,
            origin='lower',
            extent=[px_vals[0], px_vals[-1], py_vals[0], py_vals[-1]],
            aspect='auto',
            cmap=cmap,
            vmin=0,
            vmax=vmax_grid,
        )
        plt.colorbar(im, ax=ax, label='final EMD')
        ax.scatter([truth_px], [truth_py], color='blue', marker='*', s=250,
                   zorder=5, label='truth')
        ax.set_xlabel('px_init (MeV)')
        ax.set_ylabel('py_init (MeV)')
        ax.set_title(title)
        ax.legend(fontsize=8)

    _heatmap(axes[0, 0], result['t1_final_emd'],
             f'Track-1 sweep: final EMD\n(track 2 starts at truth)',
             truth[0, 0], truth[0, 1])

    _heatmap(axes[0, 1], result['t2_final_emd'],
             f'Track-2 sweep: final EMD\n(track 1 starts at truth)',
             truth[1, 0], truth[1, 1])

    # Steps taken (track-1 sweep)
    ax = axes[0, 2]
    im2 = ax.imshow(
        result['t1_steps'].T,
        origin='lower',
        extent=[px_vals[0], px_vals[-1], py_vals[0], py_vals[-1]],
        aspect='auto',
        cmap='viridis',
    )
    plt.colorbar(im2, ax=ax, label='steps taken')
    ax.scatter([truth[0, 0]], [truth[0, 1]], color='red', marker='*', s=200, zorder=5)
    ax.set_xlabel('px_init (MeV)')
    ax.set_ylabel('py_init (MeV)')
    ax.set_title('Track-1 sweep: steps to convergence')

    # Random starts: initial distance from truth vs final EMD
    ax = axes[1, 0]
    sc = ax.scatter(
        result['rand_init_dist'], result['rand_final_emd'],
        c=result['rand_init_emd'], cmap='plasma', s=50, alpha=0.8,
    )
    plt.colorbar(sc, ax=ax, label='initial EMD')
    ax.axhline(0.1, color='red', linestyle='--', linewidth=1, label='threshold=0.1')
    ax.axhline(emd_orig, color='gray', linestyle=':', linewidth=1, label='original run')
    ax.set_xlabel('initial |p_init − p_truth| sum (MeV)')
    ax.set_ylabel('final best EMD')
    ax.set_title(f'Random starts: init distance vs final EMD\n(N={len(result["rand_final_emd"])})')
    ax.legend(fontsize=8)

    # Random starts: initial EMD vs final EMD
    ax = axes[1, 1]
    ax.scatter(result['rand_init_emd'], result['rand_final_emd'],
               c=result['rand_steps'], cmap='viridis', s=50, alpha=0.8)
    sm = plt.cm.ScalarMappable(cmap='viridis',
                                norm=plt.Normalize(result['rand_steps'].min(),
                                                   result['rand_steps'].max()))
    plt.colorbar(sm, ax=ax, label='steps taken')
    ax.axhline(0.1, color='red', linestyle='--', linewidth=1, label='threshold=0.1')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5, label='no improvement')
    ax.set_xlabel('initial EMD')
    ax.set_ylabel('final best EMD')
    ax.set_title('Random starts: initial EMD vs final EMD')
    ax.legend(fontsize=8)

    # Histogram of final EMDs
    ax = axes[1, 2]
    all_grid_emds = np.concatenate([
        result['t1_final_emd'].ravel(),
        result['t2_final_emd'].ravel(),
    ])
    ax.hist(result['rand_final_emd'], bins=15, alpha=0.6, label='random starts',
            color='steelblue', density=True)
    ax.hist(all_grid_emds, bins=15, alpha=0.6, label='grid starts (both tracks)',
            color='darkorange', density=True)
    ax.axvline(emd_orig, color='gray', linestyle=':', linewidth=1.5, label='original run')
    ax.axvline(0.1, color='red', linestyle='--', linewidth=1, label='threshold=0.1')
    ax.set_xlabel('final best EMD')
    ax.set_ylabel('density')
    ax.set_title('Distribution of final EMD by start type')
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(out_dir, f'plot_start_grid_event{ev_idx}.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")
    return out


def plot_summary(all_results, out_dir):
    """Summary figure across all events."""
    if not all_results:
        return

    n_events = len(all_results)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f'Starting location grid search — summary over {n_events} hard events',
        fontsize=13,
    )

    colors = plt.cm.tab10(np.linspace(0, 1, n_events))

    ax = axes[0]
    for r, c in zip(all_results, colors):
        ax.scatter(r['rand_init_dist'], r['rand_final_emd'],
                   color=c, s=30, alpha=0.7,
                   label=f"ev{r['event_idx']} (orig={r['original_final_emd']:.3f})")
    ax.axhline(0.1, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('initial |p_init − p_truth| sum (MeV)')
    ax.set_ylabel('final best EMD')
    ax.set_title('Random starts: distance to truth vs outcome')
    ax.legend(fontsize=7)

    ax = axes[1]
    for r, c in zip(all_results, colors):
        ax.scatter(r['rand_init_emd'], r['rand_final_emd'],
                   color=c, s=30, alpha=0.7,
                   label=f"ev{r['event_idx']}")
    ax.plot([0, 1.2], [0, 1.2], 'k--', linewidth=0.8, alpha=0.5)
    ax.axhline(0.1, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('initial EMD')
    ax.set_ylabel('final best EMD')
    ax.set_title('Random starts: init vs final EMD')
    ax.legend(fontsize=7)

    ax = axes[2]
    for r, c in zip(all_results, colors):
        t1_flat = r['t1_final_emd'].ravel()
        t2_flat = r['t2_final_emd'].ravel()
        rand    = r['rand_final_emd']
        positions = [1 + 3 * all_results.index(r),
                     2 + 3 * all_results.index(r),
                     3 + 3 * all_results.index(r) - 0.5]

    labels, data = [], []
    for r in all_results:
        ev = r['event_idx']
        labels += [f"ev{ev}\nT1-grid", f"ev{ev}\nT2-grid", f"ev{ev}\nrandom"]
        data   += [r['t1_final_emd'].ravel(), r['t2_final_emd'].ravel(), r['rand_final_emd']]

    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(colors[i // 3])
        patch.set_alpha(0.6)
    ax.axhline(0.1, color='red', linestyle='--', linewidth=1, label='threshold=0.1')
    ax.set_ylabel('final best EMD')
    ax.set_title('Final EMD distribution by start strategy')
    ax.tick_params(axis='x', labelsize=7)
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(out_dir, 'plot_start_grid_summary.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Grid search over starting momenta for the inference loop'
    )
    parser.add_argument('--hard-events', type=str, default=HARD_EVENTS_PATH,
                        help='Path to hard events .npy file')
    parser.add_argument('--n-events', type=int, default=N_EVENTS_DEFAULT,
                        help='Number of hard events to process (default: %(default)s)')
    parser.add_argument('--n-grid', type=int, default=N_GRID_DEFAULT,
                        help='Grid points per axis → N²  grid starts per track (default: %(default)s)')
    parser.add_argument('--grid-range', type=float, default=GRID_RANGE_DEFAULT,
                        help='±MeV range for px/py sweep (default: %(default)s)')
    parser.add_argument('--pz-fixed', type=float, default=PZ_FIXED_DEFAULT,
                        help='Fixed pz value for 2D grid sweeps (default: %(default)s)')
    parser.add_argument('--n-random', type=int, default=N_RANDOM_DEFAULT,
                        help='Number of random joint starts per event (default: %(default)s)')
    parser.add_argument('--n-iterations', type=int, default=N_ITERATIONS,
                        help='SGD steps per run (default: %(default)s)')
    parser.add_argument('--event-offset', type=int, default=0,
                        help='Skip the first N hard events (default: 0)')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ── Load hard events ───────────────────────────────────────────────────────
    print(f"Loading hard events from: {args.hard_events}")
    hard_events = np.load(args.hard_events, allow_pickle=True)
    print(f"  {len(hard_events)} hard events available")

    n_to_run = min(args.n_events, len(hard_events) - args.event_offset)
    events_to_run = hard_events[args.event_offset : args.event_offset + n_to_run]
    print(f"  Running on events [{args.event_offset}, {args.event_offset + n_to_run})")

    # ── Load LDM once ─────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    ldm = load_ldm(device, config_path=LDM_CONFIG_PATH, checkpoint_path=LDM_CKPT_PATH)
    generator = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=50,
        ddim_steps_gradient=10,
    )

    # ── Run experiments ────────────────────────────────────────────────────────
    all_results = []
    t_total_start = time.time()

    for ev_i, event in enumerate(events_to_run):
        ev_idx = args.event_offset + ev_i
        t_ev_start = time.time()

        result = process_event(
            ev_idx=ev_idx,
            event=event,
            generator=generator,
            device=device,
            n_grid=args.n_grid,
            grid_range=args.grid_range,
            pz_fixed=args.pz_fixed,
            n_random=args.n_random,
            n_iterations=args.n_iterations,
        )

        # Save per-event results
        out_path = os.path.join(RESULTS_DIR, f'results_event{ev_idx}.npy')
        np.save(out_path, result)
        print(f"\nSaved results: {out_path}")

        # Make per-event plot
        plot_event(result, PLOTS_DIR)

        t_ev = time.time() - t_ev_start
        print(f"Event {ev_idx} done in {t_ev/60:.1f} min")

        all_results.append(result)

    # ── Summary plot ───────────────────────────────────────────────────────────
    plot_summary(all_results, PLOTS_DIR)

    t_total = time.time() - t_total_start
    print(f"\nAll done in {t_total/60:.1f} min")
    print(f"Results: {RESULTS_DIR}/")
    print(f"Plots:   {PLOTS_DIR}/")

    # ── Print text summary ─────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for r in all_results:
        n_pts = args.n_grid ** 2
        t1_good = (r['t1_final_emd'] < 0.1).sum()
        t2_good = (r['t2_final_emd'] < 0.1).sum()
        rand_good = (r['rand_final_emd'] < 0.1).sum()
        print(
            f"  Event {r['event_idx']}  angle={r['angle']:.1f}°  "
            f"original_emd={r['original_final_emd']:.4f}\n"
            f"    Track-1 grid: {t1_good}/{n_pts} converged (<0.1)  "
            f"mean={r['t1_final_emd'].mean():.4f}  min={r['t1_final_emd'].min():.4f}\n"
            f"    Track-2 grid: {t2_good}/{n_pts} converged (<0.1)  "
            f"mean={r['t2_final_emd'].mean():.4f}  min={r['t2_final_emd'].min():.4f}\n"
            f"    Random starts: {rand_good}/{args.n_random} converged (<0.1)  "
            f"mean={r['rand_final_emd'].mean():.4f}  min={r['rand_final_emd'].min():.4f}"
        )


if __name__ == '__main__':
    main()
