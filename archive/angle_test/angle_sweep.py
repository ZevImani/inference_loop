#!/usr/bin/env python3
"""
angle_sweep.py

Loops over every angle pair in angle_separated_pairs_with_emd.npy, runs
2-track gradient-guided inference via run_inference._run_sgd_core, saves
per-angle numpy outputs, then plots final EMD vs opening angle.

LDM and generator are loaded once and reused across all angles.

Usage:
    cd /n/home11/zimani/inference_loop
    python angle_test/angle_sweep.py              # run full sweep
    python angle_test/angle_sweep.py --plot-only  # plot existing results only
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from tqdm import tqdm

import numpy as np
import sys
import os
import time
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Path setup ─────────────────────────────────────────────────────────────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, INFERENCE_DIR)
sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append('/n/home11/zimani/latent-diffusion')

from run_inference import load_ldm, run_inference, random_momentum_init
from helper_inference import DifferentiableLDMGenerator

# PAIRS_PATH = "/n/home11/zimani/proton64_analysis/double_momentum/angle_separated_pairs_with_emd.npy"
PAIRS_PATH = "/n/home11/zimani/inference_loop/angle_test/angle_pairs_val.npy"
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "results")
ANGLES_DIR  = os.path.join(OUTPUT_DIR, "angles")

# ── Inference hyperparameters ──────────────────────────────────────────────────
N_ITERATIONS   = 39
LEARNING_RATE  = 0.1
LR_MIN         = 0.001
GRADIENT_CLIP  = 1.0
MIN_DISTANCE   = 0.05
OPTIMIZER_TYPE = 'SGD'
AVG_GRAD       = True
AVG_GRAD_BATCH = 32
DDIM_STANDARD  = 50
DDIM_GRADIENT  = 10


def run_angle(pair, generator, device, run_name):
    """Run 2-track inference on a single pair dict. Returns (final_emd, img_path, dist_path, mom_path, lr_path)."""
    target_img = np.array(pair['sum_image'], dtype=np.float32)
    init_momenta = [random_momentum_init()[0], random_momentum_init()[0]]
    true_momentum = [pair['event1']['momentum'], pair['event2']['momentum']]

    results = run_inference(
        target_img=target_img,
        true_momentum=true_momentum,
        n_tracks=2,
        initial_momenta=init_momenta,
        n_iterations=N_ITERATIONS,
        learning_rate=LEARNING_RATE,
        lr_min=LR_MIN,
        gradient_clip=GRADIENT_CLIP,
        min_distance=MIN_DISTANCE,
        optimizer_type=OPTIMIZER_TYPE,
        avg_grad=AVG_GRAD,
        avg_grad_batch_size=AVG_GRAD_BATCH,
        output_dir=OUTPUT_DIR,
        run_name=run_name,
        device=str(device),
        verbose=True,
        save_plots=False,
        generator=generator,
    )

    img_path  = results['img_path']
    dist_path = results['dist_path']
    mom_path  = results['mom_path']
    lr_path   = results['lr_path']
    return dist_path[-1], img_path, dist_path, mom_path, lr_path


def save_angle_results(data_dir, pair, img_path, dist_path, mom_path, lr_path, final_emd):
    os.makedirs(data_dir, exist_ok=True)
    np.save(os.path.join(data_dir, "dist_path.npy"),   np.array(dist_path))
    np.save(os.path.join(data_dir, "mom_path.npy"),    np.array(mom_path))
    np.save(os.path.join(data_dir, "lr_path.npy"),     np.array(lr_path))
    np.save(os.path.join(data_dir, "target_img.npy"),  np.array(pair['sum_image'], dtype=np.float32))
    np.save(os.path.join(data_dir, "initial_img.npy"), img_path[0].numpy())
    np.save(os.path.join(data_dir, "final_img.npy"),   img_path[-1].numpy())
    np.save(os.path.join(data_dir, "truth_mom.npy"),   np.array([
        pair['event1']['momentum'], pair['event2']['momentum']
    ], dtype=np.float32))
    np.save(os.path.join(data_dir, "meta.npy"), np.array({
        'angle':        pair['separation'],
        'baseline_emd': pair.get('emd', float('nan')),
        'final_emd':    final_emd,
    }, dtype=object))


def plot_initial_final_grid(n=4, out_path=None):
    """2-row grid (target / final) for the n smallest angles.
    Each image is annotated with its EMD and the inferred momenta for both tracks."""
    if out_path is None:
        out_path = os.path.join(OUTPUT_DIR, "initial_final_grid.png")

    # Collect completed dirs that have image files saved
    entries = []
    if os.path.isdir(ANGLES_DIR):
        for entry in sorted(os.listdir(ANGLES_DIR)):
            needed = ["meta.npy", "final_img.npy",
                      "target_img.npy", "mom_path.npy", "truth_mom.npy", "dist_path.npy"]
            if not all(os.path.exists(os.path.join(ANGLES_DIR, entry, f)) for f in needed):
                continue
            meta = np.load(os.path.join(ANGLES_DIR, entry, "meta.npy"), allow_pickle=True).item()
            entries.append((float(meta['angle']), float(meta['final_emd']), entry))

    entries.sort(key=lambda x: x[0])
    entries = entries[:n]

    if not entries:
        print("No results with saved images found — run the sweep first.")
        return

    def fmt_mom(mom_pair):
        lines = []
        for i, m in enumerate(mom_pair):
            lines.append(f"p{i+1}=({m[0]:.0f}, {m[1]:.0f}, {m[2]:.0f})")
        return "\n".join(lines)

    fig, axes = plt.subplots(2, len(entries), figsize=(4.5 * len(entries), 8))
    if len(entries) == 1:
        axes = [[ax] for ax in axes]

    row_labels = ['Target', 'Final']
    for col, (angle, final_emd, entry) in enumerate(entries):
        data_dir  = os.path.join(ANGLES_DIR, entry)
        target    = np.load(os.path.join(data_dir, "target_img.npy"))
        final_img = np.load(os.path.join(data_dir, "final_img.npy"))
        mom_path  = np.load(os.path.join(data_dir, "mom_path.npy"))   # shape (steps+1, 2, 3)
        truth_mom = np.load(os.path.join(data_dir, "truth_mom.npy"))  # shape (2, 3)
        dist_path = np.load(os.path.join(data_dir, "dist_path.npy"))

        rows = [
            (target,    f"EMD={dist_path[0]:.3f}", fmt_mom(truth_mom)),
            (final_img, f"EMD={final_emd:.3f}",    fmt_mom(mom_path[-1])),
        ]

        for row, (img, emd_str, mom_str) in enumerate(rows):
            ax = axes[row][col]
            ax.imshow(img, origin='lower', cmap='gray')
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{angle:.1f}°", fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=12)
            ax.text(0.03, 0.03, mom_str, transform=ax.transAxes,
                    fontsize=7, color='white', va='bottom', ha='left',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
            ax.text(0.97, 0.97, emd_str, transform=ax.transAxes,
                    fontsize=8, color='white', va='top', ha='right',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))

    plt.suptitle(f'Target / Final — {n} Smallest Angles', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {out_path}")


def plot_results(angles, final_emds, baseline_emds, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(angles, final_emds, color='steelblue', s=60, zorder=3)
    ax.axhline(MIN_DISTANCE, color='red', linestyle='--', linewidth=1.2,
               label=f'Convergence cut (EMD = {MIN_DISTANCE})')
    ax.set_xlabel('Opening Angle (deg)', fontsize=13)
    ax.set_ylabel('Final EMD', fontsize=13)
    ax.set_title('Gradient-Guided 2-Track Inference: Final EMD vs Opening Angle', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved to {out_path}")


def plot_baseline(angles, baseline_emds, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(angles, baseline_emds, color='coral', s=60, zorder=3)
    ax.set_xlabel('Opening Angle (deg)', fontsize=13)
    ax.set_ylabel('Baseline EMD', fontsize=13)
    ax.set_title('Pair Baseline EMD vs Opening Angle', fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved to {out_path}")


def collect_partial_results():
    """Read meta.npy from every completed angle sub-directory and return summary arrays."""
    angles, final_emds, baseline_emds = [], [], []
    if not os.path.isdir(ANGLES_DIR):
        return angles, final_emds, baseline_emds
    for entry in sorted(os.listdir(ANGLES_DIR)):
        meta_path = os.path.join(ANGLES_DIR, entry, "meta.npy")
        if not os.path.exists(meta_path):
            continue
        meta = np.load(meta_path, allow_pickle=True).item()
        angles.append(float(meta['angle']))
        final_emds.append(float(meta['final_emd']))
        baseline_emds.append(float(meta['baseline_emd']))
    order = np.argsort(angles)
    return (
        [angles[i] for i in order],
        [final_emds[i] for i in order],
        [baseline_emds[i] for i in order],
    )


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true',
                        help='Plot existing partial results without running inference')
    parser.add_argument('--pairs-path', type=str, default=PAIRS_PATH,
                        help='Path to angle-separated pairs .npy file '
                             '(default: %(default)s)')
    args = parser.parse_args()

    pairs_path = args.pairs_path
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(ANGLES_DIR, exist_ok=True)

    if args.plot_only:
        angles, final_emds, baseline_emds = collect_partial_results()
        if not angles:
            print(f"No completed results found in {OUTPUT_DIR}/")
            return
        print(f"Found {len(angles)} completed angles: {[f'{a:.1f}' for a in angles]}")
        plot_results(angles, final_emds, baseline_emds,
                     os.path.join(OUTPUT_DIR, "emd_vs_angle.png"))
        plot_baseline(angles, baseline_emds,
                      os.path.join(OUTPUT_DIR, "baseline_emd_vs_angle.png"))
        plot_initial_final_grid()
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Load LDM and generator once
    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=DDIM_STANDARD,
        ddim_steps_gradient=DDIM_GRADIENT,
    )

    pairs = np.load(pairs_path, allow_pickle=True)
    pairs = sorted(pairs, key=lambda d: d['separation'])
    print(f"Loaded {len(pairs)} angle pairs, sorted by opening angle.\n")

    angles        = []
    final_emds    = []
    baseline_emds = []

    pbar = tqdm(pairs, desc="angle sweep", unit="pair", dynamic_ncols=True)
    for pair in pbar:
        angle        = float(pair['separation'])
        baseline_emd = float(pair.get('emd', float('nan')))
        run_name     = f"angle_{angle:.2f}deg"
        data_dir     = os.path.join(ANGLES_DIR, run_name)
        done_flag    = os.path.join(data_dir, "meta.npy")

        pbar.set_postfix(angle=f"{angle:.2f}°", emd="—")

        # Resume support: skip if already complete
        if os.path.exists(done_flag):
            meta = np.load(done_flag, allow_pickle=True).item()
            final_emd = float(meta['final_emd'])
            tqdm.write(f"[skip] angle={angle:.2f}°  final_emd={final_emd:.4f}")
            pbar.set_postfix(angle=f"{angle:.2f}°", emd=f"{final_emd:.4f}", status="skip")
            angles.append(angle)
            final_emds.append(final_emd)
            baseline_emds.append(baseline_emd)
            continue

        try:
            t0 = time.time()
            final_emd, img_path, dist_path, mom_path, lr_path = run_angle(pair, generator, device, run_name)
            elapsed = time.time() - t0
            tqdm.write(f"[done] angle={angle:.2f}°  final_emd={final_emd:.4f}  ({elapsed:.1f}s)")
            pbar.set_postfix(angle=f"{angle:.2f}°", emd=f"{final_emd:.4f}", status="done")

            save_angle_results(data_dir, pair, img_path, dist_path, mom_path, lr_path, final_emd)
            tqdm.write(f"      saved → {data_dir}/")

            angles.append(angle)
            final_emds.append(final_emd)
            baseline_emds.append(baseline_emd)

        except Exception as e:
            tqdm.write(f"[ERROR] angle={angle:.2f}: {e}")
            import traceback; traceback.print_exc()
            pbar.set_postfix(angle=f"{angle:.2f}°", status="error")
            continue

        # Checkpoint summary after each completed angle
        np.save(
            os.path.join(OUTPUT_DIR, "angle_sweep_summary.npy"),
            np.array({'angles': np.array(angles), 'final_emds': np.array(final_emds),
                      'baseline_emds': np.array(baseline_emds)}, dtype=object)
        )

    print(f"\nAll angles complete.")
    print(f"Successful runs: {len(angles)}/{len(pairs)}")

    # Final summary save
    np.save(
        os.path.join(OUTPUT_DIR, "angle_sweep_summary.npy"),
        np.array({'angles': np.array(angles), 'final_emds': np.array(final_emds),
                  'baseline_emds': np.array(baseline_emds)}, dtype=object)
    )

    # Plots
    plot_results(angles, final_emds, baseline_emds,
                 os.path.join(OUTPUT_DIR, "emd_vs_angle.png"))
    plot_baseline(angles, baseline_emds,
                  os.path.join(OUTPUT_DIR, "baseline_emd_vs_angle.png"))
    plot_initial_final_grid()


if __name__ == '__main__':
    main()
