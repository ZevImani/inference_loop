"""
Plot results from dual-projection inference runs.

Two figures are produced:
  1. images_grid.png  — target | initial generated | best generated for every event
  2. momentum_comparison.png — scatter + residual histograms of inferred vs true
                               for px (averaged), py (from xy track), pz (from xz track)

Usage
-----
python plot_dual_projection.py                          # auto-find all runs
python plot_dual_projection.py --results_dir /path/to/sgd_2x_results
python plot_dual_projection.py --save_dir my_plots
"""

import os
import re
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = "/n/home11/zimani/inference_loop/sgd_2x_results"
RUN_PATTERN = re.compile(r"dual_proj_b(\d+)_e(\d+)_sgd_avg32$")


def find_run_dirs(results_dir):
    dirs = []
    for name in sorted(os.listdir(results_dir),
                       key=lambda n: int(m.group(2)) if (m := RUN_PATTERN.match(n)) else -1):
        if RUN_PATTERN.match(name):
            data_dir = os.path.join(results_dir, name, "data_files")
            if os.path.exists(os.path.join(data_dir, "img_path.pt")):
                dirs.append((name, data_dir))
    return dirs


def load_event(data_dir):
    imgs   = torch.load(os.path.join(data_dir, "img_path.pt"),
                        map_location="cpu", weights_only=False)
    mom    = np.load(os.path.join(data_dir, "mom_path.npy"))       # (N, 2, 3)
    dist   = np.load(os.path.join(data_dir, "dist_path.npy"))      # (N,)

    # Support both single-file (target_img.npy) and split-file layouts
    target_path = os.path.join(data_dir, "target_img.npy")
    if os.path.exists(target_path):
        target = np.load(target_path)                              # (64, 64)
    else:
        target = (np.load(os.path.join(data_dir, "xy_target.npy")) +
                  np.load(os.path.join(data_dir, "xz_target.npy")))

    pair_path = os.path.join(data_dir, "truth_mom_pair.npy")
    if os.path.exists(pair_path):
        truth = np.load(pair_path)                                 # (2, 3)
    else:
        truth = np.stack([np.load(os.path.join(data_dir, "truth_mom.npy"))] * 2)

    best_idx = int(np.argmin(dist))
    best_mom = mom[best_idx]

    if mom.ndim == 3:
        # Dual-track layout (N, 2, 3): track 0 = xy, track 1 = xz ("py" slot = pz)
        px_inferred = 0.5 * (best_mom[0, 0] + best_mom[1, 0])
        py_inferred = best_mom[0, 1]
        pz_inferred = best_mom[1, 1]
    else:
        # Single-parameter layout (N, 3): direct (px, py, pz)
        px_inferred, py_inferred, pz_inferred = best_mom

    px_true, py_true, pz_true = truth[0]   # truth_mom_pair[0] is the xy-frame truth

    return {
        'target_img':  target,
        'initial_img': imgs[0].numpy(),
        'best_img':    imgs[best_idx].numpy(),
        'best_emd':    dist[best_idx],
        'px_true': px_true, 'py_true': py_true, 'pz_true': pz_true,
        'px_inf':  px_inferred, 'py_inf': py_inferred, 'pz_inf': pz_inferred,
    }


def _add_image_label(ax, lines, fontsize=6.5):
    """Overlay white text at the bottom of an image axes."""
    text = "\n".join(lines)
    ax.text(0.5, 0.02, text, transform=ax.transAxes,
            fontsize=fontsize, color='white', fontweight='bold',
            ha='center', va='bottom',
            bbox=dict(facecolor='black', alpha=0.35, pad=1.5, linewidth=0))


def plot_image_grid(events, run_names, save_path):
    n = len(events)
    # 2 rows (target / best), n columns (one per event)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.8), squeeze=False)

    axes[0][0].set_ylabel("Target\n(xy + xz)", fontsize=9, fontweight='bold')
    axes[1][0].set_ylabel("Best\ngenerated",   fontsize=9, fontweight='bold')

    for col, (ev, name) in enumerate(zip(events, run_names)):
        vmax = max(ev['target_img'].max(), ev['best_img'].max())
        vmax = vmax if vmax > 0 else 1.0

        event_num = re.search(r'_e(\d+)_', name)
        col_title = f"e{event_num.group(1)}" if event_num else name
        axes[0][col].set_title(col_title, fontsize=8, pad=3)

        for row, img in enumerate([ev['target_img'], ev['best_img']]):
            ax = axes[row][col]
            ax.imshow(img, cmap='gray', vmin=0, vmax=vmax,
                      aspect='equal', interpolation='nearest')
            ax.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_visible(False)

        _add_image_label(axes[0][col], [
            f"px={ev['px_true']:.0f}  py={ev['py_true']:.0f}  pz={ev['pz_true']:.0f}",
        ])
        _add_image_label(axes[1][col], [
            f"px={ev['px_inf']:.0f}  py={ev['py_inf']:.0f}  pz={ev['pz_inf']:.0f}",
            f"EMD={ev['best_emd']:.4f}",
        ])

    plt.tight_layout(h_pad=0.4, w_pad=0.2)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Image grid saved to {save_path}")


def plot_momentum_comparison(events, save_path):
    px_t  = np.array([e['px_true'] for e in events])
    py_t  = np.array([e['py_true'] for e in events])
    pz_t  = np.array([e['pz_true'] for e in events])
    px_i  = np.array([e['px_inf']  for e in events])
    py_i  = np.array([e['py_inf']  for e in events])
    pz_i  = np.array([e['pz_inf']  for e in events])

    components = [
        ('px  (avg of both tracks)', px_t, px_i, 'steelblue'),
        ('py  (xy track)',            py_t, py_i, 'seagreen'),
        ('pz  (xz track "py" slot)', pz_t, pz_i, 'darkorange'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for col, (label, true_vals, inf_vals, color) in enumerate(components):
        frac = (inf_vals - true_vals) / np.abs(true_vals)

        # ── Scatter: inferred vs true ──────────────────────────────────────────
        ax_sc = axes[0][col]
        lim = max(np.abs(true_vals).max(), np.abs(inf_vals).max()) * 1.1
        ax_sc.plot([-lim, lim], [-lim, lim], 'k--', linewidth=1.0, alpha=0.5)
        ax_sc.scatter(true_vals, inf_vals, color=color, s=40,
                      edgecolors='white', linewidth=0.4, alpha=0.85, zorder=3)
        ax_sc.set_xlim(-lim, lim)
        ax_sc.set_ylim(-lim, lim)
        ax_sc.set_xlabel('True (MeV)', fontsize=11)
        ax_sc.set_ylabel('Inferred (MeV)', fontsize=11)
        ax_sc.set_title(label, fontsize=12, fontweight='bold')
        ax_sc.set_aspect('equal', adjustable='box')
        ax_sc.grid(True, alpha=0.3)

        rmse = np.sqrt(np.mean((inf_vals - true_vals) ** 2))
        ax_sc.text(0.04, 0.95,
                   f"RMSE={rmse:.1f} MeV",
                   transform=ax_sc.transAxes, fontsize=9,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

        # ── Histogram: fractional difference (inf - true) / |true| ────────────
        ax_hi = axes[1][col]
        mean_frac = np.mean(frac)
        ax_hi.hist(frac, bins=20, color=color, alpha=0.75, edgecolor='white')
        ax_hi.axvline(0,         color='black',   linewidth=1.2, linestyle='--')
        ax_hi.axvline(mean_frac, color='crimson', linewidth=1.2, linestyle='-',
                      label=f'mean={mean_frac:+.2f}')
        ax_hi.set_xlabel('(Inferred − True) / |True|', fontsize=11)
        ax_hi.set_ylabel('Events', fontsize=11)
        ax_hi.set_title(f'{label.split()[0]} fractional difference', fontsize=12, fontweight='bold')
        ax_hi.legend(fontsize=9)
        ax_hi.grid(True, alpha=0.3)

    fig.suptitle(
        f'Dual-projection inference  —  {len(events)} events\n'
        'px averaged across tracks; py from xy track; pz from xz "py" slot',
        fontsize=13, fontweight='bold', y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Momentum comparison saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default=RESULTS_DIR)
    parser.add_argument('--save_dir',    type=str, default=None,
                        help="Where to save plots (default: inside results_dir)")
    args = parser.parse_args()

    run_dirs = find_run_dirs(args.results_dir)
    if not run_dirs:
        print(f"No completed dual_proj runs found in {args.results_dir}")
        return
    print(f"Found {len(run_dirs)} runs.")

    events    = []
    run_names = []
    for name, data_dir in run_dirs:
        try:
            events.append(load_event(data_dir))
            run_names.append(name)
        except Exception as exc:
            print(f"  Skipping {name}: {exc}")

    print(f"Loaded {len(events)} events successfully.")
    if not events:
        print("No events loaded; nothing to plot.")
        return

    save_dir = args.save_dir or args.results_dir
    os.makedirs(save_dir, exist_ok=True)

    plot_image_grid(events, run_names,
                    os.path.join(save_dir, "images_grid.png"))
    plot_momentum_comparison(events,
                             os.path.join(save_dir, "momentum_comparison.png"))


if __name__ == "__main__":
    main()
