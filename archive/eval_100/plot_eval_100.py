"""
Plot results from eval_sgd_100.py (projection method).

Reads eval_results/eval_proj_100_results.npz and writes PNGs to eval_results/plots/.

Figures produced:
  1. loss_curve.png          — mean ± std loss vs SGD step
  2. residual_histograms.png — Δpx, Δpy, Δpz, Δ|p| distributions
  3. recovered_vs_truth.png  — scatter of recovered vs truth for px, py, pz, |p|
  4. loss_distribution.png   — histogram of per-event final loss
  5. loss_vs_mag_error.png   — final loss vs |Δ|p|| scatter
  6. loss_vs_momentum.png    — final loss vs truth momentum components
  7. worst_images.png        — image grid for worst events
  8. best_images.png         — image grid for best events
  9. abs_momentum_diff.png   — |inferred − truth| for px, py, pz, |p|
  10. frac_momentum_diff.png — (inferred − truth)/|truth| for px, py, pz, |p|
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE      = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR  = os.path.join(HERE, 'eval_results')
PLOTS_DIR = os.path.join(EVAL_DIR, 'plots')
RESULTS_DEFAULT = os.path.join(EVAL_DIR, 'eval_proj_100_results.npz')


def resolve_yz_swap(final_mom: np.ndarray) -> np.ndarray:
    """Swap py and pz in recovered momenta. Not needed with current separate-projection losses."""
    resolved = final_mom.copy()
    resolved[:, 1] = final_mom[:, 2]
    resolved[:, 2] = final_mom[:, 1]
    return resolved


def load_results(path: str) -> dict:
    data    = np.load(path)
    n_done  = int(data['n_done'])
    return {
        'loss_per_step':  data['loss_per_step'][:n_done],   # (N, steps+1)
        'final_momentum': data['final_momentum'][:n_done],  # (N, 3)
        'truth_momentum': data['truth_momentum'][:n_done],  # (N, 3)
        'truth_images':   data['truth_images'][:n_done],    # (N, 64, 64)
        'initial_images': data['initial_images'][:n_done],  # (N, 64, 64)
        'final_images':   data['final_images'][:n_done],    # (N, 64, 64)
        'n_done': n_done,
    }


def _save(fig, name: str) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {path}")


# ── 1. Loss curve ──────────────────────────────────────────────────────────────

def plot_loss_curve(loss_mat: np.ndarray) -> None:
    mean  = loss_mat.mean(axis=0)
    std   = loss_mat.std(axis=0)
    steps = np.arange(loss_mat.shape[1])

    # repeat step indices to match flattened loss values for scatter
    step_tiled = np.tile(steps, (loss_mat.shape[0], 1)).ravel()
    loss_flat  = loss_mat.ravel()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(step_tiled, loss_flat, s=12, alpha=0.25, color='royalblue', rasterized=True,
               label='events', zorder=2)
    ax.errorbar(steps, mean, yerr=std, fmt='o', ms=4, lw=1.5, color='k',
                elinewidth=1, capsize=2, label='mean ± std', zorder=3)
    ax.axhline(0.05, color='k', lw=1.2, ls='--', label='min distance (0.05)')
    ax.set_yscale('log')
    ax.set_xlabel('SGD step')
    ax.set_ylabel('EMD loss (log scale)')
    ax.set_title(f'Loss vs step  (N={loss_mat.shape[0]} events)')
    ax.legend()
    ax.grid(True, alpha=0.3, which='major')
    ax.minorticks_off()
    fig.tight_layout()
    _save(fig, 'loss_curve.png')


# ── 2. Residual histograms ─────────────────────────────────────────────────────

def plot_residual_histograms(final_mom: np.ndarray, truth_mom: np.ndarray) -> None:
    delta     = final_mom - truth_mom
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)
    delta_mag = mag_final - mag_truth

    labels  = [r'$\Delta p_x$', r'$\Delta p_y$', r'$\Delta p_z$', r'$\Delta|\mathbf{p}|$']
    deltas  = [delta[:, 0], delta[:, 1], delta[:, 2], delta_mag]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, lbl, d in zip(axes, labels, deltas):
        n_bins = min(60, max(20, len(d) // 20))
        ax.hist(d, bins=n_bins, edgecolor='none', alpha=0.8)
        ax.axvline(0,        color='k',   lw=1.2, ls='--', label='zero')
        ax.axvline(d.mean(), color='blue', lw=1.5, ls='-',  label=f'mean={d.mean():.1f}')
        ax.set_xlabel(f'{lbl}  [MeV]')
        ax.set_ylabel('events')
        ax.set_title(f'MAE={np.abs(d).mean():.1f}  RMS={np.sqrt((d**2).mean()):.1f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Momentum residuals: recovered − truth', y=1.01)
    fig.tight_layout()
    _save(fig, 'residual_histograms.png')


# ── 3. Recovered vs truth scatter ─────────────────────────────────────────────

def plot_recovered_vs_truth(final_mom: np.ndarray, truth_mom: np.ndarray) -> None:
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)

    cols   = [truth_mom[:, 0], truth_mom[:, 1], truth_mom[:, 2], mag_truth]
    rows   = [final_mom[:, 0], final_mom[:, 1], final_mom[:, 2], mag_final]
    labels = [r'$p_x$', r'$p_y$', r'$p_z$', r'$|\mathbf{p}|$']

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, xdata, ydata, lbl in zip(axes, cols, rows, labels):
        lo = min(xdata.min(), ydata.min())
        hi = max(xdata.max(), ydata.max())
        ax.scatter(xdata, ydata, s=4, alpha=0.4, rasterized=True)
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1.2)
        corr = np.corrcoef(xdata, ydata)[0, 1]
        ax.set_xlabel(f'Truth {lbl}  [MeV]')
        ax.set_ylabel(f'Recovered {lbl}  [MeV]')
        ax.set_title(f'r = {corr:.3f}')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Recovered vs truth momentum', y=1.01)
    fig.tight_layout()
    _save(fig, 'recovered_vs_truth.png')


# ── 4. Final-loss distribution ────────────────────────────────────────────────

def plot_loss_distribution(loss_mat: np.ndarray) -> None:
    final_loss = loss_mat[:, -1]

    fig, ax = plt.subplots(figsize=(6, 4))
    n_bins = min(60, max(20, len(final_loss) // 20))
    ax.hist(final_loss, bins=n_bins, edgecolor='none', alpha=0.8)
    ax.axvline(final_loss.mean(),   color='red',    lw=1.5, ls='-',  label=f'mean={final_loss.mean():.4f}')
    ax.axvline(np.median(final_loss), color='orange', lw=1.5, ls='--', label=f'median={np.median(final_loss):.4f}')
    ax.set_xlabel('Final EMD loss')
    ax.set_ylabel('events')
    ax.set_title(f'Distribution of final loss  (N={len(final_loss)})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, 'loss_distribution.png')


# ── 5. Final loss vs |Δ|p|| ───────────────────────────────────────────────────

def plot_loss_vs_mag_error(loss_mat: np.ndarray,
                           final_mom: np.ndarray,
                           truth_mom: np.ndarray) -> None:
    final_loss = loss_mat[:, -1]
    mag_err    = np.abs(np.linalg.norm(final_mom, axis=1) - np.linalg.norm(truth_mom, axis=1))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(final_loss, mag_err, s=5, alpha=0.4, rasterized=True)
    corr = np.corrcoef(final_loss, mag_err)[0, 1]
    ax.set_xlabel('Final EMD loss')
    ax.set_ylabel(r'$|\Delta|\mathbf{p}||$  [MeV]')
    ax.set_title(f'Loss vs magnitude error  (r={corr:.3f})')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, 'loss_vs_mag_error.png')


# ── 6. Final loss vs truth |p| and components ────────────────────────────────

def plot_loss_vs_momentum(loss_mat: np.ndarray, truth_mom: np.ndarray) -> None:
    final_loss = loss_mat[:, -1]
    mag_truth  = np.linalg.norm(truth_mom, axis=1)

    xlabels = [r'$p_x$  [MeV]', r'$p_y$  [MeV]', r'$p_z$  [MeV]', r'$|\mathbf{p}|$  [MeV]']
    xdata   = [truth_mom[:, 0], truth_mom[:, 1], truth_mom[:, 2], mag_truth]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, x, xlabel in zip(axes, xdata, xlabels):
        ax.scatter(x, final_loss, s=4, alpha=0.3, rasterized=True)
        corr = np.corrcoef(x, final_loss)[0, 1]
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Final EMD loss')
        ax.set_title(f'r = {corr:.3f}')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Final loss vs truth momentum', y=1.01)
    fig.tight_layout()
    _save(fig, 'loss_vs_momentum.png')


# ── 7. Initial / final images for best and worst events ──────────────────────

def _save_outlier_grid(indices: np.ndarray,
                       final_loss: np.ndarray,
                       truth_images: np.ndarray,
                       initial_images: np.ndarray,
                       final_images: np.ndarray,
                       truth_mom: np.ndarray,
                       title: str,
                       filename: str) -> None:
    """Save a grid: rows=events, cols=[truth, initial generated, final generated]."""
    n_show = len(indices)
    fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show))

    col_labels = ['Truth', 'Initial generated', 'Final generated']
    for row, event_idx in enumerate(indices):
        loss_val = final_loss[event_idx]
        tp   = truth_mom[event_idx]
        imgs = [truth_images[event_idx], initial_images[event_idx], final_images[event_idx]]

        for col, img in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(img, origin='lower', cmap='gray', aspect='equal')
            ax.axis('off')
            if row == 0:
                ax.set_title(col_labels[col], fontsize=13)
            if col == 0:
                ax.set_ylabel(f'event {event_idx}', fontsize=8)
                ax.text(0.5, 0.04,
                        f'p=({tp[0]:.0f}, {tp[1]:.0f}, {tp[2]:.0f})',
                        transform=ax.transAxes, fontsize=11, ha='center', va='bottom',
                        color='white', fontweight='bold')
            if col == 2:
                ax.text(0.5, 0.04, f'EMD={loss_val:.4f}',
                        transform=ax.transAxes, fontsize=11, ha='center', va='bottom',
                        color='white', fontweight='bold')

    fig.suptitle(title, y=1.01, fontsize=26)
    fig.tight_layout()
    _save(fig, filename)


def plot_outlier_images(loss_mat: np.ndarray,
                        truth_images: np.ndarray,
                        initial_images: np.ndarray,
                        final_images: np.ndarray,
                        truth_mom: np.ndarray,
                        final_mom: np.ndarray,
                        n_show: int = 4) -> None:
    final_loss = loss_mat[:, -1]
    worst_idx  = np.argsort(final_loss)[-n_show:][::-1]   # highest loss first
    best_idx   = np.argsort(final_loss)[:n_show]           # lowest loss first

    _save_outlier_grid(worst_idx, final_loss, truth_images, initial_images, final_images,
                       truth_mom,
                       f'Worst {n_show} events',
                       'worst_images.png')
    _save_outlier_grid(best_idx, final_loss, truth_images, initial_images, final_images,
                       truth_mom,
                       f'Best {n_show} events',
                       'best_images.png')


def save_worst_events(loss_mat: np.ndarray,
                      truth_images: np.ndarray,
                      truth_mom: np.ndarray,
                      n_worst: int = 10) -> None:
    """Save the n_worst events (by final loss) as a .npz for re-injection into the inference loop."""
    final_loss = loss_mat[:, -1]
    worst_idx  = np.argsort(final_loss)[-n_worst:][::-1]  # highest loss first

    out_path = os.path.join(PLOTS_DIR, f'worst_{n_worst}_events.npz')
    np.savez(out_path,
             truth_images=truth_images[worst_idx],    # (n_worst, 64, 64)
             truth_momentum=truth_mom[worst_idx],     # (n_worst, 3)
             final_loss=final_loss[worst_idx],        # (n_worst,)
             event_indices=worst_idx)                 # original indices into the eval dataset
    print(f"  saved worst {n_worst} events → {out_path}")


# ── 8. Absolute and fractional momentum differences ──────────────────────────

def plot_momentum_differences(final_mom: np.ndarray, truth_mom: np.ndarray) -> None:
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)

    components = [0, 1, 2]
    comp_labels = [r'$p_x$', r'$p_y$', r'$p_z$', r'$|\mathbf{p}|$']

    abs_diffs  = [np.abs(final_mom[:, i] - truth_mom[:, i]) for i in components]
    abs_diffs.append(np.abs(mag_final - mag_truth))

    # fractional: (inferred - truth) / |truth|, guard against near-zero truth
    frac_diffs = [(final_mom[:, i] - truth_mom[:, i]) / (np.abs(truth_mom[:, i]) + 1e-6)
                  for i in components]
    frac_diffs.append((mag_final - mag_truth) / (mag_truth + 1e-6))

    # ── absolute differences ──
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, lbl, d in zip(axes, comp_labels, abs_diffs):
        n_bins = min(60, max(20, len(d) // 20))
        ax.hist(d, bins=n_bins, edgecolor='none', alpha=0.8, color='steelblue')
        ax.axvline(d.mean(),   color='red',   lw=1.5, ls='-',  label=f'mean={d.mean():.1f}')
        ax.axvline(np.median(d), color='orange', lw=1.5, ls='--', label=f'median={np.median(d):.1f}')
        ax.set_xlabel(f'|inferred − truth| {lbl}  [MeV]')
        ax.set_ylabel('events')
        ax.set_title(f'MAE={d.mean():.1f}  p95={np.percentile(d, 95):.1f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Absolute momentum difference: |inferred − truth|', y=1.01)
    fig.tight_layout()
    _save(fig, 'abs_momentum_diff.png')

    # ── fractional differences ──
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, lbl, d in zip(axes, comp_labels, frac_diffs):
        # clip extreme outliers for readability
        lo, hi = np.percentile(d, 1), np.percentile(d, 99)
        d_clip = np.clip(d, lo, hi)
        n_bins = min(60, max(20, len(d_clip) // 20))
        ax.hist(d_clip, bins=n_bins, edgecolor='none', alpha=0.8, color='darkorange')
        ax.axvline(0,            color='k',      lw=1.2, ls='--', label='zero')
        ax.axvline(d.mean(),     color='red',    lw=1.5, ls='-',  label=f'mean={d.mean():.3f}')
        ax.axvline(np.median(d), color='blue',   lw=1.5, ls='--', label=f'median={np.median(d):.3f}')
        ax.set_xlabel(f'(inferred − truth) / |truth|  {lbl}')
        ax.set_ylabel('events')
        ax.set_title(f'RMS={np.sqrt((d**2).mean()):.3f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Fractional momentum difference: (inferred − truth) / |truth|', y=1.01)
    fig.tight_layout()
    _save(fig, 'frac_momentum_diff.png')


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    global PLOTS_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, default=RESULTS_DEFAULT,
                        help='Path to .npz results file')
    parser.add_argument('--swap_yz', dest='swap_yz', action='store_true', default=False,
                        help='Swap py/pz in recovered momenta before plotting (not needed with current code)')
    args = parser.parse_args()

    # Plots go in a plots/ subdir next to the results file
    PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(args.results)), 'plots')
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print(f"Loading results from {args.results}")
    r = load_results(args.results)
    print(f"  {r['n_done']} events,  {r['loss_per_step'].shape[1]} steps")

    loss_mat       = r['loss_per_step']
    final_mom      = r['final_momentum']
    truth_mom      = r['truth_momentum']
    truth_images   = r['truth_images']
    initial_images = r['initial_images']
    final_images   = r['final_images']

    if args.swap_yz:
        final_mom = resolve_yz_swap(final_mom, truth_mom)

    print("Plotting...")
    plot_loss_curve(loss_mat)
    plot_residual_histograms(final_mom, truth_mom)
    plot_recovered_vs_truth(final_mom, truth_mom)
    plot_loss_distribution(loss_mat)
    plot_loss_vs_mag_error(loss_mat, final_mom, truth_mom)
    plot_loss_vs_momentum(loss_mat, truth_mom)
    plot_outlier_images(loss_mat, truth_images, initial_images, final_images, truth_mom, final_mom)
    plot_momentum_differences(final_mom, truth_mom)
    save_worst_events(loss_mat, truth_images, truth_mom)
    print(f"Done. All plots saved to {PLOTS_DIR}/")


if __name__ == '__main__':
    main()
