import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import torch
import os

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _to_numpy(img):
    if isinstance(img, torch.Tensor):
        return img.squeeze().cpu().numpy()
    return np.array(img).squeeze()


def _extract_mom(m):
    if isinstance(m, torch.Tensor):
        return tuple(m.cpu().numpy().tolist())
    if isinstance(m, (list, np.ndarray)):
        return tuple(float(v) for v in m)
    return tuple(float(v) for v in m)


def _is_truth_pair(truth_mom):
    """True when truth_mom is a pair of (px,py,pz) tuples (double-track input mode)."""
    if truth_mom is None:
        return False
    return isinstance(truth_mom[0], (tuple, list, np.ndarray))


def _truth_scalars(truth_mom):
    if truth_mom is None:
        return None
    if isinstance(truth_mom, (np.ndarray, torch.Tensor)):
        arr = truth_mom.cpu().numpy() if isinstance(truth_mom, torch.Tensor) else truth_mom
        return tuple(float(v) for v in arr)
    return tuple(float(v) for v in truth_mom)


def _pad_lr(lr_path, total_len):
    """lr_path has length n_iters; pad a None at index 0 to align with dist/mom."""
    if len(lr_path) == total_len:
        return list(lr_path)
    return [None] + list(lr_path)


# ── Static image grid ──────────────────────────────────────────────────────────

def plot_sgd_images(
    img_path,
    dist_path,
    mom_path,
    lr_path,
    truth_mom,
    save_path='sgd_images.png',
    n_cols=5,
):
    """Plot a grid of all generated images from the SGD run."""
    truth = None if _is_truth_pair(truth_mom) else _truth_scalars(truth_mom)
    lr_padded = _pad_lr(lr_path, len(dist_path))

    dist_arr = np.array(dist_path, dtype=float)
    indices = list(range(len(dist_arr)))

    n_images = len(indices)
    n_cols = min(n_cols, n_images)
    n_rows = int(np.ceil(n_images / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.2 * n_cols, 3.8 * n_rows),
        squeeze=False,
    )

    # Shared colour scale across all images
    vmax = max(_to_numpy(img_path[i]).max() for i in indices)
    vmax = vmax if vmax > 0 else 1.0

    for plot_idx, data_idx in enumerate(indices):
        row, col = divmod(plot_idx, n_cols)
        ax = axes[row][col]

        img_np = _to_numpy(img_path[data_idx])
        im = ax.imshow(img_np, cmap='gray', aspect='equal', vmin=0, vmax=vmax,
                       interpolation='nearest')

        m = _extract_mom(mom_path[data_idx])
        lr_val = lr_padded[data_idx]
        lr_str = f'LR={lr_val:.3f}' if lr_val is not None else 'Initial'

        label = 'Initial' if data_idx == 0 else f'Step {data_idx}'
        title = (f'{label}  |  EMD={dist_arr[data_idx]:.4f}\n'
                 f'px={m[0]:.1f}  py={m[1]:.1f}  pz={m[2]:.1f}\n'
                 f'{lr_str}')
        ax.set_title(title, fontsize=8, fontweight='bold', pad=4)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    # Hide unused axes
    for plot_idx in range(n_images, n_rows * n_cols):
        row, col = divmod(plot_idx, n_cols)
        axes[row][col].set_visible(False)

    if _is_truth_pair(truth_mom):
        t1 = tuple(float(v) for v in truth_mom[0])
        t2 = tuple(float(v) for v in truth_mom[1])
        suptitle = (f'SGD Optimisation (1-track hypothesis on 2-track input)  —  All Steps\n'
                    f'Truth T1: px={t1[0]:.1f} py={t1[1]:.1f} pz={t1[2]:.1f}  |  '
                    f'T2: px={t2[0]:.1f} py={t2[1]:.1f} pz={t2[2]:.1f}')
    elif truth is not None:
        suptitle = (f'SGD Optimisation  —  All Steps\n'
                    f'Truth: px={truth[0]:.1f}  py={truth[1]:.1f}  pz={truth[2]:.1f}')
    else:
        suptitle = 'SGD Optimisation  —  All Steps'

    fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Image grid saved to {save_path}")
    plt.close(fig)
    return fig


# ── GIF ────────────────────────────────────────────────────────────────────────

def create_sgd_gif(
    img_path,
    dist_path,
    mom_path,
    lr_path,
    truth_mom,
    save_path='sgd_evolution.gif',
    fps=4,
    stride=1,
):
    """
    Animated GIF of the SGD image sequence.

    stride: show every Nth frame (useful if there are many iterations).
    Border is green when the loss improved vs the previous frame, steelblue otherwise.
    """
    truth = None if _is_truth_pair(truth_mom) else _truth_scalars(truth_mom)
    lr_padded = _pad_lr(lr_path, len(dist_path))
    dist_arr = np.array(dist_path, dtype=float)

    frame_indices = list(range(0, len(img_path), stride))

    vmax = max(_to_numpy(img_path[i]).max() for i in frame_indices)
    vmax = vmax if vmax > 0 else 1.0

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.axis('off')

    img_np0 = _to_numpy(img_path[frame_indices[0]])
    im = ax.imshow(img_np0, cmap='gray', aspect='equal', vmin=0, vmax=vmax,
                   interpolation='nearest')

    def update(frame_pos):
        data_idx = frame_indices[frame_pos]
        img_np = _to_numpy(img_path[data_idx])
        im.set_array(img_np)

        m = _extract_mom(mom_path[data_idx])
        lr_val = lr_padded[data_idx]
        lr_str = f'LR={lr_val:.3f}' if lr_val is not None else ''

        title = (f'Step {data_idx}\n'
                 f'EMD={dist_arr[data_idx]:.5f}  {lr_str}\n'
                 f'px={m[0]:.1f}  py={m[1]:.1f}  pz={m[2]:.1f}')
        ax.set_title(title, fontsize=10, fontweight='bold', pad=6)

        for spine in ax.spines.values():
            spine.set_linewidth(4)
            spine.set_visible(True)

        return [im]

    anim = FuncAnimation(fig, update, frames=len(frame_indices),
                         interval=1000 / fps, blit=True, repeat=True)
    writer = PillowWriter(fps=fps)
    anim.save(save_path, writer=writer)
    print(f"GIF saved to {save_path}")
    plt.close(fig)
    return anim


# ── Trajectory / scalar plots ──────────────────────────────────────────────────

def plot_sgd_results(
    dist_path,
    mom_path,
    truth_mom,
    save_dir='sgd_plots',
):
    """
    Save individual trajectory plots for the SGD run:
      - loss_evolution.png
      - lr_evolution.png
      - momentum_x.png / momentum_y.png / momentum_z.png
      - momentum_2d.png  (px vs py coloured by iteration)
    """
    os.makedirs(save_dir, exist_ok=True)

    dist_arr = np.array(dist_path, dtype=float)
    mom_arr = np.array([_extract_mom(m) for m in mom_path])
    px, py, pz = mom_arr[:, 0], mom_arr[:, 1], mom_arr[:, 2]
    iters = np.arange(len(dist_arr))

    pair = _is_truth_pair(truth_mom)
    if pair:
        t1 = tuple(float(v) for v in truth_mom[0])
        t2 = tuple(float(v) for v in truth_mom[1])
        truth = None  # suppress single-truth logic below
    else:
        truth = _truth_scalars(truth_mom)
        t1 = t2 = None

    # ── Distance evolution ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iters, dist_arr, color='steelblue', linewidth=1.5, alpha=0.8)
    ax.scatter(iters, dist_arr, color='steelblue', s=60, zorder=5,
               edgecolors='white', linewidth=0.5)
    ax.set_yscale('log')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('EMD Distance', fontsize=12)
    if pair:
        title_str = ('Distance vs Iteration  (1-track hypothesis on 2-track input)\n'
                     f'Truth T1: px={t1[0]:.1f} py={t1[1]:.1f} pz={t1[2]:.1f}  |  '
                     f'T2: px={t2[0]:.1f} py={t2[1]:.1f} pz={t2[2]:.1f}')
    elif truth:
        title_str = (f'Distance vs Iteration\n'
                     f'Truth: px={truth[0]:.1f}  py={truth[1]:.1f}  pz={truth[2]:.1f}')
    else:
        title_str = 'Distance vs Iteration'
    ax.set_title(title_str, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'distance_evolution.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ── Momentum components (stacked subplots, shared x) ─────────────────────
    colors = {'x': 'steelblue', 'y': 'seagreen', 'z': 'darkorange'}
    comp_data = {'x': px, 'y': py, 'z': pz}

    fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
    for ax, comp in zip(axes, ('x', 'y', 'z')):
        vals = comp_data[comp]
        color = colors[comp]
        ax.plot(iters, vals, color=color, linewidth=1.5, alpha=0.8)
        ax.scatter(iters, vals, color=color, s=40, zorder=5,
                   edgecolors='white', linewidth=0.5)
        if pair:
            idx = ('x', 'y', 'z').index(comp)
            ax.axhline(t1[idx], color=color, linestyle='--', linewidth=1.5,
                       alpha=0.8, label=f'Truth T1 = {t1[idx]:.1f}')
            ax.axhline(t2[idx], color=color, linestyle=':', linewidth=1.5,
                       alpha=0.8, label=f'Truth T2 = {t2[idx]:.1f}')
            ax.legend(fontsize=8, loc='upper right')
        elif truth is not None:
            tv = truth[('x', 'y', 'z').index(comp)]
            ax.axhline(tv, color=color, linestyle='--', linewidth=1.5,
                       alpha=0.7, label=f'Truth = {tv:.1f}')
            ax.legend(fontsize=9, loc='upper right')
        ax.set_ylabel(f'p{comp}', fontsize=11)
        ax.grid(True, alpha=0.3)
    title_str = ('Momentum Components vs Iteration  (1-track hypothesis)'
                 if pair else 'Momentum Components vs Iteration')
    axes[0].set_title(title_str, fontsize=13, fontweight='bold')
    axes[-1].set_xlabel('Iteration', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_components.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ── 2D momentum trajectory (px vs py) ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(px, py, c=iters, cmap='Blues', vmin=-len(iters)//2, s=80, zorder=5,
               edgecolors='white', linewidth=0.5)
    ax.plot(px, py, color='grey', linewidth=0.8, alpha=0.5, zorder=1)
    step = max(1, len(iters) // 20)
    for i in range(0, len(iters) - 1, step):
        ax.annotate('', xy=(px[i + 1], py[i + 1]), xytext=(px[i], py[i]),
                    arrowprops=dict(arrowstyle='->', color='grey', alpha=0.6, lw=1.2))
    ax.scatter(px[0], py[0], s=200, color='royalblue', marker='s',
               zorder=10, edgecolors='black', linewidth=1,
               label=f'Start ({px[0]:.1f}, {py[0]:.1f})')
    ax.scatter(px[-1], py[-1], s=200, color='gold', marker='D',
               zorder=10, edgecolors='black', linewidth=1,
               label=f'End ({px[-1]:.1f}, {py[-1]:.1f})')
    if pair:
        ax.scatter(t1[0], t1[1], s=350, color='crimson', marker='*',
                   zorder=11, label=f'Truth T1 ({t1[0]:.1f}, {t1[1]:.1f})',
                   edgecolors='black', linewidth=1)
        ax.add_patch(plt.Circle((t1[0], t1[1]), radius=50, fill=False,
                                color='crimson', linewidth=1.5, linestyle='--', zorder=10))
        ax.scatter(t2[0], t2[1], s=350, color='darkorange', marker='*',
                   zorder=11, label=f'Truth T2 ({t2[0]:.1f}, {t2[1]:.1f})',
                   edgecolors='black', linewidth=1)
        ax.add_patch(plt.Circle((t2[0], t2[1]), radius=50, fill=False,
                                color='darkorange', linewidth=1.5, linestyle=':', zorder=10))
    elif truth:
        ax.scatter(truth[0], truth[1], s=350, color='crimson', marker='*',
                   zorder=11, label=f'Truth ({truth[0]:.1f}, {truth[1]:.1f})',
                   edgecolors='black', linewidth=1)
        ax.add_patch(plt.Circle((truth[0], truth[1]), radius=50, fill=False,
                                color='crimson', linewidth=1.5, linestyle='--', zorder=10))
    ax.set_xlabel('px', fontsize=12)
    ax.set_ylabel('py', fontsize=12)
    title_str = ('2D Momentum Trajectory (px vs py)  —  1-track hypothesis'
                 if pair else '2D Momentum Trajectory (px vs py)')
    ax.set_title(title_str, fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_2d.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"All trajectory plots saved to {save_dir}/")


# ── Initial / final comparison ─────────────────────────────────────────────────

def plot_initial_final(img_path, dist_path, mom_path, target_img=None,
                       truth_mom=None, save_path='initial_final.png'):
    """Save a side-by-side of the input (truth) image and the final generated image."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    img0 = _to_numpy(target_img) if target_img is not None else _to_numpy(img_path[0])
    imgf = _to_numpy(img_path[-1])
    vmax = max(img0.max(), imgf.max())
    vmax = vmax if vmax > 0 else 1.0

    mf = _extract_mom(mom_path[-1])

    if _is_truth_pair(truth_mom):
        t1 = tuple(float(v) for v in truth_mom[0])
        t2 = tuple(float(v) for v in truth_mom[1])
        left_title = (f'Input (2-track target)\n'
                      f'T1: px={t1[0]:.1f} py={t1[1]:.1f} pz={t1[2]:.1f}\n'
                      f'T2: px={t2[0]:.1f} py={t2[1]:.1f} pz={t2[2]:.1f}')
    else:
        truth = _truth_scalars(truth_mom)
        left_title = (f'Input (Truth)\npx={truth[0]:.1f}  py={truth[1]:.1f}  pz={truth[2]:.1f}'
                      if truth else 'Input (Truth)')
    right_title = (f'Final (1-track fit)\nEMD={dist_path[-1]:.4f}\n'
                   f'px={mf[0]:.1f}  py={mf[1]:.1f}  pz={mf[2]:.1f}'
                   if _is_truth_pair(truth_mom)
                   else f'Final\nEMD={dist_path[-1]:.4f}\n'
                        f'px={mf[0]:.1f}  py={mf[1]:.1f}  pz={mf[2]:.1f}')

    for ax, img, title in [(axes[0], img0, left_title), (axes[1], imgf, right_title)]:
        ax.imshow(img, cmap='gray', aspect='equal', vmin=0, vmax=vmax,
                  interpolation='nearest')
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Initial/final comparison saved to {save_path}")
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Regenerate SGD plots from saved run_sgd.py outputs."
    )
    parser.add_argument(
        "output_folder", nargs="?", default=None,
        help="Subfolder name inside sgd_results/ (e.g. 60deg_avg32_sgd). "
             "If omitted, the most recently modified folder is used.",
    )
    parser.add_argument(
        "--results-root", default="sgd_results",
        help="Root directory that contains output folders (default: sgd_results).",
    )
    args = parser.parse_args()

    results_root = args.results_root

    if args.output_folder:
        output_folder = args.output_folder
    else:
        # Auto-pick the most recently modified folder under results_root
        if not os.path.isdir(results_root):
            print(f"Results root '{results_root}' not found. "
                  "Run run_sgd.py first or pass an explicit folder.")
            exit(1)
        candidates = [
            d for d in os.listdir(results_root)
            if os.path.isdir(os.path.join(results_root, d,  "data_files"))
        ]
        if not candidates:
            print(f"No completed SGD runs found under '{results_root}/'. "
                  "Run run_sgd.py first.")
            exit(1)
        output_folder = max(
            candidates,
            key=lambda d: os.path.getmtime(os.path.join(results_root, d, "data_files")),
        )
        print(f"Auto-selected most recent run: {output_folder}")

    data_dir = os.path.join(results_root, output_folder, "data_files")
    plot_dir = os.path.join(results_root, output_folder, "plots")

    if not os.path.exists(os.path.join(data_dir, "img_path.pt")):
        print(f"No SGD outputs found in {data_dir}/. Run run_sgd.py first.")
        exit(1)

    print("Loading SGD outputs...")
    img_tensor = torch.load(os.path.join(data_dir, "img_path.pt"), map_location="cpu")
    img_path   = [img_tensor[i] for i in range(img_tensor.shape[0])]
    mom_path   = np.load(os.path.join(data_dir, "mom_path.npy"))
    dist_path  = np.load(os.path.join(data_dir, "dist_path.npy")).tolist()
    lr_path    = np.load(os.path.join(data_dir, "std_path.npy")).tolist()

    target_img_path = os.path.join(data_dir, "target_img.npy")
    target_img = np.load(target_img_path) if os.path.exists(target_img_path) else None

    pair_path = os.path.join(data_dir, "truth_mom_pair.npy")
    if os.path.exists(pair_path):
        pair_arr = np.load(pair_path)  # shape (2, 3)
        truth_mom = (tuple(pair_arr[0].tolist()), tuple(pair_arr[1].tolist()))
    else:
        truth_mom = None

    os.makedirs(plot_dir, exist_ok=True)

    plot_sgd_images(
        img_path, dist_path, mom_path, lr_path, truth_mom,
        save_path=os.path.join(plot_dir, 'sgd_images.png'),
        n_cols=5,
    )
    create_sgd_gif(
        img_path, dist_path, mom_path, lr_path, truth_mom,
        save_path=os.path.join(plot_dir, 'sgd_evolution.gif'),
        fps=4,
        stride=1,
    )
    plot_sgd_results(
        dist_path, mom_path, truth_mom,
        save_dir=plot_dir,
    )
    plot_initial_final(
        img_path, dist_path, mom_path,
        target_img=target_img,
        truth_mom=truth_mom,
        save_path=os.path.join(plot_dir, 'initial_final.png'),
    )

    print(f"\nAll plots saved to {plot_dir}/")
