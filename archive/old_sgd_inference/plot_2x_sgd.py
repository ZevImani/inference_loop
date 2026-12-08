import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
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


def _is_double_track(mom_path):
    """True if mom_path holds pairs of momenta — shape (n, 2, 3) after conversion."""
    return np.array(mom_path).ndim == 3


def _extract_mom(m):
    """Single-track: return (px, py, pz)."""
    if isinstance(m, torch.Tensor):
        return tuple(m.cpu().numpy().tolist())
    return tuple(float(v) for v in m)


def _extract_mom_pair(m):
    """Double-track: return ((px1,py1,pz1), (px2,py2,pz2))."""
    arr = np.asarray(m)  # shape (2, 3)
    return tuple(float(v) for v in arr[0]), tuple(float(v) for v in arr[1])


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
    double = _is_double_track(mom_path)
    mom_arr = np.array(mom_path)
    lr_padded = _pad_lr(lr_path, len(dist_path))
    dist_arr = np.array(dist_path, dtype=float)
    indices = list(range(len(dist_arr)))

    n_images = len(indices)
    n_cols = min(n_cols, n_images)
    n_rows = int(np.ceil(n_images / n_cols))
    row_h = 4.4 if double else 3.8
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(3.2 * n_cols, row_h * n_rows),
                              squeeze=False)

    vmax = max(_to_numpy(img_path[i]).max() for i in indices)
    vmax = vmax if vmax > 0 else 1.0

    for plot_idx, data_idx in enumerate(indices):
        row, col = divmod(plot_idx, n_cols)
        ax = axes[row][col]
        img_np = _to_numpy(img_path[data_idx])
        ax.imshow(img_np, cmap='gray', aspect='equal', vmin=0, vmax=vmax,
                  interpolation='nearest')

        lr_val = lr_padded[data_idx]
        lr_str = f'LR={lr_val:.3f}' if lr_val is not None else 'Initial'
        label = 'Initial' if data_idx == 0 else f'Step {data_idx}'

        if double:
            m1, m2 = _extract_mom_pair(mom_arr[data_idx])
            title = (f'{label}  EMD={dist_arr[data_idx]:.4f}  {lr_str}\n'
                     f'T1: px={m1[0]:.1f} py={m1[1]:.1f} pz={m1[2]:.1f}\n'
                     f'T2: px={m2[0]:.1f} py={m2[1]:.1f} pz={m2[2]:.1f}')
        else:
            m = _extract_mom(mom_path[data_idx])
            title = (f'{label}  |  EMD={dist_arr[data_idx]:.4f}\n'
                     f'px={m[0]:.1f}  py={m[1]:.1f}  pz={m[2]:.1f}\n'
                     f'{lr_str}')

        ax.set_title(title, fontsize=7 if double else 8, fontweight='bold', pad=4)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    for plot_idx in range(n_images, n_rows * n_cols):
        row, col = divmod(plot_idx, n_cols)
        axes[row][col].set_visible(False)

    if double and truth_mom is not None:
        t1 = tuple(float(v) for v in truth_mom[0])
        t2 = tuple(float(v) for v in truth_mom[1])
        suptitle = (f'Double-Track SGD  —  All Steps\n'
                    f'Truth T1: px={t1[0]:.1f} py={t1[1]:.1f} pz={t1[2]:.1f}  |  '
                    f'T2: px={t2[0]:.1f} py={t2[1]:.1f} pz={t2[2]:.1f}')
    elif not double and truth_mom is not None:
        truth = _truth_scalars(truth_mom)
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
    """
    double = _is_double_track(mom_path)
    mom_arr = np.array(mom_path)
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
        im.set_array(_to_numpy(img_path[data_idx]))

        lr_val = lr_padded[data_idx]
        lr_str = f'LR={lr_val:.3f}' if lr_val is not None else ''

        if double:
            m1, m2 = _extract_mom_pair(mom_arr[data_idx])
            title = (f'Step {data_idx}  EMD={dist_arr[data_idx]:.5f}  {lr_str}\n'
                     f'T1: px={m1[0]:.1f} py={m1[1]:.1f} pz={m1[2]:.1f}\n'
                     f'T2: px={m2[0]:.1f} py={m2[1]:.1f} pz={m2[2]:.1f}')
        else:
            m = _extract_mom(mom_path[data_idx])
            title = (f'Step {data_idx}\n'
                     f'EMD={dist_arr[data_idx]:.5f}  {lr_str}\n'
                     f'px={m[0]:.1f}  py={m[1]:.1f}  pz={m[2]:.1f}')

        ax.set_title(title, fontsize=9, fontweight='bold', pad=6)
        for spine in ax.spines.values():
            spine.set_linewidth(4)
            spine.set_visible(True)
        return [im]

    anim = FuncAnimation(fig, update, frames=len(frame_indices),
                         interval=1000 / fps, blit=True, repeat=True)
    anim.save(save_path, writer=PillowWriter(fps=fps))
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
    Save trajectory plots:
      - distance_evolution.png
      - momentum_components.png
      - momentum_2d.png
    """
    os.makedirs(save_dir, exist_ok=True)
    double = _is_double_track(mom_path)
    dist_arr = np.array(dist_path, dtype=float)
    iters = np.arange(len(dist_arr))

    # Distance evolution
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iters, dist_arr, color='steelblue', linewidth=1.5, alpha=0.8)
    ax.scatter(iters, dist_arr, color='steelblue', s=60, zorder=5,
               edgecolors='white', linewidth=0.5)
    ax.set_yscale('log')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('EMD Distance', fontsize=12)
    ax.set_title('Distance vs Iteration', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'distance_evolution.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    if double:
        mom_arr = np.array(mom_path)  # shape (n, 2, 3)
        _plot_double_momentum(iters, mom_arr, truth_mom, save_dir)
    else:
        mom_arr = np.array([_extract_mom(m) for m in mom_path])
        truth = _truth_scalars(truth_mom)
        _plot_single_momentum(iters, mom_arr[:, 0], mom_arr[:, 1], mom_arr[:, 2],
                              truth, save_dir)

    print(f"All trajectory plots saved to {save_dir}/")


def _add_gradient_line(ax, px, py, iters, cmap):
    points = np.array([px, py]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap,
                        norm=plt.Normalize(iters.min() - len(iters) // 2, iters.max()),
                        linewidth=0.8, alpha=0.5, zorder=1)
    lc.set_array(iters[:-1])
    ax.add_collection(lc)


def _plot_single_momentum(iters, px, py, pz, truth, save_dir):
    colors = {'x': 'steelblue', 'y': 'seagreen', 'z': 'darkorange'}
    truth_vals = dict(zip(('x', 'y', 'z'), truth if truth else (None, None, None)))
    comp_data  = {'x': px, 'y': py, 'z': pz}

    fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
    for ax, comp in zip(axes, ('x', 'y', 'z')):
        vals, color = comp_data[comp], colors[comp]
        ax.plot(iters, vals, color=color, linewidth=1.5, alpha=0.8)
        ax.scatter(iters, vals, color=color, s=40, zorder=5,
                   edgecolors='white', linewidth=0.5)
        tv = truth_vals[comp]
        if tv is not None:
            ax.axhline(tv, color=color, linestyle='--', linewidth=1.5,
                       alpha=0.7, label=f'Truth = {tv:.1f}')
            ax.legend(fontsize=9, loc='upper right')
        ax.set_ylabel(f'p{comp}', fontsize=11)
        ax.grid(True, alpha=0.3)
    axes[0].set_title('Momentum Components vs Iteration', fontsize=13, fontweight='bold')
    axes[-1].set_xlabel('Iteration', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_components.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2D trajectory
    truth_color = 'crimson'
    track_color = truth_color if truth else 'steelblue'
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(px, py, c=iters, cmap='Blues', vmin=-len(iters)//2, s=80, zorder=5,
               edgecolors='white', linewidth=0.5)
    _add_gradient_line(ax, px, py, iters, 'Blues')
    step = max(1, len(iters) // 20)
    for i in range(0, len(iters) - 1, step):
        ax.annotate('', xy=(px[i + 1], py[i + 1]), xytext=(px[i], py[i]),
                    arrowprops=dict(arrowstyle='->', color=track_color, alpha=0.6, lw=1.2))
    ax.scatter(px[0], py[0], s=200, color=track_color, marker='s',
               zorder=10, edgecolors='black', linewidth=1,
               label=f'Start ({px[0]:.1f}, {py[0]:.1f})')
    ax.scatter(px[-1], py[-1], s=200,
               color=track_color,
               marker='D',
               zorder=10, edgecolors='black', linewidth=1,
               label=f'End ({px[-1]:.1f}, {py[-1]:.1f})')
    if truth:
        ax.scatter(truth[0], truth[1], s=350, color=truth_color, marker='*',
                   zorder=11, label=f'Truth ({truth[0]:.1f}, {truth[1]:.1f})',
                   edgecolors='black', linewidth=1)
        ax.add_patch(plt.Circle((truth[0], truth[1]), radius=50, fill=False,
                                color='crimson', linewidth=1.5, linestyle='--', zorder=10))
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('px', fontsize=12)
    ax.set_ylabel('py', fontsize=12)
    ax.set_title('2D Momentum Trajectory (px vs py)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_2d.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_double_momentum(iters, mom_arr, truth_mom, save_dir):
    """Momentum trajectory plots for both tracks. mom_arr shape: (n, 2, 3)."""
    px1, py1, pz1 = mom_arr[:, 0, 0], mom_arr[:, 0, 1], mom_arr[:, 0, 2]
    px2, py2, pz2 = mom_arr[:, 1, 0], mom_arr[:, 1, 1], mom_arr[:, 1, 2]

    t1 = t2 = None
    if truth_mom is not None:
        t1 = tuple(float(v) for v in truth_mom[0])
        t2 = tuple(float(v) for v in truth_mom[1])

    # 6-panel stacked plot
    labels     = ['T1 px', 'T1 py', 'T1 pz', 'T2 px', 'T2 py', 'T2 pz']
    all_data   = [px1, py1, pz1, px2, py2, pz2]
    all_colors = ['steelblue', 'seagreen', 'darkorange',
                  'royalblue', 'mediumseagreen', 'tomato']
    truth_vals = (list(t1) + list(t2)) if (t1 and t2) else [None] * 6

    fig, axes = plt.subplots(6, 1, figsize=(7, 14), sharex=True)
    for ax, vals, label, color, tv in zip(axes, all_data, labels, all_colors, truth_vals):
        ax.plot(iters, vals, color=color, linewidth=1.5, alpha=0.8)
        ax.scatter(iters, vals, color=color, s=30, zorder=5,
                   edgecolors='white', linewidth=0.5)
        if tv is not None:
            ax.axhline(tv, color=color, linestyle='--', linewidth=1.5,
                       alpha=0.7, label=f'Truth = {tv:.1f}')
            ax.legend(fontsize=8, loc='upper right')
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
    axes[0].set_title('Double-Track Momentum Components vs Iteration',
                      fontsize=13, fontweight='bold')
    axes[-1].set_xlabel('Iteration', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_components.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2D trajectory — both tracks overlaid
    fig, ax = plt.subplots(figsize=(8, 8))

    # Determine end-marker colors: the track closest to each truth gets that truth's color
    truth_colors = [plt.get_cmap('Blues')(0.7), plt.get_cmap('Reds')(0.7)]
    if t1 is not None and t2 is not None:
        end1 = np.array([px1[-1], py1[-1]])
        end2 = np.array([px2[-1], py2[-1]])
        tp1  = np.array([t1[0], t1[1]])
        tp2  = np.array([t2[0], t2[1]])
        cost_straight = np.linalg.norm(end1 - tp1) + np.linalg.norm(end2 - tp2)
        cost_swapped  = np.linalg.norm(end1 - tp2) + np.linalg.norm(end2 - tp1)
        if cost_straight <= cost_swapped:
            end_colors = [truth_colors[0], truth_colors[1]]
        else:
            end_colors = [truth_colors[1], truth_colors[0]]
    else:
        end_colors = [plt.get_cmap('Blues')(0.9), plt.get_cmap('Reds')(0.9)]

    track_specs = [
        (px1, py1, 'Blues', 'Track 1', t1, end_colors[0]),
        (px2, py2, 'Reds',  'Track 2', t2, end_colors[1]),
    ]
    step = max(1, len(iters) // 15)
    for px, py, cmap, label, truth, end_color in track_specs:
        ax.plot(px, py, linewidth=0.8, alpha=0.4, zorder=1, color=end_color)
        ax.scatter(px, py, c=iters, cmap=cmap, vmin=-len(iters)//2, s=60, zorder=5,
                   edgecolors='white', linewidth=0.5)
        _add_gradient_line(ax, px, py, iters, cmap)
        for i in range(0, len(iters) - 1, step):
            ax.annotate('', xy=(px[i + 1], py[i + 1]), xytext=(px[i], py[i]),
                        arrowprops=dict(arrowstyle='->', color=end_color,
                                        alpha=0.5, lw=1.0))
        ax.scatter(px[0], py[0], s=200, color=end_color, marker='s',
                   zorder=10, edgecolors='black', linewidth=1,
                   label=f'{label} start ({px[0]:.1f}, {py[0]:.1f})')
        ax.scatter(px[-1], py[-1], s=200, color=end_color, marker='D',
                   zorder=10, edgecolors='black', linewidth=1,
                   label=f'{label} end ({px[-1]:.1f}, {py[-1]:.1f})')
        if truth is not None:
            truth_c = plt.get_cmap(cmap)(0.7)
            ax.scatter(truth[0], truth[1], s=350, color=truth_c, marker='*',
                       zorder=11, edgecolors='black', linewidth=1,
                       label=f'{label} truth ({truth[0]:.1f}, {truth[1]:.1f})')
            ax.add_patch(plt.Circle((truth[0], truth[1]), radius=50, fill=False,
                                    color=truth_c, linewidth=1.5,
                                    linestyle='--', zorder=10))
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('px', fontsize=12)
    ax.set_ylabel('py', fontsize=12)
    ax.set_title('2D Momentum Trajectories (px vs py) — Both Tracks',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'momentum_2d.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


# ── Initial / final comparison ─────────────────────────────────────────────────

def plot_initial_final(img_path, dist_path, mom_path, target_img=None,
                       truth_mom=None, save_path='initial_final.png'):
    """Side-by-side of the target image and the final generated image."""
    double = _is_double_track(mom_path)
    mom_arr = np.array(mom_path)

    img0 = _to_numpy(target_img) if target_img is not None else _to_numpy(img_path[0])
    imgf = _to_numpy(img_path[-1])
    vmax = max(img0.max(), imgf.max())
    vmax = vmax if vmax > 0 else 1.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    if double:
        if truth_mom is not None:
            t1 = tuple(float(v) for v in truth_mom[0])
            t2 = tuple(float(v) for v in truth_mom[1])
            left_title = (f'Input (Target)\n'
                          f'T1: px={t1[0]:.1f} py={t1[1]:.1f} pz={t1[2]:.1f}\n'
                          f'T2: px={t2[0]:.1f} py={t2[1]:.1f} pz={t2[2]:.1f}')
        else:
            left_title = 'Input (Target)'
        mf1, mf2 = _extract_mom_pair(mom_arr[-1])
        right_title = (f'Final  EMD={dist_path[-1]:.4f}\n'
                       f'T1: px={mf1[0]:.1f} py={mf1[1]:.1f} pz={mf1[2]:.1f}\n'
                       f'T2: px={mf2[0]:.1f} py={mf2[1]:.1f} pz={mf2[2]:.1f}')
    else:
        truth = _truth_scalars(truth_mom)
        left_title = (f'Input (Truth)\npx={truth[0]:.1f}  py={truth[1]:.1f}  pz={truth[2]:.1f}'
                      if truth else 'Input (Truth)')
        mf = _extract_mom(mom_path[-1])
        right_title = (f'Final\nEMD={dist_path[-1]:.4f}\n'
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
    import matplotlib
    matplotlib.use('Agg')

    parser = argparse.ArgumentParser(
        description="Regenerate double-track SGD plots from saved run_2x_sgd.py outputs."
    )
    parser.add_argument(
        "output_folder", nargs="?", default=None,
        help="Subfolder name inside sgd_2x_results/ (e.g. 60deg_avg16_sgd_v2). "
             "If omitted, the most recently modified folder is used.",
    )
    parser.add_argument(
        "--results-root", default="sgd_2x_results",
        help="Root directory that contains output folders (default: sgd_2x_results).",
    )
    args = parser.parse_args()

    results_root = args.results_root

    if args.output_folder:
        output_folder = args.output_folder
    else:
        if not os.path.isdir(results_root):
            print(f"Results root '{results_root}' not found. "
                  "Run run_2x_sgd.py first or pass an explicit folder.")
            exit(1)
        candidates = [
            d for d in os.listdir(results_root)
            if os.path.isdir(os.path.join(results_root, d, "data_files"))
        ]
        if not candidates:
            print(f"No completed SGD runs found under '{results_root}/'. "
                  "Run run_2x_sgd.py first.")
            exit(1)
        output_folder = max(
            candidates,
            key=lambda d: os.path.getmtime(os.path.join(results_root, d, "data_files")),
        )
        print(f"Auto-selected most recent run: {output_folder}")

    data_dir = os.path.join(results_root, output_folder, "data_files")
    plot_dir = os.path.join(results_root, output_folder, "plots")

    if not os.path.exists(os.path.join(data_dir, "img_path.pt")):
        print(f"No SGD outputs found in {data_dir}/. Run run_2x_sgd.py first.")
        exit(1)

    print("Loading double-track SGD outputs...")
    img_tensor = torch.load(os.path.join(data_dir, "img_path.pt"), map_location="cpu")
    img_path   = [img_tensor[i] for i in range(img_tensor.shape[0])]
    mom_path   = np.load(os.path.join(data_dir, "mom_path.npy"))   # (n, 2, 3)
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
        fps=4, stride=1,
    )
    plot_sgd_results(dist_path, mom_path, truth_mom, save_dir=plot_dir)
    plot_initial_final(
        img_path, dist_path, mom_path,
        target_img=target_img,
        truth_mom=truth_mom,
        save_path=os.path.join(plot_dir, 'initial_final.png'),
    )

    print(f"\nAll plots saved to {plot_dir}/")
