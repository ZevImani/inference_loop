"""
Replot loss-testing results from summary.npy without rerunning inference.

Generates:
  plot_momentum_errors.png  — |Δp| total per loss per event
  plot_timing.png           — wall-clock time per loss per event
  plot_blur_sweep.png       — mean |Δp| vs Sinkhorn blur (W1 and W2)
  plot_final_emd.png        — final EMD value per loss per event (log scale)

Usage (from inference_loop/ or inference_loop/loss_testing/):
    python loss_testing/plot_results.py [--results_dir PATH]
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ── Loss catalogue and color scheme ───────────────────────────────────────────

EMD_BLURS = [0.001, 0.01, 0.1, 1.0]
W2_BLURS  = [0.01,  0.1,  1.0]

LOSS_ORDER = (
    [f"emd_b{b}" for b in EMD_BLURS] +
    [f"w2_b{b}"  for b in W2_BLURS]  +
    ["energy", "gaussian_mmd", "laplacian_mmd", "l2"]
)

def build_colors():
    c = {}
    # Blue gradient: light→dark as blur increases for W1
    for blur, rgba in zip(EMD_BLURS, cm.Blues(np.linspace(0.35, 0.85, len(EMD_BLURS)))):
        c[f"emd_b{blur}"] = rgba
    # Orange gradient: light→dark as blur increases for W2
    for blur, rgba in zip(W2_BLURS, cm.Oranges(np.linspace(0.4, 0.85, len(W2_BLURS)))):
        c[f"w2_b{blur}"] = rgba
    c["energy"]        = "#2ca02c"
    c["gaussian_mmd"]  = "#9467bd"
    c["laplacian_mmd"] = "#8c564b"
    c["l2"]            = "#4d4d4d"
    return c

COLORS = build_colors()


# ── Load ───────────────────────────────────────────────────────────────────────

def load_summary(path):
    """
    Returns:
      data[i][loss_name] = {best_loss, dp_total, dp_t1, dp_t2, elapsed}
      event_labels       = list of "ev{original_index}" strings
    """
    rows = np.load(path, allow_pickle=True)
    event_indices = sorted(set(int(r['event']) for r in rows))
    idx_map = {ev: i for i, ev in enumerate(event_indices)}
    n = len(event_indices)

    data = [{} for _ in range(n)]
    for r in rows:
        ei = idx_map[int(r['event'])]
        data[ei][str(r['loss_name'])] = {
            'best_loss': float(r['best_loss']),
            'dp_total':  float(r['dp_total']),
            'dp_t1':     float(r['dp_t1']),
            'dp_t2':     float(r['dp_t2']),
            'elapsed':   float(r['elapsed']),
        }
    labels = [f"ev{ev}" for ev in event_indices]
    return data, labels


# ── Shared bar-chart helper ────────────────────────────────────────────────────

def grouped_bar(data, loss_names, ev_labels, key, ylabel, title, fname,
                plot_dir, yscale='linear'):
    n_ev     = len(ev_labels)
    n_losses = len(loss_names)
    width    = 0.8 / n_losses
    x        = np.arange(n_ev)

    fig, ax = plt.subplots(figsize=(max(8, 1.5 * n_ev), 4))
    for li, name in enumerate(loss_names):
        vals = [data[i][name][key] for i in range(n_ev)]
        ax.bar(x + li * width, vals, width=width,
               label=name, color=COLORS.get(name))

    ax.set_xticks(x + 0.4)
    ax.set_xticklabels(ev_labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_yscale(yscale)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, fname), dpi=130)
    plt.close(fig)
    print(f"  saved {fname}")


# ── Individual plots ───────────────────────────────────────────────────────────

def plot_momentum_errors(data, loss_names, ev_labels, plot_dir):
    grouped_bar(
        data, loss_names, ev_labels,
        key='dp_total', ylabel="|Δp| total (MeV)",
        title="Total momentum error by loss function (hard events)",
        fname="plot_momentum_errors.png", plot_dir=plot_dir,
    )


def plot_timing(data, loss_names, ev_labels, plot_dir):
    grouped_bar(
        data, loss_names, ev_labels,
        key='elapsed', ylabel="Wall-clock time (s)",
        title="Inference time by loss function",
        fname="plot_timing.png", plot_dir=plot_dir,
    )


def plot_final_emd(data, loss_names, ev_labels, plot_dir):
    """
    Final (minimum) loss value reached by each loss function.
    EMD-family values are true EMD distances and comparable to each other.
    Other loss families are on different scales — log axis makes all visible.
    """
    grouped_bar(
        data, loss_names, ev_labels,
        key='best_loss', ylabel="Final loss value (log scale)",
        title="Final loss value by loss type (hard events)",
        fname="plot_final_emd.png", plot_dir=plot_dir,
        yscale='log',
    )


def plot_blur_sweep(data, loss_names, ev_labels, plot_dir):
    n_ev = len(ev_labels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Mean total momentum error vs Sinkhorn blur parameter")

    for ax, blurs, prefix, title, cmap in [
        (axes[0], EMD_BLURS, "emd_b", "Sinkhorn W1 blur sweep", cm.Blues),
        (axes[1], W2_BLURS,  "w2_b",  "Sinkhorn W2 blur sweep", cm.Oranges),
    ]:
        present = [b for b in blurs if f"{prefix}{b}" in loss_names]
        mean_errs = [
            np.mean([data[i][f"{prefix}{b}"]['dp_total'] for i in range(n_ev)])
            for b in present
        ]
        colors = cmap(np.linspace(0.45, 0.85, len(present)))
        ax.plot(present, mean_errs, marker='o', color=colors[-1], zorder=2)
        ax.scatter(present, mean_errs, c=colors, s=60, zorder=3)
        ax.set_xscale('log')
        ax.set_xlabel("blur")
        ax.set_ylabel("|Δp| total (MeV)")
        ax.set_title(title)
        for b, val in zip(present, mean_errs):
            ax.annotate(f"{val:.0f}", (b, val), textcoords="offset points",
                        xytext=(0, 6), ha='center', fontsize=8)

    fig.tight_layout()
    path = os.path.join(plot_dir, "plot_blur_sweep.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("  saved plot_blur_sweep.png")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Replot loss-testing results from summary.npy"
    )
    parser.add_argument('--results_dir', default=RESULTS_DIR,
                        help="Directory containing summary.npy (default: script-relative results/)")
    args = parser.parse_args()

    summary_path = os.path.join(args.results_dir, "summary.npy")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Not found: {summary_path}")

    data, ev_labels = load_summary(summary_path)
    n_ev = len(ev_labels)
    loss_names = [n for n in LOSS_ORDER if n in data[0]]

    print(f"Loaded {n_ev} events, {len(loss_names)} loss functions")
    print(f"Saving to {args.results_dir}/")

    plot_momentum_errors(data, loss_names, ev_labels, args.results_dir)
    plot_timing(data, loss_names, ev_labels, args.results_dir)
    plot_final_emd(data, loss_names, ev_labels, args.results_dir)
    plot_blur_sweep(data, loss_names, ev_labels, args.results_dir)

    print("Done.")


if __name__ == "__main__":
    main()
