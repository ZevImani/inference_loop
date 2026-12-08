"""
Compare geomloss loss functions on the hard 2-track event dataset.

"Hard" events are those where the default EMD inference failed (final_emd > 0.10).
Each event has two proton tracks and a combined target image.

For each (event, loss) pair the script runs 2-track SGD from the same initial
momenta as the original failed run (stored in mom_path[0]) so the comparison is
apples-to-apples.  Blur sweeps for the Sinkhorn losses are included.

Saves to loss_testing/results/:
  summary.npy                  — structured array, one row per (event, loss) pair
  plot_loss_curves_ev{i}.png   — per-event loss curves across all losses
  plot_momentum_errors.png     — grouped bar chart: |Δp| per loss per event
  plot_timing.png              — grouped bar chart: wall-clock time

Usage (run from the inference_loop/ directory):
    python loss_testing/test_losses.py [--n_events N] [--n_iter I] [--batch_size B]
"""

import sys
import os
import time
import argparse
import functools

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_inference import load_ldm, _run_sgd_core, DifferentiableLDMGenerator
from helper_inference import (
    emd_loss_with_gradients,
    wasserstein2_loss,
    energy_distance_loss,
    gaussian_mmd_loss,
    laplacian_mmd_loss,
    l2_loss_with_gradients,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

HARD_DATASET = "/n/home11/zimani/inference_loop/angle_test/results/hard_events_0p10.npy"
RESULTS_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ── Loss catalogue ─────────────────────────────────────────────────────────────
# Each entry: (display_name, callable)
# Sinkhorn blur sweep uses functools.partial on the blur kwarg.

def _make_losses():
    losses = []

    # Sinkhorn W1 — blur sweep
    for blur in [0.001, 0.01, 0.1, 1.0]:
        name = f"emd_b{blur}"
        fn   = functools.partial(emd_loss_with_gradients, reg=blur)
        losses.append((name, fn))

    # Sinkhorn W2 — blur sweep
    for blur in [0.01, 0.1, 1.0]:
        name = f"w2_b{blur}"
        fn   = functools.partial(wasserstein2_loss, blur=blur)
        losses.append((name, fn))

    # Other geomloss losses
    losses.append(("energy",        energy_distance_loss))
    losses.append(("gaussian_mmd",  functools.partial(gaussian_mmd_loss,  blur=5.0)))
    losses.append(("laplacian_mmd", functools.partial(laplacian_mmd_loss, blur=5.0)))

    # Pixel-space baseline
    losses.append(("l2", l2_loss_with_gradients))

    return losses  # list of (name, fn)


LOSS_CATALOGUE = _make_losses()

# ── SGD hyperparameters (fixed across all loss experiments) ───────────────────

SGD_KWARGS = dict(
    n_iterations=30,
    learning_rate=0.1,
    lr_min=0.001,
    gradient_clip=1.0,
    min_distance=0.02,
    optimizer_type='SGD',
    avg_grad=True,
    avg_grad_batch_size=16,
    fixed_z=False,
    verbose=False,
)

# ── Helpers ────────────────────────────────────────────────────────────────────

def best_assignment_error(inferred_pair, truth_pair):
    """
    Given two inferred 3-vectors and two truth 3-vectors, try both assignments
    and return the one with lower total |Δp|.  Returns (total_dp, dp_per_track).
    """
    inf  = np.array(inferred_pair)   # (2, 3)
    tru  = np.array(truth_pair)      # (2, 3)

    err_ab = np.linalg.norm(inf[0] - tru[0]) + np.linalg.norm(inf[1] - tru[1])
    err_ba = np.linalg.norm(inf[0] - tru[1]) + np.linalg.norm(inf[1] - tru[0])

    if err_ab <= err_ba:
        return err_ab, [float(np.linalg.norm(inf[0] - tru[0])),
                        float(np.linalg.norm(inf[1] - tru[1]))]
    else:
        return err_ba, [float(np.linalg.norm(inf[0] - tru[1])),
                        float(np.linalg.norm(inf[1] - tru[0]))]


def run_one(generator, target_tensor, init_momenta, loss_fn, device):
    """
    Run 2-track SGD with the given loss callable.
    Returns (best_momenta, best_loss, elapsed, dist_path).
    """
    t0 = time.time()
    img_path, dist_path, mom_path, _, _ = _run_sgd_core(
        generator=generator,
        target_img=target_tensor,
        initial_momenta=init_momenta,   # list of 2 (px, py, pz)
        device=str(device),
        loss_fn=loss_fn,
        **SGD_KWARGS,
    )
    elapsed = time.time() - t0

    best_idx      = int(np.argmin(dist_path))
    best_momenta  = mom_path[best_idx]   # tuple of 2 (px,py,pz) for 2-track
    best_loss     = dist_path[best_idx]
    return best_momenta, best_loss, elapsed, dist_path

# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_loss_curves(all_curves, loss_names, ev_idx, truth_pair, plot_dir):
    """Log-scale loss curves for all losses on one event."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, curve in zip(loss_names, all_curves):
        # normalise each curve to its starting value so different-scale losses
        # can be compared on one axes
        c0 = curve[0] if curve[0] != 0 else 1.0
        ax.plot(np.array(curve) / c0, label=name, alpha=0.85)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss / initial loss")
    t0, t1 = truth_pair
    ax.set_title(
        f"Event {ev_idx} — normalised loss curves\n"
        f"truth t1=({t0[0]:.0f},{t0[1]:.0f},{t0[2]:.0f})  "
        f"t2=({t1[0]:.0f},{t1[1]:.0f},{t1[2]:.0f}) MeV"
    )
    ax.legend(fontsize=7, ncol=2)
    ax.set_yscale('log')
    fig.tight_layout()
    path = os.path.join(plot_dir, f"plot_loss_curves_ev{ev_idx}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_grouped_bars(results, loss_names, n_events, key, ylabel, title, fname, plot_dir):
    """Generic grouped bar chart across events for a scalar metric."""
    n_losses = len(loss_names)
    width     = 0.8 / n_losses
    x         = np.arange(n_events)

    fig, ax = plt.subplots(figsize=(max(8, 1.5 * n_events), 4))
    for li, name in enumerate(loss_names):
        vals = [results[ev_i][name][key] for ev_i in range(n_events)]
        ax.bar(x + li * width, vals, width=width, label=name)

    ax.set_xticks(x + 0.4)
    ax.set_xticklabels([f"ev{i}" for i in range(n_events)], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = os.path.join(plot_dir, fname)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_blur_sweep(results, n_events, plot_dir):
    """Line plots: mean |Δp| vs blur for W1 and W2 separately."""
    w1_blurs = [0.001, 0.01, 0.1, 1.0]
    w2_blurs = [0.01, 0.1, 1.0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, blurs, prefix, title in [
        (axes[0], w1_blurs, "emd_b", "Sinkhorn W1 blur sweep"),
        (axes[1], w2_blurs, "w2_b",  "Sinkhorn W2 blur sweep"),
    ]:
        mean_errs = []
        for blur in blurs:
            name = f"{prefix}{blur}"
            errs = [results[ev_i][name]['dp_total'] for ev_i in range(n_events)]
            mean_errs.append(np.mean(errs))
        ax.plot(blurs, mean_errs, marker='o')
        ax.set_xscale('log')
        ax.set_xlabel("blur")
        ax.set_ylabel("|Δp| total (MeV)")
        ax.set_title(title)
        for blur, val in zip(blurs, mean_errs):
            ax.annotate(f"{val:.0f}", (blur, val), textcoords="offset points",
                        xytext=(0, 5), ha='center', fontsize=8)

    fig.suptitle("Mean total momentum error vs Sinkhorn blur parameter")
    fig.tight_layout()
    path = os.path.join(plot_dir, "plot_blur_sweep.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare loss functions on the hard 2-track event dataset"
    )
    parser.add_argument('--n_events', type=int, default=5,
                        help="Number of hard events to test (default: 5, max: 43)")
    parser.add_argument('--n_iter', type=int, default=30,
                        help="SGD iterations per run (default: 30)")
    parser.add_argument('--batch_size', type=int, default=16,
                        help="Stochastic gradient batch size (default: 16)")
    parser.add_argument('--event_start', type=int, default=0,
                        help="Index of first hard event to use (default: 0)")
    args = parser.parse_args()

    SGD_KWARGS['n_iterations']      = args.n_iter
    SGD_KWARGS['avg_grad_batch_size'] = args.batch_size

    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Load models ────────────────────────────────────────────────────────────
    print("Loading LDM...")
    ldm       = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                            ddim_steps_standard=50,
                                            ddim_steps_gradient=10)

    # ── Load hard events ───────────────────────────────────────────────────────
    all_events = np.load(HARD_DATASET, allow_pickle=True)
    n_avail    = len(all_events)
    n_events   = min(args.n_events, n_avail - args.event_start)
    events     = all_events[args.event_start : args.event_start + n_events]
    print(f"Loaded {n_events} hard events (indices {args.event_start}–"
          f"{args.event_start + n_events - 1} of {n_avail} total)\n")

    loss_names = [name for name, _ in LOSS_CATALOGUE]
    print(f"Loss functions to test ({len(loss_names)}):")
    for name in loss_names:
        print(f"  {name}")
    print()

    # results[ev_i][loss_name] = dict with metric keys
    results = [{} for _ in range(n_events)]

    for ev_i, ev in enumerate(events):
        raw_img    = ev['target_img'].astype(np.float32)
        truth_pair = ev['truth_mom'].tolist()          # [[px1,py1,pz1],[px2,py2,pz2]]
        # Re-use the same initial momenta the original run started from
        init_pair  = ev['mom_path'][0].tolist()        # [[px1,py1,pz1],[px2,py2,pz2]]
        init_momenta = [tuple(p) for p in init_pair]

        target_t = torch.tensor(raw_img, dtype=torch.float32)

        print(f"{'='*72}")
        print(f"Hard event {args.event_start + ev_i}  "
              f"(orig final_emd={ev['final_emd']:.4f})")
        print(f"  truth t1=({truth_pair[0][0]:.1f},{truth_pair[0][1]:.1f},{truth_pair[0][2]:.1f})  "
              f"t2=({truth_pair[1][0]:.1f},{truth_pair[1][1]:.1f},{truth_pair[1][2]:.1f}) MeV")
        print(f"  init  t1=({init_pair[0][0]:.1f},{init_pair[0][1]:.1f},{init_pair[0][2]:.1f})  "
              f"t2=({init_pair[1][0]:.1f},{init_pair[1][1]:.1f},{init_pair[1][2]:.1f}) MeV")

        all_curves = []

        for loss_name, loss_fn in LOSS_CATALOGUE:
            print(f"  [{loss_name:<18}] ", end='', flush=True)
            best_momenta, best_loss, elapsed, dist_path = run_one(
                generator, target_t, init_momenta, loss_fn, device
            )

            # best_momenta is ((px1,py1,pz1),(px2,py2,pz2)) for 2-track
            inferred_pair = [list(best_momenta[0]), list(best_momenta[1])]
            dp_total, dp_per_track = best_assignment_error(inferred_pair, truth_pair)

            results[ev_i][loss_name] = {
                'best_loss':    best_loss,
                'dp_total':     dp_total,
                'dp_t1':        dp_per_track[0],
                'dp_t2':        dp_per_track[1],
                'elapsed':      elapsed,
                'dist_path':    dist_path,
            }
            all_curves.append(dist_path)

            print(f"loss={best_loss:.5f}  |Δp|_total={dp_total:.1f} MeV  "
                  f"(t1={dp_per_track[0]:.1f}, t2={dp_per_track[1]:.1f})  t={elapsed:.1f}s")

        plot_loss_curves(all_curves, loss_names, args.event_start + ev_i,
                         truth_pair, RESULTS_DIR)

    # ── Summary table ──────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("SUMMARY  (mean over hard events)")
    hdr = f"{'Loss':<20} {'|Δp| mean':>10} {'|Δp| min':>10} {'time mean':>11}"
    print(hdr)
    print('-' * len(hdr))
    for loss_name, _ in LOSS_CATALOGUE:
        dps   = [results[ev_i][loss_name]['dp_total']  for ev_i in range(n_events)]
        times = [results[ev_i][loss_name]['elapsed']   for ev_i in range(n_events)]
        print(f"{loss_name:<20} {np.mean(dps):>10.1f} {np.min(dps):>10.1f} {np.mean(times):>10.1f}s")

    # ── Save structured results ────────────────────────────────────────────────
    summary_rows = []
    for ev_i in range(n_events):
        for loss_name, _ in LOSS_CATALOGUE:
            r = results[ev_i][loss_name]
            summary_rows.append({
                'event':     args.event_start + ev_i,
                'loss_name': loss_name,
                'best_loss': r['best_loss'],
                'dp_total':  r['dp_total'],
                'dp_t1':     r['dp_t1'],
                'dp_t2':     r['dp_t2'],
                'elapsed':   r['elapsed'],
            })
    np.save(os.path.join(RESULTS_DIR, "summary.npy"), summary_rows)

    # ── Comparison plots ───────────────────────────────────────────────────────
    plot_grouped_bars(
        results, loss_names, n_events,
        key='dp_total', ylabel="|Δp| total (MeV)",
        title="Total momentum error by loss function (hard events)",
        fname="plot_momentum_errors.png", plot_dir=RESULTS_DIR,
    )
    plot_grouped_bars(
        results, loss_names, n_events,
        key='elapsed', ylabel="Wall-clock time (s)",
        title="Inference time by loss function",
        fname="plot_timing.png", plot_dir=RESULTS_DIR,
    )
    plot_blur_sweep(results, n_events, RESULTS_DIR)

    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
