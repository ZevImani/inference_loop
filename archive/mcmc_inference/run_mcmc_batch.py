#!/usr/bin/env python3
"""
run_mcmc_batch.py — Run the old random-walk MCMC on N edep validation events
and produce the same summary plots as studies/run_study.py.

Usage:
    python run_mcmc_batch.py --n_events 50
    python run_mcmc_batch.py --n_events 50 --batch_size 16 --num_iters 100

Output layout mirrors run_test.py:
    results/<run_name>/
        events/event_NNN/data_files/  (dist_path.npy, mom_path.npy, truth_mom.npy, final_img.npy)
        summary/ (summary.npz + 4 PNG plots + emd_ranking.txt)
"""

import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.append('/n/home11/zimani/latent-diffusion')
sys.path.append('/n/home11/zimani/reco_model/')

DEFAULT_DATASET    = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val'
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'results')

LDM_CONFIG     = '/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml'
LDM_CHECKPOINT = '/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt'


# ── Dataset loader (same as run_test.py) ────────────────────────────────────

def _load_events(dataset_dir, n_events, event_offset=0):
    events = []
    loaded_batch_idx = None
    img_batch = mom_batch = None

    for ev_i in range(n_events):
        global_event = event_offset + ev_i
        b_idx = 0 if img_batch is None else global_event // len(img_batch)
        e_idx = global_event if img_batch is None else global_event % len(img_batch)

        if b_idx != loaded_batch_idx:
            img_batch = np.load(os.path.join(dataset_dir, f'batch_{b_idx}.npy'))
            mom_batch = np.load(os.path.join(dataset_dir, f'batch_mom_{b_idx}.npy'))
            loaded_batch_idx = b_idx
            b_idx = global_event // len(img_batch)
            e_idx = global_event % len(img_batch)
            if b_idx != loaded_batch_idx:
                img_batch = np.load(os.path.join(dataset_dir, f'batch_{b_idx}.npy'))
                mom_batch = np.load(os.path.join(dataset_dir, f'batch_mom_{b_idx}.npy'))
                loaded_batch_idx = b_idx

        raw_img       = img_batch[e_idx].astype(np.float32)
        true_momentum = tuple(float(v) for v in mom_batch[e_idx])
        events.append((raw_img, true_momentum))

    return events


# ── Summary plots (same as run_test.py) ─────────────────────────────────────

def _plot_loss_distribution(final_emds, min_distance, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    n_bins = max(5, len(final_emds) // 5)
    ax.hist(final_emds, bins=n_bins, color='steelblue', edgecolor='white')
    ax.axvline(min_distance, color='red', linestyle='--', linewidth=1.2,
               label=f'Convergence cut ({min_distance})')
    ax.axvline(float(np.median(final_emds)), color='orange', linestyle='-', linewidth=1.5,
               label=f'Median = {np.median(final_emds):.4f}')
    ax.set_xlabel('Final EMD', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def _plot_recovered_vs_truth(final_mom, truth_mom, out_path):
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)

    cols   = [truth_mom[:, 0], truth_mom[:, 1], truth_mom[:, 2], mag_truth]
    rows   = [final_mom[:, 0], final_mom[:, 1], final_mom[:, 2], mag_final]
    labels = [r'$p_x$', r'$p_y$', r'$p_z$', r'$|\mathbf{p}|$']

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, xdata, ydata, lbl in zip(axes, cols, rows, labels):
        lo = min(xdata.min(), ydata.min())
        hi = max(xdata.max(), ydata.max())
        ax.scatter(xdata, ydata, s=20, alpha=0.5, rasterized=True)
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1.2)
        corr = np.corrcoef(xdata, ydata)[0, 1] if len(xdata) > 1 else float('nan')
        ax.set_xlabel(f'Truth {lbl}  [MeV]', fontsize=11)
        ax.set_ylabel(f'Recovered {lbl}  [MeV]', fontsize=11)
        ax.set_title(f'r = {corr:.3f}', fontsize=12)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Recovered vs truth momentum', y=1.01, fontsize=14)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def _plot_residual_histograms(final_mom, truth_mom, out_path):
    delta     = final_mom - truth_mom
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)
    delta_mag = mag_final - mag_truth

    labels = [r'$\Delta p_x$', r'$\Delta p_y$', r'$\Delta p_z$', r'$\Delta|\mathbf{p}|$']
    deltas = [delta[:, 0], delta[:, 1], delta[:, 2], delta_mag]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, lbl, d in zip(axes, labels, deltas):
        n_bins = max(5, len(d) // 5)
        ax.hist(d, bins=n_bins, edgecolor='none', alpha=0.8)
        ax.axvline(0,        color='k',    lw=1.2, ls='--', label='zero')
        ax.axvline(d.mean(), color='blue', lw=1.5, ls='-',  label=f'mean={d.mean():.1f}')
        ax.set_xlabel(f'{lbl}  [MeV]', fontsize=11)
        ax.set_ylabel('events', fontsize=11)
        ax.set_title(f'MAE={np.abs(d).mean():.1f}  RMS={np.sqrt((d**2).mean()):.1f}', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Momentum residuals: recovered − truth', y=1.01, fontsize=14)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def _plot_emd_vs_momentum(final_emds, truth_mom, out_path):
    mag_truth = np.linalg.norm(truth_mom, axis=1)

    xlabels = [r'$p_x$  [MeV]', r'$p_y$  [MeV]', r'$p_z$  [MeV]', r'$|\mathbf{p}|$  [MeV]']
    xdata   = [truth_mom[:, 0], truth_mom[:, 1], truth_mom[:, 2], mag_truth]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, x, xlabel in zip(axes, xdata, xlabels):
        ax.scatter(x, final_emds, s=10, alpha=0.4, rasterized=True)
        corr = np.corrcoef(x, final_emds)[0, 1] if len(x) > 1 else float('nan')
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Final EMD', fontsize=11)
        ax.set_title(f'r = {corr:.3f}', fontsize=12)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Final EMD vs truth momentum', y=1.01, fontsize=14)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def _save_emd_ranking(final_emds, summary_dir):
    idx_sorted = np.argsort(final_emds)[::-1]
    out_path = os.path.join(summary_dir, 'emd_ranking.txt')
    with open(out_path, 'w') as f:
        header = '%-8s  %-12s' % ('Event', 'Final EMD')
        f.write(header + '\n')
        f.write('-' * len(header) + '\n')
        for i in idx_sorted:
            f.write('%-8d  %-12.6f\n' % (i, final_emds[i]))
    print(f"Saved: {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Run random-walk MCMC on N edep validation events and produce '
                    'the same summary plots as run_test.py.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--n_events',         type=int,   default=50)
    parser.add_argument('--event_offset',     type=int,   default=0)
    parser.add_argument('--dataset',          type=str,   default=DEFAULT_DATASET)
    parser.add_argument('--output_dir',       type=str,   default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run_name',         type=str,   default=None)

    # MCMC hyperparameters
    parser.add_argument('--batch_size',       type=int,   default=16,
                        help='Proposals generated per iteration')
    parser.add_argument('--num_iters',        type=int,   default=10,
                        help='MCMC iterations per event')
    parser.add_argument('--momentum_std',     type=float, default=50.0,
                        help='Initial proposal std (MeV)')
    parser.add_argument('--momentum_std_min', type=float, default=5.0,
                        help='Final proposal std (MeV)')
    parser.add_argument('--std_decay',        type=str,   default='cosine',
                        choices=['linear', 'exponential', 'cosine'])
    parser.add_argument('--explore_prob',     type=float, default=0.1,
                        help='Probability of accepting a worse proposal')
    parser.add_argument('--min_distance',     type=float, default=0.05,
                        help='Early-stop EMD threshold')

    args = parser.parse_args()
    t0 = time.time()

    if args.run_name is None:
        args.run_name = f"mcmc_{time.strftime('%Y%m%d_%H%M%S')}"

    run_root    = os.path.join(args.output_dir, args.run_name)
    summary_dir = os.path.join(run_root, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    print(f"Output root : {os.path.abspath(run_root)}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device      : {device}\n")

    # Load LDM
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config
    from gradient_guided.gradient_mcmc_production import DifferentiableLDMGenerator

    print("Loading LDM...")
    config = OmegaConf.load(LDM_CONFIG)
    pl_sd  = torch.load(LDM_CHECKPOINT, map_location='cpu')
    ldm    = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd['state_dict'], strict=False)
    ldm.to(device).eval()
    print("LDM loaded.\n")

    ldm_gen = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=50,
        ddim_steps_gradient=10,
    )

    def batch_generator(x, y, z):
        """Wrap DifferentiableLDMGenerator for run_mcmc's list-of-momenta interface.
        Returns CPU tensors so batch_emd_loss (which runs on CPU) sees consistent devices."""
        if isinstance(x, (list, np.ndarray)):
            imgs = []
            for xi, yi, zi in zip(x, y, z):
                with torch.no_grad():
                    imgs.append(ldm_gen(xi, yi, zi).unsqueeze(0).cpu())
            return torch.cat(imgs, dim=0)
        with torch.no_grad():
            return ldm_gen(x, y, z).unsqueeze(0).cpu()

    from run_mcmc import run_mcmc, batch_emd_loss
    from helper_inference import convex_hull_initial_guess

    # Load events
    print(f"Loading {args.n_events} events from:\n  {args.dataset}\n")
    events = _load_events(args.dataset, args.n_events, args.event_offset)

    final_emds    = []
    all_final_mom = []
    all_truth_mom = []

    for ev_i, (raw_img, true_momentum) in enumerate(events):
        print(f"\n{'='*70}")
        print(f"Event {ev_i + 1}/{len(events)}")

        # Convex-hull initialization with pmag-based pz estimate
        hull_guess = convex_hull_initial_guess(raw_img, n_tracks=1, use_pmag_estimate=True)
        if hull_guess is not None:
            init_mom = hull_guess[0]
            px0, py0, pz0 = init_mom
            print(f"[hull] init: ({px0:.1f}, {py0:.1f}, {pz0:.1f})")
        else:
            init_mom = None
            print("[hull] failed — using grid search init")

        target_img = torch.tensor(raw_img, dtype=torch.float32)

        ev_data_dir = os.path.join(run_root, 'events', f'event_{ev_i:03d}', 'data_files')
        os.makedirs(ev_data_dir, exist_ok=True)

        img_path, dist_path, mom_path, explore_path, std_path = run_mcmc(
            generator       = batch_generator,
            dist_func       = batch_emd_loss,
            true_img        = target_img,
            batch_size      = args.batch_size,
            num_iters       = args.num_iters,
            momentum_std    = args.momentum_std,
            momentum_std_min= args.momentum_std_min,
            std_decay       = args.std_decay,
            explore_prob    = args.explore_prob,
            min_distance    = args.min_distance,
            initial_momentum= init_mom,
        )

        # Report best-seen state, not just final (exploration can worsen distance)
        best_idx  = int(np.argmin(dist_path))
        final_emd = float(dist_path[best_idx])
        final_mom = np.array(mom_path[best_idx], dtype=np.float32)
        truth_mom = np.array(true_momentum,      dtype=np.float32)

        final_emds.append(final_emd)
        all_final_mom.append(final_mom)
        all_truth_mom.append(truth_mom)

        np.save(os.path.join(ev_data_dir, 'dist_path.npy'), np.array(dist_path))
        np.save(os.path.join(ev_data_dir, 'mom_path.npy'),  np.array(mom_path))
        np.save(os.path.join(ev_data_dir, 'truth_mom.npy'), truth_mom)

        final_img_np = img_path[best_idx].squeeze().cpu().numpy()
        np.save(os.path.join(ev_data_dir, 'final_img.npy'), final_img_np)

    # Summary
    final_emds    = np.array(final_emds)
    final_mom_arr = np.array(all_final_mom, dtype=np.float32)
    truth_mom_arr = np.array(all_truth_mom, dtype=np.float32)

    print(f"\n{'='*70}")
    print(f"Run complete — {len(final_emds)} events")
    print(f"Final EMD   — mean={final_emds.mean():.4f}  median={np.median(final_emds):.4f}"
          f"  min={final_emds.min():.4f}  max={final_emds.max():.4f}")
    conv_pct = (final_emds < args.min_distance).mean() * 100
    print(f"Converged (< {args.min_distance}): {conv_pct:.1f}%")

    np.savez(
        os.path.join(summary_dir, 'summary.npz'),
        final_emds     = final_emds,
        final_momentum = final_mom_arr,
        truth_momentum = truth_mom_arr,
    )

    _save_emd_ranking(final_emds, summary_dir)
    _plot_loss_distribution(
        final_emds.tolist(), args.min_distance,
        out_path=os.path.join(summary_dir, 'plot_loss_distribution.png'),
        title=f'Final EMD Distribution (MCMC, {len(final_emds)} events)',
    )
    _plot_recovered_vs_truth(
        final_mom_arr, truth_mom_arr,
        out_path=os.path.join(summary_dir, 'plot_recovered_vs_truth.png'),
    )
    _plot_residual_histograms(
        final_mom_arr, truth_mom_arr,
        out_path=os.path.join(summary_dir, 'plot_residual_histograms.png'),
    )
    _plot_emd_vs_momentum(
        final_emds, truth_mom_arr,
        out_path=os.path.join(summary_dir, 'plot_emd_vs_momentum.png'),
    )

    print(f"\nSummary saved to {os.path.abspath(summary_dir)}/")
    elapsed = time.time() - t0
    h, rem = divmod(int(elapsed), 3600)
    m, s   = divmod(rem, 60)
    print(f"Total wall time: {h:02d}:{m:02d}:{s:02d}  ({elapsed:.1f} s)")


if __name__ == '__main__':
    main()
