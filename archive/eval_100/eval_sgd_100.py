"""
Evaluate projection-method inference on 1000 events.

Runs run_inference(dual_projection=True) on each event, accumulates:
  - loss at every step  → reports mean ± std per step
  - final recovered momentum → reports residuals vs truth

Results are saved incrementally so the run is restartable.
"""
import argparse
import os
import sys
import time
from typing import Tuple

from tqdm import tqdm

import numpy as np
import torch

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append('/n/home11/zimani/latent-diffusion')
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from helper_inference import DifferentiableLDMGenerator
from run_inference import run_inference, load_ldm, load_reco_model, reco_predict

# ── Paths ──────────────────────────────────────────────────────────────────────

DATA_DIR  = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz'

# ── Inference hyperparameters ──────────────────────────────────────────────────

INFER_KWARGS = dict(
    n_iterations        = 39,
    learning_rate       = 0.1,
    lr_min              = 0.001,
    gradient_clip       = 1.0,
    min_distance        = 0.05,
    optimizer_type      = 'SGD',
    avg_grad_batch_size = 32,
)

RESTART_THRESHOLD = 1.0   # 20 × min_distance; trigger a second random-init attempt

HERE        = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR    = os.path.join(HERE, 'eval_results')


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_dataset(n_events: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (xy_images [N,64,64], xz_images [N,64,64], momenta [N,3]).

    Files: batch_N.npy (xy), batch_xz_N.npy (xz), batch_mom_N.npy.
    """
    all_files = os.listdir(DATA_DIR)
    indices = sorted(
        int(f[len('batch_'):f.index('.npy')])
        for f in all_files
        if f.startswith('batch_') and not f.startswith('batch_xz_')
        and not f.startswith('batch_mom_') and f.endswith('.npy')
    )

    xy_list, xz_list, moms_list = [], [], []
    for idx in indices:
        xy_list.append(np.load(os.path.join(DATA_DIR, f'batch_{idx}.npy')))
        xz_list.append(np.load(os.path.join(DATA_DIR, f'batch_xz_{idx}.npy')))
        moms_list.append(np.load(os.path.join(DATA_DIR, f'batch_mom_{idx}.npy'))[:, :3])
        if sum(a.shape[0] for a in xy_list) >= n_events:
            break

    xy_images  = np.concatenate(xy_list,   axis=0)[:n_events]
    xz_images  = np.concatenate(xz_list,   axis=0)[:n_events]
    momenta    = np.concatenate(moms_list,  axis=0)[:n_events]
    return xy_images, xz_images, momenta


def random_init(rng: np.random.Generator) -> tuple:
    while True:
        p = rng.uniform(-300, 300, size=3)
        if 100 <= np.linalg.norm(p) <= 500:
            return tuple(p.tolist())


def print_summary(results: dict, n_iters: int) -> None:
    loss_mat  = results['loss_per_step']   # (N, n_iters+1)
    final_mom = results['final_momentum']  # (N, 3)
    truth_mom = results['truth_momentum']  # (N, 3)

    print("\n" + "=" * 70)
    print(f"SUMMARY  ({loss_mat.shape[0]} events, {n_iters} iterations)")
    print("=" * 70)

    mean_loss = loss_mat.mean(axis=0)
    std_loss  = loss_mat.std(axis=0)
    print("\nMean loss per step (step 0 = initial, step N = final):")
    header = f"{'Step':>6}  {'Mean loss':>12}  {'Std':>10}"
    print(header)
    print("-" * len(header))
    steps_to_show = list(range(0, n_iters + 1, max(1, n_iters // 10))) + [n_iters]
    for s in dict.fromkeys(steps_to_show):
        print(f"{s:>6}  {mean_loss[s]:>12.6f}  {std_loss[s]:>10.6f}")

    delta     = final_mom - truth_mom
    mag_final = np.linalg.norm(final_mom, axis=1)
    mag_truth = np.linalg.norm(truth_mom, axis=1)
    delta_mag = mag_final - mag_truth

    labels     = ['px', 'py', 'pz', '|p|']
    all_deltas = np.column_stack([delta, delta_mag])

    print("\nMomentum residuals (recovered − truth)  [MeV]:")
    print(f"{'':>6}  {'mean':>10}  {'std':>10}  {'MAE':>10}  {'RMS':>10}")
    print("-" * 52)
    for i, lbl in enumerate(labels):
        d = all_deltas[:, i]
        print(f"{lbl:>6}  {d.mean():>10.2f}  {d.std():>10.2f}  "
              f"{np.abs(d).mean():>10.2f}  {np.sqrt((d**2).mean()):>10.2f}")

    print("\nFinal-step loss:  "
          f"mean={mean_loss[-1]:.6f}  std={std_loss[-1]:.6f}  "
          f"median={np.median(loss_mat[:, -1]):.6f}")
    print("=" * 70)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--n_events', type=int,  default=100)
    parser.add_argument('--use_reco',   action='store_true',
                        help='Initialise with reco model (default: random)')
    parser.add_argument('--out', type=str,
                        default=os.path.join(EVAL_DIR, 'eval_proj_1000_results.npz'),
                        help='Output file for raw results')
    parser.add_argument('--resume', action='store_true',
                        help='Load existing --out and print summary only')
    args = parser.parse_args()

    n_events = args.n_events
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # ── Resume mode ───────────────────────────────────────────────────────
    if args.resume and os.path.exists(out_path):
        data = np.load(out_path)
        n_done = int(data['n_done'])
        results = {
            'loss_per_step':  data['loss_per_step'][:n_done],
            'final_momentum': data['final_momentum'][:n_done],
            'truth_momentum': data['truth_momentum'][:n_done],
        }
        print(f"Loaded {n_done} completed events from {out_path}")
        print_summary(results, INFER_KWARGS['n_iterations'])
        return

    # ── Setup ──────────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print(f"Loading {n_events} events...")
    xy_images, xz_images, momenta = load_dataset(n_events)
    print(f"  xy_images: {xy_images.shape},  xz_images: {xz_images.shape},  momenta: {momenta.shape}")
    print(f"  |p| range: {np.linalg.norm(momenta, axis=1).min():.1f} – {np.linalg.norm(momenta, axis=1).max():.1f} MeV")

    if args.use_reco:
        print("Loading reco model...")
        reco_model = load_reco_model(device)
    else:
        rng = np.random.default_rng()
    restart_rng = np.random.default_rng()  # separate seed for conditional restarts

    print("Loading LDM...")
    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=50,
        ddim_steps_gradient=10,
    )
    print("Models ready.\n")

    n_iters = INFER_KWARGS['n_iterations']
    n_cols  = n_iters + 1   # step 0 (initial) + n_iters steps

    # Pre-allocate or restore from checkpoint
    start_event    = 0
    loss_per_step  = np.full((n_events, n_cols), np.nan, dtype=np.float32)
    final_momentum = np.full((n_events, 3),      np.nan, dtype=np.float32)
    truth_momentum = momenta.astype(np.float32)
    truth_images   = (xy_images + xz_images).astype(np.float32)
    initial_images = np.zeros((n_events, 64, 64), dtype=np.float32)
    final_images   = np.zeros((n_events, 64, 64), dtype=np.float32)

    if os.path.exists(out_path):
        data   = np.load(out_path)
        n_done = int(data['n_done'])
        if n_done > 0:
            print(f"Resuming from event {n_done} (found existing {out_path})")
            loss_per_step[:n_done]  = data['loss_per_step'][:n_done]
            final_momentum[:n_done] = data['final_momentum'][:n_done]
            initial_images[:n_done] = data['initial_images'][:n_done]
            final_images[:n_done]   = data['final_images'][:n_done]
            start_event = n_done

    per_event_dir = os.path.join(EVAL_DIR, 'per_event')

    # ── Main loop ──────────────────────────────────────────────────────────
    t0 = time.time()
    pbar = tqdm(range(start_event, n_events), initial=start_event, total=n_events,
                desc='Inference', unit='ev')
    for i in pbar:
        xy_np = xy_images[i].astype(np.float32)
        xz_np = xz_images[i].astype(np.float32)

        if args.use_reco:
            init_mom = tuple(reco_predict(reco_model, xy_np, device))
        else:
            init_mom = random_init(rng)

        result = run_inference(
            target_img      = xy_np,
            true_momentum   = tuple(truth_momentum[i].tolist()),
            dual_projection = True,
            xz_img          = xz_np,
            initial_momenta = [init_mom],
            generator       = generator,
            output_dir      = per_event_dir,
            run_name        = f'event_{i:04d}',
            device          = device,
            verbose         = False,
            save_plots      = False,
            **INFER_KWARGS,
        )

        if result['best_loss'] > RESTART_THRESHOLD:
            restart_init = random_init(restart_rng)
            result2 = run_inference(
                target_img      = xy_np,
                true_momentum   = tuple(truth_momentum[i].tolist()),
                dual_projection = True,
                xz_img          = xz_np,
                initial_momenta = [restart_init],
                generator       = generator,
                output_dir      = per_event_dir,
                run_name        = f'event_{i:04d}_restart',
                device          = device,
                verbose         = False,
                save_plots      = False,
                **INFER_KWARGS,
            )
            if result2['best_loss'] < result['best_loss']:
                result = result2

        dist_path = result['dist_path']
        img_path  = result['img_path']

        n_recorded = len(dist_path)
        loss_per_step[i, :n_recorded] = dist_path
        if n_recorded < n_cols:
            loss_per_step[i, n_recorded:] = dist_path[-1]

        final_momentum[i] = list(result['best_mom'])

        initial_images[i] = img_path[0].numpy() if hasattr(img_path[0], 'numpy') else np.array(img_path[0])
        final_images[i]   = img_path[-1].numpy() if hasattr(img_path[-1], 'numpy') else np.array(img_path[-1])

        pbar.set_postfix(
            loss=f'{result["best_loss"]:.4f}',
            p_rec=f'{np.linalg.norm(result["best_mom"]):.0f}',
            p_true=f'{np.linalg.norm(truth_momentum[i]):.0f}',
        )

        if (i + 1) % 10 == 0 or (i + 1) == n_events:
            np.savez(
                out_path,
                loss_per_step  = loss_per_step,
                final_momentum = final_momentum,
                truth_momentum = truth_momentum,
                truth_images   = truth_images,
                initial_images = initial_images,
                final_images   = final_images,
                n_done         = i + 1,
            )

    print(f"\nAll {n_events} events done in {time.time()-t0:.1f}s")

    results = {
        'loss_per_step':  loss_per_step,
        'final_momentum': final_momentum,
        'truth_momentum': truth_momentum,
    }
    print_summary(results, n_iters)
    print(f"\nRaw results saved to {out_path}")

    sys.path.insert(0, HERE)
    from plot_eval_100 import (
        plot_loss_curve, plot_residual_histograms, plot_recovered_vs_truth,
        plot_loss_distribution, plot_loss_vs_mag_error, plot_loss_vs_momentum,
        plot_outlier_images, plot_momentum_differences,
    )
    print("\nGenerating plots...")
    plot_loss_curve(loss_per_step)
    plot_residual_histograms(final_momentum, truth_momentum)
    plot_recovered_vs_truth(final_momentum, truth_momentum)
    plot_loss_distribution(loss_per_step)
    plot_loss_vs_mag_error(loss_per_step, final_momentum, truth_momentum)
    plot_loss_vs_momentum(loss_per_step, truth_momentum)
    plot_outlier_images(loss_per_step, truth_images, initial_images, final_images, truth_momentum, final_momentum)
    plot_momentum_differences(final_momentum, truth_momentum)
    print("Plots saved.")


if __name__ == '__main__':
    main()
