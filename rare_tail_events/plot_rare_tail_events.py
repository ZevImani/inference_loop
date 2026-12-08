"""
Select events where each momentum component (px, py, pz) is within ±tolerance
of the specified target, then plot 1D histograms of track length and angle
using Proton64_Analysis.

With --ldm: counts matching real events then generates the same number using
the LDM with momenta sampled uniformly from the tolerance box.

Usage:
    python plot_rare_tail_events.py --target_mom 300 200 100 --tolerance 50 --dataset val
    python plot_rare_tail_events.py --target_mom 0 0 400 --tolerance 50 --dataset train --max_batches 100
    python plot_rare_tail_events.py --target_mom -185 300 -240 --ldm
"""

import argparse
import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Make Proton64_Analysis importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Proton64_Analysis'))
from single_proton64_analysis import analyse_event

# Dataset roots
DATASET_ROOTS = {
    'val':   '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val',
    'train': '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_train',
}
BATCHES_AVAILABLE = {'val': 200, 'train': 2000}


def parse_args():
    p = argparse.ArgumentParser(description='Rare tail event analysis')
    p.add_argument('--target_mom', type=float, nargs=3, default=[332.0, 230.0, -95.0],
                   metavar=('PX', 'PY', 'PZ'),
                   help='Target momentum components px py pz (MeV/c), default -185 300 -240')
    p.add_argument('--tolerance', type=float, default=50.0,
                   help='Selection window ± applied to each component (MeV/c), default 50')
    p.add_argument('--dataset', choices=['val', 'train'], default='val',
                   help='Which dataset to scan (val or train), default val')
    p.add_argument('--max_batches', type=int, default=None,
                   help='Limit number of batches to scan (default: all)')
    p.add_argument('--n_bins', type=int, default=30,
                   help='Number of histogram bins, default 30')
    p.add_argument('--outdir', type=str, default=None,
                   help='Output directory for plots (default: script directory)')
    p.add_argument('--ldm', action='store_true',
                   help='Generate LDM events instead of loading real simulation data')
    p.add_argument('--n_events', type=int, default=None,
                   help='Number of LDM events to generate (default: match real dataset count)')
    p.add_argument('--batch_size', type=int, default=32,
                   help='Number of images to generate per LDM batch (default 32)')
    return p.parse_args()


def count_dataset_matches(data_dir, n_batches, target_mom, tolerance):
    """Fast scan: count events in the momentum window without loading images."""
    target = np.array(target_mom)
    total = 0
    for batch_idx in range(n_batches):
        mom_path = os.path.join(data_dir, f'batch_mom_{batch_idx}.npy')
        if not os.path.exists(mom_path):
            continue
        moms = np.load(mom_path)  # (128, 3)
        total += int(np.sum(np.all(np.abs(moms - target) <= tolerance, axis=1)))
    return total


def scan_dataset(data_dir, n_batches, target_mom, tolerance):
    """Return (lengths, angles, sum_image, white_image) for events where each
    momentum component is within [target ± tolerance] MeV/c.

    sum_image   : sum of raw pixel values across all selected events (64, 64)
    white_image : count of events with a nonzero pixel at each location (64, 64)
    """
    target = np.array(target_mom)  # (3,)

    lengths     = []
    angles      = []
    sum_image   = np.zeros((64, 64), dtype=np.float64)
    white_image = np.zeros((64, 64), dtype=np.float64)
    n_scanned = 0
    n_selected = 0
    n_failed = 0

    for batch_idx in range(n_batches):
        img_path = os.path.join(data_dir, f'batch_{batch_idx}.npy')
        mom_path = os.path.join(data_dir, f'batch_mom_{batch_idx}.npy')

        if not os.path.exists(img_path) or not os.path.exists(mom_path):
            print(f'  [warn] batch {batch_idx} missing, skipping')
            continue

        imgs = np.load(img_path)   # (128, 64, 64)
        moms = np.load(mom_path)   # (128, 3)

        # Each component must be within ± tolerance of the target
        mask = np.all(np.abs(moms - target) <= tolerance, axis=1)  # (128,)
        selected_idxs = np.where(mask)[0]

        n_scanned += len(imgs)
        n_selected += len(selected_idxs)

        for i in selected_idxs:
            raw = imgs[i]
            event = raw.copy()  # analyse_event modifies in place
            length, width, rad_angle, dEdx, _ = analyse_event(None, event)

            if length is None:
                n_failed += 1
                continue

            lengths.append(length)
            angles.append(np.rad2deg(rad_angle))
            sum_image   += raw
            white_image += (raw > 0).astype(np.float64)

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == n_batches:
            print(f'  batch {batch_idx+1}/{n_batches}  |  '
                  f'scanned {n_scanned}  selected {n_selected}  '
                  f'analysed {len(lengths)}  failed {n_failed}')

    return np.array(lengths), np.array(angles), sum_image, white_image


def generate_ldm_events(n_events, target_mom, tolerance, batch_size=32):
    """Generate n_events images from the LDM with momenta sampled uniformly
    from [target ± tolerance] per component. Returns (lengths, angles,
    sum_image, white_image)."""
    import torch
    inference_dir = os.path.join(os.path.dirname(__file__), '..')
    sys.path.insert(0, inference_dir)
    sys.path.insert(0, os.path.join(inference_dir, '..', 'latent-diffusion'))

    from run_inference import load_ldm
    from helper_inference import DifferentiableLDMGenerator, BACKGROUND_THRESHOLD

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading LDM on {device}...')
    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=device, ddim_steps_standard=50)

    # Pre-sample all momenta uniformly from the window
    target = np.array(target_mom)
    rng = np.random.default_rng()
    sampled_moms = rng.uniform(target - tolerance, target + tolerance,
                               size=(n_events, 3)).astype(np.float32)

    # Latent shape from model
    diffusion = ldm.model.diffusion_model
    latent_shape = [diffusion.in_channels, diffusion.image_size, diffusion.image_size]

    lengths     = []
    angles      = []
    sum_image   = np.zeros((64, 64), dtype=np.float64)
    white_image = np.zeros((64, 64), dtype=np.float64)
    n_failed = 0
    n_done = 0

    print(f'Generating {n_events} LDM events in batches of {batch_size}...')
    with torch.no_grad():
        for batch_start in range(0, n_events, batch_size):
            batch_moms = sampled_moms[batch_start:batch_start + batch_size]  # (B, 3)
            B = len(batch_moms)

            mom_tensor = torch.tensor(batch_moms, dtype=torch.float32, device=device)
            mom_norm = mom_tensor / 500.0  # (B, 3)

            conditioning = ldm.get_learned_conditioning(mom_norm)  # (B, 3, n_embed)

            samples, _ = generator.sampler.sample(
                S=generator.ddim_steps_standard,
                conditioning=conditioning,
                batch_size=B,
                shape=latent_shape,
                verbose=False,
                eta=0.0,
            )

            decoded = ldm.decode_first_stage(samples)       # (B, 1, 64, 64)
            decoded = decoded.squeeze(1)                     # (B, 64, 64)
            decoded[decoded < BACKGROUND_THRESHOLD] = 0.0

            for img_tensor in decoded:
                raw = img_tensor.cpu().numpy()
                event = raw.copy()
                length, width, rad_angle, dEdx, _ = analyse_event(None, event)

                if length is None:
                    n_failed += 1
                else:
                    lengths.append(length)
                    angles.append(np.rad2deg(rad_angle))
                    sum_image   += raw
                    white_image += (raw > 0).astype(np.float64)

            n_done += B
            print(f'  {n_done}/{n_events}  analysed {len(lengths)}  failed {n_failed}')

    return np.array(lengths), np.array(angles), sum_image, white_image


def plot_image(image, title, out_path, cmap='hot', log_scale=False):
    fig, ax = plt.subplots()
    if log_scale:
        from matplotlib.colors import LogNorm
        im = ax.imshow(image, cmap=cmap, origin='upper',
                       norm=LogNorm(vmin=max(image.max() * 1e-4, 1e-6)))
    else:
        im = ax.imshow(image, cmap=cmap, origin='upper')
    plt.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  saved  {out_path}')


def plot_hit_count(image, title, out_path, cmap='hot'):
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(image, cmap=cmap, origin='upper')
    plt.colorbar(im, ax=ax, label='hit count')
    ys, xs = np.nonzero(image)
    for y, x in zip(ys, xs):
        count = int(image[y, x])
        ax.text(x, y, str(count), ha='center', va='center',
                fontsize=4, color='white')
    ax.set_title(title)
    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'  saved  {out_path}')


def plot_hist(values, xlabel, title, out_path, n_bins):
    fig, ax = plt.subplots()
    ax.hist(values, bins=n_bins, color='steelblue', histtype='step',
            density=False, linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Number of events')
    ax.set_title(title)
    ax.legend([f'N = {len(values)}'])
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  saved  {out_path}')


def save_plots(lengths, angles, sum_image, white_image, outdir, mom_label, source_label, n_bins):
    n = len(lengths)
    plot_image(
        sum_image,
        title=f'Aggregate Sum  {mom_label}  [{source_label}]  N={n}',
        out_path=os.path.join(outdir, 'plot_aggregate.png'),
        log_scale=True,
    )
    plot_image(
        np.clip(white_image, 0, 1),
        title=f'Whitened (any hit)  {mom_label}  [{source_label}]  N={n}',
        out_path=os.path.join(outdir, 'plot_whitened.png'),
        log_scale=False,
    )
    plot_hit_count(
        white_image,
        title=f'Hit Count per Pixel  {mom_label}  [{source_label}]  N={n}',
        out_path=os.path.join(outdir, 'plot_hit_count.png'),
    )
    plot_hist(
        lengths,
        xlabel='Length (pixels)',
        title=f'Track Length  {mom_label}  [{source_label}]',
        out_path=os.path.join(outdir, 'plot_length.png'),
        n_bins=n_bins,
    )
    plot_hist(
        angles,
        xlabel='Angle (degrees)',
        title=f'Track Angle  {mom_label}  [{source_label}]',
        out_path=os.path.join(outdir, 'plot_angle.png'),
        n_bins=n_bins,
    )


def main():
    args = parse_args()

    data_dir  = DATASET_ROOTS[args.dataset]
    n_batches = BATCHES_AVAILABLE[args.dataset]
    if args.max_batches is not None:
        n_batches = min(n_batches, args.max_batches)

    base_dir = args.outdir or os.path.dirname(os.path.abspath(__file__))

    px, py, pz = args.target_mom
    tol = args.tolerance
    tag = (f'{args.dataset}_px{int(px)}_py{int(py)}_pz{int(pz)}_pm{int(tol)}')
    mom_label = f'px={px}±{tol}, py={py}±{tol}, pz={pz}±{tol} MeV/c'

    print(f'Dataset : {args.dataset}  ({data_dir})')
    print(f'Batches : {n_batches}')
    print(f'Window  : px={px}±{tol}  py={py}±{tol}  pz={pz}±{tol}  MeV/c')

    if args.ldm:
        if args.n_events is not None:
            n_events = args.n_events
            print(f'Generating {n_events} LDM events (fixed by --n_events).')
        else:
            print('Counting real events to match...')
            n_events = count_dataset_matches(data_dir, n_batches, args.target_mom, tol)
            print(f'Found {n_events} matching real events — generating same number via LDM.')

        if n_events == 0:
            print('No matching events in dataset. Try a different target or tolerance.')
            sys.exit(1)

        lengths, angles, sum_image, white_image = generate_ldm_events(
            n_events, args.target_mom, tol, batch_size=args.batch_size)
        source_label = f'LDM ({args.dataset} count)'
        outdir = os.path.join(base_dir, 'plots', f'ldm_{tag}')
    else:
        lengths, angles, sum_image, white_image = scan_dataset(
            data_dir, n_batches, args.target_mom, tol)
        source_label = args.dataset
        outdir = os.path.join(base_dir, 'plots', tag)

    os.makedirs(outdir, exist_ok=True)

    if len(lengths) == 0:
        print('No events passed analysis. Try a different target or dataset.')
        sys.exit(1)

    print(f'\nFound {len(lengths)} events that passed analysis.')
    print(f'  Length  mean={lengths.mean():.2f}  std={lengths.std():.2f}  '
          f'min={lengths.min():.2f}  max={lengths.max():.2f} pixels')
    print(f'  Angle   mean={angles.mean():.2f}  std={angles.std():.2f}  '
          f'min={angles.min():.2f}  max={angles.max():.2f} deg')

    save_plots(lengths, angles, sum_image, white_image,
               outdir, mom_label, source_label, args.n_bins)


if __name__ == '__main__':
    main()
