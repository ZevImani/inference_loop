#!/usr/bin/env python3
"""
line_kinked_ldm_gen.py — LDM image generation for a single line-kinked track event.

Loads one event from the line_kinked dataset and runs two generation passes:

  Pass 1 (always):
      Generate --n_events images conditioned on the true momentum starting from
      pure Gaussian noise (standard LDM generation, 50 DDIM steps).

  Pass 2 (when --renoise > 0):
      Encode the true image to latent space, noise it to
          t_renoise = renoise × (T_max − 1)
      then run DDIM from that noised latent instead of pure noise.
      Mirrors the --renoise flag semantics from run_test.py.

Both passes produce the same five plots as plot_rare_tail_events.py plus a
plot of the true source event:
    plot_true_image.png
    plot_aggregate.png
    plot_whitened.png
    plot_hit_count.png
    plot_length.png
    plot_angle.png

Output directories:
    <outdir>/plots/event_<idx>_pure/
    <outdir>/plots/event_<idx>_renoise_<frac>/   (only when --renoise > 0)

Usage:
    python line_kinked_ldm_gen.py --event_idx 0
    python line_kinked_ldm_gen.py --event_idx 3 --renoise 0.5
    python line_kinked_ldm_gen.py --event_idx 0 --n_events 256 --renoise 0.3
    python line_kinked_ldm_gen.py --event_idx 5 --renoise 0.8 --ddim_steps 30
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.join(SCRIPT_DIR, '..')

sys.path.insert(0, INFERENCE_DIR)
sys.path.append('/n/home11/zimani/latent-diffusion')
sys.path.insert(0, os.path.join(INFERENCE_DIR, 'Proton64_Analysis'))

from run_inference import load_ldm
from helper_inference import DifferentiableLDMGenerator, BACKGROUND_THRESHOLD
from single_proton64_analysis import analyse_event

DEFAULT_DATASET = os.path.join(
    INFERENCE_DIR, 'datasets', 'kinked_tracks', 'kinked_tracks_top64.npz'
)


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='LDM generation for a single line-kinked track event',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--event_idx', type=int, default=0,
                   help='Index of the event to load from the dataset')
    p.add_argument('--dataset_path', type=str, default=DEFAULT_DATASET,
                   help='Path to the line_kinked .npz dataset')
    p.add_argument('--n_events', type=int, default=512,
                   help='Number of LDM images to generate per pass')
    p.add_argument('--batch_size', type=int, default=32,
                   help='Images per LDM forward pass')
    p.add_argument('--n_bins', type=int, default=30,
                   help='Number of histogram bins')
    p.add_argument('--outdir', type=str, default=None,
                   help='Base output directory (default: same directory as this script)')
    p.add_argument('--renoise', type=float, default=0.0,
                   help='Renoise fraction [0, 1]: encode the true image to latent, '
                        'noise it to t = renoise × (T_max − 1), and start DDIM from '
                        'there instead of pure Gaussian noise.  '
                        '0 (default) = disabled (pure-noise pass only).')
    p.add_argument('--ddim_steps', type=int, default=50,
                   help='DDIM denoising steps used in the renoise pass')
    p.add_argument('--skip_pure', action='store_true', default=False,
                   help='Skip Pass 1 (pure Gaussian noise); requires --renoise > 0')
    return p.parse_args()


# ── Data loading ───────────────────────────────────────────────────────────────

def load_event(dataset_path, event_idx):
    """Return (image [64,64], momentum tuple) for one event in the line_kinked dataset."""
    data    = np.load(dataset_path)
    imgs    = data['images']    # (N, 64, 64)
    moms    = data['momenta']   # (N, 3)  MeV/c
    n_total = len(imgs)
    if event_idx >= n_total:
        raise IndexError(f'event_idx={event_idx} out of range (dataset size={n_total})')
    img = imgs[event_idx].astype(np.float32)
    mom = tuple(float(v) for v in moms[event_idx])
    print(f'Loaded event {event_idx}/{n_total - 1}: '
          f'px={mom[0]:.1f}  py={mom[1]:.1f}  pz={mom[2]:.1f}  MeV/c')
    return img, mom


# ── Track analysis ─────────────────────────────────────────────────────────────

def analyse_images(images):
    """Run analyse_event on each image; return (lengths, angles, sum_image, white_image)."""
    lengths     = []
    angles      = []
    sum_image   = np.zeros((64, 64), dtype=np.float64)
    white_image = np.zeros((64, 64), dtype=np.float64)
    n_failed    = 0

    for raw in images:
        event = raw.copy()
        length, _, rad_angle, _, _ = analyse_event(None, event)
        if length is None:
            n_failed += 1
            continue
        lengths.append(length)
        angles.append(np.rad2deg(rad_angle))
        sum_image   += raw
        white_image += (raw > 0).astype(np.float64)

    if n_failed:
        print(f'  [warn] {n_failed}/{len(images)} images failed analyse_event')
    return np.array(lengths), np.array(angles), sum_image, white_image


# ── LDM generation ─────────────────────────────────────────────────────────────

def _latent_shape(ldm):
    d = ldm.model.diffusion_model
    return [d.in_channels, d.image_size, d.image_size]


@torch.no_grad()
def generate_pure(ldm, generator, true_mom, n_events, batch_size, device):
    """Generate n_events images from pure Gaussian noise conditioned on true_mom."""
    shape    = _latent_shape(ldm)
    mom_norm = (torch.tensor(true_mom, dtype=torch.float32, device=device)
                .unsqueeze(0) / 500.0)               # [1, 3]
    cond1    = ldm.get_learned_conditioning(mom_norm) # [1, seq, embed]

    images = []
    n_done = 0
    print(f'Generating {n_events} pure-noise images (batch_size={batch_size}, '
          f'ddim_steps={generator.ddim_steps_standard})...')
    while n_done < n_events:
        B    = min(batch_size, n_events - n_done)
        cond = cond1.expand(B, *cond1.shape[1:])
        samples, _ = generator.sampler.sample(
            S=generator.ddim_steps_standard,
            conditioning=cond,
            batch_size=B,
            shape=shape,
            verbose=False,
            eta=0.0,
        )
        decoded = ldm.decode_first_stage(samples).squeeze(1)  # [B, 64, 64]
        decoded[decoded < BACKGROUND_THRESHOLD] = 0.0
        images.extend(decoded.cpu().numpy())
        n_done += B
        print(f'  {n_done}/{n_events}')
    return images


@torch.no_grad()
def _ddim_loop(ldm, z, t_start, cond_in, ddim_steps, device):
    """DDIM denoising from timestep t_start down to 0. Returns decoded [B, 64, 64]."""
    timesteps = torch.linspace(t_start, 0, ddim_steps, dtype=torch.long, device=device)

    for i, t in enumerate(timesteps):
        t_batch    = t.unsqueeze(0).expand(z.shape[0])
        noise_pred = ldm.apply_model(z, t_batch, cond_in)

        if i < len(timesteps) - 1:
            t_next       = timesteps[i + 1]
            alpha_t      = ldm.alphas_cumprod[t]
            alpha_t_next = ldm.alphas_cumprod[t_next]
            pred_x0 = (z - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
            dir_xt  = (1 - alpha_t_next).sqrt() * noise_pred
            z       = alpha_t_next.sqrt() * pred_x0 + dir_xt

    decoded = ldm.decode_first_stage(z).squeeze(1)  # [B, 64, 64]
    decoded[decoded < BACKGROUND_THRESHOLD] = 0.0
    return decoded


@torch.no_grad()
def generate_renoised(ldm, true_img, true_mom, renoise_frac,
                       n_events, batch_size, ddim_steps, device):
    """Generate n_events images starting from true_img noised to t_renoise."""
    T_max     = ldm.num_timesteps
    t_renoise = max(1, int(renoise_frac * (T_max - 1)))
    print(f'[renoise] frac={renoise_frac:.3f}  t_renoise={t_renoise}/{T_max - 1}')

    shape = _latent_shape(ldm)

    # Encode true image → clean latent
    img_t   = (torch.tensor(true_img, dtype=torch.float32, device=device)
               .unsqueeze(0).unsqueeze(0))                                  # [1, 1, 64, 64]
    z_clean = ldm.get_first_stage_encoding(ldm.encode_first_stage(img_t))  # [1, C, H, W]

    mom_norm = (torch.tensor(true_mom, dtype=torch.float32, device=device)
                .unsqueeze(0) / 500.0)
    cond1    = ldm.get_learned_conditioning(mom_norm)  # [1, seq, embed]

    alpha_t = ldm.alphas_cumprod[t_renoise]

    images = []
    n_done = 0
    print(f'Generating {n_events} renoised images '
          f'(batch_size={batch_size}, ddim_steps={ddim_steps})...')
    while n_done < n_events:
        B    = min(batch_size, n_events - n_done)
        cond = cond1.expand(B, *cond1.shape[1:])

        # Noise z_clean independently for each sample in the batch
        noise   = torch.randn([B] + shape, device=device)
        z_start = (alpha_t.sqrt() * z_clean.expand(B, -1, -1, -1)
                   + (1 - alpha_t).sqrt() * noise)

        decoded = _ddim_loop(ldm, z_start, t_renoise, cond, ddim_steps, device)
        images.extend(decoded.cpu().numpy())
        n_done += B
        print(f'  {n_done}/{n_events}')
    return images


# ── Plotting (same style as plot_rare_tail_events.py) ─────────────────────────

def plot_true_image(true_img, mom_label, out_path):
    fig, ax = plt.subplots()
    im = ax.imshow(true_img, cmap='hot', origin='upper')
    plt.colorbar(im, ax=ax, label='energy deposit')
    ax.set_title(f'True event  {mom_label}')
    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  saved  {out_path}')


def plot_image(image, title, out_path, cmap='hot', log_scale=False):
    fig, ax = plt.subplots()
    if log_scale:
        from matplotlib.colors import LogNorm
        vmin = max(image.max() * 1e-4, 1e-6)
        im   = ax.imshow(image, cmap=cmap, origin='upper', norm=LogNorm(vmin=vmin))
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
        ax.text(x, y, str(int(image[y, x])), ha='center', va='center',
                fontsize=4, color='white')
    ax.set_title(title)
    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'  saved  {out_path}')


def plot_hist(values, xlabel, title, out_path, n_bins, vline=None, vline_label=None):
    fig, ax = plt.subplots()
    ax.hist(values, bins=n_bins, color='steelblue', histtype='step',
            density=False, linewidth=1.5, label=f'N = {len(values)}')
    if vline is not None:
        ax.axvline(vline, color='red', linestyle='--', linewidth=1.5,
                   label=vline_label or f'{vline:.2f}')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Number of events')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  saved  {out_path}')


def save_plots(lengths, angles, sum_image, white_image,
               outdir, mom_label, source_label, n_bins, true_angle=None):
    np.save(os.path.join(outdir, 'angles.npy'), angles)
    if true_angle is not None:
        np.save(os.path.join(outdir, 'true_angle.npy'), np.array(true_angle))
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
        vline=true_angle,
        vline_label=f'true event ({true_angle:.2f}°)' if true_angle is not None else None,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    true_img, true_mom = load_event(args.dataset_path, args.event_idx)
    px, py, pz = true_mom
    mom_label  = f'px={px:.1f}, py={py:.1f}, pz={pz:.1f} MeV/c'
    base_dir   = args.outdir or SCRIPT_DIR

    # Measure the true event's track angle for reference lines on angle plots
    _, _, true_rad_angle, _, _ = analyse_event(None, true_img.copy())
    true_angle = np.rad2deg(true_rad_angle) if true_rad_angle is not None else None
    if true_angle is not None:
        print(f'True event angle: {true_angle:.2f} deg')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    ldm       = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=str(device), ddim_steps_standard=50)

    # ── Pass 1: pure Gaussian noise ──────────────────────────────────────────
    if args.skip_pure:
        print('\n=== Pass 1 skipped (--skip_pure) ===')
    else:
        pure_outdir = os.path.join(base_dir, 'plots', f'kinked_{args.event_idx}_pure')
        os.makedirs(pure_outdir, exist_ok=True)

        plot_true_image(true_img, mom_label,
                        os.path.join(pure_outdir, 'plot_true_image.png'))

        print(f'\n=== Pass 1: pure LDM generation ({args.n_events} images) ===')
        images_pure = generate_pure(
            ldm, generator, true_mom, args.n_events, args.batch_size, device
        )
        lengths, angles, sum_img, white_img = analyse_images(images_pure)
        print(f'Analysed {len(lengths)}/{args.n_events} images successfully.')
        if len(lengths) > 0:
            save_plots(lengths, angles, sum_img, white_img,
                       pure_outdir, mom_label, 'LDM pure', args.n_bins,
                       true_angle=true_angle)
            print(f'  Length: mean={lengths.mean():.2f}  std={lengths.std():.2f}  '
                  f'[{lengths.min():.2f}, {lengths.max():.2f}] px')
            print(f'  Angle:  mean={angles.mean():.2f}  std={angles.std():.2f}  '
                  f'[{angles.min():.2f}, {angles.max():.2f}] deg')
        else:
            print('[warn] no images passed analysis — no plots saved for pure pass')

    # ── Pass 2: renoised from true image ─────────────────────────────────────
    if args.renoise > 0.0:
        tag            = f'{args.renoise:.2f}'.replace('.', 'p')
        renoise_outdir = os.path.join(
            base_dir, 'plots', f'kinked_{args.event_idx}_renoise_{tag}'
        )
        os.makedirs(renoise_outdir, exist_ok=True)

        plot_true_image(true_img, mom_label,
                        os.path.join(renoise_outdir, 'plot_true_image.png'))

        print(f'\n=== Pass 2: renoised LDM generation '
              f'(renoise={args.renoise:.2f}, {args.n_events} images) ===')
        images_renoised = generate_renoised(
            ldm, true_img, true_mom, args.renoise,
            args.n_events, args.batch_size, args.ddim_steps, device,
        )
        lengths, angles, sum_img, white_img = analyse_images(images_renoised)
        print(f'Analysed {len(lengths)}/{args.n_events} images successfully.')
        if len(lengths) > 0:
            save_plots(lengths, angles, sum_img, white_img,
                       renoise_outdir, mom_label,
                       f'LDM renoise={args.renoise:.2f}', args.n_bins,
                       true_angle=true_angle)
            print(f'  Length: mean={lengths.mean():.2f}  std={lengths.std():.2f}  '
                  f'[{lengths.min():.2f}, {lengths.max():.2f}] px')
            print(f'  Angle:  mean={angles.mean():.2f}  std={angles.std():.2f}  '
                  f'[{angles.min():.2f}, {angles.max():.2f}] deg')
        else:
            print('[warn] no images passed analysis — no plots saved for renoise pass')

    print('\nDone.')


if __name__ == '__main__':
    main()
