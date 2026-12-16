#!/usr/bin/env python3
"""
LDM check before inference: does a particle's LDM generate the right images at the right
momenta, and does the image loss have its minimum near the true momentum? Written for the
first photon LDM; works for any particle with a models.<particle> entry in configs/paths.yaml.
Run the electron LDM through it as the reference (its inference is known to work on direction
and to be weak on |p|).

  A. Fidelity at matched momenta. One fresh full-DDIM sample (ddim_steps_standard, the same
     sampler as `--plot_only` renders, not the inference chain) per val event, at that event's
     true momentum. Compares real vs generated, event-matched:
       deposited fraction  Σ pixels / |p| (a wrong momentum normalisation shows up here first)
       lit pixels, extent (max radius of pixels > 0.05 MeV from the image centre),
       energy within 2 px of the vertex, fraction of near-empty images (Σ < 0.1 |p|),
       and the initial-guess direction error on real vs generated images (does the LDM put the
       shower where the momentum points?). KS distance and medians for each.
  B. Loss landscape on the inference path (ddim_steps_gradient steps, B samples per point, the same
     noise at every point of one event). Per event, mean and best-of-B loss at:
       |p| × {0.5 … 1.5} along the true direction, the direction rotated by 10/20/40°,
       and the initial guess. Losses: SW1 and suw1 at λ = 3 and 10.
     Reported: where the |p| scan's minimum sits (it should be at 1), and how often the truth
     scores lower than the initial guess. If the minimum sits away from 1, the fit can't recover |p|
     whatever the optimizer does (the electron finding of 2026-11-04 / ROADMAP P7b).
  C. One gradient step at the initial guess: finite, non-zero dL/dp, and the time per step, which
     sizes the inference sweeps.

Outputs in studies/study_plots/ldm_check/<particle>[_<ckpt tag>]/:
  ldm_check.txt                   all numbers above
  plot_ldm_check_samples.png      real vs generated images at the true momentum
  plot_ldm_check_observables.png  real vs generated distributions (part A)
  plot_ldm_check_scan.png         normalised loss vs |p| scale and vs rotation (part B)

Needs a GPU (~5–10 min on an A100 MIG slice at the defaults):
  python studies/study_scripts/ldm_check.py --particle photon
  python studies/study_scripts/ldm_check.py --particle photon --ckpt <other.ckpt> --tag ep100
  python studies/study_scripts/ldm_check.py --particle electron       # reference
"""
import argparse
import functools
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import ks_2samp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'studies'))
from protoninfer import DifferentiableLDMGenerator, load_ldm  # noqa: E402
from protoninfer.initial_guess import convex_hull_initial_guess, vertex_initial_guess  # noqa: E402
from protoninfer.losses import batch_loss, get_loss_fn  # noqa: E402
from protoninfer.particles import get_particle  # noqa: E402
from protoninfer.paths import load_paths, model_paths, resolve_path  # noqa: E402
from common.datasets import load_single_track_events  # noqa: E402

DATASET_KEYS = {'proton': 'val', 'electron': 'electron_val', 'photon': 'photon_val'}
PMAG_SCALES = [0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5]
ROTATIONS = [10, 20, 40]
CENTRE = 31.5
ROWS, COLS = np.mgrid[0:64, 0:64].astype(np.float32)
RAD = np.hypot(ROWS - CENTRE, COLS - CENTRE)


def get_losses():
    suw1 = get_loss_fn('sliced_uw1')
    return {'sw': get_loss_fn('sw'),
            'suw1_l3': functools.partial(suw1, lam=3.0),
            'suw1_l10': functools.partial(suw1, lam=10.0)}


# ── Helpers ───────────────────────────────────────────────────────────────────

def initial_guess(img, particle, xz=None):
    """The particle's default single-track guess (vertex if calibrated, else hull), or None."""
    if particle.vertex_guess is not None:
        g = vertex_initial_guess(img, xz_img=xz, particle=particle)
    else:
        g = convex_hull_initial_guess(img, n_tracks=1, use_pmag_estimate=True, particle=particle)
    return None if g is None else np.asarray(g[0], float)


def angle_deg(a, b, fold_pz=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if fold_pz:
        a, b = a * [1, 1, 0] + np.abs(a) * [0, 0, 1], b * [1, 1, 0] + np.abs(b) * [0, 0, 1]
    c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def rotate(p, deg, rng):
    """p rotated by `deg` about a random axis perpendicular to it (|p| kept)."""
    p = np.asarray(p, float)
    u = p / np.linalg.norm(p)
    w = rng.normal(size=3)
    w -= w.dot(u) * u
    w /= np.linalg.norm(w)
    t = np.deg2rad(deg)
    return np.linalg.norm(p) * (np.cos(t) * u + np.sin(t) * w)


def observables(imgs, moms):
    """(N, ·) per-image observables used in part A."""
    pmag = np.linalg.norm(moms, axis=1)
    tot = imgs.sum((1, 2))
    lit = imgs > 0.05
    return {
        'deposited fraction  Σ/|p|': tot / pmag,
        'lit pixels (> 0)': (imgs > 0).sum((1, 2)).astype(float),
        'extent (px, > 0.05 MeV)': np.where(lit, RAD, 0).max((1, 2)),
        'energy within 2 px of centre (MeV)': (imgs * (RAD < 2)).sum((1, 2)),
    }


@torch.no_grad()
def full_ddim(gen, moms, chunk):
    """One fresh full-DDIM sample per momentum (same sampler and pixel cut as gen._generate_standard)."""
    model, out = gen.model, []
    shape = [model.model.diffusion_model.in_channels, model.model.diffusion_model.image_size,
             model.model.diffusion_model.image_size]
    for i in range(0, len(moms), chunk):
        m = torch.tensor(moms[i:i + chunk], dtype=torch.float32, device=gen.device) / gen.particle.mom_scale
        cond = model.get_learned_conditioning(m)
        z, _ = gen.sampler.sample(S=gen.ddim_steps_standard, conditioning=cond, batch_size=len(m),
                                  shape=shape, verbose=False, eta=0.0)
        x = model.decode_first_stage(z)[:, 0]
        x[x < gen.particle.pixel_threshold] = 0.0
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def path_losses(gen, target, p, batch, seed, losses):
    """{loss: (mean, min)} over `batch` inference-path samples at momentum p (fixed seed)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        # requires_grad tensors select the gradient (inference) path; no_grad skips building the graph
        mom = [torch.tensor(float(v), device=gen.device, requires_grad=True) for v in p]
        imgs = gen(*mom, batch_size=batch)
        t = torch.as_tensor(target, device=gen.device)
        res = {}
        for name, fn in losses.items():
            v = batch_loss(fn, imgs, t)
            res[name] = (v.mean().item(), v.min().item())
    return res


# ── Parts ─────────────────────────────────────────────────────────────────────

def part_a(gen, particle, imgs, moms, chunk, log):
    t0 = time.time()
    gen_imgs = full_ddim(gen, moms, chunk)
    log(f"A. Fidelity at matched momenta: {len(imgs)} events, one full-DDIM sample each "
        f"({gen.ddim_steps_standard} steps, {time.time() - t0:.0f} s)")
    o_real, o_gen = observables(imgs, moms), observables(gen_imgs, moms)
    log(f"   {'observable':<36} {'real median':>12} {'gen median':>11} {'gen/real':>9} {'KS D':>7} {'KS p':>9}")
    for k in o_real:
        r, g = o_real[k], o_gen[k]
        ks = ks_2samp(r, g)
        log(f"   {k:<36} {np.median(r):12.3f} {np.median(g):11.3f} {np.median(g) / max(np.median(r), 1e-9):9.3f} "
            f"{ks.statistic:7.3f} {ks.pvalue:9.2g}")
    fr, fg = o_real['deposited fraction  Σ/|p|'], o_gen['deposited fraction  Σ/|p|']
    log(f"   near-empty (Σ < 0.1|p|): real {np.mean(fr < 0.1):.1%}, generated {np.mean(fg < 0.1):.1%}")
    r = np.corrcoef(fr, fg)[0, 1]
    log(f"   event-matched corr of deposited fraction (real vs gen at the same p): {r:.3f}")
    pm = np.linalg.norm(moms, axis=1)
    for lo, hi in ((0, 40), (40, 70), (70, 1e9)):
        m = (pm >= lo) & (pm < hi)
        if m.any():
            log(f"     |p| {lo:>3}–{min(hi, 999):<3}: Σ/|p| real {np.median(fr[m]):.3f}, gen {np.median(fg[m]):.3f} "
                f"({m.sum()} events)")

    # Direction: the initial guess applied to real and to generated images, scored against the truth
    err_r, err_g = [], []
    for ir, ig, p in zip(imgs, gen_imgs, moms):
        gr, gg = initial_guess(ir, particle), initial_guess(ig, particle)
        err_r.append(angle_deg(gr[:2], p[:2]) if gr is not None else np.nan)
        err_g.append(angle_deg(gg[:2], p[:2]) if gg is not None else np.nan)
    err_r, err_g = np.array(err_r), np.array(err_g)
    log(f"   initial-guess xy direction error (median / 68% / <15°): real {np.nanmedian(err_r):.2f}° / "
        f"{np.nanpercentile(err_r, 68):.2f}° / {np.nanmean(err_r < 15):.1%}; generated {np.nanmedian(err_g):.2f}° / "
        f"{np.nanpercentile(err_g, 68):.2f}° / {np.nanmean(err_g < 15):.1%}")
    log("   (generated ≈ real means the LDM puts the shower where the momentum points)\n")
    return gen_imgs, o_real, o_gen, err_r, err_g


def part_b(gen, particle, imgs, moms, batch, log):
    losses = get_losses()
    rng = np.random.default_rng(1)
    t0 = time.time()
    scan = {k: np.full((len(imgs), len(PMAG_SCALES), 2), np.nan) for k in losses}
    rot = {k: np.full((len(imgs), len(ROTATIONS), 2), np.nan) for k in losses}
    guess = {k: np.full((len(imgs), 2), np.nan) for k in losses}
    for i, (img, p) in enumerate(zip(imgs, moms)):
        seed = 1000 * i     # the same noise at every point of this event (common random numbers)
        for j, s in enumerate(PMAG_SCALES):
            for k, v in path_losses(gen, img, p * s, batch, seed, losses).items():
                scan[k][i, j] = v
        for j, d in enumerate(ROTATIONS):
            for k, v in path_losses(gen, img, rotate(p, d, rng), batch, seed, losses).items():
                rot[k][i, j] = v
        g = initial_guess(img, particle)
        if g is not None:
            for k, v in path_losses(gen, img, g, batch, seed, losses).items():
                guess[k][i] = v
    log(f"B. Loss landscape on the inference path: {len(imgs)} events, {batch} samples per point, "
        f"{gen.ddim_steps_gradient} DDIM steps ({time.time() - t0:.0f} s)")
    i1 = PMAG_SCALES.index(1.0)
    for k in losses:
        for col, stat in ((0, 'mean'), (1, 'best')):
            L = scan[k][:, :, col]
            norm = L / L[:, i1:i1 + 1]
            amin = np.array(PMAG_SCALES)[np.argmin(L, axis=1)]
            Lr = rot[k][:, :, col] / L[:, i1:i1 + 1]
            has_guess = np.isfinite(guess[k][:, col])
            gwin = np.mean(L[has_guess, i1] < guess[k][has_guess, col]) if has_guess.any() else np.nan
            log(f"   {k:<9} {stat:<4} |p| scan, median L(s)/L(1): "
                + ' '.join(f"{s:g}:{v:.2f}" for s, v in zip(PMAG_SCALES, np.median(norm, 0))))
            log(f"   {'':<14} argmin of the scan at s = 1: {np.mean(amin == 1.0):.0%}, within 0.875–1.25: "
                f"{np.mean((amin >= 0.875) & (amin <= 1.25)):.0%}, median argmin {np.median(amin):g}")
            log(f"   {'':<14} rotation, median L/L(truth): "
                + ' '.join(f"{d}°:{v:.2f}" for d, v in zip(ROTATIONS, np.median(Lr, 0)))
                + f";  L(truth) < L(initial guess) in {gwin:.0%} of events")
    log("   (the minimum should sit at s = 1 and rotations should cost; SW1 normalises the total energy\n"
        "    away, so a flat SW |p| scan with a sloped suw1 scan is expected)\n")
    return scan, rot, guess


def part_c(gen, particle, imgs, moms, batch, log):
    loss = get_losses()['suw1_l10']
    times, grads = [], []
    for img, p in zip(imgs[:4], moms[:4]):
        g = initial_guess(img, particle)
        g = p * 0.8 if g is None else g
        mom = [torch.tensor(float(v) / gen.particle.mom_scale, device=gen.device, requires_grad=True) for v in g]
        torch.cuda.synchronize()
        t0 = time.time()
        out = gen(*[m * gen.particle.mom_scale for m in mom], batch_size=batch)
        L = batch_loss(loss, out, torch.as_tensor(img, device=gen.device)).mean()
        L.backward()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        grads.append([m.grad.item() if m.grad is not None else np.nan for m in mom])
    grads = np.array(grads)
    ok = np.isfinite(grads).all() and (np.abs(grads).sum(1) > 0).all()
    log(f"C. Gradient at the initial guess (suw1 λ=10, {batch} samples, no renoise): "
        f"{'finite and non-zero' if ok else 'PROBLEM: zero or non-finite'}")
    log(f"   dL/d(p/mom_scale) per event: {np.round(grads, 4).tolist()}")
    log(f"   time per forward + backward: {np.median(times[1:] if len(times) > 1 else times):.2f} s "
        f"(first call {times[0]:.2f} s; inference with renoise is faster per step, see FINDINGS §6)\n")


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_samples(imgs, gen_imgs, moms, path, n=8):
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for i in range(n):
        vmax = max(imgs[i].max(), 0.05)
        for ax, im, lbl in ((axes[0, i], imgs[i], f'|p|={np.linalg.norm(moms[i]):.0f}'),
                            (axes[1, i], gen_imgs[i], f'Σ {gen_imgs[i].sum():.0f} / {imgs[i].sum():.0f}')):
            ax.imshow(np.where(im > 0, im, np.nan), cmap='viridis', norm=LogNorm(vmin=5e-3, vmax=vmax))
            ax.set_title(lbl, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel('real', fontsize=10)
    axes[1, 0].set_ylabel('LDM @ truth', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_observables(o_real, o_gen, err_r, err_g, particle, path):
    keys = list(o_real)
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(4 * (len(keys) + 1), 3.4))
    for ax, k in zip(axes, keys):
        bins = np.histogram_bin_edges(np.concatenate([o_real[k], o_gen[k]]), 40)
        ax.hist(o_real[k], bins, histtype='step', lw=2, color='#222222', label='real')
        ax.hist(o_gen[k], bins, histtype='step', lw=2, color='#2a78d6', label='generated')
        ax.set_xlabel(k)
    bins = np.linspace(0, 60, 41)
    axes[-1].hist(np.clip(err_r, 0, 60), bins, histtype='step', lw=2, color='#222222', label='real')
    axes[-1].hist(np.clip(err_g, 0, 60), bins, histtype='step', lw=2, color='#2a78d6', label='generated')
    axes[-1].set_xlabel('initial-guess xy direction error (°, clipped at 60)')
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.6)
    fig.suptitle(f'{particle.name}: real vs LDM at the true momentum (event-matched)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_scan(scan, rot, particle, path):
    colors = {'sw': '#eb6834', 'suw1_l3': '#1baf7a', 'suw1_l10': '#2a78d6'}
    i1 = PMAG_SCALES.index(1.0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for row, (col, stat) in enumerate(((0, 'mean of batch'), (1, 'best of batch'))):
        for k, c in colors.items():
            L = scan[k][:, :, col]
            n = L / L[:, i1:i1 + 1]
            q = np.percentile(n, [25, 50, 75], axis=0)
            axes[row, 0].plot(PMAG_SCALES, q[1], 'o-', color=c, lw=2, label=k)
            axes[row, 0].fill_between(PMAG_SCALES, q[0], q[2], color=c, alpha=0.15)
            Lr = np.column_stack([np.ones(len(L)), rot[k][:, :, col] / L[:, i1:i1 + 1]])
            q = np.percentile(Lr, [25, 50, 75], axis=0)
            axes[row, 1].plot([0] + ROTATIONS, q[1], 'o-', color=c, lw=2, label=k)
            axes[row, 1].fill_between([0] + ROTATIONS, q[0], q[2], color=c, alpha=0.15)
        axes[row, 0].axvline(1, color='k', lw=0.8, ls=':')
        axes[row, 0].set_xlabel('|p| / |p_true| (true direction)')
        axes[row, 1].set_xlabel('rotation from the true direction (°)')
        for ax in axes[row]:
            ax.axhline(1, color='k', lw=0.8, ls=':')
            ax.set_ylabel(f'loss / loss at truth ({stat})')
            ax.grid(alpha=0.25, lw=0.6)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f'{particle.name}: loss on the inference path around the true momentum (median, IQR)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--particle', default='photon', choices=list(DATASET_KEYS))
    ap.add_argument('--ckpt', default=None, help='LDM checkpoint (default: models.<particle> in paths.yaml)')
    ap.add_argument('--tag', default=None, help='suffix for the output folder, e.g. the checkpoint epoch')
    ap.add_argument('--n_fidelity', type=int, default=512, help='events for part A')
    ap.add_argument('--n_scan', type=int, default=16, help='events for part B; 0 skips parts B and C')
    ap.add_argument('--batch', type=int, default=32, help='inference-path samples per point (part B, C)')
    ap.add_argument('--chunk', type=int, default=128, help='full-DDIM batch size (part A)')
    ap.add_argument('--event_offset', type=int, default=0)
    ap.add_argument('--save_images', action='store_true',
                    help='also write every generated image and its momentum to ldm_images.npz, so more observables '
                         'can be computed later without a GPU')
    args = ap.parse_args()

    particle = get_particle(args.particle)
    out_dir = os.path.join(REPO_ROOT, 'studies', 'study_plots', 'ldm_check',
                           particle.name + (f'_{args.tag}' if args.tag else ''))
    os.makedirs(out_dir, exist_ok=True)
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    cfg_path, ckpt = model_paths(particle.name)
    ckpt = args.ckpt or resolve_path(ckpt)
    log(f"LDM check: {particle.name}  ({time.strftime('%Y-%m-%d %H:%M')})")
    log(f"config     {resolve_path(cfg_path)}")
    log(f"checkpoint {ckpt}  (modified {time.ctime(os.path.getmtime(ckpt))})")
    log(f"mom_scale {particle.mom_scale}, pixel cut {particle.pixel_threshold} MeV, mass {particle.mass}")
    try:
        from omegaconf import OmegaConf
        d = OmegaConf.load(resolve_path(cfg_path)).data.params.train
        log(f"training data module {d.target}, params {dict(d.get('params', {}) or {})} "
            f"(mom_scale must equal the module's; class default if not listed)")
    except Exception as e:   # noqa: BLE001 — informational only
        log(f"(could not read the data module from the config: {e})")
    data_dir = resolve_path(load_paths().datasets[DATASET_KEYS[particle.name]])
    log(f"data {data_dir}, event_offset {args.event_offset}\n")

    device = torch.device('cuda')
    gen = DifferentiableLDMGenerator(load_ldm(device, checkpoint_path=ckpt, particle=particle.name),
                                     device='cuda', particle=particle)
    torch.manual_seed(0)

    n = max(args.n_fidelity, args.n_scan)
    events = load_single_track_events(data_dir, n, event_offset=args.event_offset)
    imgs = np.stack([e[0] for e in events]).astype(np.float32)
    moms = np.array([e[1] for e in events], dtype=np.float64)

    gen_imgs, o_real, o_gen, err_r, err_g = part_a(gen, particle, imgs[:args.n_fidelity],
                                                   moms[:args.n_fidelity], args.chunk, log)
    if args.save_images:   # before the other parts, so a later failure doesn't lose them
        np.savez_compressed(os.path.join(out_dir, 'ldm_images.npz'), gen_imgs=gen_imgs.astype(np.float32),
                            moms=moms[:args.n_fidelity], event_offset=args.event_offset, data_dir=data_dir,
                            checkpoint=ckpt)
    scan, rot = {}, {}
    if args.n_scan > 0:
        scan, rot, _ = part_b(gen, particle, imgs[:args.n_scan], moms[:args.n_scan], args.batch, log)
        part_c(gen, particle, imgs, moms, args.batch, log)

    plot_samples(imgs, gen_imgs, moms, os.path.join(out_dir, 'plot_ldm_check_samples.png'))
    plot_observables(o_real, o_gen, err_r, err_g, particle, os.path.join(out_dir, 'plot_ldm_check_observables.png'))
    if scan:
        plot_scan(scan, rot, particle, os.path.join(out_dir, 'plot_ldm_check_scan.png'))
    np.savez(os.path.join(out_dir, 'ldm_check.npz'), moms=moms, gen_imgs=gen_imgs[:64],
             **{f'scan_{k}': v for k, v in scan.items()}, **{f'rot_{k}': v for k, v in rot.items()},
             err_real=err_r, err_gen=err_g)
    with open(os.path.join(out_dir, 'ldm_check.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"Wrote {out_dir}")


if __name__ == '__main__':
    main()
