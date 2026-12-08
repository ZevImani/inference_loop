"""
pct_examples.py

Visual gallery for choosing a |p| tolerance to define "true" vs "false" convergence in the
EMD / SW1 threshold ROC.  Two offset conventions:

  --offsets pct  (default)  fractional:  |p| → |p| (1 + f),  f = ±1, ±5, ±10 %
  --offsets mev             absolute:    |p| → |p| + δ,      δ = ±10, ±25, ±50 MeV/c
                            (the old sw_threshold.py convention: close ≤ 10, far > 25)

Direction p̂ is fixed in both.  For N_EVENTS real val targets spanning the |p| range
(evenly spaced in |p| between the PCT_LO and PCT_HI percentiles of the val set), each row
of the images figure is laid out symmetrically around the real target:

    −large  −mid  −small | LDM @ p (seed B) | REAL TARGET | LDM @ p (seed C) | +small  +mid  +large

The offset columns all share noise seed A, so differences between them are due to the
momentum change alone; seeds B and C show the LDM's sample-to-sample noise at the true p.
Images use the gradient-mode sampler (ddim_steps_gradient, same path as the inference
loop).  Each panel is annotated with the single-sample EMD and SW1 to the real target.
Panels show the full 64×64 frame in grayscale.

The diff figure has the same layout with LDM @ p (seed A) — the reference every offset
shares noise with — in the center, and every other panel = LDM(column) − LDM(p, seed A).

Events and seeds are identical between the two conventions, so the B / C / target columns
match across the pct and mev figures.

Outputs (written next to this script; <tag> = pct or mev)
  <tag>_examples_results.npz
  plot_<tag>_examples_images.png
  plot_<tag>_examples_diff.png

Usage
  python pct_examples.py                          # fractional offsets (GPU)
  python pct_examples.py --offsets mev            # absolute MeV/c offsets (GPU)
  python pct_examples.py --offsets mev --plot_only
"""

import os
import sys
import argparse
sys.path.insert(0, '/n/home11/zimani/inference_loop')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
DEFAULT_STEPS = {'pct': [0.01, 0.05, 0.10],        # fraction of |p|
                 'mev': [10.0, 25.0, 50.0]}         # MeV/c

parser = argparse.ArgumentParser()
parser.add_argument('--offsets',  choices=['pct', 'mev'], default='pct')
parser.add_argument('--steps',    type=float, nargs='+', default=None,
                    help='positive offset magnitudes (fractions for pct, MeV/c for mev); ±each is used')
parser.add_argument('--n_events', type=int,   default=8)
parser.add_argument('--pct_lo',   type=float, default=2.0,  help='lowest |p| percentile of val set')
parser.add_argument('--pct_hi',   type=float, default=98.0, help='highest |p| percentile of val set')
parser.add_argument('--n_proj',   type=int,   default=64,   help='SW projections')
parser.add_argument('--seed',     type=int,   default=0)
parser.add_argument('--plot_only', action='store_true')
args = parser.parse_args()

TAG      = args.offsets
STEPS    = sorted(args.steps or DEFAULT_STEPS[TAG])
NPZ_PATH = os.path.join(OUT_DIR, f"{TAG}_examples_results.npz")


# ══════════════════════════════════════════════════════════════════════════════
# Compute
# ══════════════════════════════════════════════════════════════════════════════
def select_events():
    """Real non-empty val events nearest to n_events evenly spaced |p| values."""
    n_files = len([f for f in os.listdir(VAL_DIR) if f.startswith('batch_mom_')])
    moms = [np.load(os.path.join(VAL_DIR, f"batch_mom_{f}.npy")) for f in range(n_files)]
    idx = np.concatenate([np.stack([np.full(len(m), f), np.arange(len(m))], 1)
                          for f, m in enumerate(moms)])
    pm = np.linalg.norm(np.concatenate(moms), axis=1)
    targets = np.linspace(*np.percentile(pm, [args.pct_lo, args.pct_hi]), args.n_events)
    print(f"Val set: {len(pm)} events, |p| {pm.min():.0f}–{pm.max():.0f} MeV/c; "
          f"targets {targets.round(0)}")

    imgs, ps = [], []
    cache = {}
    for t in targets:
        for k in np.argsort(np.abs(pm - t)):          # nearest non-empty, not already used
            f, j = idx[k]
            if f not in cache:
                cache[f] = np.load(os.path.join(VAL_DIR, f"batch_{f}.npy"))
            x = cache[f][j]
            if x.sum() > 0 and not any(np.array_equal(moms[f][j], q) for q in ps):
                imgs.append(x.astype(np.float32)); ps.append(moms[f][j].astype(np.float32))
                break
    return np.stack(imgs), np.stack(ps)


def offset_momentum(p, off):
    """p with |p| shifted by signed offset `off` (fraction or MeV/c), direction fixed."""
    pm = np.linalg.norm(p)
    return p * (1 + off) if TAG == 'pct' else p / pm * (pm + off)


def compute():
    from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss
    from protoninfer.model import DifferentiableLDMGenerator, load_ldm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    imgs, moms = select_events()

    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=device)

    def gen_at(p, seed):
        torch.manual_seed(seed)
        p = [torch.tensor(float(v), device=device, requires_grad=True) for v in p]
        # requires_grad routes through the gradient-mode sampler (the loop's path)
        with torch.no_grad():
            return generator(*p, batch_size=1).float()

    offs = [-s for s in reversed(STEPS)] + STEPS       # e.g. -10 -5 -1 +1 +5 +10 %
    E = len(imgs)
    # columns: p (seed A), p (seed B), p (seed C), then offs (seed A)
    C = 3 + len(offs)
    gen = np.zeros((E, C) + imgs.shape[1:], np.float32)
    emd = np.zeros((E, C)); sw = np.zeros((E, C))
    p_eval = np.zeros((E, C, 3))
    for e in range(E):
        sa, sb, sc = (1000 * args.seed + 3 * e + k for k in range(3))
        cols = ([(moms[e], sa), (moms[e], sb), (moms[e], sc)] +
                [(offset_momentum(moms[e], o), sa) for o in offs])
        tgt = torch.tensor(imgs[e], device=device)
        for c, (p, s) in enumerate(cols):
            g = gen_at(p, s)
            with torch.no_grad():
                emd[e, c] = emd_loss_with_gradients(g, tgt).item()
                sw[e, c] = sliced_wasserstein_loss(g, tgt, n_proj=args.n_proj).item()
            gen[e, c], p_eval[e, c] = g.cpu().numpy(), p
        print(f"  event {e + 1}/{E}  |p| = {np.linalg.norm(moms[e]):6.1f}  EMD "
              + " ".join(f"{v:.3f}" for v in emd[e]))

    np.savez(NPZ_PATH, imgs=imgs, moms=moms, gen=gen, emd=emd, sw=sw, p_eval=p_eval,
             offs=np.array(offs), tag=TAG)
    print(f"\nSaved {NPZ_PATH}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════
def off_label(o):
    return f'|p| {o:+.0%}' if TAG == 'pct' else f'Δ|p| {o:+g} MeV/c'


def layout(n_off):
    """Column order as indices into gen[e] (0 = seed A, 1 = B, 2 = C, 3.. = offsets),
    with 'center' marking the middle slot."""
    h = n_off // 2
    neg, pos = [3 + i for i in range(h)], [3 + h + i for i in range(h)]
    return neg + [1, 'center', 2] + pos


def plot():
    r = np.load(NPZ_PATH)
    imgs, moms, gen, emd, sw, offs = r['imgs'], r['moms'], r['gen'], r['emd'], r['sw'], r['offs']
    E = gen.shape[0]
    cols = layout(len(offs))
    n = len(cols)
    pm = np.linalg.norm(moms, axis=1)
    title_of = {1: 'LDM @ p\n(seed B)', 2: 'LDM @ p\n(seed C)'}
    title_of.update({3 + i: f'{off_label(o)}\n(seed A)' for i, o in enumerate(offs)})
    unit = 'fractional |p|' if TAG == 'pct' else 'absolute Δ|p| (MeV/c)'

    def frame(ax, color):
        for s in ax.spines.values():
            s.set_edgecolor(color); s.set_linewidth(2)

    # ── images ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(E, n, figsize=(1.75 * n, 1.9 * E), squeeze=False)
    for e in range(E):
        vmax = max(imgs[e].max(), gen[e].max())
        for k, c in enumerate(cols):
            ax = axes[e, k]
            img = imgs[e] if c == 'center' else gen[e, c]
            ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if c != 'center':
                ax.text(0.03, 0.03, f"EMD {emd[e, c]:.3f}\nSW {sw[e, c]:.3f}",
                        transform=ax.transAxes, color='w', fontsize=6, va='bottom')
            else:
                frame(ax, 'tab:cyan')
            if c in (1, 2):
                frame(ax, 'tab:orange')
            if e == 0:
                ax.set_title('real target' if c == 'center' else title_of[c], fontsize=8)
        axes[e, 0].set_ylabel(f"|p| = {pm[e]:.0f} MeV/c\n{int((imgs[e] > 0).sum())} px", fontsize=8)
    fig.suptitle(f"Real target (center) vs LDM at {unit} offsets (direction fixed; offset "
                 "columns share noise seed A).  Annotation: single-sample loss to real target.",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT_DIR, f"plot_{TAG}_examples_images.png"), dpi=150, facecolor='white')
    plt.close(fig)

    # ── differences vs LDM @ p (seed A) ───────────────────────────────────────
    fig, axes = plt.subplots(E, n, figsize=(1.75 * n, 1.9 * E), squeeze=False)
    for e in range(E):
        ref = gen[e, 0]
        lim = np.abs(gen[e, 1:] - ref).max() or 1.0
        for k, c in enumerate(cols):
            ax = axes[e, k]
            ax.set_xticks([]); ax.set_yticks([])
            if c == 'center':
                ax.imshow(ref, cmap='gray', vmin=0, vmax=ref.max(), interpolation='nearest')
                frame(ax, 'tab:cyan')
                if e == 0:
                    ax.set_title('LDM @ p\n(seed A, reference)', fontsize=8)
                continue
            d = gen[e, c] - ref
            ax.imshow(d, cmap='gray', vmin=-lim, vmax=lim, interpolation='nearest')
            ax.text(0.03, 0.03, f"Σ|Δ|/Σ = {np.abs(d).sum() / ref.sum():.2f}",
                    transform=ax.transAxes, fontsize=6, color='w', va='bottom')
            if c in (1, 2):
                frame(ax, 'tab:orange')
            if e == 0:
                ax.set_title(title_of[c].replace('LDM @ p', 'LDM @ p − A'), fontsize=8)
        axes[e, 0].set_ylabel(f"|p| = {pm[e]:.0f} MeV/c", fontsize=8)
    fig.suptitle(f"LDM(column) − LDM(p, seed A), {unit} offsets.  Orange = pure noise difference "
                 "(same p, different seed); white = more charge, black = less.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT_DIR, f"plot_{TAG}_examples_diff.png"), dpi=150, facecolor='white')
    plt.close(fig)
    print(f"Saved plots to {OUT_DIR}")


if __name__ == '__main__':
    if not args.plot_only:
        compute()
    plot()
