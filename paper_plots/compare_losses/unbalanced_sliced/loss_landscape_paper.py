"""
loss_landscape_paper.py: paper figure `fig:loss_landscape` (SW1 vs SUW1 along |p| and p_z offsets).

What it shows
    The loss between an LDM image at the true momentum and an LDM image at an offset momentum, for
    (a) a |p| scale offset (direction fixed) and (b) a p_z offset (p_x, p_y fixed). Curves: SW1 (on
    mass-normalized images) and SUW1 (lambda = 3), with the exact 2D references drawn dotted: exact W1
    for SW1 and the exact Kantorovich-Rubinstein (unbalanced W1, lambda = 3) for SUW1. Each curve is
    divided by its maximum over the sweep (+-300 MeV/c) so the shapes compare; the line is the mean over
    the 4 events and the band its standard error. SUW1 rises faster near the truth: at |Delta| <= 50
    MeV/c it sits ~40% (|p|) and ~70% (p_z) above SW1 (ratio of the event means; numbers in the .txt).

Inputs (no GPU; replots a cache)
    paper_plots/compare_losses/unbalanced_sliced/sweeps_results.npz, written by unbalanced_study.py in
    the same folder (job 59312897, 2026-11-09; FINDINGS 2026-11-09 "Unbalanced loss study"). 4 proton
    val momenta, 25 offsets in [-300, 300] MeV/c per axis, every image generated with the same noise
    (seed 7, 50 DDIM timesteps), target = LDM image at the truth. No in-plane angle sweep is cached
    (the px/py sweeps are not rotations), so it is not shown.

Run (login node is fine, < 5 s):
    python paper_plots/compare_losses/unbalanced_sliced/loss_landscape_paper.py
Outputs
    paper/images/plot_loss_landscape_paper.pdf
    paper_plots/compare_losses/unbalanced_sliced/plot_loss_landscape_paper.png
    paper_plots/compare_losses/unbalanced_sliced/plot_loss_landscape_paper.txt  (every plotted number)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CACHE = os.path.join(HERE, 'sweeps_results.npz')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_loss_landscape_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_loss_landscape_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_loss_landscape_paper.txt')

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})

# (cache name, label, color, reference cache name)
SERIES = [('SW', r'SW$_1$', BLUE, 'W1 exact'),
          ('sliced_uw1 λ=3', r'SUW$_1$ ($\lambda = 3$)', ORANGE, 'KR exact λ=3')]
PANELS = [('|p|', r'$\Delta|\mathbf{p}|$ (MeV/$c$)', '(a)'),
          ('pz', r'$\Delta p_z$ (MeV/$c$)', '(b)')]
NEAR = (25.0, 50.0)          # |Delta| used for the sharpness number


def normalized(sweep, names, axes, ax_name, loss):
    v = sweep[:, axes.index(ax_name), names.index(loss)]          # (event, offset)
    return v / v.max(axis=1, keepdims=True)


def near_mean(v, deltas):
    on = np.isin(np.abs(deltas), NEAR)
    return v[:, on].mean(axis=1)                                    # per event


def main():
    z = np.load(CACHE)
    sweep, deltas, moms = z['sweep'], z['deltas'], z['moms']
    names, axes = list(z['names']), list(z['axes'])

    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.215, top=0.88, wspace=0.08)
    lines = []
    for ax, (ax_name, xlabel, tag) in zip(axs, PANELS):
        for loss, lab, col, ref in SERIES:
            v = normalized(sweep, names, axes, ax_name, loss)
            sem = v.std(0, ddof=1) / np.sqrt(len(v))
            ax.fill_between(deltas, v.mean(0) - sem, v.mean(0) + sem, color=col, alpha=0.22, lw=0, zorder=1)
            ln, = ax.plot(deltas, v.mean(0), color=col, lw=1.4, zorder=3, label=lab)
            r = normalized(sweep, names, axes, ax_name, ref)
            ax.plot(deltas, r.mean(0), color=INK, lw=0.8, ls=(0, (1, 1.3)), zorder=4)
            if ax_name == '|p|':
                lines.append(ln)
        ax.axvline(0, color=INK2, lw=0.6, zorder=2)
        ax.set_xlim(-300, 300); ax.set_ylim(0, 1.03)
        ax.set_xticks([-200, 0, 200]); ax.set_xticks([-300, -100, 100, 300], minor=True)
        ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel(xlabel, labelpad=1.5)
        ax.text(0.04, 0.97, tag, transform=ax.transAxes, ha='left', va='top', fontsize=8, color=INK)
    axs[0].set_ylabel('loss / max over sweep')
    ref_ln, = axs[0].plot([], [], color=INK, lw=0.8, ls=(0, (1, 1.3)), label='exact (2D)')
    fig.legend(handles=lines + [ref_ln], loc='upper center', ncol=3, fontsize=7, frameon=False,
               handlelength=1.6, columnspacing=1.2, borderaxespad=0.15)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)

    # ── numbers ──
    allk = [s[0] for s in SERIES] + [s[3] for s in SERIES]
    with open(OUT_TXT, 'w') as fh:
        fh.write("Loss landscape along |p| and p_z offsets (loss_landscape_paper.py).\n"
                 f"Source: {os.path.relpath(CACHE, ROOT)} (unbalanced_study.py, job 59312897, 2026-11-09).\n"
                 "LDM target at the truth, every image same noise (seed 7, 50 DDIM timesteps). Losses divided "
                 "by target mass; SW = SW1 (64 projections, normalized images); sliced_uw1 = SUW1; "
                 "'W1 exact' / 'KR exact' = exact 2D references (network simplex).\n"
                 "Each curve divided by its own max over the sweep; plotted line = mean over events, band = "
                 "mean +- standard error over events.\n"
                 "|p| sweep scales p at fixed direction (|p| clipped at 20 MeV/c); p_z sweep adds Delta to p_z.\n"
                 "Note: p_z sign is invisible in an xy image, so the event with p_z = +148 has a second "
                 "near-minimum at Delta p_z = -300 (p_z = -152).\n\n")
        fh.write("Events (true p, MeV/c): " + '; '.join(
            f"({p[0]:+.0f}, {p[1]:+.0f}, {p[2]:+.0f}) |p|={np.linalg.norm(p):.0f}" for p in moms) + "\n")
        for ax_name, _, tag in PANELS:
            fh.write(f"\n== {tag} sweep {ax_name}: normalized loss, mean [min, max] over events ==\n")
            fh.write(f"{'Delta':>6s} " + ' '.join(f"{k:>26s}" for k in allk) + '\n')
            vs = {k: normalized(sweep, names, axes, ax_name, k) for k in allk}
            for j, d in enumerate(deltas):
                fh.write(f"{d:6.0f} " + ' '.join(
                    f"{vs[k][:, j].mean():8.3f} [{vs[k][:, j].min():.3f},{vs[k][:, j].max():.3f}]" for k in allk)
                    + '\n')
            fh.write(f"Sharpness = mean normalized loss at |Delta| in {NEAR} MeV/c (both sides):\n")
            nm = {k: near_mean(vs[k], deltas) for k in allk}
            for k in allk:
                fh.write(f"  {k:16s} per event " + ' '.join(f"{x:.3f}" for x in nm[k])
                         + f"   mean {nm[k].mean():.3f}\n")
            fh.write(f"  SUW1/SW1 ratio of means: {nm['sliced_uw1 λ=3'].mean() / nm['SW'].mean():.2f}; "
                     f"per event: " + ' '.join(f"{x:.2f}" for x in nm['sliced_uw1 λ=3'] / nm['SW']) + '\n')
            fh.write(f"  KR/W1 (exact) ratio of means: {nm['KR exact λ=3'].mean() / nm['W1 exact'].mean():.2f}\n")
    print(open(OUT_TXT).read().split('Sharpness')[1][:0] + ''.join(
        l for l in open(OUT_TXT) if 'ratio' in l))
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
