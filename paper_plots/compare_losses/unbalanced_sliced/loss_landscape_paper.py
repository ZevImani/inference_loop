"""
loss_landscape_paper.py: paper figure `fig:loss_landscape` (SW1 vs SUW1 along |p| and along p_z at fixed
projected track length).

What it shows (version of 2026-12-18; the earlier panel (b) shifted p_z at fixed p_x, p_y, which also changes
|p|, the range and the projected length, so it mostly showed the |p| sensitivity; Zev's read-through)
    The loss between an LDM image at the true momentum and an LDM image at an offset momentum, for 16 val
    protons, every image with the same noise:
    (a) |p| scaled at fixed direction;
    (b) p_z shifted with |p_T| adjusted so that the projected track length stays that of the truth (in-plane
        direction fixed). Along (b) the image shape changes only through the dip angle, and the deposited
        energy changes with KE, which only SUW1 sees.
    Each loss, for each event, is divided by its maximum over that event's |p| sweep (a), so both panels share
    one scale and (b) reads as "how much the loss moves along p_z, relative to |p|". Line = mean over events,
    band = standard error. In (b), offsets whose KE leaves the training range 50-100 MeV are skipped, so the
    mean is over the events available at each offset (count in the .txt).

Inputs (no GPU; replots caches written by pz_fixed_length_scan.py on a GPU node, job 3604643, 2026-12-18):
    pmag_scan.npz             --scan pmag (no exact losses)
    pz_fixed_length_scan.npz  --scan pz_fixed_length (with exact W1 and KR, lambda = 3, reported in the .txt)
Run (login node, < 5 s):
    python paper_plots/compare_losses/unbalanced_sliced/loss_landscape_paper.py
Outputs
    paper/images/plot_loss_landscape_paper.pdf
    paper_plots/compare_losses/unbalanced_sliced/plot_loss_landscape_paper.png
    paper_plots/compare_losses/unbalanced_sliced/plot_loss_landscape_paper.txt  (every plotted number)
The previous version (fixed-p_T panel (b), 4 events, from sweeps_results.npz of job 59312897) is in git history.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PMAG = os.path.join(HERE, 'pmag_scan.npz')
PZ = os.path.join(HERE, 'pz_fixed_length_scan.npz')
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
SERIES = [('SW', r'SW$_1$', BLUE), ('sliced_uw1 λ=3', r'SUW$_1$ ($\lambda = 3$)', ORANGE)]
NEAR = (25.0, 50.0)          # |Delta| used for the sharpness numbers


def load(path):
    z = np.load(path)
    n = int(z['n_done'])
    return dict(sweep=z['sweep'][:n], names=[str(s) for s in z['names']], deltas=z['deltas'], moms=z['moms'][:n],
                hyp=z['hyp'][:n], mass_r=z['mass_r'][:n], ids=z['event_ids'][:n])


def main():
    a, b = load(PMAG), load(PZ)
    n = min(len(a['ids']), len(b['ids']))
    assert np.array_equal(a['ids'][:n], b['ids'][:n]), 'the two scans have different events'
    deltas = a['deltas']
    scale = {k: np.nanmax(a['sweep'][:n, a['names'].index(k)], axis=1, keepdims=True) for k, _, _ in SERIES}
    curves = {}
    for tag, d in (('a', a), ('b', b)):
        for k, _, _ in SERIES:
            curves[tag, k] = d['sweep'][:n, d['names'].index(k)] / scale[k]

    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.215, top=0.88, wspace=0.08)
    lines = []
    for ax, tag, xlabel in ((axs[0], 'a', r'$\Delta|\mathbf{p}|$ (MeV/$c$)'),
                            (axs[1], 'b', r'$\Delta p_z$ at fixed length (MeV/$c$)')):
        for k, lab, col in SERIES:
            v = curves[tag, k]
            cnt = np.isfinite(v).sum(0)
            m = np.nanmean(v, 0)
            sem = np.nanstd(v, 0, ddof=1) / np.sqrt(np.maximum(cnt, 1))
            ok = cnt >= max(3, n // 2)
            ax.fill_between(deltas[ok], (m - sem)[ok], (m + sem)[ok], color=col, alpha=0.22, lw=0, zorder=1)
            ln, = ax.plot(deltas[ok], m[ok], color=col, lw=1.4, zorder=3, label=lab)
            if tag == 'a':
                lines.append(ln)
        ax.axvline(0, color=INK2, lw=0.6, zorder=2)
        ax.set_xlim(-300, 300); ax.set_ylim(0, 1.03)
        ax.set_xticks([-200, 0, 200]); ax.set_xticks([-300, -100, 100, 300], minor=True)
        ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel(xlabel, labelpad=1.5)
        ax.text(0.04, 0.97, f'({tag})', transform=ax.transAxes, ha='left', va='top', fontsize=8, color=INK)
    axs[0].set_ylabel(r'loss / max over $|\mathbf{p}|$ sweep')
    fig.legend(handles=lines, loc='upper center', ncol=2, fontsize=7, frameon=False, handlelength=1.6,
               columnspacing=1.2, borderaxespad=0.15)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)

    # ── numbers ──
    T = ["Loss landscape: (a) |p| at fixed direction, (b) p_z at fixed projected track length "
         "(loss_landscape_paper.py).\n",
         f"Sources: {os.path.relpath(PMAG, ROOT)}, {os.path.relpath(PZ, ROOT)} (pz_fixed_length_scan.py, GPU job "
         f"3604643, 2026-12-18). {n} val protons; target = LDM image at the truth; same noise (seed 7) for every "
         "image; 50 DDIM timesteps; losses divided by the target mass, then by the event's max over the |p| "
         "sweep of the same loss.\n", "Events (true p, MeV/c):\n"]
    for i in range(n):
        p = b['moms'][i]
        T.append(f"  id {int(b['ids'][i])}: ({p[0]:+.0f}, {p[1]:+.0f}, {p[2]:+.0f}) |p| {np.linalg.norm(p):.0f}, "
                 f"|p_z|/|p| {abs(p[2]) / np.linalg.norm(p):.2f}\n")
    for tag in ('a', 'b'):
        T.append(f"\n== ({tag}) mean normalized loss [n events] ==\n{'Delta':>6s}"
                 + ''.join(f"{k:>24s}" for k, _, _ in SERIES) + '\n')
        for j, d in enumerate(deltas):
            T.append(f"{d:6.0f}" + ''.join(
                f"{np.nanmean(curves[tag, k][:, j]) if np.isfinite(curves[tag, k][:, j]).any() else np.nan:16.3f}"
                f" [{np.isfinite(curves[tag, k][:, j]).sum():2d}]   " for k, _, _ in SERIES) + '\n')
        on = np.isin(np.abs(deltas), NEAR)
        T.append(f"Sharpness = mean normalized loss at |Delta| in {NEAR} MeV/c, per event mean over the "
                 "available offsets:\n")
        sh = {k: np.nanmean(curves[tag, k][:, on], axis=1) for k, _, _ in SERIES}
        for k, _, _ in SERIES:
            T.append(f"  {k:16s} mean {np.nanmean(sh[k]):.3f}  median {np.nanmedian(sh[k]):.3f}  per event "
                     + ' '.join(f"{x:.3f}" for x in sh[k]) + '\n')
        r = sh['sliced_uw1 λ=3'] / sh['SW']
        T.append(f"  SUW1/SW1 per event: median {np.nanmedian(r):.2f}, mean {np.nanmean(r):.2f}\n")
    # (b) along the path: |p|, mass ratio, exact references
    T.append("\n(b) path: per event, |p| at Delta = -50 / 0 / +50 and the generated/target mass ratio there\n")
    j0 = [int(np.argmin(np.abs(deltas - x))) for x in (-50, 0, 50)]
    for i in range(n):
        pm = np.linalg.norm(b['hyp'][i, j0], axis=1)
        T.append(f"  id {int(b['ids'][i])}: |p| " + ' / '.join(f"{x:.0f}" for x in pm)
                 + "  mass ratio " + ' / '.join(f"{x:.3f}" for x in b['mass_r'][i, j0]) + '\n')
    for ex, ap in (('W1 exact', 'SW'), ('KR exact λ=3', 'sliced_uw1 λ=3')):
        if ex in b['names']:
            e = b['sweep'][:n, b['names'].index(ex)].ravel()
            s = b['sweep'][:n, b['names'].index(ap)].ravel()
            ok = np.isfinite(e) & np.isfinite(s)
            if ok.sum() > 2:
                T.append(f"(b) {ap} vs {ex}: Pearson r = {np.corrcoef(e[ok], s[ok])[0, 1]:.3f} over {ok.sum()} "
                         "images\n")
    with open(OUT_TXT, 'w') as fh:
        fh.writelines(T)
    print(''.join(T))
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


if __name__ == '__main__':
    main()
