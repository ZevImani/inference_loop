"""
datasets_paper.py: paper figure `fig:datasets` (example simulated events from each dataset).

Six columns, two rows: the xy view (top) and the xz view (bottom) of the same event. Columns: protons
at kinetic energy (KE) of about 50, 75 and 100 MeV, one kinked proton, one electron and one photon.
Color is the deposited energy per pixel (MeV) on a log scale shared by all panels; empty pixels are
white. Every panel is the full 64 x 64 crop (19.2 x 19.2 cm, 3 mm pixels) centered on the vertex
(for photons, on the first interaction). Images are drawn with x to the right and y (or z) up:
array rows are x, columns y (or z), as in the observables code (paper_plots/ldm_fidelity/ldm_fidelity.py).

Inputs (one batch file per dataset, or the single kinked file):
    protons    <data>/edep_protons64_xy_xz/batch{,_xz,_mom}_0.npy   (the dataset with both views)
    kinked     datasets/kinked_tracks/kinked_tracks/kinked512{,_xz,_mom,_info}.npy   (dual_kinked study data)
    electrons  <data>/electrons64/val/batch{,_xz,_mom}_0.npy
    photons    <data>/photons64/val/batch{,_xz,_mom}_0.npy
    <data> = /n/holystore01/LABS/iaifi_lab/Users/zimani/datasets
The events shown are fixed by EVENTS below (chosen by eye from batch 0: in-plane tracks that are
visible in both views; the kinked event has a large kink in the xy view).

CPU, a few seconds; runs on the login node. From the repo root:
    python paper_plots/datasets/datasets_paper.py
Outputs:
    paper/images/plot_datasets_paper.pdf     (the draft includes this)
    paper_plots/datasets/plot_datasets_paper.png
    paper_plots/datasets/plot_datasets_paper.txt   (events, momenta, energies, source files)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets'
KINKED = os.path.join(ROOT, 'datasets', 'kinked_tracks', 'kinked_tracks', 'kinked512')

OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_datasets_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_datasets_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_datasets_paper.txt')

M_P, M_E = 938.272, 0.511          # MeV/c^2
PIX_CM = 0.3                       # 3 mm pixels
VMIN, VMAX = 0.005, 12.0           # MeV; storage threshold and a little above the largest pixel shown

# (kind, label, source dir or stem, batch-0 event index)
EVENTS = [
    ('proton', 'proton', os.path.join(DATA, 'edep_protons64_xy_xz'), 61),
    ('proton', 'proton', os.path.join(DATA, 'edep_protons64_xy_xz'), 107),
    ('proton', 'proton', os.path.join(DATA, 'edep_protons64_xy_xz'), 11),
    ('kinked', 'scattered proton', KINKED, 483),   # label: Zev 2026-12-18 ("kinked protons = scattered protons")
    ('electron', 'electron', os.path.join(DATA, 'electrons64', 'val'), 23),
    ('photon', 'photon', os.path.join(DATA, 'photons64', 'val'), 28),
]

INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
CMAP = plt.get_cmap('viridis').copy()
CMAP.set_bad('white')

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def load(kind, src, i):
    """(xy image, xz image, momentum MeV/c, extra info dict, source files)."""
    if kind == 'kinked':
        files = [f'{src}.npy', f'{src}_xz.npy', f'{src}_mom.npy', f'{src}_info.npy']
        xy, xz, mom = (np.load(f, mmap_mode='r')[i] for f in files[:3])
        info = np.load(files[3])[i]
        extra = {k: float(info[k]) for k in ('angle', 'length', 'frac1')}
    else:
        files = [os.path.join(src, f'{p}_0.npy') for p in ('batch', 'batch_xz', 'batch_mom')]
        xy, xz, mom = (np.load(f, mmap_mode='r')[i] for f in files)
        extra = {}
    return (np.array(xy, np.float64), np.array(xz, np.float64), np.array(mom, np.float64), extra, files)


def energy_label(kind, mom):
    p = float(np.linalg.norm(mom))
    if kind == 'photon':
        return p, rf'$E$ = {p:.0f} MeV'
    m = M_E if kind == 'electron' else M_P
    ke = np.sqrt(p ** 2 + m ** 2) - m
    return ke, f'KE = {ke:.0f} MeV'


def main():
    rows = []
    for kind, lab, src, i in EVENTS:
        xy, xz, mom, extra, files = load(kind, src, i)
        e, elab = energy_label(kind, mom)
        rows.append(dict(kind=kind, lab=lab, i=i, xy=xy, xz=xz, mom=mom, e=e, elab=elab, extra=extra,
                         files=files))
    vmax_data = max(max(r['xy'].max(), r['xz'].max()) for r in rows)
    vmax = max(VMAX, vmax_data)
    norm = LogNorm(vmin=VMIN, vmax=vmax)

    # ── figure: 6 image columns + colorbar (PRD double column) ──
    n = len(rows)
    W = 7.0
    left, right, cb_gap, cb_w = 0.045, 0.905, 0.012, 0.012
    gap = 0.008
    w = (right - left - (n - 1) * gap) / n                       # panel width (figure fraction)
    H = 2 * w * W + 0.50                                         # two square rows + title/margins (in)
    fig = plt.figure(figsize=(W, H))
    h = w * W / H
    bottom, vgap = 0.035, 0.012
    y_rows = [bottom + h + vgap, bottom]                         # xy on top, xz below
    last_im = None
    for c, r in enumerate(rows):
        x0 = left + c * (w + gap)
        for k, (view, img) in enumerate((('xy', r['xy']), ('xz', r['xz']))):
            ax = fig.add_axes([x0, y_rows[k], w, h])
            last_im = ax.imshow(np.where(img > 0, img, np.nan).T, origin='lower', cmap=CMAP, norm=norm,
                                interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID); s.set_linewidth(0.8)
            if k == 0:
                ax.set_title(f"{r['lab']}\n{r['elab']}", fontsize=8, color=INK, pad=3, linespacing=1.3)
            if c == 0:
                ax.set_ylabel(f'${view[0]}{view[1]}$ view', fontsize=8, color=INK, labelpad=4)
            if c == 0 and k == 1:                                # scale bar: 10 px = 3 cm
                x1, yb = 4, 4
                ax.plot([x1, x1 + 10], [yb, yb], color=INK, lw=1.4, solid_capstyle='butt')
                ax.text(x1 + 5, yb + 2.0, '3 cm', ha='center', va='bottom', fontsize=7, color=INK)
    cax = fig.add_axes([right + cb_gap, bottom, cb_w, 2 * h + vgap])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label('deposited energy per pixel (MeV)', fontsize=8, color=INK)
    cb.outline.set_edgecolor(INK2); cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7, color=INK2, width=0.6, length=2.5)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    # ── numbers ──
    with open(OUT_TXT, 'w') as fh:
        fh.write("Example events (datasets_paper.py). xy view top row, xz view bottom row; full 64x64 crops "
                 "(3 mm pixels), drawn with x right and y (z) up.\n")
        fh.write(f"Color: LogNorm({VMIN} MeV, {vmax:.2f} MeV), shared by all panels; zero pixels white. "
                 f"Largest pixel shown: {vmax_data:.3f} MeV.\n\n")
        fh.write(f"{'column':12s} {'event':>5s} {'px':>8s} {'py':>8s} {'pz':>8s} {'|p|':>7s} {'KE/E':>7s} "
                 f"{'sum xy':>7s} {'sum xz':>7s} {'lit xy':>6s} {'lit xz':>6s} {'max xy':>7s} {'max xz':>7s}\n")
        for r in rows:
            m = r['mom']
            fh.write(f"{r['kind']:12s} {r['i']:5d} {m[0]:8.1f} {m[1]:8.1f} {m[2]:8.1f} {np.linalg.norm(m):7.1f} "
                     f"{r['e']:7.1f} {r['xy'].sum():7.2f} {r['xz'].sum():7.2f} {int((r['xy'] > 0).sum()):6d} "
                     f"{int((r['xz'] > 0).sum()):6d} {r['xy'].max():7.3f} {r['xz'].max():7.3f}\n")
        fh.write("\n(KE for p and e-, from |p| with m_p = 938.272, m_e = 0.511 MeV/c^2; photon E = |p|. "
                 "Sums in MeV over pixels >= 0.005 MeV.)\n")
        for r in rows:
            if r['extra']:
                fh.write(f"kinked event {r['i']} (kinked512_info.npy): kink angle {r['extra']['angle']:.1f} deg, "
                         f"track length {r['extra']['length']:.1f} px, frac1 {r['extra']['frac1']:.2f}\n")
        fh.write("\nSources:\n")
        for r in rows:
            fh.write(f"  {r['kind']:10s} event {r['i']:3d}: " + ', '.join(r['files']) + '\n')
    print(open(OUT_TXT).read())


if __name__ == '__main__':
    main()
