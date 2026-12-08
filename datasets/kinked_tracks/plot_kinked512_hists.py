"""
1D histograms for kinked_tracks/kinked512*.npy.

Figure 1 (plot_kinked512_hists.png): momentum components plus quantities
derived from the momenta and images (xy, xz).
Figure 2 (plot_kinked512_info_hists.png): every field of kinked512_info.npy,
if present.

Usage:
    python plot_kinked512_hists.py [dir]
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SCRIPT_DIR, 'kinked_tracks')

images    = np.load(os.path.join(data_dir, 'kinked512.npy'))
images_xz = np.load(os.path.join(data_dir, 'kinked512_xz.npy'))
momenta   = np.load(os.path.join(data_dir, 'kinked512_mom.npy'))

px, py, pz = momenta.T
p_mag = np.linalg.norm(momenta, axis=1)
theta = np.degrees(np.arccos(np.clip(pz / p_mag, -1, 1)))   # polar angle from +z
phi   = np.degrees(np.arctan2(py, px))                       # azimuth in xy plane

quantities = [
    ('$p_x$',               px,                             'MeV/c'),
    ('$p_y$',               py,                             'MeV/c'),
    ('$p_z$',               pz,                             'MeV/c'),
    ('$|p|$',               p_mag,                          'MeV/c'),
    (r'$\theta$ (polar)',   theta,                          'deg'),
    (r'$\phi$ (azimuth)',   phi,                            'deg'),
    ('xy total charge',     images.sum(axis=(1, 2)),        'sum of pixels'),
    ('xz total charge',     images_xz.sum(axis=(1, 2)),     'sum of pixels'),
    ('xy hit pixels',       (images > 0).sum(axis=(1, 2)),  'count'),
    ('xz hit pixels',       (images_xz > 0).sum(axis=(1, 2)), 'count'),
]

fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
fig.suptitle(f'kinked512 — {len(momenta)} events', fontsize=13)

for ax, (name, vals, unit) in zip(axes.flat, quantities):
    ax.hist(vals, bins=40, color='#3b6ea5', edgecolor='white', linewidth=0.5)
    ax.set_title(f'{name}   (μ={vals.mean():.3g}, σ={vals.std():.3g})', fontsize=10)
    ax.set_xlabel(unit, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(axis='y', color='#dddddd', linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    print(f'{name:<22} min={vals.min():>9.4g}  max={vals.max():>9.4g}  '
          f'mean={vals.mean():>9.4g}  std={vals.std():>9.4g}')

axes[0, 0].set_ylabel('events')
axes[1, 0].set_ylabel('events')
plt.tight_layout()

out_path = os.path.join(SCRIPT_DIR, 'plot_kinked512_hists.png')
plt.savefig(out_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {out_path}')

# ── kink-fit info (kinked512_info.npy) ────────────────────────────────────────
# Fields from make_kinked_dataset.compute_track_stats (xy projection):
#   angle        kink angle between the two fitted segments (0 = straight)
#   krow, kcol   kink point (row, col)
#   len1, len2   path length of segment 1 / segment 2
#   frac1        len1 / (len1 + len2): where the kink sits along the track
#   srow, scol   track end where segment 1 starts (which end is arbitrary)
#   line         old line-fit score sqrt(λ_min / λ_max)
#   length       track length along the pixel group
#   entry        source event index
info_path = os.path.join(data_dir, 'kinked512_info.npy')
if os.path.exists(info_path):
    info = np.load(info_path)
    info_quantities = [
        ('kink angle',          info['angle'],  'deg'),
        ('kink row',            info['krow'],   'px'),
        ('kink col',            info['kcol'],   'px'),
        ('segment 1 length',    info['len1'],   'px'),
        ('segment 2 length',    info['len2'],   'px'),
        ('kink fraction',       info['frac1'],  'len1 / (len1 + len2)'),
        ('start row',           info['srow'],   'px'),
        ('start col',           info['scol'],   'px'),
        ('line score',          info['line'],   r'$\sqrt{\lambda_{min}/\lambda_{max}}$'),
        ('track length',        info['length'], 'px'),
        ('source entry',        info['entry'],  'index'),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
    fig.suptitle(f'kinked512_info — {len(info)} events (xy kink fit)', fontsize=13)
    print()
    for ax, (name, vals, unit) in zip(axes.flat, info_quantities):
        ax.hist(vals, bins=40, color='#3b6ea5', edgecolor='white', linewidth=0.5)
        ax.set_title(f'{name}   (μ={vals.mean():.3g}, σ={vals.std():.3g})', fontsize=10)
        ax.set_xlabel(unit, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', color='#dddddd', linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        print(f'{name:<22} min={vals.min():>9.4g}  max={vals.max():>9.4g}  '
              f'mean={vals.mean():>9.4g}  std={vals.std():>9.4g}')
    axes.flat[len(info_quantities) - 1].ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    for ax in axes.flat[len(info_quantities):]:
        ax.axis('off')
    for row in axes:
        row[0].set_ylabel('events')
    plt.tight_layout()

    out_path = os.path.join(SCRIPT_DIR, 'plot_kinked512_info_hists.png')
    plt.savefig(out_path, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved: {out_path}')
