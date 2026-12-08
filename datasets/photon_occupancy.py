"""
Pixel occupancy of the photons64 dataset: how many pixels per event are non-zero,
and what fraction of events are nearly empty (photons that Compton scatter first and
deposit most of their energy outside the 64x64 crop, or barely interact at all).

Counts pixels > 0 in the xy and xz images (the dataset already zeroes pixels below
0.005 MeV). Per-event counts are cached next to the plot, so --plot_only redraws
without rereading the dataset.

Usage (compute node: reads all batches):
    python datasets/photon_occupancy.py [--splits val train] [--batches N] [--empty 20]
                                        [--workers N] [--plot_only]

Outputs (datasets/inspections/):
    photon_occupancy_<split>.npz    per-event nnz_xy, nnz_xz, edep_xy, edep_xz, p (MeV/c)
    plot_photon_occupancy.png       histogram, cumulative fraction, occupancy vs energy
    photon_occupancy.txt            percent of events at or below each pixel threshold
"""

import argparse
import os
import re
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/photons64'
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inspections')
THRESHOLDS = [5, 10, 20, 30, 50, 100]
C_XY, C_XZ, C_MIN = '#257de0', '#f47230', '#666666'
TEXT2 = '#666666'


def batch_stats(args):
    split_dir, idx = args
    xy = np.load(os.path.join(split_dir, f'batch_{idx}.npy'))
    xz = np.load(os.path.join(split_dir, f'batch_xz_{idx}.npy'))
    mom = np.load(os.path.join(split_dir, f'batch_mom_{idx}.npy'))
    n = len(xy)
    return dict(
        nnz_xy=(xy > 0).reshape(n, -1).sum(1).astype(np.int32),
        nnz_xz=(xz > 0).reshape(n, -1).sum(1).astype(np.int32),
        edep_xy=xy.reshape(n, -1).sum(1).astype(np.float32),
        edep_xz=xz.reshape(n, -1).sum(1).astype(np.float32),
        p=np.linalg.norm(mom, axis=1).astype(np.float32),
    )


def compute(split, n_batches, workers):
    split_dir = os.path.join(ROOT, split)
    idxs = sorted(int(m.group(1)) for f in os.listdir(split_dir)
                  if (m := re.match(r'^batch_(\d+)\.npy$', f)))
    if n_batches:
        idxs = idxs[:n_batches]
    with Pool(workers) as pool:
        parts = pool.map(batch_stats, [(split_dir, i) for i in idxs], chunksize=8)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out['batches'] = np.array(idxs)
    return out


def cache_path(split):
    return os.path.join(OUT_DIR, f'photon_occupancy_{split}.npz')


def report(data, empty):
    lines = ['photons64 pixel occupancy: non-zero pixels (> 0.005 MeV) per 64x64 event',
             f'"nearly empty" in the plot = at most {empty} non-zero pixels', '']
    for name, d in data.items():
        n_xy, n_xz = d['nnz_xy'], d['nnz_xz']
        n_min = np.minimum(n_xy, n_xz)
        lines.append(f'{name}: {len(n_xy):,} events ({len(d["batches"])} batches)')
        lines.append(f'  median nnz  xy {np.median(n_xy):.0f}   xz {np.median(n_xz):.0f}')
        lines.append(f'  {"<= N px":>8}  {"xy %":>7}  {"xz %":>7}  {"either %":>9}  {"both %":>7}')
        for t in THRESHOLDS:
            lines.append(f'  {t:>8}  {100 * (n_xy <= t).mean():>7.2f}  {100 * (n_xz <= t).mean():>7.2f}'
                         f'  {100 * (n_min <= t).mean():>9.2f}  {100 * (np.maximum(n_xy, n_xz) <= t).mean():>7.2f}')
        lo = n_xy <= empty
        lines.append(f'  xy <= {empty} px: median |p| {np.median(d["p"][lo]):.1f} MeV vs '
                     f'{np.median(d["p"][~lo]):.1f} MeV for the rest; median edep '
                     f'{np.median(d["edep_xy"][lo]):.2f} vs {np.median(d["edep_xy"][~lo]):.2f} MeV')
        lines.append('')
    lines.append('either = min(xy, xz) at or below N (fails in at least one view); '
                 'both = both views at or below N')
    return '\n'.join(lines)


def plot(data, empty, out_path):
    name = 'all' if 'all' in data else next(iter(data))
    d = data[name]
    n_xy, n_xz = d['nnz_xy'], d['nnz_xz']
    n_min = np.minimum(n_xy, n_xz)
    N = len(n_xy)

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                         'xtick.color': TEXT2, 'ytick.color': TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f'photons64 ({name}, {N:,} events): non-zero pixels per event', fontsize=12)
    top = max(n_xy.max(), n_xz.max())
    bins = np.unique(np.round(np.logspace(0, np.log10(top + 1), 60)).astype(int))

    # (a) histogram, log x
    ax = axes[0]
    for arr, c, lab in [(n_xy, C_XY, 'xy'), (n_xz, C_XZ, 'xz')]:
        ax.hist(arr, bins=bins, histtype='step', lw=2, color=c, label=lab)
    ax.axvspan(0.8, empty + 0.5, color='#999999', alpha=0.15, lw=0)
    ax.text(empty ** 0.5, ax.get_ylim()[1] * 0.92, f'nearly empty\n(≤ {empty} px)',
            ha='center', va='top', fontsize=8, color=TEXT2)
    ax.set_xscale('log')
    ax.set_xlabel('non-zero pixels per event')
    ax.set_ylabel('events')
    ax.set_title('(a) distribution', fontsize=10, loc='left')
    ax.legend(frameon=False)

    # (b) cumulative percent of events with <= N pixels
    ax = axes[1]
    xs = np.arange(1, 301)
    for arr, c, lab, ls in [(n_xy, C_XY, 'xy', '-'), (n_xz, C_XZ, 'xz', '-'),
                            (n_min, C_MIN, 'either view (min)', '--')]:
        s = np.sort(arr)
        ax.plot(xs, 100 * np.searchsorted(s, xs, side='right') / N, color=c, lw=2, ls=ls, label=lab)
    for t in (10, 20, 50):
        f = 100 * (n_xy <= t).mean()
        ax.plot([t], [f], 'o', ms=6, color=C_XY, mec='white', mew=1.5, zorder=5)
        ax.annotate(f'{f:.1f}%', (t, f), xytext=(5, -10), textcoords='offset points',
                    fontsize=8, color='#191919')
    ax.set_xscale('log')
    ax.set_xlim(1, 300)
    ax.set_ylim(0, None)
    ax.set_xlabel('N (non-zero pixels)')
    ax.set_ylabel('% of events with ≤ N pixels')
    ax.set_title('(b) cumulative', fontsize=10, loc='left')
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc='upper left')

    # (c) occupancy vs photon energy (xy)
    ax = axes[2]
    ebins = np.linspace(10, 100, 46)
    h = ax.hist2d(d['p'], n_xy, bins=[ebins, bins], norm=LogNorm(), cmap='Blues')
    fig.colorbar(h[3], ax=ax, label='events', pad=0.02)
    mids = 0.5 * (ebins[1:] + ebins[:-1])
    which = np.digitize(d['p'], ebins) - 1
    med = [np.median(n_xy[which == i]) if (which == i).any() else np.nan for i in range(len(mids))]
    ax.plot(mids, med, color='#191919', lw=2, label='median')
    ax.axhline(empty + 0.5, color=C_XZ, lw=1.5, ls='--', label=f'{empty} px')
    ax.set_yscale('log')
    ax.set_xlabel('photon energy |p| (MeV)')
    ax.set_ylabel('non-zero pixels (xy)')
    ax.set_title('(c) xy occupancy vs energy', fontsize=10, loc='left')
    ax.legend(frameon=False, loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='+', default=['val', 'train'])
    ap.add_argument('--batches', type=int, default=0, help='batches per split (0 = all)')
    ap.add_argument('--empty', type=int, default=20, help='"nearly empty" pixel threshold for the plot')
    ap.add_argument('--workers', type=int,
                    default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    ap.add_argument('--plot_only', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    data = {}
    for split in args.splits:
        if args.plot_only:
            data[split] = dict(np.load(cache_path(split)))
        else:
            print(f'{split}: reading with {args.workers} workers ...', flush=True)
            data[split] = compute(split, args.batches, args.workers)
            np.savez(cache_path(split), **data[split])
            print(f'  saved {cache_path(split)}')
    if len(data) > 1:
        data['all'] = {k: np.concatenate([data[s][k] for s in args.splits]) for k in data[args.splits[0]]}

    txt = report(data, args.empty)
    print(txt)
    with open(os.path.join(OUT_DIR, 'photon_occupancy.txt'), 'w') as f:
        f.write(txt + '\n')
    png = os.path.join(OUT_DIR, 'plot_photon_occupancy.png')
    plot(data, args.empty, png)
    print(f'Saved: {png}')


if __name__ == '__main__':
    main()
