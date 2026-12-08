"""
Every electron run on one page, scored on the two metrics that matter:

  momentum   median |Δp| / |p_true| of the FINAL momentum, pz folded to |pz| for every run (one xy view
             cannot tell pz from −pz; the dual run is folded too so it is scored the same way)
  image      median sliced-Wasserstein distance between the final image and the target, re-scored with the
             same sliced_wasserstein_loss for every run (summary/eval.npz from compare_options.py --eval),
             so runs trained on sliced_uw1 / sw_mass / uemd are on the same scale as SW runs

Each results/electron_*/<tag> run is counted once (symlinked aliases are folded into one row and listed).
Error bars: bootstrap 68% interval of the median (≈ ±1σ). Runs with fewer than 128 events are marked (n=..).

Output (studies/study_plots/electron_all_runs/):
  plot_electron_all_runs.png   (a) image SW vs momentum error, one point per run, Pareto front labelled;
                               (b, c) every run ranked by momentum error, with its SW alongside
  electron_all_runs.txt        the same numbers as a table

CPU only, reads small numpy files:
    python studies/study_scripts/electron_all_runs.py
"""
import argparse
import glob
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STUDIES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(STUDIES_DIR, 'results')

# Categorical slots 1-4 in fixed order; same loss colors as electron_power_report.py
LOSS_COLOR = {'sw': '#2a78d6', 'sliced_uw1': '#eb6834', 'uemd': '#1baf7a', 'sw_mass': '#eda100'}
LOSS_LABEL = {'sw': 'SW', 'sliced_uw1': 'sliced_uw1', 'uemd': 'uemd', 'sw_mass': 'sw_mass'}
START_MARKER = {'vertex': 'o', 'other |p| init': 's', 'jittered start': '^', 'random start': 'X',
                'truth pz (oracle)': 'D', 'dual view (xy+xz)': 'P'}
INK, MUTED, SURFACE, GRID = '#1a1a19', '#7a7a74', '#fcfcfb', '#e4e4e0'
rng = np.random.default_rng(0)


def start_type(cfg):
    if str(cfg.get('study')).startswith('dual'):
        return 'dual view (xy+xz)'
    i = cfg['inference']['init']
    if i.get('truth_pz'):
        return 'truth pz (oracle)'
    if i.get('method') == 'random':
        return 'random start'
    if i.get('angle_jitter_deg') or i.get('pmag_jitter'):
        return 'jittered start'
    if i.get('use_pmag') or i.get('fixed_pmag') is not None:
        return 'other |p| init'
    return 'vertex'


def boot_median(x, n=2000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return np.median(x), np.percentile(m, 16), np.percentile(m, 84)


def load_run(d):
    cfg = yaml.safe_load(open(os.path.join(d, 'config.yaml')))
    sw = np.load(os.path.join(d, 'summary', 'eval.npz'))['sw']
    fin, ini, tru = [], [], []
    for ev in sorted(glob.glob(os.path.join(d, 'events', 'event_*', 'data_files'))):
        mp = np.load(os.path.join(ev, 'mom_path.npy')).reshape(-1, 3)
        fin.append(mp[-1])
        ini.append(mp[0])
        tru.append(np.load(os.path.join(ev, 'truth_mom.npy')).reshape(3))
    fold = lambda a: np.column_stack([a[:, 0], a[:, 1], np.abs(a[:, 2])])
    fin, ini, tru = fold(np.array(fin)), fold(np.array(ini)), fold(np.array(tru))
    tm = np.linalg.norm(tru, axis=1)
    assert len(sw) == len(fin), d
    return dict(cfg=cfg, loss=cfg['inference']['loss']['name'], start=start_type(cfg), n=len(fin),
                frac=np.linalg.norm(fin - tru, axis=1) / tm, frac0=np.linalg.norm(ini - tru, axis=1) / tm,
                sw=np.asarray(sw, float))


def collect(results):
    runs = {}
    for d in sorted(glob.glob(os.path.join(results, 'electron_*', '*'))):
        if not (os.path.isfile(os.path.join(d, 'config.yaml'))
                and os.path.isfile(os.path.join(d, 'summary', 'eval.npz'))):
            continue
        name = os.path.relpath(d, results).replace('electron_', '', 1)
        real = os.path.realpath(d)
        if real in runs:
            runs[real]['aliases'].append(name)
            continue
        r = load_run(d)
        # separate run dirs with event-for-event identical results (deterministic re-runs) are one run
        dup = next((o for o in runs.values() if o['n'] == r['n'] and np.array_equal(o['frac'], r['frac'])
                    and np.array_equal(o['sw'], r['sw'])), None)
        if dup is not None:
            dup['aliases'].append(name)
            runs[real] = dup
            continue
        r['aliases'] = [name]
        runs[real] = r
    out, seen = [], set()
    for r in runs.values():
        if id(r) in seen:
            continue
        seen.add(id(r))
        r['name'] = r['aliases'][0] + (f" (n={r['n']})" if r['n'] != 128 else '')
        r['mom'] = boot_median(r['frac'])
        r['img'] = boot_median(r['sw'])
        out.append(r)
    return out


def pareto(runs):
    """Runs not beaten on both median SW and median momentum error by any other run."""
    front = []
    for r in runs:
        if not any(o is not r and o['img'][0] <= r['img'][0] and o['mom'][0] <= r['mom'][0]
                   and (o['img'][0] < r['img'][0] or o['mom'][0] < r['mom'][0]) for o in runs):
            front.append(r)
    return sorted(front, key=lambda r: r['img'][0])


def draw_point(ax, x, y, r, ms=8, xerr=None, yerr=None):
    if xerr is not None or yerr is not None:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt='none', ecolor=LOSS_COLOR[r['loss']], alpha=0.45,
                    elinewidth=1, capsize=0, zorder=2)
    ax.plot(x, y, START_MARKER[r['start']], color=LOSS_COLOR[r['loss']], ms=ms, mec=SURFACE, mew=1.2,
            ls='none', zorder=3)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors='#3d3d3a', labelsize=8)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot(runs, vertex_ref, path):
    order = sorted(runs, key=lambda r: r['mom'][0])
    nrow = len(order)
    fig = plt.figure(figsize=(17, max(9, 0.21 * nrow + 1.6)), facecolor=SURFACE)
    gl = fig.add_gridspec(2, 1, height_ratios=[1, 0.62], hspace=0.16, left=0.05, right=0.41, top=0.95,
                          bottom=0.04)
    gr = fig.add_gridspec(1, 2, wspace=0.06, left=0.565, right=0.985, top=0.95, bottom=0.04)

    # (a) scatter, zoomed on the bulk of the runs; runs beyond the frame are listed in a box
    ax = fig.add_subplot(gl[0])
    style(ax)
    XMAX, YMAX = 0.9, 1.0
    off = []
    for r in runs:
        m, i = r['mom'], r['img']
        if i[0] > XMAX or m[0] > YMAX:
            off.append(r)
            continue
        draw_point(ax, i[0], m[0], r, ms=8, xerr=[[i[0] - i[1]], [i[2] - i[0]]],
                   yerr=[[m[0] - m[1]], [m[2] - m[0]]])
    front = pareto(runs)
    ax.plot([r['img'][0] for r in front], [r['mom'][0] for r in front], color=INK, lw=1, ls=':', zorder=1)
    for k, r in enumerate(front, 1):
        ax.annotate(str(k), (r['img'][0], r['mom'][0]), textcoords='offset points', xytext=(-3, -14),
                    fontsize=8, color=INK, fontweight='bold', ha='center')
    ax.set_xlim(0.28, XMAX)
    ax.set_ylim(0.33, YMAX)
    ax.axhline(vertex_ref, color=INK, lw=1.2, ls='--', zorder=1)
    ax.text(XMAX - 0.01, vertex_ref - 0.008, f'vertex start, no fit ({vertex_ref:.3f})', ha='right', va='top',
            fontsize=8, color=INK)
    if off:
        ax.text(0.985, 0.985, 'off scale:\n' + '\n'.join(
            f"{r['name']}  SW {r['img'][0]:.2f}, |Δp|/|p| {r['mom'][0]:.2f}" for r in off),
            transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#3d3d3a',
            bbox=dict(boxstyle='round,pad=0.4', fc=SURFACE, ec=GRID))
    ax.set_xlabel('median final sliced-Wasserstein distance to target  (lower = better image match)', fontsize=9)
    ax.set_ylabel('median |Δp| / |p|, final momentum, |pz| folded  (lower = better)', fontsize=9)
    ax.set_title('(a) image match vs momentum, one point per run; dotted = Pareto front',
                 fontsize=10, loc='left', color=INK)

    # legend panel under the scatter
    lax = fig.add_subplot(gl[1])
    lax.axis('off')
    h1 = [Line2D([], [], marker='o', ls='none', color=c, mec=SURFACE, ms=9, label=LOSS_LABEL[k])
          for k, c in LOSS_COLOR.items() if any(r['loss'] == k for r in runs)]
    h2 = [Line2D([], [], marker=m, ls='none', color=MUTED, mec=SURFACE, ms=9, label=k)
          for k, m in START_MARKER.items() if any(r['start'] == k for r in runs)]
    l1 = lax.legend(handles=h1, title='loss trained on (color)', loc='upper left', fontsize=8.5,
                    title_fontsize=9, frameon=False)
    lax.add_artist(l1)
    lax.legend(handles=h2, title='starting point (marker)', loc='upper left', bbox_to_anchor=(0.27, 1),
               fontsize=8.5, title_fontsize=9, frameon=False)
    key = 'Pareto front (left to right):\n' + '\n'.join(f"{k}  {r['name']}" for k, r in enumerate(front, 1))
    lax.text(0.62, 0.97, key, transform=lax.transAxes, fontsize=7.5, color=INK, va='top')
    lax.text(0.0, 0.08, "Bars: bootstrap 68% interval of the median.  SW re-scored with one sliced_wasserstein_loss"
             " for every run.\nRuns that are the same run under several names (symlinks or identical results)"
             " are one row;\nthe aliases are listed in electron_all_runs.txt.",
             transform=lax.transAxes, fontsize=7.5, color='#3d3d3a', va='bottom')

    # (b, c) ranked rows
    y = np.arange(nrow)[::-1]
    axm = fig.add_subplot(gr[0])
    axs = fig.add_subplot(gr[1], sharey=axm)
    for a in (axm, axs):
        style(a)
        a.grid(axis='y', visible=False)
    for yy, r in zip(y, order):
        m, i = r['mom'], r['img']
        draw_point(axm, m[0], yy, r, ms=6.5, xerr=[[m[0] - m[1]], [m[2] - m[0]]])
        draw_point(axs, i[0], yy, r, ms=6.5, xerr=[[i[0] - i[1]], [i[2] - i[0]]])
    axm.axvline(vertex_ref, color=INK, lw=1.2, ls='--')
    axm.set_yticks(y)
    axm.set_yticklabels([r['name'] for r in order], fontsize=7)
    axm.set_ylim(-0.7, nrow - 0.3)
    plt.setp(axs.get_yticklabels(), visible=False)
    axm.set_xlabel('median |Δp| / |p|  (|pz| folded)', fontsize=9)
    axs.set_xlabel('median final SW distance', fontsize=9)
    axm.set_title('(b) momentum error, ranked (best on top);\ndashed = vertex start', fontsize=10, loc='left',
                  color=INK)
    axs.set_title('(c) final SW distance, same rows', fontsize=10, loc='left', color=INK)

    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {path}")


def table(runs, vertex_ref):
    order = sorted(runs, key=lambda r: r['mom'][0])
    lines = ["All electron runs ranked by final momentum error (median |Δp|/|p|, |pz| folded). "
             "[lo, hi] = bootstrap 68% of the median.",
             f"Vertex start (no fit), median |Δp|/|p| = {vertex_ref:.3f}", '',
             f"{'run':42s} {'loss':11s} {'start':18s} {'n':>4s} {'|Δp|/|p|':>9s} {'[lo, hi]':>15s}"
             f" {'SW':>7s} {'[lo, hi]':>15s}  aliases", '-' * 140]
    for r in order:
        m, i = r['mom'], r['img']
        lines.append(f"{r['aliases'][0]:42s} {r['loss']:11s} {r['start']:18s} {r['n']:4d} {m[0]:9.3f}"
                     f" [{m[1]:.3f}, {m[2]:.3f}] {i[0]:7.3f} [{i[1]:.3f}, {i[2]:.3f}]  {', '.join(r['aliases'][1:])}")
    lines += ['', 'Pareto front (no run is better on both): ' + ', '.join(r['aliases'][0] for r in pareto(runs))]
    mo, sw = np.array([r['mom'][0] for r in runs]), np.array([r['img'][0] for r in runs])
    rk = lambda a: np.argsort(np.argsort(a))
    lines.append(f"Spearman rank correlation across runs, median SW vs median momentum error: "
                 f"{np.corrcoef(rk(mo), rk(sw))[0, 1]:+.2f}")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=RESULTS)
    ap.add_argument('--out', default=os.path.join(STUDIES_DIR, 'study_plots', 'electron_all_runs'))
    args = ap.parse_args()
    runs = collect(args.results)
    if not runs:
        sys.exit('no electron runs with summary/eval.npz found')
    # vertex-start reference: the initial guess of the 128-event single-view vertex runs (identical for all)
    ref = [np.median(r['frac0']) for r in runs if r['start'] == 'vertex' and r['n'] == 128]
    vertex_ref = float(np.median(ref))
    os.makedirs(args.out, exist_ok=True)
    text = table(runs, vertex_ref)
    with open(os.path.join(args.out, 'electron_all_runs.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)
    plot(runs, vertex_ref, os.path.join(args.out, 'plot_electron_all_runs.png'))


if __name__ == '__main__':
    main()
