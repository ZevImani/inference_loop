"""
renoise_kinked_paper.py: paper figure `fig:renoise_kinked` (one kinked proton fitted with and without renoising).

What it shows
    Kinked event 18 of datasets/kinked_tracks/kinked_tracks (kink 39.6 deg, |p| = 428 MeV/c), fitted with the
    final proton config (SUW1 lambda = 3, 40 frames, B = 32) with renoising (renoise step schedule, f from
    1.0 down to 0.4) and without (every sample from pure noise). Top: the target and the best sample of the
    batch at a few iterations, without (top row) and with renoising, over a faint copy of the target; the kink angle of each image
    (two-segment fit, compute_track_stats) is printed under it. Bottom: pz-folded |Delta p| vs iteration.

    Event choice: of the 256 kinked tuning events in studies/results/kinked256_joint, paired by event,
    suw1_l3-s10_e04 (renoising) vs suw1_l3-none (no renoising) has the largest gain on event 18
    (final |Delta p| 4.7 vs 126.6 MeV/c; its final best sample keeps a 34 deg kink, the no-renoising one is
    straight, 9 deg). Run level: mean 75.3 vs 83.8, paired -8.5 +- 2.6 MeV/c, renoising better on 61% of events.

Modes
    GPU (default): reruns event 18 for both arms and seeds SEEDS through studies/run_study.py with
        keep_img_path=true, min_distance=0 and the current final config (target cut at 0.05 MeV), writes
        studies/results/paper_renoise_kinked/{warm,none}-seed{S}/ and a CPU cache next to this script, then
        plots. Needs a GPU: 6 single-event fits, ~1 min each including the model load (~6-8 min total,
        < 8 GB GPU memory, ~2-3 GB host RAM, 1 core).
    --replot: plot from the cache (CPU, seconds).
    --preview: no GPU and no cache needed. Uses the stored joint-study runs (seed 0, Nov 2026 code, uncut
        target): the target, each arm's final best sample, and |Delta p| vs iteration. The joint runs keep
        only the final best image, so the per-iteration images need the GPU mode.

Run from the repo root:
    python paper_plots/renoising/renoise_kinked_paper.py              # GPU node
    python paper_plots/renoising/renoise_kinked_paper.py --replot     # CPU
    python paper_plots/renoising/renoise_kinked_paper.py --preview    # CPU, joint-study data only
Outputs
    paper/images/plot_renoise_kinked_paper.pdf
    paper_plots/renoising/plot_renoise_kinked_paper.png
    paper_plots/renoising/plot_renoise_kinked_paper.txt   (every plotted number, with sources)
    paper_plots/renoising/renoise_kinked_paper_cache.npz  (GPU mode)
"""
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, ListedColormap, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'datasets', 'kinked_tracks', 'val_kinked_tracks'))
from make_kinked_dataset import compute_track_stats  # noqa: E402

OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_renoise_kinked_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_renoise_kinked_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_renoise_kinked_paper.txt')
CACHE = os.path.join(HERE, 'renoise_kinked_paper_cache.npz')

EVENT = 18                                  # index in datasets/kinked_tracks/kinked_tracks (kinked512)
SEEDS = (0, 1, 2)
ITERS = (1, 5, 10, 20, 39)                  # img_path index: 0 = initial guess, 39 = last of 40 frames
RUN_ROOT = 'paper_renoise_kinked'           # under studies/results/
ARMS = {'none': ['inference.renoise.frac=0'], 'warm': []}   # top row first, as the draft's placeholder
JOINT = os.path.join(ROOT, 'studies', 'results', 'kinked256_joint')
JOINT_RUNS = {'none': 'suw1_l3-none', 'warm': 'suw1_l3-s10_e04'}

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
TARGET_TINT = '#d6d5cc'
TRACK_CMAP = LinearSegmentedColormap.from_list('track', ['#8c8c86', '#000000'])
ARM_STYLE = {'warm': (BLUE, 'renoising'), 'none': (ORANGE, 'no renoising')}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def folded_dp(mom_path, truth):
    m, t = np.asarray(mom_path, float), np.asarray(truth, float).ravel()
    return np.sqrt(((m[:, :2] - t[:2]) ** 2).sum(1) + (np.abs(m[:, 2]) - abs(t[2])) ** 2)


def kink(img):
    s = compute_track_stats(np.asarray(img, float))
    return np.nan if s is None else float(s[0])


# ── GPU: rerun the event ────────────────────────────────────────────────────────
def run_gpu():
    import torch
    if not torch.cuda.is_available():
        sys.exit('needs a GPU (run on a compute node), or use --replot / --preview')
    out = {}
    for arm, extra in ARMS.items():
        for s in SEEDS:
            name = f'{RUN_ROOT}/{arm}-seed{s}'
            cmd = [sys.executable, os.path.join(ROOT, 'studies', 'run_study.py'), '-c', 'kinked',
                   'n_events=1', f'event_offset={EVENT}', f'seed={s}', f'run_name={name}', 'keep_img_path=true',
                   'inference.min_distance=0'] + extra
            print('running', ' '.join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            d = os.path.join(ROOT, 'studies', 'results', name, 'events', 'event_000', 'data_files')
            imgs = torch.load(os.path.join(d, 'img_path.pt'), map_location='cpu').numpy()
            out[f'{arm}_s{s}_imgs'] = imgs.astype(np.float32)
            out[f'{arm}_s{s}_mom'] = np.load(os.path.join(d, 'mom_path.npy'))
            out[f'{arm}_s{s}_loss'] = np.load(os.path.join(d, 'dist_path.npy'))
            out['truth'] = np.load(os.path.join(d, 'truth_mom.npy')).ravel()
            out['target'] = np.load(os.path.join(d, 'target_img.npy'))
    np.savez(CACHE, seeds=np.array(SEEDS), iters=np.array(ITERS), event=EVENT, **out)


def load_cache():
    z = np.load(CACHE)
    seeds = [int(s) for s in z['seeds']]
    data = {'truth': z['truth'], 'target': z['target'], 'seeds': seeds, 'source': CACHE}
    for arm in ARMS:
        data[arm] = {s: {'imgs': z[f'{arm}_s{s}_imgs'], 'mom': z[f'{arm}_s{s}_mom'],
                         'loss': z[f'{arm}_s{s}_loss']} for s in seeds}
    return data


def load_preview():
    data = {'seeds': [0], 'source': JOINT}
    for arm, run in JOINT_RUNS.items():
        d = os.path.join(JOINT, run, 'events', f'event_{EVENT:03d}', 'data_files')
        data['truth'] = np.load(os.path.join(d, 'truth_mom.npy')).ravel()
        data['target'] = np.load(os.path.join(d, 'target_img.npy'))
        data[arm] = {0: {'best': np.load(os.path.join(d, 'best_img.npy')),
                         'mom': np.load(os.path.join(d, 'mom_path.npy')),
                         'loss': np.load(os.path.join(d, 'dist_path.npy'))}}
    return data


# ── plotting ─────────────────────────────────────────────────────────────────────
def crop_box(target, margin=5, min_size=34):
    ys, xs = np.nonzero(target > 0.05)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    size = max(min_size, ys.max() - ys.min() + 2 * margin, xs.max() - xs.min() + 2 * margin)
    y0 = int(np.clip(round(cy - size / 2), 0, 64 - size)); x0 = int(np.clip(round(cx - size / 2), 0, 64 - size))
    return slice(y0, y0 + int(size)), slice(x0, x0 + int(size))


def draw(ax, img, target, norm, box, is_target=False):
    tint = ListedColormap(['#ffffff00', TARGET_TINT])
    if not is_target:
        ax.imshow((target[box] > 0).astype(float), cmap=tint, vmin=0, vmax=1, interpolation='nearest')
    ax.imshow(np.ma.masked_less_equal(img[box], 0), cmap=TRACK_CMAP, norm=norm, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK if is_target else GRID); s.set_linewidth(0.8)


def plot(data, preview):
    target, truth = data['target'], data['truth']
    box = crop_box(target)
    if preview:
        cols = [('best', None)]
        img_of = {arm: [data[arm][0]['best']] for arm in ARMS}
    else:
        cols = [(f'{k}', k) for k in ITERS]
        img_of = {arm: [data[arm][0]['imgs'][k] for k in ITERS] for arm in ARMS}
    vmax = max([target.max()] + [im.max() for arm in ARMS for im in img_of[arm]])
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)

    # layout in inches
    W = 3.4
    if preview:                      # one row: target | warm best | none best
        w, gap, x0 = 0.78, 0.25, 0.47
        H_img = 0.20 + w + 0.16
    else:                            # target column + two rows of iterations
        n = len(cols)
        x0, gap, gap_t, rlab = 0.05, 0.035, 0.10, 0.17
        w = (W - x0 - rlab - gap_t - (n - 1) * gap) / (n + 1)
        H_img = 0.30 + 2 * (w + 0.13) + 0.04
    H_curve, b_curve = 1.05, 0.33
    H = H_img + 0.12 + H_curve + b_curve
    fig = plt.figure(figsize=(W, H))

    def add(x, y, ww, hh):           # inches from bottom left
        return fig.add_axes([x / W, y / H, ww / W, hh / H])

    def kink_label(ax, k):
        if not np.isfinite(k):   # track too short to score (iteration 1)
            return
        ax.text(0.5, -0.04, f'{k:.0f}°', transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=INK2)

    kinks = {arm: [] for arm in ARMS}
    kt = kink(target)
    if preview:
        y = H - 0.20 - w
        ax = add(x0, y, w, w); draw(ax, target, target, norm, box, is_target=True); kink_label(ax, kt)
        ax.set_title('target', fontsize=7.5, color=INK, pad=2, fontweight='bold')
        for c, arm in enumerate(ARMS):
            col, lab = ARM_STYLE[arm]
            ax = add(x0 + (c + 1) * (w + gap), y, w, w)
            im = img_of[arm][0]
            draw(ax, im, target, norm, box)
            k = kink(im); kinks[arm].append(k); kink_label(ax, k)
            ax.set_title(lab, fontsize=7.5, color=col, pad=2)
    else:
        y_top = H - 0.30 - w
        y_rows = [y_top, y_top - w - 0.13]
        ax = add(x0, (y_rows[0] + y_rows[1]) / 2, w, w)
        draw(ax, target, target, norm, box, is_target=True); kink_label(ax, kt)
        ax.set_title('target', fontsize=7.5, color=INK, pad=2, fontweight='bold')
        xs = [x0 + w + gap_t + c * (w + gap) for c in range(n)]
        for r, arm in enumerate(ARMS):
            col, lab = ARM_STYLE[arm]
            for c, ((clab, _), im) in enumerate(zip(cols, img_of[arm])):
                ax = add(xs[c], y_rows[r], w, w)
                draw(ax, im, target, norm, box)
                k = kink(im); kinks[arm].append(k); kink_label(ax, k)
                if r == 0:
                    ax.set_title(clab, fontsize=7, color=INK, pad=1.5)
            fig.text((xs[-1] + w + 0.04) / W, (y_rows[r] + w / 2) / H, lab, rotation=90, ha='left', va='center',
                     fontsize=6, color=col)
        fig.text((xs[0] + xs[-1] + w) / 2 / W, (H - 0.04) / H, 'iteration', ha='center', va='top',
                 fontsize=7.5, color=INK)

    # |Δp| vs iteration
    ax = add(0.47, b_curve, W - 0.47 - 0.08, H_curve)
    dps = {}
    for arm in ARMS:
        col, lab = ARM_STYLE[arm]
        dps[arm] = {}
        for s in data['seeds']:
            dp = folded_dp(data[arm][s]['mom'], truth)
            dps[arm][s] = dp
            main = s == data['seeds'][0]
            ax.plot(np.arange(len(dp)), dp, color=col, lw=1.5 if main else 0.8, alpha=1 if main else 0.45,
                    label=lab if main else None, zorder=3 if main else 2)
    if not preview:
        for k in ITERS:
            ax.axvline(k, color=GRID, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(0, len(dp) - 1); ax.set_ylim(0, None)
    ax.set_xlabel('iteration', labelpad=1.5)
    ax.set_ylabel(r'$|\Delta\mathbf{p}|$ (MeV/$c$)')
    ax.grid(True, axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='upper right', fontsize=7, frameon=False, handlelength=1.6)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    write_txt(data, preview, cols, kinks, kt, dps)
    print('saved', OUT_PDF, OUT_PNG, OUT_TXT)


def write_txt(data, preview, cols, kinks, kt, dps):
    t = data['truth']
    with open(OUT_TXT, 'w') as fh:
        fh.write(f"Kinked proton fitted with and without renoising (renoise_kinked_paper.py, "
                 f"{'PREVIEW from the joint-study runs' if preview else 'GPU rerun'}).\n"
                 f"Source: {os.path.relpath(data['source'], ROOT)}\n"
                 f"Event {EVENT} of datasets/kinked_tracks/kinked_tracks; truth p = ({t[0]:.1f}, {t[1]:.1f}, "
                 f"{t[2]:.1f}) MeV/c, |p| = {np.linalg.norm(t):.1f}. |Delta p| has pz folded.\n"
                 "Kink angle = two-segment fit of compute_track_stats (make_kinked_dataset.py).\n")
        if preview:
            fh.write(f"Runs: {JOINT_RUNS} (job 60387188; seed 0; Nov-14 code; target uncut; min_distance 0).\n")
        else:
            fh.write(f"Runs: studies/results/{RUN_ROOT}/{{warm,none}}-seed{{{','.join(map(str, data['seeds']))}}} "
                     "(final config, target cut 0.05 MeV, min_distance 0). Images: seed "
                     f"{data['seeds'][0]}.\n")
        fh.write(f"\nTarget kink angle: {kt:.1f} deg\n")
        fh.write("Kink angle of the shown best samples (deg):\n")
        for arm in ARMS:
            fh.write(f"  {arm:5s} " + '  '.join(f"{c[0]}: {k:.1f}" for c, k in zip(cols, kinks[arm])) + '\n')
        if not preview:
            fh.write("Kink angle of the best sample at every iteration (seed 0):\n")
            for arm in ARMS:
                ks = [kink(im) for im in data[arm][data['seeds'][0]]['imgs']]
                fh.write(f"  {arm:5s} " + ' '.join(f"{k:.0f}" for k in ks) + '\n')
        fh.write("\n|Delta p| (MeV/c) per iteration (index 0 = initial guess):\n")
        for arm in ARMS:
            for s, dp in dps[arm].items():
                fh.write(f"  {arm:5s} seed {s}: " + ' '.join(f"{x:.1f}" for x in dp) + '\n')
        fh.write("\nBatch-best loss per iteration:\n")
        for arm in ARMS:
            for s in data['seeds']:
                fh.write(f"  {arm:5s} seed {s}: " + ' '.join(f"{x:.3f}" for x in data[arm][s]['loss']) + '\n')
        fh.write("\nFinal |Delta p|: " + '; '.join(
            f"{arm} " + ', '.join(f"{dps[arm][s][-1]:.1f}" for s in dps[arm]) for arm in ARMS) + '\n')
        fh.write("\nEvent choice (kinked256_joint, seed 0, 256 events, pz folded, final step): suw1_l3-s10_e04 vs "
                 "suw1_l3-none mean 75.3 vs 83.8, paired -8.5 +- 2.6 MeV/c, renoising better on 61% of events; "
                 "event 18 has the largest paired gain (4.7 vs 126.6).\n")


def main():
    if '--preview' in sys.argv:
        return plot(load_preview(), preview=True)
    if '--replot' not in sys.argv:
        run_gpu()
    plot(load_cache(), preview=False)


if __name__ == '__main__':
    main()
