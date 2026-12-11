#!/usr/bin/env python3
"""
pixel_cut_check.py: does cutting proton *targets* at the generator's 0.05 MeV pixel threshold change
where the image loss puts |p|?

Background (docs/FINDINGS.md §7, 2026-12-09): simulated images keep pixels >= 0.005 MeV, but the proton
generator zeroes generated pixels < 0.05 MeV (protoninfer/particles.py). In proton targets 20% of lit
pixels but only ~0.24% of the energy lie between the two cuts.

Test (paired, GPU). For each proton event of a finished run (target_img.npy, truth_mom.npy), scan
|p| = s * |p_true| (direction fixed) over SCALES. At every s, draw B fresh pure-noise LDM samples (the
fit's 10-step DDIM chain, as in hypothesis_rescore.py), with the RNG reset to seed + event so every s
and both targets see the same samples. Score each sample against the raw target and against the target
cut at 0.05 MeV, with SW1 (shape only) and suw1 lambda=3 (the proton fit loss: shape + energy).
  - L(truth): mean-of-B loss at s = 1, cut vs raw (mean log ratio +- SEM).
  - s*: per event, the minimum of a parabola through the mean-of-B losses over s (discrete argmin if the
    parabola opens downward), raw vs cut. Delta s* * |p_true| is the |p| pull the cut would cause
    (paired mean +- SEM, MeV/c).

    python studies/study_scripts/pixel_cut_check.py score [--n_events 128] [--B 32]   # GPU, ~15 min
    python studies/study_scripts/pixel_cut_check.py report                            # CPU, reads the npz

Outputs in studies/study_plots/pixel_cut/: pixel_cut_check_<set>.npz, pixel_cut_check.txt,
plot_pixel_cut_check.png.
"""
import argparse
import functools
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
OUT = os.path.join(REPO, 'studies', 'study_plots', 'pixel_cut')

RUNS = {   # the chosen proton config of the joint study (job 60387188); only targets and truths are used
    'val': 'studies/results/val256_joint/suw1_l3-s10_e04',
    'kinked': 'studies/results/kinked256_joint/suw1_l3-s10_e04',
}
SCALES = np.array([0.90, 0.95, 1.00, 1.05, 1.10])
CUT = 0.05                      # proton generator pixel threshold (MeV)
SCORES = ('sw', 'suw1_l3')
TARGETS = ('raw', 'cut')


def npz_path(name):
    return os.path.join(OUT, f'pixel_cut_check_{name}.npz')


def score(args):
    import torch
    from hypothesis_rescore import inference_cfg, sample_sum
    from protoninfer.losses import sliced_unbalanced_w1_loss, sliced_wasserstein_loss
    from studies.common.runner import build_generators
    fns = {'sw': sliced_wasserstein_loss, 'suw1_l3': functools.partial(sliced_unbalanced_w1_loss, lam=3.0)}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        sys.exit('score needs a GPU node')
    os.makedirs(OUT, exist_ok=True)
    gen = None
    for name, rel in RUNS.items():
        root = os.path.join(REPO, rel)
        icfg = inference_cfg(root)
        assert icfg.particle == 'proton', (root, icfg.particle)
        if gen is None:
            gen = build_generators(icfg, device)
        assert abs(gen.particle.pixel_threshold - CUT) < 1e-9, gen.particle.pixel_threshold
        ev_dirs = sorted(d for d in os.listdir(os.path.join(root, 'events')) if d.startswith('event_'))
        n = len(ev_dirs) if args.n_events is None else min(args.n_events, len(ev_dirs))
        loss = {s: np.zeros((n, len(SCALES), len(TARGETS), args.B), np.float32) for s in SCORES}
        truths = np.zeros((n, 3))
        efrac_below = np.zeros(n)
        t0 = time.time()
        for i in range(n):
            dd = os.path.join(root, 'events', ev_dirs[i], 'data_files')
            truth = np.load(os.path.join(dd, 'truth_mom.npy')).reshape(3).astype(float)
            raw = np.load(os.path.join(dd, 'target_img.npy')).astype(np.float32)
            cut = raw * (raw >= CUT)
            efrac_below[i] = 1.0 - cut.sum() / raw.sum()
            truths[i] = truth
            tg = {'raw': torch.tensor(raw, device=device), 'cut': torch.tensor(cut, device=device)}
            for j, s in enumerate(SCALES):
                torch.manual_seed(args.seed + i)
                with torch.no_grad():
                    imgs = sample_sum([gen], [truth * s], args.B, device)
                    for sc in SCORES:
                        for k, t in enumerate(TARGETS):
                            loss[sc][i, j, k] = fns[sc](imgs, tg[t]).float().cpu().numpy()
            if (i + 1) % 16 == 0 or i == n - 1 or i < 2:
                m = loss['suw1_l3'][i, :, :, :].mean(-1)
                print(f"{name} {i + 1}/{n} ({time.time() - t0:.0f} s)  suw1_l3 mean over s, raw: {np.round(m[:, 0], 3)}  cut: {np.round(m[:, 1], 3)}",
                      flush=True)
        np.savez(npz_path(name), truths=truths, efrac_below=efrac_below, scales=SCALES, cut=CUT, B=args.B,
                 seed=args.seed, root=rel, **{f'loss_{s}': v for s, v in loss.items()})
        print(f"saved {npz_path(name)}", flush=True)


def parabola_min(y):
    """s* of a parabola through (SCALES, y); discrete argmin if it opens downward; clipped to the scan."""
    a, b, _ = np.polyfit(SCALES, y, 2)
    if a <= 0:
        return SCALES[int(np.argmin(y))]
    return float(np.clip(-b / (2 * a), SCALES[0], SCALES[-1]))


def mean_sem(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lines = [__doc__.strip().split('\n\n')[0], '',
             f'Targets cut at {CUT} MeV vs raw; |p| scan s = {list(SCALES)}; paired over events.', '']
    res = {}
    for name in RUNS:
        if not os.path.exists(npz_path(name)):
            continue
        d = np.load(npz_path(name), allow_pickle=True)
        pt = np.linalg.norm(d['truths'], axis=1)
        n = len(pt)
        lines.append(f'== {name}: {n} events, B = {int(d["B"])}, seed {int(d["seed"])}, root {d["root"]}')
        ef = d['efrac_below']
        lines.append(f'   energy below the cut: median {100 * np.median(ef):.2f}%, p90 {100 * np.quantile(ef, 0.9):.2f}%, '
                     f'max {100 * ef.max():.2f}%')
        res[name] = {}
        for sc in SCORES:
            L = d[f'loss_{sc}'].mean(-1)                      # (event, s, target)
            i1 = int(np.argmin(np.abs(SCALES - 1)))
            lr = np.log(L[:, i1, 1] / L[:, i1, 0])
            m, e = mean_sem(lr)
            s_raw = np.array([parabola_min(L[i, :, 0]) for i in range(n)])
            s_cut = np.array([parabola_min(L[i, :, 1]) for i in range(n)])
            dmev = (s_cut - s_raw) * pt
            dm, de = mean_sem(dmev)
            off_raw = (s_raw - 1) * pt
            om, oe = mean_sem(off_raw)
            res[name][sc] = dict(L=L, s_raw=s_raw, s_cut=s_cut, dmev=dmev)
            lines += [f'   {sc}:',
                      f'     L(truth) cut/raw: mean log ratio {m:+.4f} +- {e:.4f}  (cut lower in {100 * np.mean(lr < 0):.0f}%)',
                      f'     s* raw: median {np.median(s_raw):.3f}  ((s*-1)|p| mean {om:+.1f} +- {oe:.1f} MeV/c)',
                      f'     s* cut - s* raw: mean {dm:+.2f} +- {de:.2f} MeV/c, median {np.median(dmev):+.2f} MeV/c, '
                      f'|Δ| p90 {np.quantile(np.abs(dmev), 0.9):.2f} MeV/c; '
                      f'mean relative {np.mean(s_cut - s_raw) * 100:+.3f}%']
        lines.append('')
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'pixel_cut_check.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt)

    if not res:
        return
    names = list(res)
    fig, axes = plt.subplots(len(SCORES), len(names) * 2, figsize=(4.2 * len(names) * 2, 3.4 * len(SCORES)),
                             squeeze=False)
    for r, sc in enumerate(SCORES):
        for c, name in enumerate(names):
            q = res[name][sc]
            ax = axes[r, 2 * c]
            norm = q['L'][:, :, 0][:, [int(np.argmin(np.abs(SCALES - 1)))]]
            for k, (t, col) in enumerate(zip(TARGETS, ('#257de0', '#f47230'))):
                y = (q['L'][:, :, k] / norm)
                ax.errorbar(SCALES, y.mean(0), yerr=y.std(0, ddof=1) / np.sqrt(len(y)), color=col, marker='o',
                            ms=4, capsize=2, label=f'{t} target')
            ax.set_xlabel(r'$|p| / |p_\mathrm{true}|$')
            ax.set_ylabel('mean loss / raw loss at truth')
            ax.set_title(f'{name}, {sc}: |p| scan', fontsize=10)
            ax.legend(fontsize=8, frameon=False)
            ax = axes[r, 2 * c + 1]
            ax.hist(q['dmev'], bins=30, color='#00b894')
            ax.axvline(0, color='0.3', lw=0.8)
            m, e = mean_sem(q['dmev'])
            ax.set_xlabel(r'$(s^*_\mathrm{cut} - s^*_\mathrm{raw})\,|p_\mathrm{true}|$ (MeV/$c$)')
            ax.set_ylabel('events')
            ax.set_title(f'{name}, {sc}: |p| pull of the cut, {m:+.2f} ± {e:.2f}', fontsize=10)
    fig.tight_layout()
    png = os.path.join(OUT, 'plot_pixel_cut_check.png')
    fig.savefig(png, dpi=110)
    print(f'saved {png}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--n_events', type=int, default=128)
    s.add_argument('--B', type=int, default=32)
    s.add_argument('--seed', type=int, default=1000)
    sub.add_parser('report')
    args = ap.parse_args()
    score(args) if args.cmd == 'score' else report(args)


if __name__ == '__main__':
    main()
