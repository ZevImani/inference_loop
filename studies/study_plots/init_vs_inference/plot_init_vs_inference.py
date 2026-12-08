"""Recovered-vs-truth scatter and residual histograms for one run, overlaying the
initial guess (step 0 of mom_path) and the inference result (final step, i.e.
summary.npz final_momentum). Single xy image => pz is folded to |pz|.

Usage:
    python plot_init_vs_inference.py [run_dir] [--est final|best]
      run_dir default: studies/results/electron_val128_unbal_lam/swmass_l3
      --est best uses the lowest-loss step (argmin dist_path) instead of the final step.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIES = os.path.dirname(os.path.dirname(HERE))
DEFAULT_RUN = os.path.join(STUDIES, 'results', 'electron_val128_unbal_lam', 'swmass_l3')

C_INF, C_INIT = 'tab:blue', 'tab:orange'


def load_run(run_dir, est):
    ev_dir = os.path.join(run_dir, 'events')
    init, inf, truth = [], [], []
    for name in sorted(os.listdir(ev_dir)):
        d = os.path.join(ev_dir, name, 'data_files')
        moms = np.load(os.path.join(d, 'mom_path.npy')).reshape(-1, 3)
        idx = int(np.argmin(np.load(os.path.join(d, 'dist_path.npy')))) if est == 'best' else -1
        init.append(moms[0]); inf.append(moms[idx])
        truth.append(np.load(os.path.join(d, 'truth_mom.npy')).reshape(3))
    return np.array(init), np.array(inf), np.array(truth)


def components(mom):
    """px, py, |pz|, |p|"""
    return [mom[:, 0], mom[:, 1], np.abs(mom[:, 2]), np.linalg.norm(mom, axis=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', nargs='?', default=DEFAULT_RUN)
    ap.add_argument('--est', choices=['final', 'best'], default='final')
    args = ap.parse_args()

    init, inf, truth = load_run(args.run_dir, args.est)
    T, I, F = components(truth), components(init), components(inf)
    labels = [r'$p_x$', r'$p_y$', r'$|p_z|$', r'$|\mathbf{p}|$']
    inf_lbl = 'inference (final)' if args.est == 'final' else 'inference (best loss)'

    run = os.path.relpath(args.run_dir, os.path.join(STUDIES, 'results'))
    tag = run.replace(os.sep, '_') + ('' if args.est == 'final' else '_best')

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    for k, lbl in enumerate(labels):
        # recovered vs truth
        ax = axes[0, k]
        lo = min(T[k].min(), I[k].min(), F[k].min()); hi = max(T[k].max(), I[k].max(), F[k].max())
        for y, c, name in [(I[k], C_INIT, 'initial guess'), (F[k], C_INF, inf_lbl)]:
            r = np.corrcoef(T[k], y)[0, 1]
            ax.scatter(T[k], y, s=14, alpha=0.55, color=c, label=f'{name}  r={r:.2f}', rasterized=True)
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        ax.set_xlabel(f'truth {lbl}  [MeV]'); ax.set_ylabel(f'recovered {lbl}  [MeV]')
        ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=0.3)

        # residual histogram
        ax = axes[1, k]
        dI, dF = I[k] - T[k], F[k] - T[k]
        lim = np.percentile(np.abs(np.r_[dI, dF]), 99)
        bins = np.linspace(-lim, lim, 31)
        for d, c, name in [(dI, C_INIT, 'initial guess'), (dF, C_INF, inf_lbl)]:
            ax.hist(np.clip(d, -lim, lim), bins=bins, histtype='step', lw=1.8, color=c,
                    label=f'{name}\nmean={d.mean():+.1f}  MAE={np.abs(d).mean():.1f}')
            ax.axvline(d.mean(), color=c, lw=1.2, ls=':')
        ax.axvline(0, color='k', lw=1, ls='--')
        ax.set_xlabel(rf'$\Delta {lbl[1:-1]}$  (recovered − truth)  [MeV]')
        ax.set_ylabel('events'); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    rel = lambda m: np.median(np.linalg.norm(np.c_[m[:, :2], np.abs(m[:, 2])] -
                                             np.c_[truth[:, :2], np.abs(truth[:, 2])], axis=1)
                              / np.linalg.norm(truth, axis=1))
    fig.suptitle(f'{run}: initial guess vs inference ({len(truth)} events)   '
                 f'median |Δp|/|p|: init {rel(init):.3f}, inference {rel(inf):.3f}', fontsize=13)
    fig.tight_layout()
    out = os.path.join(HERE, f'plot_init_vs_inference_{tag}.png')
    fig.savefig(out, dpi=150)
    print('Saved:', out)


if __name__ == '__main__':
    main()
