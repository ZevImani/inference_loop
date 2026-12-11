#!/usr/bin/env python3
"""
edep_bench_report.py: what independent Geant4 (edep-sim) showers at the TRUE momentum look like, as a
benchmark for the vertex guess and the LDM. CPU only.

Inputs: studies/edep_bench/data/<particle>_truth/ (run_bench.sh; K showers per val event at its true
momentum), the matching inference runs (targets, truths, vertex starts) and
paper_plots/loss_at_truth/loss_at_truth_<particle>.npz (losses of fresh LDM samples at the truth).

Per particle (events with deposited fraction ≥ 0.1, as loss_at_truth.py):
  1. Vertex guess on every Geant4 shower: its error at a fixed true momentum is shower randomness
     alone. Compared with the guess's error on the real val events (the fits' starting points).
  2. Deposited fraction Σ/|p|: real val event vs Geant4 showers at its momentum vs (from FINDINGS) LDM.
  3. Image loss (SW1, suw1 λ10) of each Geant4 shower vs the real event, against the same for fresh LDM
     samples at the truth: if the LDM's showers vary like Geant4's, the two distributions match.
     Also the self-spread E D(X, X') among the K Geant4 showers (the energy-score term).
Writes studies/edep_bench/edep_bench_report.txt and plot_edep_bench_report.png.

    python studies/edep_bench/edep_bench_report.py
"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from protoninfer.initial_guess import vertex_initial_guess  # noqa: E402
from protoninfer.losses import sliced_unbalanced_w1_loss, sliced_wasserstein_loss  # noqa: E402

RUNS = {
    'electron': 'studies/results/electron_val128_renoise_unbal/suw1_l10-const05',
    'photon': 'studies/results/photon_val128_renoise/suw1_l10-const05',
}
SCORES = {'sw': sliced_wasserstein_loss, 'suw1_l10': lambda g, t: sliced_unbalanced_w1_loss(g, t, lam=10.0)}
DEP_CUT = 0.1
SEED = 1000


def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def angle(a, b):
    c = np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def load_sims(particle):
    files = sorted(glob.glob(os.path.join(HERE, 'data', f'{particle}_truth', 'batch_mom_*.npy')),
                   key=lambda f: int(f.rsplit('_', 1)[1][:-4]))
    moms = np.concatenate([np.load(f) for f in files]).astype(float)
    imgs = np.concatenate([np.load(f.replace('batch_mom_', 'batch_')) for f in files]).astype(np.float32)
    return moms, imgs


def analyse(particle):
    root = os.path.join(REPO, RUNS[particle])
    n = 128
    truth = np.array([np.load(f'{root}/events/event_{i:03d}/data_files/truth_mom.npy').reshape(3) for i in range(n)])
    start = np.array([np.load(f'{root}/events/event_{i:03d}/data_files/mom_path.npy').reshape(-1, 3)[0]
                      for i in range(n)])
    tgts = np.array([np.load(f'{root}/events/event_{i:03d}/data_files/target_img.npy') for i in range(n)])
    pt = np.linalg.norm(truth, axis=1)
    dep = tgts.reshape(n, -1).sum(1) / pt
    smoms, simgs = load_sims(particle)
    owner = np.full(len(smoms), -1)
    for i in range(n):
        owner[np.abs(smoms - truth[i]).max(1) < 1e-2] = i
    ldm = np.load(os.path.join(REPO, 'paper_plots/loss_at_truth', f'loss_at_truth_{particle}.npz'))

    rows = dict(i=[], K=[], dep_real=[], dep_sim=[], g_frac=[], g_ang=[], g_fail=[], start_frac=[], start_ang=[])
    loss = {s: dict(sim=[], ldm=[], self=[]) for s in SCORES}
    for i in range(n):
        k = np.nonzero(owner == i)[0]
        if len(k) < 2 or dep[i] < DEP_CUT:
            continue
        rows['i'].append(i)
        rows['K'].append(len(k))
        rows['dep_real'].append(dep[i])
        rows['dep_sim'].append(simgs[k].reshape(len(k), -1).sum(1) / pt[i])
        g = [vertex_initial_guess(im, particle=particle) for im in simgs[k]]
        ok = [x is not None for x in g]
        G = fold(np.array([x[0] for x in g if x is not None]))
        T = fold(truth[i])
        rows['g_frac'].append(np.linalg.norm(G - T, axis=1) / pt[i])
        rows['g_ang'].append(angle(G, T[None]))
        rows['g_fail'].append(1 - np.mean(ok))
        S = fold(start[i])
        rows['start_frac'].append(np.linalg.norm(S - T) / pt[i])
        rows['start_ang'].append(angle(S[None], T[None])[0])
        X = torch.tensor(simgs[k])
        tgt = torch.tensor(tgts[i])
        for s, fn in SCORES.items():
            torch.manual_seed(SEED + i)
            with torch.no_grad():
                loss[s]['sim'].append(fn(X, tgt).numpy())
                # D(x, x') on the event's scale: suw1 is KR(x - x') / |y| (as es_suw1); SW1 is symmetric
                pair = [(fn(tgt + X[b + 1:] - X[b], tgt) if s == 'suw1_l10' else fn(X[b + 1:], X[b])).numpy()
                        for b in range(len(k) - 1)]
            loss[s]['self'].append(np.concatenate(pair).mean())
            loss[s]['ldm'].append(ldm[f'loss_{s}'][i, 0])
    return rows, loss, len(smoms)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lines = ["edep_bench_report: independent Geant4 showers at each val event's true momentum", ""]
    res = {}
    for p in RUNS:
        if not glob.glob(os.path.join(HERE, 'data', f'{p}_truth', 'batch_mom_*.npy')):
            lines.append(f"{p}: no data yet")
            continue
        rows, loss, nsim = analyse(p)
        res[p] = (rows, loss)
        N = len(rows['i'])
        gf = np.concatenate(rows['g_frac'])
        ga = np.concatenate(rows['g_ang'])
        within_f = np.array([np.std(x) for x in rows['g_frac']])
        ds = np.concatenate(rows['dep_sim'])
        lines.append(f"{p}: {nsim} Geant4 showers, {N} events with deposited ≥ {DEP_CUT}, "
                     f"median K = {int(np.median(rows['K']))}")
        lines.append(f"  1. vertex guess, |Δp|/|p| median (pz folded) and 3D angle median:")
        lines.append(f"     on the real val events (the fits' start): {np.median(rows['start_frac']):.3f}, "
                     f"{np.median(rows['start_ang']):.1f}°")
        lines.append(f"     on Geant4 showers at the same true momenta: {np.median(gf):.3f}, {np.median(ga):.1f}°  "
                     f"(guess failed on {np.mean(rows['g_fail']):.1%})")
        lines.append(f"     within-event spread of |Δp|/|p| (std over K showers at ONE momentum): median {np.median(within_f):.3f}")
        lines.append(f"  2. deposited fraction Σ/|p|: real median {np.median(rows['dep_real']):.3f}, Geant4 median "
                     f"{np.median(ds):.3f}; within-event std of Σ/|p| median "
                     f"{np.median([np.std(x) for x in rows['dep_sim']]):.3f}")
        for s in loss:
            sim = np.array([x.mean() for x in loss[s]['sim']])
            ldm = np.array([x.mean() for x in loss[s]['ldm']])
            selfd = np.array(loss[s]['self'])
            lr = np.log(ldm / sim)
            lines.append(f"  3. {s}: loss vs the real event, mean over samples, median over events: Geant4 at truth "
                         f"{np.median(sim):.3f}, LDM at truth {np.median(ldm):.3f}; log(LDM/Geant4) {lr.mean():+.3f} ± "
                         f"{lr.std(ddof=1) / np.sqrt(len(lr)):.3f} (LDM lower in {np.mean(ldm < sim):.0%}); Geant4 self-spread "
                         f"E D(X,X') median {np.median(selfd):.3f}")
        lines.append("")

    if res:
        fig, axes = plt.subplots(len(res), 3, figsize=(13, 3.6 * len(res)), squeeze=False)
        for r, (p, (rows, loss)) in enumerate(res.items()):
            ax = axes[r, 0]
            bins = np.linspace(0, 1.2, 41)
            ax.hist(np.clip(rows['start_frac'], 0, 1.2), bins, density=True, histtype='step', lw=2, color='#f47230',
                    label='vertex guess, real val events')
            ax.hist(np.clip(np.concatenate(rows['g_frac']), 0, 1.2), bins, density=True, histtype='step', lw=2,
                    color='#257de0', label='vertex guess, Geant4 at true p')
            ax.set_xlabel(r'$|\Delta p|/|p|$ (pz folded)')
            ax.set_title(f'{p}: guess error', fontsize=10)
            ax.legend(fontsize=8, frameon=False)
            ax = axes[r, 1]
            b2 = np.linspace(0, 1.2, 41)
            ax.hist(rows['dep_real'], b2, density=True, histtype='step', lw=2, color='#f47230', label='real val events')
            ax.hist(np.concatenate(rows['dep_sim']), b2, density=True, histtype='step', lw=2, color='#257de0',
                    label='Geant4 at true p')
            ax.set_xlabel(r'deposited fraction $\Sigma/|p|$')
            ax.set_title(f'{p}: energy in the crop', fontsize=10)
            ax.legend(fontsize=8, frameon=False)
            ax = axes[r, 2]
            sim = np.array([x.mean() for x in loss['suw1_l10']['sim']])
            ldm = np.array([x.mean() for x in loss['suw1_l10']['ldm']])
            ax.scatter(sim, ldm, s=12, color='#00b894', alpha=0.8, edgecolors='white', linewidths=0.4)
            lim = [0, np.percentile(np.r_[sim, ldm], 98) * 1.05]
            ax.plot(lim, lim, color='0.4', ls='--', lw=0.8)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel('mean suw1 to the real event: Geant4 at true p')
            ax.set_ylabel('same, LDM at true p')
            ax.set_title(f'{p}: LDM vs Geant4 (one point per event)', fontsize=10)
        for ax in axes.flat:
            ax.grid(alpha=0.25, lw=0.5)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        fig.tight_layout()
        out = os.path.join(HERE, 'plot_edep_bench_report.png')
        fig.savefig(out, dpi=160)
        lines.append(f"figure: {out}")
    with open(os.path.join(HERE, 'edep_bench_report.txt'), 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
