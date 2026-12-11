#!/usr/bin/env python3
"""
oracle_report.py: the truth / initial guess / fit comparison of paper_plots/loss_at_truth/, with
independent Geant4 showers (edep-sim) in place of LDM samples. CPU only.

Physics instead of the LDM: if Geant4 also scores the fit's momentum as well as or better than the truth,
and the initial guess (~38% off) the same as the truth, one image of a shower carries too little
information about p for this loss, whatever the generator. If Geant4 scores the truth clearly best, the
LDM's dependence on p is what fails.

Inputs: studies/edep_bench/data/<particle>_{truth,init,fit}/ (run_bench.sh, K showers per momentum),
macros/<particle>_<which>_moms.npy, the real targets from the runs, and
paper_plots/loss_at_truth/loss_at_truth_<particle>.npz (the same comparison with LDM samples).
Scores per event and momentum: mean over the K showers of SW1 and suw1 λ10, and the energy scores
es_sw / es_suw1 (all pairs). Events with deposited fraction ≥ 0.1, and at least 8 showers at each momentum.
Writes studies/edep_bench/oracle_report.txt. Uses a GPU if present (minutes); one CPU core takes > 10 min.

    python studies/edep_bench/oracle_report.py
"""
import functools
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from protoninfer.losses import (energy_score_suw1_loss, energy_score_sw_loss, sliced_unbalanced_w1_loss,  # noqa: E402
                                sliced_wasserstein_loss)

RUNS = {
    'electron': 'studies/results/electron_val128_renoise_unbal/suw1_l10-const05',
    'photon': 'studies/results/photon_val128_renoise/suw1_l10-const05',
}
WHENS = ('truth', 'init', 'fit')
SCORES = {'sw': sliced_wasserstein_loss,
          'suw1_l10': functools.partial(sliced_unbalanced_w1_loss, lam=10.0),
          'es_sw': energy_score_sw_loss,
          'es_suw1_l10': functools.partial(energy_score_suw1_loss, lam=10.0)}
DEP_CUT, K_MIN = 0.1, 8
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'   # all-pairs suw1 is slow on one CPU core


def load(particle, which):
    files = sorted(glob.glob(os.path.join(HERE, 'data', f'{particle}_{which}', 'batch_mom_*.npy')))
    moms = np.concatenate([np.load(f) for f in files]).astype(float)
    imgs = np.concatenate([np.load(f.replace('batch_mom_', 'batch_')) for f in files]).astype(np.float32)
    want = np.load(os.path.join(HERE, 'macros', f'{particle}_{which}_moms.npy'))
    owner = np.full(len(moms), -1)
    for i, m in enumerate(want):
        owner[np.abs(moms - m).max(1) < 1e-2] = i
    return imgs, owner


def pw(d):
    return f"{d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f} (first lower in {np.mean(d < 0):.0%})"


def main():
    lines = ["oracle_report: truth / init / fit scored with independent Geant4 showers (K per momentum) vs the real event",
             "Mean log ratios over events, ± SEM. Compare with the LDM numbers from loss_at_truth (same events).", ""]
    for p, rel in RUNS.items():
        if not all(glob.glob(os.path.join(HERE, 'data', f'{p}_{w}', 'batch_mom_*.npy')) for w in WHENS):
            lines.append(f"{p}: data missing")
            continue
        root = os.path.join(REPO, rel)
        tg = np.array([np.load(f'{root}/events/event_{i:03d}/data_files/target_img.npy') for i in range(128)])
        tr = np.array([np.load(f'{root}/events/event_{i:03d}/data_files/truth_mom.npy').reshape(3) for i in range(128)])
        dep = tg.reshape(128, -1).sum(1) / np.linalg.norm(tr, axis=1)
        data = {w: load(p, w) for w in WHENS}
        ldm = np.load(os.path.join(REPO, 'paper_plots/loss_at_truth', f'loss_at_truth_{p}.npz'))
        G = {s: [] for s in SCORES}
        L = {s: [] for s in SCORES}
        used = []
        for i in range(128):
            ks = [np.nonzero(data[w][1] == i)[0] for w in WHENS]
            if dep[i] < DEP_CUT or min(len(k) for k in ks) < K_MIN:
                continue
            used.append(i)
            tgt = torch.tensor(tg[i], device=DEV)
            for s, fn in SCORES.items():
                with torch.no_grad():
                    G[s].append([float(fn(torch.tensor(data[w][0][k], device=DEV), tgt).mean()) for w, k in zip(WHENS, ks)])
                if f'loss_{s}' in ldm.files:
                    L[s].append(ldm[f'loss_{s}'][i].mean(1))
        lines.append(f"{p}: {len(used)} events (deposited ≥ {DEP_CUT}, ≥ {K_MIN} showers at each momentum)")
        for s in SCORES:
            g = np.array(G[s])
            row = f"  {s:12s} Geant4: init vs truth {pw(np.log(g[:, 1] / g[:, 0]))};  fit vs truth {pw(np.log(g[:, 2] / g[:, 0]))}"
            lines.append(row)
            if L[s]:
                l = np.array(L[s])
                lines.append(f"  {'':12s} LDM:    init vs truth {pw(np.log(l[:, 1] / l[:, 0]))};  fit vs truth "
                             f"{pw(np.log(l[:, 2] / l[:, 0]))}")
        lines.append("")
    out = os.path.join(HERE, 'oracle_report.txt')
    with open(out, 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
