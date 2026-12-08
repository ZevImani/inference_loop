#!/usr/bin/env python3
"""
hypothesis_rescore.py: score a finished run's fits with fresh LDM samples, so that hypotheses
(e.g. γ vs p+e) can be compared on the same footing.

A renoised fit's dist_path scores the chain's own image, which is biased toward renoising (see
CLAUDE.md), and the fit loss may differ between runs. This script redraws, for every event of each
results root, B fresh pure-noise DDIM samples per track (the fit's ddim_steps_gradient chain, no
renoise; seed = --seed + event index, so both hypotheses of one event see reproducible noise), sums
the tracks, and scores the sum against the target with several losses:
    sw (SW1, normalised: shape only), suw1_l3, suw1_l10 (sliced unbalanced W1: shape + energy).
Momenta scored:
    fit   : the best-loss step of the fit (mom_path[argmin dist_path])
    init  : the starting guess (mom_path[0])
    truth : the event's true momenta, only when the run's hypothesis is the event's (same number of
            tracks and, for mixed fits, the same particles): the per-hypothesis loss floor (D6)
Per score: best-of-B and mean-of-B.

Writes <root>/rescore.npz with arrays <when>_<score>_{best,mean} (n_events,), plus `hypothesis`
(e.g. 'proton+electron' or 'photon'), `angles`, `truth_ok`, B and seed.

GPU (loads the run's LDMs):
    python studies/study_scripts/hypothesis_rescore.py studies/results/<run> [<run> ...] [--B 64]
"""
import argparse
import functools
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from protoninfer.config import InferenceConfig  # noqa: E402
from protoninfer.losses import sliced_unbalanced_w1_loss, sliced_wasserstein_loss  # noqa: E402
from studies.common.runner import build_generators  # noqa: E402

SCORES = {
    'sw': sliced_wasserstein_loss,
    'suw1_l3': functools.partial(sliced_unbalanced_w1_loss, lam=3.0),
    'suw1_l10': functools.partial(sliced_unbalanced_w1_loss, lam=10.0),
}


@torch.no_grad()
def sample_sum(gens, moms, B, device):
    """[B, H, W]: sum over tracks of B fresh pure-noise samples at each track's momentum."""
    total = 0
    for g, m in zip(gens, moms):
        mom = torch.tensor(np.asarray(m, dtype=np.float32), device=device).reshape(1, 3) / g.particle.mom_scale
        imgs = g._generate_with_gradients(mom, batch_size=B)
        total = total + imgs.reshape(B, *imgs.shape[-2:])
    return total


def inference_cfg(root):
    saved = OmegaConf.load(os.path.join(root, 'config.yaml'))
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(InferenceConfig), saved.inference))


def rescore_root(root, B, seed, device):
    icfg = inference_cfg(root)
    gen = build_generators(icfg, device)
    summ = np.load(os.path.join(root, 'summary', 'summary.npz'), allow_pickle=True)
    truths = summ['truth_momentum']
    angles = summ['angles'] if 'angles' in summ else None
    n = len(summ['final_emds'])
    mixed = icfg.mixed_particles()
    events_dir = os.path.join(root, 'events')
    out = {}
    truth_ok = np.zeros(n, bool)
    hyp = None
    for i in range(n):
        dd = os.path.join(events_dir, f'event_{i:03d}', 'data_files')
        mom_path = np.load(os.path.join(dd, 'mom_path.npy'))
        mom_path = mom_path.reshape(len(mom_path), -1, 3)   # (steps, n_fit, 3)
        dist = np.load(os.path.join(dd, 'dist_path.npy'))
        target = torch.tensor(np.load(os.path.join(dd, 'target_img.npy')), device=device)
        n_fit = mom_path.shape[1]
        particles = mixed if mixed is not None else [icfg.particle] * n_fit
        gens = [gen[p] for p in particles] if isinstance(gen, dict) else [gen] * n_fit
        hyp = '+'.join(particles)
        truth = np.asarray(truths[i], dtype=np.float32).reshape(-1, 3)
        truth_ok[i] = os.path.exists(os.path.join(dd, 'truth_mom.npy')) and len(truth) == n_fit
        whens = {'fit': mom_path[int(np.argmin(dist))], 'init': mom_path[0]}
        if truth_ok[i]:
            whens['truth'] = truth
        for when, moms in whens.items():
            torch.manual_seed(seed + i)
            imgs = sample_sum(gens, moms, B, device)
            for name, fn in SCORES.items():
                v = fn(imgs, target).detach().cpu().numpy()
                for stat, val in (('best', v.min()), ('mean', v.mean())):
                    out.setdefault(f'{when}_{name}_{stat}', np.full(n, np.nan))[i] = val
        if (i + 1) % 8 == 0 or i == n - 1:
            print(f"  {root}: {i + 1}/{n}  fit sw best {out['fit_sw_best'][i]:.4f}", flush=True)
    np.savez(os.path.join(root, 'rescore.npz'), hypothesis=hyp, truth_ok=truth_ok,
             angles=angles if angles is not None else np.full(n, np.nan), B=B, seed=seed, **out)
    print(f"Saved {os.path.join(root, 'rescore.npz')}  (hypothesis {hyp}, {n} events)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1000)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for root in args.roots:
        rescore_root(root, args.B, args.seed, device)


if __name__ == '__main__':
    main()
