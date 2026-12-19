"""
pz_fixed_length_scan.py: SW1 and SUW1 along p_z at fixed projected track length (new `fig:loss_landscape` (b)).

Why (Zev's read-through, 2026-12-18): the old panel (b) shifted p_z at fixed p_x, p_y, so |p|, the range and
the projected length changed too, and SW1 looked sharp in p_z. A single xy image constrains p_z only through
the projected length and the deposited energy. This scan moves along the direction SW1 should be blind to:
each hypothesis has p_z = p_z0 + Delta and the in-plane direction of the truth, with |p_T| solved so that the
projected length R(KE) |p_T| / |p| equals the truth's. KE (and so the deposited energy) still changes along
the path, which SUW1's energy term can see.

Range R(KE): fitted on the 2854 simulated val protons of ldm_fidelity.npz with |p_T|/|p| > 0.7, as
R = Dijkstra track length / (|p_T|/|p|) = A * KE^B pixels (A = 0.02202, B = 1.560, log residual sd 0.049;
computed by this script at start-up and written to the .txt). This is the length as the image measures it.

Setup as unbalanced_study.py section 2 (job 59312897): target = LDM image at the true momentum, every image
with the same noise (seed 7), 50 DDIM timesteps, current proton checkpoint; losses divided by the target mass;
SW1 (64 projections, normalized images), SUW1 (lambda = 3, bin 1), exact W1 and exact KR (lambda = 3).
Events: the 4 of the old sweep (same rng draw) plus N_EXTRA more val protons from the same pool. Offsets whose
KE falls outside the training range 50-100 MeV are skipped (NaN).

Run (GPU, interactive; ~1 min model load + ~10 s per event per 25 offsets, more with the exact losses):
    python paper_plots/compare_losses/unbalanced_sliced/pz_fixed_length_scan.py [--n_extra 12] [--no_exact]
Output: paper_plots/compare_losses/unbalanced_sliced/pz_fixed_length_scan.npz (saved after every event)
        and .txt next to it. loss_landscape_paper.py draws panel (b) from it.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import unbalanced_study as us  # noqa: E402  (config, data loader, losses; its main() is guarded)

OUT_NPZ = os.path.join(HERE, 'pz_fixed_length_scan.npz')
OUT_TXT = os.path.join(HERE, 'pz_fixed_length_scan.txt')
FIDELITY = os.path.join(ROOT, 'paper_plots', 'ldm_fidelity', 'ldm_fidelity.npz')
M_P = 938.272
KE_MIN, KE_MAX = 50.0, 100.0
DELTAS = np.linspace(-300.0, 300.0, 25)


def fit_range():
    z = np.load(FIDELITY)
    keys = list(z['obs_keys'])
    m, L = z['moms'], z['obs_real'][:, keys.index('trk_len')]
    p = np.linalg.norm(m, axis=1)
    pt = np.hypot(m[:, 0], m[:, 1])
    ke = np.sqrt(p ** 2 + M_P ** 2) - M_P
    s = (pt / p > 0.7) & np.isfinite(L) & (L > 0)
    B, logA = np.polyfit(np.log(ke[s]), np.log(L[s] / (pt[s] / p[s])), 1)
    sd = float(np.std(np.log(L[s] / (pt[s] / p[s])) - (logA + B * np.log(ke[s]))))
    return float(np.exp(logA)), float(B), int(s.sum()), sd


def proj_len(pt, pz, A, B):
    p = np.hypot(pt, pz)
    ke = np.sqrt(p ** 2 + M_P ** 2) - M_P
    return A * ke ** B * pt / p


def solve_pt(L0, pz, A, B):
    """|p_T| with projected length L0 at this p_z (bisection; the length grows with p_T)."""
    lo, hi = 1e-3, 2000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if proj_len(mid, pz, A, B) < L0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_extra', type=int, default=12)
    ap.add_argument('--no_exact', action='store_true')
    ap.add_argument('--scan', choices=['pz_fixed_length', 'pmag'], default='pz_fixed_length',
                    help='pmag: |p| scaled at fixed direction (as the old panel a), for the same events; used to '
                         'put both panels on one scale (each loss divided by its max over the |p| sweep)')
    args = ap.parse_args()
    out_npz, out_txt = (OUT_NPZ, OUT_TXT) if args.scan == 'pz_fixed_length' else \
        (OUT_NPZ.replace('pz_fixed_length', 'pmag'), OUT_TXT.replace('pz_fixed_length', 'pmag'))

    import torch
    from protoninfer.model import DifferentiableLDMGenerator, load_ldm
    from protoninfer.losses import sliced_unbalanced_w1_loss, sliced_wasserstein_loss

    A, B, n_fit, sd = fit_range()
    print(f'range fit: R = {A:.5g} * KE^{B:.4f} px from {n_fit} val protons, log sd {sd:.3f}', flush=True)

    _, val_moms = us.load_val()
    old_ids = np.random.default_rng(us.SEED).choice(len(val_moms), size=us.N_EVENTS, replace=False)
    rest = np.setdiff1d(np.arange(len(val_moms)), old_ids)
    extra = np.random.default_rng(1).choice(rest, size=args.n_extra, replace=False)
    event_ids = np.concatenate([old_ids, extra])

    device = 'cuda'
    gen_model = DifferentiableLDMGenerator(load_ldm(device), device=device, ddim_steps_standard=us.DDIM_STEPS)

    def generate(p):
        torch.manual_seed(us.NOISE_SEED)
        with torch.no_grad():
            return gen_model(*[float(v) for v in p]).float().squeeze()

    names = ['SW', 'sliced_uw1 λ=3', 'W1 exact', 'KR exact λ=3']
    n_ev = len(event_ids)
    sweep = np.full((n_ev, len(names), len(DELTAS)), np.nan)
    hyp = np.full((n_ev, len(DELTAS), 3), np.nan)
    mass_r = np.full((n_ev, len(DELTAS)), np.nan)
    moms = val_moms[event_ids].astype(np.float64)
    t0 = time.time()
    for ei, p0 in enumerate(moms):
        pt0 = np.hypot(p0[0], p0[1])
        u = p0[:2] / pt0
        L0 = proj_len(pt0, p0[2], A, B)
        tgt = generate(p0)
        for si, d in enumerate(DELTAS):
            if args.scan == 'pmag':
                pm = np.linalg.norm(p0)
                p = p0 * max(pm + d, 20.0) / pm
            else:
                pz = p0[2] + d
                pt = solve_pt(L0, pz, A, B)
                p = np.array([u[0] * pt, u[1] * pt, pz])
            ke = np.sqrt(p @ p + M_P ** 2) - M_P
            if args.scan == 'pz_fixed_length' and not KE_MIN <= ke <= KE_MAX:
                continue
            hyp[ei, si] = p
            g = generate(p)
            mass_r[ei, si] = float(g.sum() / tgt.sum())
            with torch.no_grad():
                sweep[ei, 0, si] = float(sliced_wasserstein_loss(g[None], tgt, n_proj=us.N_PROJ)[0])
                sweep[ei, 1, si] = float(sliced_unbalanced_w1_loss(g[None], tgt, n_proj=us.N_PROJ, lam=3.0,
                                                                   bin_width=us.BIN_WIDTH)[0])
            if not args.no_exact:
                sweep[ei, 2, si] = us.exact_w1(g, tgt)
                sweep[ei, 3, si] = us.exact_kr(g, tgt, [3.0])[0]
        ke0 = np.sqrt(p0 @ p0 + M_P ** 2) - M_P
        print(f'event {ei} id {event_ids[ei]} p = ({p0[0]:+.0f}, {p0[1]:+.0f}, {p0[2]:+.0f}) KE {ke0:.1f} '
              f'L0 {L0:.1f} px; valid {np.isfinite(sweep[ei, 0]).sum()}/{len(DELTAS)}; {time.time() - t0:.0f} s',
              flush=True)
        np.savez(out_npz, scan=args.scan, sweep=sweep, names=np.array(names), deltas=DELTAS, moms=moms, hyp=hyp, mass_r=mass_r,
                 event_ids=event_ids, n_done=ei + 1, range_A=A, range_B=B, range_n=n_fit, range_sd=sd,
                 exact=not args.no_exact)
    with open(out_txt, 'w') as fh:
        fh.write(f'pz_fixed_length_scan.py --scan {args.scan}, {time.strftime("%Y-%m-%d %H:%M")}, {n_ev} events, '
                 f'{time.time() - t0:.0f} s after model load\n')
        fh.write(f'range fit R = {A:.5g} * KE^{B:.4f} px ({n_fit} val protons, |pT|/|p| > 0.7, log sd {sd:.3f})\n')
        for ei in range(n_ev):
            fh.write(f'event {event_ids[ei]}: p = {np.round(moms[ei], 1).tolist()}\n')
            for si, d in enumerate(DELTAS):
                if np.isfinite(sweep[ei, 0, si]):
                    fh.write(f'  dpz {d:+6.0f}  p = {np.round(hyp[ei, si], 1).tolist()}  mass ratio '
                             f'{mass_r[ei, si]:.3f}  ' + '  '.join(f'{n} {sweep[ei, j, si]:.5f}'
                                                                 for j, n in enumerate(names)) + '\n')
    print('wrote', out_npz, out_txt)


if __name__ == '__main__':
    main()
