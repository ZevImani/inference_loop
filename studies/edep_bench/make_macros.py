#!/usr/bin/env python3
"""
make_macros.py: edep-sim macros that simulate K events at each of a list of fixed momenta, for the
fixed-momentum benchmark (studies/edep_bench/README in run_bench.sh).

Momenta come from a finished inference run (default: the suw1_l10-const05 runs scored in
paper_plots/loss_at_truth/), in the dataset convention [x, y, z] that event_saver.py writes:
saved [x, y, z] = edep-sim (pz, py, px) (event_saver.py: `z,y,x,Etot = mom4`). So the gun direction for a
dataset momentum m is (m[2], m[1], m[0]). Gun energy is kinetic: |p| for photons, sqrt(p² + m_e²) − m_e for
electrons. Everything else (edep settings, position at the origin) is copied from the macros that made
photons64 / electrons64.

One macro per (particle, which) with one /run/beamOn K block per event; run with `edep-sim -e 0`.
Writes <out>/<particle>_<which>.mac and <particle>_<which>_moms.npy (n, 3), dataset convention.

    python studies/edep_bench/make_macros.py --which truth --K 32 [--n_events 128]
"""
import argparse
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TEST = '/n/home11/zimani/edep-sim/nutufts_edep_sim/simpledet/test'
RUNS = {
    'electron': 'studies/results/electron_val128_renoise_unbal/suw1_l10-const05',
    'photon': 'studies/results/photon_val128_renoise/suw1_l10-const05',
}
GUN = {'electron': 'e-', 'photon': 'gamma'}
SOURCE_MAC = {'electron': f'{TEST}/configs/uniform_electron_10to100.mac',
              'photon': f'{TEST}/photons/uniform_photon.mac'}
M_E = 0.51099895


def momenta(particle, which, n_events):
    root = os.path.join(REPO, RUNS[particle])
    evs = sorted(glob.glob(os.path.join(root, 'events', 'event_*', 'data_files')))[:n_events]
    out = []
    for d in evs:
        path = np.load(os.path.join(d, 'mom_path.npy')).reshape(-1, 3)
        if which == 'truth':
            out.append(np.load(os.path.join(d, 'truth_mom.npy')).reshape(3))
        elif which == 'init':
            out.append(path[0])
        elif which == 'fit':   # best fit step, as loss_at_truth.py
            out.append(path[int(np.argmin(np.load(os.path.join(d, 'dist_path.npy'))))])
    return np.array(out, dtype=float)


def header(particle, seed):
    """The source macro's edep settings, without its generator / seed / run lines."""
    lines = []
    for l in open(SOURCE_MAC[particle]).read().splitlines():
        s = l.strip()
        if s.startswith(('/edep/random', '/gps/', '/run/')) or not s or s.startswith('#'):
            continue
        lines.append(s)
    # /process/inactivate must come after /run/initialize: keep those for later
    pre = [l for l in lines if not l.startswith('/process/')]
    post = [l for l in lines if l.startswith('/process/')]
    return ([f'/edep/random/randomSeed {seed}'] + pre +
            [f'/gps/particle {GUN[particle]}', '/gps/position 0.0 0.0 0.0 cm', '/gps/ene/type Mono',
             '/run/initialize'] + post)


def block(particle, m, K):
    d = np.array([m[2], m[1], m[0]])
    p = np.linalg.norm(d)
    ke = p if particle == 'photon' else np.sqrt(p ** 2 + M_E ** 2) - M_E
    d = d / p
    return [f'/gps/direction {d[0]:.7f} {d[1]:.7f} {d[2]:.7f}', f'/gps/energy {ke:.5f} MeV', f'/run/beamOn {K}']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--which', choices=['truth', 'init', 'fit'], required=True)
    ap.add_argument('--K', type=int, default=32)
    ap.add_argument('--n_events', type=int, default=128)
    ap.add_argument('--particles', nargs='+', default=list(RUNS))
    ap.add_argument('--seed', type=int, default=20261209)
    ap.add_argument('--out', default=os.path.join(HERE, 'macros'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for i, p in enumerate(args.particles):
        moms = momenta(p, args.which, args.n_events)
        seed = args.seed + 10 * i + ['truth', 'init', 'fit'].index(args.which)
        lines = header(p, seed)
        for m in moms:
            lines += block(p, m, args.K)
        mac = os.path.join(args.out, f'{p}_{args.which}.mac')
        open(mac, 'w').write('\n'.join(lines) + '\n')
        np.save(os.path.join(args.out, f'{p}_{args.which}_moms.npy'), moms)
        print(f'{mac}: {len(moms)} momenta x {args.K} events')


if __name__ == '__main__':
    main()
