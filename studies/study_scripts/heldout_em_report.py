"""Paired report for submit_heldout_em.sh (jobs 2928065 + 3243620): held-out electron and photon fits,
val batches 50-51 (event_offset 6400, 256 events), seeds 0 and 1.

Questions (paper Sec. V C): (1) does the fit improve on the vertex guess? (2) does it recover from weak starts
(direction rotated by N(0, 30 deg); random)? (3) does fitting two projections change (1)?

Paired over events, mean ± SEM, 'win' = fraction of events where the first term is better (lower).
Seeds: each seed separately, then the per-event mean over the two seeds (SEM over 256 events, not 512: the
events are the same). pz folded for single-view runs; dual runs unfolded (and folded too, for dual vs single).
Photons are also reported without near-empty events (Σ target pixels / |p| < 0.1).

Reads mom_path.npy / truth_mom.npy / target_img.npy of every event (18 runs x 256): run on a compute node.
    python studies/study_scripts/heldout_em_report.py
Writes studies/study_plots/heldout_em/heldout_em.txt and heldout_em_cache.npz.
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES = os.path.join(ROOT, 'studies', 'results')
OUT = os.path.join(ROOT, 'studies', 'study_plots', 'heldout_em')
ROOTS = {'electron': 'heldout_electron256', 'photon': 'heldout_photon256'}
SEEDS = (0, 1)
EMPTY = 0.1
CONFIGS = {   # label -> run name without -seed<N>
    'vertex const05': 'single-suw1_l10-const05-vertex',
    'dual const05': 'dual-suw1_l10-const05-vertex',
    'ang30 l10': 'single-suw1_l10-s10_e01-ang30',
    'ang30 l3': 'single-suw1_l3-s10_e01-ang30',
    'random l10': 'single-suw1_l10-s10_e01-random',
}

lines = []


def emit(s=''):
    print(s)
    lines.append(s)


def ang(a, b):
    c = np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def fold(v):
    return np.column_stack([v[:, 0], v[:, 1], np.abs(v[:, 2])])


def met(p, t, dual):
    if not dual:
        p, t = fold(p), fold(t)
    tm = np.linalg.norm(t, axis=1)
    dp = np.linalg.norm(p - t, axis=1)
    return dict(dp=dp, frac=dp / tm, a3=ang(p, t), xy=ang(p[:, :2], t[:, :2]),
                pb=(np.linalg.norm(p, axis=1) - tm) / tm)


def load(run):
    d = os.path.join(RES, run)
    ev = sorted(glob.glob(os.path.join(d, 'events', 'event_*', 'data_files')))
    paths = [np.load(os.path.join(e, 'mom_path.npy')).reshape(-1, 3).astype(float) for e in ev]
    tr = np.array([np.load(os.path.join(e, 'truth_mom.npy')).reshape(3) for e in ev], float)
    dep = np.array([np.load(os.path.join(e, 'target_img.npy')).sum() for e in ev]) / np.linalg.norm(tr, axis=1)
    s = np.load(os.path.join(d, 'summary', 'summary.npz'))
    fin = s['final_momentum'].astype(float)
    assert np.allclose(fin, [p[-1] for p in paths], atol=1e-3), run
    assert np.allclose(s['truth_momentum'], tr, atol=1e-3), run
    return dict(ini=np.array([p[0] for p in paths]), fin=fin, tr=tr, dep=dep)


def pw(d):
    return f"{d.mean():+7.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):5.2f} ({np.mean(d < 0):3.0%})"


def row(label, a, b, sel, extra=''):
    """a - b paired, on dp / a3 / xy."""
    emit(f"  {label:34s} {pw((a['dp'] - b['dp'])[sel]):>24s} {pw((a['a3'] - b['a3'])[sel]):>24s} "
         f"{pw((a['xy'] - b['xy'])[sel]):>24s}{extra}")


def head(title):
    emit(f"\n{title}")
    emit(f"  {'':34s} {'Δ|Δp| MeV/c (win)':>24s} {'Δ 3D angle ° (win)':>24s} {'Δ xy angle ° (win)':>24s}")


def avg(ms):
    return {k: np.mean([m[k] for m in ms], 0) for k in ms[0]}


cache = {}
for P, root in ROOTS.items():
    R = {(c, s): load(f'{root}/{CONFIGS[c]}-seed{s}') for c in CONFIGS for s in SEEDS
         if os.path.isdir(os.path.join(RES, root, f'{CONFIGS[c]}-seed{s}'))}
    cfgs = [c for c in CONFIGS if all((c, s) in R for s in SEEDS)]
    tr = R[('vertex const05', 0)]['tr']
    for k, r in R.items():
        assert np.allclose(r['tr'], tr, atol=1e-3), (P, k)
    dep = R[('vertex const05', 0)]['dep']
    n = len(tr)
    pmax = 110.0   # KE bound 110 MeV; |p| bound below
    me = 0.511 if P == 'electron' else 0.0
    pmax = np.sqrt((pmax + me) ** 2 - me ** 2)
    sels = [('all', np.ones(n, bool))]
    if P == 'photon':
        sels.append((f'Σ/|p| ≥ {EMPTY}', dep >= EMPTY))
    emit('=' * 110)
    emit(f"{P.upper()}S: {root}, {n} events, seeds {SEEDS}; configs {cfgs}")
    emit(f"  near-empty (Σ/|p| < {EMPTY}): {np.sum(dep < EMPTY)} events")
    # do the vertex starts agree across seeds and between single-view runs?
    v0, v1 = R[('vertex const05', 0)]['ini'], R[('vertex const05', 1)]['ini']
    emit(f"  vertex start identical across seeds in {np.mean(np.all(np.isclose(v0, v1, atol=1e-3), 1)):.1%} of events")

    I = {(c, s): met(R[(c, s)]['ini'], tr, c.startswith('dual')) for (c, s) in R}
    F = {(c, s): met(R[(c, s)]['fin'], tr, c.startswith('dual')) for (c, s) in R}
    Ff = {(c, s): met(R[(c, s)]['fin'], tr, False) for (c, s) in R}       # folded, for dual vs single
    If = {(c, s): met(R[(c, s)]['ini'], tr, False) for (c, s) in R}
    VG = I[('vertex const05', 0)]   # the single-view vertex guess (seed 0; fallback events differ by seed)

    # medians
    emit(f"\n  Medians, start → final (per seed s0 / s1).  |Δp|/|p|, 3D, xy, |p| bias; @bound = final |p| at the KE bound")
    for c in cfgs:
        for s in SEEDS:
            i, f = I[(c, s)], F[(c, s)]
            atb = np.mean(np.linalg.norm(R[(c, s)]['fin'], axis=1) >= pmax * 0.999)
            emit(f"  {c:16s} s{s}: {np.median(i['frac']):.3f} → {np.median(f['frac']):.3f}   "
                 f"{np.median(i['a3']):5.1f}° → {np.median(f['a3']):5.1f}°   {np.median(i['xy']):5.1f}° → "
                 f"{np.median(f['xy']):5.1f}°   {np.median(i['pb']):+.3f} → {np.median(f['pb']):+.3f}   @bound {atb:.0%}")

    for sname, sel in sels:
        emit(f"\n  --- events: {sname} ({sel.sum()}) ---")
        head(f"  (1) Final − its own start (negative = the fit improved on its start)")
        for c in cfgs:
            for s in SEEDS:
                row(f"{c} s{s}", F[(c, s)], I[(c, s)], sel)
            row(f"{c} mean of seeds", avg([F[(c, s)] for s in SEEDS]), avg([I[(c, s)] for s in SEEDS]), sel)
        head(f"  (2) Final from a weak start − the single-view vertex guess (negative = beats the guess)")
        for c in [c for c in cfgs if c.split()[0] in ('ang30', 'random', 'vertex')]:
            for s in SEEDS:
                row(f"{c} s{s}", F[(c, s)], VG, sel)
            row(f"{c} mean of seeds", avg([F[(c, s)] for s in SEEDS]), VG, sel)
        if 'ang30 l3' in cfgs:
            head(f"  (3) λ3 − λ10 from the same ang30 start (paired finals)")
            for s in SEEDS:
                assert np.allclose(R[('ang30 l3', s)]['ini'], R[('ang30 l10', s)]['ini'], atol=1e-3)
                row(f"seed {s}", F[('ang30 l3', s)], F[('ang30 l10', s)], sel)
            row("mean of seeds", avg([F[('ang30 l3', s)] for s in SEEDS]),
                avg([F[('ang30 l10', s)] for s in SEEDS]), sel)
        head(f"  (4) Dual − single, vertex start, const05 (both pz-folded, so the dual's pz sign is not credited)")
        for s in SEEDS:
            row(f"final, seed {s}", Ff[('dual const05', s)], Ff[('vertex const05', s)], sel)
        row(f"final, mean of seeds", avg([Ff[('dual const05', s)] for s in SEEDS]),
            avg([Ff[('vertex const05', s)] for s in SEEDS]), sel)
        row(f"start (dual vertex − xy vertex)", If[('dual const05', 0)], If[('vertex const05', 0)], sel)
        head(f"  (5) Seed 1 − seed 0, same config (a check: should be ~0)")
        for c in cfgs:
            row(c, F[(c, 1)], F[(c, 0)], sel)
    emit('')
    for (c, s), r in R.items():
        for k in ('ini', 'fin'):
            cache[f'{P}|{c}|s{s}|{k}'] = r[k]
    cache[f'{P}|truth'] = tr
    cache[f'{P}|dep'] = dep

os.makedirs(OUT, exist_ok=True)
np.savez(os.path.join(OUT, 'heldout_em_cache.npz'), **cache)
with open(os.path.join(OUT, 'heldout_em.txt'), 'w') as f:
    f.write('\n'.join(lines) + '\n')
print(f"Saved {OUT}/heldout_em.txt and heldout_em_cache.npz", file=sys.stderr)
