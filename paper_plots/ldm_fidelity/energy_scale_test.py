"""Does the LDM's 2.3% energy deficit cause the reco ResNet's dip-angle bias on generated images?

Regenerates the ldm_fidelity.py sample (same val events, seed, chunk, 50-step DDIM, 0.05 MeV cut), then runs
the reco ResNet on:
  real        simulated val images (cut)
  gen         generated images
  gen_sum     each generated image scaled to its event's simulated total energy
  gen_glob    generated images / (median gen/real energy ratio)
  real_down   simulated images × (median gen/real energy ratio), cut again at 0.05 MeV
If the energy scale drives the bias, gen_sum/gen_glob lose most of it and real_down gains it.

GPU, ~3 min plus model load. Writes energy_scale_test.txt and energy_scale_test.npz next to this script.
    python paper_plots/ldm_fidelity/energy_scale_test.py [--n 4096]
"""
import argparse
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
for _p in (SCRIPT_DIR, REPO_ROOT, os.path.join(REPO_ROOT, 'studies')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ldm_fidelity as F  # noqa: E402

DIP_BINS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 90)]


def dip(p):
    return np.degrees(np.arcsin(np.clip(np.abs(p[:, 2]) / np.linalg.norm(p[:, :3], axis=1), 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=128)
    args = ap.parse_args()

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    from common.datasets import load_single_track_events
    from protoninfer.paths import load_paths, model_paths, resolve_path

    t_start = time.time()
    _, ckpt = model_paths('proton')
    ckpt = resolve_path(ckpt)
    val_dir = resolve_path(load_paths().datasets['val'])
    ev = load_single_track_events(val_dir, args.n, event_offset=0)
    real = F.cut(np.stack([e[0] for e in ev]))
    moms = np.array([e[1] for e in ev], dtype=np.float64)
    del ev
    gen, _, _, _ = F.generate(ckpt, moms, args.chunk, args.seed, print)

    s_real, s_gen = real.sum((1, 2)), gen.sum((1, 2))
    ratio = float(np.median(s_gen / s_real))
    sets = {
        'real': real,
        'gen': gen,
        'gen_sum': gen * (s_real / np.maximum(s_gen, 1e-9))[:, None, None],
        'gen_glob': gen / ratio,
        'real_down': F.cut(real * ratio),
    }
    preds, _ = F.run_reco(sets, feature_sets=())

    # consistency with the cached fidelity run
    cached = os.path.join(SCRIPT_DIR, 'ldm_fidelity.npz')
    check = ''
    if os.path.exists(cached) and args.n == 4096:
        with np.load(cached) as z:
            e_cached = z['obs_gen'][:, 0]
            r_cached = z['reco_gen']
        check = (f"regenerated vs cached ldm_fidelity.npz: max |Δ total energy| {np.max(np.abs(s_gen - e_cached)):.4f} MeV, "
                 f"max |Δ reco| {np.max(np.abs(preds['gen'] - r_cached)):.3f} MeV/c")

    tdip = dip(moms)
    lines = [f"Energy-scale test for the reco ResNet dip bias ({time.strftime('%Y-%m-%d %H:%M')}, "
             f"job {os.environ.get('SLURM_JOB_ID', '?')}, {time.time() - t_start:.0f} s)",
             f"N {args.n} val events, seed {args.seed}, chunk {args.chunk}, checkpoint {ckpt}",
             f"median gen/real total energy {ratio:.4f} (used for gen_glob and real_down)", check, '',
             f"{'set':10s} {'|p| bias med %':>14s} {'xy med':>7s} {'3D med':>7s} {'3D mean':>8s} {'dip bias med':>12s}"]
    errs = {}
    for k, p in preds.items():
        dp, axy, a3 = F.reco_errors(p, moms)
        errs[k] = (dp, axy, a3, dip(p) - tdip)
        lines.append(f"{k:10s} {100 * np.median(dp):+14.3f} {np.median(axy):7.2f} {np.median(a3):7.2f} "
                     f"{np.mean(a3):8.2f} {np.median(errs[k][3]):+12.2f}")
    lines += ['', 'paired vs real (mean ± SEM): 3D angle gap, dip shift', '']
    for k in sets:
        if k == 'real':
            continue
        g3 = errs[k][2] - errs['real'][2]
        gd = errs[k][3] - errs['real'][3]
        lines.append(f"  {k:10s} 3D {g3.mean():+.2f} ± {g3.std(ddof=1) / np.sqrt(len(g3)):.2f}   "
                     f"dip {gd.mean():+.2f} ± {gd.std(ddof=1) / np.sqrt(len(gd)):.2f}")
    lines += ['', 'median dip bias (reco − true, deg) by true dip; n per bin',
              f"  {'true dip':9s} {'n':>5s} " + ' '.join(f"{k:>10s}" for k in sets)]
    for lo, hi in DIP_BINS:
        m = (tdip >= lo) & (tdip < hi)
        lines.append(f"  {lo:2d}–{hi:<2d}°    {m.sum():5d} " + ' '.join(f"{np.median(errs[k][3][m]):+10.2f}" for k in sets))
    lines += ['', 'paired 3D gap vs real (mean, deg) by true dip',
              f"  {'true dip':9s} " + ' '.join(f"{k:>10s}" for k in sets if k != 'real')]
    for lo, hi in DIP_BINS:
        m = (tdip >= lo) & (tdip < hi)
        lines.append(f"  {lo:2d}–{hi:<2d}°    " + ' '.join(
            f"{np.mean(errs[k][2][m] - errs['real'][2][m]):+10.2f}" for k in sets if k != 'real'))
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(os.path.join(SCRIPT_DIR, 'energy_scale_test.txt'), 'w') as f:
        f.write(txt)
    np.savez(os.path.join(SCRIPT_DIR, 'energy_scale_test.npz'), moms=moms, ratio=ratio,
             **{f'reco_{k}': v for k, v in preds.items()})


if __name__ == '__main__':
    main()
