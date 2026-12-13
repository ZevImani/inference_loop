#!/usr/bin/env python3
"""
Baselines for the single-proton headline (ROADMAP P4, decision D4 (a) + (b)): on the same held-out
events, how does the final-config fit compare with
  hull   the convex-hull initial guess (each fit's step 0; read from the runs, no new compute), and
  reco   a direct CNN regressor: the Proton64_Reco_Model ResNet50 (image -> (px, py, |p|) in one pass,
         trained on edep_protons64_v2/edep_train; checkpoint ResNet50_edep_v4/ResNet50_epoch100.pt)?
The ResNet predicts |p| and pz >= 0 (pz = sqrt(|p|² − px² − py²)), so like the single-view fit it can't
give the pz sign. Every metric folds pz (|pz|) on all estimates and the truth (CLAUDE.md).

Runs: the single-view final-config runs of submit_dual_vs_single.sh (jobs 1104297 / 1259632),
  studies/results/heldout_val256/single-suw1_l3-s10_e04-seed{0,1}     val events 512-767
  studies/results/heldout_kinked256/single-suw1_l3-s10_e04-seed{0,1}  kinked512 events 256-511
The script reloads those events from the datasets, checks their truth momenta equal the runs' (the
pairing), and feeds the ResNet the raw images it was trained on (pixels >= 0.005 MeV; the fits cut
targets at 0.05). Paired Δ = fit − baseline per event: mean ± SEM, paired-bootstrap P(fit better),
per seed and seed-averaged; the hull and the ResNet don't depend on the seed.

CPU is enough (ResNet50 on 512 64x64 images; ~1-2 min incl. imports), but it loads a model, so run it
on a compute node, e.g. a CPU interactive job:
  srun --jobid=<ID> --overlap -n1 python studies/study_scripts/baselines_report.py
  -> studies/study_plots/baselines/{baselines.txt, plot_baselines_report.png, baselines.npz}
  python studies/study_scripts/baselines_report.py --replot   # redraw from baselines.npz (login node)
"""
import argparse
import io
import os
import re
import sys
import tarfile
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'studies'))
OUT_DIR = os.path.join(REPO_ROOT, 'studies', 'study_plots', 'baselines')
RECO_DIR = '/n/home11/zimani/reco_model'
RECO_CKPT = os.path.join(RECO_DIR, 'checkpoints', 'ResNet50_edep_v4', 'ResNet50_epoch100.pt')
RECO_SCALE = 500.0
RUN_TAG = 'single-suw1_l3-s10_e04-seed{}'
SETS = {   # name: (results root, dataset key in paths.yaml, event_offset)
    'val':    ('heldout_val256', 'val', 512),
    'kinked': ('heldout_kinked256', 'kinked', 256),
}
N_EVENTS = 256
N_BOOT = 10000


def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def angle(a, b):
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def metrics(p, t):
    p, t = fold(p), fold(t)
    pm, tm = np.linalg.norm(p, axis=1), np.linalg.norm(t, axis=1)
    return dict(dp=np.linalg.norm(p - t, axis=1), frac=np.linalg.norm(p - t, axis=1) / tm,
                pbias=(pm - tm) / tm, xy=angle(p[:, :2], t[:, :2]), ang3=angle(p, t))


LABELS = [('dp', '|Δp| MeV/c'), ('frac', '|Δp|/|p|'), ('pbias', '|p| bias'),
          ('xy', 'xy angle °'), ('ang3', '3D angle ° (folded)')]


def read_run(run_dir):
    """Final and step-0 momenta (N, 3) and truth from a packed run, in event order."""
    z = np.load(os.path.join(run_dir, 'summary', 'summary.npz'))
    fit, truth = z['final_momentum'].reshape(-1, 3), z['truth_momentum'].reshape(-1, 3)
    init = np.full_like(fit, np.nan, dtype=float)
    with tarfile.open(os.path.join(run_dir, 'events.tar.gz')) as tar:
        for m in tar.getmembers():
            g = re.search(r'event_(\d+)/data_files/mom_path\.npy$', m.name)
            if g:
                init[int(g.group(1))] = np.load(io.BytesIO(tar.extractfile(m).read())).reshape(-1, 3)[0]
    if np.isnan(init).any():
        raise RuntimeError(f"{run_dir}: missing mom_path for some events")
    return fit, init, truth


def load_images(loader, offset):
    from protoninfer.paths import load_paths, resolve_path
    from common import datasets as ds
    paths = load_paths()
    if loader == 'val':
        ev = ds.load_single_track_events(resolve_path(paths.datasets['val']), N_EVENTS, event_offset=offset)
    else:
        ev = ds.load_kinked_events(resolve_path(paths.datasets['kinked']), N_EVENTS, event_offset=offset)
    return np.stack([e[0] for e in ev]).astype(np.float32), np.array([e[1] for e in ev], dtype=float)


def run_reco(imgs):
    import torch
    sys.path.insert(0, RECO_DIR)
    from ResNet import ResNet50
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    model = ResNet50(num_classes=3, channels=1, norm='batch')
    model.load_state_dict(torch.load(RECO_CKPT, map_location='cpu', weights_only=True)['model_state_dict'])
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            out.append(model(torch.from_numpy(imgs[i:i + 64]).unsqueeze(1)).numpy() * RECO_SCALE)
    px, py, pm = np.concatenate(out).T
    pz = np.sqrt(np.clip(pm ** 2 - px ** 2 - py ** 2, 0, None))
    return np.column_stack([px, py, pz])


def compute():
    data = {}
    for name, (root, loader, offset) in SETS.items():
        runs = [read_run(os.path.join(REPO_ROOT, 'studies', 'results', root, RUN_TAG.format(s))) for s in (0, 1)]
        truth = runs[0][2]
        for fit, init, t in runs[1:]:
            assert np.allclose(t, truth), f"{name}: the two seeds have different events"
        if not np.allclose(runs[0][1], runs[1][1], atol=1e-3):
            print(f"[warn] {name}: hull guesses differ between seeds; using each seed's own")
        imgs, mom = load_images(loader, offset)
        if not np.allclose(mom, truth, atol=1e-2):
            raise RuntimeError(f"{name}: dataset events {offset}-{offset + N_EVENTS - 1} != the runs' truth")
        data[f'{name}_truth'] = truth
        data[f'{name}_reco'] = run_reco(imgs)
        for s, (fit, init, _) in enumerate(runs):
            data[f'{name}_fit{s}'], data[f'{name}_hull{s}'] = fit, init
    return data


def report(data, rng):
    lines = [f"baselines_report.py  {time.strftime('%Y-%m-%d %H:%M')}",
             f"fit: {RUN_TAG.format('{0,1}')} (final config); hull = each fit's step 0; "
             f"reco = {RECO_CKPT}", "pz folded everywhere.", ""]
    for name in SETS:
        t = data[f'{name}_truth']
        lines.append(f"== {name} ({SETS[name][0]}, {len(t)} events) ==")
        est = {'fit s0': data[f'{name}_fit0'], 'fit s1': data[f'{name}_fit1'],
               'hull': data[f'{name}_hull0'], 'reco': data[f'{name}_reco']}
        m = {k: metrics(v, t) for k, v in est.items()}
        for k, mm in m.items():
            lines.append(f"  {k:7s} " + "  ".join(
                f"{lab} {mm[key].mean():.3g} ± {mm[key].std(ddof=1) / np.sqrt(len(t)):.2g} "
                f"(med {np.median(mm[key]):.3g})" for key, lab in LABELS))
        for base in ('hull', 'reco'):
            lines.append(f"  paired fit − {base} (negative = fit better):")
            for key, lab in LABELS:
                if key == 'pbias':
                    continue
                cells = []
                ds_ = []
                for s in (0, 1):
                    bk = f'{name}_hull{s}' if base == 'hull' else f'{name}_reco'
                    d = metrics(data[f'{name}_fit{s}'], t)[key] - metrics(data[bk], t)[key]
                    ds_.append(d)
                    idx = rng.integers(len(d), size=(N_BOOT, len(d)))
                    cells.append(f"s{s} {d.mean():+.3g} ± {d.std(ddof=1) / np.sqrt(len(d)):.2g} "
                                 f"P {(d[idx].mean(1) < 0).mean():.2f}")
                d = np.mean(ds_, axis=0)
                idx = rng.integers(len(d), size=(N_BOOT, len(d)))
                cells.append(f"avg {d.mean():+.3g} ± {d.std(ddof=1) / np.sqrt(len(d)):.2g} "
                             f"P {(d[idx].mean(1) < 0).mean():.2f}")
                lines.append(f"    {lab:20s} " + "   ".join(cells))
        lines.append("")
    return lines


def plot(data, path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = {'fit': '#1f77b4', 'hull': '#9aa5b1', 'reco': '#d62728'}
    for row, name in enumerate(SETS):
        t = data[f'{name}_truth']
        est = {'fit': data[f'{name}_fit0'], 'hull': data[f'{name}_hull0'], 'reco': data[f'{name}_reco']}
        m = {k: metrics(v, t) for k, v in est.items()}
        for ax, (key, lab, lo_hi) in zip(axes[row], [('frac', '|Δp|/|p|', (0, 1)), ('xy', 'xy angle (deg)', (0, 30)),
                                                      ('ang3', '3D angle, pz folded (deg)', (0, 60))]):
            bins = np.linspace(*lo_hi, 41)
            for k, mm in m.items():
                ax.hist(np.clip(mm[key], *lo_hi), bins=bins, histtype='step', lw=1.8, color=colors[k],
                        label=f"{k} (median {np.median(mm[key]):.3g})")
            ax.set_xlabel(lab)
            ax.set_ylabel('events')
            ax.set_title(f"{name} (held out, seed 0)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replot', action='store_true', help='redraw from baselines.npz (no model)')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    npz = os.path.join(OUT_DIR, 'baselines.npz')
    if args.replot:
        data = dict(np.load(npz))
    else:
        data = compute()
        np.savez(npz, **data)
    lines = report(data, np.random.default_rng(0))
    with open(os.path.join(OUT_DIR, 'baselines.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    plot(data, os.path.join(OUT_DIR, 'plot_baselines_report.png'))
    print(f"Wrote {OUT_DIR}")


if __name__ == '__main__':
    main()
