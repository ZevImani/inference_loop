"""
Tuning report for a study of runs on the same events (proton, electron or photon), compared run by run:
initial guess, early-stop threshold replay, renoising, losses and other options. Used by
submit_electron_tune.sh, submit_electron_events.sh and submit_unbalanced_loss.sh.

Every run in those studies is made with inference.min_distance=0 (no early stopping), so any threshold can
be replayed exactly from the saved per-step losses: the trajectory before a stop does not depend on the
threshold. A fit with threshold `thr` stops at the first step whose best-so-far loss is < thr and reports
that step's momentum (mom_path[k], as the runner's summary does).

For each run this reports, on the events all runs share:
  init   the starting guess (mom_path[0])
  final  mom_path[-1], what the runner reports with no threshold
  best   the momentum of the lowest-loss step (argmin dist_path)
  thr*   final at the replayed threshold chosen below
with these metrics (medians over events):
  |Δp|/|p|      relative momentum error
  ||p|| bias    median of (|p_fit| − |p_true|) / |p_true|, signed
  xy angle      angle between the fitted and true (px, py)
  3D angle      angle in 3D
For single-view fits |Δp| (also in the paired Δ and the threshold pick) and the 3D angle are computed
on (px, py, |pz|), since one xy projection cannot tell pz from −pz; dual (xy + xz) fits keep the sign.
  @bound        fraction of fits sitting on the |p| bound from ke_min / ke_max
The threshold table is per run, because a renoised chain's loss is biased low and depends on the
renoise settings. "Paired Δ" is the mean over events of |Δp|(thr) − |Δp|(no threshold) ± SEM.

CPU only, reads numpy files; fine on a login node:
    python studies/study_scripts/tuning_report.py studies/results/electron_val128_init ...
Writes <root>/<particle>_tuning.txt and <root>/plot_<particle>_tuning.png per results root, and
<root>/plot_<particle>_threshold.png with the threshold curves (particle from the runs' config).
"""
import argparse
import glob
import importlib.util
import os

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# particles.py without importing the protoninfer package (whose __init__ imports torch)
_spec = importlib.util.spec_from_file_location('particles', os.path.join(REPO_ROOT, 'protoninfer', 'particles.py'))
particles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(particles)

THRESHOLDS = np.round(np.geomspace(0.05, 4.0, 31), 4)   # single-view loss; doubled for dual fits
P_BINS = {'electron': [(0, 40), (40, 70), (70, 1e9)],   # truth |p| bins (MeV/c) for the breakdown
          'photon': [(0, 40), (40, 70), (70, 1e9)],
          'proton': [(0, 330), (330, 400), (400, 1e9)]}  # proton KE 40-110 MeV = |p| 277-468
EMPTY_FRAC = 0.1   # photons: Σ target pixels / |p| below this = near-empty image (~8% of photons64)


# ── Loading ───────────────────────────────────────────────────────────────────

def load_run(run_dir):
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    events = sorted(glob.glob(os.path.join(run_dir, 'events', 'event_*', 'data_files')))
    if not events:
        tar = os.path.join(run_dir, 'events.tar.gz')
        hint = f" (unpack it: tar -xzf {tar} -C {run_dir})" if os.path.exists(tar) else ""
        raise FileNotFoundError(f"no events/ in {run_dir}{hint}")
    moms, dists, truths, dep = [], [], [], []
    for d in events:
        moms.append(np.load(os.path.join(d, 'mom_path.npy')).reshape(-1, 3))
        dists.append(np.load(os.path.join(d, 'dist_path.npy')))
        truths.append(np.load(os.path.join(d, 'truth_mom.npy')).reshape(3))
        # Σ target pixels / |p_true| (xy view): photons that convert outside the crop leave almost nothing
        tgt = os.path.join(d, 'target_img.npy')
        dep.append(float(np.load(tgt).sum()) / np.linalg.norm(truths[-1]) if os.path.exists(tgt) else np.nan)
    inf = cfg['inference']
    particle = particles.get_particle(inf.get('particle', 'proton'))
    opt = inf['optimizer']
    wall = os.path.join(run_dir, 'wall_time.txt')
    return dict(
        name=os.path.basename(run_dir.rstrip('/')),
        particle=particle.name,
        dual=str(cfg.get('study')).startswith('dual'),     # dual_proj, dual_kinked (xy + xz)
        moms=moms, dists=dists, truth=np.array(truths), dep=np.array(dep),
        min_distance=inf.get('min_distance'),
        pmin=particle.ke_to_pmag(opt['ke_min']) if opt.get('ke_min') is not None else 0.0,
        pmax=particle.ke_to_pmag(opt['ke_max']) if opt.get('ke_max') is not None else np.inf,
        s_per_event=float(open(wall).read().split()[0]) / len(events) if os.path.exists(wall) else None,
    )


def find_runs(root):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, 'config.yaml')) \
                and os.path.isdir(os.path.join(d, 'events')):
            try:
                runs.append(load_run(d))
            except FileNotFoundError as e:
                print(f"[skip] {e}")
    order = {'default': 0}
    return sorted(runs, key=lambda r: (order.get(r['name'], 1), r['name']))


def trim(runs):
    """Cut every run to the events they all have (runs can differ in n_events)."""
    n = min(len(r['moms']) for r in runs)
    for r in runs:
        r['moms'], r['dists'], r['truth'], r['dep'] = r['moms'][:n], r['dists'][:n], r['truth'][:n], r['dep'][:n]
    return n


# ── Metrics ───────────────────────────────────────────────────────────────────

def _angle(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    c = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def fold_pz(v):
    """(N, 3) with pz -> |pz|: one xy projection cannot tell pz from −pz."""
    return np.column_stack([v[:, 0], v[:, 1], np.abs(v[:, 2])])


def metrics(p, r):
    """Per-event metric arrays for fitted momenta p (N, 3) of run r. Single-view fits are scored on
    |pz| (dp, frac, ang3); dual xy + xz fits keep the pz sign."""
    truth = r['truth']
    if not r['dual']:
        p, truth = fold_pz(p), fold_pz(truth)
    pm, tm = np.linalg.norm(p, axis=1), np.linalg.norm(truth, axis=1)
    return dict(
        dp=np.linalg.norm(p - truth, axis=1),
        frac=np.linalg.norm(p - truth, axis=1) / tm,
        pbias=(pm - tm) / tm,
        xy=_angle(p[:, :2], truth[:, :2]),
        ang3=_angle(p, truth),
        bound=(pm >= r['pmax'] * 0.999) | (pm <= r['pmin'] * 1.001),
    )


def stop_index(dist, thr):
    """Step at which a fit with threshold thr stops (last step if never)."""
    best = np.minimum.accumulate(dist)
    hit = np.nonzero(best[1:] < thr)[0]
    return int(hit[0]) + 1 if len(hit) else len(dist) - 1


def at(r, which, thr=None):
    if which == 'init':
        return np.array([m[0] for m in r['moms']])
    if which == 'final':
        return np.array([m[-1] for m in r['moms']])
    if which == 'best':
        return np.array([m[int(np.argmin(d))] for m, d in zip(r['moms'], r['dists'])])
    return np.array([m[stop_index(d, thr)] for m, d in zip(r['moms'], r['dists'])])


def threshold_table(r):
    """Rows (thr, frac stopped, mean steps, median |Δp|/|p|, paired Δ mean, SEM, median xy angle)."""
    base = metrics(at(r, 'final'), r)
    scale = 2 if r['dual'] else 1
    rows = []
    for thr in THRESHOLDS * scale:
        ks = np.array([stop_index(d, thr) for d in r['dists']])
        n_max = np.array([len(d) - 1 for d in r['dists']])
        m = metrics(at(r, 'thr', thr), r)
        diff = m['dp'] - base['dp']
        rows.append((thr, np.mean(ks < n_max), ks.mean(), np.median(m['frac']),
                     diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), np.median(m['xy'])))
    return rows


def pick_threshold(rows):
    """Loosest threshold (fewest steps) whose paired Δ|Δp| is within 1 SEM of no threshold, or better."""
    ok = [row for row in rows if row[4] <= row[5]]
    return min(ok, key=lambda row: row[2]) if ok else None


# ── Report ────────────────────────────────────────────────────────────────────

def _fmt(m):
    return (f"{np.median(m['frac']):7.3f} {np.median(m['pbias']):+7.3f} {np.median(m['xy']):6.1f}° "
            f"{np.median(m['ang3']):6.1f}° {np.mean(m['bound']):6.1%}")


def report(root, runs, n):
    particle = runs[0]['particle']
    lines = [f"{particle.capitalize()} tuning: {root}", f"{len(runs)} runs, first {n} events each (paired)",
             "|Δp| and the 3D angle use |pz| (pz sign folded) except for runs marked (dual).", ""]
    head = (f"{'run':22s} {'est':6s} {'|Δp|/|p|':>8s} {'|p|bias':>7s} {'xy':>7s} {'3D':>7s}"
            f" {'@bound':>6s}   steps  s/event")
    lines += [head, '-' * len(head)]
    picks = {}
    for r in runs:
        rows = threshold_table(r)
        pick = pick_threshold(rows)
        picks[r['name']] = (rows, pick)
        s_ev = f"{r['s_per_event']:7.1f}" if r['s_per_event'] else "      –"
        for est in ('init', 'final', 'best') + (('thr',) if pick else ()):
            thr = pick[0] if est == 'thr' else None
            m = metrics(at(r, est, thr), r)
            label = f"thr{thr:.3g}" if est == 'thr' else est
            steps = (f"{pick[2]:6.1f}" if est == 'thr' else
                     f"{np.mean([len(d) - 1 for d in r['dists']]):6.1f}" if est == 'final' else "     ")
            name = f"{r['name']}{' (dual)' if r['dual'] else ''}" if est == 'init' else ''
            lines.append(f"{name:22s} {label:6s} {_fmt(m)}"
                         f"   {steps} {s_ev if est == 'final' else ''}")
        lines.append('')

    lines += ["Final |Δp|/|p| (median) by truth |p| bin:",
              f"{'run':22s} " + " ".join(f"{f'{lo:.0f}-{hi:.0f}' if hi < 1e8 else f'>{lo:.0f}':>9s}"
                                          for lo, hi in P_BINS[particle])]
    for r in runs:
        tm = np.linalg.norm(r['truth'], axis=1)
        m = metrics(at(r, 'final'), r)
        cells = []
        for lo, hi in P_BINS[particle]:
            sel = (tm >= lo) & (tm < hi)
            cells.append(f"{np.median(m['frac'][sel]):9.3f}" if sel.any() else f"{'–':>9s}")
        lines.append(f"{r['name']:22s} " + " ".join(cells))

    if particle == 'photon':
        # Near-empty photons (Compton scatter, then conversion outside the crop) carry no momentum
        # information, so report the fit with and without them.
        dep = runs[0]['dep']
        lines += ["", f"Photons by deposited fraction Σ pixels / |p| (xy target; < {EMPTY_FRAC} = near-empty, "
                      f"{np.mean(dep < EMPTY_FRAC):.1%} of events). Median |Δp|/|p| and 3D angle, init -> final:"]
        for r in runs:
            cells = []
            for lbl, sel in ((f'≥{EMPTY_FRAC}', dep >= EMPTY_FRAC), (f'<{EMPTY_FRAC}', dep < EMPTY_FRAC)):
                if not sel.any():
                    continue
                mi, mf = metrics(at(r, 'init'), r), metrics(at(r, 'final'), r)
                cells.append(f"{lbl}: {np.median(mi['frac'][sel]):.3f}->{np.median(mf['frac'][sel]):.3f}, "
                             f"{np.median(mi['ang3'][sel]):.1f}°->{np.median(mf['ang3'][sel]):.1f}°")
            lines.append(f"  {r['name']:22s} " + "   ".join(cells))

    lines += ["", "Early-stop threshold replay (SW1 is xy + xz for dual fits). 'pick' = loosest threshold",
              "whose paired Δ|Δp| is within 1 SEM of no threshold, or better.", ""]
    for r in runs:
        rows, pick = picks[r['name']]
        lines.append(f"{r['name']}{' (dual)' if r['dual'] else ''}:")
        lines.append(f"  {'thr':>7s} {'stopped':>8s} {'steps':>6s} {'|Δp|/|p|':>9s} {'paired Δ|Δp| (MeV)':>20s} {'xy':>6s}")
        first_stop = next((i for i, row in enumerate(rows) if row[1] > 0), len(rows) - 1)
        for row in rows[max(first_stop - 1, 0):]:   # one never-stops row, then the rest
            flag = '  <- pick' if pick is not None and row[0] == pick[0] else ''
            lines.append(f"  {row[0]:7.3f} {row[1]:8.1%} {row[2]:6.1f} {row[3]:9.3f} "
                         f"{row[4]:+12.2f} ± {row[5]:5.2f} {row[6]:5.1f}°{flag}")
        lines.append('')
    return '\n'.join(lines), picks


def plot_summary(root, runs, n):
    keys = [('frac', '|Δp| / |p|  (median)'), ('pbias', '|p| bias (median)'), ('xy', 'xy angle (deg, median)'),
            ('ang3', '3D angle, |pz| unless dual (deg)'), ('bound', 'fraction at |p| bound')]
    names = [r['name'] for r in runs]
    y = np.arange(len(runs))
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 0.35 * len(runs) + 1.6), sharey=True)
    for ax, (k, title) in zip(axes, keys):
        for est, mk, c in (('init', 'o', '#9aa5b1'), ('final', 's', '#1f77b4'), ('best', 'D', '#ff7f0e')):
            vals = []
            for r in runs:
                m = metrics(at(r, est), r)
                vals.append(np.mean(m[k]) if k == 'bound' else np.median(m[k]))
            ax.scatter(vals, y, marker=mk, color=c, s=22, label=est, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.grid(axis='x', alpha=0.3)
        if k == 'pbias':
            ax.axvline(0, color='k', lw=0.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=7, loc='lower right')
    fig.suptitle(f"{os.path.basename(root.rstrip('/'))}: {n} paired events", fontsize=10)
    fig.tight_layout()
    out = os.path.join(root, f"plot_{runs[0]['particle']}_tuning.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_thresholds(root, runs, picks):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in runs:
        rows, pick = picks[r['name']]
        rows = np.array(rows)
        line, = axes[0].plot(rows[:, 2], rows[:, 3], '.-', ms=3, lw=1, label=r['name'])
        axes[1].plot(rows[:, 0], rows[:, 2], '.-', ms=3, lw=1, color=line.get_color())
        if pick is not None:
            axes[0].plot(pick[2], pick[3], 'o', mfc='none', color=line.get_color(), ms=8)
    axes[0].set_xlabel('mean steps taken')
    axes[0].set_ylabel('median |Δp| / |p|  (|pz| unless dual)')
    axes[0].set_title('error vs cost as the threshold loosens (o = pick)', fontsize=9)
    axes[1].set_xscale('log')
    axes[1].set_xlabel('loss threshold (xy + xz for dual)')
    axes[1].set_ylabel('mean steps taken')
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(root, f"plot_{runs[0]['particle']}_threshold.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', help='results roots, each holding one folder per run')
    args = parser.parse_args()
    for root in args.roots:
        runs = find_runs(root)
        for r in runs:
            if r['min_distance']:
                print(f"[warn] {r['name']} ran with min_distance={r['min_distance']}: its fits may have "
                      f"stopped early, so only thresholds >= that value replay exactly")
        if not runs:
            print(f"[skip] no finished runs with events/ in {root}")
            continue
        n = trim(runs)
        text, picks = report(root, runs, n)
        out = os.path.join(root, f"{runs[0]['particle']}_tuning.txt")
        with open(out, 'w') as f:
            f.write(text + '\n')
        print(text)
        print(f"Saved {out}")
        print(f"Saved {plot_summary(root, runs, n)}")
        print(f"Saved {plot_thresholds(root, runs, picks)}\n")


if __name__ == '__main__':
    main()
