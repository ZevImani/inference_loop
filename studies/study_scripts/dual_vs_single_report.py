"""
Proton two-projection (xy + xz) vs single-view (xy) fits, paired on the same held-out events
(submit_dual_vs_single.sh; ROADMAP P7, also the P4 held-out headline).

Each results root (heldout_val256, heldout_kinked256) holds runs tagged <view>-<loss>-s10_e04-seed<N>,
view single | dual, loss suw1_l3 | sw (| l2, single view only, ROADMAP P3), seeds 0 and 1, all on the same events. `val` and `dual_proj` at
the same event_offset are the same events (checked 2026-12-10); this script re-checks it by asserting
that every run's truth momenta are identical.

Questions: how much does the xz view improve the fit over xy alone, and does it get the sign of pz?

Metrics, at the final step (the runs use min_distance=0, so no early stop):
  folded (fair to the single view, which can't tell pz from −pz; computed on (px, py, |pz|)):
    |Δp|      |p_fit − p_true| in MeV/c
    3D        3D angle between fit and truth (°)
    |pz| err  | |pz_fit| − |pz_true| | in MeV/c
  unfolded (meaningful for the dual view only; the single-view row is the chance reference):
    pz sign   fraction with sign(pz_fit) = sign(pz_true), over events with |pz_true| > --pz_min (20 MeV/c)
    3D signed 3D angle keeping the pz sign
    Δpz       signed pz error (median)
  |p| bias  median (|p_fit| − |p_true|) / |p_true|

Paired comparisons (folded metrics; for suw1 − sw within the dual view also the unfolded |Δp| and 3D,
which count pz-sign misses; Δ = A − B per event, mean ± SEM, P(A better) = fraction of 4000 paired bootstrap
resamples of the events with mean Δ < 0), per seed and on the seed average (each event's metric averaged
over the seeds first, then paired):
  dual − single   per loss: the gain from the xz view
  suw1 − sw       per view: the energy term's effect with one and two views
  OT − l2         single view, if the l2 runs exist: OT loss vs pixel-wise L2 (ROADMAP P3)
Medians are listed alongside. Seed agreement: median angle between the seeds' fits, and the fraction with
the same pz sign. Runs that haven't finished (no summary/summary.npz) are skipped and reported, so the
script also works on a partial study.

CPU only, reads numpy files (the initial guesses are read from events.tar.gz without unpacking);
seconds per root, fine on a login node:
    python studies/study_scripts/dual_vs_single_report.py \\
        studies/results/heldout_val256 studies/results/heldout_kinked256
Writes dual_vs_single.txt and plot_dual_vs_single.png to --out (default studies/study_plots/dual_proton/).
"""
import argparse
import glob
import io
import os
import re
import tarfile

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STUDIES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG_RE = re.compile(r'^(single|dual)-(.+)-(s\d+_e\d+)-seed(\d+)$')
VIEWS = ['single', 'dual']
LOSS_ORDER = ['suw1_l3', 'sw', 'l2']
VIEW_COLOR = {'single': '#2a78d6', 'dual': '#eb6834'}     # categorical slots 1, 2 (as joint_proton_report)
LOSS_STYLE = {'suw1_l3': '-', 'sw': '--', 'l2': ':'}
INK, INK2, GRID = '#1a1a19', '#7a7a74', '#c3c2b7'
PZ_BINS = [(20, 50), (50, 100), (100, 200), (200, np.inf)]
DIP_EDGES = np.array([0, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0])  # |pz| / |p| = |sin(dip)|
N_BOOT = 4000


# ── Loading ───────────────────────────────────────────────────────────────────

def _init_from_events(run_dir):
    """mom_path[0] per event, in event order, from events/ or events.tar.gz (None if neither)."""
    out = {}
    ev_dir = os.path.join(run_dir, 'events')
    if os.path.isdir(ev_dir):
        for f in glob.glob(os.path.join(ev_dir, 'event_*', 'data_files', 'mom_path.npy')):
            k = int(re.search(r'event_(\d+)', f).group(1))
            out[k] = np.load(f).reshape(-1, 3)[0]
    else:
        tar = os.path.join(run_dir, 'events.tar.gz')
        if not os.path.exists(tar):
            return None
        with tarfile.open(tar) as tf:
            for m in tf:
                if m.name.endswith('data_files/mom_path.npy'):
                    k = int(re.search(r'event_(\d+)', m.name).group(1))
                    out[k] = np.load(io.BytesIO(tf.extractfile(m).read())).reshape(-1, 3)[0]
    return np.array([out[k] for k in sorted(out)], dtype=float) if out else None


def _flat(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_root(root):
    runs, skipped = {}, []
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        name = os.path.basename(d)
        m = TAG_RE.match(name)
        if not m or not os.path.isdir(d):
            continue
        summ = os.path.join(d, 'summary', 'summary.npz')
        if not os.path.exists(summ):
            skipped.append(name)
            continue
        view, loss, renoise, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        z = np.load(summ)
        wall = os.path.join(d, 'wall_time.txt')
        n = len(z['truth_momentum'])
        with open(os.path.join(d, 'config.yaml')) as f:
            cfg = yaml.safe_load(f)
        init = _init_from_events(d)
        if init is not None and len(init) != n:
            init = None
        runs[(view, loss, seed)] = dict(
            name=name, renoise=renoise, fit=z['final_momentum'].astype(float),
            truth=z['truth_momentum'].astype(float), init=init, n_steps=z['n_steps'],
            s_ev=float(open(wall).read().split()[0]) / n if os.path.exists(wall) else np.nan,
            cfg=cfg, study=cfg.get('study'))
    if not runs:
        raise SystemExit(f"{root}: no finished runs")
    # Same events in every run: the pairing rests on this
    ref = next(iter(runs.values()))
    n = min(len(r['truth']) for r in runs.values())
    for r in runs.values():
        if not np.allclose(r['truth'][:n], ref['truth'][:n], atol=1e-3):
            raise SystemExit(f"{root}: {r['name']} has different truth momenta from {ref['name']}: not paired")
        for k in ('fit', 'truth', 'n_steps'):
            r[k] = r[k][:n]
        if r['init'] is not None:
            r['init'] = r['init'][:n]
    return runs, skipped, n


def config_diffs(runs):
    """Inference keys that differ between runs, other than the ones the design varies."""
    varied = {'loss.name', 'loss.kwargs.lam', 'seed'}
    flats = {k: _flat(r['cfg'].get('inference')) for k, r in runs.items()}
    keys = set().union(*flats.values())
    out = []
    for key in sorted(keys):
        if key in varied:
            continue
        vals = {repr(f.get(key)) for f in flats.values()}
        if len(vals) > 1:
            by_view = {v: sorted({repr(flats[k].get(key)) for k in flats if k[0] == v}) for v in VIEWS}
            out.append(f"{key}: " + "; ".join(f"{v} {', '.join(by_view[v])}" for v in VIEWS if by_view[v]))
    return out


# ── Metrics ───────────────────────────────────────────────────────────────────

def _angle(a, b):
    c = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _fold(v):
    return np.column_stack([v[:, 0], v[:, 1], np.abs(v[:, 2])])


def metrics(p, t):
    pf, tf = _fold(p), _fold(t)
    pm, tm = np.linalg.norm(p, axis=1), np.linalg.norm(t, axis=1)
    return dict(dp=np.linalg.norm(pf - tf, axis=1), ang3=_angle(pf, tf), dp_signed=np.linalg.norm(p - t, axis=1),
                dpz=np.abs(pf[:, 2] - tf[:, 2]), frac=np.linalg.norm(pf - tf, axis=1) / tm,
                ang3_signed=_angle(p, t), dpz_signed=p[:, 2] - t[:, 2], pbias=(pm - tm) / tm,
                sign_ok=np.sign(p[:, 2]) == np.sign(t[:, 2]))


PAIRED = [('dp', '|Δp|', 'MeV/c'), ('ang3', '3D', '°'), ('dpz', '|pz| err', 'MeV/c')]
PAIRED_UNFOLDED = [('dp_signed', '|Δp| unf', 'MeV/c'), ('ang3_signed', '3D unf', '°')]   # dual vs dual only


def paired(a, b, seed=0):
    """a, b per-event arrays; returns mean Δ, SEM, P(a better) by paired bootstrap."""
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), float((d[idx].mean(axis=1) < 0).mean())


def sign_acc(m, t, lo, hi=np.inf):
    k = (np.abs(t[:, 2]) > lo) & (np.abs(t[:, 2]) <= hi)
    if not k.any():
        return np.nan, np.nan, 0
    a = m['sign_ok'][k].mean()
    return a, np.sqrt(a * (1 - a) / k.sum()), int(k.sum())


# ── Report ────────────────────────────────────────────────────────────────────

def report_root(label, root, runs, skipped, n, pz_min):
    t = next(iter(runs.values()))['truth']
    seeds = sorted({k[2] for k in runs})
    losses = [l for l in LOSS_ORDER if any(k[1] == l for k in runs)] + \
        sorted({k[1] for k in runs} - set(LOSS_ORDER))
    M = {k: metrics(r['fit'], r['truth']) for k, r in runs.items()}
    L = [f"══ {label}: {root} ({n} events) ══",
         f"truth: median |p| {np.median(np.linalg.norm(t, axis=1)):.0f} MeV/c, median |pz| "
         f"{np.median(np.abs(t[:, 2])):.0f}, |pz| ≤ {pz_min:g}: {np.mean(np.abs(t[:, 2]) <= pz_min):.0%} "
         f"(excluded from pz sign)"]
    L.append(f"runs: {len(runs)} finished; not finished (skipped): {', '.join(skipped) or 'none'}")
    diffs = config_diffs(runs)
    L.append("inference config differences beyond loss/seed: " + ("none" if not diffs else ""))
    L += [f"    {d}" for d in diffs]
    L.append("")

    # Per-run table
    head = (f"{'run':32s} {'med|Δp|':>8s} {'mean|Δp|':>14s} {'med3D':>6s} {'mean3D':>12s} {'med|pz|e':>8s}"
            f" {'|p|bias':>7s} {'pz sign':>14s} {'3D sgn':>6s} {'Δpz':>6s} {'init3D':>6s} {'s/ev':>5s}")
    L += ["Per run (folded unless noted; medians; mean ± SEM; pz sign ± binomial SE; init3D = median folded "
          "3D angle of the start):", head, '-' * len(head)]
    for key in sorted(runs, key=lambda k: (losses.index(k[1]), VIEWS.index(k[0]), k[2])):
        r, m = runs[key], M[key]
        a, se, _ = sign_acc(m, t, pz_min)
        init3 = np.median(metrics(r['init'], t)['ang3']) if r['init'] is not None else np.nan
        sem3 = m['ang3'].std(ddof=1) / np.sqrt(n)
        semp = m['dp'].std(ddof=1) / np.sqrt(n)
        L.append(f"{r['name']:32s} {np.median(m['dp']):8.1f} {m['dp'].mean():7.1f} ±{semp:5.1f} "
                 f"{np.median(m['ang3']):5.2f}° {m['ang3'].mean():5.2f} ±{sem3:4.2f}° {np.median(m['dpz']):8.1f}"
                 f" {100 * np.median(m['pbias']):+6.1f}% {a:7.1%} ±{se:5.1%} {np.median(m['ang3_signed']):5.2f}°"
                 f" {np.median(m['dpz_signed']):+6.1f} {init3:5.1f}° {r['s_ev']:5.0f}")
    L.append("(single-view pz sign and 3D sgn are the chance reference: one xy view can't tell the sign.)")
    L.append("")

    # pz sign by |pz| (dual)
    L.append(f"pz-sign accuracy by |pz_true| (MeV/c), dual runs:")
    L.append(f"{'run':32s} " + " ".join(f"{f'({lo:g},{hi:g}]':>16s}" for lo, hi in PZ_BINS))
    for key in sorted((k for k in runs if k[0] == 'dual'), key=lambda k: (losses.index(k[1]), k[2])):
        cells = []
        for lo, hi in PZ_BINS:
            a, se, k = sign_acc(M[key], t, lo, hi)
            cells.append(f"{a:6.1%} (n={k:3d})" if k else f"{'—':>16s}")
        L.append(f"{runs[key]['name']:32s} " + " ".join(f"{c:>16s}" for c in cells))
    L.append("")

    def seed_avg(view, loss, metric):
        arr = [M[(view, loss, s)][metric] for s in seeds if (view, loss, s) in M]
        return np.mean(arr, axis=0) if len(arr) == len(seeds) else None

    def paired_block(title, pairs):
        out = [title]
        head = f"{'':24s} {'metric':>14s} " + " ".join(f"{f'seed {s}':>16s}" for s in seeds) + \
            f" {'seed avg':>16s} {'P(A better)':>11s} {'med A':>7s} {'med B':>7s}"
        out.append(head)
        any_row = False
        for name, A, B in pairs:
            mets = PAIRED + (PAIRED_UNFOLDED if A[0] == B[0] == 'dual' else [])
            for met, lab, unit in mets:
                cells = []
                for s in seeds:
                    if A + (s,) in M and B + (s,) in M:
                        mu, se, _ = paired(M[A + (s,)][met], M[B + (s,)][met])
                        cells.append(f"{mu:+7.2f} ±{se:5.2f}")
                    else:
                        cells.append(f"{'—':>14s}")
                a, b = seed_avg(*A, met), seed_avg(*B, met)
                if a is None or b is None:
                    if all(c.strip() == '—' for c in cells):
                        continue
                    avg = f"{'—':>16s} {'—':>11s} {'':>7s} {'':>7s}"
                else:
                    mu, se, pw = paired(a, b)
                    avg = f"{mu:+7.2f} ±{se:5.2f}  {pw:11.3f} {np.median(a):7.2f} {np.median(b):7.2f}"
                out.append(f"{name:24s} {lab + ' ' + unit:>14s} " + " ".join(f"{c:>16s}" for c in cells) + " " + avg)
                any_row = True
        return out + [""] if any_row else [title, "  (not enough finished runs)", ""]

    L += paired_block("Paired Δ = A − B, dual − single (folded; mean ± SEM; negative = dual better):",
                      [(f"{loss}: dual − single", ('dual', loss), ('single', loss)) for loss in losses])
    L += paired_block("Paired Δ = A − B, suw1_l3 − sw within a view (folded, plus unfolded for dual; "
                      "negative = suw1 better):",
                      [(f"{v}: suw1 − sw", (v, 'suw1_l3'), (v, 'sw')) for v in VIEWS
                       if 'suw1_l3' in losses and 'sw' in losses])
    if 'l2' in losses:   # single view only (ROADMAP P3: OT vs pixel L2 in real inference)
        L += paired_block("Paired Δ = A − B, OT loss − L2, single view (folded; negative = OT better):",
                          [(f"single: {o} − l2", ('single', o), ('single', 'l2'))
                           for o in ('suw1_l3', 'sw') if o in losses])

    # Seed agreement
    if len(seeds) >= 2:
        L.append(f"Seed agreement (seed {seeds[0]} vs {seeds[1]}): median angle between the fits, same pz sign")
        for key in sorted({k[:2] for k in runs}, key=lambda k: (losses.index(k[1]), VIEWS.index(k[0]))):
            a, b = runs.get(key + (seeds[0],)), runs.get(key + (seeds[1],))
            if a and b:
                ang = _angle(a['fit'], b['fit']) if key[0] == 'dual' else _angle(_fold(a['fit']), _fold(b['fit']))
                same = np.mean(np.sign(a['fit'][:, 2]) == np.sign(b['fit'][:, 2]))
                L.append(f"  {key[0]:6s} {key[1]:8s} {np.median(ang):5.2f}°  same sign {same:.0%}"
                         + ("" if key[0] == 'dual' else " (folded angle; sign arbitrary)"))
        L.append("")
    return L, M, t


# ── Plot ──────────────────────────────────────────────────────────────────────

def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(alpha=0.25, lw=0.6)


def plot(results, out):
    rows = len(results)
    fig, axes = plt.subplots(rows, 3, figsize=(14, 4.1 * rows), squeeze=False)
    for i, (label, runs, M, t) in enumerate(results):
        seeds = sorted({k[2] for k in runs})
        losses = [l for l in LOSS_ORDER if any(k[1] == l for k in runs)]

        def avg(view, loss, met):
            arr = [M[(view, loss, s)][met] for s in seeds if (view, loss, s) in M]
            return np.mean(arr, axis=0) if arr else None

        # (a) CDF of the folded 3D angle, seed-averaged per event
        ax = axes[i, 0]
        for loss in losses:
            for view in VIEWS:
                a = avg(view, loss, 'ang3')
                if a is None:
                    continue
                x = np.sort(a)
                ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=VIEW_COLOR[view], ls=LOSS_STYLE.get(loss, ':'),
                        lw=2, label=f"{view}, {loss} (median {np.median(a):.1f}°)")
        ax.set_xscale('log')
        ax.set_xlabel('3D angle, pz folded (°)', color=INK)
        ax.set_ylabel('fraction of events', color=INK)
        ax.set_title(f"{label}: 3D angle error (seed avg)", fontsize=10, color=INK)
        ax.legend(fontsize=7, frameon=False, loc='lower right')
        _style(ax)

        # (b) median folded 3D angle vs |pz|/|p|
        ax = axes[i, 1]
        dip = np.abs(t[:, 2]) / np.linalg.norm(t, axis=1)
        b = np.digitize(dip, DIP_EDGES[1:-1])
        centers = 0.5 * (DIP_EDGES[1:] + DIP_EDGES[:-1])
        for loss in losses:
            for view in VIEWS:
                a = avg(view, loss, 'ang3')
                if a is None:
                    continue
                med = np.array([np.median(a[b == j]) if np.any(b == j) else np.nan for j in range(len(centers))])
                ax.plot(centers, med, color=VIEW_COLOR[view], ls=LOSS_STYLE.get(loss, ':'), lw=2, marker='o',
                        ms=8, mec='#ffffff', mew=1.5, label=f"{view}, {loss}")
        counts = np.bincount(b, minlength=len(centers))
        for c, k in zip(centers, counts):
            if not k:
                continue
            ax.annotate(f"n={k}", (c, 0), xycoords=('data', 'axes fraction'), xytext=(0, 3),
                        textcoords='offset points', ha='center', fontsize=7, color=INK2)
        ax.set_xlabel('|pz| / |p| (true)', color=INK)
        ax.set_ylabel('median 3D angle, pz folded (°)', color=INK)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, DIP_EDGES[np.max(np.nonzero(counts))+1])
        ax.set_title(f"{label}: error vs out-of-plane fraction", fontsize=10, color=INK)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        _style(ax)

        # (c) per-event single vs dual, suw1 (seed avg)
        ax = axes[i, 2]
        loss = losses[0] if losses else None
        s_, d_ = (avg('single', loss, 'ang3'), avg('dual', loss, 'ang3')) if loss else (None, None)
        if s_ is not None and d_ is not None:
            ax.scatter(s_, d_, s=14, color=VIEW_COLOR['dual'], alpha=0.6, edgecolors='none')
            lo, hi = 0.8 * min(s_.min(), d_.min(), 1), 1.2 * max(s_.max(), d_.max())
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.text(0.03, 0.97, f"dual better in {np.mean(d_ < s_):.0%} of events", transform=ax.transAxes,
                    va='top', fontsize=8, color=INK)
        else:
            ax.text(0.5, 0.5, 'single-view runs not finished', transform=ax.transAxes, ha='center',
                    color=INK2, fontsize=9)
        ax.set_xlabel('single view: 3D angle, folded (°)', color=INK)
        ax.set_ylabel('dual view: 3D angle, folded (°)', color=INK)
        ax.set_title(f"{label}: per event, {loss} (seed avg)", fontsize=10, color=INK)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+', help='results roots (e.g. heldout_val256 heldout_kinked256)')
    ap.add_argument('--labels', nargs='+', help='one label per root (default: val / kinked from the name)')
    ap.add_argument('--pz_min', type=float, default=20.0, help='|pz_true| below this is left out of pz sign')
    ap.add_argument('--out', default=os.path.join(STUDIES_DIR, 'study_plots', 'dual_proton'))
    args = ap.parse_args()
    labels = args.labels or [('kinked' if 'kinked' in os.path.basename(r.rstrip('/')) else 'val')
                             for r in args.roots]

    lines = ["Proton two-projection (xy + xz) vs single view (xy), paired on the same events. "
             "See the script docstring for definitions.", ""]
    results = []
    for label, root in zip(labels, args.roots):
        runs, skipped, n = load_root(root)
        L, M, t = report_root(label, root, runs, skipped, n, args.pz_min)
        lines += L
        results.append((label, runs, M, t))

    os.makedirs(args.out, exist_ok=True)
    txt = os.path.join(args.out, 'dual_vs_single.txt')
    with open(txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    png = os.path.join(args.out, 'plot_dual_vs_single.png')
    plot(results, png)
    print(f"saved {txt}\nsaved {png}")


if __name__ == '__main__':
    main()
