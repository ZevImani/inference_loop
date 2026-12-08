"""
λ scan summary for the unbalanced sliced losses (submit_unbalanced_lambda.sh).

Each results root holds runs tagged sw, swmass_l<λ>, suw1_l<λ> on the same events (seed 0), with no
early stopping. For every run, at the final step (mom_path[-1]), this computes the metrics of
tuning_report.py (median |Δp|/|p|, median |p| bias, median 3D angle with the pz sign folded, fraction
at the |p| bound) and the paired mean of |Δp|(run) − |Δp|(sw) ± SEM (|Δp| and the 3D angle on
|pz| for single-view fits, as in tuning_report.metrics), and plots them against λ, one
line per loss family, with SW (dashed) and the shared initial guess (dotted) as references.

CPU only, reads numpy files; fine on a login node:
    python studies/study_scripts/plot_lambda_sweep.py studies/results/val128_unbal_lam \
        studies/results/electron_val128_unbal_lam
Writes plot_lambda_sweep.png and lambda_sweep.txt into the first root (all roots in one figure, one
row each).
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tuning_report import find_runs, trim, metrics, at   # noqa: E402

FAMILIES = {'swmass': ('sw_mass', 'tab:orange'), 'suw1': ('sliced_uw1', 'tab:green')}
TAG_RE = re.compile(r'^(swmass|suw1)_l([0-9.]+)$')
PANELS = [('frac', 'median |Δp|/|p|'), ('pbias', 'median |p| bias'), ('ang3', 'median 3D angle, |pz| unless dual (°)'),
          ('bound', 'fraction at |p| bound'), ('pair', 'paired Δ|Δp| vs SW (MeV/c)')]


def summarise(root):
    runs = {r['name']: r for r in find_runs(root)}
    if 'sw' not in runs:
        raise SystemExit(f"{root}: no finished 'sw' run to compare against")
    n = trim(list(runs.values()))
    base = runs['sw']
    dp_sw = metrics(at(base, 'final'), base)['dp']

    def row(r, which):
        m = metrics(at(r, which), r)
        d = m['dp'] - dp_sw
        return dict(frac=np.median(m['frac']), pbias=np.median(m['pbias']), ang3=np.median(m['ang3']),
                    bound=np.mean(m['bound']), pair=d.mean(), pair_err=d.std(ddof=1) / np.sqrt(len(d)))

    out = dict(particle=base['particle'], n=n, sw=row(base, 'final'), init=row(base, 'init'), fam={})
    for name, r in runs.items():
        mt = TAG_RE.match(name)
        if mt:
            out['fam'].setdefault(mt.group(1), []).append((float(mt.group(2)), row(r, 'final')))
    for f in out['fam']:
        out['fam'][f].sort(key=lambda t: t[0])
    return out


def write_table(path, roots, sums):
    with open(path, 'w') as fh:
        for root, s in zip(roots, sums):
            fh.write(f"{root}  ({s['particle']}, {s['n']} events, final step, no threshold)\n")
            fh.write(f"{'run':14s} {'|Δp|/|p|':>9s} {'|p|bias':>8s} {'3D':>8s} {'@bound':>7s}"
                     f" {'paired Δ|Δp| vs sw':>20s}\n")
            items = [('init', s['init']), ('sw', s['sw'])] + \
                    [(f"{f}_l{lam:g}", r) for f in s['fam'] for lam, r in s['fam'][f]]
            for name, r in items:
                fh.write(f"{name:14s} {r['frac']:9.3f} {r['pbias']:+8.3f} {r['ang3']:7.1f}° {r['bound']:7.1%}"
                         f" {r['pair']:+11.1f} ± {r['pair_err']:5.1f}\n")
            fh.write("\n")
    print(open(path).read())


def plot(path, roots, sums):
    fig, axes = plt.subplots(len(sums), len(PANELS), figsize=(4 * len(PANELS), 3.4 * len(sums)), squeeze=False)
    for i, (root, s) in enumerate(zip(roots, sums)):
        for j, (key, label) in enumerate(PANELS):
            ax = axes[i, j]
            for f, rows in s['fam'].items():
                lam = [t[0] for t in rows]
                y = [t[1][key] for t in rows]
                name, c = FAMILIES[f]
                if key == 'pair':
                    ax.errorbar(lam, y, yerr=[t[1]['pair_err'] for t in rows], color=c, marker='o',
                                capsize=3, label=name)
                else:
                    ax.plot(lam, y, color=c, marker='o', label=name)
            ax.axhline(s['sw'][key], color='tab:blue', ls='--', label='SW')
            if key != 'pair':
                ax.axhline(s['init'][key], color='k', ls=':', label='initial guess')
            ax.set_xscale('log')
            ax.set_xlabel('λ (px)')
            if i == 0:
                ax.set_title(label, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{os.path.basename(root.rstrip('/'))}\n({s['particle']}, {s['n']} ev)")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+', help='results roots with sw / swmass_l* / suw1_l* runs')
    args = ap.parse_args()
    sums = [summarise(r) for r in args.roots]
    write_table(os.path.join(args.roots[0], 'lambda_sweep.txt'), args.roots, sums)
    plot(os.path.join(args.roots[0], 'plot_lambda_sweep.png'), args.roots, sums)


if __name__ == '__main__':
    main()
