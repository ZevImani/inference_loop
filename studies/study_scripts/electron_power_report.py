"""
Electron inference report (submit_electron_power.sh): what does the fit add over its starting guess?

Reads three results roots (all electron val, first 128 events, seed 0, min_distance=0, so every run pairs
event by event; links shared between roots are counted once):
  electron_val128_unbal_lam      sw, swmass_l<λ>, suw1_l<λ>: vertex init, default renoise (the λ scan)
  electron_val128_renoise_unbal  suw1_l<λ>-<renoise>: renoise x λ, vertex init       (part A)
  electron_val128_weak_init      <loss>-<start>: vertex | ang30 | pm05 | ang30_pm05 | random  (part B)

Metrics (tuning_report.metrics, pz sign folded): 3D angle, |p| error = ||p_fit| − |p_true|| / |p_true|,
|Δp|/|p|, |Δp| (MeV/c). "Gain" = paired mean over events of |Δp|(final) − |Δp|(start) ± SEM (negative =
the fit improved on its own starting point); "improved" = fraction of events with |Δp|(final) < |Δp|(start).

Figures (written to --out, default studies/study_plots/electron_power/):
  plot_electron_tradeoff.png   median 3D angle vs median |p| error: (a) λ curves for sw_mass and sliced_uw1
                               with SW and the vertex start, (b) renoise variants of suw1 at each λ
  plot_electron_weak_init.png  one panel per start type: arrow from the start to each loss's final point
  plot_electron_gain.png       gain (final − start, MeV/c) per start type and loss, ± SEM
and electron_power.txt with the tables.

CPU only, reads numpy files; fine on a login node:
    python studies/study_scripts/electron_power_report.py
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
from tuning_report import load_run, trim, metrics, at   # noqa: E402

STUDIES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(STUDIES_DIR, 'results')
ROOTS = {'lam': 'electron_val128_unbal_lam', 'ren': 'electron_val128_renoise_unbal',
         'weak': 'electron_val128_weak_init'}
STARTS = ['vertex', 'ang30', 'pm05', 'ang30_pm05', 'random']
RENOISE = ['none', 'const05', 's10_e05', 's10_e03', 's10_e01']
# Categorical slots in fixed order, keyed by entity so a loss keeps its color in every figure.
SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
LOSS_COLOR = {'sw': SLOTS[0], 'suw1_l3': SLOTS[1], 'suw1_l10': SLOTS[2]}
FAMILY_COLOR = {'suw1': SLOTS[1], 'swmass': SLOTS[3]}
MARKERS = {'none': 'o', 'const05': 's', 's10_e05': '^', 's10_e03': 'D', 's10_e01': 'v'}
INK, MUTED, SURFACE = '#1a1a19', '#7a7a74', '#fcfcfb'
LAM_RE = re.compile(r'^(swmass|suw1)_l([0-9.]+)$')


def loss_color(loss):
    if loss in LOSS_COLOR:
        return LOSS_COLOR[loss]
    # next free slot for a further λ (e.g. ELEC_LAMS=5); slot 3 is the sw_mass family in the λ panel
    LOSS_COLOR[loss] = SLOTS[(len(LOSS_COLOR) + 1) % len(SLOTS)]
    return LOSS_COLOR[loss]


def load_roots(results):
    """{root key: {tag: run}}, each run loaded once (links share the loaded object), all trimmed together."""
    seen, out = {}, {}
    for key, root in ROOTS.items():
        out[key] = {}
        path = os.path.join(results, root)
        if not os.path.isdir(path):
            print(f"[skip] {path} does not exist yet")
            continue
        for tag in sorted(os.listdir(path)):
            d = os.path.join(path, tag)
            if not (os.path.isdir(os.path.join(d, 'events')) and os.path.exists(os.path.join(d, 'config.yaml'))):
                continue
            real = os.path.realpath(d)
            if real not in seen:
                try:
                    seen[real] = load_run(d)
                except FileNotFoundError as e:
                    print(f"[skip] {e}")
                    continue
            out[key][tag] = seen[real]
    runs = list(seen.values())
    if not runs:
        raise SystemExit("no finished electron runs found")
    return out, trim(runs)


def summary(r, which):
    m = metrics(at(r, which), r)
    return dict(ang3=np.median(m['ang3']), perr=np.median(np.abs(m['pbias'])), frac=np.median(m['frac']),
                pbias=np.median(m['pbias']), bound=np.mean(m['bound']), dp=m['dp'])


def gain(r):
    s, f = summary(r, 'init'), summary(r, 'final')
    d = f['dp'] - s['dp']
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), np.mean(d < 0)


def fmt_row(name, r):
    s, f = summary(r, 'init'), summary(r, 'final')
    g, ge, imp = gain(r)
    return (f"{name:24s} {s['ang3']:6.1f}° {s['perr']:6.3f} {s['frac']:6.3f} | {f['ang3']:6.1f}° {f['perr']:6.3f}"
            f" {f['frac']:6.3f} {f['pbias']:+7.3f} {f['bound']:6.1%} | {g:+7.2f} ± {ge:4.2f} {imp:6.1%}")


HEAD = (f"{'run':24s} {'start: 3D':>9s} {'|p|err':>6s} {'|Δp|/p':>6s} | {'final: 3D':>9s} {'|p|err':>6s}"
        f" {'|Δp|/p':>6s} {'bias':>7s} {'@bnd':>6s} | {'gain (MeV/c)':>15s} {'improv':>6s}")


def tables(R, n):
    L = [f"Electron inference report: first {n} events of electron val, paired; pz folded; medians except gain",
         "|p|err = median ||p_fit| − |p_true|| / |p_true|; gain = mean |Δp|(final) − |Δp|(start) ± SEM "
         "(negative = the fit improved on its start); improv = fraction of events improved", ""]
    if R['lam']:
        L += [f"λ scan ({ROOTS['lam']}): vertex start, default renoise", HEAD, '-' * len(HEAD)]

        def lam_key(t):
            m = LAM_RE.match(t)
            return (m.group(1), float(m.group(2))) if m else ('', 0.0)
        for t in sorted(R['lam'], key=lam_key):
            L.append(fmt_row(t, R['lam'][t]))
        L.append('')
    if R['ren']:
        L += [f"Renoise x λ ({ROOTS['ren']}): vertex start", HEAD, '-' * len(HEAD)]
        for t in sorted(R['ren'], key=lambda t: (t.split('-')[0], RENOISE.index(t.split('-')[1])
                                                  if t.split('-')[1] in RENOISE else 99)):
            L.append(fmt_row(t, R['ren'][t]))
        L.append('')
    if R['weak']:
        L += [f"Weakened starts ({ROOTS['weak']}): default renoise", HEAD, '-' * len(HEAD)]
        for t in sorted(R['weak'], key=lambda t: (STARTS.index(t.split('-')[1]) if t.split('-')[1] in STARTS
                                                   else 99, t)):
            L.append(fmt_row(t, R['weak'][t]))
        L.append('')
    return '\n'.join(L)


def _style(ax, title):
    ax.set_xlabel('median 3D angle error, |pz| (°)')
    ax.set_ylabel('median ||p| error| / |p|')
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.25)


def _start_marker(ax, s, label='vertex start'):
    ax.plot(s['ang3'], s['perr'], marker='*', ms=14, color=INK, mec=SURFACE, mew=1, ls='none', zorder=5,
            label=label)


def plot_tradeoff(R, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    fams = {}
    for t, r in R['lam'].items():
        m = LAM_RE.match(t)
        if m:
            fams.setdefault(m.group(1), []).append((float(m.group(2)), summary(r, 'final')))
    for fam, pts in fams.items():
        pts.sort(key=lambda p: p[0])
        x, y = [p[1]['ang3'] for p in pts], [p[1]['perr'] for p in pts]
        ax.plot(x, y, '-o', color=FAMILY_COLOR[fam], lw=2, ms=8, mec=SURFACE, mew=1.5,
                label={'suw1': 'sliced_uw1', 'swmass': 'sw_mass'}[fam])
        for lam, s in pts:
            ax.annotate(f"λ{lam:g}", (s['ang3'], s['perr']), textcoords='offset points', xytext=(5, 4),
                        fontsize=7, color='#3d3d3a')
    if 'sw' in R['lam']:
        s = summary(R['lam']['sw'], 'final')
        ax.plot(s['ang3'], s['perr'], 's', color=LOSS_COLOR['sw'], ms=9, mec=SURFACE, mew=1.5, label='SW')
        _start_marker(ax, summary(R['lam']['sw'], 'init'))
    ax.legend(fontsize=8)
    _style(ax, '(a) λ trade-off: final points, vertex start, default renoise')

    ax = axes[1]
    by_loss = {}
    for t, r in R['ren'].items():
        loss, ren = t.split('-')[0], t.split('-')[1]
        by_loss.setdefault(loss, []).append((ren, summary(r, 'final')))
    for loss, pts in sorted(by_loss.items()):
        pts.sort(key=lambda p: RENOISE.index(p[0]) if p[0] in RENOISE else 99)
        c = loss_color(loss)
        ax.plot([p[1]['ang3'] for p in pts], [p[1]['perr'] for p in pts], color=c, lw=1, alpha=0.6)
        for ren, s in pts:
            ax.plot(s['ang3'], s['perr'], MARKERS.get(ren, 'o'), color=c, ms=8, mec=SURFACE, mew=1.5)
        ax.plot([], [], '-', color=c, lw=2, label=loss)
    for ren in RENOISE:
        ax.plot([], [], MARKERS[ren], color=MUTED, ls='none', label=ren)
    any_run = next(iter(R['ren'].values()), None) or next(iter(R['lam'].values()), None)
    if any_run is not None:
        _start_marker(ax, summary(any_run, 'init'))
    ax.legend(fontsize=7, ncol=2)
    _style(ax, '(b) renoise variants (marker) per loss (color), vertex start')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def plot_weak(R, path):
    starts = [s for s in STARTS if any(t.split('-')[1] == s for t in R['weak'])]
    if not starts:
        return
    fig, axes = plt.subplots(1, len(starts), figsize=(3.6 * len(starts), 3.8), sharex=True, sharey=True,
                             squeeze=False)
    for ax, st in zip(axes[0], starts):
        tags = sorted(t for t in R['weak'] if t.split('-')[1] == st)
        s0 = summary(R['weak'][tags[0]], 'init')   # same start for every loss (paired draws)
        ax.plot(s0['ang3'], s0['perr'], 'o', ms=10, mfc='none', mec=INK, mew=1.5, zorder=4)
        for t in tags:
            loss = t.split('-')[0]
            f = summary(R['weak'][t], 'final')
            c = loss_color(loss)
            ax.annotate('', xy=(f['ang3'], f['perr']), xytext=(s0['ang3'], s0['perr']),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.5))
            ax.plot(f['ang3'], f['perr'], 'o', color=c, ms=8, mec=SURFACE, mew=1.5, zorder=5, label=loss)
        ax.set_title(f"start: {st}", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlabel('median 3D angle (°)')
    axes[0, 0].set_ylabel('median ||p| error| / |p|')
    axes[0, 0].plot([], [], 'o', mfc='none', mec=INK, label='start')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('Weakened starts: start (open) → final (filled) per loss, default renoise', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def plot_gain(R, path):
    starts = [s for s in STARTS if any(t.split('-')[1] == s for t in R['weak'])]
    losses = sorted({t.split('-')[0] for t in R['weak']}, key=lambda l: (l != 'sw', l))
    if not starts:
        return
    fig, ax = plt.subplots(figsize=(1.5 * len(starts) + 3, 4))
    w = 0.6 / max(len(losses), 1)
    for k, loss in enumerate(losses):
        xs, ys, es = [], [], []
        for i, st in enumerate(starts):
            t = f"{loss}-{st}"
            if t in R['weak']:
                g, ge, _ = gain(R['weak'][t])
                xs.append(i + (k - (len(losses) - 1) / 2) * w)
                ys.append(g)
                es.append(ge)
        ax.errorbar(xs, ys, yerr=es, fmt='o', color=loss_color(loss), ms=8, mec=SURFACE, mew=1.5,
                    elinewidth=1.5, capsize=0, label=loss)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(starts)))
    ax.set_xticklabels(starts)
    ax.set_ylabel('|Δp|(final) − |Δp|(start), MeV/c (mean ± SEM)')
    ax.set_title('Below 0 = the fit improved on its own starting point', fontsize=9)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=RESULTS)
    ap.add_argument('--out', default=os.path.join(STUDIES_DIR, 'study_plots', 'electron_power'))
    args = ap.parse_args()
    R, n = load_roots(args.results)
    os.makedirs(args.out, exist_ok=True)
    text = tables(R, n)
    txt = os.path.join(args.out, 'electron_power.txt')
    with open(txt, 'w') as f:
        f.write(text + '\n')
    print(text)
    print(f"saved {txt}")
    plot_tradeoff(R, os.path.join(args.out, 'plot_electron_tradeoff.png'))
    plot_weak(R, os.path.join(args.out, 'plot_electron_weak_init.png'))
    plot_gain(R, os.path.join(args.out, 'plot_electron_gain.png'))


if __name__ == '__main__':
    main()
