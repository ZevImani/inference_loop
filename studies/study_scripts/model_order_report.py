#!/usr/bin/env python3
"""
Proton model-order report (ROADMAP P9, decision D6): from fresh-sample scores of 1-, 2- (and later 3-)
track fits to events with 1, 2 and 3 true protons, can the loss drop from n to n+1 tracks tell how many
protons an image holds?

Input: <root>/p<k>-h<n>/rescore.npz from hypothesis_rescore.py, where k = true protons
(datasets/multi_proton/p<k>_val.npz) and n = fitted tracks (submit_proton_model_order.sh). Every
hypothesis of one event set must cover the same events (checked through the stored angles).

Statistic, per event set, score s (sw, suw1_l3, suw1_l10) and stat (best- or mean-of-B fresh samples at
the fit's best step): L_n = fit_<s>_<stat> for each hypothesis n, and the drop r_n = log(L_n / L_{n+1}).
Rule (elbow): choose the smallest n whose drop r_n is below a threshold t_n (adding a track doesn't
help enough); the largest hypothesis fitted is chosen if every drop is above its threshold. Thresholds
are calibrated on even-indexed events (grid search for the best balanced accuracy over the true orders
the hypotheses can name), and the confusion matrix is reported on odd-indexed events (held out).
With hypotheses up to N, true orders above N count as correct when N is chosen ("≥ N").
Also reported: the fit's loss over the truth's (truth_<s>_<stat>, when the hypothesis is the event's),
the per-hypothesis floor of D6.

Login node (reads rescore.npz files, seconds):
  python studies/study_scripts/model_order_report.py studies/results/model_order
  -> studies/study_plots/model_order/{model_order.txt, plot_model_order.png}
"""
import argparse
import glob
import itertools
import os
import re
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO_ROOT, 'studies', 'study_plots', 'model_order')
SCORES = ('suw1_l3', 'sw', 'suw1_l10')
STATS = ('best', 'mean')
ANGLE_BINS = [(0, 5), (5, 10), (10, 30), (30, 90)]


def load(root):
    sets = {}
    for f in sorted(glob.glob(os.path.join(root, 'p*-h*', 'rescore.npz'))):
        m = re.search(r'p(\d+)-h(\d+)', os.path.basename(os.path.dirname(f)))
        k, n = int(m.group(1)), int(m.group(2))
        sets.setdefault(k, {})[n] = dict(np.load(f, allow_pickle=True))
    for k, hyps in sets.items():
        ref = next(iter(hyps.values()))
        for n, z in hyps.items():
            same = (len(z['angles']) == len(ref['angles'])
                    and np.allclose(z['angles'], ref['angles'], equal_nan=True))
            if not same:
                raise RuntimeError(f"p{k}: hypothesis h{n} covers different events from the others")
    return sets


def choose(L, thr):
    """L (N_ev, H) losses for hypotheses 1..H, thr (H-1,) -> chosen order per event."""
    drops = np.log(L[:, :-1] / L[:, 1:])
    out = np.full(len(L), L.shape[1])
    for n in range(L.shape[1] - 1, 0, -1):          # smallest n whose drop is below its threshold
        out = np.where(drops[:, n - 1] < thr[n - 1], n, out)
    return out


def balanced_acc(true, chosen, H):
    accs = []
    for k in np.unique(true):
        sel = true == k
        ok = chosen[sel] == min(k, H) if k < H else chosen[sel] >= H
        accs.append(ok.mean())
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root')
    ap.add_argument('--out_dir', default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sets = load(args.root)
    H = min(max(h) for h in sets.values())          # hypotheses 1..H fitted on every set
    hyps_needed = range(1, H + 1)
    for k, hyps in sets.items():
        missing = [n for n in hyps_needed if n not in hyps]
        if missing:
            raise SystemExit(f"p{k}: missing hypotheses {missing} (rescore.npz not found)")
    lines = [f"model_order_report.py  {time.strftime('%Y-%m-%d %H:%M')}  root {args.root}",
             "sets: " + ", ".join(f"p{k} ({len(next(iter(h.values()))['angles'])} events, hypotheses "
                                  f"{sorted(h)})" for k, h in sorted(sets.items())),
             f"Using hypotheses 1..{H} (fitted on every set). Calibrate on even events, test on odd.", ""]

    # Fit-vs-truth floor where the hypothesis matches the event.
    lines.append("Fit loss / truth loss (median), hypothesis = true order (fresh samples):")
    for k, hyps in sorted(sets.items()):
        if k in hyps:
            z = hyps[k]
            cells = [f"{s}_{st} {np.nanmedian(z[f'fit_{s}_{st}'] / z[f'truth_{s}_{st}']):.3f}"
                     for s in SCORES for st in STATS if f'truth_{s}_{st}' in z]
            lines.append(f"  p{k}-h{k}: " + "  ".join(cells))
    lines.append("")

    best = None
    for s, st in itertools.product(SCORES, STATS):
        key = f'fit_{s}_{st}'
        true, L, ang, idx = [], [], [], []
        for k, hyps in sorted(sets.items()):
            Lk = np.column_stack([hyps[n][key] for n in hyps_needed])
            true.append(np.full(len(Lk), k)); L.append(Lk)
            ang.append(hyps[1]['angles']); idx.append(np.arange(len(Lk)))
        true, L, ang, idx = map(np.concatenate, (true, L, ang, idx))
        L = np.maximum(L, 1e-9)
        cal, test = idx % 2 == 0, idx % 2 == 1
        drops = np.log(L[:, :-1] / L[:, 1:])
        grids = [np.quantile(drops[cal, j], np.linspace(0.01, 0.99, 99)) for j in range(H - 1)]
        best_thr, best_acc = None, -1
        for thr in itertools.product(*grids) if H > 1 else [()]:
            thr = np.array(thr)
            acc = balanced_acc(true[cal], choose(L[cal], thr), H)
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        chosen = choose(L, best_thr)
        acc_test = balanced_acc(true[test], chosen[test], H)
        lines.append(f"== score {s}, {st}-of-B: thresholds log(L_n/L_n+1) {np.round(best_thr, 3).tolist()}; "
                     f"balanced accuracy calibration {best_acc:.3f}, test {acc_test:.3f} ==")
        lines.append("  test confusion (rows true order, columns chosen " +
                     " ".join(f"{n}" for n in hyps_needed) + ")")
        for k in sorted(set(true)):
            sel = test & (true == k)
            row = [int((chosen[sel] == n).sum()) for n in hyps_needed]
            lines.append(f"    true {k}: {row}   n={sel.sum()}")
        for k in sorted(set(true) - {1}):
            for lo, hi in ANGLE_BINS:
                sel = test & (true == k) & (ang >= lo) & (ang < hi)
                if sel.any():
                    ok = chosen[sel] == k if k <= H else chosen[sel] >= H
                    lines.append(f"    true {k}, angle {lo}-{hi}°: correct {ok.mean():.2f} (n={sel.sum()})")
        lines.append("")
        if best is None or acc_test > best[0]:
            best = (acc_test, s, st, drops, true, best_thr)

    # Figure: drop distributions per true order, for the best-scoring statistic.
    _, s, st, drops, true, thr = best
    fig, axes = plt.subplots(1, max(H - 1, 1), figsize=(6 * max(H - 1, 1), 4.2), squeeze=False)
    for j, ax in enumerate(axes[0][:H - 1]):
        for k in sorted(set(true)):
            ax.hist(drops[true == k, j], bins=40, histtype='step', lw=1.8, label=f"{k} true proton(s)")
        ax.axvline(thr[j], color='k', ls='--', label='threshold (calibration half)')
        ax.set_xlabel(f"log(L{j + 1} / L{j + 2})   [{s}, {st}-of-B]")
        ax.set_ylabel('events')
        ax.legend(fontsize=8)
    fig.suptitle('Loss drop from n to n+1 fitted tracks')
    fig.tight_layout()
    png = os.path.join(args.out_dir, 'plot_model_order.png')
    fig.savefig(png, dpi=130)
    txt = os.path.join(args.out_dir, 'model_order.txt')
    with open(txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"Wrote {txt}, {png}")


if __name__ == '__main__':
    main()
