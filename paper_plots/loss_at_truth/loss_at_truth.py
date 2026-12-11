#!/usr/bin/env python3
"""
loss_at_truth.py: for electrons and photons, the vertex initial guess is close to the true momentum,
yet its image loss is higher than the fit's, which ends further from the truth. Figure: momentum error
(x) against image loss (y) at three momenta per event (truth, initial guess, final fit), each scored
with B fresh LDM samples.

Runs: the matching suw1 λ10 + const05 runs of both particles (128 val events each, seed 0,
min_distance=0, 40 steps). Same fit settings, so the rows compare.

Scoring (GPU). For every event and each of truth / init (mom_path[0]) / final = the fit's best step
(mom_path[argmin dist_path], the lowest fit loss along the path; dist_path scores the chain's own image): B fresh
pure-noise DDIM samples (the fit's ddim_steps_gradient chain, no renoise, as hypothesis_rescore.py),
scored per sample against the event's target image with SW1 (normalized: shape only) and suw1 λ10
(the fits' loss: shape + energy). The RNG is reset to seed + event before each momentum, so the three
momenta of one event see the same noise (paired). Writes loss_at_truth_<particle>.npz.

Plot (CPU, reads only the .npz files). One figure per score, rows = particles:
  - example columns: events with a good start (init |Δp|/|p| < 0.25, deposited fraction ≥ 0.1),
    picked at the 1/8, 3/8, 5/8, 7/8 quantiles of true |p|, not on the outcome. Each shows the B
    per-sample losses at each momentum (small marks) and their mean (large mark), at x = |Δp|
    (pz folded; the truth sits at 0).
  - last column: every event (deposited fraction ≥ 0.1), mean loss / mean loss at truth, init → final.
Report loss_at_truth.txt: fractions of events with L(final) < L(init), L(final) < L(truth),
L(init) < L(truth), and the example events.

    python paper_plots/loss_at_truth/loss_at_truth.py score [--B 32] [--n_events N]   # GPU, ~15 min
    python paper_plots/loss_at_truth/loss_at_truth.py plot  [--events electron:3,17 photon:5]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'studies', 'study_scripts'))

RUNS = {
    'electron': 'studies/results/electron_val128_renoise_unbal/suw1_l10-const05',
    'photon': 'studies/results/photon_val128_renoise/suw1_l10-const05',
}
WHENS = ('truth', 'init', 'final')
SCORE_NAMES = ('sw', 'suw1_l10', 'es_sw', 'es_suw1_l10')
SCORE_LABEL = {'sw': 'SW$_1$ (normalized: shape only)', 'suw1_l10': r'sliced unbalanced W$_1$, $\lambda=10$ (fit loss)',
               'es_sw': r'energy score with SW$_1$: $D(x,y) - \frac{1}{2}\overline{D(x,x^\prime)}$ (proper)',
               'es_suw1_l10': r'energy score with sliced unbalanced W$_1$, $\lambda=10$'}
PARTICLE_LABEL = {'electron': r'$e^-$', 'photon': r'$\gamma$'}
DEP_CUT = 0.1          # Σ target pixels / |p_true| below this = near-empty (shower left the crop)
GOOD_INIT = 0.25       # example events: init |Δp|/|p| below this

# Reference categorical palette slots 1–3 (dataviz skill), plus a distinct marker per category.
STYLE = {
    'truth': dict(color='#257de0', marker='*', label='true momentum'),
    'init': dict(color='#f47230', marker='o', label='initial guess'),
    'final': dict(color='#00b894', marker='s', label='best fit (lowest fit loss)'),
}


def npz_path(particle):
    return os.path.join(HERE, f'loss_at_truth_{particle}.npz')


# ── Scoring (GPU) ─────────────────────────────────────────────────────────────

def score(args):
    import torch
    import functools
    from hypothesis_rescore import inference_cfg, sample_sum
    from protoninfer.losses import (energy_score_suw1_loss, energy_score_sw_loss, sliced_unbalanced_w1_loss,
                                    sliced_wasserstein_loss)
    SCORES = {'sw': sliced_wasserstein_loss,
              'suw1_l10': functools.partial(sliced_unbalanced_w1_loss, lam=10.0),
              'es_sw': energy_score_sw_loss,                                    # all B(B-1) pairs
              'es_suw1_l10': functools.partial(energy_score_suw1_loss, lam=10.0)}
    from studies.common.runner import build_generators

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        sys.exit('score needs a GPU node')
    for particle, rel in RUNS.items():
        root = os.path.join(REPO, rel)
        icfg = inference_cfg(root)
        assert icfg.particle == particle, (root, icfg.particle)
        gen = build_generators(icfg, device)
        ev_dirs = sorted(d for d in os.listdir(os.path.join(root, 'events')) if d.startswith('event_'))
        n = len(ev_dirs) if args.n_events is None else min(args.n_events, len(ev_dirs))
        moms = np.zeros((n, 3, 3))                                   # (event, when, xyz)
        losses = {s: np.zeros((n, 3, args.B)) for s in SCORE_NAMES}  # (event, when, sample)
        dep = np.zeros(n)
        for i in range(n):
            dd = os.path.join(root, 'events', ev_dirs[i], 'data_files')
            path = np.load(os.path.join(dd, 'mom_path.npy')).reshape(-1, 3)
            best = int(np.argmin(np.load(os.path.join(dd, 'dist_path.npy'))))
            truth = np.load(os.path.join(dd, 'truth_mom.npy')).reshape(3)
            tgt_np = np.load(os.path.join(dd, 'target_img.npy'))
            dep[i] = tgt_np.sum() / np.linalg.norm(truth)
            target = torch.tensor(tgt_np, device=device)
            moms[i] = [truth, path[0], path[best]]
            for k in range(3):
                torch.manual_seed(args.seed + i)
                imgs = sample_sum([gen], [moms[i, k]], args.B, device)
                for s in SCORE_NAMES:
                    losses[s][i, k] = SCORES[s](imgs, target).detach().cpu().numpy()
            if (i + 1) % 16 == 0 or i == n - 1:
                m = losses['suw1_l10'][i].mean(1)
                print(f"{particle} {i + 1}/{n}  suw1 mean truth/init/final {m[0]:.3f} {m[1]:.3f} {m[2]:.3f}",
                      flush=True)
        np.savez(npz_path(particle), moms=moms, dep=dep, whens=np.array(WHENS), B=args.B, seed=args.seed,
                 root=rel, **{f'loss_{s}': v for s, v in losses.items()})
        print(f"saved {npz_path(particle)}")
        del gen
        torch.cuda.empty_cache()


# ── Plot (CPU) ────────────────────────────────────────────────────────────────

def fold(v):
    v = np.array(v, dtype=float)
    v[..., 2] = np.abs(v[..., 2])
    return v


def load(particle):
    d = np.load(npz_path(particle), allow_pickle=True)
    moms = fold(d['moms'])
    pt = np.linalg.norm(moms[:, 0], axis=1)
    dp = np.linalg.norm(moms - moms[:, :1], axis=2)                  # (event, when): 0 for truth
    return dict(moms=moms, dep=d['dep'], ptrue=pt, dp=dp, frac=dp / pt[:, None], B=int(d['B']),
                root=str(d['root']), loss={s: d[f'loss_{s}'] for s in SCORE_NAMES if f'loss_{s}' in d.files})


def pick_examples(r, n=4):
    cand = np.nonzero((r['dep'] >= DEP_CUT) & (r['frac'][:, 1] < GOOD_INIT))[0]
    cand = cand[np.argsort(r['ptrue'][cand])]
    if len(cand) <= n:
        return list(cand)
    return [int(cand[int(q * len(cand))]) for q in (np.arange(n) + 0.5) / n]


def plot_example(ax, r, i, s, rng):
    L = r['loss'][s][i]                                                # (3, B)
    span = max(r['dp'][i].max(), 1.0)
    for k, w in enumerate(WHENS):
        st = STYLE[w]
        x = r['dp'][i, k]
        jit = rng.uniform(-0.025, 0.025, L.shape[1]) * span
        ax.scatter(x + jit, L[k], s=9, marker=st['marker'], color=st['color'], alpha=0.3, linewidths=0, zorder=2)
        ax.scatter([x], [L[k].mean()], s=220 if w == 'truth' else 75, marker=st['marker'], color=st['color'],
                   edgecolors='white', linewidths=1.5, zorder=4)
    ax.set_xlim(-0.08 * span, 1.12 * span)
    ang = [np.degrees(np.arccos(np.clip(np.dot(r['moms'][i, k], r['moms'][i, 0])
                                        / (np.linalg.norm(r['moms'][i, k]) * r['ptrue'][i]), -1, 1)))
           for k in (1, 2)]
    ax.set_title(f"event {i}: $|p|$ = {r['ptrue'][i]:.0f} MeV/c\n"
                 f"init {r['frac'][i, 1]:.0%}, {ang[0]:.0f}°   fit {r['frac'][i, 2]:.0%}, {ang[1]:.0f}°",
                 fontsize=8.5)


def plot_aggregate(ax, r, s):
    keep = r['dep'] >= DEP_CUT
    m = r['loss'][s].mean(2)[keep]                                     # (n, 3) mean-of-B
    ratio = m / m[:, :1]
    fr = r['frac'][keep]
    for j in range(len(m)):
        ax.plot(fr[j, 1:], ratio[j, 1:], color='0.8', lw=0.5, zorder=1)
    for k, w in ((1, 'init'), (2, 'final')):
        st = STYLE[w]
        ax.scatter(fr[:, k], ratio[:, k], s=16, marker=st['marker'], color=st['color'], alpha=0.75,
                   edgecolors='white', linewidths=0.5, zorder=3)
    ax.scatter([0], [1], s=220, marker='*', color=STYLE['truth']['color'], edgecolors='white', linewidths=1.5,
               zorder=4)
    ax.axhline(1, color='0.4', lw=0.8, ls='--', zorder=0)
    ax.set_yscale('log')
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(left=-0.03)
    n = len(m)
    ax.set_title(f"all {n} events (deposited ≥ {DEP_CUT:.0%})\n"
                 f"fit < init {np.mean(m[:, 2] < m[:, 1]):.0%},  fit < truth {np.mean(m[:, 2] < m[:, 0]):.0%}",
                 fontsize=8.5)
    ax.set_xlabel(r'$|\Delta p| / |p|$')
    ax.set_ylabel('mean loss / mean loss at truth')


def stats(r, s):
    keep = r['dep'] >= DEP_CUT
    m = r['loss'][s].mean(2)[keep]
    lr = np.log(m / m[:, :1])
    out = [f"  {s}: N = {keep.sum()} (deposited ≥ {DEP_CUT}); mean-of-B loss, paired fractions"]
    for a, b, name in ((2, 1, 'fit < init'), (2, 0, 'fit < truth'), (1, 0, 'init < truth')):
        win = m[:, a] < m[:, b]
        out.append(f"    {name:14s} {win.mean():.2f} ({win.sum()}/{len(win)})")
    d = lr[:, 2] - lr[:, 1]
    out.append(f"    L(fit)/L(init): median {np.exp(np.median(d)):.3f}, "
               f"mean log ratio {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}")
    if s.startswith('es_') and s[3:] in r['loss']:
        # spread among samples, P = mean D(x, x'), from l_b = D(x_b, y) - P_b / 2
        P = (2 * (r['loss'][s[3:]] - r['loss'][s]).mean(2))[keep]
        lp = np.log(P / P[:, :1])
        out.append(f"    spread among samples P = mean D(x,x'), median at truth/init/fit {np.median(P[:, 0]):.3f} / "
                   f"{np.median(P[:, 1]):.3f} / {np.median(P[:, 2]):.3f}; log P(fit)/P(truth) {lp[:, 2].mean():+.3f} ± "
                   f"{lp[:, 2].std(ddof=1) / np.sqrt(len(lp)):.3f} (fit less spread in {np.mean(lp[:, 2] < 0):.0%})")
    for k, w in ((1, 'init'), (2, 'fit')):
        out.append(f"    L({w})/L(truth): median {np.exp(np.median(lr[:, k])):.3f}, "
                   f"mean log ratio {lr[:, k].mean():+.3f} ± {lr[:, k].std(ddof=1) / np.sqrt(len(lr)):.3f}")
    return out


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = {p: load(p) for p in RUNS if os.path.exists(npz_path(p))}
    if not runs:
        sys.exit('no loss_at_truth_<particle>.npz: run the score stage on a GPU node first')
    chosen = {}
    for spec in args.events or []:
        p, ids = spec.split(':')
        chosen[p] = [int(x) for x in ids.split(',')]
    ex = {p: chosen.get(p, pick_examples(r)) for p, r in runs.items()}
    ncol = max(len(v) for v in ex.values()) + 1

    lines = ["loss_at_truth: image loss at the true momentum, the initial guess and the best fit step",
             "(B fresh LDM samples per momentum, same noise for the three; pz folded).", ""]
    for p, r in runs.items():
        lines.append(f"{p}: {r['root']}, {len(r['dep'])} events, B = {r['B']}, "
                     f"near-empty (deposited < {DEP_CUT}) {np.sum(r['dep'] < DEP_CUT)}")
        lines.append(f"  median |Δp|/|p|: init {np.median(r['frac'][:, 1]):.3f}, fit {np.median(r['frac'][:, 2]):.3f}")
        for s in r['loss']:
            lines += stats(r, s)
        lines.append(f"  example events (init |Δp|/|p| < {GOOD_INIT}, deposited ≥ {DEP_CUT}, spread in |p|): {ex[p]}")
        for i in ex[p]:
            ms = {s: r['loss'][s][i].mean(1) for s in r['loss']}
            lines.append(f"    event {i:3d}: |p| {r['ptrue'][i]:5.1f}, |Δp|/|p| init {r['frac'][i, 1]:.2f} fit "
                         f"{r['frac'][i, 2]:.2f}; " + "; ".join(
                             f"{s} truth/init/fit {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}" for s, v in ms.items()))
        lines.append("")

    for s in [s for s in SCORE_NAMES if all(s in r['loss'] for r in runs.values())]:
        rng = np.random.default_rng(0)
        fig, axes = plt.subplots(len(runs), ncol, figsize=(3.0 * ncol, 3.0 * len(runs) + 0.5), squeeze=False)
        for row, (p, r) in enumerate(runs.items()):
            for c in range(ncol - 1):
                ax = axes[row, c]
                if c < len(ex[p]):
                    plot_example(ax, r, ex[p][c], s, rng)
                    if c == 0:
                        ax.set_ylabel(f"{PARTICLE_LABEL[p]}    loss per sample")
                    if row == len(runs) - 1:
                        ax.set_xlabel(r'$|p - p_{\rm true}|$ (MeV/c)')
                else:
                    ax.axis('off')
            plot_aggregate(axes[row, -1], r, s)
        for ax in axes.flat:
            ax.grid(alpha=0.25, lw=0.5)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        handles = [Line2D([], [], ls='', marker=STYLE[w]['marker'], color=STYLE[w]['color'], markersize=9,
                          label=STYLE[w]['label']) for w in WHENS]
        fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 1.005))
        fig.suptitle(f"Image loss: {SCORE_LABEL[s]}. Small marks: {runs[next(iter(runs))]['B']} LDM samples; "
                     "large: their mean", fontsize=9, y=0.95)
        fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=1.5)
        out = os.path.join(HERE, f'plot_loss_at_truth_{s}.png')
        fig.savefig(out, dpi=200)
        plt.close(fig)
        lines.append(f"figure: {out}")
    txt = os.path.join(HERE, 'loss_at_truth.txt')
    with open(txt, 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['score', 'plot'])
    ap.add_argument('--B', type=int, default=32, help='samples per momentum (the fits used 32)')
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--n_events', type=int, default=None)
    ap.add_argument('--events', nargs='*', help='override examples, e.g. electron:3,17,40 photon:5,9')
    args = ap.parse_args()
    score(args) if args.stage == 'score' else plot(args)


if __name__ == '__main__':
    main()
