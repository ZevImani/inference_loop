"""
Single-view proton fits with renoising (step 1.0 -> 0.4, tag s10_e04) vs without (tag none), paired on the
held-out events (submit_heldout_renoise.sh + submit_dual_vs_single.sh; ROADMAP P5, paper tab:renoise).

Each root holds single-<loss>-<s10_e04|none>-seed<N>, loss suw1_l3 | sw, seeds 0 and 1, all on the same events.

Question: how much does renoising improve the fit over starting every DDIM chain from pure noise, on ordinary
(val) and on kinked protons?

Metrics at the final step (min_distance=0, so every fit runs all its steps), pz folded (one view can't tell
the sign of pz): |Δp| (MeV/c), 3D angle (°), | |pz_fit| - |pz_true| | (MeV/c), xy angle (°), in-plane
|Δp_xy|, | |p| error |, |p| bias.
The loss is not compared: a renoised run's loss scores its own chain's image, so it favors renoising.

Paired Δ = renoised - none per event (negative = renoising better), mean ± SEM, per seed and on the seed
average (each event's metric averaged over the seeds first). P = fraction of 4000 paired bootstrap resamples
with mean Δ < 0; "better in" = fraction of events with Δ < 0. The median Δ and the 10%-trimmed mean show whether a few
events carry the mean. The SEM covers the event sample; the two seeds share the same events.

Pairing checks: same truth momenta, the same start and the same first update in both arms (iteration 1 always
starts from pure noise, so with equal seeds it must not depend on renoising), and no other config difference.

CPU only, seconds (reads summary.npz and the momentum paths in events.tar.gz):
    python studies/study_scripts/heldout_renoise_report.py
Writes heldout_renoise.txt and plot_heldout_renoise_report.png to studies/study_plots/heldout_renoise/.
"""
import argparse
import io
import os
import re
import sys
import tarfile

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_vs_single_report import _angle, _flat, _fold, _style, metrics, paired, INK, INK2  # noqa: E402

STUDIES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(STUDIES_DIR)
ROOTS = [('val', 'heldout_val256'), ('kinked', 'heldout_kinked256')]
LOSSES, ARMS, SEEDS = ['suw1_l3', 'sw'], ['none', 's10_e04'], [0, 1]
ARM_NAME = {'none': 'no renoising', 's10_e04': 'renoising'}
ARM_COLOR = {'none': '#2a78d6', 's10_e04': '#eb6834'}
# differ by design, or added to the config after the renoised runs and unused by single-track fits
EXPECTED_DIFF = {'renoise.frac', 'renoise.per_track_latent', 'loss.name', 'loss.kwargs.lam'}
METS = [('dp', '|Δp| MeV/c'), ('ang3', '3D °'), ('dpz', '|pz| err MeV/c'), ('dpxy', '|Δp_xy| MeV/c'),
        ('angxy', 'xy °'), ('dpmag', '|p| err MeV/c')]
KINK_INFO = os.path.join(REPO, 'datasets/kinked_tracks/kinked_tracks/kinked512_info.npy')
KINK_OFFSET = 256


def load_paths(run_dir):
    """(n_events, n_steps + 1, 3) momentum paths, in event order."""
    out = {}
    with tarfile.open(os.path.join(run_dir, 'events.tar.gz')) as tf:
        for m in tf:
            if m.name.endswith('data_files/mom_path.npy'):
                k = int(re.search(r'event_(\d+)', m.name).group(1))
                out[k] = np.load(io.BytesIO(tf.extractfile(m).read())).reshape(-1, 3)
    return np.array([out[k] for k in sorted(out)], dtype=float)


def load_run(run_dir):
    z = np.load(os.path.join(run_dir, 'summary', 'summary.npz'))
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = _flat(yaml.safe_load(f).get('inference'))
    t, p = z['truth_momentum'].astype(float), z['final_momentum'].astype(float)
    m = metrics(p, t)
    m['angxy'] = _angle(p[:, :2], t[:, :2])
    m['dpxy'] = np.linalg.norm(p[:, :2] - t[:, :2], axis=1)
    m['dpmag'] = np.abs(np.linalg.norm(p, axis=1) - np.linalg.norm(t, axis=1))
    m['pz_shift'] = np.abs(p[:, 2]) - np.abs(t[:, 2])
    paths = load_paths(run_dir)
    assert np.allclose(paths[:, -1], p, atol=0.01), f"{run_dir}: path end is not the final momentum"
    err = np.stack([np.linalg.norm(_fold(paths[:, k]) - _fold(t), axis=1) for k in range(paths.shape[1])], axis=1)
    return dict(truth=t, fit=p, paths=paths, err=err, m=m, cfg=cfg, steps=z['n_steps'],
                s_ev=float(open(os.path.join(run_dir, 'wall_time.txt')).read().split()[0]) / len(t))


def check_pairing(R, name):
    L, ref = [], R[(LOSSES[0], ARMS[0], SEEDS[0])]
    for k, r in R.items():
        assert np.allclose(r['truth'], ref['truth'], atol=1e-3), f"{name} {k}: different truth momenta"
    for loss in LOSSES:
        for s in SEEDS:
            a, b = R[(loss, 's10_e04', s)], R[(loss, 'none', s)]
            extra = {k for k in set(a['cfg']) | set(b['cfg']) if a['cfg'].get(k) != b['cfg'].get(k)} - EXPECTED_DIFF
            # path[0] = path[1] = start; path[2] = after the first update
            d0 = np.abs(a['paths'][:, 0] - b['paths'][:, 0]).max()
            d1 = np.linalg.norm(a['paths'][:, 2] - b['paths'][:, 2], axis=1)
            L.append(f"  {loss:8s} seed {s}: max start difference {d0:.2g} MeV/c; first update identical "
                     f"(< 0.01 MeV/c) in {np.mean(d1 < 0.01):.1%} of events, max difference {d1.max():.2g}; "
                     f"other config differences: {', '.join(sorted(extra)) or 'none'}")
    return L


def avg(R, loss, arm, met, seeds=SEEDS):
    return np.mean([R[(loss, arm, s)]['m'][met] for s in seeds], axis=0)


def trimmed(d, f=0.1):
    d, k = np.sort(d), int(f * len(d))
    return d[k:len(d) - k].mean()


def ms(x):
    return f"{x.mean():+7.2f} ±{x.std(ddof=1) / np.sqrt(len(x)):5.2f}"


def report(name, root, R):
    n = len(R[(LOSSES[0], ARMS[0], 0)]['truth'])
    L = [f"══ {name}: {root} ({n} events) ══", "Pairing checks:"] + check_pairing(R, name) + [""]

    L += ["Per run (pz folded; |p| bias = median; mean ± SEM):",
          f"{'run':26s} {'mean|Δp|':>14s} {'med|Δp|':>8s} {'mean3D':>13s} {'med3D':>6s} {'med xy':>7s} "
          f"{'med|pz|e':>8s} {'|p|bias':>8s} {'steps':>5s} {'s/ev':>5s}"]
    for loss in LOSSES:
        for arm in ARMS:
            for s in SEEDS:
                r = R[(loss, arm, s)]
                m = r['m']
                L.append(f"{f'{loss}-{arm}-seed{s}':26s} {m['dp'].mean():6.1f} ±{m['dp'].std(ddof=1)/n**.5:5.1f}  "
                         f"{np.median(m['dp']):8.1f} {m['ang3'].mean():6.2f} ±{m['ang3'].std(ddof=1)/n**.5:4.2f}° "
                         f"{np.median(m['ang3']):5.2f}° {np.median(m['angxy']):6.2f}° {np.median(m['dpz']):8.1f} "
                         f"{100*np.median(m['pbias']):+7.1f}% {r['steps'].mean():5.1f} {r['s_ev']:5.1f}")
    L.append("")

    L += ["Table (seed average: mean |Δp| ± SEM over events; median 3D of the per-event seed average, and mean of "
          "the two per-seed medians):"]
    for loss in LOSSES:
        for arm in ARMS:
            d, a = avg(R, loss, arm, 'dp'), avg(R, loss, arm, 'ang3')
            pm = np.mean([np.median(R[(loss, arm, s)]['m']['ang3']) for s in SEEDS])
            L.append(f"  {loss:8s} {ARM_NAME[arm]:13s} |Δp| {d.mean():6.1f} ±{d.std(ddof=1)/n**.5:4.1f}   "
                     f"3D {np.median(a):5.2f}° / {pm:5.2f}°   {np.mean([R[(loss, arm, s)]['s_ev'] for s in SEEDS]):.0f} s/event")
    L.append("")

    L += ["Paired Δ = renoising − none (negative = renoising better):",
          f"{'loss':8s} {'metric':>15s} " + " ".join(f"{f'seed {s}':>15s}" for s in SEEDS) +
          f" {'seed avg':>15s} {'P':>6s} {'better in':>9s} {'med Δ':>7s} {'trim Δ':>7s}"]
    for loss in LOSSES:
        for met, lab in METS:
            ds = [R[(loss, 's10_e04', s)]['m'][met] - R[(loss, 'none', s)]['m'][met] for s in SEEDS]
            a, b = avg(R, loss, 's10_e04', met), avg(R, loss, 'none', met)
            _, _, pw = paired(a, b)
            d = a - b
            L.append(f"{loss:8s} {lab:>15s} " + " ".join(f"{ms(x):>15s}" for x in ds) +
                     f" {ms(d):>15s} {pw:6.3f} {np.mean(d < 0):9.0%} {np.median(d):+7.2f} {trimmed(d):+7.2f}")
    L.append("")

    L += ["Components (seed average, mean over events, MeV/c): |Δp_xy|, | |pz| error |, signed |pz| error, | |p| error |"]
    for loss in LOSSES:
        for arm in ARMS:
            L.append(f"  {loss:8s} {ARM_NAME[arm]:13s} " + "  ".join(
                f"{lab} {ms(avg(R, loss, arm, met)).strip()}" for met, lab in
                [('dpxy', 'xy'), ('dpz', '|pz|'), ('pz_shift', 'signed |pz|'), ('dpmag', '|p|')]))
    L.append("")

    L += ["Where the gain is: events by the no-renoising fit's |Δp| averaged over seeds (worst 10% vs the rest; the "
          "split uses the 'none' arm, so regression to the mean favors renoising in the worst 10%)",
          "and by the same split on the mean of the two arms (symmetric), paired Δ|Δp|:"]
    for loss in LOSSES:
        a, b = avg(R, loss, 's10_e04', 'dp'), avg(R, loss, 'none', 'dp')
        for lab, key in (("by none", b), ("by mean", (a + b) / 2)):
            w = key >= np.quantile(key, 0.9)
            L.append(f"  {loss:8s} {lab}: worst 10% {ms((a - b)[w])}   rest {ms((a - b)[~w])}   "
                     f"share of the summed gain from the worst 10%: {(a - b)[w].sum() / (a - b).sum():.0%}")
    L.append("")

    dip = np.abs(R[(LOSSES[0], 'none', 0)]['truth'][:, 2]) / np.linalg.norm(R[(LOSSES[0], 'none', 0)]['truth'], axis=1)
    L += ["By out-of-plane fraction |pz|/|p| (exploratory), paired Δ|Δp| seed average:"]
    for loss in LOSSES:
        d = avg(R, loss, 's10_e04', 'dp') - avg(R, loss, 'none', 'dp')
        L.append(f"  {loss:8s} " + "   ".join(
            f"{lo:g}–{hi:g} (n={((dip >= lo) & (dip < hi)).sum()}) {ms(d[(dip >= lo) & (dip < hi)]).strip()}"
            for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, 1.01)) if ((dip >= lo) & (dip < hi)).sum() > 5))
    L.append("")

    L += ["Paired Δ = suw1_l3 − sw within each arm (negative = suw1 better):"]
    for arm in ARMS:
        for met, lab in METS[:2]:
            d = avg(R, 'suw1_l3', arm, met) - avg(R, 'sw', arm, met)
            L.append(f"  {ARM_NAME[arm]:13s} {lab:>12s} {ms(d)}")
    L.append("")

    L += ["Scatter between the two seeds (distance between the two fits, pz folded, MeV/c):"]
    for loss in LOSSES:
        sc = {arm: np.linalg.norm(_fold(R[(loss, arm, 0)]['fit']) - _fold(R[(loss, arm, 1)]['fit']), axis=1)
              for arm in ARMS}
        L.append(f"  {loss:8s} " + "   ".join(f"{ARM_NAME[a]} median {np.median(sc[a]):5.1f}, mean {sc[a].mean():5.1f}"
                                              for a in ARMS) + f"   paired Δ {ms(sc['s10_e04'] - sc['none'])}")
    L.append("")

    L += ["Mean |Δp| (seed average) after k updates, and the paired Δ there:"]
    last = R[(LOSSES[0], 'none', 0)]['err'].shape[1] - 1
    for loss in LOSSES:
        e = {arm: np.mean([R[(loss, arm, s)]['err'] for s in SEEDS], axis=0) for arm in ARMS}
        for k in (5, 10, 15, 20, 25, 30, 35, last):
            L.append(f"  {loss:8s} path index {k:2d}: none {e['none'][:, k].mean():6.1f}   "
                     f"renoising {e['s10_e04'][:, k].mean():6.1f}   Δ {ms(e['s10_e04'][:, k] - e['none'][:, k])}")
    L.append("")
    return L


def kink_split(R):
    info = np.load(KINK_INFO)['angle'][KINK_OFFSET:KINK_OFFSET + len(R[(LOSSES[0], 'none', 0)]['truth'])]
    q = np.quantile(info, [0, 1/3, 2/3, 1])
    L = ["Kinked events by kink angle (terciles; exploratory), paired Δ|Δp| = renoising − none, seed average:"]
    for loss in LOSSES:
        a, b = avg(R, loss, 's10_e04', 'dp'), avg(R, loss, 'none', 'dp')
        for j in range(3):
            k = (info >= q[j]) & ((info < q[j + 1]) if j < 2 else (info <= q[3]))
            L.append(f"  {loss:8s} {q[j]:5.1f}–{q[j+1]:5.1f}° (n={k.sum():3d}): none {b[k].mean():6.1f}   "
                     f"renoising {a[k].mean():6.1f}   Δ {ms((a - b)[k])}")
    return L + [""]


def plot(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    for i, (name, _, R) in enumerate(data):
        for j, loss in enumerate(LOSSES):          # error vs iteration
            ax = axes[i, j]
            for arm in ARMS:
                e = np.mean([R[(loss, arm, s)]['err'] for s in SEEDS], axis=0)[:, 1:]
                x, mu, se = np.arange(e.shape[1]), e.mean(0), e.std(0, ddof=1) / len(e) ** .5
                ax.fill_between(x, mu - se, mu + se, color=ARM_COLOR[arm], alpha=0.18, lw=0)
                ax.plot(x, mu, color=ARM_COLOR[arm], lw=2, label=f"{ARM_NAME[arm]} (final {mu[-1]:.1f})")
            ax.set_ylim(bottom=0)
            ax.set_xlabel('updates', color=INK)
            ax.set_ylabel('mean |Δp|, pz folded (MeV/c)', color=INK)
            ax.set_title(f"{name}, {loss}: mean ± SEM over events, seed avg", fontsize=10, color=INK)
            ax.legend(fontsize=8, frameon=False)
            _style(ax)
        ax = axes[i, 2]                            # distribution of the per-event paired difference
        for loss, ls in zip(LOSSES, ['-', '--']):
            d = np.sort(avg(R, loss, 's10_e04', 'dp') - avg(R, loss, 'none', 'dp'))
            ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=INK, ls=ls, lw=2,
                    label=f"{loss}: Δ {d.mean():+.1f} ± {d.std(ddof=1)/len(d)**.5:.1f}, better in {np.mean(d < 0):.0%}")
        ax.axvline(0, color=INK2, lw=1)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=':')
        ax.set_xlim(-120, 120)
        ax.set_xlabel('Δ|Δp| = renoising − none (MeV/c)', color=INK)
        ax.set_ylabel('fraction of events', color=INK)
        ax.set_title(f"{name}: paired difference per event (seed avg)", fontsize=10, color=INK)
        ax.legend(fontsize=8, frameon=False, loc='upper left')
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(STUDIES_DIR, 'results'))
    ap.add_argument('--out', default=os.path.join(STUDIES_DIR, 'study_plots', 'heldout_renoise'))
    args = ap.parse_args()

    data = []
    for name, root in ROOTS:
        R = {(l, a, s): load_run(os.path.join(args.results, root, f'single-{l}-{a}-seed{s}'))
             for l in LOSSES for a in ARMS for s in SEEDS}
        data.append((name, root, R))

    L = ["Renoising (step 1.0 -> 0.4) vs none, single-view proton fits, held-out events, 2 seeds. "
         "See the script docstring for definitions.", ""]
    for name, root, R in data:
        L += report(name, root, R)
    L += kink_split(data[1][2])

    L += ["Is the gain larger on kinked events? (Δ kinked) − (Δ val), unpaired, SEMs in quadrature, seed average:"]
    for loss in LOSSES:
        for met, lab in METS[:2]:
            d = [avg(R, loss, 's10_e04', met) - avg(R, loss, 'none', met) for _, _, R in data]
            se = np.hypot(*[x.std(ddof=1) / len(x) ** .5 for x in d])
            L.append(f"  {loss:8s} {lab:>12s} {d[1].mean() - d[0].mean():+6.2f} ±{se:5.2f}")

    os.makedirs(args.out, exist_ok=True)
    txt, png = os.path.join(args.out, 'heldout_renoise.txt'), os.path.join(args.out, 'plot_heldout_renoise_report.png')
    with open(txt, 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    plot(data, png)
    print(f"\nsaved {txt}\nsaved {png}")


if __name__ == '__main__':
    main()
