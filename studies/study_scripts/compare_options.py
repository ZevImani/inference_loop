"""
Compare the runs of an options study (submit_scripts/archive/submit_options.sh).

Two modes:

  --eval <run_dir>   (GPU, run by the submit script after each run_study.py)
      Re-scores every event's best_img.npy (final_img.npy in older runs) against target_img.npy with the
      Sinkhorn EMD and the sliced Wasserstein loss, so runs trained on different
      losses share one image metric.  Writes <run_dir>/summary/eval.npz.

  <results_root>     (CPU, light; fine on a login node once the jobs finish)
      Reads every run under <results_root>/ and writes
      <results_root>/comparison.txt and <results_root>/plot_options_comparison.png:
      momentum residuals, re-scored EMD, steps taken, and inference time per
      event and for the whole dataset.  Also overlays every run's histograms in
      plot_residual_hists.png, plot_emd_hist.png and plot_nsteps_hist.png, and plots per-run
      mean ± SEM in plot_momentum_distance.png, plot_momentum_fractional.png and
      plot_timing_info.png.

    python studies/options_study/compare_options.py --eval studies/results/val128_options/sw
    python studies/options_study/compare_options.py studies/results/val128_options
"""
import argparse
import glob
import os

import numpy as np
import yaml

# Run order in tables/plots; runs not listed here are appended alphabetically
RUN_ORDER = ['default', 'sw', 'renoise_const', 'renoise_step', 'renoise_const_scaled',
             'sw_renoise_step1_scaled',
             'sw_old', 'sw_new', 'emd_old', 'emd_new']          # threshold study


# ── eval (GPU) ────────────────────────────────────────────────────────────────

def eval_run(run_dir):
    import torch
    from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    event_dirs = sorted(glob.glob(os.path.join(run_dir, 'events', 'event_*')))
    emd, sw = [], []
    with torch.no_grad():
        for ev in event_dirs:
            data = os.path.join(ev, 'data_files')
            tgt = torch.as_tensor(np.load(os.path.join(data, 'target_img.npy')), dtype=torch.float32, device=device)
            best = os.path.join(data, 'best_img.npy')
            best = best if os.path.exists(best) else os.path.join(data, 'final_img.npy')   # pre-rename runs
            gen = torch.as_tensor(np.load(best), dtype=torch.float32, device=device)
            emd.append(float(emd_loss_with_gradients(gen, tgt)))
            sw.append(float(sliced_wasserstein_loss(gen, tgt)))
    out = os.path.join(run_dir, 'summary', 'eval.npz')
    np.savez(out, emd=np.array(emd), sw=np.array(sw))
    print(f"[eval] {len(emd)} events  median EMD={np.median(emd):.4f}  median SW={np.median(sw):.4f}  -> {out}")


# ── compare (CPU) ─────────────────────────────────────────────────────────────

def _fmt_hms(seconds):
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def fold_pz(v):
    """(N, 3) with pz -> |pz|: one xy projection cannot tell pz from −pz."""
    return np.column_stack([v[:, 0], v[:, 1], np.abs(v[:, 2])])


def pz_name(runs):
    """How pz is reported: |pz| for single-view runs, signed pz for dual (xy + xz) runs."""
    duals = {r['dual'] for r in runs}
    return 'pz' if duals == {True} else '|pz|' if duals == {False} else 'pz (|pz| if single-view)'


def _load_run(run_dir):
    z = np.load(os.path.join(run_dir, 'summary', 'summary.npz'))
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    inf = cfg['inference']
    n = len(z['elapsed'])
    final = z['final_momentum'].reshape(n, 3)
    truth = z['truth_momentum'].reshape(n, 3)
    dual = str(cfg.get('study')).startswith('dual')      # dual_proj, dual_kinked: pz sign measured
    if not dual:
        final, truth = fold_pz(final), fold_pz(truth)
    r = dict(
        name    = os.path.basename(run_dir),
        loss    = inf['loss']['name'],
        renoise = inf['renoise'],
        ddim_g  = inf['sampling']['ddim_steps_gradient'],
        max_steps = 0 if inf.get('init_only') else inf['n_iterations'] - 1,
        min_distance = inf.get('min_distance'),
        elapsed = z['elapsed'],
        n_steps = z['n_steps'],
        dual    = dual,
        resid   = final - truth,       # pz component is |pz_reco| − |pz_true| unless dual
        truth   = truth,
    )
    ev = os.path.join(run_dir, 'summary', 'eval.npz')
    r['emd'] = np.load(ev)['emd'] if os.path.exists(ev) else None
    wall = os.path.join(run_dir, 'wall_time.txt')
    r['wall'] = float(open(wall).read().split()[0]) if os.path.exists(wall) else None
    return r


def _describe(r):
    rn = r['renoise']
    if not rn['frac']:
        desc = f"loss={r['loss']}, no renoise"
    else:
        desc = f"loss={r['loss']}, renoise {rn['schedule']} {rn['frac']:g}"
        if rn['schedule'] not in ('constant', 'fixed'):
            desc += f"→{rn['min']:g}"
        if rn['schedule'] == 'step':
            desc += f" (ref {rn.get('step_ref', 50):g} MeV)"
        if rn.get('scale_steps'):
            desc += f", scaled DDIM (min {rn.get('min_steps', 2)})"
    if r.get('min_distance') is not None:
        desc += f", min_distance {r['min_distance']:g}"
    return desc


def compare(results_root, baseline='default'):
    dirs = [d for d in glob.glob(os.path.join(results_root, '*'))
            if os.path.exists(os.path.join(d, 'summary', 'summary.npz'))]
    if not dirs:
        raise RuntimeError(f"No finished runs (summary/summary.npz) under {results_root}")
    rank = {n: i for i, n in enumerate(RUN_ORDER)}
    dirs.sort(key=lambda d: (rank.get(os.path.basename(d), len(RUN_ORDER)), os.path.basename(d)))
    runs = [_load_run(d) for d in dirs]

    lines = [f"Options study: {os.path.abspath(results_root)}", ""]
    for r in runs:
        lines.append(f"  {r['name']:22s} {_describe(r)}")
    lines += ["",
              "Accuracy  (residual = final - truth momentum, MeV, on (px, py, |pz|) except dual xy + xz runs; "
              "EMD = Sinkhorn EMD of final_img, re-scored identically for every run)", ""]
    hdr = (f"{'run':22s} {'n':>4s} {'med|Δp|':>8s} {'mean|Δp|':>9s} "
           f"{'med|Δpx|':>9s} {'med|Δpy|':>9s} {'med|Δ|pz||' if not any(r['dual'] for r in runs) else 'med|Δpz|':>9s}"
           f" {'medEMD':>8s} {'meanEMD':>8s}")
    lines += [hdr, '-' * len(hdr)]
    for r in runs:
        dp = np.linalg.norm(r['resid'], axis=1)
        ad = np.abs(r['resid'])
        emd = (f"{np.median(r['emd']):8.4f} {np.mean(r['emd']):8.4f}" if r['emd'] is not None
               else f"{'—':>8s} {'—':>8s}")
        lines.append(f"{r['name']:22s} {len(dp):4d} {np.median(dp):8.1f} {np.mean(dp):9.1f} "
                     f"{np.median(ad[:, 0]):9.1f} {np.median(ad[:, 1]):9.1f} {np.median(ad[:, 2]):9.1f} {emd}")

    lines += ["",
              "Timing  (per event = infer() wall time; dataset = sum over events; "
              f"job = whole run_study.py incl. model load; 'vs base' = dataset time / {baseline}'s)", ""]
    hdr = (f"{'run':22s} {'mean s/ev':>9s} {'med s/ev':>9s} {'p90 s/ev':>9s} {'s/step':>7s} "
           f"{'mean steps':>10s} {'early-stop':>10s} {'dataset':>9s} {'job':>9s} {'vs base':>10s}")
    lines += [hdr, '-' * len(hdr)]
    base = next((r['elapsed'].sum() for r in runs if r['name'] == baseline), None)
    for r in runs:
        el, ns = r['elapsed'], r['n_steps']
        s_per_step = el.sum() / max(1, (ns + 1).sum())     # +1: the initial-guess evaluation
        early = np.mean(ns < r['max_steps'])
        job = _fmt_hms(r['wall']) if r['wall'] is not None else '—'
        speed = f"{el.sum() / base:9.2f}x" if base else f"{'—':>10s}"
        lines.append(f"{r['name']:22s} {el.mean():9.1f} {np.median(el):9.1f} {np.percentile(el, 90):9.1f} "
                     f"{s_per_step:7.2f} {ns.mean():10.1f} {early:10.0%} {_fmt_hms(el.sum()):>9s} {job:>9s} {speed}")

    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(results_root, 'comparison.txt'), 'w') as f:
        f.write(text + '\n')
    title = os.path.basename(os.path.normpath(results_root))
    _plot(runs, os.path.join(results_root, 'plot_options_comparison.png'), title=title)
    _plot_hists(runs, results_root, title=title)
    _plot_mean_panels(runs, results_root, title=title)


def _plot(runs, out_path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    color = '#2a78d6'
    panels = [(f'|p_reco − p_true| (MeV), {pz_name(runs)}', [np.linalg.norm(r['resid'], axis=1) for r in runs]),
              ('Re-scored Sinkhorn EMD',   [r['emd'] if r['emd'] is not None else np.array([np.nan]) for r in runs]),
              ('Inference time per event (s)', [r['elapsed'] for r in runs])]
    names = [r['name'] for r in runs]
    x = np.arange(len(runs))
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (ylabel, vals) in zip(axes, panels):
        for i, v in enumerate(vals):
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=color, alpha=0.35,
                       linewidths=0, zorder=2)
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color='#1c1c1c', linewidth=2, zorder=3)
        if not any(np.isfinite(v).any() for v in vals):
            ax.text(0.5, 0.5, 'no eval.npz yet\n(run --eval <run_dir>)', transform=ax.transAxes,
                    ha='center', va='center', color='#6b6b66')
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha='right')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', color='#e4e4e0', linewidth=0.8, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_yscale('log')
    axes[1].set_yscale('log')
    fig.suptitle(f"{title}: per-event results (bar = median)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_path}")


def _strip_mean(runs, panels, out_path, suptitle):
    """Per-event strip plot like _plot, but marking the mean ± standard error of the mean
    (std / sqrt(n)) instead of the median.  panels = [(ylabel, [array per run]), ...]."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    color = '#2a78d6'
    names = [r['name'] for r in runs]
    x = np.arange(len(runs))
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.8), squeeze=False)
    for ax, (ylabel, vals) in zip(axes[0], panels):
        for i, v in enumerate(vals):
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=color, alpha=0.3,
                       linewidths=0, zorder=2)
            sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color='#1c1c1c', linewidth=2, zorder=3)
            ax.errorbar(i, v.mean(), yerr=sem, color='#1c1c1c', linewidth=1, capsize=4,
                        capthick=1, zorder=4)
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha='right')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', color='#e4e4e0', linewidth=0.8, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{suptitle}  (bar = mean, error bar = ±1 standard error of the mean)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_mean_panels(runs, results_root, title):
    """Mean ± SEM comparisons: per-component momentum distance, per-component fractional distance,
    and timing info (steps, time per step, time per event)."""
    # |Δp_i| per component, plus the 3D distance for reference
    pz = pz_name(runs)
    comps = ['px', 'py', pz]
    panels = [(f'|Δ{c}| (MeV)', [np.abs(r['resid'][:, k]) for r in runs]) for k, c in enumerate(comps)]
    panels.append((f'|p_reco − p_true| (MeV), {pz}', [np.linalg.norm(r['resid'], axis=1) for r in runs]))
    _strip_mean(runs, panels, os.path.join(results_root, 'plot_momentum_distance.png'),
                f"{title}: momentum distance per component")

    # Fractional: normalised by the event's total true momentum, since single components can be ~0
    def frac(r, k=None):
        ptrue = np.linalg.norm(r['truth'], axis=1)
        d = np.linalg.norm(r['resid'], axis=1) if k is None else np.abs(r['resid'][:, k])
        return d / ptrue
    panels = [(f'|Δ{c}| / |p_true|', [frac(r, k) for r in runs]) for k, c in enumerate(comps)]
    panels.append((f'|p_reco − p_true| / |p_true|, {pz}', [frac(r) for r in runs]))
    _strip_mean(runs, panels, os.path.join(results_root, 'plot_momentum_fractional.png'),
                f"{title}: fractional momentum distance per component")

    # Timing: steps, time per step (per event, +1 for the initial-guess evaluation), time per event
    panels = [('Optimizer steps per event', [r['n_steps'].astype(float) for r in runs]),
              ('Time per step (s)', [r['elapsed'] / (r['n_steps'] + 1) for r in runs]),
              ('Inference time per event (s)', [r['elapsed'] for r in runs])]
    _strip_mean(runs, panels, os.path.join(results_root, 'plot_timing_info.png'),
                f"{title}: timing info")


# Categorical series colors, in RUN_ORDER (runs beyond these fall back to gray)
RUN_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']


def _overlay(ax, runs, vals, bins, fmt, signed=False, legend_below=False):
    """Step histograms of vals (one array per run) on shared bins; legend shows each run's median
    (median |value| for signed quantities, matching comparison.txt).  legend_below puts the legend
    under the axes so wide bars never hide behind it."""
    for i, (r, v) in enumerate(zip(runs, vals)):
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        med = f"med|·| {fmt.format(np.median(np.abs(v)))}" if signed else f"med {fmt.format(np.median(v))}"
        ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, histtype='step', linewidth=2,
                color=RUN_COLORS[i] if i < len(RUN_COLORS) else '#898781',
                label=f"{r['name']}  ({med})")
    ax.set_ylabel('Events')
    ax.grid(axis='y', color='#e4e4e0', linewidth=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if legend_below:
        ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.14))
    else:
        ax.legend(fontsize=8, frameon=False)


def _plot_hists(runs, results_root, title):
    """Overlaid per-run histograms: momentum residuals, re-scored EMD, and steps taken."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig, name):
        out = os.path.join(results_root, name)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")

    # Residuals: signed components + magnitude, shared bins per panel (outliers clipped into the edge bins)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    pz = pz_name(runs)
    panels = [(f'Δ{c} = reco − true (MeV)', [r['resid'][:, k] for r in runs])
              for k, c in enumerate(['px', 'py', pz])]
    panels.append((f'|Δp| (MeV), {pz}', [np.linalg.norm(r['resid'], axis=1) for r in runs]))
    for ax, (xlabel, vals) in zip(axes.flat, panels):
        pooled = np.concatenate(vals)
        lo, hi = np.percentile(pooled, [1, 99])
        signed = not xlabel.startswith('|')
        if signed:
            lo, hi = -max(-lo, hi), max(-lo, hi)
        else:
            lo = 0.0
        _overlay(ax, runs, vals, np.linspace(lo, hi, 13), '{:.1f}', signed=signed,
                 legend_below=True)
        ax.set_xlabel(xlabel)
    fig.suptitle(f"{title}: momentum residuals (1-99% range; outliers in edge bins)")
    save(fig, 'plot_residual_hists.png')

    # Re-scored Sinkhorn EMD (the same image metric for every run), log bins
    emds = [r['emd'] if r['emd'] is not None else np.array([np.nan]) for r in runs]
    pooled = np.concatenate(emds)
    pooled = pooled[np.isfinite(pooled) & (pooled > 0)]
    if len(pooled):
        fig, ax = plt.subplots(figsize=(8, 5))
        _overlay(ax, runs, emds, np.geomspace(pooled.min(), pooled.max(), 41), '{:.4f}')
        ax.set_xscale('log')
        ax.set_xlabel('Final-image Sinkhorn EMD (re-scored)')
        ax.set_title(f"{title}: final loss")
        save(fig, 'plot_emd_hist.png')

    # Steps taken, one bin per integer
    max_steps = max(r['max_steps'] for r in runs)
    fig, ax = plt.subplots(figsize=(8, 5))
    _overlay(ax, runs, [r['n_steps'].astype(float) for r in runs],
             np.arange(-0.5, max_steps + 1.5), '{:.0f}')
    ax.axvline(max_steps, color='#898781', linestyle='--', linewidth=1)
    ax.set_xlabel(f'Optimizer steps per event (dashed = cap, {max_steps})')
    ax.set_title(f"{title}: steps taken")
    save(fig, 'plot_nsteps_hist.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('path', nargs='?', help='results root holding one directory per run')
    p.add_argument('--eval', metavar='RUN_DIR', help='re-score one finished run (GPU)')
    p.add_argument('--baseline', default='default', help="run the timing column is relative to")
    args = p.parse_args()
    if args.eval:
        eval_run(args.eval)
    elif args.path:
        compare(args.path, baseline=args.baseline)
    else:
        p.error('give a results root or --eval RUN_DIR')
