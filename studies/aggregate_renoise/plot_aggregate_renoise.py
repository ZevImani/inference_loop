"""Aggregate plots across renoise fractions for the kinked64_renoise sweeps.

The constant and LR-tracking schedules are treated as separate studies: each gets its own
set of plots (<study>_*.png, written next to this script), coloured by renoise fraction.
The no-renoise default run is overlaid as a black dashed reference on the histogram plots.

  const_<NN> : renoise fraction held at NN/10 for every step
  lr_<NN>    : renoise fraction starts at NN/10 and decays with the cosine LR schedule to 0.1
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from scipy.stats import gaussian_kde

HERE        = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results" / "kinked64_renoise"
FRACS       = [round(i * 0.1, 1) for i in range(1, 11)]  # 0.1 .. 1.0 (lr has no 0.1: it equals const_01)
STUDIES     = {"const": "constant renoise", "lr": "LR-tracking renoise"}

SMOOTH = True         # KDE curves; set False for raw step histograms
LOG_EMD_X = False     # log x-axis for EMD plot
SINGLE_FRAC = None    # e.g. 0.5 to plot only that fraction in default blue (no colormap)
SHOW_DEFAULT = True   # overlay the no-renoise default run on residual/EMD plots
EMD_THRESHOLD = True  # show black dotted line at EMD=0.05
INCLUDE_PZ = True     # add a pz panel to the const / lr true-vs-reco and residual plots
RES_LIMS = {"px": 150, "py": 150, "pz": 400}  # residual x-range per component [MeV/c] (pz is much wider)

cmap = cm.inferno
norm = plt.Normalize(vmin=min(FRACS), vmax=max(FRACS))
sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])


def load(tag, results_dir=RESULTS_DIR):
    path = results_dir / tag / "summary" / "summary.npz"
    if not path.exists():
        print(f"Missing: {path}")
        return None
    d = np.load(path)
    if "n_steps" in d:
        n_steps = d["n_steps"]
    else:  # older runs: recover from per-event distance paths (initial guess + one entry per step)
        n_steps = np.array([len(np.load(p)) - 1 for p in
                            sorted((results_dir / tag / "events").glob("event_*/data_files/dist_path.npy"))])
    return {
        "emds": d["final_emds"],
        "reco": d["final_momentum"],   # (N, 3)
        "truth": d["truth_momentum"],  # (N, 3)
        "n_steps": n_steps,            # optimizer steps after the initial guess
        "elapsed": d["elapsed"] if "elapsed" in d else None,  # wall-clock s per event
    }


def tag(study, f):
    return f"{study}_{int(round(f * 10)):02d}"


def mean_sem(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def plot_hist(ax, values, bins, color, label=None, smooth=SMOOTH, ls="-"):
    if smooth:
        kde = gaussian_kde(values)
        x = np.linspace(bins[0], bins[-1], 400)
        scale = len(values) * (bins[1] - bins[0])  # match histogram counts
        return ax.plot(x, kde(x) * scale, color=color, lw=2.5, ls=ls, label=label)[0]
    return ax.hist(values, bins=bins, color=color, alpha=0.5, histtype="step", lw=2.5, ls=ls, label=label)[2][0]


baseline = load("default") if SHOW_DEFAULT else None


# Per-event quantities averaged per run in the mean-vs-fraction plots: key -> (fn(run), y label)
METRICS = {
    "n_steps": (lambda r: r["n_steps"],                     "Mean optimizer steps per event"),
    "emd":     (lambda r: r["emds"],                        "Mean final EMD"),
    "res_px":  (lambda r: r["truth"][:, 0] - r["reco"][:, 0], "Mean px residual (true − reco) [MeV/c]"),
    "res_py":  (lambda r: r["truth"][:, 1] - r["reco"][:, 1], "Mean py residual (true − reco) [MeV/c]"),
}
XLIM = (min(FRACS) - 0.05, max(FRACS) + 0.05)  # same x-range for both studies (lr has no 0.1)


def shared_ylims(pad=0.05):
    """One y-range per metric across all studies (mean ± SEM over all runs, plus default)."""
    runs = [r for s in STUDIES for f in FRACS if (r := load(tag(s, f))) is not None]
    runs += [baseline] if baseline is not None else []
    ylims = {}
    for key, (fn, _) in METRICS.items():
        lo, hi = zip(*((m - e, m + e) for m, e in (mean_sem(fn(r)) for r in runs)))
        span = max(hi) - min(lo)
        ylims[key] = (min(lo) - pad * span, max(hi) + pad * span)
    return ylims


YLIMS = shared_ylims()


def plot_mean_vs_frac(ax, key, data, fracs, colors, study):
    fn, ylabel = METRICS[key]
    mean, sem = zip(*(mean_sem(fn(data[f])) for f in fracs))
    ax.errorbar(fracs, mean, yerr=sem, color="0.5", lw=1.5, capsize=3, zorder=1)
    ax.scatter(fracs, mean, c=[colors[f] for f in fracs], s=60, edgecolor="k", zorder=2)
    if baseline is not None:
        ax.axhline(fn(baseline).mean(), color="k", ls="--", lw=1.5, label="default (no renoise)")
    ax.set_xlabel("Renoise fraction" + (" (start)" if study == "lr" else ""))
    ax.set_ylabel(ylabel)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIMS[key])
    ax.grid(True, alpha=0.3)


def plot_study(study, title):
    data = {}
    for f in FRACS:
        if SINGLE_FRAC is not None and f != SINGLE_FRAC:
            continue
        r = load(tag(study, f))
        if r is not None:
            data[f] = r
    fracs = sorted(data)
    print(f"{study}: loaded fracs {fracs}")
    if not fracs:
        return

    single = SINGLE_FRAC is not None
    colors = {f: "C0" if single else cmap(norm(f)) for f in fracs}

    def finish(fig, axes):
        if not single:
            fig.colorbar(sm, ax=axes, label="Renoise fraction" + (" (start)" if study == "lr" else ""),
                         shrink=0.8)

    comps = ["px", "py", "pz"] if INCLUDE_PZ else ["px", "py"]
    suffix = "".join(comps)

    # ── Plot 1: true vs reco per momentum component ──────────────────────────
    fig, axes = plt.subplots(1, len(comps), figsize=(6 * len(comps), 5.5), constrained_layout=True)
    for f in fracs:
        truth, reco = data[f]["truth"], data[f]["reco"]
        for i, ax in enumerate(axes):
            ax.scatter(truth[:, i], reco[:, i], color=colors[f], alpha=0.4, s=10)

    for ax, comp in zip(axes, comps):
        lims = [ax.get_xlim(), ax.get_ylim()]
        lo = min(lims[0][0], lims[1][0])
        hi = max(lims[0][1], lims[1][1])
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="y=x")
        ax.set_xlabel(f"True {comp} [MeV/c]")
        ax.set_ylabel(f"Reco {comp} [MeV/c]")
        ax.set_title(f"True vs Reco {comp}")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    finish(fig, axes)
    fig.suptitle(f"True vs Reco Momentum (kinked64, {title})", fontsize=13, y=1.03)  # clear equal-aspect axes
    out = f"{study}_true_vs_reco_{suffix}.png"
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

    # ── Plot 2: residuals (true - reco) per momentum component ───────────────
    fig, axes = plt.subplots(1, len(comps), figsize=(6 * len(comps), 5), constrained_layout=True)
    # same ~5 MeV/c bin width for every component so KDE heights are comparable
    bins = {c: np.linspace(-RES_LIMS[c], RES_LIMS[c], round(60 * RES_LIMS[c] / 150)) for c in comps}
    for f in fracs:
        res = data[f]["truth"] - data[f]["reco"]
        for i, (ax, c) in enumerate(zip(axes, comps)):
            plot_hist(ax, res[:, i], bins[c], colors[f])
    if baseline is not None:
        res = baseline["truth"] - baseline["reco"]
        h = [plot_hist(ax, res[:, i], bins[c], "k", label="default (no renoise)", ls="--")
             for i, (ax, c) in enumerate(zip(axes, comps))]
        axes[0].legend(handles=h[:1])

    for ax, comp in zip(axes, comps):
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_xlabel(f"True {comp} − Reco {comp} [MeV/c]")
        ax.set_ylabel("Counts")
        ax.set_title(f"Residuals {comp}")
        ax.grid(True, alpha=0.3)

    finish(fig, axes)
    fig.suptitle(f"Momentum Residuals (kinked64, {title})", fontsize=13)
    out = f"{study}_residuals_{suffix}.png"
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

    # ── Plot 3: final EMD distributions ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    if LOG_EMD_X:
        bins = np.logspace(np.log10(0.01), np.log10(3), 40)
        ax.set_xscale("log")
    else:
        bins = np.linspace(0, 3, 40)
    for f in fracs:
        plot_hist(ax, data[f]["emds"], bins, colors[f], label=f"frac={f:.1f}")
    handles = []
    if baseline is not None:
        handles.append(plot_hist(ax, baseline["emds"], bins, "k", label="default (no renoise)", ls="--"))
    if EMD_THRESHOLD:
        handles.append(ax.axvline(0.05, color="k", lw=1.5, ls=":", label="threshold (0.05)"))
    if handles:
        ax.legend(handles=handles)

    ax.set_xlim(None, 3)
    ax.set_xlabel("Final EMD")
    ax.set_ylabel("Counts")
    ax.set_title(f"Final EMD Distribution (kinked64, {title})")
    ax.grid(True, alpha=0.3)
    finish(fig, ax)
    out = f"{study}_final_emd.png"
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

    # ── Plot 4: mean optimizer steps per event vs renoise fraction ────────────
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    plot_mean_vs_frac(ax, "n_steps", data, fracs, colors, study)
    if baseline is not None:
        ax.legend()
    ax.set_title(f"Steps per Event (kinked64, {title}, error bars = SEM)")
    out = f"{study}_n_steps.png"
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

    # ── Plot 5: mean final EMD and mean px / py residuals vs renoise fraction ─
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for ax, key, sub in zip(axes, ["emd", "res_px", "res_py"], ["Final EMD", "px residual", "py residual"]):
        plot_mean_vs_frac(ax, key, data, fracs, colors, study)
        ax.set_title(sub)
    if EMD_THRESHOLD:
        axes[0].axhline(0.05, color="k", lw=1.5, ls=":", label="threshold (0.05)")
    axes[1].axhline(0, color="k", lw=0.8, ls=":")
    axes[2].axhline(0, color="k", lw=0.8, ls=":")
    if baseline is not None or EMD_THRESHOLD:
        axes[0].legend()
    fig.suptitle(f"Per-run Means vs Renoise Fraction (kinked64, {title}, error bars = SEM)", fontsize=13)
    out = f"{study}_means_vs_frac.png"
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


for study, title in STUDIES.items():
    plot_study(study, title)


# ── Runtime vs renoise fraction (both schedules) ──────────────────────────────
def times_of(r):
    """(wall s per event, wall s per step, optimizer steps per event) -- per step counts the initial
    guess, as optimize.py prints it; the step count does not."""
    return r["elapsed"], r["elapsed"] / (r["n_steps"] + 1), r["n_steps"]


fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
for study, title, marker in [("const", "constant", "o"), ("lr", "LR-tracking (start frac)", "s")]:
    runs = {f: r for f in FRACS if (r := load(tag(study, f))) is not None and r["elapsed"] is not None}
    fracs = sorted(runs)
    for i, ax in enumerate(axes):
        mean, sem = zip(*(mean_sem(times_of(runs[f])[i]) for f in fracs))
        ax.errorbar(fracs, mean, yerr=sem, marker=marker, capsize=3, lw=2, label=title)
if baseline is not None and baseline["elapsed"] is not None:
    for i, ax in enumerate(axes):
        ax.axhline(times_of(baseline)[i].mean(), color="k", ls="--", lw=1.5, label="default (no renoise)")

axes[0].set_ylabel("Mean wall time per event [s]")
axes[1].set_ylabel("Mean wall time per optimizer step [s]")
axes[2].set_ylabel("Mean optimizer steps per event")
for ax in axes:
    ax.set_xlabel("Renoise fraction")
    ax.grid(True, alpha=0.3)
axes[0].legend()
fig.suptitle("Inference run time and steps vs renoise fraction (kinked64, error bars = SEM)", fontsize=13)
out = "runtime_vs_renoise.png"
plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out}")


# ── Mean final EMD and mean px / py residuals vs renoise fraction (both schedules) ─
fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
keys = ["emd", "res_px", "res_py"]
for study, title, marker in [("const", "constant", "o"), ("lr", "LR-tracking (start frac)", "s")]:
    runs = {f: r for f in FRACS if (r := load(tag(study, f))) is not None}
    fracs = sorted(runs)
    for ax, key in zip(axes, keys):
        fn, _ = METRICS[key]
        mean, sem = zip(*(mean_sem(fn(runs[f])) for f in fracs))
        ax.errorbar(fracs, mean, yerr=sem, marker=marker, capsize=3, lw=2, label=title)
for ax, key, sub in zip(axes, keys, ["Final EMD", "px residual", "py residual"]):
    fn, ylabel = METRICS[key]
    if baseline is not None:
        ax.axhline(fn(baseline).mean(), color="k", ls="--", lw=1.5, label="default (no renoise)")
    ax.set_xlabel("Renoise fraction")
    ax.set_ylabel(ylabel)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIMS[key])
    ax.set_title(sub)
    ax.grid(True, alpha=0.3)
if EMD_THRESHOLD:
    axes[0].axhline(0.05, color="k", lw=1.5, ls=":", label="threshold (0.05)")
axes[1].axhline(0, color="k", lw=0.8, ls=":")
axes[2].axhline(0, color="k", lw=0.8, ls=":")
axes[0].legend()
fig.suptitle("Per-run Means vs Renoise Fraction (kinked64, constant vs LR-tracking, error bars = SEM)",
             fontsize=13)
out = "both_means_vs_frac.png"
plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out}")


# ── Constant-renoise sweeps on other datasets: per-run means vs renoise fraction ─
SWEEP_DIR = HERE.parent / "results"


def save(out):
    plt.savefig(HERE / out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_const_sweep(name, runs, baseline):
    """name: dataset label (title + output prefix); runs: {frac: run}; baseline: no-renoise run or None."""
    fracs = sorted(runs)
    print(f"{name}: loaded fracs {fracs}")
    if not fracs:
        return

    def panels_fig(panels, title):
        """panels: list of (fn(run) -> per-event values, y label, subplot title, series label)."""
        fig, axes = plt.subplots(1, len(panels), figsize=(17, 5), constrained_layout=True)
        for ax, (fn, ylabel, sub, label) in zip(axes, panels):
            mean, sem = zip(*(mean_sem(fn(runs[f])) for f in fracs))
            ax.errorbar(fracs, mean, yerr=sem, marker="o", capsize=3, lw=2, label=label)
            if baseline is not None:
                m, e = mean_sem(fn(baseline))
                ax.axhline(m, color="k", ls="--", lw=1.5, label="default (no renoise)")
                ax.axhspan(m - e, m + e, color="k", alpha=0.1, lw=0)
            ax.set_xlabel("Renoise fraction")
            ax.set_ylabel(ylabel)
            ax.set_xticks(fracs)
            ax.set_xlim(min(fracs) - 0.05, max(fracs) + 0.05)
            ax.set_title(sub)
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"{title} ({name}, constant renoise, error bars / band = SEM)", fontsize=13)
        return fig, axes

    # Final EMD, mean residual over px and py, optimizer steps
    res_xy = lambda r: (r["truth"][:, :2] - r["reco"][:, :2]).mean(axis=1)
    fig, axes = panels_fig([
        (lambda r: r["emds"], "Mean final EMD", "Final EMD", "constant"),
        (res_xy, "Mean residual (true − reco) [MeV/c]", "Average residual (px, py)",
         "constant: mean of px, py residuals (pz excluded)"),
        (lambda r: r["n_steps"], "Mean optimizer steps per event", "Steps per event", "constant"),
    ], "Per-run Means vs Renoise Fraction")
    if EMD_THRESHOLD:
        axes[0].axhline(0.05, color="k", lw=1.5, ls=":", label="threshold (0.05)")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.12)  # room for the legend above the threshold line
    axes[1].axhline(0, color="k", lw=0.8, ls=":")
    axes[0].legend()
    axes[1].legend()
    save(f"{name}_means_vs_frac.png")

    # Mean px, py, pz residuals individually
    fig, axes = panels_fig([
        (lambda r, i=i: r["truth"][:, i] - r["reco"][:, i], f"Mean {c} residual (true − reco) [MeV/c]",
         f"{c} residual", "constant")
        for i, c in enumerate(["px", "py", "pz"])
    ], "Mean Momentum Residuals vs Renoise Fraction")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.8, ls=":")
    axes[0].legend()
    save(f"{name}_residuals_vs_frac.png")


# Validation set (val128)
plot_const_sweep(
    "val128",
    {f: r for f in [0.2, 0.3, 0.4]
     if (r := load(f"val128_sweep/renoise_const_{int(round(f * 10)):02d}", SWEEP_DIR)) is not None},
    load("val128_default", SWEEP_DIR),
)



def plot_const_dists(name, runs, baseline, res_lim=300, res_xlim=100):
    """Per-fraction distributions coloured by renoise fraction: true vs reco and residuals for
    px / py / pz, final EMD, and mean steps vs fraction. Writes <name>_*.png."""
    fracs = sorted(runs)
    if not fracs:
        return
    colors = {f: cmap(norm(f)) for f in fracs}
    comps = ["px", "py", "pz"]

    def finish(fig, axes):
        fig.colorbar(sm, ax=axes, label="Renoise fraction", shrink=0.8)

    # True vs reco px, py, pz
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    for f in fracs:
        truth, reco = runs[f]["truth"], runs[f]["reco"]
        for i, ax in enumerate(axes):
            ax.scatter(truth[:, i], reco[:, i], color=colors[f], alpha=0.4, s=10)
    for ax, comp in zip(axes, comps):
        lims = [ax.get_xlim(), ax.get_ylim()]
        lo = min(lims[0][0], lims[1][0])
        hi = max(lims[0][1], lims[1][1])
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel(f"True {comp} [MeV/c]")
        ax.set_ylabel(f"Reco {comp} [MeV/c]")
        ax.set_title(f"True vs Reco {comp}")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    finish(fig, axes)
    fig.suptitle(f"True vs Reco Momentum ({name}, constant renoise)", fontsize=13, y=1.03)  # clear equal-aspect axes
    save(f"{name}_true_vs_reco_pxpypz.png")

    # Residuals (true - reco) px, py, pz
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    bins = np.linspace(-res_lim, res_lim, 60)  # binning range; only ±res_xlim is shown
    for f in fracs:
        res = runs[f]["truth"] - runs[f]["reco"]
        for i, ax in enumerate(axes):
            plot_hist(ax, res[:, i], bins, colors[f])
    if baseline is not None:
        res = baseline["truth"] - baseline["reco"]
        h = [plot_hist(ax, res[:, i], bins, "k", label="default (no renoise)", ls="--")
             for i, ax in enumerate(axes)]
        axes[0].legend(handles=h[:1])
    for ax, comp in zip(axes, comps):
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_xlim(-res_xlim, res_xlim)
        ax.set_xlabel(f"True {comp} − Reco {comp} [MeV/c]")
        ax.set_ylabel("Counts")
        ax.set_title(f"Residuals {comp}")
        ax.grid(True, alpha=0.3)
    finish(fig, axes)
    fig.suptitle(f"Momentum Residuals ({name}, constant renoise)", fontsize=13)
    save(f"{name}_residuals_pxpypz.png")

    # Final EMD distributions
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    if LOG_EMD_X:
        bins = np.logspace(np.log10(0.01), np.log10(3), 40)
        ax.set_xscale("log")
    else:
        bins = np.linspace(0, 3, 40)
    for f in fracs:
        plot_hist(ax, runs[f]["emds"], bins, colors[f])
    handles = []
    if baseline is not None:
        handles.append(plot_hist(ax, baseline["emds"], bins, "k", label="default (no renoise)", ls="--"))
    if EMD_THRESHOLD:
        handles.append(ax.axvline(0.05, color="k", lw=1.5, ls=":", label="threshold (0.05)"))
    if handles:
        ax.legend(handles=handles)
    ax.set_xlim(None, 3)
    ax.set_xlabel("Final EMD")
    ax.set_ylabel("Counts")
    ax.set_title(f"Final EMD Distribution ({name}, constant renoise)")
    ax.grid(True, alpha=0.3)
    finish(fig, ax)
    save(f"{name}_final_emd.png")

    # Mean optimizer steps per event vs renoise fraction
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    mean, sem = zip(*(mean_sem(runs[f]["n_steps"]) for f in fracs))
    ax.errorbar(fracs, mean, yerr=sem, color="0.5", lw=1.5, capsize=3, zorder=1)
    ax.scatter(fracs, mean, c=[colors[f] for f in fracs], s=60, edgecolor="k", zorder=2)
    if baseline is not None:
        ax.axhline(baseline["n_steps"].mean(), color="k", ls="--", lw=1.5, label="default (no renoise)")
        ax.legend()
    ax.set_xlabel("Renoise fraction")
    ax.set_ylabel("Mean optimizer steps per event")
    ax.set_xlim(XLIM)
    ax.set_title(f"Steps per Event ({name}, constant renoise, error bars = SEM)")
    ax.grid(True, alpha=0.3)
    finish(fig, ax)
    save(f"{name}_n_steps.png")


# Dual-projection kinked tracks (dual_kinked64); unfinished fractions are skipped until their summary exists
DUAL_DIR = SWEEP_DIR / "dual_kinked64_renoise"
dual_runs = {f: r for f in FRACS if (r := load(tag("const", f), DUAL_DIR)) is not None}
dual_baseline = load("default", DUAL_DIR)
plot_const_sweep("dual_kinked64", dual_runs, dual_baseline)
plot_const_dists("dual_kinked64", dual_runs, dual_baseline)
