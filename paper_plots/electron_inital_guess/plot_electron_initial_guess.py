#!/usr/bin/env python3
"""
plot_electron_initial_guess.py

Develop and evaluate an initial (px, py, pz) guess for single electrons, the electron
counterpart of the proton convex-hull guess (protoninfer/initial_guess.py).

Why not the hull: an electron shower has no clean track tips. The hull's largest triangle
picks up the brems / scattering halo, so its direction is off by ~10° (median), and the hull
tip length barely tracks |pT| (r ≈ 0.5). Two facts about electrons64 make a better guess:

  * Every electron starts at the same place, the pixel corner (31.5, 31.5) of the crop.
    We know the vertex, so we don't need to search for it.
  * The first few pixels of an electron are a near-straight MIP track (~2.1 MeV/cm) before
    it scatters and showers.

Method (each step tuned on the FIT batches, scored on separate TEST batches):

  1. Direction in the image plane: energy-weighted centroid of pixels within R_dir pixels
     of the vertex (pixels above thr_dir), measured from the vertex.
         px ∝ Δrow,  py ∝ Δcol                   (xy view; for the xz view: px ∝ Δrow, pz ∝ Δcol)
  2. Out-of-plane angle: a track at polar angle θ to the view's normal deposits
     dE/dx · (projected length / sinθ), so the energy E_near within R_sin pixels of the
     vertex gives
         sinθ ≈ min(1, k_sin · R_sin / E_near)     (k_sin ≈ dE/dx per pixel ≈ 0.63 MeV)
     For a single xy view this gives |pz| = |p| cosθ, with the sign of pz unknown (as for
     protons).
  3. |p|: log-linear regression of log|p| on a few image features (total energy, lit-pixel
     count, energy near the crop edge, i.e. leakage, near-vertex energy, extent, sinθ).
     The existing one-feature power law (pixel sum → |p|), the same law refit to the median,
     and a gradient-boosted model on the same features are shown for comparison; the boosted
     model is a rough ceiling on how well these features can predict |p|. Every |p| guess is
     clipped to the dataset domain, KE 10–100 MeV (|p| 10.5–100.6 MeV/c).
  4. Two views (xy + xz): each view gives a unit in-plane direction d and the projected
     length s = |u_perp|, so u ≈ ( (s_xy d_xy,x + s_xz d_xz,x)/2, s_xy d_xy,y, s_xz d_xz,z ),
     normalised. Here the sign of pz is known.

Outputs (written next to this script):
  plot_electron_guess_examples.png  — test images with truth / centroid / hull arrows
  plot_direction_error.png          — xy direction error: CDF, and median vs true sinθ
  plot_sintheta_guess.png           — estimated vs true sinθ (xy view)
  plot_pmag_guess.png               — |p| guess vs truth for the four |p| estimators
  plot_3d_angle_error.png           — 3D angle error, single view (pz sign folded) and two views
  electron_guess_constants.json     — the tuned constants; copy them into the electron
                                      VertexGuess in protoninfer/particles.py (init.method=vertex)

    python plot_electron_initial_guess.py                       # fit 0–39, test 100–139
    python plot_electron_initial_guess.py --fit_batches 0 80 --test_batches 100 200
    python plot_electron_initial_guess.py --particle photon     # photons64; writes to paper_plots/photon_initial_guess/

Photons (--particle photon): the photons64 crop is centred on the photon's first interaction, so
the same vertex-anchored method applies with the vertex at that point. Differences from electrons:
a pair conversion leaves two tracks at the vertex (so k_sin comes out near twice the MIP value),
and a Compton scatter first sends a recoil electron off the photon axis while the photon converts
further along, so larger centroid radii (up to the whole image) are included in the direction scan.
The |p| clip is the photon energy range, 10–100 MeV.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

REPO = '/n/home11/zimani/inference_loop'
sys.path.insert(0, REPO)
from protoninfer.initial_guess import convex_hull_initial_guess, image_pmag_estimate  # noqa: E402

DATA_ROOT = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets'
# particle -> (val dataset, output folder, |p| clip range (MeV/c), centroid radii scanned for the direction)
SETTINGS = {
    'electron': ('electrons64/val', os.path.dirname(os.path.abspath(__file__)), (10.5, 100.6),
                 [2, 3, 4, 5, 6, 8, 12]),
    'photon':   ('photons64/val', os.path.join(REPO, 'paper_plots', 'photon_initial_guess'), (10.0, 100.0),
                 [2, 3, 4, 5, 6, 8, 12, 16, 20, 28, 48]),
}
PARTICLE = 'electron'            # set from --particle in main()
DATA_DIR = os.path.join(DATA_ROOT, SETTINGS['electron'][0])
OUT_DIR  = SETTINGS['electron'][1]

VERTEX   = 31.5               # electrons start (photons first interact) at the pixel corner between rows/cols 31 and 32
PMAG_MIN = 10.5               # electrons: |p| at KE 10 MeV, rounded down (dataset KE range 10–100 MeV); set per particle
PMAG_MAX = 100.6              # electrons: |p| at KE 100 MeV
EDGE_R   = 28.0               # pixels further than this from the vertex count as "near the edge"

ROWS, COLS = np.mgrid[0:64, 0:64].astype(np.float32)
DROW, DCOL = ROWS - VERTEX, COLS - VERTEX
RAD = np.hypot(DROW, DCOL)

C_HULL, C_NEW, C_ALT = '#eb6834', '#2a78d6', '#1baf7a'   # orange / blue / aqua
C_TRUTH = '#222222'


# ── Data ──────────────────────────────────────────────────────────────────────

def load(b0, b1):
    def cat(stem):
        return np.concatenate([np.load(os.path.join(DATA_DIR, f'{stem}_{b}.npy')) for b in range(b0, b1)])
    return cat('batch').astype(np.float32), cat('batch_xz').astype(np.float32), cat('batch_mom').astype(np.float64)


def angle_deg(a, b):
    """Row-wise angle between vectors (any dimension)."""
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ── The guess ─────────────────────────────────────────────────────────────────

def centroid_dir(imgs, R, thr):
    """(N, 2) energy-weighted (Δrow, Δcol) centroid of pixels within R of the vertex."""
    w = imgs * ((RAD < R) & (imgs > thr))
    g = np.stack([(w * DROW).sum((1, 2)), (w * DCOL).sum((1, 2))], 1)
    # No pixel near the vertex (rare): fall back to the whole-image centroid.
    empty = np.linalg.norm(g, axis=1) == 0
    if empty.any():
        wa = imgs[empty] * (imgs[empty] > thr)
        g[empty] = np.stack([(wa * DROW).sum((1, 2)), (wa * DCOL).sum((1, 2))], 1)
    return g


def sin_estimate(imgs, R, k):
    """(N,) estimated sinθ to the view normal, from energy density near the vertex."""
    e_near = (imgs * (RAD < R)).sum((1, 2))
    return np.clip(k * R / np.maximum(e_near, 1e-6), 0.0, 1.0)


def pmag_features(imgs, s_hat):
    """(N, F) features for the |p| regression; all logs, so the fit is a power law in each."""
    tot    = imgs.sum((1, 2))
    npx    = (imgs > 0).sum((1, 2))
    edge   = (imgs * (RAD > EDGE_R)).sum((1, 2))
    near   = (imgs * (RAD < 4)).sum((1, 2))
    extent = np.where(imgs > 0.05, RAD, 0).max((1, 2))
    return np.column_stack([
        np.log(tot + 1e-3), np.log(npx + 1), np.log(edge + 0.1), np.log(near + 0.1),
        np.log(extent + 1), s_hat,
    ])


PMAG_FEATURE_NAMES = ['log tot', 'log npx', 'log(edge+0.1)', 'log(near+0.1)', 'log(extent+1)', 'sin_hat']


def predict_pmag_linear(feats, coef):
    """|p| from the log-linear model; coef = [intercept, *weights]."""
    return np.clip(np.exp(coef[0] + feats @ coef[1:]), PMAG_MIN, PMAG_MAX)


def electron_initial_guess(img, c, img_xz=None):
    """
    (px, py, pz) guess for one electron from its xy image (and optionally its xz image).

    c is the constants dict this script writes to electron_guess_constants.json. With one
    view, pz ≥ 0 (its sign is not determined); with both views, the sign comes from xz.
    """
    img = np.asarray(img, dtype=np.float32)[None]
    g = centroid_dir(img, c['R_dir'], c['thr_dir'])[0]
    if not np.any(g):
        return None
    d_xy = g / np.linalg.norm(g)
    s_xy = sin_estimate(img, c['R_sin'], c['k_sin'])[0]
    pmag = float(predict_pmag_linear(pmag_features(img, np.array([s_xy])), np.array(c['pmag_coef']))[0])

    if img_xz is None:
        u = np.array([s_xy * d_xy[0], s_xy * d_xy[1], np.sqrt(max(1.0 - s_xy**2, 0.0))])
    else:
        img_xz = np.asarray(img_xz, dtype=np.float32)[None]
        g_xz = centroid_dir(img_xz, c['R_dir'], c['thr_dir'])[0]
        if not np.any(g_xz):
            return None
        d_xz = g_xz / np.linalg.norm(g_xz)
        s_xz = sin_estimate(img_xz, c['R_sin'], c['k_sin'])[0]
        u = combine_views(d_xy[None], s_xy[None], d_xz[None], s_xz[None])[0]
    return tuple((pmag * u / np.linalg.norm(u)).tolist())


def combine_views(d_xy, s_xy, d_xz, s_xz):
    """(N, 3) unit direction from the two in-plane unit directions and projected lengths."""
    u = np.column_stack([
        0.5 * (s_xy * d_xy[:, 0] + s_xz * d_xz[:, 0]),
        s_xy * d_xy[:, 1],
        s_xz * d_xz[:, 1],
    ])
    return u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)


# ── Fitting ───────────────────────────────────────────────────────────────────

def tune_direction(imgs, moms, radii):
    print("Direction (xy): energy-weighted centroid near the vertex, median angle error on FIT set")
    thrs = [0.0, 0.05, 0.1, 0.2, 0.4]
    table = np.zeros((len(radii), len(thrs)))
    for i, R in enumerate(radii):
        for j, t in enumerate(thrs):
            table[i, j] = np.median(angle_deg(centroid_dir(imgs, R, t), moms[:, :2]))
    print('   R \\ thr ' + ''.join(f'{t:>7.2f}' for t in thrs))
    for i, R in enumerate(radii):
        print(f'{R:8d}   ' + ''.join(f'{v:7.2f}' for v in table[i]))
    i, j = np.unravel_index(table.argmin(), table.shape)
    print(f"-> R_dir = {radii[i]}, thr_dir = {thrs[j]}  (median {table[i, j]:.2f}°)\n")
    return radii[i], thrs[j]


def tune_sin(imgs, moms):
    print("sinθ (xy) = min(1, k·R / E_near): median |sin_hat − sin| on FIT set")
    s_true = np.hypot(moms[:, 0], moms[:, 1]) / np.linalg.norm(moms, axis=1)
    best = (np.inf, None, None)
    for R in [2, 3, 4, 6]:
        e_near = (imgs * (RAD < R)).sum((1, 2))
        ks = np.linspace(0.2, 3.0, 281)   # up to ~2x MIP: a pair conversion leaves two tracks at the vertex
        errs = [np.median(np.abs(np.clip(k * R / np.maximum(e_near, 1e-6), 0, 1) - s_true)) for k in ks]
        kb = ks[int(np.argmin(errs))]
        print(f"   R_sin = {R}: best k = {kb:.3f} MeV/px, median abs err {min(errs):.3f}")
        if min(errs) < best[0]:
            best = (min(errs), R, kb)
    print(f"-> R_sin = {best[1]}, k_sin = {best[2]:.3f} MeV/px  (MIP in LAr ≈ 2.1 MeV/cm × 0.3 cm ≈ 0.63)\n")
    return best[1], float(best[2])


def fit_pmag(feats, pmag):
    X = np.column_stack([np.ones(len(feats)), feats])
    coef, *_ = np.linalg.lstsq(X, np.log(pmag), rcond=None)
    print("|p| log-linear regression on FIT set: log|p| = c0 + Σ c_i f_i")
    print(f"   {'intercept':>14}: {coef[0]:+.4f}")
    for n, c in zip(PMAG_FEATURE_NAMES, coef[1:]):
        print(f"   {n:>14}: {c:+.4f}")
    print()
    return coef


def fit_powerlaw_median(pixel_sum, pmag):
    """
    |p| = a * pixel_sum ** b, fit by least absolute deviation in log space (a median fit).

    The existing least-squares log-log fit is pulled up by the contained showers, which sit on a
    tight ridge where pixel sum ≈ KE; the leaky showers below it are spread out. The median fit
    shifts the law so that half the events are over and half under. Both stay one-feature
    laws, so neither can separate contained showers from leaky ones; see the log-linear fit.
    """
    from scipy.optimize import minimize
    x, y = np.log(pixel_sum), np.log(pmag)
    b0, a0 = np.polyfit(x, y, 1)
    res = minimize(lambda th: np.mean(np.abs(th[0] + th[1] * x - y)), [a0, b0], method='Nelder-Mead')
    a, b = float(np.exp(res.x[0])), float(res.x[1])
    print(f"|p| power law, median (L1 in log) fit on FIT set: |p| = {a:.3f} * sum^{b:.4f}  "
          f"(least squares: {np.exp(a0):.3f} * sum^{b0:.4f})\n")
    return a, b


def fit_gbr(feats, pmag):
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        return None
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=0).fit(feats, np.log(pmag))


# ── Baseline ──────────────────────────────────────────────────────────────────

def hull_guesses(imgs):
    """(N, 3) existing hull guess with the power-law |p| (pz ≥ 0); NaN rows where the hull fails."""
    out = np.full((len(imgs), 3), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for n, img in enumerate(imgs):
            g = convex_hull_initial_guess(img, n_tracks=1, use_pmag_estimate=True, particle=PARTICLE)
            if g is not None:
                out[n] = g[0]
    return out


# ── Reporting ─────────────────────────────────────────────────────────────────

def summarize_angle(name, err):
    err = err[np.isfinite(err)]
    print(f"   {name:<34} median {np.median(err):6.2f}°  68% {np.percentile(err, 68):6.2f}°  "
          f"90% {np.percentile(err, 90):6.2f}°  <5° {np.mean(err < 5):6.1%}  <15° {np.mean(err < 15):6.1%}")


def summarize_ratio(name, pred, true):
    ok = np.isfinite(pred)
    r = pred[ok] / true[ok]
    lo, hi = np.percentile(r, [16, 84])
    print(f"   {name:<34} median ratio {np.median(r):5.3f}  median|r−1| {np.median(np.abs(r - 1)):5.3f}  "
          f"16–84% [{lo:5.3f}, {hi:5.3f}]  std(log r) {np.log(r).std():5.3f}")


def cdf(ax, err, color, label):
    e = np.sort(err[np.isfinite(err)])
    ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=color, lw=2, label=label)


def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_examples(imgs, moms, g_new, hull, c, path, n=12, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), n, replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for ax, i in zip(axes.flat, idx):
        img = np.where(imgs[i] > 0, imgs[i], np.nan)
        ax.imshow(img, origin='upper', cmap='viridis', norm=LogNorm(vmin=5e-3, vmax=max(np.nanmax(img), 0.02)))
        ax.add_patch(plt.Circle((VERTEX, VERTEX), c['R_dir'], fill=False, color='w', lw=0.8, ls='--'))
        L = 14

        def arrow(v, color, label, lw=2):
            v = np.asarray(v, float)
            if not np.all(np.isfinite(v)) or not np.any(v):
                return
            v = v / np.linalg.norm(v) * L
            # v = (Δrow, Δcol); imshow axes are (x=col, y=row)
            ax.annotate('', xy=(VERTEX + v[1], VERTEX + v[0]), xytext=(VERTEX, VERTEX),
                        arrowprops=dict(arrowstyle='->', color=color, lw=lw))
            ax.plot([], [], color=color, lw=lw, label=label)

        arrow(moms[i, :2], 'w', 'truth', lw=2.5)
        arrow(g_new[i], C_NEW, 'centroid')
        arrow(hull[i, :2], C_HULL, 'hull')
        p = moms[i]
        ax.set_title(f"|p|={np.linalg.norm(p):.0f}  sinθ={np.hypot(p[0], p[1]) / np.linalg.norm(p):.2f}\n"
                     f"err: centroid {angle_deg(g_new[i:i+1], p[None, :2])[0]:.1f}°, "
                     f"hull {angle_deg(hull[i:i+1, :2], p[None, :2])[0]:.1f}°", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    axes.flat[0].legend(loc='lower left', fontsize=8, facecolor='0.3', labelcolor='w', framealpha=0.8)
    fig.suptitle(f"{PARTICLE.capitalize()} xy images (test set), arrows from the vertex; dashed circle = R_dir = {c['R_dir']} px")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_direction(err_hull, err_new, s_true, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    cdf(a1, err_hull, C_HULL, 'convex hull (current)')
    cdf(a1, err_new, C_NEW, 'vertex centroid (new)')
    a1.set_xscale('log'); a1.set_xlim(0.1, 180)
    a1.set_xlabel('xy direction error (deg)'); a1.set_ylabel('fraction of events ≤ error')
    a1.legend(frameon=False); style(a1)

    bins = np.linspace(0, 1, 11)
    mid = 0.5 * (bins[1:] + bins[:-1])
    for err, col, lab in [(err_hull, C_HULL, 'convex hull'), (err_new, C_NEW, 'vertex centroid')]:
        med = [np.nanmedian(err[(s_true >= lo) & (s_true < hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
        q90 = [np.nanpercentile(err[(s_true >= lo) & (s_true < hi)], 90) for lo, hi in zip(bins[:-1], bins[1:])]
        a2.plot(mid, med, 'o-', color=col, lw=2, ms=6, label=f'{lab} median')
        a2.plot(mid, q90, 'o--', color=col, lw=1.2, ms=4, alpha=0.7, label=f'{lab} 90th pct')
    a2.set_yscale('log')
    a2.set_xlabel('true sinθ = |pT| / |p|'); a2.set_ylabel('xy direction error (deg)')
    a2.legend(frameon=False, fontsize=8); style(a2)
    fig.suptitle('In-plane direction guess (test set)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sin(s_hat, s_true, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    h = ax.hist2d(s_true, s_hat, bins=40, range=[[0, 1], [0, 1]], cmap='Blues', norm=LogNorm())
    fig.colorbar(h[3], ax=ax, label='events')
    ax.plot([0, 1], [0, 1], color=C_TRUTH, lw=1, ls='--')
    ax.set_xlabel('true sinθ (xy view)'); ax.set_ylabel('estimated sinθ')
    ax.set_title(f'sinθ from near-vertex energy density\nmedian |err| {np.median(np.abs(s_hat - s_true)):.3f}')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pmag(pmag, preds, path):
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.6), squeeze=False)
    for ax, (name, pred) in zip(axes[0], preds.items()):
        ok = np.isfinite(pred)
        ax.hist2d(pmag[ok], pred[ok], bins=45, range=[[0, 115], [0, 115]], cmap='Blues', norm=LogNorm())
        ax.plot([0, 115], [0, 115], color=C_TRUTH, lw=1, ls='--')
        for v in (PMAG_MIN, PMAG_MAX):
            ax.axhline(v, color='0.5', lw=0.8, ls=':')
        r = pred[ok] / pmag[ok]
        ax.set_title(f'{name}\nmedian |ratio−1| {np.median(np.abs(r - 1)):.3f}, std(log) {np.log(r).std():.3f}',
                     fontsize=10)
        ax.set_xlabel('true |p| (MeV/c)'); ax.set_ylabel('guess |p| (MeV/c)')
    fig.suptitle('|p| guess (test set)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_3d(err_hull_fold, err_new_fold, err_dual, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    cdf(ax, err_hull_fold, C_HULL, 'hull + power-law |p|, xy only (pz sign folded)')
    cdf(ax, err_new_fold, C_NEW, 'centroid + sinθ, xy only (pz sign folded)')
    cdf(ax, err_dual, C_ALT, 'centroid + sinθ, xy + xz views')
    ax.set_xscale('log'); ax.set_xlim(0.3, 180)
    ax.set_xlabel('3D direction error (deg)'); ax.set_ylabel('fraction of events ≤ error')
    ax.legend(frameon=False, fontsize=8); style(ax)
    ax.set_title('3D direction guess (test set)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fit_batches', type=int, nargs=2, default=[0, 40], help='[start, stop) batch indices')
    ap.add_argument('--test_batches', type=int, nargs=2, default=[100, 140], help='[start, stop) batch indices')
    ap.add_argument('--no_hull', action='store_true', help='skip the (slower, per-event) hull baseline')
    ap.add_argument('--particle', default='electron', choices=list(SETTINGS))
    args = ap.parse_args()

    global PARTICLE, DATA_DIR, OUT_DIR, PMAG_MIN, PMAG_MAX
    PARTICLE = args.particle
    data_sub, OUT_DIR, (PMAG_MIN, PMAG_MAX), radii = SETTINGS[PARTICLE]
    DATA_DIR = os.path.join(DATA_ROOT, data_sub)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"{PARTICLE}: {DATA_DIR} -> {OUT_DIR}")

    imgs_f, xz_f, moms_f = load(*args.fit_batches)
    imgs_t, xz_t, moms_t = load(*args.test_batches)
    print(f"FIT  {len(imgs_f)} events (batches {args.fit_batches[0]}–{args.fit_batches[1] - 1})")
    print(f"TEST {len(imgs_t)} events (batches {args.test_batches[0]}–{args.test_batches[1] - 1})\n")

    # ── tune on FIT ──
    R_dir, thr_dir = tune_direction(imgs_f, moms_f, radii)
    R_sin, k_sin = tune_sin(imgs_f, moms_f)
    s_hat_f = sin_estimate(imgs_f, R_sin, k_sin)
    feats_f = pmag_features(imgs_f, s_hat_f)
    pmag_f = np.linalg.norm(moms_f, axis=1)
    coef = fit_pmag(feats_f, pmag_f)
    pl_a, pl_b = fit_powerlaw_median(imgs_f.sum((1, 2)), pmag_f)
    gbr = fit_gbr(feats_f, pmag_f)

    c = dict(vertex=VERTEX, R_dir=R_dir, thr_dir=thr_dir, R_sin=R_sin, k_sin=k_sin,
             pmag_coef=coef.tolist(), pmag_features=PMAG_FEATURE_NAMES, edge_r=EDGE_R,
             pmag_pl_scale=pl_a, pmag_pl_exponent=pl_b,
             pmag_clip=[PMAG_MIN, PMAG_MAX], fit_batches=args.fit_batches, particle=PARTICLE)
    with open(os.path.join(OUT_DIR, f'{PARTICLE}_guess_constants.json'), 'w') as f:
        json.dump(c, f, indent=2)

    # ── evaluate on TEST ──
    pmag_t = np.linalg.norm(moms_t, axis=1)
    pt_t = np.hypot(moms_t[:, 0], moms_t[:, 1])
    s_true = pt_t / pmag_t

    g_xy = centroid_dir(imgs_t, R_dir, thr_dir)
    d_xy = g_xy / (np.linalg.norm(g_xy, axis=1, keepdims=True) + 1e-12)
    s_xy = sin_estimate(imgs_t, R_sin, k_sin)
    feats_t = pmag_features(imgs_t, s_xy)
    pm_lin = predict_pmag_linear(feats_t, coef)
    pm_pl_raw = np.array([image_pmag_estimate(img, PARTICLE) for img in imgs_t])
    pm_pl = np.clip(pm_pl_raw, PMAG_MIN, PMAG_MAX)
    pm_pl_med = np.clip(pl_a * imgs_t.sum((1, 2)) ** pl_b, PMAG_MIN, PMAG_MAX)

    # Single view: pz ≥ 0, so compare to the truth with |pz| (the sign is not observable).
    u_single = np.column_stack([s_xy * d_xy[:, 0], s_xy * d_xy[:, 1], np.sqrt(1 - s_xy**2)])
    p_single = pm_lin[:, None] * u_single
    moms_fold = moms_t * np.array([1, 1, 0]) + np.abs(moms_t) * np.array([0, 0, 1])

    # Two views.
    g_xz = centroid_dir(xz_t, R_dir, thr_dir)
    d_xz = g_xz / (np.linalg.norm(g_xz, axis=1, keepdims=True) + 1e-12)
    s_xz = sin_estimate(xz_t, R_sin, k_sin)
    u_dual = combine_views(d_xy, s_xy, d_xz, s_xz)

    hull = hull_guesses(imgs_t) if not args.no_hull else np.full((len(imgs_t), 3), np.nan)

    print("=" * 110)
    print(f"TEST set results ({len(imgs_t)} events)")
    print("xy direction error:")
    if not args.no_hull:
        print(f"   (hull failed on {np.isnan(hull[:, 0]).mean():.1%} of events)")
        summarize_angle('convex hull (current)', angle_deg(hull[:, :2], moms_t[:, :2]))
    summarize_angle('vertex centroid (new)', angle_deg(g_xy, moms_t[:, :2]))
    for lo in (0.3, 0.5):
        m = s_true > lo
        summarize_angle(f'  new, events with sinθ > {lo}', angle_deg(g_xy[m], moms_t[m, :2]))

    print("3D direction error:")
    if not args.no_hull:
        hull_fold = hull.copy(); hull_fold[:, 2] = np.abs(hull_fold[:, 2])
        summarize_angle('hull + power-law |p| (pz folded)', angle_deg(hull_fold, moms_fold))
    summarize_angle('centroid + sinθ, xy (pz folded)', angle_deg(u_single, moms_fold))
    summarize_angle('centroid + sinθ, xy + xz', angle_deg(u_dual, moms_t))

    print("sinθ (xy view):")
    print(f"   median |sin_hat − sin| {np.median(np.abs(s_xy - s_true)):.3f}, "
          f"corr {np.corrcoef(s_xy, s_true)[0, 1]:.3f}")

    print("|p| (guess / truth):")
    print(f"   (all guesses clipped to the dataset domain [{PMAG_MIN}, {PMAG_MAX}] MeV/c; unclipped, the current "
          f"power law falls outside it for {np.mean((pm_pl_raw < PMAG_MIN) | (pm_pl_raw > PMAG_MAX)):.1%} of events, "
          f"max {pm_pl_raw.max():.0f})")
    summarize_ratio('power law, LS fit (current)', pm_pl, pmag_t)
    summarize_ratio('power law, median fit (shifted)', pm_pl_med, pmag_t)
    summarize_ratio('log-linear, 6 features (new)', pm_lin, pmag_t)
    preds = {'power law, LS fit (current)': pm_pl, 'power law, median fit (shifted)': pm_pl_med,
             'log-linear, 6 features (new)': pm_lin}
    if gbr is not None:
        pm_gbr = np.clip(np.exp(gbr.predict(feats_t)), PMAG_MIN, PMAG_MAX)
        summarize_ratio('gradient boosted, same features', pm_gbr, pmag_t)
        preds['gradient boosted (ceiling)'] = pm_gbr

    print("|pT| (guess / truth):")
    if not args.no_hull:
        summarize_ratio('hull tip length × hull_scale', np.hypot(hull[:, 0], hull[:, 1]), pt_t)
    summarize_ratio('|p| × sinθ (new)', np.hypot(p_single[:, 0], p_single[:, 1]), pt_t)

    # Sanity: the per-event function agrees with the vectorised path.
    chk = electron_initial_guess(imgs_t[0], c)
    assert np.allclose(chk, p_single[0], rtol=1e-4, atol=1e-4), (chk, p_single[0])

    # ── plots ──
    out = lambda n: os.path.join(OUT_DIR, n)  # noqa: E731
    plot_examples(imgs_t, moms_t, g_xy, hull, c, out(f'plot_{PARTICLE}_guess_examples.png'))
    if not args.no_hull:
        plot_direction(angle_deg(hull[:, :2], moms_t[:, :2]), angle_deg(g_xy, moms_t[:, :2]), s_true,
                       out('plot_direction_error.png'))
        plot_3d(angle_deg(hull_fold, moms_fold), angle_deg(u_single, moms_fold), angle_deg(u_dual, moms_t),
                out('plot_3d_angle_error.png'))
    plot_sin(s_xy, s_true, out('plot_sintheta_guess.png'))
    plot_pmag(pmag_t, preds, out('plot_pmag_guess.png'))
    print(f"\nWrote plots and {PARTICLE}_guess_constants.json to {OUT_DIR}")


if __name__ == '__main__':
    main()
