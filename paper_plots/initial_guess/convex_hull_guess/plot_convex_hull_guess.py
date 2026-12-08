#!/usr/bin/env python3
"""
plot_convex_hull_guess.py

Convex-hull initial guess for two-track (px, py) reconstruction.

For each event in angle_pairs_val.npy:
  1. Threshold and collect lit pixels from the sum_image (both tracks overlaid)
  2. Compute the convex hull of those pixels
  3. Find the maximum-area inscribed triangle → vertex + two track tips
  4. Identify the interaction vertex as the triangle corner closest to (32, 32)
  5. Estimate track directions using the empirically-verified mapping:
         px  ∝  Δrow  (tip_row  − vertex_row)
         py  ∝  Δcol  (tip_col  − vertex_col)
  6. Scale pixel distances to MeV with a median calibration factor computed
     from the individual-track images in the same dataset
  7. Evaluate guesses vs truth and save diagnostic plots

Outputs (written to the same directory as this script):
  plot_convex_hull_examples.png  — image grid with hull / triangle overlays
  plot_ang_error_vs_sep.png      — angular error vs track separation angle
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_PATH  = '/n/home11/zimani/inference_loop/angle_test/angle_pairs_val.npy'
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))

BACKGROUND_THR = 0.05          # same threshold as single_proton64_analysis
IMAGE_CENTER   = np.array([32.0, 32.0])   # (col, row) of detector centre
ARROW_LENGTH   = 8             # pixels for direction arrows in example plot


# ── Geometry ──────────────────────────────────────────────────────────────────

def max_area_triangle(pts):
    """
    O(n³) search for the inscribed triangle with the largest area.
    Fine for convex-hull vertex counts (typically 5–30 points).
    Returns (i, j, k) indices into pts.
    """
    n = len(pts)
    best, best_area = (0, 1, 2), -1.0
    for i in range(n):
        for j in range(i + 1, n):
            ab = pts[j] - pts[i]
            for k in range(j + 1, n):
                ac = pts[k] - pts[i]
                area = abs(ab[0] * ac[1] - ab[1] * ac[0])
                if area > best_area:
                    best_area = area
                    best = (i, j, k)
    return best, best_area * 0.5


def hull_guess(img, momentum_scale):
    """
    Estimate two-track (px, py) from the convex hull of a sum image.

    Parameters
    ----------
    img : (64, 64) float32 array  —  sum_image for the event
    momentum_scale : float         —  MeV per pixel (from calibration)

    Returns
    -------
    dict with keys:
        vertex, tip1, tip2   : (col, row) pixel coords  (float)
        dir1, dir2           : pixel direction vectors (dcol, drow) from vertex to tip
        guess1, guess2       : (px, py) arrays in MeV
        hull_verts           : convex-hull vertex coords (col, row)
        triangle             : the three triangle corners (col, row)
    Returns None on failure (too few pixels, degenerate hull, etc.).
    """
    img_thr = img.copy()
    img_thr[img_thr < BACKGROUND_THR] = 0.0

    ys, xs = np.where(img_thr > 0)
    if len(xs) < 4:
        return None

    pts = np.column_stack([xs.astype(float), ys.astype(float)])   # (col, row)

    try:
        hull = ConvexHull(pts)
    except Exception:
        return None

    hverts = pts[hull.vertices]   # shape (M, 2)

    if len(hverts) < 3:
        return None

    (i, j, k), _ = max_area_triangle(hverts)
    triangle = hverts[[i, j, k]]   # (3, 2) array of (col, row)

    # The corner closest to the image centre is the interaction vertex
    dists_to_centre = np.linalg.norm(triangle - IMAGE_CENTER, axis=1)
    v_idx  = int(np.argmin(dists_to_centre))
    t1_idx = (v_idx + 1) % 3
    t2_idx = (v_idx + 2) % 3

    vertex = triangle[v_idx]
    tip1   = triangle[t1_idx]
    tip2   = triangle[t2_idx]

    # Direction in (dcol, drow); mapping: px = drow * scale, py = dcol * scale
    dir1 = tip1 - vertex
    dir2 = tip2 - vertex

    guess1 = np.array([dir1[1] * momentum_scale, dir1[0] * momentum_scale])   # (px, py)
    guess2 = np.array([dir2[1] * momentum_scale, dir2[0] * momentum_scale])

    return dict(
        vertex=vertex, tip1=tip1, tip2=tip2,
        dir1=dir1, dir2=dir2,
        guess1=guess1, guess2=guess2,
        hull_verts=hverts, triangle=triangle,
    )


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate_scale(data):
    """
    Compute the median momentum-scale (MeV/pixel) from individual track images.

    For each single track:
      1. Convex hull → max-area triangle → vertex + tip
      2. scale = pt_true / |tip − vertex|_pixel
    """
    scales = []
    for ev in data:
        for tk in ('event1', 'event2'):
            img = ev[tk]['image'].copy()
            img[img < BACKGROUND_THR] = 0.0
            mom = ev[tk]['momentum'].astype(float)
            px, py = mom[0], mom[1]
            pt = np.sqrt(px**2 + py**2)
            if pt < 10.0:
                continue

            ys, xs = np.where(img > 0)
            if len(xs) < 4:
                continue

            pts = np.column_stack([xs.astype(float), ys.astype(float)])
            try:
                hull = ConvexHull(pts)
            except Exception:
                continue

            hv = pts[hull.vertices]
            if len(hv) < 3:
                continue

            (i, j, k), _ = max_area_triangle(hv)
            tri = hv[[i, j, k]]
            vi = int(np.argmin(np.linalg.norm(tri - IMAGE_CENTER, axis=1)))
            others = [(vi + 1) % 3, (vi + 2) % 3]
            # Use the tip farthest from vertex for the scale estimate
            ti = max(others, key=lambda l: np.linalg.norm(tri[l] - tri[vi]))

            plen = np.linalg.norm(tri[ti] - tri[vi])
            if plen < 1.0:
                continue
            scales.append(pt / plen)

    return float(np.median(scales)), np.array(scales)


# ── Evaluation helpers ────────────────────────────────────────────────────────

def angular_error_deg(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def best_assignment(g1, g2, t1, t2):
    """
    Return (ae1, ae2, me1, me2, matched_g1, matched_t1, matched_g2, matched_t2)
    for the assignment that minimises total angular error.
    Tries both (g1↔t1, g2↔t2) and (g1↔t2, g2↔t1).
    """
    def errs(ga, gb, ta, tb):
        ae = angular_error_deg(ga, ta), angular_error_deg(gb, tb)
        me = abs(np.linalg.norm(ga) - np.linalg.norm(ta)), \
             abs(np.linalg.norm(gb) - np.linalg.norm(tb))
        return ae, me

    ae12, me12 = errs(g1, g2, t1, t2)
    ae21, me21 = errs(g1, g2, t2, t1)

    if sum(ae12) <= sum(ae21):
        return ae12[0], ae12[1], me12[0], me12[1], g1, t1, g2, t2
    else:
        return ae21[0], ae21[1], me21[0], me21[1], g1, t2, g2, t1


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _arrow(ax, origin, dcol, drow, color, ls='-', lw=1.5, length=ARROW_LENGTH):
    """Draw an arrow on ax from origin (col, row) scaled to `length` pixels."""
    mag = np.sqrt(dcol**2 + drow**2)
    if mag < 1e-6:
        return
    sc = length / mag
    ax.annotate(
        '', xy=(origin[0] + dcol * sc, origin[1] + drow * sc),
        xytext=(origin[0], origin[1]),
        arrowprops=dict(color=color, width=lw, headwidth=5, headlength=4,
                        linestyle=ls, alpha=0.9),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    print(f"Loaded {len(data)} events")

    # --- calibrate scale on individual track images --------------------------
    print("Calibrating momentum scale on individual tracks ...")
    momentum_scale, all_scales = calibrate_scale(data)
    print(f"  median scale = {momentum_scale:.2f} MeV/pixel  "
          f"(std = {all_scales.std():.2f},  N = {len(all_scales)})")

    # --- run hull guess on every event ---------------------------------------
    records = []
    n_failed = 0

    for i, ev in enumerate(data):
        t1 = ev['event1']['momentum'][:2].astype(float)
        t2 = ev['event2']['momentum'][:2].astype(float)
        sep = float(ev['separation'])

        res = hull_guess(ev['sum_image'], momentum_scale)
        if res is None:
            n_failed += 1
            continue

        ae1, ae2, me1, me2, mg1, mt1, mg2, mt2 = best_assignment(
            res['guess1'], res['guess2'], t1, t2
        )
        records.append(dict(
            idx=i, sep=sep,
            ae1=ae1, ae2=ae2, me1=me1, me2=me2,
            matched_g1=mg1, matched_t1=mt1,
            matched_g2=mg2, matched_t2=mt2,
            result=res, truth1=t1, truth2=t2,
        ))

    print(f"\nEvents processed: {len(records)} / {len(data)}  (failed: {n_failed})")

    ang_all = np.array([v for r in records for v in (r['ae1'], r['ae2'])])
    mag_all = np.array([v for r in records for v in (r['me1'], r['me2'])])

    print(f"\nAngular error  (per track):")
    print(f"  mean   = {np.nanmean(ang_all):.1f}°")
    print(f"  median = {np.nanmedian(ang_all):.1f}°")
    print(f"  p90    = {np.nanpercentile(ang_all, 90):.1f}°")

    print(f"\nMomentum-magnitude error  (per track):")
    print(f"  mean   = {np.nanmean(mag_all):.1f} MeV")
    print(f"  median = {np.nanmedian(mag_all):.1f} MeV")
    print(f"  p90    = {np.nanpercentile(mag_all, 90):.1f} MeV")

    # ── Plot 1: angular error vs separation angle ─────────────────────────────
    seps     = np.array([r['sep'] for r in records])
    ang_mean = np.array([(r['ae1'] + r['ae2']) / 2.0 for r in records])

    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(seps, ang_mean, s=14, alpha=0.7, c=ang_mean, cmap='plasma', vmin=0, vmax=90)
    plt.colorbar(sc, ax=ax, label='Mean angular error (°)')
    ax.set_xlabel('Track separation angle (°)')
    ax.set_ylabel('Mean angular error of guess (°)')
    ax.set_title('Convex-hull initial guess: angular error vs track separation')
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    out1 = os.path.join(OUT_DIR, 'plot_ang_error_vs_sep.png')
    plt.savefig(out1, dpi=130)
    plt.close()
    print(f"\nSaved → {out1}")

    # ── Plot 2: example events ────────────────────────────────────────────────
    n_show = 20
    step   = max(1, len(records) // n_show)
    examples = records[::step][:n_show]

    ncols = 5
    nrows = (len(examples) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.2))
    axes = np.array(axes).flatten()

    for ax_idx, rec in enumerate(examples):
        ax   = axes[ax_idx]
        ev   = data[rec['idx']]
        img  = ev['sum_image']
        res  = rec['result']
        v    = res['vertex']     # (col, row)

        ax.imshow(img, origin='lower', cmap='hot', interpolation='nearest')

        # Convex hull outline (ordered)
        hv = res['hull_verts']
        hull_closed = np.vstack([hv, hv[0]])
        ax.plot(hull_closed[:, 0], hull_closed[:, 1],
                color='deepskyblue', lw=0.8, alpha=0.8)

        # Max-area triangle
        tri = res['triangle']
        tri_closed = np.vstack([tri, tri[0]])
        ax.plot(tri_closed[:, 0], tri_closed[:, 1],
                color='cyan', lw=1.0, ls='--', alpha=0.9)

        # Vertex + tips
        ax.plot(v[0], v[1], 'yo', ms=5, zorder=5)
        ax.plot(res['tip1'][0], res['tip1'][1], 'ro', ms=4, zorder=5)
        ax.plot(res['tip2'][0], res['tip2'][1], 'go', ms=4, zorder=5)

        # Guess arrows (red = track 1 guess, green = track 2 guess)
        scale = momentum_scale
        _arrow(ax, v, res['dir1'][0], res['dir1'][1], color='red')
        _arrow(ax, v, res['dir2'][0], res['dir2'][1], color='lime')

        # Truth arrows (orange = truth 1, cyan = truth 2)
        # Convert (px, py) → (dcol, drow): dcol=py, drow=px
        t1, t2 = rec['truth1'], rec['truth2']
        _arrow(ax, v, t1[1] / scale, t1[0] / scale, color='orange', ls='dashed')
        _arrow(ax, v, t2[1] / scale, t2[0] / scale, color='cyan',   ls='dashed')

        ae = (rec['ae1'] + rec['ae2']) / 2.0
        ax.set_title(f"sep={rec['sep']:.1f}°  ae={ae:.1f}°", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])

    for ax in axes[len(examples):]:
        ax.set_visible(False)

    fig.suptitle(
        'Convex-hull guess  |  red/lime = guess tracks  |  orange/cyan = truth\n'
        'yellow = vertex,  blue = hull,  dashed cyan = max-area triangle',
        fontsize=8,
    )
    plt.tight_layout()
    out2 = os.path.join(OUT_DIR, 'plot_convex_hull_examples.png')
    plt.savefig(out2, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"Saved → {out2}")

    # ── Plot 3: guess vs truth for px and py ─────────────────────────────────
    # Collect matched (guess, truth) pairs for every track in the dataset
    px_guess = np.array([r['matched_g1'][0] for r in records] +
                        [r['matched_g2'][0] for r in records])
    py_guess = np.array([r['matched_g1'][1] for r in records] +
                        [r['matched_g2'][1] for r in records])
    px_true  = np.array([r['matched_t1'][0] for r in records] +
                        [r['matched_t2'][0] for r in records])
    py_true  = np.array([r['matched_t1'][1] for r in records] +
                        [r['matched_t2'][1] for r in records])

    lim = max(np.abs(np.concatenate([px_guess, py_guess, px_true, py_true])).max(), 1)
    lim = lim * 1.05

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, g, t, label in zip(
        axes,
        [px_guess, py_guess],
        [px_true,  py_true],
        ['px', 'py'],
    ):
        ax.scatter(t, g, s=8, alpha=0.5, color='steelblue', rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], 'r--', lw=1.2, label='y = x')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel(f'True {label} (MeV)')
        ax.set_ylabel(f'Hull guess {label} (MeV)')
        ax.set_title(f'{label}: guess vs truth')
        # ax.legend(fontsize=8)

        resid = g - t
        # ax.text(0.04, 0.96,
        #         f'bias = {resid.mean():+.1f} MeV\nRMS  = {resid.std():.1f} MeV',
        #         transform=ax.transAxes, va='top', fontsize=8,
        #         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    fig.suptitle('Convex-hull guess vs truth (both tracks)',
                 fontsize=11)
    plt.tight_layout()
    out3 = os.path.join(OUT_DIR, 'plot_px_py_guess_vs_truth.png')
    plt.savefig(out3, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"Saved → {out3}")


if __name__ == '__main__':
    main()
