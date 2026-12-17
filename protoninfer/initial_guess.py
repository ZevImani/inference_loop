"""Initial momentum guesses: convex-hull direction, |p| from deposited energy, vertex-anchored
centroid (electrons), or random."""
import numpy as np
from scipy.spatial import ConvexHull

from .particles import PARTICLES, get_particle

# ── Convex-hull initial guess ──────────────────────────────────────────────────

_HULL_IMAGE_CENTER   = np.array([32.0, 32.0])

# Proton values, kept for older scripts that import them; the per-particle
# values (and their calibration notes) are in particles.py.
_HULL_BACKGROUND_THR = PARTICLES['proton'].hull_threshold
_HULL_DEFAULT_SCALE  = PARTICLES['proton'].hull_scale
_PMAG_PL_SCALE       = PARTICLES['proton'].pmag_pl_scale
_PMAG_PL_EXPONENT    = PARTICLES['proton'].pmag_pl_exponent


def _max_area_triangle(pts):
    """O(n³) largest inscribed triangle among convex-hull vertices (typically 5–30)."""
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


def _hull_guess_pixels(img, momentum_scale, threshold=_HULL_BACKGROUND_THR):
    """
    Extract two-track (px, py) guesses from the convex hull of a detector image.

    Algorithm:
      1. Threshold lit pixels and compute convex hull.
      2. Find the max-area inscribed triangle → vertex + two track tips.
      3. Corner closest to image centre is the interaction vertex.
      4. Pixel directions map to momentum:  px = Δrow * scale,  py = Δcol * scale.

    Returns a dict with keys guess1, guess2 (MeV arrays), dir1, dir2, vertex,
    or None on failure (too few pixels, degenerate hull, etc.).
    """
    img_thr = np.array(img, dtype=np.float64)
    img_thr[img_thr < threshold] = 0.0

    ys, xs = np.where(img_thr > 0)
    if len(xs) < 4:
        return None

    pts = np.column_stack([xs.astype(float), ys.astype(float)])   # (col, row)

    try:
        hull = ConvexHull(pts)
    except Exception:
        return None

    hverts = pts[hull.vertices]
    if len(hverts) < 3:
        return None

    (i, j, k), _ = _max_area_triangle(hverts)
    triangle = hverts[[i, j, k]]

    dists  = np.linalg.norm(triangle - _HULL_IMAGE_CENTER, axis=1)
    v_idx  = int(np.argmin(dists))
    t1_idx = (v_idx + 1) % 3
    t2_idx = (v_idx + 2) % 3

    vertex = triangle[v_idx]
    dir1   = triangle[t1_idx] - vertex   # (dcol, drow)
    dir2   = triangle[t2_idx] - vertex

    # px ∝ Δrow, py ∝ Δcol  (empirically verified mapping from calibration)
    guess1 = np.array([dir1[1] * momentum_scale, dir1[0] * momentum_scale])
    guess2 = np.array([dir2[1] * momentum_scale, dir2[0] * momentum_scale])

    return dict(guess1=guess1, guess2=guess2, dir1=dir1, dir2=dir2, vertex=vertex)


def image_pmag_estimate(img, particle='proton'):
    """
    Estimate |p| from total above-threshold pixel sum via a power-law calibration.

    Uses |p| = pmag_pl_scale * pixel_sum ** pmag_pl_exponent with the particle's
    constants (particles.py), fitted by log-log regression on its validation set.
    For protons the exponent (~0.52) accounts for the nonlinear Bethe-Bloch
    range-momentum relationship; this reduces std(ratio) from ~0.09 (linear) to
    ~0.006 on the validation set.

    Parameters
    ----------
    img      : (H, W) array-like
    particle : str or Particle

    Returns
    -------
    float — estimated |p| in MeV
    """
    if hasattr(img, 'cpu'):
        img = img.detach().cpu().numpy()
    img = np.asarray(img, dtype=np.float32)
    particle = get_particle(particle)
    pixel_sum = float(img[img > particle.hull_threshold].sum())
    return particle.pmag_pl_scale * pixel_sum ** particle.pmag_pl_exponent


def convex_hull_initial_guess(img, n_tracks=1, momentum_scale=None, pz_init=0.0,
                               use_pmag_estimate=False, particle='proton'):
    """
    Estimate initial momentum guess(es) from a detector image using convex hull.

    For single-track, returns the direction of the dominant (longer) track tip.
    For two-track, calls the hull algorithm on the combined sum image and returns
    both track directions.

    When use_pmag_estimate=True, image_pmag_estimate() is used to set |p| from
    total energy deposition via a power-law calibration.  The hull-derived (px, py)
    direction is preserved; pz is set to sqrt(max(|p|^2 - px^2 - py^2, 0)), giving
    a non-zero starting pz when the energy estimate implies |p| > |pt|.
    pz_init is ignored when use_pmag_estimate=True.

    Parameters
    ----------
    img               : (H, W) array-like  — detector image (sum image for 2-track)
    n_tracks          : int  — 1 or 2
    momentum_scale    : float or None  — MeV/pixel; defaults to the particle's hull_scale
    pz_init           : float  — initial pz in MeV when use_pmag_estimate=False (default 0)
    use_pmag_estimate : bool   — use power-law |p| estimator (default False)
    particle          : str or Particle — sets the hull threshold, scale and |p| calibration

    Returns
    -------
    List of n_tracks (px, py, pz) tuples, or None if hull construction fails
    (caller should fall back to random initialisation).
    """
    particle = get_particle(particle)
    if n_tracks not in (1, 2):
        # The hull's inscribed triangle has two tips, so a third track would be silently dropped
        # (run_inference sizes the fit from the guess). Fail loudly instead (2026-12-13).
        raise ValueError(f"convex_hull_initial_guess gives 1 or 2 tracks, not {n_tracks}; "
                         "use init.method=random for more")
    if momentum_scale is None:
        momentum_scale = particle.hull_scale

    if hasattr(img, 'cpu'):
        img = img.detach().cpu().numpy()
    img = np.asarray(img, dtype=np.float32)

    result = _hull_guess_pixels(img, momentum_scale, particle.hull_threshold)
    if result is None:
        return None

    if use_pmag_estimate:
        pmag_est = image_pmag_estimate(img, particle)
        def _pz(px, py):
            return float(np.sqrt(max(pmag_est**2 - float(px)**2 - float(py)**2, 0.0)))
    else:
        def _pz(px, py):
            return float(pz_init)

    if n_tracks == 1:
        d1 = np.linalg.norm(result['dir1'])
        d2 = np.linalg.norm(result['dir2'])
        guess = result['guess1'] if d1 >= d2 else result['guess2']
        return [(float(guess[0]), float(guess[1]), _pz(*guess))]

    g1, g2 = result['guess1'], result['guess2']
    return [
        (float(g1[0]), float(g1[1]), _pz(*g1)),
        (float(g2[0]), float(g2[1]), _pz(*g2)),
    ]


def add_residual_track(target, fitted_img, momenta, particle='proton', ke_range=(50.0, 100.0), r_min=2.0):
    """
    Start for an (n+1)-track fit from a finished n-track fit: its momenta plus one track along the
    energy it leaves unexplained, max(target - fitted_img, 0).

    The new track points along the residual's energy-weighted offset from the vertex (pixels farther than
    r_min px from the image center), in the image plane (pz = 0, like the hull guess). Its |p| comes from
    the residual energy, clipped to ke_range (MeV). With no residual the direction is random (numpy's
    global RNG).

    Returns a list of n+1 (px, py, pz) tuples, the new track last.
    """
    particle = get_particle(particle)
    res = np.clip(np.asarray(target, dtype=np.float64) - np.asarray(fitted_img, dtype=np.float64), 0.0, None)
    drow, dcol = (np.mgrid[0:res.shape[0], 0:res.shape[1]].astype(float)
                  - (np.array(res.shape).reshape(2, 1, 1) - 1) / 2)
    w = res * (np.hypot(drow, dcol) > r_min)
    direction = np.array([(w * drow).sum(), (w * dcol).sum()])   # px ∝ Δrow, py ∝ Δcol, as in the hull guess
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    else:
        phi = np.random.uniform(0.0, 2 * np.pi)
        direction = np.array([np.cos(phi), np.sin(phi)])
    lo, hi = (particle.ke_to_pmag(ke) for ke in ke_range)
    pmag = float(np.clip(image_pmag_estimate(res, particle), lo, hi))
    tracks = [tuple(float(v) for v in m) for m in np.asarray(momenta, dtype=float).reshape(-1, 3)]
    return tracks + [(float(pmag * direction[0]), float(pmag * direction[1]), 0.0)]


# ── Vertex-anchored initial guess (electrons) ──────────────────────────────────

def _vertex_offsets(shape, vertex):
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    drow, dcol = rows - vertex, cols - vertex
    return drow, dcol, np.hypot(drow, dcol)


def _vertex_view(img, vg):
    """
    In-plane unit direction (Δrow, Δcol) and estimated sinθ to the view normal for one view,
    or None if the image is empty.
    """
    drow, dcol, rad = _vertex_offsets(img.shape, vg.vertex)
    lit = img > vg.dir_threshold
    w = img * ((rad < vg.dir_radius) & lit)
    if not w.any():
        w = img * lit                      # nothing near the vertex (rare): whole-image centroid
    g = np.array([(w * drow).sum(), (w * dcol).sum()], dtype=np.float64)
    norm = np.linalg.norm(g)
    if norm == 0:
        return None
    e_near = float(img[rad < vg.sin_radius].sum())
    sin = min(1.0, vg.sin_k * vg.sin_radius / max(e_near, 1e-6))
    return g / norm, sin


def _vertex_pmag(img, sin, vg, particle):
    """
    |p| from a log-linear fit on image features, clipped to the dataset's |p| range.

    Features: total energy, lit-pixel count, energy beyond edge_radius (leakage out of the crop),
    energy within 4 px of the vertex, extent of pixels above 0.05 MeV, and sinθ.
    """
    _, _, rad = _vertex_offsets(img.shape, vg.vertex)
    feats = np.array([
        np.log(img.sum() + 1e-3),
        np.log((img > 0).sum() + 1),
        np.log(img[rad > vg.edge_radius].sum() + 0.1),
        np.log(img[rad < 4].sum() + 0.1),
        np.log((rad[img > 0.05].max() if (img > 0.05).any() else 0.0) + 1),
        sin,
    ])
    c = np.asarray(vg.pmag_coef)
    pmag = float(np.exp(c[0] + feats @ c[1:]))
    lo, hi = (particle.ke_to_pmag(ke) for ke in vg.ke_range)
    return float(np.clip(pmag, lo, hi))


def vertex_initial_guess(img, xz_img=None, particle='electron'):
    """
    Single-particle (px, py, pz) guess for a particle that starts at a known vertex.

    The first few pixels of the track point along the initial direction, so:
      direction : energy-weighted centroid of the pixels near the vertex (px ∝ Δrow, py ∝ Δcol);
      sinθ      : from the energy within sin_radius of the vertex, since a track at angle θ to
                  the view normal deposits dE/dx / sinθ per pixel of projected length;
      |p|       : log-linear fit on image features (_vertex_pmag), clipped to the dataset range.
    With the xy view alone pz = +|p| cosθ (its sign is not observable). With xz_img as well,
    each view gives its projection of the direction (the xz view has px ∝ Δrow, pz ∝ Δcol),
    and the two are combined, so the sign of pz is known.

    Parameters
    ----------
    img      : (H, W) array-like — xy image
    xz_img   : (H, W) array-like or None — xz image of the same particle
    particle : str or Particle — must have vertex_guess constants (particles.py)

    Returns
    -------
    List with one (px, py, pz) tuple (the same shape as convex_hull_initial_guess), or None if
    the image is empty (caller should fall back to random initialisation).
    """
    particle = get_particle(particle)
    vg = particle.vertex_guess
    if vg is None:
        raise ValueError(f"init.method=vertex: no vertex_guess constants for particle {particle.name!r}")

    def as_np(x):
        if hasattr(x, 'cpu'):
            x = x.detach().cpu().numpy()
        return np.asarray(x, dtype=np.float32)

    img = as_np(img)
    xy = _vertex_view(img, vg)
    if xy is None:
        return None
    d_xy, s_xy = xy
    pmag = _vertex_pmag(img, s_xy, vg, particle)

    if xz_img is None:
        u = np.array([s_xy * d_xy[0], s_xy * d_xy[1], np.sqrt(max(1.0 - s_xy**2, 0.0))])
    else:
        xz = _vertex_view(as_np(xz_img), vg)
        if xz is None:
            return None
        d_xz, s_xz = xz
        # Each view sees the direction's projection, of length s, so ux appears in both.
        u = np.array([0.5 * (s_xy * d_xy[0] + s_xz * d_xz[0]), s_xy * d_xy[1], s_xz * d_xz[1]])
    u /= np.linalg.norm(u)
    return [tuple(float(v) for v in pmag * u)]


# ── Proton + electron from a common vertex (init.method=pe) ────────────────────

# Pixels above this (MeV) are taken as proton: on val, they hold 86% of a proton's energy and ~0% of
# an electron's (an electron MIP pixel is ~0.6 MeV).
PE_PROTON_THRESHOLD = 1.5
_PE_PROTON_EDEP_FRAC = 0.86   # median fraction of proton edep above PE_PROTON_THRESHOLD (val, 2026-12-08)


def pe_initial_guess(img, proton_threshold=PE_PROTON_THRESHOLD, electron_clip=0.4, electron_extra=2.0):
    """
    [(proton px, py, pz), (electron px, py, pz)] for a p+e image whose particles share the vertex at
    the electron vertex-guess point (31.5, 31.5), or None if either part is empty.

    Proton  : pixels > proton_threshold. Direction = their energy-weighted centroid from the vertex;
              |p| = the proton power law on their sum / 0.86; pT = farthest such pixel × hull_scale
              (capped at |p|), so pz = sqrt(|p|² − pT²).
    Electron: direction = energy-weighted centroid (pixels > 0.05 MeV) of the pixels outside the
              proton mask (dilated by 1 px) within the proton's length + electron_extra px of the
              vertex; sinθ and |p| come from the electron vertex guess on the image clipped at
              electron_clip MeV, which flattens the proton to a MIP-like track.

    On the 128 pe_val overlays (datasets/pe_dataset, 2026-12-08), median xy direction errors are
    proton 1.7° and electron 4.5° (co-linear 6.0°, wide 3.4°; the electron vertex guess on the
    unmasked sum gets 9.8°), and median | |p| ratio − 1 | is 0.06 and 0.26.
    """
    from scipy.ndimage import binary_dilation

    if hasattr(img, 'cpu'):
        img = img.detach().cpu().numpy()
    img = np.asarray(img, dtype=np.float32)
    proton, electron = get_particle('proton'), get_particle('electron')
    drow, dcol, rad = _vertex_offsets(img.shape, electron.vertex_guess.vertex)

    pmask = img > proton_threshold
    if not pmask.any():
        return None
    w = img * pmask
    g = np.array([(w * drow).sum(), (w * dcol).sum()], dtype=np.float64)
    if np.linalg.norm(g) == 0:
        return None
    g /= np.linalg.norm(g)
    p_pmag = proton.pmag_pl_scale * (float(w.sum()) / _PE_PROTON_EDEP_FRAC) ** proton.pmag_pl_exponent
    p_pt = min(float(rad[pmask].max()) * proton.hull_scale, 0.999 * p_pmag)
    p_guess = (float(g[0] * p_pt), float(g[1] * p_pt), float(np.sqrt(p_pmag**2 - p_pt**2)))

    keep = ~binary_dilation(pmask, iterations=1)
    lit = img * keep * (img > electron.vertex_guess.dir_threshold)
    w = lit * (rad < max(electron.vertex_guess.dir_radius, float(rad[pmask].max()) + electron_extra))
    if not w.any():
        w = lit
    g = np.array([(w * drow).sum(), (w * dcol).sum()], dtype=np.float64)
    base = vertex_initial_guess(np.minimum(img, electron_clip), particle=electron)
    if np.linalg.norm(g) == 0 or base is None:
        return None
    g /= np.linalg.norm(g)
    e_pmag = float(np.linalg.norm(base[0]))
    sin = float(np.hypot(base[0][0], base[0][1])) / e_pmag
    e_guess = (float(e_pmag * sin * g[0]), float(e_pmag * sin * g[1]), float(e_pmag * np.sqrt(max(1 - sin**2, 0.0))))
    return [p_guess, e_guess]


def random_momentum_init(p_min=100, p_max=500, component_range=300, seed=None):
    """Sample a random (px, py, pz) with |p| in [p_min, p_max]."""
    rng = np.random.default_rng(seed)
    component_range = max(component_range, p_max / np.sqrt(3))   # keep p_max reachable
    while True:
        p = rng.uniform(-component_range, component_range, size=3)
        mag = np.linalg.norm(p)
        if p_min <= mag <= p_max:
            return tuple(p.tolist()), mag


def perturb_momentum(p, rng, pmag_scale=1.0, pmag_jitter=0.0, angle_jitter_deg=0.0):
    """
    Randomly perturb a starting (px, py, pz) guess.

    |p| is multiplied by pmag_scale * exp(N(0, pmag_jitter)) (log-normal, so it stays
    positive), and the direction is rotated by an angle ~ N(0, angle_jitter_deg) about
    a random axis perpendicular to it. That rotation is in 3D, so a pz=0 hull guess
    picks up a random-sign pz.
    """
    p = np.asarray(p, dtype=np.float64)
    mag = float(np.linalg.norm(p))
    if mag == 0.0:
        return tuple(p.tolist())
    u = p / mag

    if angle_jitter_deg > 0:
        w = rng.normal(size=3)
        w -= w.dot(u) * u
        w /= np.linalg.norm(w)
        theta = np.deg2rad(rng.normal(0.0, angle_jitter_deg))
        u = np.cos(theta) * u + np.sin(theta) * w

    mag *= pmag_scale
    if pmag_jitter > 0:
        mag *= float(np.exp(rng.normal(0.0, pmag_jitter)))
    return tuple((mag * u).tolist())

