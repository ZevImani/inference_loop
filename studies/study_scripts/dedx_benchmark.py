#!/usr/bin/env python3
"""
dedx_benchmark.py: conventional dE/dx benchmark for photon vs proton + electron (p+e) separation.

The LDM hypothesis test (pe_vs_photon_report.py) needs a conventional baseline. The usual one is
e/γ separation by the dE/dx of the shower trunk: an electron starts as one MIP (~2.1 MeV/cm in LAr),
and a photon that pair-converts starts as two (~4.2 MeV/cm). A photon whose first interaction is a
Compton scatter has a single recoil electron, so it lands in the 1-MIP peak, and asymmetric
conversions can too. This script builds likelihood-ratio classifiers from such features and scores
them on the same events as the LDM ΔL.

Features (all from energy-deposit images, 0.3 cm pixels, no detector response or noise, so these
are ideal-measurement numbers):
  trunk dE/dx  median over 0.6 cm slices of the energy in an L × 2w box (default 4 cm × 1 cm)
               starting at the shower start and pointing along the trunk direction.
      shower start: the pixel of the main cluster (8-connected pixels > 0.1 MeV, most energy) nearest
               the image center, or the vertex corner (31.5, 31.5) if the cluster touches it. A
               Compton-first photon often leaves a short recoil stub at the center and converts further
               on, so the main shower starts away from the center. The 'center' variant starts at the
               vertex corner for every event.
      direction: energy-weighted centroid of main-cluster pixels within 4 px of the start, then refit
               once on the main-cluster pixels in a 3 cm × 2 cm box along it (see directions()).
      projection: in one view the box measures dE/ds_proj = (dE/dx)/s, where s is the direction's
               projected length. With both views (xy: rows x, cols y; xz: rows x, cols z), the in-plane
               unit directions (a1, b1) and (a2, c2) and the projected values q_xy, q_xz give the 3D value
                   (dE/dx)^-2 = ½[(1 + b1²)/q_xy² + (1 + c2²)/q_xz²]
               (exact for a straight track, with no division by small direction components).
  ring profile energy in 1-px annuli around the image center (r < 32 px), as MeV per cm of radius:
               "dE/dx of the whole image". 'abs' uses MeV; 'norm' divides by the crop energy (shape only).

Classifiers (score = log L(p+e) − log L(γ), so a larger score calls p+e, like ΔL > 0):
  V1  trunk, 2 views, electron alone (ideal clustering: the proton removed)  — the conventional benchmark
  V1c the same, trunk started at the image center
  V2  trunk, xy only, electron alone (the information our single-view fit has, ideal clustering)
  V3  trunk, xy only, summed p+e image (no clustering; a co-linear proton overlaps the trunk)
  V4  ring profile, xy, summed image, abs MeV   (naive Bayes: product of per-ring 1D likelihoods)
  V5  ring profile, xy, summed image, normalized (shape only, the counterpart of SW1)
  V6/V7 gradient-boosted classifier on the V4/V5 ring features: a ceiling for those features, not a
      likelihood benchmark
1D likelihoods are histograms in log10(x), Gaussian-smoothed, with a separate probability for x = 0
(no energy in the box). Training: photons64/val_labeled batches [0, 100), electrons64 val [0, 100), p+e
overlays built (build_pe_dataset.build_pairs, same angle bins as pe_val) from proton/electron val [0, 100).

Test sets:
  large   : photons val_labeled [100, 200) (labelled: Compton / pair) vs electrons val [140, 200) (V1, V1c, V2)
            or vs p+e overlays from val [140, 200) (V3–V7). pe_val uses batches 100–139, so these are disjoint.
  matched : the LDM test events. 64 co-linear (3D < 10°) pe_val overlays vs their 64 SW1-matched photons
            (pe_photon_matches.npz), plus all 128 overlays, next to ΔL from the pe_vs_photon results.

--tag ematched swaps the matched test for the energy-matched set (build_pe_dataset.py --max-edep-sum 85,
match_photons.py --edep-tol 0.05) and its ΔL (results pe_vs_photon_ematched), output dedx_ematched/. The
classifiers are trained as above either way (all energies).

Writes studies/study_plots/pe_vs_photon/dedx[_<tag>]/ : dedx_benchmark.txt, dedx_benchmark_scores.npz,
plot_dedx_benchmark_{trunk,rings,roc,vs_dl,lscan,examples}.png

CPU only. The full run reads ~1.3 GB of images (3.5 min and 1.2 GB RAM on 2 cores, job 823242); run it on a
compute node.
`--quick` (a few batches per set) is a login-node smoke test:
    python studies/study_scripts/dedx_benchmark.py [--quick]
"""
import argparse
import importlib.util
import os
import sys

# BLAS / OpenMP (the boosted classifier) otherwise take every core of a shared node; set before numpy.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, os.environ.get('SLURM_CPUS_PER_TASK', '2'))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets"
DIRS = dict(
    photon_lab=f"{DATA}/photons64/val_labeled",
    photon=f"{DATA}/photons64/val",
    electron=f"{DATA}/electrons64/val",
    proton=f"{DATA}/edep_protons64_v2/edep_val",
)
PX = 0.3            # cm per pixel
VERTEX = 31.5       # start point (pixel corner) of every particle / first photon interaction
MIP = 2.1           # MeV/cm, LAr minimum-ionising reference line on plots
NR = 32             # rings r in [k, k+1) px, k < NR (whole annuli inside the 64 × 64 crop)
L_SCAN = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)   # trunk lengths, cm
CLUSTER_THR = 0.1   # MeV, main-cluster pixel cut
DIR_THR, DIR_RADIUS = 0.05, 4.0
REFINE_L, REFINE_HW = 3.0, 1.0   # cm, direction refit box
# validated categorical order (dataviz reference palette, light mode, slots 1–6)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']

_R, _C = np.mgrid[0:64, 0:64].astype(np.float32)
_RAD = np.hypot(_R - VERTEX, _C - VERTEX)
_RING = np.zeros((64 * 64, NR), np.float32)
_k = np.floor(_RAD).astype(int).ravel()
_RING[np.flatnonzero(_k < NR), _k[_k < NR]] = 1.0


# ── geometry ─────────────────────────────────────────────────────────────────

def shower_starts(imgs):
    """Per image: start (row, col), main-cluster mask (dilated 1 px), gap from the center (cm)."""
    n = len(imgs)
    start = np.full((n, 2), VERTEX, np.float32)
    mask = np.zeros(imgs.shape, bool)
    gap = np.zeros(n, np.float32)
    st = np.ones((3, 3), bool)
    for i, im in enumerate(imgs):
        lab, k = ndimage.label(im > CLUSTER_THR, structure=st)
        if k == 0:
            continue
        e = ndimage.sum(im, lab, np.arange(1, k + 1))
        main = lab == 1 + int(np.argmax(e))
        mask[i] = ndimage.binary_dilation(main, structure=st)
        pts = np.argwhere(main)
        d = np.hypot(pts[:, 0] - VERTEX, pts[:, 1] - VERTEX)
        j = int(np.argmin(d))
        if d[j] > 1.0:                      # not touching the four center pixels
            start[i] = pts[j]
            gap[i] = d[j] * PX
    return start, mask, gap


def _centroid_dir(w, dr, dc):
    g = np.stack([(w * dr).sum((1, 2)), (w * dc).sum((1, 2))], 1)
    return g, np.linalg.norm(g, axis=1, keepdims=True)


def directions(imgs, start, mask):
    """
    Unit (row, col) trunk direction from the start; NaN if no energy.

    1. Energy-weighted centroid of main-cluster pixels within DIR_RADIUS of the start (whole cluster if
       none). For a start away from the center, only pixels on the far side of the start count, so a
       start in the middle of a track points away from the first interaction.
    2. Refit once: centroid of main-cluster pixels in a REFINE_L × 2·REFINE_HW box along the first
       direction (a straight-line trunk fit, so a 4 cm box does not slide off the track).
    """
    dr = _R[None] - start[:, 0, None, None]
    dc = _C[None] - start[:, 1, None, None]
    lit = mask & (imgs > DIR_THR)
    away = np.stack([start[:, 0] - VERTEX, start[:, 1] - VERTEX], 1)
    off = np.linalg.norm(away, axis=1) > 1.0
    fwd = ~off[:, None, None] | ((dr * away[:, 0, None, None] + dc * away[:, 1, None, None]) > 0)
    g, n0 = _centroid_dir(imgs * (lit & fwd & (np.hypot(dr, dc) < DIR_RADIUS)), dr, dc)
    g_all, _ = _centroid_dir(imgs * (lit & fwd), dr, dc)
    g = np.where(n0 > 0, g, g_all)
    nrm = np.linalg.norm(g, axis=1, keepdims=True)
    u = np.where(nrm > 0, g / np.maximum(nrm, 1e-12), 0.0)
    t = dr * u[:, 0, None, None] + dc * u[:, 1, None, None]
    p = np.abs(-dr * u[:, 1, None, None] + dc * u[:, 0, None, None])
    g2, n2 = _centroid_dir(imgs * (lit & (t > 0) & (t < REFINE_L / PX) & (p <= REFINE_HW / PX)), dr, dc)
    g = np.where(n2 > 0, g2, g)
    nrm = np.linalg.norm(g, axis=1, keepdims=True)
    return np.where(nrm > 0, g / np.maximum(nrm, 1e-12), np.nan), dr, dc


def trunk_q(imgs, mask, u, dr, dc, L_cm, hw_cm, dt_px):
    """Median over slices of the box energy per projected cm (MeV/cm); 0 if the box is empty."""
    n = len(imgs)
    L_px, hw = L_cm / PX, hw_cm / PX
    nb = max(1, int(round(L_px / dt_px)))
    ok = np.isfinite(u[:, 0])
    uu = np.where(ok[:, None], u, 0.0)
    t = dr * uu[:, 0, None, None] + dc * uu[:, 1, None, None]
    p = np.abs(-dr * uu[:, 1, None, None] + dc * uu[:, 0, None, None])
    box = mask & ok[:, None, None] & (t >= 0) & (t < nb * dt_px) & (p <= hw)
    k = np.clip(np.floor(t / dt_px), 0, nb - 1).astype(np.int64)
    idx = (np.arange(n)[:, None, None] * nb + k)[box]
    sl = np.bincount(idx, weights=imgs[box], minlength=n * nb).reshape(n, nb)
    return np.median(sl, 1) / (dt_px * PX)


def two_view(q_xy, u_xy, q_xz, u_xz):
    """
    3D dE/dx from both views' projected values (docstring formula).

    A view whose box median is 0 is usually one the track runs nearly along the normal of: its
    projection is shorter than the box. That view's term, s²(1 + c²)/D², then tends to 0, so it is
    dropped and the other view alone gives D (exact in the steep limit). 0 if both views are empty.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        t_xy = np.where(q_xy > 0, (1 + np.nan_to_num(u_xy[:, 1]) ** 2) / q_xy ** 2, 0.0)
        t_xz = np.where(q_xz > 0, (1 + np.nan_to_num(u_xz[:, 1]) ** 2) / q_xz ** 2, 0.0)
        d = 1.0 / np.sqrt(0.5 * (t_xy + t_xz))
    return np.where(((q_xy > 0) | (q_xz > 0)) & np.isfinite(d), d, 0.0)


def view_feats(imgs, args):
    """Trunk values for both start modes and every L in L_SCAN, plus geometry for plots."""
    imgs = imgs.astype(np.float32)
    f = {}
    s_sh, m_sh, gap = shower_starts(imgs)
    s_c = np.full((len(imgs), 2), VERTEX, np.float32)
    m_c = np.ones(imgs.shape, bool)
    for mode, s, m in (('shower', s_sh, m_sh), ('center', s_c, m_c)):
        u, dr, dc = directions(imgs, s, m)
        f[f'u_{mode}'], f[f'start_{mode}'] = u, s
        for L in L_SCAN:
            f[f'q_{mode}_L{L:g}'] = trunk_q(imgs, m, u, dr, dc, L, args.half_width_cm, args.slice_px)
    f['gap'] = gap
    return f


def features(xy, xz, args, chunk=512):
    """Feature dict for a stack of xy images (and their xz views, or None)."""
    out = {}
    for a in range(0, len(xy), chunk):
        b = slice(a, a + chunk)
        im = xy[b].astype(np.float32)
        f = {'S': im.sum((1, 2)), 'rings': im.reshape(len(im), -1) @ _RING / PX}
        fx = view_feats(im, args)
        f.update({k + '_xy': v for k, v in fx.items()})
        if xz is not None:
            fz = view_feats(xz[b].astype(np.float32), args)
            f.update({k + '_xz': v for k, v in fz.items() if k.startswith(('q_', 'u_'))})
            for mode in ('shower', 'center'):
                for L in L_SCAN:
                    f[f'q2v_{mode}_L{L:g}'] = two_view(fx[f'q_{mode}_L{L:g}'], fx[f'u_{mode}'],
                                                       fz[f'q_{mode}_L{L:g}'], fz[f'u_{mode}'])
        for k, v in f.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


# ── data ─────────────────────────────────────────────────────────────────────

def load(d, batches, xz=True, extra=('mom',)):
    xy, xzs, ex = [], [], {k: [] for k in extra}
    for b in batches:
        xy.append(np.load(f"{d}/batch_{b}.npy"))
        if xz:
            xzs.append(np.load(f"{d}/batch_xz_{b}.npy"))
        for k in extra:
            ex[k].append(np.load(f"{d}/batch_{k}_{b}.npy"))
    return (np.concatenate(xy), np.concatenate(xzs) if xz else None,
            {k: np.concatenate(v) for k, v in ex.items()})


def load_src(d, src, view):
    """Images at (batch, index) pairs; view '' (xy) or 'xz_'."""
    out = np.empty((len(src), 64, 64), np.float32)
    for b in np.unique(src[:, 0]):
        sel = np.flatnonzero(src[:, 0] == b)
        out[sel] = np.load(f"{d}/batch_{view}{b}.npy")[src[sel, 1]]
    return out


def build_pe_module():
    spec = importlib.util.spec_from_file_location(
        'build_pe_dataset', os.path.join(REPO, 'datasets/pe_dataset/build_pe_dataset.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def overlays(batches, n_col, n_wide, seed, args):
    """p+e sums with pe_val's angle stratification; features of the summed xy image."""
    bp = build_pe_module()
    img_p, _, ep = load(DIRS['proton'], batches, xz=False)
    img_e, _, ee = load(DIRS['electron'], batches, xz=False)
    bins = [(a, a + 1) for a in range(10)] + [(a, a + 10) for a in range(10, 90, 10)]
    bins[-1] = (80, 90.0001)
    per_bin = np.concatenate([bp.split(n_col, 10), bp.split(n_wide, 8)])
    ip, ie = map(np.array, zip(*bp.build_pairs(ep['mom'], ee['mom'], bins, per_bin,
                                               np.random.default_rng(seed))))
    f = features(img_p[ip] + img_e[ie], None, args)
    f['angle3d'] = bp.angle_deg(ep['mom'][ip], ee['mom'][ie])
    return f


# ── likelihoods and metrics ──────────────────────────────────────────────────

class LogHist:
    """1D density: P(x = 0) and a smoothed histogram of log10(x) for x > 0."""

    def __init__(self, x, width=0.05, sigma=2.0):
        x = np.asarray(x, float)
        pos = x[x > 0]
        self.p0 = (np.sum(x <= 0) + 0.5) / (len(x) + 1.0)
        lx = np.log10(pos) if len(pos) else np.zeros(1)
        self.lo, self.hi = np.floor(lx.min()) - 0.5, np.ceil(lx.max()) + 0.5
        nb = int(round((self.hi - self.lo) / width))
        h, self.edges = np.histogram(lx, bins=nb, range=(self.lo, self.hi))
        h = ndimage.gaussian_filter1d(h.astype(float), sigma) + 1e-3 * max(len(pos), 1) / nb
        self.dens = h / (h.sum() * width)

    def logpdf(self, x):
        x = np.asarray(x, float)
        lx = np.log10(np.where(x > 0, x, 1.0))
        k = np.clip(np.searchsorted(self.edges, lx) - 1, 0, len(self.dens) - 1)
        out = np.log1p(-self.p0) + np.log(self.dens[k])
        out = np.where((lx < self.lo) | (lx > self.hi), np.log1p(-self.p0) + np.log(self.dens.min()), out)
        return np.where(x > 0, out, np.log(self.p0))


class LLR1D:
    def __init__(self, x_pe, x_g):
        self.pe, self.g = LogHist(x_pe), LogHist(x_g)

    def __call__(self, x):
        return self.pe.logpdf(x) - self.g.logpdf(x)


class NaiveBayes:
    """Sum over feature columns of 1D log-likelihood ratios (ignores correlations between rings)."""

    def __init__(self, X_pe, X_g):
        self.m = [LLR1D(X_pe[:, j], X_g[:, j]) for j in range(X_pe.shape[1])]

    def __call__(self, X):
        return sum(m(X[:, j]) for j, m in enumerate(self.m))


class Boosted:
    def __init__(self, X_pe, X_g, seed=0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = np.log10(np.concatenate([X_pe, X_g]) + 1e-4)
        y = np.r_[np.ones(len(X_pe)), np.zeros(len(X_g))]
        self.clf = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=seed)
        self.clf.fit(X, y)

    def __call__(self, X):
        p = self.clf.predict_proba(np.log10(X + 1e-4))[:, 1]
        return np.log(np.clip(p, 1e-9, 1)) - np.log(np.clip(1 - p, 1e-9, 1))


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def auc_ci(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    bs = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
          for _ in range(n_boot)]
    return auc(pos, neg), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def mis_id(pos, neg, eff=0.9):
    """Fraction of γ scored above the threshold that keeps `eff` of p+e."""
    return float(np.mean(np.asarray(neg) >= np.quantile(pos, 1 - eff)))


def roc(pos, neg):
    thr = np.unique(np.r_[pos, neg])[::-1]
    return (np.r_[0, [(neg >= t).mean() for t in thr]], np.r_[0, [(pos >= t).mean() for t in thr]])


def ring_X(f, kind):
    return f['rings'] if kind == 'abs' else f['rings'] / np.maximum(f['S'], 1e-6)[:, None]


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trunk-cm', type=float, default=4.0, help='trunk length (fixed in advance; L_SCAN is shown too)')
    ap.add_argument('--half-width-cm', type=float, default=0.5)
    ap.add_argument('--slice-px', type=float, default=2.0)
    ap.add_argument('--min-edep', type=float, default=10.0, help='MeV in the crop, for the "with cut" rows')
    ap.add_argument('--n-overlay', type=int, default=2000, help='co-linear and wide p+e overlays each (train, test)')
    ap.add_argument('--tag', default='',
                    help='matched set: pe_val_<tag>.npz + pe_photon_matches_<tag>.npz, ΔL from results '
                         'pe_vs_photon_<tag>, output dedx_<tag>/ (e.g. ematched)')
    ap.add_argument('--results', default=None,
                    help='pe_vs_photon results (for ΔL); default studies/results/pe_vs_photon[_<tag>]; "" to skip')
    ap.add_argument('--runs', default='pe128,g64',
                    help='p+e and photon event-set names in the results folders, pe_<arm>_<name>_{hpe,hg} '
                         '(e.g. pe256,g256 for submit_pe_vs_photon_256.sh)')
    ap.add_argument('--quick', action='store_true', help='few batches per set (login-node smoke test)')
    ap.add_argument('--out', default=None, help='default studies/study_plots/pe_vs_photon/dedx[_<tag>]')
    args = ap.parse_args()
    sfx = f'_{args.tag}' if args.tag else ''
    if args.results is None:
        args.results = os.path.join(REPO, f'studies/results/pe_vs_photon{sfx}')
    if args.out is None:
        args.out = os.path.join(REPO, f'studies/study_plots/pe_vs_photon/dedx{sfx}')
    if args.trunk_cm not in L_SCAN:
        raise ValueError(f"--trunk-cm must be one of {L_SCAN}")
    os.makedirs(args.out, exist_ok=True)
    Lk = f'L{args.trunk_cm:g}'
    q = args.quick
    tr_b, g_te_b, e_te_b = (range(0, 4), range(100, 104), range(140, 144)) if q else \
        (range(0, 100), range(100, 200), range(140, 200))
    n_ov = 100 if q else args.n_overlay

    print("features: photons (labelled) train/test, electrons train/test ...", flush=True)
    G = {}
    for name, bs in (('tr', tr_b), ('te', g_te_b)):
        xy, xz, ex = load(DIRS['photon_lab'], bs, extra=('mom', 'proc'))
        G[name] = features(xy, xz, args)
        G[name]['first'] = ex['proc']['first']
        G[name]['E'] = np.linalg.norm(ex['mom'], axis=1)
        del xy, xz
    E = {}
    for name, bs in (('tr', tr_b), ('te', e_te_b)):
        xy, xz, _ = load(DIRS['electron'], bs)
        E[name] = features(xy, xz, args)
        del xy, xz
    print("features: p+e overlays train/test ...", flush=True)
    PE = {'tr': overlays(tr_b, n_ov, n_ov, 1, args), 'te': overlays(e_te_b, n_ov, n_ov, 2, args)}

    print("features: pe_val and matched photons ...", flush=True)
    pv = np.load(os.path.join(REPO, f'datasets/pe_dataset/pe_val{sfx}.npz'))
    mt = np.load(os.path.join(REPO, f'datasets/pe_dataset/pe_photon_matches{sfx}.npz'))
    PV = features(pv['images'], None, args)
    PVe = features(pv['img_e'], load_src(DIRS['electron'], pv['src_e'], 'xz_'), args)
    # matches files written since 2026-12-16 carry the xz images (their photons may not be from photons64 val)
    GM = features(mt['images'], mt['images_xz'] if 'images_xz' in mt else load_src(DIRS['photon'], mt['src'], 'xz_'),
                  args)
    col = pv['angle3d'] < 10

    # ── classifiers ──
    V = {}   # name -> (description, scorer, (train pe, train g), feature getter for (single e) / (p+e sum))
    def trunk_key(view, mode, L=Lk):
        return (f'q2v_{mode}_{L}' if view == '2v' else f'q_{mode}_{L}_xy')
    specs = [
        ('V1', 'trunk 2-view, e alone (conventional)', 'e', trunk_key('2v', 'shower')),
        ('V1c', 'trunk 2-view, e alone, center start', 'e', trunk_key('2v', 'center')),
        ('V2', 'trunk xy, e alone', 'e', trunk_key('xy', 'shower')),
        ('V3', 'trunk xy, p+e summed', 'sum', trunk_key('xy', 'shower')),
    ]
    for name, desc, kind, key in specs:
        tr_pe = E['tr'][key] if kind == 'e' else PE['tr'][key]
        V[name] = dict(desc=desc, kind=kind, score=LLR1D(tr_pe, G['tr'][key]), get=lambda f, k=key: f[k])
    for name, desc, rk, cls in (('V4', 'rings xy, p+e summed, abs (NB)', 'abs', NaiveBayes),
                                ('V5', 'rings xy, p+e summed, norm (NB)', 'norm', NaiveBayes),
                                ('V6', 'rings abs, boosted (ceiling)', 'abs', Boosted),
                                ('V7', 'rings norm, boosted (ceiling)', 'norm', Boosted)):
        V[name] = dict(desc=desc, kind='sum', score=cls(ring_X(PE['tr'], rk), ring_X(G['tr'], rk)),
                       get=lambda f, r=rk: ring_X(f, r))

    def scores(name, which):
        v = V[name]
        if which == 'large':
            fpe = E['te'] if v['kind'] == 'e' else PE['te']
            return v['score'](v['get'](fpe)), v['score'](v['get'](G['te'])), fpe, G['te']
        fpe = PVe if v['kind'] == 'e' else PV
        return v['score'](v['get'](fpe)), v['score'](v['get'](GM)), fpe, GM

    # ΔL from the LDM runs, aligned by dataset index
    DL = {}
    if args.results:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from pe_vs_photon_report import load_root, dataset_ids
        pe_set, g_set = args.runs.split(',')
        for arm, score in (('sw', 'sw'), ('suw1l10', 'suw1_l10')):
            roots = {f'{s}_{h}': os.path.join(args.results, f'pe_{arm}_{s}_{h}')
                     for s in (pe_set, g_set) for h in ('hpe', 'hg')}
            if not all(os.path.exists(os.path.join(r, 'rescore.npz')) for r in roots.values()):
                print(f"[warn] ΔL arm {arm}: results missing, skipped")
                continue
            R = {k: load_root(r) for k, r in roots.items()}
            d = {}
            for which, n_all, (h1, h2) in (('pe', len(pv['angle3d']), (f'{pe_set}_hpe', f'{pe_set}_hg')),
                                          ('g', len(mt['pe_index']), (f'{g_set}_hpe', f'{g_set}_hg'))):
                vals = np.full(n_all, np.nan)
                ids = {k: dataset_ids(R[k]['root'], len(R[k][f'fit_{score}_best']),
                                      pv['angle3d'] if which == 'pe' else None) for k in (h1, h2)}
                pos = {k: {int(i): j for j, i in enumerate(ids[k])} for k in (h1, h2)}
                for i in set(pos[h1]) & set(pos[h2]):
                    vals[i] = R[h2][f'fit_{score}_best'][pos[h2][i]] - R[h1][f'fit_{score}_best'][pos[h1][i]]
                d[which] = vals
            DL[f'ΔL {arm}'] = d

    # ── report ──
    L = []
    def emit(s=''):
        L.append(s); print(s)
    emit("dE/dx benchmark: photon vs p+e (score = log L(p+e) − log L(γ); larger calls p+e)")
    emit(f"  trunk {args.trunk_cm:g} cm × {2 * args.half_width_cm:g} cm box, {args.slice_px * PX:.1f} cm slices, "
         f"median; cluster cut {CLUSTER_THR} MeV; rings 1 px (0.3 cm), r < {NR} px")
    emit(f"  train: γ val_labeled {tr_b.start}–{tr_b.stop - 1} ({len(G['tr']['S'])}), e val {tr_b.start}–{tr_b.stop - 1} "
         f"({len(E['tr']['S'])}), p+e overlays ({len(PE['tr']['S'])})")
    emit(f"  large test: γ {g_te_b.start}–{g_te_b.stop - 1} ({len(G['te']['S'])}), e {e_te_b.start}–{e_te_b.stop - 1} "
         f"({len(E['te']['S'])}), p+e overlays ({len(PE['te']['S'])})")
    emit(f"  matched test: pe_val{sfx} {len(col)} ({col.sum()} co-linear) vs {len(GM['S'])} SW1-matched photons"
         + (f" (energy-matched ±{float(mt['edep_tol']):g})" if 'edep_tol' in mt and np.isfinite(mt['edep_tol']) else ""))
    if args.quick:
        emit("  QUICK SMOKE RUN: too few events for conclusions")
    emit("")

    key2v = trunk_key('2v', 'shower')
    emit(f"── Trunk dE/dx (V1: 2 views, shower start, {args.trunk_cm:g} cm), MeV/cm, large test ──")
    emit(f"{'sample':<26} {'n':>6} {'f(0)':>6} {'p10':>6} {'p25':>6} {'p50':>6} {'p75':>6} {'p90':>6}"
         f"  {'1–3':>5} {'3–6':>5}")
    gte = G['te']
    cut = gte['S'] >= args.min_edep
    rows = [('electron', E['te'][key2v]), ('γ all', gte[key2v]),
            (f'γ all, S ≥ {args.min_edep:g}', gte[key2v][cut])]
    for lab, code in (('pair', 14), ('Compton', 13), ('none', -1)):
        m = gte['first'] == code
        rows += [(f'γ {lab}', gte[key2v][m]), (f'γ {lab}, S ≥ {args.min_edep:g}', gte[key2v][m & cut])]
    rows += [('matched γ', GM[key2v]), ('pe_val e (co-linear)', PVe[key2v][col])]
    for lab, x in rows:
        if len(x) == 0:
            continue
        p = np.percentile(x, [10, 25, 50, 75, 90])
        emit(f"{lab:<26} {len(x):6d} {np.mean(x <= 0):6.2f} " + " ".join(f"{v:6.2f}" for v in p) +
             f"  {np.mean((x >= 1) & (x < 3)):5.2f} {np.mean((x >= 3) & (x < 6)):5.2f}")
    emit("  f(0): no energy in the box; 1–3 and 3–6: fraction in the 1-MIP and 2-MIP windows")
    m = (gte['first'] == 13) & cut
    emit(f"  Compton-first, S ≥ {args.min_edep:g}: main cluster starts > 1 cm from the center in "
         f"{np.mean(gte['gap_xy'][m] > 1):.2f} (pair-first: {np.mean(gte['gap_xy'][(gte['first'] == 14) & cut] > 1):.2f})")
    emit("")

    emit("── AUC, large test (p+e or e vs γ; V1, V1c, V2 use the electron alone) ──")
    emit(f"{'':<5} {'classifier':<38} {'AUC':>6} {f'AUC S≥{args.min_edep:g}':>9} {'γ misID@90%':>12}")
    for name, v in V.items():
        s_pe, s_g, fpe, fg = scores(name, 'large')
        c_pe, c_g = fpe['S'] >= args.min_edep, fg['S'] >= args.min_edep
        emit(f"{name:<5} {v['desc']:<38} {auc(s_pe, s_g):6.3f} {auc(s_pe[c_pe], s_g[c_g]):9.3f} "
             f"{mis_id(s_pe, s_g):12.3f}")
    emit("  γ misID@90%: fraction of photons kept when the threshold keeps 90% of p+e (or e)")
    emit("")

    emit("── AUC, matched test (the LDM events; 95% bootstrap CI) ──")
    emit(f"{'':<12} {'classifier':<38} {'co-linear p+e vs γ':>24} {'all p+e vs γ':>8}")
    S_m = {}
    for name, v in V.items():
        s_pe, s_g, _, _ = scores(name, 'matched')
        S_m[name] = (s_pe, s_g)
    for k, d in DL.items():
        S_m[k] = (d['pe'], d['g'])
    for name, (s_pe, s_g) in S_m.items():
        ok_pe, ok_g = np.isfinite(s_pe), np.isfinite(s_g)
        a, lo, hi = auc_ci(s_pe[col & ok_pe], s_g[ok_g])
        desc = V[name]['desc'] if name in V else 'LDM hypothesis test (best-of-64 rescoring)'
        emit(f"{name:<12} {desc:<38} {a:8.3f} [{lo:.2f}, {hi:.2f}]   {auc(s_pe[ok_pe], s_g[ok_g]):8.3f}")
    pairs = np.asarray(mt['pe_index'])
    for name in ('V1', 'V3', 'V5'):
        s_pe, s_g = S_m[name]
        emit(f"  {name} paired ordering (each γ vs its own p+e): {np.mean(s_pe[pairs] > s_g):.2f}")
    emit("")

    emit(f"── Trunk length scan (V1 and V3 retrained per L; large test AUC) ──")
    emit(f"{'L (cm)':<8}" + "".join(f"{L:>7g}" for L in L_SCAN))
    lscan = {}
    for name, view, kind in (('V1', '2v', 'e'), ('V1c', '2v', 'e'), ('V3', 'xy', 'sum')):
        row = []
        for Ls in L_SCAN:
            key = trunk_key(view, 'shower' if name != 'V1c' else 'center', f'L{Ls:g}')
            fpe_tr, fpe_te = (E['tr'], E['te']) if kind == 'e' else (PE['tr'], PE['te'])
            sc = LLR1D(fpe_tr[key], G['tr'][key])
            row.append(auc(sc(fpe_te[key]), sc(G['te'][key])))
        lscan[name] = row
        emit(f"{name:<8}" + "".join(f"{a:7.3f}" for a in row))
        # L picked on the large test set, applied to the matched set (disjoint events)
        Ls = L_SCAN[int(np.argmax(row))]
        key = trunk_key(view, 'shower' if name != 'V1c' else 'center', f'L{Ls:g}')
        sc = LLR1D((E if kind == 'e' else PE)['tr'][key], G['tr'][key])
        fpe = PVe if kind == 'e' else PV
        a, lo, hi = auc_ci(sc(fpe[key])[col], sc(GM[key]))
        lscan[name + '_matched'] = (Ls, a, lo, hi)
    for name in ('V1', 'V1c', 'V3'):
        Ls, a, lo, hi = lscan.pop(name + '_matched')
        emit(f"  {name} at L* = {Ls:g} cm (best on the large set): matched co-linear AUC {a:.3f} [{lo:.2f}, {hi:.2f}]")
    emit(f"  Default L = {args.trunk_cm:g} cm was fixed in advance. Picking L* on the large set is fair for the")
    emit("  matched set (no shared events), not for the large set itself.")

    with open(os.path.join(args.out, 'dedx_benchmark.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    np.savez_compressed(os.path.join(args.out, 'dedx_benchmark_scores.npz'),
                        **{f'{k}_pe': v[0] for k, v in S_m.items() if k in V},
                        **{f'{k}_g': v[1] for k, v in S_m.items() if k in V},
                        trunk_pe_e=PVe[key2v], trunk_pe_sum=PV[trunk_key('xy', 'shower')],
                        trunk_g=GM[key2v], angle3d=pv['angle3d'], pe_index=pairs)

    # ── plots ──
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'lines.linewidth': 2})
    bins = np.linspace(0, 10, 51)

    def hist(ax, x, c, lab):
        x = np.asarray(x)
        ax.hist(np.clip(x, 0, 9.99), bins=bins, density=True, histtype='step', color=c, lw=2,
                label=f"{lab} (n={len(x)})")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    mp, mc = (gte['first'] == 14) & cut, (gte['first'] == 13) & cut
    ax = axes[0]
    hist(ax, E['te'][key2v], C[0], 'electron')
    hist(ax, gte[key2v][mp], C[1], 'γ pair-first')
    hist(ax, gte[key2v][mc], C[2], 'γ Compton-first')
    ax.set_title(f'2 views, electron alone (V1)\nγ with ≥ {args.min_edep:g} MeV in the crop')
    ax = axes[1]
    kxy = trunk_key('xy', 'shower')
    hist(ax, PE['te'][kxy], C[3], 'p+e summed')
    hist(ax, E['te'][kxy], C[0], 'electron alone')
    hist(ax, gte[kxy][mp], C[1], 'γ pair-first')
    hist(ax, gte[kxy][mc], C[2], 'γ Compton-first')
    ax.set_title('xy only (V2 / V3): projection inflates by 1/s')
    ax = axes[2]
    hist(ax, PVe[key2v][col], C[0], 'co-linear p+e: electron')
    hist(ax, GM[key2v], C[1], 'SW1-matched γ')
    ax.set_title('matched test, 2 views (V1)')
    for ax in axes:
        for k in (1, 2):
            ax.axvline(k * MIP, color='#9c9c9c', ls=':', lw=1)
        ax.set_xlabel(f'trunk dE/dx (MeV/cm), first {args.trunk_cm:g} cm (last bin: overflow)')
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel('density')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_trunk.png'), dpi=120)
    plt.close(fig)

    r_cm = (np.arange(NR) + 0.5) * PX
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = [('electron', E['te'], np.ones(len(E['te']['S']), bool), C[0]),
              ('γ pair-first', gte, mp, C[1]), ('γ Compton-first', gte, mc, C[2]),
              ('p+e co-linear', PE['te'], PE['te']['angle3d'] < 10, C[3]),
              ('p+e 10–90°', PE['te'], PE['te']['angle3d'] >= 10, C[4])]
    for ax, kind in zip(axes, ('abs', 'norm')):
        for lab, f, m, c in groups:
            X = ring_X(f, kind)[m]
            ax.plot(r_cm, np.median(X, 0), color=c, label=lab)
            ax.fill_between(r_cm, *np.percentile(X, [25, 75], 0), color=c, alpha=0.15, lw=0)
        ax.set_yscale('log')
        ax.set_xlabel('radius from the vertex (cm)')
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel('ring energy per cm of radius (MeV/cm)')
    axes[0].axhline(MIP, color='#9c9c9c', ls=':', lw=1)
    axes[1].set_ylabel('ring energy / crop energy, per cm')
    axes[0].set_title(f'Ring profile (median, 25–75%), γ with ≥ {args.min_edep:g} MeV')
    axes[1].set_title('Normalized (shape only)')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_rings.png'), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    show = ['V1', 'V3', 'V4', 'V5'] + list(DL)
    for i, name in enumerate(show[:6]):
        s_pe, s_g = S_m[name]
        ok_pe, ok_g = np.isfinite(s_pe), np.isfinite(s_g)
        x, y = roc(s_pe[col & ok_pe], s_g[ok_g])
        ax.plot(x, y, color=C[i], drawstyle='steps-post',
                label=f"{name}: {V[name]['desc'] if name in V else 'LDM'} ({auc(s_pe[col & ok_pe], s_g[ok_g]):.2f})")
    ax.plot([0, 1], [0, 1], color='#9c9c9c', ls=':', lw=1)
    ax.set_xlabel('γ called p+e')
    ax.set_ylabel('co-linear p+e called p+e')
    ax.set_title(f'Matched test: {col.sum()} co-linear p+e vs {len(GM["S"])} γ')
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_roc.png'), dpi=120)
    plt.close(fig)

    if 'ΔL sw' in DL:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, name in zip(axes, ('V1', 'V5')):
            s_pe, s_g = S_m[name]
            ax.scatter(DL['ΔL sw']['pe'][col], s_pe[col], s=18, color=C[0], label='co-linear p+e')
            ax.scatter(DL['ΔL sw']['g'], s_g, s=18, color=C[1], label='matched γ')
            ax.axvline(0, color='#9c9c9c', ls=':', lw=1)
            ax.axhline(0, color='#9c9c9c', ls=':', lw=1)
            ax.set_xlabel('ΔL (SW1 shape), LDM hypothesis test')
            ax.set_ylabel(f"{name} score: {V[name]['desc']}")
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_vs_dl.png'), dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    for i, (name, row) in enumerate(lscan.items()):
        ax.plot(L_SCAN, row, marker='o', ms=6, color=C[i], label=f"{name}: {V[name]['desc']}")
    ax.set_xlabel('trunk length L (cm)')
    ax.set_ylabel('AUC, large test')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_lscan.png'), dpi=120)
    plt.close(fig)

    # examples: trunk box on the xy image
    ex = []
    for lab, imgs, f, idx in (('e (co-linear p+e)', pv['img_e'], PVe, np.flatnonzero(col)[:2]),
                              ('p+e summed', pv['images'], PV, np.flatnonzero(col)[:2]),
                              ('matched γ', mt['images'], GM, [0, 1])):
        ex += [(lab, imgs[i], f, i) for i in idx]
    xyl, _, exl = load(DIRS['photon_lab'], [g_te_b.start], extra=('proc',))
    fl = features(xyl, None, args)
    sl = xyl.sum((1, 2)) >= args.min_edep
    for code, lab in ((14, 'γ pair-first'), (13, 'γ Compton-first')):
        for i in np.flatnonzero((exl['proc']['first'] == code) & sl)[:2]:
            ex.append((lab, xyl[i], fl, i))
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    for ax, (lab, im, f, i) in zip(axes.T.ravel(), ex):
        ax.imshow(np.where(im > 0, im, np.nan), origin='lower', cmap='viridis',
                  norm=LogNorm(vmin=0.005, vmax=max(im.max(), 0.01)), interpolation='nearest')
        s, u = f['start_shower_xy'][i], f['u_shower_xy'][i]
        if np.isfinite(u[0]):
            n_ = np.array([-u[1], u[0]])
            Lp, hw = args.trunk_cm / PX, args.half_width_cm / PX
            cs = [s + a * u + b * n_ for a, b in ((0, -hw), (Lp, -hw), (Lp, hw), (0, hw), (0, -hw))]
            ax.plot([c[1] for c in cs], [c[0] for c in cs], color='#f47230', lw=1.2)
        kq = trunk_key('xy', 'shower')
        ax.set_title(f"{lab}\nxy trunk {f[kq][i]:.2f} MeV/cm", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Trunk box ({args.trunk_cm:g} × {2 * args.half_width_cm:g} cm, from the shower start), xy view')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'plot_dedx_benchmark_examples.png'), dpi=110)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
