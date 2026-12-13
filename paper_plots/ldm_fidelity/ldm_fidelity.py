#!/usr/bin/env python3
"""
LDM fidelity for the paper ("the LDM generates physically meaningful particles", ROADMAP P2).
How faithfully does the proton LDM draw 64×64 detector images at a given momentum?

Real = proton val events (edep_protons64_v2/edep_val, KE 50–100 MeV) from --event_offset.
Generated = one fresh 50-step DDIM sample per val event at that event's TRUE momentum
(ldm_check.full_ddim, eta = 0, the generator's 0.05 MeV pixel cut), seeded with --seed.
Real (and training) images keep pixels ≥ 0.005 MeV, so the 0.05 MeV generator cut is applied to
them before EVERY comparison below (except the one labeled "uncut", a reference for the reco ResNet,
which was trained on uncut images).

  1. Observables, real vs generated, event-matched. Definitions follow the first paper's
     analysis (Proton64_Analysis/single_proton64_analysis.py: DBSCAN eps 3 → largest cluster,
     unweighted PCA of its pixel coordinates):
       total deposited energy (MeV); lit pixels (> 0 after the cut); PCA length and width (px,
       range of the projections on the 1st / 2nd principal axis); Dijkstra track length (px,
       compute_track_stats of the kinked-track dataset); projected angle error (deg) between the PCA
       axis, oriented from the end nearer the image center (32, 32) to the far end, and the true
       (px, py) (px ∝ Δrow, py ∝ Δcol); dE/dx profile: energy in a 5×5 box around each Bresenham
       point of the PCA line vs residual range = pixel distance from the far end × pT/|p| of the
       TRUE momentum (the first paper multiplied by the reco ResNet's pT/|p|; here the true one,
       identical for real and generated).
       Reported: medians, gen/real ratio of medians, KS D and p, overall and per 10 MeV KE bin;
       event-matched correlations; χ² of the length / width histograms (two-sample χ², below).
  2. Kink rates: kink angle (two-segment fit, compute_track_stats) ≥ 15/20/30/45° among tracks
     with Dijkstra length ≥ 12 px (MIN_TRACK_LENGTH of the kinked dataset) and a defined kink
     angle, real vs gen, binomial errors (the renoising motivation: the LDM seldom draws kinks).
  3. Conditioning fidelity: reco ResNet50 (ResNet50_edep_v4, epoch 100) on real and generated
     images, both against the true momentum: |p| residual (bias = median, σ68 = half the 16–84%
     width), xy angle error, pz-folded 3D angle; paired gen − real per event (mean ± SEM).
  4. Distribution level, three pairs: gen↔val (momentum-matched: gen was drawn at val's momenta),
     gen↔train and train↔val (both unmatched; train↔val is the floor, a sample of the training
     set vs val, N each). Metrics:
       ResNet-FD: Fréchet distance between Gaussians fitted to the reco ResNet's 2048-d
         penultimate (avgpool) features; our analog of the first paper's SSNet-FID (SSNet is
         not available here).
       Pixel-space MMD² (unbiased U-statistic) on flattened 4096-d images, Gaussian kernel
         exp(−d²/2σ²), σ = median pairwise L2 distance among the val images (median heuristic),
         also at σ/2 and 2σ; one σ shared by all pairs.
       Sinkhorn divergence (geomloss, debiased, tensorized): p = 2 (cost |x−y|²/2; sqrt(2S) is
         quoted as a W2 analog in MeV) and p = 1 (≈ W1, MeV), blur = 0.05 × that median distance.
  5. Memorization / mode collapse: L2 distance from every generated image, and from every val image
     (the reference: never trained on), to its nearest image among the first --nn_train_batches
     training batch files (streamed on the GPU). Reported: medians, KS, and the fraction of
     generated images closer to a training image than the 1st percentile of val→train distances
     (≈ 1% expected without memorization). The 5 nearest training neighbors of 6 generated images
     (picked at NN-distance quantiles 0, 10, 30, 50, 70, 90%, so the closest one is included).

Two-sample χ² (histograms with totals N_r, N_g): Σ_bins (√(N_g/N_r) n_r − √(N_r/N_g) n_g)² / (n_r + n_g),
ndf = (non-empty bins) − 1; the last bin is an overflow bin.

Outputs in paper_plots/ldm_fidelity/:
  ldm_fidelity.txt                       all numbers (date, checkpoint and mtime, N, seed, offset)
  ldm_fidelity.npz                       everything needed to redraw (--replot)
  plot_ldm_fidelity_samples.png          real vs generated at the true momentum
  plot_ldm_fidelity_observables.png      part 1 histograms and part 2 kink rates
  plot_ldm_fidelity_vs_ke.png            deposited energy, PCA length, track length vs KE
  plot_ldm_fidelity_dedx.png             Bragg-peak profile, real vs generated
  plot_ldm_fidelity_reco.png             part 3
  plot_ldm_fidelity_nn.png               part 5

Run on an interactive GPU node (A100 MIG slice; ~8 cores, ~32 GB host memory). Estimated
time at the defaults: LDM load ~1 min, generation 4096 / (20–30 s⁻¹) ≈ 2.5–3.5 min, reco + FD +
MMD + Sinkhorn ~1–2 min, nearest-neighbor scan over 400 training files ~1–3 min (I/O), observables on
--workers CPU processes in parallel with the GPU stages: ≈ 8–12 min in total (target < 30 min).
  python paper_plots/ldm_fidelity/ldm_fidelity.py
  python paper_plots/ldm_fidelity/ldm_fidelity.py --replot        # CPU only: redraw from the .npz
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import chi2 as chi2_dist
from scipy.stats import ks_2samp
from sklearn.cluster import DBSCAN

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, 'studies'), os.path.join(REPO_ROOT, 'studies', 'study_scripts'),
           os.path.join(REPO_ROOT, 'datasets', 'kinked_tracks', 'val_kinked_tracks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from make_kinked_dataset import MIN_TRACK_LENGTH, compute_track_stats  # noqa: E402

# Heavy imports (torch, protoninfer, ldm_check) stay inside the GPU functions, so --replot doesn't load them.

PIXEL_CUT = 0.05            # MeV; the proton generator's pixel_threshold, applied to real images too
PROTON_MASS = 938.272       # MeV/c²; checked against protoninfer.particles at run time
CENTER = 32.0               # image center used by the first paper's analysis and the hull guess
MIN_PIXELS = 5              # first paper: fewer lit pixels → no track observables
DBSCAN_EPS = 3
BOX = 2                     # 5×5 box half-width for dE
RR_BINS = np.arange(0.0, 41.0, 1.0)          # residual-range bins for dE/dx (px × pT/|p|); tracks are ≲ 35 px
NB = len(RR_BINS) - 1
KE_BINS = np.arange(50.0, 101.0, 10.0)
KINK_THRESHOLDS = (15, 20, 30, 45)
LEN_BINS = np.arange(0.0, 49.0, 1.0)         # PCA / Dijkstra length (px); last bin = overflow (≥ 47)
WID_BINS = np.arange(0.0, 10.25, 0.25)       # PCA width (px); last bin = overflow (≥ 9.75). Proton tracks are
                                             # ~2–3 px wide, so paper 1's 1-px bins would leave ~2 bins
MMD_SIGMA_FACTORS = (0.5, 1.0, 2.0)
SINKHORN_BLUR_FRAC = 0.05
NN_K = 5
NN_SHOW_Q = (0, 10, 30, 50, 70, 90)
RECO_DIR = '/n/home11/zimani/reco_model'
RECO_CKPT = os.path.join(RECO_DIR, 'checkpoints', 'ResNet50_edep_v4', 'ResNet50_epoch100.pt')
RECO_SCALE = 500.0
OBS_KEYS = ['edep', 'lit', 'pca_len', 'pca_wid', 'angle_err', 'trk_len', 'kink']
OBS_LABELS = {
    'edep': 'total deposited energy (MeV)',
    'lit': 'lit pixels (≥ 0.05 MeV)',
    'pca_len': 'PCA length (px)',
    'pca_wid': 'PCA width (px)',
    'angle_err': 'projected angle error vs true (px, py) (deg)',
    'trk_len': 'Dijkstra track length (px)',
    'kink': 'kink angle (deg)',
}
C_REAL, C_GEN, C_REF = '#222222', '#2a78d6', '#9a9a9a'
PNG = 'plot_ldm_fidelity'


# ── Per-image observables (pure numpy; run in worker processes) ──────────────────

def cut(imgs):
    """Copy with pixels below PIXEL_CUT zeroed (the generator's cut)."""
    imgs = np.array(imgs, dtype=np.float32, copy=True)
    imgs[imgs < PIXEL_CUT] = 0.0
    return imgs


def kinetic_energy(moms):
    p = np.linalg.norm(moms, axis=1)
    return np.sqrt(p ** 2 + PROTON_MASS ** 2) - PROTON_MASS


def bresenham_line(x0, y0, x1, y1):
    """Integer points of the line (x0, y0) → (x1, y1) (Bresenham, as in the first paper)."""
    points = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return points


def track_pca(img):
    """
    Largest DBSCAN (eps 3) cluster of lit pixels and its unweighted PCA, or None.
    Returns (mean (row, col), axes (2, 2) columns = principal directions, projection min, max).
    """
    coords = np.column_stack(np.nonzero(img))
    if len(coords) < MIN_PIXELS:
        return None
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=1).fit_predict(coords)
    pts = coords[labels == np.bincount(labels).argmax()].astype(np.float64)
    if len(pts) < 2:
        return None
    mean = pts.mean(0)
    q = pts - mean
    _, vecs = np.linalg.eigh(q.T @ q)
    axes = vecs[:, ::-1]                     # first column = largest-variance direction
    proj = q @ axes
    return mean, axes, proj.min(0), proj.max(0)


def angle_between(a, b):
    """Row-wise angle (deg) between vectors a and b (N, d)."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def observe(args):
    """
    Observables of one image (already cut at PIXEL_CUT) with true momentum `mom`.
    Returns (values in OBS_KEYS order, NaN where undefined; dE sums per RR bin; points per RR bin).
    """
    img, mom = args
    img = np.where(img >= PIXEL_CUT, img, 0.0).astype(np.float64)
    vals = np.full(len(OBS_KEYS), np.nan)
    vals[0], vals[1] = img.sum(), float((img > 0).sum())
    de_sum, de_cnt = np.zeros(NB), np.zeros(NB)
    mom = np.asarray(mom, np.float64)
    pca = track_pca(img)
    if pca is not None:
        mean, axes, lo, hi = pca
        vals[2], vals[3] = hi[0] - lo[0], hi[1] - lo[1]
        # Ends of the PCA line at the cluster's actual extent along the principal axis
        a, b = mean + lo[0] * axes[:, 0], mean + hi[0] * axes[:, 0]
        if np.hypot(*(a - CENTER)) > np.hypot(*(b - CENTER)):
            a, b = b, a                                    # a: near the center, b: far end
        if np.any(b != a):
            vals[4] = angle_between((b - a)[None], mom[None, :2])[0]   # (Δrow, Δcol) vs (px, py)
        # dE/dx along the Bresenham line (x = col, y = row), residual range from the far end
        r0, c0 = np.clip(np.rint(a), 0, img.shape[0] - 1).astype(int)
        r1, c1 = np.clip(np.rint(b), 0, img.shape[0] - 1).astype(int)
        line = np.array(bresenham_line(c0, r0, c1, r1))
        end = line[np.argmax(np.hypot(line[:, 0] - CENTER, line[:, 1] - CENTER))]
        pt_frac = np.hypot(mom[0], mom[1]) / max(np.linalg.norm(mom), 1e-9)
        for x, y in line:
            de = img[max(0, y - BOX):y + BOX + 1, max(0, x - BOX):x + BOX + 1].sum()
            k = int(np.hypot(x - end[0], y - end[1]) * pt_frac // (RR_BINS[1] - RR_BINS[0]))
            if k < NB:
                de_sum[k] += de
                de_cnt[k] += 1
    stats = compute_track_stats(img.astype(np.float32))
    if stats is not None:
        vals[5], vals[6] = stats[-1], stats[0]
    return vals, de_sum, de_cnt


_LIMITS = None


def _init_worker():
    global _LIMITS
    try:
        from threadpoolctl import threadpool_limits
        _LIMITS = threadpool_limits(1)    # one BLAS thread per worker process
    except Exception:   # noqa: BLE001 — optional
        pass


def collect_observables(results, n_sets):
    """Split the flat result list into n_sets (obs (N, K), dE sums (N, NB), counts (N, NB))."""
    vals = np.array([r[0] for r in results])
    s = np.array([r[1] for r in results], dtype=np.float32)
    c = np.array([r[2] for r in results], dtype=np.float32)
    n = len(vals) // n_sets
    return [(vals[i * n:(i + 1) * n], s[i * n:(i + 1) * n], c[i * n:(i + 1) * n]) for i in range(n_sets)]


# ── GPU stages ───────────────────────────────────────────────────────────────────

def generate(ckpt, moms, chunk, seed, log):
    import torch
    from protoninfer import DifferentiableLDMGenerator, load_ldm
    from protoninfer.particles import get_particle
    from ldm_check import full_ddim
    particle = get_particle('proton')
    assert abs(particle.mass - PROTON_MASS) < 1e-3, particle.mass
    assert abs(particle.pixel_threshold - PIXEL_CUT) < 1e-9, particle.pixel_threshold
    t0 = time.time()
    gen = DifferentiableLDMGenerator(load_ldm(torch.device('cuda'), checkpoint_path=ckpt, particle='proton'),
                                     device='cuda', particle=particle)
    t_load = time.time() - t0
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.time()
    imgs = full_ddim(gen, moms, chunk).astype(np.float32)
    t_gen = time.time() - t0
    steps = gen.ddim_steps_standard
    del gen
    torch.cuda.empty_cache()
    log(f"LDM loaded in {t_load:.0f} s; generated {len(imgs)} images ({steps} DDIM steps, eta 0, chunk {chunk}) "
        f"in {t_gen:.0f} s ({len(imgs) / max(t_gen, 1e-9):.1f} images/s)")
    return imgs, steps, t_load, t_gen


def run_reco(sets, feature_sets, batch=256):
    """Reco ResNet predictions (N, 4: px, py, pz ≥ 0, |p|, MeV) per set; avgpool features for feature_sets."""
    import torch
    sys.path.insert(0, RECO_DIR)
    from ResNet import ResNet50
    device = torch.device('cuda')
    model = ResNet50(num_classes=3, channels=1, norm='batch')
    model.load_state_dict(torch.load(RECO_CKPT, map_location='cpu', weights_only=True)['model_state_dict'])
    model.to(device).eval()
    captured = {}
    model.avgpool.register_forward_hook(lambda m, i, o: captured.__setitem__('f', o.flatten(1)))
    preds, feats = {}, {}
    with torch.no_grad():
        for name, imgs in sets.items():
            p_out, f_out = [], []
            for i in range(0, len(imgs), batch):
                x = torch.as_tensor(imgs[i:i + batch], dtype=torch.float32, device=device).unsqueeze(1)
                o = model(x).double().cpu().numpy() * RECO_SCALE
                px, py, pm = o[:, 0], o[:, 1], o[:, 2]
                p_out.append(np.stack([px, py, np.sqrt(np.clip(pm ** 2 - px ** 2 - py ** 2, 0, None)), pm], 1))
                if name in feature_sets:
                    f_out.append(captured['f'].double().cpu().numpy())
            preds[name] = np.concatenate(p_out)
            if f_out:
                feats[name] = np.concatenate(f_out)
    del model
    torch.cuda.empty_cache()
    return preds, feats


def gaussian_stats(f):
    return f.mean(0), np.cov(f, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2):
    """‖μ1 − μ2‖² + Tr(S1 + S2 − 2 (S1^½ S2 S1^½)^½), via symmetric eigendecompositions."""
    w, v = np.linalg.eigh(s1)
    r = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = r @ s2 @ r
    ev = np.linalg.eigvalsh((m + m.T) / 2)
    d = mu1 - mu2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


def pixel_metrics(sets, pairs, log):
    """MMD² at the median-heuristic bandwidth and Sinkhorn divergences for each (a, b) pair."""
    import torch
    from geomloss import SamplesLoss
    dev = torch.device('cuda')
    X = {k: torch.as_tensor(v.reshape(len(v), -1), dtype=torch.float32, device=dev) for k, v in sets.items()}

    def sqd(a, b):
        return ((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T).clamp_min_(0).double()

    dvv = sqd(X['val'], X['val'])
    iu = torch.triu_indices(len(dvv), len(dvv), 1, device=dev)
    med = float(dvv[iu[0], iu[1]].sqrt().median())
    del iu
    out = {'median_dist_val': med, 'sigmas': [f * med for f in MMD_SIGMA_FACTORS],
           'sinkhorn_blur': SINKHORN_BLUR_FRAC * med}
    for a, b in pairs:
        daa = dvv if a == 'val' else sqd(X[a], X[a])
        dbb = dvv if b == 'val' else sqd(X[b], X[b])
        dab = sqd(X[a], X[b])
        n, m = len(daa), len(dbb)
        mmd = []
        for s in out['sigmas']:
            g = 1.0 / (2 * s * s)
            kaa = (torch.exp(-g * daa).sum() - n) / (n * (n - 1))
            kbb = (torch.exp(-g * dbb).sum() - m) / (m * (m - 1))
            kab = torch.exp(-g * dab).mean()
            mmd.append(float(kaa + kbb - 2 * kab))
        out[f'mmd2_{a}_{b}'] = mmd
        del daa, dbb, dab
        for p in (2, 1):
            loss = SamplesLoss('sinkhorn', p=p, blur=out['sinkhorn_blur'], scaling=0.9, debias=True,
                               backend='tensorized')
            out[f'sinkhorn_p{p}_{a}_{b}'] = float(loss(X[a], X[b]))
        torch.cuda.empty_cache()
        log(f"   pixel metrics {a}↔{b} done")
    return out


def nn_search(queries, train_dir, n_batches, k=NN_K, prefetch=8):
    """
    k nearest training images (L2, after the cut) for each query image, streaming batch files
    batch_0 … batch_{n_batches-1} through the GPU. Returns (distances (Q, k), global indices (Q, k),
    batch sizes in file order).
    """
    import torch
    dev = torch.device('cuda')
    q = torch.as_tensor(queries.reshape(len(queries), -1), dtype=torch.float32, device=dev)
    qn = (q * q).sum(1)
    best_d = torch.full((len(q), k), float('inf'), device=dev)
    best_i = torch.full((len(q), k), -1, dtype=torch.long, device=dev)
    sizes = []

    def load(b):
        return cut(np.load(os.path.join(train_dir, f'batch_{b}.npy')))

    off = 0
    with ThreadPoolExecutor(4) as ex:
        futs = deque(ex.submit(load, b) for b in range(min(prefetch, n_batches)))
        nxt = len(futs)
        while futs:
            x = futs.popleft().result()
            if nxt < n_batches:
                futs.append(ex.submit(load, nxt))
                nxt += 1
            t = torch.as_tensor(x.reshape(len(x), -1), device=dev)
            d2 = (qn[:, None] + (t * t).sum(1)[None] - 2 * q @ t.T).clamp_min_(0)
            idx = torch.arange(off, off + len(x), device=dev).expand(len(q), -1)
            cd, ci = torch.cat([best_d, d2], 1), torch.cat([best_i, idx], 1)
            best_d, j = torch.topk(cd, k, dim=1, largest=False)
            best_i = torch.gather(ci, 1, j)
            sizes.append(len(x))
            off += len(x)
    return best_d.sqrt().cpu().numpy(), best_i.cpu().numpy(), sizes


def fetch_train_images(train_dir, idx, sizes):
    """Training images (cut) at global indices idx (any shape), given the batch sizes in file order."""
    starts = np.concatenate([[0], np.cumsum(sizes)])
    flat = np.asarray(idx).ravel()
    out = np.zeros((len(flat), 64, 64), np.float32)
    b_of = np.searchsorted(starts, flat, side='right') - 1
    for b in np.unique(b_of):
        x = cut(np.load(os.path.join(train_dir, f'batch_{b}.npy'), mmap_mode='r')[:])
        sel = np.where(b_of == b)[0]
        out[sel] = x[flat[sel] - starts[b]]
    return out.reshape(np.shape(idx) + (64, 64))


# ── Statistics ───────────────────────────────────────────────────────────────────

def finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def ks(a, b):
    a, b = finite(a), finite(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = ks_2samp(a, b)
    return r.statistic, r.pvalue


def hist_counts(a, bins):
    """Counts with the last bin as overflow (values ≥ its lower edge)."""
    a = finite(a)
    return np.histogram(np.clip(a, bins[0], bins[-1] - 1e-9), bins)[0].astype(float)


def chi2_two_sample(a, b, bins):
    na, nb = hist_counts(a, bins), hist_counts(b, bins)
    Na, Nb = na.sum(), nb.sum()
    m = (na + nb) > 0
    chi = float(((np.sqrt(Nb / Na) * na[m] - np.sqrt(Na / Nb) * nb[m]) ** 2 / (na[m] + nb[m])).sum())
    ndf = int(m.sum()) - 1
    return chi, ndf, float(chi2_dist.sf(chi, ndf))


def sigma68(a):
    a = finite(a)
    return (np.percentile(a, 84) - np.percentile(a, 16)) / 2


def mean_sem(a):
    a = finite(a)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))


def reco_errors(pred, moms):
    """Per-event (relative |p| residual, xy angle error deg, pz-folded 3D angle deg) vs truth."""
    pm = np.linalg.norm(moms, axis=1)
    dp = (pred[:, 3] - pm) / pm
    axy = angle_between(pred[:, :2], moms[:, :2])
    a3 = angle_between(pred[:, :3], np.column_stack([moms[:, :2], np.abs(moms[:, 2])]))
    return dp, axy, a3


def kink_rates(obs):
    """{threshold: (rate, binomial error, k, n)} among tracks with length ≥ MIN_TRACK_LENGTH and a kink angle."""
    L, K = obs[:, OBS_KEYS.index('trk_len')], obs[:, OBS_KEYS.index('kink')]
    sel = np.isfinite(L) & (L >= MIN_TRACK_LENGTH) & np.isfinite(K)
    n = int(sel.sum())
    out = {}
    for t in KINK_THRESHOLDS:
        k = int((K[sel] >= t).sum())
        f = k / max(n, 1)
        out[t] = (f, np.sqrt(f * (1 - f) / max(n, 1)), k, n)
    return out


def dedx_profile(s, c, mask=None):
    """Mean dE per line point in each residual-range bin over the selected events (NaN if empty)."""
    if mask is not None:
        s, c = s[mask], c[mask]
    S, C = s.sum(0), c.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(C > 0, S / C, np.nan), C


# ── Report ───────────────────────────────────────────────────────────────────────

def write_report(D, log):
    meta = json.loads(str(D['meta']))
    dist = json.loads(str(D['dist']))
    moms, ke = D['moms'], kinetic_energy(D['moms'])
    o_r, o_g = D['obs_real'], D['obs_gen']
    N = len(moms)
    log(f"LDM fidelity (proton)  {meta['date']}" + (f"  [redrawn from the .npz {D['_replot_date']}]"
                                                    if '_replot_date' in D else ''))
    log(f"config     {meta['ldm_config']}")
    log(f"checkpoint {meta['ckpt']}  (modified {meta['ckpt_mtime']})")
    log(f"val data   {meta['val_dir']}, N = {N}, event_offset {meta['event_offset']}, KE {ke.min():.1f}–{ke.max():.1f} MeV")
    log(f"train data {meta['train_dir']}: floor sample = events 0–{meta['n_train_floor'] - 1}; NN scan over "
        f"{meta['nn_train_batches']} batch files ({meta['n_nn_train']} images)")
    log(f"generated: one {meta['ddim_steps']}-step DDIM sample (eta 0) per val event at its true momentum, "
        f"seed {meta['seed']}, chunk {meta['chunk']} (the noise depends on seed and chunk)")
    log(f"PIXEL CUT: the generator zeroes pixels < {PIXEL_CUT} MeV; real val and training images (stored ≥ 0.005 MeV)\n"
        f"           get the same {PIXEL_CUT} MeV cut before every comparison (reco 'uncut' line is the only exception)")
    log(f"timing (s): " + ', '.join(f"{k} {v:.0f}" for k, v in meta['timing'].items()))
    log('')

    # 1. Observables
    log("1. Observables, real (val, cut) vs generated, event-matched")
    log(f"   track observables need ≥ {MIN_PIXELS} lit pixels; DBSCAN eps {DBSCAN_EPS} largest cluster, unweighted PCA;"
        f" angle oriented outward from ({CENTER:g}, {CENTER:g})")
    for k in OBS_KEYS[:6]:
        i = OBS_KEYS.index(k)
        r, g = o_r[:, i], o_g[:, i]
        log(f"   {OBS_LABELS[k]}  (defined: real {np.isfinite(r).mean():.1%}, gen {np.isfinite(g).mean():.1%})")
        log(f"     {'KE bin (MeV)':<14} {'n':>5} {'real med':>9} {'gen med':>9} {'gen/real':>9} {'KS D':>7} {'KS p':>9}")
        for lo, hi in [(KE_BINS[0], KE_BINS[-1])] + list(zip(KE_BINS[:-1], KE_BINS[1:])):
            m = (ke >= lo) & (ke < hi) if hi < KE_BINS[-1] else (ke >= lo) & (ke <= hi)
            if not m.any():
                continue
            mr, mg = np.nanmedian(r[m]), np.nanmedian(g[m])
            D_, p_ = ks(r[m], g[m])
            name = 'all' if (lo, hi) == (KE_BINS[0], KE_BINS[-1]) else f'{lo:.0f}–{hi:.0f}'
            log(f"     {name:<14} {m.sum():>5} {mr:9.3f} {mg:9.3f} {mg / mr if mr else np.nan:9.3f} {D_:7.3f} {p_:9.2g}")
        both = np.isfinite(r) & np.isfinite(g)
        if k in ('edep', 'lit', 'pca_len', 'trk_len') and both.sum() > 2:
            rel = (g[both] - r[both]) / np.where(r[both] != 0, r[both], np.nan)
            mu, se = mean_sem(rel)
            log(f"     event-matched: Pearson r(real, gen) = {np.corrcoef(r[both], g[both])[0, 1]:.3f}; "
                f"(gen − real)/real mean {mu:+.3f} ± {se:.3f}, median {np.nanmedian(rel):+.3f}")
        if k == 'angle_err':
            for lbl, a in (('real', r), ('gen', g)):
                a = finite(a)
                log(f"     {lbl}: median {np.median(a):.2f}°, 68% {np.percentile(a, 68):.2f}°, "
                    f"> 30° {np.mean(a > 30):.2%}, > 90° (orientation flip) {np.mean(a > 90):.2%}")
    for k, bins in (('pca_len', LEN_BINS), ('pca_wid', WID_BINS), ('trk_len', LEN_BINS)):
        i = OBS_KEYS.index(k)
        chi, ndf, p = chi2_two_sample(o_r[:, i], o_g[:, i], bins)
        log(f"   χ² {OBS_LABELS[k]:<28} {chi:8.1f} / {ndf} ndf = {chi / max(ndf, 1):.2f}  (p = {p:.2g}; "
            f"{bins[1] - bins[0]:g} px bins from {bins[0]:g}, overflow ≥ {bins[-2]:g})")

    # dE/dx
    pr, cr = dedx_profile(D['dedx_sum_real'], D['dedx_cnt_real'])
    pg, cg = dedx_profile(D['dedx_sum_gen'], D['dedx_cnt_gen'])
    x = (RR_BINS[:-1] + RR_BINS[1:]) / 2
    log("   dE/dx (energy in a 5×5 box per Bresenham point of the PCA line, MeV) vs residual range "
        "(px from the far end × true pT/|p|)")
    ok = np.isfinite(pr) & np.isfinite(pg) & (cr >= 50) & (cg >= 50)
    log(f"     peak: real {np.nanmax(pr[ok]):.3f} MeV at {x[ok][np.nanargmax(pr[ok])]:.1f} px, "
        f"gen {np.nanmax(pg[ok]):.3f} MeV at {x[ok][np.nanargmax(pg[ok])]:.1f} px (bins with ≥ 50 points in both)")
    for lo, hi in ((0, 3), (3, 8), (8, 20), (20, 40)):
        m = ok & (x >= lo) & (x < hi)
        if m.any():
            sr, sg = D['dedx_sum_real'].sum(0)[m].sum() / cr[m].sum(), D['dedx_sum_gen'].sum(0)[m].sum() / cg[m].sum()
            log(f"     residual range {lo:>2}–{hi:<2} px: real {sr:.3f}, gen {sg:.3f}, gen/real {sg / sr:.3f}")
    log(f"     max |gen/real − 1| over those bins: {np.nanmax(np.abs(pg[ok] / pr[ok] - 1)):.3f}")
    log('')

    # 2. Kinks
    kr, kg = kink_rates(o_r), kink_rates(o_g)
    log(f"2. Kink rates: two-segment kink angle ≥ θ, among tracks with Dijkstra length ≥ {MIN_TRACK_LENGTH:g} px "
        f"and a defined kink angle")
    log(f"   eligible: real {kr[KINK_THRESHOLDS[0]][3]}/{N}, gen {kg[KINK_THRESHOLDS[0]][3]}/{N}. "
        f"Straight tracks give a few degrees from pixelization (up to ~20° for wide tracks)")
    for t in KINK_THRESHOLDS:
        (fr, er, a, n), (fg, eg, b, m) = kr[t], kg[t]
        z = (fg - fr) / np.hypot(er, eg) if np.hypot(er, eg) > 0 else np.nan
        log(f"   ≥ {t:>2}°: real {fr:6.2%} ± {er:.2%} ({a}/{n}), gen {fg:6.2%} ± {eg:.2%} ({b}/{m}), "
            f"gen/real {fg / fr if fr else np.nan:.2f}, z = {z:+.1f}")
    i = OBS_KEYS.index('kink')
    D_, p_ = ks(o_r[:, i], o_g[:, i])
    log(f"   kink-angle distribution (all defined): median real {np.nanmedian(o_r[:, i]):.1f}°, "
        f"gen {np.nanmedian(o_g[:, i]):.1f}°, KS D {D_:.3f} (p {p_:.2g})")
    log('')

    # 3. Reco
    log(f"3. Conditioning fidelity: reco ResNet50 ({RECO_CKPT}) vs the true momentum")
    log(f"   {'images':<26} {'|p| bias':>9} {'|p| σ68':>8} {'xy med':>8} {'xy 68%':>8} {'3D med':>8} {'3D 68%':>8}"
        "   (|p|: (reco − true)/true; angles in deg, 3D pz-folded)")
    errs = {}
    for name, key in (('real (val, cut)', 'reco_real'), ('generated', 'reco_gen'),
                      ('real (val, uncut)', 'reco_real_uncut')):
        dp, axy, a3 = errs[key] = reco_errors(D[key], moms)
        log(f"   {name:<26} {np.median(dp):+9.4f} {sigma68(dp):8.4f} {np.median(axy):8.2f} {np.percentile(axy, 68):8.2f} "
            f"{np.median(a3):8.2f} {np.percentile(a3, 68):8.2f}")
    dp, axy, a3 = reco_errors(D['reco_train'], D['train_moms'])
    log(f"   {'train sample (cut)':<26} {np.median(dp):+9.4f} {sigma68(dp):8.4f} {np.median(axy):8.2f} "
        f"{np.percentile(axy, 68):8.2f} {np.median(a3):8.2f} {np.percentile(a3, 68):8.2f}")
    (dr, xr, ar), (dg, xg, ag) = errs['reco_real'], errs['reco_gen']
    pm = np.linalg.norm(moms, axis=1)
    for lbl, d in (('reco |p| (gen − real)/true', (D['reco_gen'][:, 3] - D['reco_real'][:, 3]) / pm),
                   ('|abs |p| residual| gen − real', np.abs(dg) - np.abs(dr)),
                   ('xy angle error gen − real (deg)', xg - xr),
                   ('3D angle error gen − real (deg)', ag - ar)):
        mu, se = mean_sem(d)
        log(f"   paired {lbl:<32} mean {mu:+.4f} ± {se:.4f} (SEM), median {np.median(d):+.4f}, "
            f"P(gen > real) {np.mean(d > 0):.1%}")
    log('')

    # 4. Distribution level
    log("4. Distribution level (N each; gen↔val is momentum-matched, gen↔train and train↔val are not;\n"
        "   train↔val is the floor: what two independent real samples score)")
    log(f"   ResNet-FD (Fréchet distance of 2048-d avgpool features of the reco ResNet; SSNet-FID analog):")
    for a, b in (('gen', 'val'), ('gen', 'train'), ('train', 'val')):
        log(f"     {a + '↔' + b:<14} {dist[f'fd_{a}_{b}']:10.4f}")
    s = dist['sigmas']
    log(f"   pixel-space MMD² (unbiased; Gaussian kernel, σ = median pairwise L2 among val images = "
        f"{dist['median_dist_val']:.3f} MeV, also σ/2 and 2σ):")
    log(f"     {'pair':<14}" + ''.join(f"{'σ=' + format(v, '.2f'):>14}" for v in s))
    for a, b in (('gen', 'val'), ('gen', 'train'), ('train', 'val')):
        log(f"     {a + '↔' + b:<14}" + ''.join(f"{v:14.3e}" for v in dist[f'mmd2_{a}_{b}']))
    log(f"   Sinkhorn divergence (geomloss, debiased, blur = {SINKHORN_BLUR_FRAC} × median distance = "
        f"{dist['sinkhorn_blur']:.3f} MeV, scaling 0.9):")
    for a, b in (('gen', 'val'), ('gen', 'train'), ('train', 'val')):
        s2, s1 = dist[f'sinkhorn_p2_{a}_{b}'], dist[f'sinkhorn_p1_{a}_{b}']
        log(f"     {a + '↔' + b:<14} p=2: S = {s2:.4f} MeV² (√(2S) = {np.sqrt(max(2 * s2, 0)):.3f} MeV, W2 analog); "
            f"p=1: S = {s1:.4f} MeV (≈ W1)")
    log('')

    # 5. Memorization
    log(f"5. Memorization / mode collapse: L2 distance (MeV, cut images) to the nearest of "
        f"{meta['n_nn_train']} training images")
    if D['nn_d_gen'].size:
        dg_, dv_ = D['nn_d_gen'][:, 0], D['nn_d_val'][:, 0]
        p1 = np.percentile(dv_, 1)
        D_, p_ = ks(dg_, dv_)
        log(f"   median NN distance: generated {np.median(dg_):.3f}, val {np.median(dv_):.3f} "
            f"(gen/val {np.median(dg_) / np.median(dv_):.3f}); KS D {D_:.3f} (p {p_:.2g})")
        log(f"   1st / 5th percentile: generated {np.percentile(dg_, 1):.3f} / {np.percentile(dg_, 5):.3f}, "
            f"val {p1:.3f} / {np.percentile(dv_, 5):.3f}")
        log(f"   generated closer to a training image than the val 1st percentile ({p1:.3f}): "
            f"{np.mean(dg_ < p1):.2%} (≈ 1% expected without memorization); "
            f"min distance gen {dg_.min():.3f}, val {dv_.min():.3f}")
        log(f"   neighbor figure: generated events {D['nn_show_idx'].tolist()} (NN-distance quantiles {list(NN_SHOW_Q)}%)")
    else:
        log("   skipped (--nn_train_batches 0)")


# ── Plots ────────────────────────────────────────────────────────────────────────

def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def _step(ax, a, bins, color, label, ls='-', lw=1.8):
    a = finite(a)
    w = np.full(len(a), 1.0 / max(len(a), 1))
    ax.hist(np.clip(a, bins[0], bins[-1] - 1e-9), bins, weights=w, histtype='step', color=color, lw=lw,
            ls=ls, label=label)


def plot_samples(D, path, n=8):
    imgs, gen, moms = D['imgs_real'], D['imgs_gen'], D['moms']
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.5))
    for i in range(n):
        vmax = max(imgs[i].max(), gen[i].max(), 0.1)
        ke = kinetic_energy(moms[i:i + 1])[0]
        for ax, im, lbl in ((axes[0, i], imgs[i], f'KE {ke:.0f} MeV, Σ {imgs[i].sum():.0f}'),
                            (axes[1, i], gen[i], f'Σ {gen[i].sum():.0f} MeV')):
            ax.imshow(np.where(im > 0, im, np.nan), cmap='viridis', norm=LogNorm(vmin=PIXEL_CUT, vmax=vmax))
            ax.set_title(lbl, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel('real (cut)', fontsize=10)
    axes[1, 0].set_ylabel('LDM at true p', fontsize=10)
    fig.suptitle('Proton val events and LDM samples at the same momentum (pixel energy, log scale, ≥ 0.05 MeV)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_observables(D, path):
    o_r, o_g = D['obs_real'], D['obs_gen']
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    axes = axes.ravel()
    col = {k: OBS_KEYS.index(k) for k in OBS_KEYS}

    def auto_bins(k, n=50):
        a = np.concatenate([finite(o_r[:, col[k]]), finite(o_g[:, col[k]])])
        return np.linspace(np.percentile(a, 0.1), np.percentile(a, 99.9), n + 1)

    specs = [('edep', auto_bins('edep'), False), ('lit', auto_bins('lit'), False),
             ('pca_len', LEN_BINS, False), ('pca_wid', WID_BINS, True), ('trk_len', LEN_BINS, False)]
    for ax, (k, bins, logy) in zip(axes, specs):
        _step(ax, o_r[:, col[k]], bins, C_REAL, 'real (val)')
        _step(ax, o_g[:, col[k]], bins, C_GEN, 'generated')
        ax.set_xlabel(OBS_LABELS[k] + (' (last bin: overflow)' if bins is LEN_BINS or bins is WID_BINS else ''))
        if k in ('pca_len', 'pca_wid', 'trk_len'):
            chi, ndf, _ = chi2_two_sample(o_r[:, col[k]], o_g[:, col[k]], bins)
            ax.text(0.97, 0.95, f'χ²/ndf = {chi:.0f}/{ndf}', transform=ax.transAxes, ha='right', va='top', fontsize=9)
        if logy:
            ax.set_yscale('log')
    ax = axes[5]
    bins = np.geomspace(0.1, 180, 50)
    for a, c, lbl in ((o_r, C_REAL, 'real (val)'), (o_g, C_GEN, 'generated')):
        _step(ax, np.clip(a[:, col['angle_err']], 0.1, None), bins, c, lbl)
    ax.set_xscale('log')
    ax.set_xlabel(OBS_LABELS['angle_err'])
    ax = axes[6]
    bins = np.linspace(0, 120, 49)
    for a, c, lbl in ((o_r, C_REAL, 'real (val)'), (o_g, C_GEN, 'generated')):
        L = a[:, col['trk_len']]
        _step(ax, a[(L >= MIN_TRACK_LENGTH), col['kink']], bins, c, lbl)
    ax.set_yscale('log')
    ax.set_xlabel(f'kink angle (deg), tracks ≥ {MIN_TRACK_LENGTH:g} px')
    ax = axes[7]
    for a, c, lbl, dx in ((o_r, C_REAL, 'real (val)', -0.6), (o_g, C_GEN, 'generated', 0.6)):
        kr = kink_rates(a)
        t = np.array(KINK_THRESHOLDS, float)
        f = np.array([kr[x][0] for x in KINK_THRESHOLDS])
        e = np.array([kr[x][1] for x in KINK_THRESHOLDS])
        n = np.array([kr[x][3] for x in KINK_THRESHOLDS])
        z = f == 0
        ax.errorbar(t[~z] + dx, f[~z], yerr=e[~z], fmt='o', ms=6, color=c, capsize=3, label=lbl)
        if z.any():   # no kinks: draw the one-event level (1/n) as an upper-limit marker
            ax.plot(t[z] + dx, 1.0 / np.maximum(n[z], 1), 'v', ms=7, color=c, mfc='none')
    ax.set_yscale('log')
    ax.set_xticks(KINK_THRESHOLDS)
    ax.set_xlabel('kink-angle threshold θ (deg)')
    ax.set_ylabel('fraction with kink ≥ θ  (▽: none; drawn at 1/n)')
    for ax in axes:
        _style(ax)
    for ax in axes[:7]:
        ax.set_ylabel('fraction of events')
    axes[7].legend(frameon=False, loc='upper right')
    fig.suptitle('Proton observables: real val events vs LDM samples at the same momenta '
                 '(both with the 0.05 MeV pixel cut)', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vs_ke(D, path):
    ke = kinetic_energy(D['moms'])
    o_r, o_g = D['obs_real'], D['obs_gen']
    centers = (KE_BINS[:-1] + KE_BINS[1:]) / 2
    keys = ['edep', 'pca_len', 'trk_len']
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    ratios = {}
    for ax, k in zip(axes, keys):
        i = OBS_KEYS.index(k)
        meds = {}
        for a, c, lbl, dx in ((o_r, C_REAL, 'real (val)', -0.6), (o_g, C_GEN, 'generated', 0.6)):
            q = np.array([np.nanpercentile(a[(ke >= lo) & (ke < hi + (hi == KE_BINS[-1])), i], [25, 50, 75])
                          for lo, hi in zip(KE_BINS[:-1], KE_BINS[1:])])
            meds[lbl] = q[:, 1]
            ax.errorbar(centers + dx, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt='o-', ms=6,
                        color=c, lw=1.8, capsize=3, label=lbl)
        ratios[k] = meds['generated'] / meds['real (val)']
        ax.set_xlabel('kinetic energy (MeV)')
        ax.set_ylabel(OBS_LABELS[k] + ', median (IQR)')
    ax = axes[3]
    for k, ls, m in zip(keys, ('-', '--', ':'), ('o', 's', '^')):
        ax.plot(centers, ratios[k], ls=ls, marker=m, ms=6, color=C_GEN, lw=1.8, label=OBS_LABELS[k].split(' (')[0])
    ax.axhline(1, color=C_REAL, lw=0.8)
    ax.set_xlabel('kinetic energy (MeV)')
    ax.set_ylabel('median ratio generated / real')
    ax.legend(frameon=False, fontsize=8, loc='best')
    for ax in axes:
        _style(ax)
        ax.set_xticks(centers)
    axes[0].legend(frameon=False)
    fig.suptitle('Energy and range vs kinetic energy (10 MeV bins), real vs generated at the same momenta', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dedx(D, path):
    ke = kinetic_energy(D['moms'])
    x = (RR_BINS[:-1] + RR_BINS[1:]) / 2
    sel = [('all KE', np.ones(len(ke), bool)), ('KE 50–70 MeV', ke < 70), ('KE 80–100 MeV', ke >= 80)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
    for j, (title, m) in enumerate(sel):
        pr, cr = dedx_profile(D['dedx_sum_real'], D['dedx_cnt_real'], m)
        pg, cg = dedx_profile(D['dedx_sum_gen'], D['dedx_cnt_gen'], m)
        ok = (cr >= 20) & (cg >= 20)
        axes[0, j].plot(x[ok], pr[ok], '-', color=C_REAL, lw=2, label='real (val)')
        axes[0, j].plot(x[ok], pg[ok], '-', color=C_GEN, lw=2, label='generated')
        axes[0, j].set_title(f'{title} ({m.sum()} events)', fontsize=10)
        axes[1, j].plot(x[ok], pg[ok] / pr[ok], '-', color=C_GEN, lw=1.8)
        axes[1, j].axhline(1, color=C_REAL, lw=0.8)
        axes[1, j].set_ylim(0.7, 1.3)
        axes[1, j].set_xlabel('residual range (px from the far end × true pT/|p|)')
    axes[0, 0].set_ylabel('mean energy in 5×5 box\nper line point (MeV)')
    axes[1, 0].set_ylabel('generated / real')
    axes[0, 0].legend(frameon=False)
    for ax in axes.ravel():
        _style(ax)
    fig.suptitle('dE/dx along the PCA line (Bragg peak at small residual range); bins with ≥ 20 points in both',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reco(D, path):
    moms = D['moms']
    sets = [('reco_real', C_REAL, '-', 'real (val, cut)'), ('reco_gen', C_GEN, '-', 'generated'),
            ('reco_real_uncut', C_REF, '--', 'real (val, uncut)')]
    errs = {k: reco_errors(D[k], moms) for k, _, _, _ in sets}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    allp = np.concatenate([errs[k][0] for k, _, _, _ in sets])
    lim = np.percentile(np.abs(allp), 99.5)
    bins = [np.linspace(-lim, lim, 61), np.geomspace(0.05, 180, 50), np.geomspace(0.05, 180, 50)]
    xl = ['reco |p| residual (reco − true) / true', 'reco xy angle error (deg)', 'reco 3D angle error, pz-folded (deg)']
    for j in range(3):
        for k, c, ls, lbl in sets:
            _step(axes[j], np.clip(errs[k][j], bins[j][0], None), bins[j], c, lbl, ls=ls)
        axes[j].set_xlabel(xl[j])
        axes[j].set_ylabel('fraction of events')
        if j:
            axes[j].set_xscale('log')
    pm = np.linalg.norm(moms, axis=1)
    pb = np.linspace(np.percentile(pm, 0.5), np.percentile(pm, 99.5), 9)
    pc = (pb[:-1] + pb[1:]) / 2
    ax = axes[3]
    for k, c, ls, lbl in sets[:2]:
        q = np.array([np.percentile(D[k][(pm >= lo) & (pm < hi), 3] - pm[(pm >= lo) & (pm < hi)], [16, 50, 84])
                      if ((pm >= lo) & (pm < hi)).any() else [np.nan] * 3 for lo, hi in zip(pb[:-1], pb[1:])])
        ax.plot(pc, q[:, 1], 'o-', color=c, ms=6, lw=1.8, label=lbl)
        ax.fill_between(pc, q[:, 0], q[:, 2], color=c, alpha=0.15, lw=0)
    ax.axhline(0, color=C_REAL, lw=0.8)
    ax.set_xlabel('true |p| (MeV/c)')
    ax.set_ylabel('reco |p| − true |p| (MeV/c), median (16–84%)')
    for ax in axes:
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('Conditioning fidelity: the reco ResNet on real and generated images, scored against the true '
                 'momentum', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_nn(D, path):
    if not D['nn_d_gen'].size:
        return
    dg, dv = D['nn_d_gen'][:, 0], D['nn_d_val'][:, 0]
    show, nb = D['nn_show_idx'], D['nn_show_imgs']
    gen = D['nn_show_gen']
    fig = plt.figure(figsize=(12, 15.5))
    gs = GridSpec(2, 1, height_ratios=[1, 3.6], hspace=0.12, top=0.965, bottom=0.02, figure=fig)
    ax = fig.add_subplot(gs[0])
    bins = np.linspace(0, np.percentile(np.concatenate([dg, dv]), 99.5), 60)
    _step(ax, dv, bins, C_REAL, 'val → nearest training image')
    _step(ax, dg, bins, C_GEN, 'generated → nearest training image')
    p1 = np.percentile(dv, 1)
    ax.axvline(p1, color=C_REAL, lw=0.8, ls=':')
    ax.text(p1, ax.get_ylim()[1] * 0.95, ' val 1st pct.', fontsize=8, va='top')
    ax.set_xlabel('L2 distance to the nearest training image (MeV)')
    ax.set_ylabel('fraction of images')
    ax.legend(frameon=False)
    _style(ax)
    sub = GridSpecFromSubplotSpec(len(show), NN_K + 1, subplot_spec=gs[1], wspace=0.05, hspace=0.25)
    for r, i in enumerate(show):
        row = [gen[r]] + list(nb[r])
        vmax = max(max(im.max() for im in row), 0.1)
        for c, im in enumerate(row):
            a = fig.add_subplot(sub[r, c])
            a.imshow(np.where(im > 0, im, np.nan), cmap='viridis', norm=LogNorm(vmin=PIXEL_CUT, vmax=vmax))
            a.set_xticks([])
            a.set_yticks([])
            if c == 0:
                a.set_title(f'generated #{i}', fontsize=8, color=C_GEN)
                for s in a.spines.values():
                    s.set_edgecolor(C_GEN)
                    s.set_linewidth(2)
            else:
                a.set_title(f'NN {c}: d = {D["nn_d_gen"][i, c - 1]:.2f}', fontsize=8)
    fig.suptitle('Memorization check: generated images and their 5 nearest training images (L2, cut images)',
                 fontsize=11, y=0.995)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def make_outputs(D, out_dir):
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    write_report(D, log)
    with open(os.path.join(out_dir, 'ldm_fidelity.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    plot_samples(D, os.path.join(out_dir, f'{PNG}_samples.png'))
    plot_observables(D, os.path.join(out_dir, f'{PNG}_observables.png'))
    plot_vs_ke(D, os.path.join(out_dir, f'{PNG}_vs_ke.png'))
    plot_dedx(D, os.path.join(out_dir, f'{PNG}_dedx.png'))
    plot_reco(D, os.path.join(out_dir, f'{PNG}_reco.png'))
    plot_nn(D, os.path.join(out_dir, f'{PNG}_nn.png'))
    print(f"Wrote {out_dir}")


# ── Main ─────────────────────────────────────────────────────────────────────────

def default_workers():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(16, n - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=4096, help='val events (one generated image each)')
    ap.add_argument('--event_offset', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=128, help='DDIM batch size')
    ap.add_argument('--nn_train_batches', type=int, default=400,
                    help='training batch files (128 images each) for the nearest-neighbor scan; 0 skips part 5')
    ap.add_argument('--workers', type=int, default=default_workers(), help='CPU processes for the observables')
    ap.add_argument('--ckpt', default=None, help='LDM checkpoint (default: models.proton in configs/paths.yaml)')
    ap.add_argument('--out_dir', default=SCRIPT_DIR)
    ap.add_argument('--replot', action='store_true', help='redraw figures and the .txt from the .npz (CPU only)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, 'ldm_fidelity.npz')

    if args.replot:
        with np.load(npz_path, allow_pickle=False) as z:
            D = {k: z[k] for k in z.files}
        D['_replot_date'] = time.strftime('%Y-%m-%d %H:%M')
        make_outputs(D, args.out_dir)
        return

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False    # TF32 matmuls would blur small L2 distances
    from common.datasets import load_single_track_events
    from protoninfer.paths import load_paths, model_paths, resolve_path

    timing = {}
    cfg_path, ckpt = model_paths('proton')
    ckpt = args.ckpt or resolve_path(ckpt)
    val_dir = resolve_path(load_paths().datasets['val'])
    train_dir = os.path.join(os.path.dirname(val_dir.rstrip('/')), 'edep_train')
    print(f"checkpoint {ckpt}\nval {val_dir}\ntrain {train_dir}", flush=True)

    t0 = time.time()
    ev = load_single_track_events(val_dir, args.n, event_offset=args.event_offset)
    raw = np.stack([e[0] for e in ev]).astype(np.float32)
    moms = np.array([e[1] for e in ev], dtype=np.float64)
    real = cut(raw)
    ev = load_single_track_events(train_dir, args.n, event_offset=0)
    train = cut(np.stack([e[0] for e in ev]))
    train_moms = np.array([e[1] for e in ev], dtype=np.float64)
    del ev
    timing['load data'] = time.time() - t0

    gen, steps, timing['LDM load'], timing['generation'] = generate(ckpt, moms, args.chunk, args.seed, print)

    # CPU observables in worker processes while the GPU stages run
    t_obs = time.time()
    jobs = list(zip(real, moms)) + list(zip(gen, moms))
    pool = async_res = None
    if args.workers > 1:
        # fork: workers run numpy/scipy only and never touch CUDA (as with DataLoader workers)
        pool = mp.get_context('fork').Pool(args.workers, initializer=_init_worker)
        async_res = pool.map_async(observe, jobs, chunksize=16)

    t0 = time.time()
    preds, feats = run_reco({'real': real, 'gen': gen, 'real_uncut': raw, 'train': train},
                            feature_sets=('real', 'gen', 'train'))
    timing['reco'] = time.time() - t0
    t0 = time.time()
    stats = {k: gaussian_stats(v) for k, v in feats.items()}
    dist = {}
    for a, b in (('gen', 'val'), ('gen', 'train'), ('train', 'val')):
        sa, sb = stats['real' if a == 'val' else a], stats['real' if b == 'val' else b]
        dist[f'fd_{a}_{b}'] = frechet_distance(sa[0], sa[1], sb[0], sb[1])
    timing['ResNet-FD'] = time.time() - t0
    t0 = time.time()
    dist.update(pixel_metrics({'val': real, 'gen': gen, 'train': train},
                              (('gen', 'val'), ('gen', 'train'), ('train', 'val')), print))
    timing['MMD + Sinkhorn'] = time.time() - t0

    t0 = time.time()
    n_files = 0
    while os.path.exists(os.path.join(train_dir, f'batch_{n_files}.npy')):
        n_files += 1
    nn_batches = min(args.nn_train_batches, n_files)
    if nn_batches > 0:
        d, i, sizes = nn_search(np.concatenate([gen, real]), train_dir, nn_batches)
        nn_d_gen, nn_i_gen, nn_d_val, nn_i_val = d[:len(gen)], i[:len(gen)], d[len(gen):], i[len(gen):]
        order = np.argsort(nn_d_gen[:, 0])
        show = order[np.minimum((np.array(NN_SHOW_Q) / 100 * len(order)).astype(int), len(order) - 1)]
        nn_show_imgs = fetch_train_images(train_dir, nn_i_gen[show], sizes)
        n_nn = int(sum(sizes))
    else:
        nn_d_gen = nn_d_val = np.zeros((0, NN_K))
        nn_i_gen = nn_i_val = np.zeros((0, NN_K), int)
        show, nn_show_imgs, n_nn = np.zeros(0, int), np.zeros((0, NN_K, 64, 64), np.float32), 0
    timing['nearest neighbors'] = time.time() - t0

    t0 = time.time()
    if pool is not None:
        results = async_res.get()
        pool.close()
        pool.join()
    else:
        results = [observe(j) for j in jobs]
    (obs_r, s_r, c_r), (obs_g, s_g, c_g) = collect_observables(results, 2)
    timing['observables (wait after GPU stages)'] = time.time() - t0
    timing['observables (wall, from start)'] = time.time() - t_obs

    meta = {'date': time.strftime('%Y-%m-%d %H:%M'), 'ckpt': ckpt, 'ldm_config': cfg_path,
            'ckpt_mtime': time.ctime(os.path.getmtime(ckpt)), 'val_dir': val_dir, 'train_dir': train_dir,
            'n': args.n, 'event_offset': args.event_offset, 'seed': args.seed, 'chunk': args.chunk,
            'ddim_steps': steps, 'nn_train_batches': nn_batches, 'n_nn_train': n_nn,
            'n_train_floor': len(train), 'workers': args.workers, 'reco_ckpt': RECO_CKPT, 'timing': timing}
    D = dict(meta=np.array(json.dumps(meta)), dist=np.array(json.dumps(dist)), moms=moms, train_moms=train_moms,
             obs_keys=np.array(OBS_KEYS), obs_real=obs_r, obs_gen=obs_g,
             dedx_sum_real=s_r, dedx_cnt_real=c_r, dedx_sum_gen=s_g, dedx_cnt_gen=c_g, rr_bins=RR_BINS,
             reco_real=preds['real'], reco_gen=preds['gen'], reco_real_uncut=preds['real_uncut'],
             reco_train=preds['train'],
             feat_mu_val=stats['real'][0].astype(np.float32), feat_mu_gen=stats['gen'][0].astype(np.float32),
             feat_mu_train=stats['train'][0].astype(np.float32),
             nn_d_gen=nn_d_gen.astype(np.float32), nn_i_gen=nn_i_gen, nn_d_val=nn_d_val.astype(np.float32),
             nn_i_val=nn_i_val, nn_show_idx=show, nn_show_gen=gen[show], nn_show_imgs=nn_show_imgs,
             imgs_real=real[:64], imgs_gen=gen[:64])
    np.savez_compressed(npz_path, **D)
    make_outputs(D, args.out_dir)


if __name__ == '__main__':
    main()
