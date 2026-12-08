"""
sw_threshold.py

Calibrates the sliced-Wasserstein (SW1) early-stopping threshold for the inference
loop, using the EMD threshold (min_distance = 0.05) as the reference.

The loop stops when the *best-of-batch* loss — min over avg_grad_batch_size
gradient-mode LDM samples at the current momentum vs. the real target image —
drops below min_distance.  This script reproduces exactly that statistic:

  for each of N_EVENTS real val images (true momentum p):
      for each perturbation mode   Δpx  : p + (±δ, 0, 0)
                                   Δpy  : p + (0, ±δ, 0)
                                   Δ|p| : p̂ · (|p| ± δ)      (direction fixed)
          for each δ in DELTAS (sign random per event):
              generate a batch of BATCH LDM samples at the perturbed momentum
              compute EMD and SW of every sample against the real target

δ = 0 is generated once per event and shared by all three modes.

From the [event, mode, δ, sample] loss tensors it reports:

  1. Noise floor      — best-of-batch loss at δ = 0 (the best the loop can ever do).
  2. EMD→SW mapping   — SW thresholds equivalent to EMD < 0.05 (pooled over modes):
                          quantile  : SW value with the same pass fraction as EMD < 0.05
                          agreement : SW cut maximizing agreement with the EMD < 0.05 decision
                        (A plain ratio rescale is NOT used: SW ≈ 0.63 × exact W1 throughout,
                        but the Sinkhorn divergence (blur=0.01) underestimates W1 strongly at
                        small distances — checked vs POT ot.emd2: Sinkhorn 0.03 ↔ exact 0.17 —
                        so SW/EMD grows as images get closer.)
  3. Δp resolution    — P(converged | δ) per mode, and the threshold that best separates
                        "close" (δ ≤ TOL_GOOD) from "far" (δ > TOL_BAD): Youden J, and the
                        loosest cut with false-pass rate P(pass | far) < MAX_FPR.
  4. Track length     — sections 1–3 split by target track length (lit pixels, terciles),
                        since shorter projected tracks give smaller distances.

Outputs (written next to this script)
  sw_threshold_results.npz
  plot_threshold_vs_dp_emd.png       — best-of-batch EMD vs δ, panels Δpx / Δpy / Δ|p|
  plot_threshold_vs_dp_sw.png        — same for SW
  plot_threshold_conv_rate_emd.png   — P(best EMD < thr | δ) vs thr, panels Δpx / Δpy / Δ|p|
  plot_threshold_conv_rate_sw.png    — same for SW
  plot_threshold_roc.png             — ROC (δ ≤ TOL_GOOD vs δ beyond TOL_BAD), EMD and SW overlaid,
                                       candidate thresholds marked; panels per mode + pooled

Offset units (--offsets)
  mev  (default)  δ in MeV/c; "far" is δ > tol_bad          (defaults: close ≤ 10, far > 25)
  pct             δ in % of the true |p| (Δpx / Δpy shift by δ/100·|p| MeV/c, Δ|p| scales |p|
                  by 1 ± δ/100); "far" is δ ≥ tol_bad         (defaults: close ≤ 1 %, far ≥ 5 %)
                  Outputs get a _pct suffix (sw_threshold_pct_results.npz, plot_threshold_*_pct.png).

Dual projection (--dual)
  Reproduces the dual-projection loop's stopping statistic (_run_dual_proj_sgd): targets are
  (xy, xz) pairs from the dual-projection dataset; at each momentum BATCH xy samples
  generator(px, py, pz) and BATCH xz samples generator(px, pz, py) are drawn, paired by
  index, and the loss is L(xy_b, xy_tgt) + L(xz_b, xz_tgt), min over b.  Adds a Δpz mode
  (pz is visible in the xz view).  The old and new single-projection thresholds (OLD_THR,
  NEW_THR) are compared on this summed loss, alongside the dual-calibrated Youden / FPR-cap
  cuts.  Outputs get a _dual suffix (before _pct).

Usage
  python sw_threshold.py                     # compute + plot (GPU)
  python sw_threshold.py --offsets pct       # fractional offsets, close ≤ 1 %, far ≥ 5 %
  python sw_threshold.py --dual --offsets pct   # dual-projection (xy + xz) summed loss
  python sw_threshold.py --plot_only         # re-plot from sw_threshold_results.npz
  python sw_threshold.py --n_events 50 --deltas 0 10 25 50 100
"""

import os
import sys
import time
import argparse
sys.path.insert(0, '/n/home11/zimani/inference_loop')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR  = os.path.dirname(os.path.abspath(__file__))
VAL_DIR  = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
DUAL_DIR = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz"
EMD_THR  = 0.05                       # current EMD min_distance
EMD_BLUR = 0.01                       # emd_loss_with_gradients default
# Single-projection min_distance values (protoninfer/losses.py _DEFAULT_MIN_DISTANCE):
# OLD = before the --offsets pct calibration, NEW = current defaults
OLD_THR  = {'EMD': 0.056,  'SW': 0.14}
NEW_THR  = {'EMD': 0.0165, 'SW': 0.064}
MODE_LABELS = {'px': 'Δpx', 'py': 'Δpy', 'pz': 'Δpz', 'pmag': 'Δ|p|'}
MIN_PMAG = 50.0                       # Δ|p| mode never shrinks |p| below this (MeV/c)

DEFAULTS = {   # deltas, tol_good, tol_bad per offset unit
    'mev': ([0, 5, 10, 15, 20, 25, 30, 40, 50, 100], 10.0, 25.0),
    'pct': ([0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20],   1.0,  5.0),
}

parser = argparse.ArgumentParser()
parser.add_argument('--offsets',  choices=['mev', 'pct'], default='mev',
                    help='δ in MeV/c, or in %% of the true |p|')
parser.add_argument('--n_events', type=int,   default=100)
parser.add_argument('--batch',    type=int,   default=32,  help='avg_grad_batch_size used by the loop')
parser.add_argument('--deltas',   type=float, nargs='+',
                    default=None, help='offsets from truth (MeV/c, or %% of |p| with --offsets pct)')
parser.add_argument('--n_proj',   type=int,   default=64,  help='SW projections')
parser.add_argument('--emd_chunk', type=int,  default=1024, help='images per batched Sinkhorn call')
parser.add_argument('--gen_chunk', type=int,  default=256,  help='LDM samples per generator call')
parser.add_argument('--tol_good', type=float, default=None, help='δ ≤ this counts as "close"')
parser.add_argument('--tol_bad',  type=float, default=None,
                    help='δ beyond this counts as "far" (> for mev, ≥ for pct)')
parser.add_argument('--max_fpr',  type=float, default=0.01, help='max false-pass rate P(pass | far)')
parser.add_argument('--n_len_bins', type=int, default=3,   help='track-length bins (quantiles)')
parser.add_argument('--seed',     type=int,   default=0)
parser.add_argument('--dual',     action='store_true',
                    help='dual-projection loop: summed xy + xz loss, adds a Δpz mode')
parser.add_argument('--plot_only', action='store_true')
args = parser.parse_args()

PCT  = args.offsets == 'pct'
DUAL = args.dual
_d, _g, _b = DEFAULTS[args.offsets]
args.deltas   = args.deltas   if args.deltas   is not None else _d
args.tol_good = args.tol_good if args.tol_good is not None else _g
args.tol_bad  = args.tol_bad  if args.tol_bad  is not None else _b
MODES    = ['px', 'py', 'pz', 'pmag'] if DUAL else ['px', 'py', 'pmag']
SUFFIX   = ('_dual' if DUAL else '') + ('_pct' if PCT else '')
NPZ_PATH = os.path.join(OUT_DIR, f"sw_threshold{SUFFIX}_results.npz")
UNIT     = '% of |p|' if PCT else 'MeV/c'
FAR_OP   = '≥' if PCT else '>'


def is_far(deltas, bad):
    """'far' (negative-class) offsets: δ ≥ bad in pct mode (so 5 % itself is far), δ > bad in mev."""
    return deltas >= bad if PCT else deltas > bad


# ══════════════════════════════════════════════════════════════════════════════
# Compute
# ══════════════════════════════════════════════════════════════════════════════
def emd_batched(gen, tgt, chunk):
    """emd_loss_with_gradients for a [B, H, W] batch vs one target, chunked through geomloss.

    Sinkhorn runs on lit pixels only (~20–150 per image instead of all H·W = 4096): dark
    pixels carry zero weight, which geomloss already maps to log-weight −1e5, so dropping
    them leaves the loss unchanged.  Each row is padded to the batch's max lit count with
    zero-weight pixels.  The ε-scaling schedule starts from the point-cloud diameter, so it
    is pinned to the full-grid value the dense loss sees."""
    from geomloss import SamplesLoss
    B, H, W = gen.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=gen.device, dtype=torch.float32),
                            torch.arange(W, device=gen.device, dtype=torch.float32), indexing='ij')
    pos = torch.stack([ys.flatten(), xs.flatten()], 1)                       # [H·W, 2]
    loss = SamplesLoss("sinkhorn", p=1, blur=EMD_BLUR, diameter=float(np.hypot(H - 1, W - 1)))

    t = tgt.flatten()
    t_idx = torch.nonzero(t > 0).squeeze(1)
    tgt_w, tgt_pos = t[t_idx] / (t.sum() + 1e-8), pos[t_idx]

    out = []
    for s in range(0, B, chunk):
        g = gen[s:s + chunk].flatten(1)
        c = len(g)
        n_lit = int((g > 0).sum(1).max().clamp(min=1))
        idx = torch.argsort((g > 0).float(), dim=1, descending=True)[:, :n_lit]  # lit first
        w = torch.gather(g, 1, idx)
        w = w / (g.sum(1, keepdim=True) + 1e-8)
        out.append(loss(w, pos[idx], tgt_w.expand(c, -1).contiguous(),
                        tgt_pos.expand(c, -1, -1).contiguous()))
    return torch.cat(out)


def generate_many(generator, P, B, chunk):
    """B gradient-mode LDM samples at each momentum in P [K, 3] (MeV/c) → [K, B, H, W].

    Mixes momenta within one sampler call: the momentum is repeated per sample, so each row
    of the batch carries its own conditioning.  This is the same ddim_steps_gradient path the
    loop takes for generator(px, py, pz, batch_size=B), just with K·B rows per call."""
    mom = torch.tensor(np.asarray(P) / 500.0, dtype=torch.float32, device=generator.device)
    mom = mom.repeat_interleave(B, 0)                                        # [K·B, 3]
    out = []
    with torch.no_grad():
        for s in range(0, len(mom), chunk):
            m = mom[s:s + chunk]
            g = generator._generate_with_gradients(m, batch_size=len(m))
            out.append(g.reshape(len(m), *g.shape[-2:]).float())
    g = torch.cat(out)
    return g.reshape(len(P), B, *g.shape[-2:])


def perturbed_momentum(p, mode, delta, sign):
    if PCT:
        delta = delta / 100.0 * np.linalg.norm(p)     # % of |p| → MeV/c
    q = p.astype(np.float64).copy()
    if mode == 'px':
        q[0] += sign * delta
    elif mode == 'py':
        q[1] += sign * delta
    elif mode == 'pz':
        q[2] += sign * delta
    else:
        pm = np.linalg.norm(p)
        if pm - delta < MIN_PMAG:
            sign = 1.0
        q = p / pm * (pm + sign * delta)
    return q


def compute():
    from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss
    from protoninfer.model import DifferentiableLDMGenerator, load_ldm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    print(f"Device: {device}\n")

    # Real val targets: one random non-empty image (and its true momentum) from each of
    # n_events randomly chosen batch files, so targets span the whole val set.  In dual mode
    # each target is an (xy, xz) pair, both views non-empty.
    data_dir = DUAL_DIR if DUAL else VAL_DIR
    n_files = len([f for f in os.listdir(data_dir) if f.startswith('batch_mom_')])
    files = rng.choice(n_files, size=args.n_events, replace=args.n_events > n_files)
    imgs, imgs_xz, moms = [], [], []
    for f in files:
        x = np.load(os.path.join(data_dir, f"batch_{f}.npy"))
        mo = np.load(os.path.join(data_dir, f"batch_mom_{f}.npy"))
        lit = x.reshape(len(x), -1).sum(1) > 0
        if DUAL:
            xz = np.load(os.path.join(data_dir, f"batch_xz_{f}.npy"))
            lit &= xz.reshape(len(xz), -1).sum(1) > 0
        j = rng.choice(np.flatnonzero(lit))
        imgs.append(x[j]); moms.append(mo[j])
        if DUAL:
            imgs_xz.append(xz[j])
    imgs = np.stack(imgs).astype(np.float32)
    moms = np.stack(moms).astype(np.float32)
    imgs_xz = np.stack(imgs_xz).astype(np.float32) if DUAL else None
    pm = np.linalg.norm(moms, axis=1)
    npix = (imgs.reshape(len(imgs), -1) > 0).sum(1)
    if DUAL:
        npix = npix + (imgs_xz.reshape(len(imgs_xz), -1) > 0).sum(1)     # xy + xz lit pixels
    print(f"Using {args.n_events} val targets from {n_files} batch files in {data_dir}\n"
          f"  |p| range {pm.min():.0f}–{pm.max():.0f} MeV/c, "
          f"lit pixels{' (xy + xz)' if DUAL else ''} {npix.min()}–{npix.max()}")

    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=device)

    # Batched sparse Sinkhorn must reproduce the loop's per-image EMD, on real images and
    # on LDM samples (near and far from the target)
    with torch.no_grad():
        t = torch.tensor(imgs[0], device=device)
        g = torch.cat([torch.tensor(imgs[1:5], device=device),
                       generate_many(generator, [moms[0], moms[0] * 1.1], 4, args.gen_chunk).flatten(0, 1)])
        ref = torch.stack([emd_loss_with_gradients(g[b], t) for b in range(len(g))])
        new = emd_batched(g, t, args.emd_chunk)
        assert torch.allclose(new, ref, rtol=1e-3, atol=1e-5), \
            f"batched EMD disagrees with emd_loss_with_gradients:\n{new}\n{ref}"
        # Mixed-momentum batches must condition each row on its own momentum
        P = torch.tensor(np.stack([moms[0], moms[1]]) / 500.0, dtype=torch.float32, device=device)
        c_mix = ldm.get_learned_conditioning(P.repeat_interleave(2, 0))
        c_one = torch.cat([ldm.get_learned_conditioning(P[k:k + 1]).expand(2, *c_mix.shape[1:])
                           for k in range(2)])
        assert torch.allclose(c_mix, c_one, atol=1e-6), "mixed-momentum conditioning differs"

    deltas = np.array(args.deltas, dtype=np.float32)
    E, M, D, B = args.n_events, len(MODES), len(deltas), args.batch
    views = ['xy', 'xz'] if DUAL else ['xy']
    emd   = np.zeros((len(views), E, M, D, B))      # per-view losses; the loop sums over views
    sw    = np.zeros((len(views), E, M, D, B))
    signs = rng.choice([-1.0, 1.0], size=(E, M, D))
    p_eval = np.zeros((E, M, D, 3))

    def view_losses(P, tgt):
        """[K, B] EMD and SW of B LDM samples at each momentum in P against tgt."""
        gen = generate_many(generator, P, B, args.gen_chunk)                 # [K, B, H, W]
        with torch.no_grad():
            flat = gen.flatten(0, 1)
            le = emd_batched(flat, tgt, args.emd_chunk).view(len(P), B).cpu().numpy()
            ls = sliced_wasserstein_loss(flat, tgt, n_proj=args.n_proj).view(len(P), B).cpu().numpy()
        return le, ls

    t0 = time.time()
    for e in range(E):
        # Every momentum for this event in one list: δ = 0 once (shared by all modes),
        # then each (mode, δ ≠ 0)
        keys, P = [], []
        for d, delta in enumerate(deltas):
            if delta == 0:
                keys.append((slice(None), d)); P.append(moms[e])
                continue
            for m, mode in enumerate(MODES):
                keys.append((m, d)); P.append(perturbed_momentum(moms[e], mode, delta, signs[e, m, d]))
        P = np.stack(P)
        # xz view: generator(px, pz, py), as in _run_dual_proj_sgd; independent samples
        # paired with the xy ones by batch index
        per_view = [view_losses(P, torch.tensor(imgs[e], device=device))]
        if DUAL:
            per_view.append(view_losses(P[:, [0, 2, 1]], torch.tensor(imgs_xz[e], device=device)))
        for v, (le, ls) in enumerate(per_view):
            for k, (m, d) in enumerate(keys):
                emd[v, e, m, d], sw[v, e, m, d] = le[k], ls[k]
        for k, (m, d) in enumerate(keys):
            p_eval[e, m, d] = P[k]
        if (e + 1) % 5 == 0 or e == 0:
            el = time.time() - t0
            print(f"  event {e + 1:4d}/{E}   {el / 60:5.1f} min elapsed, "
                  f"~{el / (e + 1) * (E - e - 1) / 60:5.1f} min left")

    extra = dict(emd_views=emd, sw_views=sw, views=np.array(views)) if DUAL else {}
    np.savez(NPZ_PATH, emd=emd.sum(0), sw=sw.sum(0), deltas=deltas, modes=np.array(MODES),
             p_true=moms, p_eval=p_eval, npix=npix, batch=B, n_proj=args.n_proj, dual=DUAL, **extra)
    print(f"\nSaved {NPZ_PATH}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Analysis
# ══════════════════════════════════════════════════════════════════════════════
def pass_rate(best, thr):
    """best: [E, D]; thr: [T] → P(best < thr) per δ, shape [T, D]."""
    return (best[None] < np.asarray(thr)[:, None, None]).mean(1)


def roc(best, deltas, good, bad):
    """best: [E, ..., D].  ROC of the cut best < thr for "close" (δ ≤ good, positive) vs
    "far" (is_far(δ, bad), negative).  Returns (thresholds, TPR, FPR, AUC), running (0,0) → (1,1)."""
    pos = best[..., deltas <= good].ravel()
    neg = best[..., is_far(deltas, bad)].ravel()
    cand = np.append(np.unique(np.concatenate([pos, neg])), np.inf)
    tpr = (pos[None] < cand[:, None]).mean(1)
    fpr = (neg[None] < cand[:, None]).mean(1)
    return cand, tpr, fpr, np.trapz(tpr, fpr)


def youden(best, deltas, good, bad):
    """best: [E, ..., D].  Threshold maximizing P(pass | δ ≤ good) − P(pass | δ > bad)."""
    cand, tpr, fpr, _ = roc(best, deltas, good, bad)
    j = np.argmax(tpr - fpr)
    return cand[j], tpr[j], fpr[j]


def fpr_capped(best, deltas, good, bad, max_fpr):
    """best: [E, ..., D].  Loosest threshold with P(pass | δ > bad) < max_fpr."""
    cand, tpr, fpr, _ = roc(best, deltas, good, bad)
    j = np.flatnonzero(fpr < max_fpr)[-1]          # fpr is non-decreasing in cand
    return cand[j], tpr[j], fpr[j]


def emd_equivalent(best_emd, best_sw, emd_thr):
    """SW cuts reproducing the EMD < emd_thr decision: (quantile, agreement, agreement fraction)."""
    frac = (best_emd < emd_thr).mean()
    thr_quant = np.quantile(best_sw, frac) if 0 < frac < 1 else np.nan
    cand = np.unique(best_sw)
    agree = np.array([((best_sw < c) == (best_emd < emd_thr)).mean() for c in cand])
    return thr_quant, cand[int(np.argmax(agree))], agree.max()


# EMD cut(s) that section 2 maps onto SW: single-projection keeps the historical 0.05;
# dual maps both the old and the new single-projection EMD thresholds
REF_EMD = [OLD_THR['EMD'], NEW_THR['EMD']] if DUAL else [EMD_THR]


def analyze():
    r = np.load(NPZ_PATH)
    emd, sw, deltas = r['emd'], r['sw'], r['deltas']
    modes = list(r['modes'])
    E, M, D, B = emd.shape
    print(f"Loaded {NPZ_PATH}:  {E} events × {M} modes × {D} offsets × batch {B}"
          f"  (SW n_proj={int(r['n_proj'])})"
          + ("\n  dual projection: losses are L(xy) + L(xz), paired by batch index" if DUAL else "")
          + "\n")

    best_emd, best_sw = emd.min(-1), sw.min(-1)            # [E, M, D] — what the loop compares
    i0 = int(np.argmin(np.abs(deltas)))
    hdr = "  ".join(f"{d:>5g}" for d in deltas)

    # ── 1. Noise floor ────────────────────────────────────────────────────────
    print("── 1. Noise floor (δ = 0, best of batch) ──")
    for name, b in (('EMD', best_emd), ('SW', best_sw)):
        q = np.percentile(b[:, 0, i0], [10, 50, 90])
        print(f"  {name:3s}  median {q[1]:.4f}   10–90% [{q[0]:.4f}, {q[2]:.4f}]")
    if DUAL:
        v = list(r['views'])
        for name, key in (('EMD', 'emd_views'), ('SW', 'sw_views')):
            pv = r[key][:, :, 0, i0]                       # [V, E, B] at δ = 0
            print(f"  {name:3s}  per view at the best summed sample: " + "   ".join(
                f"{v[k]} median {np.median(np.take_along_axis(pv[k], pv.sum(0).argmin(-1)[:, None], -1)):.4f}"
                for k in range(len(v))))
        for name, b in (('EMD', best_emd), ('SW', best_sw)):
            for tag, thr in (('old', OLD_THR[name]), ('new', NEW_THR[name])):
                print(f"  P({name} < {thr:g} [{tag}] | δ = 0) = {(b[:, 0, i0] < thr).mean():.2f}")
        print("    ← fraction of events where the truth itself would 'converge'\n")
    else:
        print(f"  P(EMD < {EMD_THR} | δ = 0) = {(best_emd[:, 0, i0] < EMD_THR).mean():.2f}"
              "   ← fraction of events where the truth itself would 'converge'\n")

    # ── 2. EMD → SW mapping ───────────────────────────────────────────────────
    for ref in REF_EMD:
        print(f"── 2. SW threshold equivalent to EMD = {ref:g} (pooled over modes) ──")
        thr_quant, thr_agree, agree_max = emd_equivalent(best_emd, best_sw, ref)
        print(f"  quantile   pass fraction {(best_emd < ref).mean():.3f}  →  SW = {thr_quant:.4f}")
        print(f"  agreement  matches EMD decision on {agree_max:.1%} of (event, mode, δ)  →  SW = {thr_agree:.4f}\n")
    # thr_quant / thr_agree below refer to the last (current) reference cut

    # ── 3. Δp resolution ──────────────────────────────────────────────────────
    print(f"── 3. Separating δ ≤ {args.tol_good:g} from δ {FAR_OP} {args.tol_bad:g} {UNIT} (best of batch) ──")
    yj, fc = {}, {}
    for name, b in (('EMD', best_emd), ('SW', best_sw)):
        for m, mode in enumerate(modes):
            t, tpr, fpr = youden(b[:, m], deltas, args.tol_good, args.tol_bad)
            print(f"  {name:3s} {MODE_LABELS[mode]:5s}  Youden thr = {t:.4f}   "
                  f"P(pass | close) = {tpr:.2f}   P(pass | far) = {fpr:.2f}")
        yj[name], tpr, fpr = youden(b, deltas, args.tol_good, args.tol_bad)
        print(f"  {name:3s} all    Youden thr = {yj[name]:.4f}   "
              f"P(pass | close) = {tpr:.2f}   P(pass | far) = {fpr:.2f}")
        for m, mode in enumerate(modes):
            t, tpr, fpr = fpr_capped(b[:, m], deltas, args.tol_good, args.tol_bad, args.max_fpr)
            print(f"  {name:3s} {MODE_LABELS[mode]:5s}  FPR<{args.max_fpr:g} thr = {t:.4f}   "
                  f"P(pass | close) = {tpr:.2f}   P(pass | far) = {fpr:.3f}")
        fc[name], tpr, fpr = fpr_capped(b, deltas, args.tol_good, args.tol_bad, args.max_fpr)
        print(f"  {name:3s} all    FPR<{args.max_fpr:g} thr = {fc[name]:.4f}   "
              f"P(pass | close) = {tpr:.2f}   P(pass | far) = {fpr:.3f}")
    print()

    if DUAL:
        rows = [('EMD old', OLD_THR['EMD'], best_emd), ('EMD new', NEW_THR['EMD'], best_emd),
                ('EMD Youden', yj['EMD'], best_emd), ('EMD FPR cap', fc['EMD'], best_emd),
                ('SW old', OLD_THR['SW'], best_sw), ('SW new', NEW_THR['SW'], best_sw),
                ('SW Youden', yj['SW'], best_sw), ('SW FPR cap', fc['SW'], best_sw)]
    else:
        rows = [('EMD', EMD_THR, best_emd), ('SW quantile', thr_quant, best_sw),
                ('SW agreement', thr_agree, best_sw), ('SW Youden', yj['SW'], best_sw),
                ('EMD FPR cap', fc['EMD'], best_emd), ('SW FPR cap', fc['SW'], best_sw)]
    for m, mode in enumerate(modes):
        print(f"  P(converged | {MODE_LABELS[mode]}):")
        print(f"    {'threshold':<22s} δ = {hdr}")
        for name, t, b in rows:
            pr = pass_rate(b[:, m], [t])[0]
            print(f"    {name + f' {t:.4f}':<22s}     " + "  ".join(f"{v:5.2f}" for v in pr))
        print()

    if DUAL:
        # Operating point of each fixed threshold on the close-vs-far ROC (all modes pooled)
        print(f"  Operating points, all modes pooled (close δ ≤ {args.tol_good:g}, "
              f"far δ {FAR_OP} {args.tol_bad:g} {UNIT}):")
        for name, t, b in rows:
            pos = b[..., deltas <= args.tol_good]
            neg = b[..., is_far(deltas, args.tol_bad)]
            print(f"    {name + f' {t:.4f}':<22s}  P(pass | close) = {(pos < t).mean():.2f}   "
                  f"P(pass | far) = {(neg < t).mean():.3f}   P(pass | δ = 0) = {(b[..., i0] < t).mean():.2f}")
        print()

    # ── 4. Track-length dependence ────────────────────────────────────────────
    npix = r['npix']
    edges = np.quantile(npix, np.linspace(0, 1, args.n_len_bins + 1))
    bins = np.clip(np.searchsorted(edges, npix, side='right') - 1, 0, args.n_len_bins - 1)
    ref = REF_EMD[-1]
    rs = f'{ref:g}'.lstrip('0')
    print(f"── 4. By target track length (lit pixels{' xy + xz' if DUAL else ''}, "
          f"{args.n_len_bins} quantile bins; all modes pooled) ──")
    print(f"    {'lit px':<10s} {'n':>3s}  {'EMD floor':>9s} {'SW floor':>9s}  "
          f"{'EMD Youden':>10s} {'SW Youden':>9s}  {'EMD FPRcap':>10s} {'SW FPRcap':>9s}  {'SW equiv':>8s}  "
          f"{f'P(EMD<{rs}|0)':>12s} {f'P(EMD<{rs}|far)':>14s}")
    for k in range(args.n_len_bins):
        s = bins == k
        if s.sum() < 2:
            continue
        ty_e = youden(best_emd[s], deltas, args.tol_good, args.tol_bad)[0]
        ty_s = youden(best_sw[s],  deltas, args.tol_good, args.tol_bad)[0]
        tc_e = fpr_capped(best_emd[s], deltas, args.tol_good, args.tol_bad, args.max_fpr)[0]
        tc_s = fpr_capped(best_sw[s],  deltas, args.tol_good, args.tol_bad, args.max_fpr)[0]
        _, ta, _ = emd_equivalent(best_emd[s], best_sw[s], ref)
        far = best_emd[s][..., is_far(deltas, args.tol_bad)]
        print(f"    {f'{edges[k]:.0f}–{edges[k + 1]:.0f}':<10s} {s.sum():>3d}  "
              f"{np.median(best_emd[s, 0, i0]):9.4f} {np.median(best_sw[s, 0, i0]):9.4f}  "
              f"{ty_e:10.4f} {ty_s:9.4f}  {tc_e:10.4f} {tc_s:9.4f}  {ta:8.4f}  "
              f"{(best_emd[s, 0, i0] < ref).mean():12.2f} {(far < ref).mean():14.2f}")
    print("    (Youden / equivalent thresholds that shift a lot between bins → a single "
          "fixed threshold\n     treats short and long tracks differently.)\n")

    sw_cands = {'Youden': yj['SW'], 'FPR cap': fc['SW']}
    emd_cands = {'Youden': yj['EMD'], 'FPR cap': fc['EMD']}
    if DUAL:
        emd_cands.update(old=OLD_THR['EMD'], new=NEW_THR['EMD'])
        sw_cands.update(old=OLD_THR['SW'], new=NEW_THR['SW'])
    for name, best, cands, color in (('emd', best_emd, emd_cands, 'tab:red'),
                                     ('sw',  best_sw,  sw_cands,  'tab:blue')):
        plot_vs_dp(best, deltas, modes, name, cands, color)
        plot_conv_rate(best, deltas, modes, name, cands)
    plot_roc(best_emd, best_sw, deltas, modes, emd_cands, sw_cands)
    print(f"Saved plots to {OUT_DIR}")

    raw = {k: r[k] for k in r.files if not k.startswith('thr_')}
    np.savez(NPZ_PATH, **raw, thr_quantile=thr_quant, thr_agreement=thr_agree,
             thr_youden_sw=yj['SW'], thr_youden_emd=yj['EMD'],
             thr_fprcap_sw=fc['SW'], thr_fprcap_emd=fc['EMD'])


# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════
LINE_STYLE = {'Youden': '-', 'FPR cap': ':', 'old': '--', 'new': '-.'}
LINE_COLOR = {'Youden': 'k', 'FPR cap': 'k', 'old': '0.55', 'new': 'tab:green'}
LOSS_LABEL = {'emd': 'EMD xy+xz', 'sw': 'SW1 xy+xz'} if DUAL else {'emd': 'EMD', 'sw': 'SW1'}


def cand_label(k):
    if k == 'FPR cap':
        return f'FPR < {args.max_fpr:.0%}'
    return f'{k} (1-view)' if k in ('old', 'new') else k


def thr_lines(ax, cands, orient):
    line = ax.axvline if orient == 'v' else ax.axhline
    for k, t in cands.items():
        if np.isfinite(t):
            line(t, color=LINE_COLOR[k], ls=LINE_STYLE[k], lw=1.0, label=f'{cand_label(k)} {t:.3f}')


def plot_vs_dp(best, deltas, modes, name, cands, color):
    fig, axes = plt.subplots(1, len(modes), figsize=(5.2 * len(modes), 4.3), sharey=True)
    for ax, (m, mode) in zip(axes, enumerate(modes)):
        # Mean ± 1σ of log10(loss): symmetric on the log axis, never goes negative
        logb = np.log10(np.maximum(best[:, m], 1e-6))
        mu, sig = logb.mean(0), logb.std(0)
        ax.fill_between(deltas, 10 ** (mu - sig), 10 ** (mu + sig), color=color, alpha=0.25,
                        label='±1σ (log space)')
        ax.plot(deltas, 10 ** mu, 'o-', color=color, label='geometric mean')
        thr_lines(ax, cands, 'h')
        ax.set_yscale('log')
        ax.set_xlabel(f'|{MODE_LABELS[mode]}| from truth ({UNIT})')
        ax.set_title(f'{LOSS_LABEL[name]} vs {MODE_LABELS[mode]}')
    axes[0].set_ylabel(f'best-of-batch {LOSS_LABEL[name]} (log)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"plot_threshold_vs_dp_{name}{SUFFIX}.png"), dpi=140, facecolor='white')
    plt.close(fig)


def plot_conv_rate(best, deltas, modes, name, cands):
    fig, axes = plt.subplots(1, len(modes), figsize=(5.2 * len(modes), 4.3), sharey=True)
    cmap = plt.get_cmap('viridis')
    thr = np.geomspace(best[best > 0].min() * 0.8, np.percentile(best, 95), 300)
    for ax, (m, mode) in zip(axes, enumerate(modes)):
        pr = pass_rate(best[:, m], thr)
        for d in range(len(deltas)):
            ax.plot(thr, pr[:, d], color=cmap(d / max(len(deltas) - 1, 1)), label=f'δ = {deltas[d]:g}{"%" if PCT else ""}')
        thr_lines(ax, cands, 'v')
        ax.set_xscale('log')
        ax.set_xlabel(f'{LOSS_LABEL[name]} threshold (log)')
        ax.set_title(f'P(best {LOSS_LABEL[name]} < thr | {MODE_LABELS[mode]})')
    axes[0].set_ylabel('fraction of events converged')
    axes[-1].legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"plot_threshold_conv_rate_{name}{SUFFIX}.png"), dpi=140, facecolor='white')
    plt.close(fig)


def plot_roc(best_emd, best_sw, deltas, modes, emd_cands, sw_cands):
    """ROC (close vs far) for EMD and SW on shared axes, one panel per mode + all pooled.
    Candidate thresholds are marked at their (FPR, TPR) operating points."""
    panels = [(MODE_LABELS[mode], np.s_[:, m]) for m, mode in enumerate(modes)] + \
             [('all modes', np.s_[:])]
    markers = {'Youden': '*', 'FPR cap': 'P', 'old': 'o', 'new': 's'}
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.6), sharey=True)
    print(f"── ROC: δ ≤ {args.tol_good:g} (positive) vs δ {FAR_OP} {args.tol_bad:g} {UNIT} (negative) ──")
    for ax, (title, sl) in zip(axes, panels):
        for name, best, cands, color in (('emd', best_emd, emd_cands, 'tab:red'),
                                         ('sw',  best_sw,  sw_cands,  'tab:blue')):
            _, tpr, fpr, auc = roc(best[sl], deltas, args.tol_good, args.tol_bad)
            ax.plot(fpr, tpr, color=color, lw=1.5, label=f'{LOSS_LABEL[name]}  AUC = {auc:.3f}')
            print(f"  {LOSS_LABEL[name]:4s} {title:9s}  AUC = {auc:.3f}")
            pos = best[sl][..., deltas <= args.tol_good]
            neg = best[sl][..., is_far(deltas, args.tol_bad)]
            for k, t in cands.items():
                if np.isfinite(t):
                    ax.plot((neg < t).mean(), (pos < t).mean(), markers[k], color=color,
                            ms=11 if k == 'Youden' else 7, mec='k', mew=0.6,
                            label=f'{LOSS_LABEL[name]} {cand_label(k)} {t:.3f}')
        ax.plot([0, 1], [0, 1], color='0.6', ls=':', lw=1)
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect('equal')
        ax.set_xlabel(f'FPR = P(pass | δ {FAR_OP} {args.tol_bad:g}{"%" if PCT else ""})')
        ax.set_title(f'ROC: {title}')
    axes[0].set_ylabel(f'TPR = P(pass | δ ≤ {args.tol_good:g}{"%" if PCT else ""})')
    for ax in axes:
        ax.legend(fontsize=6.5, loc='lower right')
    print()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"plot_threshold_roc{SUFFIX}.png"), dpi=140, facecolor='white',
                bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    if not args.plot_only:
        compute()
    analyze()
