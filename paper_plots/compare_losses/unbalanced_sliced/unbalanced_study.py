"""
unbalanced_study.py

Compares three unbalanced-EMD approximations against the exact unbalanced W1
(Kantorovich-Rubinstein distance: transport at cost |x - y|, create / destroy
mass at cost lam per unit, network simplex on an augmented problem):

  sw_mass     min(r, 1) * SW1(normalized) + lam * |r - 1|        (protoninfer.losses)
  sliced_uw1  mean over directions of the exact 1D KR distance   (protoninfer.losses)
  uemd        geomloss unbalanced Sinkhorn, KL mass penalty, reach (protoninfer.losses)

with balanced references (exact W1, Sinkhorn EMD, SW1) on normalized images.  All
losses are divided by the target's total mass.

Sections
  0  sanity checks   1D DP vs scipy linprog, lam -> inf limits, gradient vs finite
                     difference, sliced_uw1 <= sw_mass bound            (printed only)
  1  val pairs       N_TARGETS x N_OTHERS val pairs (same pairs as
                     slicedW_vs_emd/val_exact.py): Spearman of every loss vs exact KR
                     at each lam, over all pairs and over each target's nearest
                     N_NEAR (by |Δp|); per-image time (forward + backward)
  2  LDM sweeps      N_EVENTS val momenta, offsets along px, py, pz and |p| (fixed
                     noise, LDM target at truth, same events as sweeps_nproj.py)

Usage
  python unbalanced_study.py              # all sections (GPU)
  python unbalanced_study.py --plot-only  # replot from the saved npz files

Outputs (written next to this script)
  plot_val_agreement.png, plot_timing.png, plot_ldm_sweeps.png, plot_ldm_sweeps_params.png
  val_pairs_results.npz, sweeps_results.npz
"""

import os
import sys
import time
sys.path.insert(0, '/n/home11/zimani/inference_loop')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
VAL_DIR     = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
VAL_RESULTS = os.path.join(OUT_DIR, "val_pairs_results.npz")
SWP_RESULTS = os.path.join(OUT_DIR, "sweeps_results.npz")
SEED        = 0

LAMS        = [1.0, 3.0, 10.0, 30.0]       # px; exact KR, sw_mass and sliced_uw1
REACHES     = [0.5, 1.0, 3.0, 10.0, 30.0]  # px; uemd (0.5 = old default)
LAM_PLOT    = 10.0                         # lam / reach shown in the summary plots
N_PROJ      = 64
BIN_WIDTH   = 1.0
UEMD_BLUR   = 0.05

N_TARGETS   = 8                 # same pairs as slicedW_vs_emd/val_exact.py
N_OTHERS    = 128
N_NEAR      = 32                # per target, the nearest others by |Δp| ("near" Spearman)
N_LOAD      = 136

SWEEP_LAMS  = [3.0, 10.0]       # exact KR in the sweeps (one network simplex per lam per image)
N_EVENTS    = 4
SWEEP_RANGE = 300.0             # MeV/c, ± around truth
N_SWEEP     = 25
DDIM_STEPS  = 50
NOISE_SEED  = 7
AXES        = ['px', 'py', 'pz', '|p|']


def _fmt(x):
    return f"{x:g}"


def loss_names():
    """Ordered names of every loss evaluated in sections 1 and 2."""
    return (['W1 exact', 'Sinkhorn EMD', 'SW']
            + [f'sw_mass λ={_fmt(l)}' for l in LAMS]
            + [f'sliced_uw1 λ={_fmt(l)}' for l in LAMS]
            + [f'uemd reach={_fmt(r)}' for r in REACHES])


# ── Exact references ───────────────────────────────────────────────────────────
_POS = np.stack(np.meshgrid(np.arange(64), np.arange(64), indexing='ij'), -1).reshape(-1, 2).astype(np.float64)


def _supports(generated_img, target_img):
    g = generated_img.detach().double().cpu().numpy().ravel()
    t = target_img.detach().double().cpu().numpy().ravel()
    gi, ti = g > 0, t > 0
    return g[gi], t[ti], _POS[gi], _POS[ti]


def exact_w1(generated_img, target_img):
    """Exact balanced W1 (POT network simplex) on normalized images, Euclidean pixel cost."""
    import ot
    g, t, pg, pt = _supports(generated_img, target_img)
    if g.sum() == 0:
        return np.nan                                                      # empty generated image
    return ot.emd2(g / g.sum(), t / t.sum(), ot.dist(pg, pt, metric='euclidean'), numItermax=10_000_000)


def exact_kr(generated_img, target_img, lams):
    """
    Exact unbalanced W1 (Kantorovich-Rubinstein) for each lam, divided by the target
    mass.  Balanced EMD on an augmented problem: each side gets a dummy point holding
    the other side's total mass; real -> dummy costs lam (destroy), dummy -> real
    costs lam (create), dummy -> dummy is free.
    """
    import ot
    g, t, pg, pt = _supports(generated_img, target_img)
    Mt = t.sum()
    a = np.append(g, t.sum()) / Mt
    b = np.append(t, g.sum()) / Mt
    M = np.zeros((len(a), len(b)))
    M[:-1, :-1] = ot.dist(pg, pt, metric='euclidean')
    out = []
    for lam in lams:
        M[:-1, -1] = lam
        M[-1, :-1] = lam
        out.append(ot.emd2(a, b, M, numItermax=10_000_000))
    return out


# ── Data / losses ──────────────────────────────────────────────────────────────
def load_val():
    imgs, moms, i = [], [], 0
    while sum(len(x) for x in imgs) < N_LOAD:
        imgs.append(np.load(os.path.join(VAL_DIR, f"batch_{i}.npy")))
        moms.append(np.load(os.path.join(VAL_DIR, f"batch_mom_{i}.npy")))
        i += 1
    val_imgs = np.concatenate(imgs).astype(np.float32)
    val_moms = np.concatenate(moms).astype(np.float32)
    nonempty = val_imgs.reshape(len(val_imgs), -1).sum(1) > 0               # drop empty images
    return val_imgs[nonempty].reshape(-1, 64, 64), val_moms[nonempty]


def approx_losses():
    """name -> (fn(x [B, H, W], tgt [H, W]) -> [B] tensor, batched?) for every non-exact loss."""
    import torch
    from protoninfer.losses import (emd_loss_with_gradients, sliced_unbalanced_w1_loss,
                                    sliced_wasserstein_loss, sliced_wasserstein_mass_loss,
                                    unbalanced_emd_loss)

    def looped(fn):
        return lambda x, y: torch.stack([fn(xi, y) for xi in x])

    fns = {'Sinkhorn EMD': (looped(emd_loss_with_gradients), False),
           'SW': (lambda x, y: sliced_wasserstein_loss(x, y, n_proj=N_PROJ), True)}
    for l in LAMS:
        fns[f'sw_mass λ={_fmt(l)}'] = (lambda x, y, l=l: sliced_wasserstein_mass_loss(x, y, n_proj=N_PROJ, lam=l), True)
    for l in LAMS:
        fns[f'sliced_uw1 λ={_fmt(l)}'] = (lambda x, y, l=l: sliced_unbalanced_w1_loss(
            x, y, n_proj=N_PROJ, lam=l, bin_width=BIN_WIDTH), True)
    for r in REACHES:
        fns[f'uemd reach={_fmt(r)}'] = (looped(lambda x, y, r=r: unbalanced_emd_loss(x, y, blur=UEMD_BLUR, reach=r)), False)
    return fns


# ── Section 0: sanity checks ───────────────────────────────────────────────────
def sanity(val_t):
    import torch
    from scipy.optimize import linprog
    from protoninfer.losses import (_kr_dual_potential, emd_loss_with_gradients, sliced_unbalanced_w1_loss,
                                    sliced_wasserstein_loss, sliced_wasserstein_mass_loss, unbalanced_emd_loss)

    print("── 0. Sanity checks ──")
    # 1D DP vs LP on random signed masses
    rng = np.random.default_rng(SEED)
    errs = []
    for _ in range(20):
        K, n_half, h = int(rng.integers(5, 60)), int(rng.integers(1, 15)), float(rng.choice([0.5, 1.0]))
        m = rng.normal(size=K) * (rng.random(K) < 0.4)
        f = _kr_dual_potential(torch.tensor(m[None], dtype=torch.float64), n_half, h)[0].numpy()
        D = np.diff(np.eye(K), axis=0)                                     # f_{k+1} - f_k
        lp = linprog(-m, A_ub=np.vstack([D, -D]), b_ub=np.full(2 * (K - 1), h),
                     bounds=[(-n_half * h, n_half * h)] * K, method='highs')
        errs.append(abs(-lp.fun - f @ m) / max(abs(lp.fun), 1e-12))
    print(f"  1D DP vs linprog            max rel err = {max(errs):.2e}   (expect ~1e-12)")

    x, y = val_t[8], val_t[0]
    x_eq = x * y.sum() / x.sum()                                           # same mass as y
    sw = float(sliced_wasserstein_loss(x_eq, y, n_proj=N_PROJ))
    for h in [1.0, 0.5]:
        s = float(sliced_unbalanced_w1_loss(x_eq, y, n_proj=N_PROJ, lam=200.0, bin_width=h))
        print(f"  sliced_uw1 λ=200 bin={h} / SW (equal mass) = {s / sw:.4f}   (binning error; expect ≈ 1)")
    print(f"  sw_mass / SW (equal mass)   = {float(sliced_wasserstein_mass_loss(x_eq, y, lam=10.0)) / sw:.6f}   (expect 1)")
    ue = float(unbalanced_emd_loss(x_eq, y, blur=UEMD_BLUR, reach=1e3))
    se = float(emd_loss_with_gradients(x_eq, y, reg=UEMD_BLUR))
    print(f"  uemd reach=1e3 / Sinkhorn EMD (equal mass) = {ue / se:.4f}   (expect ≈ 1)")
    kr = exact_kr(x_eq, y, [1e3])[0]
    print(f"  exact KR λ=1e3 / exact W1 (equal mass)     = {kr / exact_w1(x_eq, y):.6f}   (expect 1)")

    # gradient: autograd vs central finite difference along a random direction
    xg = x.clone().double().requires_grad_(True)
    yd = y.double()
    loss = sliced_unbalanced_w1_loss(xg, yd, n_proj=N_PROJ, lam=10.0)
    g, = torch.autograd.grad(loss, xg)
    v = torch.randn_like(xg) * (x > 0)
    eps = 1e-6 * float(x.sum())
    with torch.no_grad():
        fd = (sliced_unbalanced_w1_loss(xg + eps * v, yd, n_proj=N_PROJ, lam=10.0)
              - sliced_unbalanced_w1_loss(xg - eps * v, yd, n_proj=N_PROJ, lam=10.0)) / (2 * eps)
    print(f"  sliced_uw1 grad·v / finite diff = {float((g * v).sum()) / float(fd):.6f}   (expect ≈ 1)")

    # per-pair bound sliced_uw1 <= sw_mass at the same lam
    xs, viol = val_t[N_TARGETS:N_TARGETS + 32], 0
    for l in LAMS:
        a = sliced_unbalanced_w1_loss(xs, y, n_proj=N_PROJ, lam=l, bin_width=0.5)
        b = sliced_wasserstein_mass_loss(xs, y, n_proj=N_PROJ, lam=l)
        viol += int((a > b * 1.02).sum())
    print(f"  sliced_uw1 > 1.02 × sw_mass in {viol} / {32 * len(LAMS)} pairs   (expect 0; 2 % binning slack)\n")


# ── Section 1: val pairs ───────────────────────────────────────────────────────
def time_loss(fn, batched, x, tgt, n_img=16, reps=3):
    """Mean seconds per image for forward + backward."""
    import torch
    xs = x[:n_img].clone().requires_grad_(True)
    fn(xs[:2], tgt).sum().backward()                                       # warm-up / caches
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        xs.grad = None
        fn(xs, tgt).sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (reps * n_img)


def run_val_pairs(val_t, val_moms):
    import torch

    print("── 1. Val pairs ──")
    fns = approx_losses()
    names = loss_names()
    n_pairs = N_TARGETS * N_OTHERS
    vals = np.zeros((len(names), n_pairs))
    kr = np.zeros((len(LAMS), n_pairs))
    pair_idx = np.zeros((n_pairs, 2), int)
    oth = slice(N_TARGETS, N_TARGETS + N_OTHERS)
    t_start = time.time()
    for ti in range(N_TARGETS):
        tgt, xs = val_t[ti], val_t[oth]
        k = slice(ti * N_OTHERS, (ti + 1) * N_OTHERS)
        pair_idx[k, 0], pair_idx[k, 1] = ti, np.arange(N_TARGETS, N_TARGETS + N_OTHERS)
        for oi in range(N_OTHERS):
            kr[:, ti * N_OTHERS + oi] = exact_kr(xs[oi], tgt, LAMS)
            vals[0, ti * N_OTHERS + oi] = exact_w1(xs[oi], tgt)
        with torch.no_grad():
            for name, (fn, _) in fns.items():
                vals[names.index(name), k] = fn(xs, tgt).cpu().numpy()
        print(f"  target {ti + 1}/{N_TARGETS} done   ({time.time() - t_start:.0f} s)")

    dp = np.linalg.norm(val_moms[pair_idx[:, 1]] - val_moms[pair_idx[:, 0]], axis=1)
    mass = val_t.flatten(1).sum(1).cpu().numpy()
    mass_r = mass[pair_idx[:, 1]] / mass[pair_idx[:, 0]]
    near = np.zeros(n_pairs, bool)
    for ti in range(N_TARGETS):
        k = np.arange(ti * N_OTHERS, (ti + 1) * N_OTHERS)
        near[k[np.argsort(dp[k])[:N_NEAR]]] = True

    rho_all = np.array([[spearmanr(kr[j], vals[i])[0] for j in range(len(LAMS))] for i in range(len(names))])
    rho_near = np.array([[np.mean([spearmanr(kr[j][near & (pair_idx[:, 0] == ti)],
                                             vals[i][near & (pair_idx[:, 0] == ti)])[0] for ti in range(N_TARGETS)])
                          for j in range(len(LAMS))] for i in range(len(names))])
    print(f"\n  mass ratio M_other / M_target: median {np.median(mass_r):.2f}, "
          f"10–90% [{np.percentile(mass_r, 10):.2f}, {np.percentile(mass_r, 90):.2f}]")
    print("  Spearman vs exact KR (all pairs | per-target nearest-%d mean):" % N_NEAR)
    print("  " + " " * 22 + "".join(f"  λ={_fmt(l):<14s}" for l in LAMS))
    for i, name in enumerate(names):
        print(f"  {name:<22s}" + "".join(f"  {rho_all[i, j]:.3f} | {rho_near[i, j]:.3f}  " for j in range(len(LAMS))))

    print("\n  Time per image, forward + backward:")
    times = np.full(len(names), np.nan)
    for name, (fn, batched) in fns.items():
        times[names.index(name)] = time_loss(fn, batched, val_t[oth], val_t[0])
        print(f"  {name:<22s} {times[names.index(name)] * 1e3:8.2f} ms/img  ({'batched' if batched else 'looped'})")

    np.savez(VAL_RESULTS, names=np.array(names), vals=vals, kr=kr, lams=np.array(LAMS), reaches=np.array(REACHES),
             pair_idx=pair_idx, dp=dp, mass_r=mass_r, near=near, rho_all=rho_all, rho_near=rho_near, times=times)
    return np.load(VAL_RESULTS)


# ── Section 2: LDM momentum sweeps ─────────────────────────────────────────────
def run_sweeps(val_moms):
    import torch
    from protoninfer.model import DifferentiableLDMGenerator, load_ldm

    print("\n── 2. LDM momentum sweeps ──")
    device = "cuda"
    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(ldm, device=device, ddim_steps_standard=DDIM_STEPS)

    def generate(p):
        torch.manual_seed(NOISE_SEED)
        with torch.no_grad():
            return generator(*[float(v) for v in p]).float().squeeze()

    fns = approx_losses()
    names = loss_names()
    kr_names = [f'KR exact λ={_fmt(l)}' for l in SWEEP_LAMS]
    all_names = kr_names + names
    deltas = np.linspace(-SWEEP_RANGE, SWEEP_RANGE, N_SWEEP)
    event_ids = np.random.default_rng(SEED).choice(len(val_moms), size=N_EVENTS, replace=False)
    sweep = np.zeros((N_EVENTS, len(AXES), len(all_names), N_SWEEP))
    mass_r = np.zeros((N_EVENTS, len(AXES), N_SWEEP))

    t_start = time.time()
    for ei, idx in enumerate(event_ids):
        p_true = val_moms[idx].astype(np.float64)
        tgt = generate(p_true)
        print(f"  event {ei}: p = ({p_true[0]:+.0f}, {p_true[1]:+.0f}, {p_true[2]:+.0f})  |p| = {np.linalg.norm(p_true):.0f}")
        for ax_i, ax_name in enumerate(AXES):
            for si, d in enumerate(deltas):
                p = p_true.copy()
                if ax_name == '|p|':
                    pm = np.linalg.norm(p_true)
                    p *= max(pm + d, 20.0) / pm
                else:
                    p[ax_i] += d
                gen = generate(p)
                mass_r[ei, ax_i, si] = float(gen.sum() / tgt.sum())
                sweep[ei, ax_i, :len(kr_names), si] = exact_kr(gen, tgt, SWEEP_LAMS)
                sweep[ei, ax_i, len(kr_names), si] = exact_w1(gen, tgt)
                with torch.no_grad():
                    for name, (fn, _) in fns.items():
                        sweep[ei, ax_i, all_names.index(name), si] = float(fn(gen[None], tgt)[0])
            argmins = {n: deltas[np.nanargmin(sweep[ei, ax_i, li])] for li, n in enumerate(all_names)}
            print(f"    {ax_name:>3s}-sweep argmin Δ: " + "  ".join(f"{k}={v:+.0f}" for k, v in argmins.items())
                  + f"   ({time.time() - t_start:.0f} s)")

    np.savez(SWP_RESULTS, sweep=sweep, deltas=deltas, names=np.array(all_names), axes=np.array(AXES),
             moms=val_moms[event_ids], mass_r=mass_r)
    return np.load(SWP_RESULTS)


# ── Plots ──────────────────────────────────────────────────────────────────────
FAMILY_COLORS = {'sw_mass': 'tab:orange', 'sliced_uw1': 'tab:green', 'uemd': 'tab:red'}


def plot_val(r):
    names, lams, reaches = list(r['names']), r['lams'], r['reaches']
    rho_all, rho_near = r['rho_all'], r['rho_near']

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    for fam in ['sw_mass', 'sliced_uw1']:
        rows = [names.index(f'{fam} λ={_fmt(l)}') for l in lams]
        ax.plot(lams, [rho_all[i, j] for j, i in enumerate(rows)], 'o-', color=FAMILY_COLORS[fam], label=f'{fam} (all)')
        ax.plot(lams, [rho_near[i, j] for j, i in enumerate(rows)], 'o--', color=FAMILY_COLORS[fam], label=f'{fam} (near)')
    ue = np.array([names.index(f'uemd reach={_fmt(x)}') for x in reaches])
    ax.plot(lams, rho_all[ue].max(0), 's-', color='tab:red', label='uemd, best reach (all)')
    ax.plot(lams, rho_near[ue].max(0), 's--', color='tab:red', label='uemd, best reach (near)')
    for ref, c in [('SW', 'tab:blue'), ('W1 exact', 'k')]:
        ax.plot(lams, rho_all[names.index(ref)], ':', color=c, label=f'{ref} balanced (all)')
    ax.set_xscale('log'); ax.set_xticks(lams); ax.set_xticklabels([_fmt(l) for l in lams])
    ax.set_xlabel('λ (px)  —  exact KR reference, and λ of sw_mass / sliced_uw1')
    ax.set_ylabel('Spearman ρ vs exact KR(λ)')
    ax.set_title('Rank agreement with exact unbalanced W1', fontweight='bold')
    ax.legend(fontsize=7)

    ax = axes[1]
    im = ax.imshow(rho_all[ue], cmap='viridis', aspect='auto')
    for a in range(len(reaches)):
        for b in range(len(lams)):
            ax.text(b, a, f"{rho_all[ue][a, b]:.3f}\n{rho_near[ue][a, b]:.3f}", ha='center', va='center', fontsize=7,
                    color='w')
    ax.set_xticks(range(len(lams))); ax.set_xticklabels([_fmt(l) for l in lams])
    ax.set_yticks(range(len(reaches))); ax.set_yticklabels([_fmt(x) for x in reaches])
    ax.set_xlabel('exact KR λ (px)'); ax.set_ylabel('uemd reach (px)')
    ax.set_title('uemd Spearman ρ (top: all, bottom: near)', fontweight='bold')
    fig.colorbar(im, ax=ax)

    ax = axes[2]
    j = list(lams).index(LAM_PLOT)
    kr = r['kr'][j]
    for name, c in [(f'sw_mass λ={_fmt(LAM_PLOT)}', 'tab:orange'), (f'sliced_uw1 λ={_fmt(LAM_PLOT)}', 'tab:green'),
                    (f'uemd reach={_fmt(LAM_PLOT)}', 'tab:red')]:
        v = r['vals'][names.index(name)]
        s = np.median(kr / np.maximum(v, 1e-12))
        ax.scatter(kr, v * s, s=5, alpha=0.4, color=c, label=f'{name} × {s:.2f}   ρ = {spearmanr(kr, v)[0]:.3f}')
    lim = [0, np.percentile(kr, 99) * 1.1]
    ax.plot(lim, lim, 'k--', lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f'exact KR, λ = {_fmt(LAM_PLOT)} px'); ax.set_ylabel('approximation × median ratio')
    ax.set_title(f'Val pairs ({N_TARGETS} × {N_OTHERS})', fontweight='bold')
    ax.legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_val_agreement.png"), dpi=140, facecolor='white')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    t = r['times'] * 1e3
    ok = ~np.isnan(t)
    cols = [next((c for f, c in FAMILY_COLORS.items() if n.startswith(f)), 'tab:blue') for n in np.array(names)[ok]]
    ax.barh(np.array(names)[ok], t[ok], color=cols)
    ax.set_xscale('log'); ax.set_xlabel('ms per image (forward + backward)')
    ax.invert_yaxis()
    ax.set_title('Loss cost per image', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_timing.png"), dpi=140, facecolor='white')
    plt.close(fig)


def plot_sweeps(r):
    sweep, deltas, names, axes_n, moms = r['sweep'], r['deltas'], list(r['names']), list(r['axes']), r['moms']
    L = _fmt(LAM_PLOT)
    curves = [(f'KR exact λ={L}', 'k', '--'), ('W1 exact', '0.5', '--'), ('SW', 'tab:blue', '-'),
              (f'sw_mass λ={L}', 'tab:orange', '-'), (f'sliced_uw1 λ={L}', 'tab:green', '-'),
              (f'uemd reach={L}', 'tab:red', '-'), ('uemd reach=0.5', 'tab:red', ':')]

    def panel(ax, ei, ax_i, items):
        for name, c, ls in items:
            v = sweep[ei, ax_i, names.index(name)]
            ax.plot(deltas, v / max(np.nanmax(v), 1e-12), color=c, ls=ls, lw=1.5, marker='o', markersize=2, label=name)
        ax.axvline(0, color='k', lw=0.8, ls='--')
        ax.set_ylim(0, 1.05)

    n_ev = len(moms)
    fig, axs = plt.subplots(n_ev, len(axes_n), figsize=(4.2 * len(axes_n), 3.1 * n_ev), squeeze=False)
    for ei, p in enumerate(moms):
        for ax_i, a in enumerate(axes_n):
            panel(axs[ei, ax_i], ei, ax_i, curves)
            if ei == 0:
                axs[ei, ax_i].set_title(f"sweep {a}", fontsize=11, fontweight='bold')
            if ei == n_ev - 1:
                axs[ei, ax_i].set_xlabel('Δ from truth (MeV/c)')
        axs[ei, 0].set_ylabel(f"({p[0]:+.0f}, {p[1]:+.0f}, {p[2]:+.0f})\nloss / max", fontsize=9)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Unbalanced losses along momentum offsets (λ = reach = {L} px; LDM target at truth, fixed noise)",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_ldm_sweeps.png"), dpi=140, facecolor='white')
    plt.close(fig)

    # parameter dependence, |p| axis
    ax_i = axes_n.index('|p|')
    fams = [('sw_mass', 'λ', LAMS), ('sliced_uw1', 'λ', LAMS), ('uemd', 'reach', REACHES)]
    fig, axs = plt.subplots(n_ev, 3, figsize=(13, 3.1 * n_ev), squeeze=False)
    for ei, p in enumerate(moms):
        for fi, (fam, par, grid) in enumerate(fams):
            cmap = plt.get_cmap({'sw_mass': 'Oranges', 'sliced_uw1': 'Greens', 'uemd': 'Reds'}[fam])
            items = [(f'KR exact λ={L}', 'k', '--')] + [
                (f'{fam} {par}={_fmt(g)}', cmap(c), '-') for g, c in zip(grid, np.linspace(0.35, 0.95, len(grid)))]
            panel(axs[ei, fi], ei, ax_i, items)
            if ei == 0:
                axs[ei, fi].set_title(f"{fam} along |p|", fontsize=11, fontweight='bold')
                axs[ei, fi].legend(fontsize=7)
            if ei == n_ev - 1:
                axs[ei, fi].set_xlabel('Δ|p| from truth (MeV/c)')
        axs[ei, 0].set_ylabel(f"|p| = {np.linalg.norm(p):.0f}\nloss / max", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plot_ldm_sweeps_params.png"), dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == "__main__":
    if '--plot-only' not in sys.argv:
        import torch
        assert torch.cuda.is_available(), "run on a GPU node"
        val_imgs, val_moms = load_val()
        val_t = torch.tensor(val_imgs, device='cuda')
        sanity(val_t)
        plot_val(run_val_pairs(val_t, val_moms))
        plot_sweeps(run_sweeps(val_moms))
    else:
        plot_val(np.load(VAL_RESULTS))
        plot_sweeps(np.load(SWP_RESULTS))
    print(f"\nSaved plots + results to {OUT_DIR}")
