"""
slicedW_vs_emd.py

Compares sliced Wasserstein-1 (protoninfer.losses.sliced_wasserstein_loss) against
the Sinkhorn EMD currently used for inference (emd_loss_with_gradients, geomloss
W1, blur=0.01).  Run on a GPU node from any directory.

Sections
  0. Sanity checks      — SW(x, x) = 0; point-mass shift ≈ 2/π·d; batched == looped.
  1. Timing             — forward+backward wall time per image on real val images:
                          EMD (blur 0.01, 0.5) vs SW (several n_proj), looped and batched.
  2. Val-set agreement  — N_TARGETS val images × N_OTHERS val images:
                          EMD-vs-SW rank correlation, each loss vs true |Δp|,
                          and cosine similarity of the image-space gradients.
  3. LDM sweeps         — for N_EVENTS val momenta, generate the target at truth and
                          sweep px, py, pz by ±SWEEP_RANGE with fixed noise; plot the
                          normalized loss curves (EMD, SW, L2) and report argmin.

Outputs (written next to this script)
  plot_timing.png
  plot_val_agreement.png
  plot_ldm_sweeps.png
  slicedW_vs_emd_results.npz
"""

import os
import sys
import time
sys.path.insert(0, '/n/home11/zimani/inference_loop')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from protoninfer.losses import emd_loss_with_gradients, sliced_wasserstein_loss, l2_loss_with_gradients
from protoninfer.model import DifferentiableLDMGenerator, load_ldm

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
VAL_DIR     = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SEED        = 0

SW_NPROJ    = [16, 64, 256]     # projection counts to time / compare
SW_MAIN     = 64                # n_proj used for sections 2 and 3
EMD_BLURS   = [0.01, 0.5]       # 0.01 = current default; 0.5 = cheaper Sinkhorn reference

N_TIMING    = 64                # images timed per method
N_REPEAT    = 3                 # timing repeats (best-of)

N_TARGETS   = 8                 # section 2: targets
N_OTHERS    = 128               # section 2: comparison images per target

N_EVENTS    = 4                 # section 3: val momenta to sweep around
SWEEP_RANGE = 300.0             # MeV/c, ± around truth
N_SWEEP     = 25
DDIM_STEPS  = 50
NOISE_SEED  = 7

rng = np.random.default_rng(SEED)
print(f"Device: {DEVICE}\n")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ── Load val data ──────────────────────────────────────────────────────────────
def load_val(n_needed):
    imgs, moms, i = [], [], 0
    while sum(len(x) for x in imgs) < n_needed:
        imgs.append(np.load(os.path.join(VAL_DIR, f"batch_{i}.npy")))
        moms.append(np.load(os.path.join(VAL_DIR, f"batch_mom_{i}.npy")))
        i += 1
    return np.concatenate(imgs).astype(np.float32), np.concatenate(moms).astype(np.float32)


n_needed = max(N_TIMING + 1, N_TARGETS + N_OTHERS, N_EVENTS)
val_imgs, val_moms = load_val(n_needed)
nonempty = val_imgs.reshape(len(val_imgs), -1).sum(1) > 0               # drop empty images
val_imgs, val_moms = val_imgs[nonempty], val_moms[nonempty]
print(f"Loaded {len(val_imgs)} val images from {VAL_DIR}\n")
val_t = torch.tensor(val_imgs, device=DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
# 0. Sanity checks
# ══════════════════════════════════════════════════════════════════════════════
print("── 0. Sanity checks ──")
a = torch.zeros(64, 64, device=DEVICE); a[20, 20] = 1.0
b = torch.zeros(64, 64, device=DEVICE); b[20, 30] = 1.0
sw_shift = float(sliced_wasserstein_loss(a, b, n_proj=256))
print(f"  point mass shifted 10 px:  SW = {sw_shift:.3f}  (expected 2/π·10 = {20 / np.pi:.3f})"
      f"   EMD = {float(emd_loss_with_gradients(a, b)):.3f}  (expected 10)")
print(f"  SW(x, x) = {float(sliced_wasserstein_loss(val_t[0], val_t[0])):.2e}")
g = val_t[:8].clone().requires_grad_(True)
sw_b = sliced_wasserstein_loss(g, val_t[8])
sw_l = torch.stack([sliced_wasserstein_loss(g[i], val_t[8]) for i in range(8)])
sw_b.sum().backward()
print(f"  batched == looped: {torch.allclose(sw_b, sw_l, rtol=1e-4)}   "
      f"grad nonzero: {bool(g.grad.abs().sum() > 0)}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Timing (forward + backward)
# ══════════════════════════════════════════════════════════════════════════════
print("── 1. Timing (forward + backward, per image) ──")
tgt  = val_t[N_TIMING]
gens = val_t[:N_TIMING]


def time_looped(fn):
    best = np.inf
    for _ in range(N_REPEAT):
        sync(); t0 = time.perf_counter()
        for i in range(N_TIMING):
            x = gens[i].clone().requires_grad_(True)
            fn(x, tgt).backward()
        sync(); best = min(best, time.perf_counter() - t0)
    return best / N_TIMING


def time_batched(fn):
    best = np.inf
    for _ in range(N_REPEAT):
        sync(); t0 = time.perf_counter()
        x = gens.clone().requires_grad_(True)
        fn(x, tgt).sum().backward()
        sync(); best = min(best, time.perf_counter() - t0)
    return best / N_TIMING


methods = {}
for blur in EMD_BLURS:
    methods[f"EMD blur={blur}"] = time_looped(lambda x, y, b=blur: emd_loss_with_gradients(x, y, reg=b))
for n in SW_NPROJ:
    methods[f"SW L={n}"] = time_looped(lambda x, y, n=n: sliced_wasserstein_loss(x, y, n_proj=n))
for n in SW_NPROJ:
    methods[f"SW L={n} (batch {N_TIMING})"] = time_batched(lambda x, y, n=n: sliced_wasserstein_loss(x, y, n_proj=n))

t_ref = methods[f"EMD blur={EMD_BLURS[0]}"]
for k, v in methods.items():
    print(f"  {k:<26s} {v * 1e3:9.3f} ms/img   ({t_ref / v:7.1f}× vs EMD blur={EMD_BLURS[0]})")
print()

fig, ax = plt.subplots(figsize=(8, 4.5))
names = list(methods.keys())
vals  = np.array([methods[k] * 1e3 for k in names])
colors = ['tab:red' if k.startswith('EMD') else ('tab:blue' if 'batch' not in k else 'tab:cyan') for k in names]
ax.barh(names, vals, color=colors)
ax.set_xscale('log')
ax.set_xlabel('ms per image (forward + backward, log scale)')
ax.invert_yaxis()
for i, v in enumerate(vals):
    ax.text(v * 1.08, i, f"{v:.3g} ms  ({t_ref / (v / 1e3):.0f}×)", va='center', fontsize=8)
ax.set_title(f"Loss cost on 64×64 val images  [{DEVICE}]", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "plot_timing.png"), dpi=140, facecolor='white')
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Agreement on val pairs
# ══════════════════════════════════════════════════════════════════════════════
print("── 2. Val-set agreement ──")
emd_v, sw_v, dp_v, cos_v, rho_emd_sw = [], [], [], [], []
for ti in range(N_TARGETS):
    tgt  = val_t[ti]
    oth  = range(N_TARGETS, N_TARGETS + N_OTHERS)
    e_row, s_row, d_row = [], [], []
    for oi in oth:
        x_e = val_t[oi].clone().requires_grad_(True)
        e = emd_loss_with_gradients(x_e, tgt); e.backward()
        x_s = val_t[oi].clone().requires_grad_(True)
        s = sliced_wasserstein_loss(x_s, tgt, n_proj=SW_MAIN); s.backward()
        cos_v.append(float(torch.nn.functional.cosine_similarity(
            x_e.grad.flatten(), x_s.grad.flatten(), dim=0)))
        e_row.append(float(e)); s_row.append(float(s))
        d_row.append(float(np.linalg.norm(val_moms[oi] - val_moms[ti])))
    rho_emd_sw.append(spearmanr(e_row, s_row)[0])
    emd_v += e_row; sw_v += s_row; dp_v += d_row

emd_v, sw_v, dp_v, cos_v = map(np.array, (emd_v, sw_v, dp_v, cos_v))
rho_all   = spearmanr(emd_v, sw_v)[0]
rho_emd_p = spearmanr(emd_v, dp_v)[0]
rho_sw_p  = spearmanr(sw_v, dp_v)[0]
ratio     = sw_v / np.maximum(emd_v, 1e-12)
print(f"  Spearman(EMD, SW)       pooled = {rho_all:.3f}   per-target mean = {np.mean(rho_emd_sw):.3f}")
print(f"  Spearman(EMD, |Δp|)     = {rho_emd_p:.3f}")
print(f"  Spearman(SW,  |Δp|)     = {rho_sw_p:.3f}")
print(f"  SW / EMD ratio          median = {np.median(ratio):.3f}  (2/π = {2 / np.pi:.3f})")
print(f"  grad cosine similarity  median = {np.median(cos_v):.3f}   "
      f"10–90% = [{np.percentile(cos_v, 10):.3f}, {np.percentile(cos_v, 90):.3f}]\n")

fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
ax = axes[0]
ax.scatter(emd_v, sw_v, s=6, alpha=0.5)
lim = [0, max(emd_v.max(), sw_v.max()) * 1.05]
ax.plot(lim, lim, 'k--', lw=0.8, label='y = x')
ax.plot(lim, [2 / np.pi * l for l in lim], 'k:', lw=0.8, label='y = (2/π)x')
ax.set_xlabel('EMD (Sinkhorn W1)'); ax.set_ylabel(f'SW1 (L={SW_MAIN})')
ax.set_title(f'SW vs EMD   ρ_s = {rho_all:.3f}'); ax.legend(fontsize=8)

ax = axes[1]
ax.scatter(dp_v, emd_v, s=6, alpha=0.5, color='tab:red')
ax.set_xlabel('|Δp| (MeV/c)'); ax.set_ylabel('EMD')
ax.set_title(f'EMD vs |Δp|   ρ_s = {rho_emd_p:.3f}')

ax = axes[2]
ax.scatter(dp_v, sw_v, s=6, alpha=0.5, color='tab:blue')
ax.set_xlabel('|Δp| (MeV/c)'); ax.set_ylabel('SW1')
ax.set_title(f'SW vs |Δp|   ρ_s = {rho_sw_p:.3f}')

ax = axes[3]
ax.hist(cos_v, bins=40, color='gray')
ax.axvline(np.median(cos_v), color='k', ls='--', label=f'median {np.median(cos_v):.2f}')
ax.set_xlabel('cos(∇_img EMD, ∇_img SW)'); ax.set_ylabel('pairs')
ax.set_title('Image-space gradient alignment'); ax.legend(fontsize=8)

fig.suptitle(f"Val pairs: {N_TARGETS} targets × {N_OTHERS} images", fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "plot_val_agreement.png"), dpi=140, facecolor='white')
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 3. LDM momentum sweeps
# ══════════════════════════════════════════════════════════════════════════════
print("── 3. LDM momentum sweeps ──")
ldm = load_ldm(DEVICE)
generator = DifferentiableLDMGenerator(ldm, device=DEVICE, ddim_steps_standard=DDIM_STEPS)


def generate(p):
    torch.manual_seed(NOISE_SEED)
    with torch.no_grad():
        return generator(*[float(v) for v in p]).float()


deltas   = np.linspace(-SWEEP_RANGE, SWEEP_RANGE, N_SWEEP)
LOSSES   = {
    'EMD': lambda x, y: emd_loss_with_gradients(x, y),
    'SW':  lambda x, y: sliced_wasserstein_loss(x, y, n_proj=SW_MAIN),
    'L2':  l2_loss_with_gradients,
}
L_COLORS = {'EMD': 'tab:red', 'SW': 'tab:blue', 'L2': 'tab:gray'}
event_ids = rng.choice(len(val_moms), size=N_EVENTS, replace=False)
sweep = np.zeros((N_EVENTS, 3, len(LOSSES), N_SWEEP))  # [event, axis, loss, step]

for ei, idx in enumerate(event_ids):
    p_true = val_moms[idx]
    tgt = generate(p_true)
    print(f"  event {ei}: p = ({p_true[0]:+.0f}, {p_true[1]:+.0f}, {p_true[2]:+.0f})")
    for ax_i in range(3):
        for si, d in enumerate(deltas):
            p = p_true.copy(); p[ax_i] += d
            gen = generate(p)
            for li, fn in enumerate(LOSSES.values()):
                sweep[ei, ax_i, li, si] = float(fn(gen, tgt))
        argmins = {name: deltas[np.argmin(sweep[ei, ax_i, li])] for li, name in enumerate(LOSSES)}
        print(f"    {'xyz'[ax_i]}-sweep argmin Δ: " +
              "  ".join(f"{k}={v:+.0f}" for k, v in argmins.items()))

fig, axes = plt.subplots(N_EVENTS, 3, figsize=(14, 3.1 * N_EVENTS), squeeze=False)
for ei, idx in enumerate(event_ids):
    p_true = val_moms[idx]
    for ax_i in range(3):
        ax = axes[ei, ax_i]
        for li, name in enumerate(LOSSES):
            c = sweep[ei, ax_i, li]
            ax.plot(deltas, c / max(c.max(), 1e-12), color=L_COLORS[name], lw=1.8,
                    marker='o', markersize=3, label=name if name != 'SW' else f'SW (L={SW_MAIN})')
        ax.axvline(0, color='k', lw=0.8, ls='--')
        ax.set_ylim(0, 1.05)
        if ei == 0:
            ax.set_title(f"sweep p{'xyz'[ax_i]}", fontsize=11, fontweight='bold')
        if ei == N_EVENTS - 1:
            ax.set_xlabel('Δ from truth (MeV/c)')
        if ax_i == 0:
            ax.set_ylabel(f"({p_true[0]:+.0f}, {p_true[1]:+.0f}, {p_true[2]:+.0f})\nloss / max", fontsize=9)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Loss vs single-component momentum offset  (LDM target at truth, fixed noise)",
             fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "plot_ldm_sweeps.png"), dpi=140, facecolor='white')
plt.close(fig)

np.savez(os.path.join(OUT_DIR, "slicedW_vs_emd_results.npz"),
         timing_names=np.array(list(methods.keys())), timing_ms=np.array(list(methods.values())) * 1e3,
         emd=emd_v, sw=sw_v, dp=dp_v, grad_cos=cos_v,
         sweep=sweep, sweep_deltas=deltas, sweep_losses=np.array(list(LOSSES.keys())),
         sweep_moms=val_moms[event_ids])
print(f"\nSaved plots + results to {OUT_DIR}")
