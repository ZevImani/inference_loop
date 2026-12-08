"""
plot_loss_surface.py

Visualise the 3-D EMD loss volume produced by compute_loss_volume.py and
demonstrate that the loss landscape is degenerate along pz relative to px/py.

Outputs (saved next to the .npz file)
--------------------------------------
  plot_loss_slices.png    – three 2-D cross-sections through the truth momentum
  plot_loss_profiles.png  – 1-D line profiles + gradient magnitudes per axis
  plot_pz_valley.png      – pz vs. min-over-shell loss, compared to px / py

Usage
-----
  python plot_loss_surface.py [loss_volume_b0_e53.npz]
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Load data ──────────────────────────────────────────────────────────────────
npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), 'loss_volume_b0_e53.npz')

d          = np.load(npz_path)
lv         = d['loss_volume']          # (nx, ny, nz) float32, NaN outside shell
mask       = d['shell_mask']           # (nx, ny, nz) bool
px_vals    = d['px_vals']              # (nx,)
py_vals    = d['py_vals']              # (ny,)
pz_vals    = d['pz_vals']             # (nz,)
truth_mom  = d['truth_mom']            # (3,)
p_min      = float(d['p_min'])
p_max      = float(d['p_max'])

tpx, tpy, tpz = truth_mom
OUT_DIR = os.path.dirname(os.path.abspath(npz_path))

# Nearest grid indices to truth momentum
ix = int(np.argmin(np.abs(px_vals - tpx)))
iy = int(np.argmin(np.abs(py_vals - tpy)))
iz = int(np.argmin(np.abs(pz_vals - tpz)))

# Clamp to valid (in-shell) region ─ if exact slice has only NaNs, note it
def nearest_valid_slice_z(lv, iz):
    """Walk iz ± until we find a pz slice that has at least one valid point."""
    n = lv.shape[2]
    for delta in range(n):
        for sign in (0, 1, -1):
            zi = iz + sign * delta
            if 0 <= zi < n and not np.all(np.isnan(lv[:, :, zi])):
                return zi
    return iz

iz_plot = nearest_valid_slice_z(lv, iz)

print(f"Truth  : px={tpx:.1f}  py={tpy:.1f}  pz={tpz:.1f} MeV/c")
print(f"Grid ix: {ix}  iy: {iy}  iz: {iz}  (iz_plot={iz_plot})")
print(f"Loss range: {np.nanmin(lv):.4f} – {np.nanmax(lv):.4f}")

# ── Colour normalisation (shared across panels) ────────────────────────────────
vmin = np.nanpercentile(lv[mask], 2)
vmax = np.nanpercentile(lv[mask], 98)
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
cmap = 'viridis_r'   # low loss = bright / high loss = dark

def axis_label(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title,   fontsize=12)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 – 2-D cross-sections
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    f'EMD loss surface cross-sections\n'
    f'Truth: ({tpx:.0f}, {tpy:.0f}, {tpz:.0f}) MeV/c   '
    f'shell: {p_min:.0f}–{p_max:.0f} MeV/c',
    fontsize=13)

def plot_slice(ax, data2d, xvals, yvals, xlabel, ylabel, title,
               truth_x, truth_y, mark_truth=True):
    """Pcolormesh of a 2-D slice; NaN rendered as white."""
    X, Y = np.meshgrid(xvals, yvals, indexing='ij')
    im = ax.pcolormesh(X, Y, data2d, norm=norm, cmap=cmap,
                       shading='nearest', rasterized=True)
    plt.colorbar(im, ax=ax, label='EMD loss', fraction=0.046, pad=0.04)
    if mark_truth:
        ax.axvline(truth_x, color='r', lw=1.2, ls='--', alpha=0.8, label='truth')
        ax.axhline(truth_y, color='r', lw=1.2, ls='--', alpha=0.8)
        ax.scatter([truth_x], [truth_y], color='r', s=60, zorder=5)
    axis_label(ax, xlabel, ylabel, title)
    ax.set_aspect('equal')
    ax.legend(fontsize=9)

# px–py at truth pz
slice_xy = lv[:, :, iz_plot]
plot_slice(axes[0], slice_xy, px_vals, py_vals,
           'px (MeV/c)', 'py (MeV/c)',
           f'px–py  (pz ≈ {pz_vals[iz_plot]:.0f} MeV/c)',
           tpx, tpy)

# px–pz at truth py
slice_xz = lv[:, iy, :]
plot_slice(axes[1], slice_xz, px_vals, pz_vals,
           'px (MeV/c)', 'pz (MeV/c)',
           f'px–pz  (py ≈ {py_vals[iy]:.0f} MeV/c)',
           tpx, tpz)

# py–pz at truth px
slice_yz = lv[ix, :, :]
plot_slice(axes[2], slice_yz, py_vals, pz_vals,
           'py (MeV/c)', 'pz (MeV/c)',
           f'py–pz  (px ≈ {px_vals[ix]:.0f} MeV/c)',
           tpy, tpz)

plt.tight_layout()
out1 = os.path.join(OUT_DIR, 'plot_loss_slices.png')
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out1}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1b – 3-D surface plots (EMD as height)
# ══════════════════════════════════════════════════════════════════════════════
fig3d = plt.figure(figsize=(16, 5))
fig3d.suptitle(
    f'EMD loss surface (height = loss)\n'
    f'Truth: ({tpx:.0f}, {tpy:.0f}, {tpz:.0f}) MeV/c   '
    f'shell: {p_min:.0f}–{p_max:.0f} MeV/c',
    fontsize=13)

def plot_surface_3d(ax, data2d, xvals, yvals, xlabel, ylabel, title,
                    truth_x, truth_y):
    X, Y = np.meshgrid(xvals, yvals, indexing='ij')
    Z = data2d.copy()
    z_floor = np.nanmin(Z[Z > 0]) if np.any(Z > 0) else 1e-3
    Z_filled = np.where(np.isnan(Z) | (Z <= 0), z_floor, Z)
    Z_log = np.log10(Z_filled)

    log_norm = mcolors.Normalize(vmin=np.nanmin(Z_log), vmax=np.nanmax(Z_log))
    ax.plot_surface(X, Y, Z_log, facecolors=matplotlib.colormaps[cmap](log_norm(Z_log)),
                    rcount=80, ccount=80, alpha=0.85, linewidth=0)

    # mark truth location as a vertical line from floor to surface
    # find loss at truth (nearest grid point)
    ix_l = int(np.argmin(np.abs(xvals - truth_x)))
    iy_l = int(np.argmin(np.abs(yvals - truth_y)))
    z_truth = data2d[ix_l, iy_l]
    if not np.isnan(z_truth) and z_truth > 0:
        z_log_floor = np.nanmin(Z_log)
        z_log_truth = np.log10(z_truth)
        ax.plot([truth_x, truth_x], [truth_y, truth_y],
                [z_log_floor, z_log_truth], color='r', lw=2, zorder=10)
        ax.scatter([truth_x], [truth_y], [z_log_truth],
                   color='r', s=60, zorder=11, label='truth')

    ax.set_xlabel(xlabel, fontsize=10, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=6)
    ax.set_zlabel('log₁₀(EMD loss)', fontsize=10, labelpad=6)
    ax.set_title(title, fontsize=11)
    if not np.isnan(z_truth) and z_truth > 0:
        ax.legend(fontsize=8)

ax3d_1 = fig3d.add_subplot(131, projection='3d')
ax3d_2 = fig3d.add_subplot(132, projection='3d')
ax3d_3 = fig3d.add_subplot(133, projection='3d')

plot_surface_3d(ax3d_1, slice_xy, px_vals, py_vals,
                'px (MeV/c)', 'py (MeV/c)',
                f'px–py  (pz ≈ {pz_vals[iz_plot]:.0f} MeV/c)',
                tpx, tpy)

plot_surface_3d(ax3d_2, slice_xz, px_vals, pz_vals,
                'px (MeV/c)', 'pz (MeV/c)',
                f'px–pz  (py ≈ {py_vals[iy]:.0f} MeV/c)',
                tpx, tpz)

plot_surface_3d(ax3d_3, slice_yz, py_vals, pz_vals,
                'py (MeV/c)', 'pz (MeV/c)',
                f'py–pz  (px ≈ {px_vals[ix]:.0f} MeV/c)',
                tpy, tpz)

plt.tight_layout()
out1b = os.path.join(OUT_DIR, 'plot_loss_slices_3d.png')
plt.savefig(out1b, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out1b}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 – 1-D profiles along each axis + gradient magnitudes
# ══════════════════════════════════════════════════════════════════════════════
# Extract profiles by fixing the other two coordinates at the truth indices
prof_px = lv[:, iy, iz]   # vary px
prof_py = lv[ix, :, iz]   # vary py
prof_pz = lv[ix, iy, :]   # vary pz

def safe_gradient(vals, axis_vals):
    """Numerical gradient; NaN gaps handled by linear interpolation first."""
    step = float(axis_vals[1] - axis_vals[0])
    v    = vals.copy().astype(np.float64)
    # interpolate NaNs for gradient computation only
    x    = np.arange(len(v))
    ok   = ~np.isnan(v)
    if ok.sum() < 2:
        return np.full_like(v, np.nan)
    v_interp = np.interp(x, x[ok], v[ok])
    grad     = np.gradient(v_interp, step)
    grad[~ok] = np.nan
    return grad

grad_px = safe_gradient(prof_px, px_vals)
grad_py = safe_gradient(prof_py, py_vals)
grad_pz = safe_gradient(prof_pz, pz_vals)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle(
    f'1-D loss profiles & gradient magnitudes through truth momentum\n'
    f'({tpx:.0f}, {tpy:.0f}, {tpz:.0f}) MeV/c',
    fontsize=13)

colors = {'px': '#1f77b4', 'py': '#ff7f0e', 'pz': '#d62728'}

def plot_profile(ax, xvals, prof, color, xlabel, label, truth_x):
    ax.plot(xvals, prof, color=color, lw=1.8, label=label)
    ax.axvline(truth_x, color='k', lw=1, ls='--', alpha=0.7, label='truth')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel('EMD loss', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

def plot_gradient(ax, xvals, grad, color, xlabel, label):
    ax.plot(xvals, np.abs(grad), color=color, lw=1.8, label=f'|d(loss)/d({label})|')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel('|gradient|  (loss / MeV/c)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plot_profile(axes[0, 0], px_vals, prof_px, colors['px'],
             'px (MeV/c)', 'loss vs px', tpx)
plot_profile(axes[0, 1], py_vals, prof_py, colors['py'],
             'py (MeV/c)', 'loss vs py', tpy)
plot_profile(axes[0, 2], pz_vals, prof_pz, colors['pz'],
             'pz (MeV/c)', 'loss vs pz', tpz)

plot_gradient(axes[1, 0], px_vals, grad_px, colors['px'], 'px (MeV/c)', 'px')
plot_gradient(axes[1, 1], py_vals, grad_py, colors['py'], 'py (MeV/c)', 'py')
plot_gradient(axes[1, 2], pz_vals, grad_pz, colors['pz'], 'pz (MeV/c)', 'pz')

plt.tight_layout()
out2 = os.path.join(OUT_DIR, 'plot_loss_profiles.png')
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out2}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 – "valley" plot: for each slice along one axis, find the minimum
#             loss over all valid (in-shell) points in the other two axes.
#             A flat valley along pz demonstrates pz degeneracy.
# ══════════════════════════════════════════════════════════════════════════════
def marginal_min(lv, keep_axis):
    """Min over all axes except keep_axis, ignoring NaN."""
    axes = tuple(i for i in range(lv.ndim) if i != keep_axis)
    return np.nanmin(lv, axis=axes)

min_px = marginal_min(lv, 0)   # min over py,pz for each px slice
min_py = marginal_min(lv, 1)
min_pz = marginal_min(lv, 2)

# Gradient of the valley floors
gval_px = safe_gradient(min_px, px_vals)
gval_py = safe_gradient(min_py, py_vals)
gval_pz = safe_gradient(min_pz, pz_vals)

# RMS gradient (a single number per axis for comparison)
rms = lambda g: np.sqrt(np.nanmean(g**2))
print(f'\nRMS valley gradient:  px={rms(gval_px):.5f}  py={rms(gval_py):.5f}  pz={rms(gval_pz):.5f}  (loss / MeV/c)')

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle(
    'Minimum EMD loss vs. each momentum component\n'
    '(min taken over the other two components within the shell)\n'
    'Flat curve → degenerate / uninformative axis',
    fontsize=12)

def plot_valley(ax, xvals, valley, color, xlabel, truth_x, rms_g):
    ax.plot(xvals, valley, color=color, lw=2)
    ax.axvline(truth_x, color='k', lw=1, ls='--', alpha=0.7, label='truth')
    ax.fill_between(xvals, valley, np.nanmin(valley),
                    alpha=0.18, color=color)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('min EMD loss', fontsize=12)
    ax.set_title(f'RMS |grad| = {rms_g:.5f}', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plot_valley(axes[0], px_vals, min_px, colors['px'], 'px (MeV/c)', tpx, rms(gval_px))
plot_valley(axes[1], py_vals, min_py, colors['py'], 'py (MeV/c)', tpy, rms(gval_py))
plot_valley(axes[2], pz_vals, min_pz, colors['pz'], 'pz (MeV/c)', tpz, rms(gval_pz))

plt.tight_layout()
out3 = os.path.join(OUT_DIR, 'plot_pz_valley.png')
plt.savefig(out3, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out3}')

# ── Summary stats ──────────────────────────────────────────────────────────────
print('\nGradient magnitude summary (mean |grad| along 1-D profile through truth):')
for name, g, t in [('px', grad_px, tpx), ('py', grad_py, tpy), ('pz', grad_pz, tpz)]:
    print(f'  {name}: mean |grad| = {np.nanmean(np.abs(g)):.5f}   '
          f'max |grad| = {np.nanmax(np.abs(g)):.5f}   (loss / MeV/c)')
