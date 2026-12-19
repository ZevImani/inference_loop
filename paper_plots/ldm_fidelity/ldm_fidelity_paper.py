"""
ldm_fidelity_paper.py: paper figure `fig:ldm_samples` (proton LDM fidelity at matched momenta).

Replots the cache of ldm_fidelity.py (GPU job 2145433, 2026-12-13; docs/FINDINGS.md §7, "Proton LDM
fidelity (P2)"): 4096 validation protons, one 50-step DDIM sample (eta 0, seed 0) per event at the
event's true momentum, simulated and generated images both cut at 0.05 MeV per pixel.

Top: six validation events at KE of about 50 to 100 MeV (simulated, top row) and the LDM sample at the
same momentum (generated, bottom row). Each panel shows the full 64 x 64 image with the vertex at the
center, so every panel has the same scale (Zev, 2026-12-18: a zoomed crop hid how short a track is, and an
off-center start looked like two tracks; it was a 36 x 36 window around the track); color is the deposited energy per pixel on a log scale.
Bottom, left to right (all 4096 events):
  (a) total deposited energy vs KE (median per 5 MeV KE bin), with the event-matched generated / simulated
      ratio below: median per KE bin (points, bootstrap SE) and its 16-84% band (event-to-event spread)
  (b) projected track length (Dijkstra path along the track, cm), with the generated / simulated ratio
  (c) energy in a 5 x 5 pixel box around each point of the track's principal line vs the 3D residual range
      (distance from the stopping end, pixels x p_T/|p|, in cm): the Bragg peak. Ratio below.
  (d) conditioning (linear angle axis, 0-20 deg): cumulative fraction of the 3D angle error (|p_z|-folded) of the reco ResNet
      (ResNet50_edep_v4) applied to simulated images, to generated images, and to the same generated images
      divided by one constant (the median generated / simulated energy ratio, 0.977). Read from
      energy_scale_test.npz (GPU job 2462777, 2026-12-14; same events and seed, regenerated; its summary
      numbers match the cached run to 0.01 deg), so all three curves come from one sample.
The track width (PCA, 1.7% wider in generated images) is not drawn (no room at four panels); its
histogram is in the .txt.
Observables are computed in ldm_fidelity.py (observe(), reco stage); this script only bins them.

CPU, a few seconds, login node is fine (reads only the 1.5 MB cache). From the repo root:
    python paper_plots/ldm_fidelity/ldm_fidelity_paper.py
Inputs:
    paper_plots/ldm_fidelity/ldm_fidelity.npz       (written by ldm_fidelity.py on a GPU node)
    paper_plots/ldm_fidelity/energy_scale_test.npz  (written by energy_scale_test.py on a GPU node; panel d)
Outputs:
    paper/images/plot_ldm_fidelity_paper.pdf     (the draft includes this as fig:ldm_samples)
    paper_plots/ldm_fidelity/plot_ldm_fidelity_paper.png
    paper_plots/ldm_fidelity/plot_ldm_fidelity_paper.txt   (every plotted number, source file)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CACHE = os.path.join(HERE, 'ldm_fidelity.npz')
ESCALE = os.path.join(HERE, 'energy_scale_test.npz')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_ldm_fidelity_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_ldm_fidelity_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_ldm_fidelity_paper.txt')

M_P = 938.272                 # MeV/c^2 (as ldm_fidelity.py)
PIX_CM = 0.3                  # 3 mm pixels
PIXEL_CUT = 0.05              # MeV, generator's cut, applied to both sets
STRIP = [40, 39, 29, 9, 22, 56]   # indices into the cached 64 example pairs (KE ~ 51, 62, 69, 80, 90, 98 MeV)
WIN = 64                      # shown window (pixels): the full image, vertex at the center (Zev, 2026-12-18; was 36)
MIN_TRACK_LENGTH = 12         # px; kink-rate selection, as ldm_fidelity.py
KINK_T = (15, 20, 30, 45)
KE_EDGES = np.arange(50.0, 100.01, 5.0)   # MeV; panel (a) bins
DEDX_MIN_POINTS = 50          # residual-range bins plotted need this many line points in both sets

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
C_SIM, C_GEN = BLUE, ORANGE
CMAP = plt.get_cmap('viridis').copy()
CMAP.set_bad('white')

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def kinetic_energy(moms):
    p = np.linalg.norm(moms, axis=1)
    return np.sqrt(p ** 2 + M_P ** 2) - M_P


def angle_between(a, b):
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def reco_angle3d(pred, moms):
    """pz-folded 3D angle (deg) between the reco momentum and the truth (as ldm_fidelity.reco_errors)."""
    return angle_between(pred[:, :3], np.column_stack([moms[:, :2], np.abs(moms[:, 2])]))


def hist(a, bins):
    a = a[np.isfinite(a)]
    n, _ = np.histogram(np.clip(a, bins[0], bins[-1] - 1e-9), bins)
    return n, len(a)


def ratio(nr, Nr, ng, Ng):
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (ng / Ng) / (nr / Nr)
        e = r * np.sqrt(1.0 / ng + 1.0 / nr)
    ok = (nr > 0) & (ng > 0)
    return np.where(ok, r, np.nan), np.where(ok, e, np.nan)


def dedx(s, c):
    """Mean box energy per line point in each residual-range bin, with the ratio-estimator SE over events."""
    S, C = s.sum(0).astype(np.float64), c.sum(0).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = np.where(C > 0, S / C, np.nan)
        se = np.sqrt(((s - np.nan_to_num(R) * c) ** 2).sum(0)) / C
    return R, se, C


def crop_window(a, b):
    """Top-left (row, col) of a WIN x WIN window holding the lit pixels of both images."""
    lit = np.argwhere((a > 0) | (b > 0))
    if len(lit) == 0:
        return (32 - WIN // 2,) * 2
    mid = (lit.min(0) + lit.max(0)) / 2.0
    return tuple(int(np.clip(round(m - WIN / 2), 0, 64 - WIN)) for m in mid)


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def step(ax, edges, y, color, label=None, lw=1.2):
    ax.stairs(y, edges, color=color, lw=lw, label=label)


def ratio_panel(ax, x, r, e, xlim, ylim=(0.8, 1.2)):
    style(ax)
    ax.axhline(1.0, color=INK2, lw=0.7, zorder=1)
    ax.errorbar(x, r, yerr=e, fmt='o', ms=2.0, color=INK, lw=0.7, capsize=0, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_ylabel('gen./sim.', fontsize=7)
    ax.set_yticks([ylim[0] + (ylim[1] - ylim[0]) * f for f in (0.25, 0.5, 0.75)])


def main():
    z = np.load(CACHE)
    keys = [str(k) for k in z['obs_keys']]
    moms, ke = z['moms'], kinetic_energy(z['moms'])
    o_r, o_g = z['obs_real'], z['obs_gen']
    col = {k: keys.index(k) for k in keys}
    N = len(moms)
    T = []          # text report lines

    # ── derived quantities ──
    frac_r, frac_g = o_r[:, col['edep']] / ke, o_g[:, col['edep']] / ke
    len_r, len_g = o_r[:, col['trk_len']] * PIX_CM, o_g[:, col['trk_len']] * PIX_CM          # cm
    wid_r, wid_g = o_r[:, col['pca_wid']] * PIX_CM * 10, o_g[:, col['pca_wid']] * PIX_CM * 10  # mm
    zs = np.load(ESCALE)
    assert np.array_equal(zs['moms'], moms), 'energy_scale_test.npz has different events'
    escale = float(zs['ratio'])
    a3_r, a3_g = reco_angle3d(zs['reco_real'], moms), reco_angle3d(zs['reco_gen'], moms)
    a3_s = reco_angle3d(zs['reco_gen_glob'], moms)
    Rr, Er, Cr = dedx(z['dedx_sum_real'], z['dedx_cnt_real'])
    Rg, Eg, Cg = dedx(z['dedx_sum_gen'], z['dedx_cnt_gen'])
    rr_edges = z['rr_bins'] * PIX_CM
    rr_mid = 0.5 * (rr_edges[1:] + rr_edges[:-1])
    dmask = (Cr >= DEDX_MIN_POINTS) & (Cg >= DEDX_MIN_POINTS)

    # width: not plotted (no room at 4 panels); histogram kept in the .txt
    bins_w = np.arange(0.0, 30.01, 0.75)
    nr_w, Nr_w = hist(wid_r, bins_w)
    ng_w, Ng_w = hist(wid_g, bins_w)

    # ── figure ──
    W, H = 7.0, 4.9
    fig = plt.figure(figsize=(W, H))
    n = len(STRIP)
    left, right_img, gap = 0.075, 0.90, 0.008
    w = (right_img - left - (n - 1) * gap) / n
    h = w * W / H
    top = 0.955
    y_rows = [top - h, top - 2 * h - 0.012]
    norm = LogNorm(vmin=PIXEL_CUT, vmax=12.0)
    im = None
    strip_rows = []
    for c, i in enumerate(STRIP):
        a, b = z['imgs_real'][i], z['imgs_gen'][i]
        r0, c0 = crop_window(a, b)
        x0 = left + c * (w + gap)
        for k, img in enumerate((a, b)):
            ax = fig.add_axes([x0, y_rows[k], w, h])
            sub = img[r0:r0 + WIN, c0:c0 + WIN]
            im = ax.imshow(np.where(sub > 0, sub, np.nan).T, origin='lower', cmap=CMAP, norm=norm,
                           interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID); s.set_linewidth(0.8)
            if k == 0:
                ax.set_title(f'KE = {ke[i]:.0f} MeV', fontsize=8, color=INK, pad=2.5)
            if c == 0:
                ax.set_ylabel(['simulated', 'generated'][k], fontsize=8, color=INK, labelpad=4)
            if c == 0 and k == 1:
                ax.plot([2, 12], [2.5, 2.5], color=INK, lw=1.3, solid_capstyle='butt')
                ax.text(7, 3.8, '3 cm', ha='center', va='bottom', fontsize=7, color=INK)
        strip_rows.append((i, ke[i], moms[i], a.sum(), b.sum(), int((a > 0).sum()), int((b > 0).sum()),
                           (r0, c0)))
    cax = fig.add_axes([right_img + 0.012, y_rows[1], 0.011, 2 * h + 0.012])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('energy per pixel (MeV)', fontsize=7.5, color=INK)
    cb.outline.set_edgecolor(INK2); cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7, color=INK2, width=0.6, length=2.5)

    # bottom panels: 4 columns; (b) and (c) have a ratio panel
    npan = 4
    pl, pr, pgap = 0.075, 0.99, 0.09
    pw = (pr - pl - (npan - 1) * pgap) / npan
    pb, ptop = 0.105, y_rows[1] - 0.075
    rh, rgap = 0.085, 0.01
    mh = ptop - pb - rh - rgap
    xs = [pl + j * (pw + pgap) for j in range(npan)]
    panels, pair_axes = [], []

    def main_ax(j, with_ratio):
        if with_ratio:
            ax = fig.add_axes([xs[j], pb + rh + rgap, pw, mh])
            axr = fig.add_axes([xs[j], pb, pw, rh], sharex=ax)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.yaxis.set_major_locator(MaxNLocator(5, prune='lower'))
            panels.append(ax)
            pair_axes.extend([ax, axr])
            return ax, axr
        panels.append(fig.add_axes([xs[j], pb, pw, ptop - pb]))
        return panels[-1], None

    # (a) total deposited energy vs KE, event-matched ratio below
    ax, axr = main_ax(0, True)
    style(ax)
    er, eg = o_r[:, col['edep']], o_g[:, col['edep']]
    q = eg / er
    kb = np.digitize(ke, KE_EDGES) - 1
    kmid = 0.5 * (KE_EDGES[1:] + KE_EDGES[:-1])
    rng = np.random.default_rng(0)
    prof = []
    for j in range(len(kmid)):
        m = kb == j
        boot = [np.median(rng.choice(q[m], m.sum())) for _ in range(500)]
        prof.append((m.sum(), np.median(er[m]), np.median(eg[m]), np.median(q[m]), np.std(boot),
                     np.percentile(q[m], 16), np.percentile(q[m], 84)))
    prof = np.array(prof)
    ax.plot([45, 105], [45, 105], color=INK2, lw=0.7, ls=':', zorder=1)
    ax.plot(kmid, prof[:, 1], 'o', ms=2.6, color=C_SIM, label='simulated', zorder=3)
    ax.plot(kmid, prof[:, 2], 's', ms=2.2, color=C_GEN, label='generated', zorder=3)
    ax.set_xlim(48, 102)
    ax.set_ylim(45, 105)
    ax.set_ylabel('deposited energy (MeV)')
    ax.legend(loc='upper left', frameon=False, fontsize=7, handlelength=1.0, borderaxespad=0.2)
    style(axr)
    axr.axhline(1.0, color=INK2, lw=0.7, zorder=1)
    axr.fill_between(kmid, prof[:, 5], prof[:, 6], color=C_GEN, alpha=0.18, lw=0, zorder=2)
    axr.errorbar(kmid, prof[:, 3], yerr=prof[:, 4], fmt='o', ms=2.0, color=INK, lw=0.7, capsize=0, zorder=3)
    axr.set_xlim(48, 102)
    axr.set_ylim(0.94, 1.02)
    axr.set_yticks([0.96, 1.00])
    axr.set_ylabel('gen./sim.', fontsize=7)
    axr.set_xlabel('kinetic energy (MeV)')

    # (b) track length
    ax, axr = main_ax(1, True)
    style(ax)
    bins_l = np.arange(0.0, 9.01, 0.3)
    nr_l, Nr_l = hist(len_r, bins_l)
    ng_l, Ng_l = hist(len_g, bins_l)
    step(ax, bins_l, nr_l / Nr_l, C_SIM)
    step(ax, bins_l, ng_l / Ng_l, C_GEN)
    ax.set_ylabel('fraction of events')
    ax.set_ylim(0, None)
    r, e = ratio(nr_l, Nr_l, ng_l, Ng_l)
    ratio_panel(axr, 0.5 * (bins_l[1:] + bins_l[:-1]), r, e, (1.0, 9.0), (0.6, 1.4))
    axr.set_xlabel('projected track length (cm)')
    T.append(('b', 'projected track length (cm)', bins_l, nr_l, Nr_l, ng_l, Ng_l))
    T.append(('-', 'track width (mm), not plotted', bins_w, nr_w, Nr_w, ng_w, Ng_w))

    # (c) energy along the track vs residual range (Bragg peak)
    ax, axr = main_ax(2, True)
    style(ax)
    x = rr_mid[dmask]
    ax.errorbar(x, Rr[dmask], yerr=Er[dmask], fmt='o', ms=2.2, color=C_SIM, lw=0.7, capsize=0)
    ax.errorbar(x, Rg[dmask], yerr=Eg[dmask], fmt='s', ms=2.0, color=C_GEN, lw=0.7, capsize=0)
    ax.set_ylabel('energy per point (MeV)')
    ax.set_ylim(0, None)
    with np.errstate(divide='ignore', invalid='ignore'):
        rd = Rg / Rr
        ed = rd * np.sqrt((Er / Rr) ** 2 + (Eg / Rg) ** 2)
    ratio_panel(axr, x, rd[dmask], ed[dmask], (0, x.max() + 0.3), (0.9, 1.1))
    axr.set_xlabel('residual range (cm)')

    # (d) reco ResNet 3D angle error CDF (conditioning)
    ax, _ = main_ax(3, False)
    style(ax)
    for a, c_, ls_, lab in ((a3_r, C_SIM, '-', 'simulated'), (a3_g, C_GEN, '-', 'generated'),
                            (a3_s, C_GEN, '--', 'rescaled')):
        s_ = np.sort(a[np.isfinite(a)])
        med = np.median(s_)
        ax.plot(s_, np.arange(1, len(s_) + 1) / len(s_), color=c_, lw=1.3, ls=ls_,
                label=f'{lab}, {med:.1f}$^\\circ$')
        ax.plot([med, med], [0, 0.5], color=c_, lw=0.8, ls=':')
    ax.legend(loc='lower right', frameon=False, fontsize=6.5, handlelength=1.3, borderaxespad=0.0, handletextpad=0.5,
              labelspacing=0.35, title='median', title_fontsize=6.5)
    ax.axhline(0.5, color=INK2, lw=0.6, ls=':')
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel('ResNet 3D angle\nerror (degrees)', linespacing=1.1)
    ax.set_ylabel('cumulative fraction of events')

    for a in pair_axes:                                  # align y labels of each main / ratio pair
        a.yaxis.set_label_coords(-0.33, 0.5)
    for s_, a in zip('abcd', panels):
        a.text(-0.02, 1.02, f'({s_})', transform=a.transAxes, ha='right', va='bottom', fontsize=8, color=INK)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    # ── numbers ──
    with open(OUT_TXT, 'w') as fh:
        w_ = fh.write
        w_(f"Proton LDM fidelity, paper figure (ldm_fidelity_paper.py). Source: {CACHE}\n")
        w_(f"(ldm_fidelity.py, GPU job 2145433, 2026-12-13; {N} validation events, one 50-step DDIM sample each "
           f"at the true momentum, seed 0; both sets cut at {PIXEL_CUT} MeV)\n\n")
        w_("Strip (cached example index, KE, true p, sums and lit pixels sim / gen, crop window origin row, col):\n")
        for i, k, m, sa, sb, la, lb, rc in strip_rows:
            w_(f"  {i:3d}  KE {k:6.1f} MeV  p = ({m[0]:7.1f}, {m[1]:7.1f}, {m[2]:7.1f})  sum {sa:6.2f} / {sb:6.2f} MeV  "
               f"lit {la} / {lb}  window {rc}\n")
        w_("\nSummary (cross-check with docs/FINDINGS.md §7 and ldm_fidelity.txt):\n")

        def med(a):
            return float(np.nanmedian(a))
        w_(f"  deposited energy / KE  median sim {med(frac_r):.4f}, gen {med(frac_g):.4f}, gen/sim {med(frac_g) / med(frac_r):.4f}; "
           f"sim 16-84% {np.nanpercentile(frac_r, 16):.4f}-{np.nanpercentile(frac_r, 84):.4f}, "
           f"gen {np.nanpercentile(frac_g, 16):.4f}-{np.nanpercentile(frac_g, 84):.4f}\n")
        er, eg = o_r[:, col['edep']], o_g[:, col['edep']]
        d = (eg - er) / er
        w_(f"  total deposited energy  median sim {med(er):.3f}, gen {med(eg):.3f} MeV; event-matched (gen - sim)/sim "
           f"mean {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(N):.4f}\n")
        w_(f"  event-matched gen/sim total energy  median {np.median(q):.4f}, 16-84% {np.percentile(q, 16):.4f}-"
           f"{np.percentile(q, 84):.4f}, 2.5-97.5% {np.percentile(q, 2.5):.4f}-{np.percentile(q, 97.5):.4f}; "
           f"gen deposited > KE in {np.mean(frac_g > 1):.2%} of events\n")
        w_(f"  Dijkstra track length   median sim {med(len_r) / PIX_CM:.3f}, gen {med(len_g) / PIX_CM:.3f} px "
           f"({med(len_r):.3f} / {med(len_g):.3f} cm); defined sim {np.isfinite(len_r).mean():.1%}, gen {np.isfinite(len_g).mean():.1%}\n")
        w_(f"  PCA width               median sim {med(wid_r) / 3:.3f}, gen {med(wid_g) / 3:.3f} px "
           f"({med(wid_r):.2f} / {med(wid_g):.2f} mm)\n")
        pk_r, pk_g = np.nanargmax(np.where(dmask, Rr, np.nan)), np.nanargmax(np.where(dmask, Rg, np.nan))
        w_(f"  box energy peak         sim {Rr[pk_r]:.3f} MeV at {rr_mid[pk_r]:.2f} cm, gen {Rg[pk_g]:.3f} MeV at "
           f"{rr_mid[pk_g]:.2f} cm; gen/sim range over plotted bins {np.nanmin(rd[dmask]):.3f}-{np.nanmax(rd[dmask]):.3f}\n")
        w_(f"  panel (d) source: {ESCALE} (GPU job 2462777; same events, regenerated with seed 0); rescale factor "
           f"1/{escale:.4f}\n")
        w_(f"  reco 3D angle, generated / {escale:.4f}: median {med(a3_s):.2f} deg, 68% {np.nanpercentile(a3_s, 68):.2f}; "
           f"paired rescaled - sim mean {np.mean(a3_s - a3_r):+.3f} +- {np.std(a3_s - a3_r, ddof=1) / np.sqrt(N):.3f} deg\n")
        w_(f"  reco 3D angle (pz-folded) median sim {med(a3_r):.2f}, gen {med(a3_g):.2f} deg; 68% sim "
           f"{np.nanpercentile(a3_r, 68):.2f}, gen {np.nanpercentile(a3_g, 68):.2f} deg; paired gen - sim mean "
           f"{np.mean(a3_g - a3_r):+.3f} +- {np.std(a3_g - a3_r, ddof=1) / np.sqrt(N):.3f} deg\n")
        L, K = o_r[:, col['trk_len']], o_r[:, col['kink']]
        Lg, Kg = o_g[:, col['trk_len']], o_g[:, col['kink']]
        w_(f"  kink rates (not plotted; tracks >= {MIN_TRACK_LENGTH} px with a kink angle):\n")
        for t in KINK_T:
            out = []
            for LL, KK in ((L, K), (Lg, Kg)):
                sel = np.isfinite(LL) & (LL >= MIN_TRACK_LENGTH) & np.isfinite(KK)
                k_, n_ = int((KK[sel] >= t).sum()), int(sel.sum())
                f = k_ / n_
                out.append(f"{f:.2%} +- {np.sqrt(f * (1 - f) / n_):.2%} ({k_}/{n_})")
            w_(f"    >= {t:2d} deg: sim {out[0]}, gen {out[1]}\n")

        w_("\nHistograms (fraction of events per bin; last bin includes overflow, first includes underflow):\n")
        for tag_, name, bins, nr_, Nr_, ng_, Ng_ in T:
            r_, e_ = ratio(nr_, Nr_, ng_, Ng_)
            w_(f"  ({tag_}) {name}: N sim {Nr_}, gen {Ng_}\n")
            w_(f"      {'bin lo':>8s} {'bin hi':>8s} {'sim':>8s} {'gen':>8s} {'gen/sim':>8s} {'err':>7s}\n")
            for j in range(len(nr_)):
                if nr_[j] + ng_[j] == 0:
                    continue
                w_(f"      {bins[j]:8.4f} {bins[j + 1]:8.4f} {nr_[j] / Nr_:8.5f} {ng_[j] / Ng_:8.5f} {r_[j]:8.3f} {e_[j]:7.3f}\n")
        w_("  (a) deposited energy by KE bin (event-matched ratio q = gen/sim; SE by bootstrap, 500 resamples):\n")
        w_(f"      {'KE lo':>6s} {'KE hi':>6s} {'n':>5s} {'sim med':>8s} {'gen med':>8s} {'q med':>7s} {'SE':>6s} {'q 16%':>7s} {'q 84%':>7s}\n")
        for j in range(len(prof)):
            w_(f"      {KE_EDGES[j]:6.1f} {KE_EDGES[j + 1]:6.1f} {int(prof[j, 0]):5d} {prof[j, 1]:8.3f} {prof[j, 2]:8.3f} "
               f"{prof[j, 3]:7.4f} {prof[j, 4]:6.4f} {prof[j, 5]:7.4f} {prof[j, 6]:7.4f}\n")
        w_(f"  (c) box energy vs residual range (bins with >= {DEDX_MIN_POINTS} line points in both):\n")
        w_(f"      {'rr lo cm':>8s} {'rr hi cm':>8s} {'sim MeV':>8s} {'+-':>6s} {'gen MeV':>8s} {'+-':>6s} {'gen/sim':>8s} {'n sim':>6s} {'n gen':>6s}\n")
        for j in np.where(dmask)[0]:
            w_(f"      {rr_edges[j]:8.2f} {rr_edges[j + 1]:8.2f} {Rr[j]:8.3f} {Er[j]:6.3f} {Rg[j]:8.3f} {Eg[j]:6.3f} "
               f"{rd[j]:8.3f} {int(Cr[j]):6d} {int(Cg[j]):6d}\n")
        w_("  (d) reco 3D angle error, cumulative fraction at selected angles (deg):\n")
        for t in (0.5, 1, 2, 3, 5, 10, 20, 45):
            w_(f"      <= {t:5.1f}: sim {np.mean(a3_r <= t):.3f}, gen {np.mean(a3_g <= t):.3f}, "
               f"gen rescaled {np.mean(a3_s <= t):.3f}\n")
    print(open(OUT_TXT).read().split('Histograms')[0])


if __name__ == '__main__':
    main()
