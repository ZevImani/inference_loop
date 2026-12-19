"""
ldm_samples_appendix_paper.py: appendix figure `fig:ldm_gallery` (simulated vs generated events, all three LDMs).

Asked by Zev (paper read-through notes, 2026-12-18): "Sample events comparing generated LDM particle to
edep-sim (geant4) generated".

For protons, electrons and photons: eight validation events spread in momentum (simulated, top row of each
block) and the LDM sample at the same momentum (generated, bottom row). Every panel is the full 64 x 64 image
with the vertex at the center, on one log color scale. Both images of a pair are cut at the particle's
pixel threshold (protons 0.05 MeV, the generator's cut; electrons and photons 0.005 MeV, the dataset's).

Inputs (no GPU; replots caches written on GPU nodes):
    protons:   paper_plots/ldm_fidelity/ldm_fidelity.npz  (ldm_fidelity.py, GPU job 2145433, 2026-12-13;
               64 cached example pairs, 50 DDIM timesteps, seed 0). The six events of fig:ldm_samples are
               left out, and eight of the other 58 are taken at evenly spaced KE ranks.
    electrons, photons: studies/study_plots/ldm_check/{electron,photon}_paper4096/ldm_images.npz
               (ldm_check.py --save_images, 2026-12-17; one full-DDIM sample for each of the first 4096 val
               events, epoch-150 checkpoints). The simulated image is read from the val batch files named in
               the cache. Eight events at evenly spaced |p| ranks among those that deposit at least 10% of
               |p| in the crop (as fig:em), so no panel is empty.

Run (login node is fine, a few seconds; reads 8 events per particle from the val batches):
    python paper_plots/ldm_fidelity/ldm_samples_appendix_paper.py
Outputs:
    paper/images/plot_ldm_samples_appendix_paper.pdf
    paper_plots/ldm_fidelity/plot_ldm_samples_appendix_paper.png
    paper_plots/ldm_fidelity/plot_ldm_samples_appendix_paper.txt   (events shown, sums, lit pixels)
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PROTON_CACHE = os.path.join(HERE, 'ldm_fidelity.npz')
EM_CACHE = os.path.join(ROOT, 'studies', 'study_plots', 'ldm_check', '{}_paper4096', 'ldm_images.npz')
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_ldm_samples_appendix_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_ldm_samples_appendix_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_ldm_samples_appendix_paper.txt')

N_COL = 8
STRIP = [40, 39, 29, 9, 22, 56]   # the events already shown in fig:ldm_samples (ldm_fidelity_paper.py)
CUT = {'proton': 0.05, 'electron': 0.005, 'photon': 0.005}   # MeV, protoninfer/particles.py pixel_threshold
MASS = {'proton': 938.272, 'electron': 0.51099895, 'photon': 0.0}
MIN_DEP_FRAC = 0.1                # e / gamma: deposited energy >= 10% of |p| (as fig:em)
BATCH = 128                       # events per val batch file

INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
CMAP = plt.get_cmap('viridis').copy()
CMAP.set_bad('white')
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def kinetic(p, m):
    return np.sqrt(np.sum(p ** 2, axis=-1) + m ** 2) - m


def even_ranks(values, n):
    """Indices of n entries at evenly spaced ranks of `values` (from 1/2n to 1 - 1/2n)."""
    order = np.argsort(values)
    pos = ((np.arange(n) + 0.5) / n * len(values)).astype(int)
    return order[pos]


def load_val_events(data_dir, idx):
    imgs, moms = [], []
    for i in idx:
        b, e = divmod(int(i), BATCH)
        imgs.append(np.load(os.path.join(data_dir, f'batch_{b}.npy'), mmap_mode='r')[e].astype(np.float32))
        moms.append(np.load(os.path.join(data_dir, f'batch_mom_{b}.npy'))[e].astype(np.float64))
    return np.stack(imgs), np.stack(moms)


def proton_block():
    z = np.load(PROTON_CACHE)
    n = len(z['imgs_real'])
    moms = z['moms'][:n]          # the cached examples are the first n events (as ldm_fidelity_paper.py STRIP)
    pool = np.array([i for i in range(n) if i not in STRIP])
    pick = pool[even_ranks(kinetic(moms[pool], MASS['proton']), N_COL)]
    pick = pick[np.argsort(kinetic(moms[pick], MASS['proton']))]
    return pick, z['imgs_real'][pick], z['imgs_gen'][pick], moms[pick], 'cached example index'


def em_block(particle):
    z = np.load(EM_CACHE.format(particle))
    gen, moms = z['gen_imgs'], z['moms']
    off, data_dir = int(z['event_offset']), str(z['data_dir'])
    pmag = np.linalg.norm(moms, axis=1)
    frac = gen.sum((1, 2)) / pmag          # pool from the generated deposit; checked on the simulated one below
    pool = np.where(frac >= MIN_DEP_FRAC)[0]
    pick = pool[even_ranks(pmag[pool], N_COL)]
    pick = pick[np.argsort(pmag[pick])]
    real, real_moms = load_val_events(data_dir, off + pick)
    assert np.allclose(real_moms, moms[pick], atol=1e-3), f'{particle}: val momenta differ from the cache'
    return pick, real, gen[pick], moms[pick], f'val event index (offset {off})'


def main():
    blocks = [('proton', 'protons') + proton_block(),
              ('electron', 'electrons') + em_block('electron'),
              ('photon', 'photons') + em_block('photon')]

    # layout in inches, then converted to figure fractions
    W = 7.0
    L_IN, R_IN, GAP_IN = 0.62, 0.70, 0.04            # left margin (two labels), right margin (colorbar)
    TITLE_IN, ROWGAP_IN, BGAP_IN, TOP_IN, BOT_IN = 0.17, 0.03, 0.12, 0.02, 0.05
    p_in = (W - L_IN - R_IN - (N_COL - 1) * GAP_IN) / N_COL      # square panel side
    H = TOP_IN + 3 * (TITLE_IN + 2 * p_in + ROWGAP_IN) + 2 * BGAP_IN + BOT_IN
    left, right, gap = L_IN / W, 1 - R_IN / W, GAP_IN / W
    w, h = p_in / W, p_in / H
    title_h, rgap, bgap = TITLE_IN / H, ROWGAP_IN / H, BGAP_IN / H
    fig = plt.figure(figsize=(W, H))
    norm = LogNorm(vmin=0.005, vmax=12.0)
    im = None
    T = ["LDM samples vs simulated events, appendix figure (ldm_samples_appendix_paper.py)\n",
         f"Sources: {os.path.relpath(PROTON_CACHE, ROOT)} (GPU job 2145433, 2026-12-13); "
         f"{os.path.relpath(EM_CACHE, ROOT)} (ldm_check.py --save_images, 2026-12-17)\n",
         "Pixel cuts (MeV): " + ', '.join(f'{k} {v}' for k, v in CUT.items()) + "\n"]
    y = 1 - TOP_IN / H
    for particle, name, idx, real, gen, moms, idx_kind in blocks:
        cut = CUT[particle]
        real = np.where(real >= cut, real, 0.0)
        gen = np.where(gen >= cut, gen, 0.0)
        y -= title_h
        fig.text(0.012, y - h - rgap / 2, name, ha='left', va='center', rotation=90, fontsize=9,
                 color=INK, weight='bold')
        T.append(f"\n{name} ({idx_kind}; |p| and KE in MeV/c and MeV):\n")
        for c in range(N_COL):
            pm = np.linalg.norm(moms[c])
            ke = kinetic(moms[c], MASS[particle])
            x0 = left + c * (w + gap)
            for k, img in enumerate((real[c], gen[c])):
                ax = fig.add_axes([x0, y - (k + 1) * h - k * rgap, w, h])
                im = ax.imshow(np.where(img > 0, img, np.nan).T, origin='lower', cmap=CMAP, norm=norm,
                               interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_color(GRID); s.set_linewidth(0.7)
                if k == 0:
                    lab = f'KE = {ke:.0f} MeV' if particle == 'proton' else f'$|\\mathbf{{p}}|$ = {pm:.0f} MeV/$c$'
                    ax.set_title(lab, fontsize=6.5, color=INK, pad=2)
                if c == 0:
                    ax.set_ylabel(['simulated', 'generated'][k], fontsize=7.5, color=INK, labelpad=3)
                if c == 0 and k == 1 and particle == 'proton':
                    ax.plot([50, 60], [4, 4], color=INK, lw=1.2, solid_capstyle='butt')
                    ax.text(55, 6, '3 cm', ha='center', va='bottom', fontsize=6.5, color=INK)
            T.append(f"  {int(idx[c]):5d}  p = ({moms[c][0]:7.1f}, {moms[c][1]:7.1f}, {moms[c][2]:7.1f})  "
                     f"|p| {pm:6.1f}  KE {ke:6.1f}  sum sim / gen {real[c].sum():6.2f} / {gen[c].sum():6.2f} MeV  "
                     f"lit {int((real[c] > 0).sum())} / {int((gen[c] > 0).sum())}\n")
        y -= 2 * h + rgap + bgap
    top_img, bot_img = 1 - TOP_IN / H - title_h, y + bgap
    cax = fig.add_axes([right + 0.02, bot_img, 0.012, top_img - bot_img])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('energy per pixel (MeV)', fontsize=7.5, color=INK)
    cb.outline.set_edgecolor(INK2); cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7, color=INK2, width=0.6, length=2.5)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    with open(OUT_TXT, 'w') as fh:
        fh.writelines(T)
    print(''.join(T))
    print(f'wrote {OUT_PDF}\n      {OUT_PNG}\n      {OUT_TXT}')


if __name__ == '__main__':
    main()
