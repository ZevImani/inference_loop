"""
ldm_training_paper.py: appendix figure `fig:ldm_training` (training and validation loss of the three LDMs).

Asked by Zev (paper read-through notes, 2026-12-18): "Including training loss curves for LDM?"

Loss = L_simple, the mean squared error of the predicted noise (Eq. ldm_loss), as logged by latent-diffusion:
  train/loss_simple_epoch  mean over each training epoch (thin line)
  val/loss_simple          on the validation set with the raw (non-EMA) weights, which every result in the
                           paper uses (thick line)
x axis: completed epochs = (global step + 1) / steps per epoch (proton 2000, electron and photon 500).

Inputs (exported offline from each run's local W&B record by export_wandb_history.py, login node):
  proton_ldm_run1_history.csv  run mdpf6j02 (2025-11-24). The paper's checkpoint is epoch=000075.ckpt,
                               global step 152,000 = 76 completed epochs (FINDINGS "Proton LDM"); the run
                               logged two more epochs before it stopped. The checkpoint is marked.
  electron_ldm_history.csv     run n4ddqbfl (2026-11-02), 150 epochs; the paper uses the final checkpoint.
  photon_ldm_history.csv       run hhtbcj2k (2026-11-30), 150 epochs; the paper uses the final checkpoint.

Run (login node, < 5 s):  python paper_plots/ldm_training/ldm_training_paper.py
Outputs:
  paper/images/plot_ldm_training_paper.pdf
  paper_plots/ldm_training/plot_ldm_training_paper.png
  paper_plots/ldm_training/plot_ldm_training_paper.txt   (loss at selected epochs, checkpoint values)
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT_PDF = os.path.join(ROOT, 'paper', 'images', 'plot_ldm_training_paper.pdf')
OUT_PNG = os.path.join(HERE, 'plot_ldm_training_paper.png')
OUT_TXT = os.path.join(HERE, 'plot_ldm_training_paper.txt')

# (label, csv, steps per epoch, epoch of the checkpoint the paper uses, W&B run id, color)
RUNS = [('proton', 'proton_ldm_run1_history.csv', 2000, 76, 'mdpf6j02', '#257de0'),
        ('electron', 'electron_ldm_history.csv', 500, 150, 'n4ddqbfl', '#f47230'),
        ('photon', 'photon_ldm_history.csv', 500, 150, 'hhtbcj2k', '#2a9d5c')]

INK, INK2, GRID = '#1a1a19', '#5f5f5a', '#dddcd4'
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
})


def series(rows, key, steps_per_epoch):
    """(epochs, values) for every row that logged `key`, x = completed epochs at that step."""
    x, y = [], []
    for r in rows:
        if not r.get(key):
            continue
        step = r.get('trainer/global_step') or r.get('global_step')
        x.append((float(step) + 1) / steps_per_epoch)
        y.append(float(r[key]))
    o = np.argsort(x)
    return np.asarray(x)[o], np.asarray(y)[o]


def main():
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.97)
    T = ["LDM training curves (ldm_training_paper.py). L_simple = noise-prediction MSE; "
         "val = raw weights, train = epoch mean.\n"]
    for name, fn, spe, ck, run, col in RUNS:
        rows = list(csv.DictReader(open(os.path.join(HERE, fn))))
        xt, yt = series(rows, 'train/loss_simple_epoch', spe)
        xv, yv = series(rows, 'val/loss_simple', spe)
        ax.plot(xt, yt, color=col, lw=0.7, alpha=0.6)
        ax.plot(xv, yv, color=col, lw=1.4, label=name)
        iv = int(np.argmin(np.abs(xv - ck)))
        ax.plot([xv[iv]], [yv[iv]], marker='o', ms=3.5, color=col, mec=INK, mew=0.5, zorder=5)
        T.append(f"\n{name} (W&B run {run}, {fn}; {spe} steps/epoch; paper checkpoint at {ck} epochs)\n")
        T.append(f"  logged: {len(xt)} train epochs, {len(xv)} val points, last val at epoch {xv[-1]:.2f}\n")
        T.append(f"  val/loss_simple at the checkpoint (epoch {xv[iv]:.2f}): {yv[iv]:.6f}\n")
        for e in (1, 10, 25, 50, 76, 100, 150):
            if xv[0] <= e <= xv[-1]:
                j = int(np.argmin(np.abs(xv - e)))
                k = int(np.argmin(np.abs(xt - e)))
                T.append(f"  epoch {e:4d}: val {yv[j]:.6f}  train {yt[k]:.6f}\n")
    ax.set_yscale('log')
    ax.set_xlim(0, 152)
    ax.set_xlabel('epoch')
    ax.set_ylabel(r'loss $L_{\mathrm{simple}}$')
    ax.grid(True, which='major', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, lw=1.4), plt.Line2D([], [], color=INK2, lw=0.7, alpha=0.6),
          plt.Line2D([], [], color=INK2, lw=0, marker='o', ms=3.5, mec=INK, mew=0.5)]
    l += ['validation', 'training', 'checkpoint used']
    ax.legend(h, l, fontsize=6.5, frameon=False, ncol=2, loc='upper right', handlelength=1.6)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    with open(OUT_TXT, 'w') as fh:
        fh.writelines(T)
    print(''.join(T))


if __name__ == '__main__':
    main()
