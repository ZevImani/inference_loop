#!/usr/bin/env python3
"""
rerun_worst.py

Uniformly samples events with final EMD > threshold, then reruns each one
with fresh random initialisations until the threshold is beaten or restarts
are exhausted.  All output is tee'd to a timestamped log file.

Usage:
    cd /n/home11/zimani/inference_loop
    python angle_test/rerun_worst.py                           # defaults
    python angle_test/rerun_worst.py --n-sample 30            # 30 random events
    python angle_test/rerun_worst.py --emd-threshold 0.15     # different cut
    python angle_test/rerun_worst.py --n-restarts 5           # up to 5 tries
    python angle_test/rerun_worst.py --dry-run                # preview only
    python angle_test/rerun_worst.py --plot-only              # plot partial results
"""

import argparse
import os
import sys
import time
import warnings
import datetime
import traceback

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Path setup ─────────────────────────────────────────────────────────────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, INFERENCE_DIR)
sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append('/n/home11/zimani/latent-diffusion')

from run_inference import load_ldm, random_momentum_init
from helper_inference import DifferentiableLDMGenerator

sys.path.insert(0, SCRIPT_DIR)
from angle_sweep import run_angle, save_angle_results

# ── Paths ──────────────────────────────────────────────────────────────────────
PAIRS_PATH   = "/n/home11/zimani/inference_loop/angle_test/angle_pairs_val.npy"
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "results")
ANGLES_DIR   = os.path.join(OUTPUT_DIR, "angles")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "angle_sweep_summary.npy")
LOG_DIR      = os.path.join(OUTPUT_DIR, "logs")

DDIM_STANDARD = 50
DDIM_GRADIENT = 10

# Thresholds for "significantly different" initial guess
INIT_ANGLE_WARN_DEG  = 60.0   # flag if initial momentum direction is > 60° from truth
INIT_MAG_RATIO_WARN  = 3.0    # flag if |p_init| / |p_truth| > 3x or < 1/3


# ── Logger: tee to stdout + file ──────────────────────────────────────────────

class Logger:
    def __init__(self, log_path):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file = open(log_path, 'w', buffering=1)
        self.log_path = log_path

    def write(self, msg):
        print(msg)
        self._file.write(msg + '\n')

    def close(self):
        self._file.close()


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_summary():
    if not os.path.exists(SUMMARY_PATH):
        raise FileNotFoundError(
            f"Summary not found: {SUMMARY_PATH}\nRun angle_sweep.py first."
        )
    d = np.load(SUMMARY_PATH, allow_pickle=True).item()
    return np.array(d['angles'], dtype=float), np.array(d['final_emds'], dtype=float)


def sample_bad_events(angles, emds, emd_threshold, n_sample, seed=None):
    """Uniformly sample up to n_sample indices from events with EMD > emd_threshold."""
    bad_idx = np.where(emds > emd_threshold)[0]
    if len(bad_idx) == 0:
        return bad_idx
    rng = np.random.default_rng(seed)
    if n_sample is not None and n_sample < len(bad_idx):
        bad_idx = rng.choice(bad_idx, size=n_sample, replace=False)
    return bad_idx


def build_angle_lookup(pairs_path):
    pairs = np.load(pairs_path, allow_pickle=True)
    return {f"{float(p['separation']):.2f}deg": p for p in pairs}


def update_summary(angles_dir, summary_path):
    angles, final_emds, baseline_emds = [], [], []
    for entry in sorted(os.listdir(angles_dir)):
        meta_path = os.path.join(angles_dir, entry, "meta.npy")
        if not os.path.exists(meta_path):
            continue
        meta = np.load(meta_path, allow_pickle=True).item()
        angles.append(float(meta['angle']))
        final_emds.append(float(meta['final_emd']))
        baseline_emds.append(float(meta['baseline_emd']))
    order = np.argsort(angles)
    np.save(summary_path, np.array({
        'angles':        np.array([angles[i] for i in order]),
        'final_emds':    np.array([final_emds[i] for i in order]),
        'baseline_emds': np.array([baseline_emds[i] for i in order]),
    }, dtype=object))


def _vec_angle_deg(a, b):
    """Angle in degrees between two 3-vectors."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float('nan')
    cos = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def check_initial_guess(mom_path_0, truth_moms, log):
    """
    Compare initial momenta (mom_path[0]) to ground truth.
    mom_path_0 : tuple of (px,py,pz) per track  — shape matches truth_moms.
    truth_moms : list of (px,py,pz) per track.
    Logs a WARNING line if any track is significantly off.
    """
    # Normalise to list-of-tuples regardless of n_tracks
    if not isinstance(mom_path_0[0], (tuple, list, np.ndarray)):
        inits = [mom_path_0]
    else:
        inits = list(mom_path_0)

    flags = []
    for t, (init, truth) in enumerate(zip(inits, truth_moms)):
        ang   = _vec_angle_deg(init, truth)
        mag_i = np.linalg.norm(init)
        mag_t = np.linalg.norm(truth)
        ratio = mag_i / mag_t if mag_t > 0 else float('nan')

        issues = []
        if not np.isnan(ang) and ang > INIT_ANGLE_WARN_DEG:
            issues.append(f"direction {ang:.0f}° off")
        if not np.isnan(ratio) and (ratio > INIT_MAG_RATIO_WARN or ratio < 1.0 / INIT_MAG_RATIO_WARN):
            issues.append(f"|p| ratio {ratio:.2f}x")

        if issues:
            flags.append(f"    [INIT WARNING] track {t+1}: {', '.join(issues)}  "
                         f"init=({init[0]:.0f},{init[1]:.0f},{init[2]:.0f})  "
                         f"truth=({truth[0]:.0f},{truth[1]:.0f},{truth[2]:.0f})")

    for f in flags:
        log.write(f)
    return len(flags) > 0


def plot_comparison(orig_emds, new_emds, angles_subset, restart_to_beat, threshold, out_path):
    """Three-panel plot: EMD vs angle, original vs new scatter, restart histogram."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    improved  = [i for i in range(len(orig_emds)) if new_emds[i] < orig_emds[i]]
    same      = [i for i in range(len(orig_emds)) if new_emds[i] >= orig_emds[i]]
    beat_thr  = [i for i in range(len(orig_emds)) if new_emds[i] <= threshold]

    # Panel 1: EMD vs angle
    ax = axes[0]
    ax.scatter([angles_subset[i] for i in same],
               [orig_emds[i] for i in same],
               color='steelblue', s=50, label='No improvement', zorder=3)
    ax.scatter([angles_subset[i] for i in improved],
               [orig_emds[i] for i in improved],
               color='salmon', s=50, label='Improved (orig)', zorder=3)
    ax.scatter([angles_subset[i] for i in improved],
               [new_emds[i] for i in improved],
               color='green', s=50, marker='^', label='Improved (new)', zorder=4)
    for i in improved:
        ax.plot([angles_subset[i], angles_subset[i]], [orig_emds[i], new_emds[i]],
                color='green', alpha=0.4, linewidth=1)
    ax.axhline(threshold, color='red', linestyle='--', linewidth=1.2,
               label=f'Threshold ({threshold})')
    ax.set_xlabel('Opening Angle (deg)')
    ax.set_ylabel('Final EMD')
    ax.set_title('Original vs Best-of-N EMD')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: original vs new scatter
    ax2 = axes[1]
    lim = max(max(orig_emds, default=1), max(new_emds, default=1)) * 1.05
    ax2.plot([0, lim], [0, lim], 'k--', linewidth=1, alpha=0.4, label='No change')
    ax2.scatter([orig_emds[i] for i in same],
                [new_emds[i] for i in same],
                color='steelblue', s=50, label='No improvement', zorder=3)
    ax2.scatter([orig_emds[i] for i in beat_thr],
                [new_emds[i] for i in beat_thr],
                color='gold', s=70, marker='*', label=f'Beat threshold', zorder=5)
    ax2.scatter([orig_emds[i] for i in improved if i not in beat_thr],
                [new_emds[i] for i in improved if i not in beat_thr],
                color='green', s=60, marker='^', label='Improved (not beat)', zorder=4)
    ax2.axhline(threshold, color='red', linestyle='--', linewidth=1, alpha=0.6)
    ax2.set_xlabel('Original EMD')
    ax2.set_ylabel('New Best EMD')
    ax2.set_title('Before vs After')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Panel 3: histogram of which restart first beat the threshold
    ax3 = axes[2]
    counts = [r for r in restart_to_beat if r is not None]
    if counts:
        max_r = max(counts)
        bins  = np.arange(0.5, max_r + 1.5)
        ax3.hist(counts, bins=bins, color='mediumseagreen', edgecolor='black')
        ax3.set_xlabel('Restart # that first beat threshold')
        ax3.set_ylabel('Count')
        ax3.set_title(f'Restarts needed to beat EMD < {threshold}')
        ax3.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    else:
        ax3.text(0.5, 0.5, 'No events beat\nthe threshold',
                 ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title(f'Restarts needed to beat EMD < {threshold}')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Uniformly sample bad events and rerun with random restarts."
    )
    parser.add_argument('--emd-threshold', type=float, default=0.1,
                        help='EMD cut defining "bad" events (default: 0.1)')
    parser.add_argument('--n-sample', type=int, default=20,
                        help='How many bad events to sample uniformly (default: 20; '
                             'None = all bad events)')
    parser.add_argument('--n-restarts', type=int, default=3,
                        help='Max fresh random restarts per event (default: 3)')
    parser.add_argument('--seed', type=int, default=None,
                        help='RNG seed for reproducible sampling (default: random)')
    parser.add_argument('--pairs-path', type=str, default=PAIRS_PATH)
    parser.add_argument('--dry-run', action='store_true',
                        help='Print selected events without running inference')
    parser.add_argument('--plot-only', action='store_true',
                        help='Plot partial results from current meta.npy files')
    args = parser.parse_args()

    # ── Logging setup ─────────────────────────────────────────────────────────
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(LOG_DIR, f"rerun_{timestamp}.log")
    log = Logger(log_path)

    log.write(f"rerun_worst.py  {timestamp}")
    log.write(f"  emd_threshold={args.emd_threshold}  n_sample={args.n_sample}  "
              f"n_restarts={args.n_restarts}  seed={args.seed}")
    log.write("")

    # ── Load summary ──────────────────────────────────────────────────────────
    angles, emds = load_summary()
    n_bad = int((emds > args.emd_threshold).sum())
    log.write(f"Summary: {len(angles)} events | "
              f"mean EMD={emds.mean():.4f} | median={np.median(emds):.4f} | "
              f"EMD>{args.emd_threshold}: {n_bad}")

    # ── Sample bad events ─────────────────────────────────────────────────────
    bad_idx = sample_bad_events(angles, emds, args.emd_threshold, args.n_sample, args.seed)
    log.write(f"\nSampled {len(bad_idx)} events uniformly from {n_bad} with "
              f"EMD > {args.emd_threshold}:")
    for i in bad_idx:
        log.write(f"  angle={angles[i]:.2f}°  orig_emd={emds[i]:.4f}")

    if args.dry_run or len(bad_idx) == 0:
        log.close()
        return

    # ── Plot-only branch ──────────────────────────────────────────────────────
    if args.plot_only:
        orig_emds_s, new_emds_s, angles_s = [], [], []
        n_done = 0
        for i in bad_idx:
            angle     = angles[i]
            orig_emd  = emds[i]
            meta_path = os.path.join(ANGLES_DIR, f"angle_{angle:.2f}deg", "meta.npy")
            if not os.path.exists(meta_path):
                continue
            meta    = np.load(meta_path, allow_pickle=True).item()
            new_emd = float(meta['final_emd'])
            orig_emds_s.append(orig_emd)
            new_emds_s.append(new_emd)
            angles_s.append(angle)
            tag = f"improved ({orig_emd:.4f} → {new_emd:.4f})" if new_emd < orig_emd else f"unchanged ({orig_emd:.4f})"
            log.write(f"  angle={angle:.2f}°  {tag}")
            n_done += 1

        log.write(f"\n{n_done} completed, {len(bad_idx) - n_done} still pending")
        if orig_emds_s:
            n_improved = sum(n < o for o, n in zip(orig_emds_s, new_emds_s))
            log.write(f"Improved: {n_improved}/{n_done}")
            out_path = os.path.join(OUTPUT_DIR, "plot_rerun_comparison.png")
            plot_comparison(orig_emds_s, new_emds_s, angles_s,
                            restart_to_beat=[None] * len(orig_emds_s),
                            threshold=args.emd_threshold, out_path=out_path)
            log.write(f"Plot saved → {out_path}")
        log.close()
        return

    # ── Load pairs + LDM ──────────────────────────────────────────────────────
    angle_lookup = build_angle_lookup(args.pairs_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.write(f"\nDevice: {device}")
    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=DDIM_STANDARD,
        ddim_steps_gradient=DDIM_GRADIENT,
    )

    # ── Rerun loop ────────────────────────────────────────────────────────────
    orig_emds_s     = []
    new_emds_s      = []
    angles_s        = []
    restart_to_beat = []   # which restart (1-indexed) first beat threshold, or None

    pbar = tqdm(bad_idx, desc="rerun events", unit="event", dynamic_ncols=True)
    for idx in pbar:
        angle     = angles[idx]
        orig_emd  = emds[idx]
        angle_key = f"{angle:.2f}deg"
        run_name  = f"angle_{angle_key}"
        data_dir  = os.path.join(ANGLES_DIR, run_name)

        pair = angle_lookup.get(angle_key)
        if pair is None:
            log.write(f"[skip] angle={angle:.2f}° — pair not found")
            continue

        truth_moms = [pair['event1']['momentum'], pair['event2']['momentum']]

        log.write(f"\n{'─'*60}")
        log.write(f"angle={angle:.2f}°  orig_emd={orig_emd:.4f}  "
                  f"(up to {args.n_restarts} restarts)")

        pbar.set_postfix(angle=f"{angle:.2f}°", orig=f"{orig_emd:.4f}", best="—")

        best_emd      = orig_emd
        best_results  = None
        first_beat    = None   # restart index (1-based) that first beat threshold

        for restart in range(1, args.n_restarts + 1):
            try:
                t0 = time.time()
                final_emd, img_path, dist_path, mom_path, lr_path = run_angle(
                    pair, generator, device, run_name
                )
                elapsed = time.time() - t0

                # Check initial guess vs truth
                init_flagged = check_initial_guess(mom_path[0], truth_moms, log)

                restart_line = (
                    f"  restart {restart}/{args.n_restarts}  "
                    f"emd={final_emd:.4f}  ({elapsed:.1f}s)"
                )
                if init_flagged:
                    restart_line += "  [large init offset]"
                log.write(restart_line)
                tqdm.write(restart_line)

                if final_emd < best_emd:
                    best_emd     = final_emd
                    best_results = (img_path, dist_path, mom_path, lr_path)
                    pbar.set_postfix(angle=f"{angle:.2f}°", orig=f"{orig_emd:.4f}",
                                     best=f"{best_emd:.4f}")

                if first_beat is None and final_emd <= args.emd_threshold:
                    first_beat = restart
                    log.write(f"  ✓ beat threshold ({args.emd_threshold}) on restart {restart}")

            except Exception as e:
                log.write(f"  [ERROR] restart {restart}: {e}")
                traceback.print_exc()

        # Overwrite only if improved
        if best_results is not None:
            img_path, dist_path, mom_path, lr_path = best_results
            save_angle_results(data_dir, pair, img_path, dist_path, mom_path, lr_path, best_emd)
            log.write(f"[updated] {orig_emd:.4f} → {best_emd:.4f}  (Δ={orig_emd - best_emd:.4f})")
        else:
            log.write(f"[no improvement] kept {orig_emd:.4f}")

        orig_emds_s.append(orig_emd)
        new_emds_s.append(best_emd)
        angles_s.append(angle)
        restart_to_beat.append(first_beat)

    # ── Update summary ────────────────────────────────────────────────────────
    update_summary(ANGLES_DIR, SUMMARY_PATH)
    log.write(f"\nSummary updated → {SUMMARY_PATH}")

    # ── Report ────────────────────────────────────────────────────────────────
    n_events   = len(orig_emds_s)
    n_improved = sum(n < o for o, n in zip(orig_emds_s, new_emds_s))
    n_beat     = sum(n <= args.emd_threshold for n in new_emds_s)
    gains      = [o - n for o, n in zip(orig_emds_s, new_emds_s) if n < o]

    log.write(f"\n{'='*60}")
    log.write(f"Summary over {n_events} rerun events:")
    log.write(f"  Any improvement:          {n_improved}/{n_events}")
    log.write(f"  Beat threshold ({args.emd_threshold}):       {n_beat}/{n_events}")
    if gains:
        log.write(f"  Mean EMD gain:            {np.mean(gains):.4f}")
        log.write(f"  Largest EMD gain:         {max(gains):.4f}")
    beat_restarts = [r for r in restart_to_beat if r is not None]
    if beat_restarts:
        log.write(f"  Mean restarts to beat thr:{np.mean(beat_restarts):.1f}")
        for r in sorted(set(beat_restarts)):
            log.write(f"    restart {r}: {beat_restarts.count(r)} events")
    log.write(f"  Still > {args.emd_threshold}:               "
              f"{sum(n > args.emd_threshold for n in new_emds_s)}/{n_events}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    if orig_emds_s:
        out_path = os.path.join(OUTPUT_DIR, "plot_rerun_comparison.png")
        plot_comparison(orig_emds_s, new_emds_s, angles_s,
                        restart_to_beat=restart_to_beat,
                        threshold=args.emd_threshold,
                        out_path=out_path)
        log.write(f"Plot saved → {out_path}")

    log.write(f"\nLog saved → {log.log_path}")
    log.close()


if __name__ == '__main__':
    main()
