#!/bin/bash
#SBATCH -J proton_pairs
#SBATCH -c 2
#SBATCH -t 0-08:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=6G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_pairs_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Two-proton study on the final config (ROADMAP P6). Questions: how well does the 2-track fit recover
# both protons as their opening angle shrinks below 10°, and does renoising help or hurt when its clean
# latent is encoded from the summed image and shared by both tracks (protoninfer/optimize.py)?
#
# Events: datasets/multi_proton/p2_val.npz (build_multi_proton.py, 2026-12-13): 256 pairs of held-out val
# protons (batches 140-199, each proton used once, each reaching >= 10 px from the vertex), stratified on
# the true 3D opening angle: 16 per 1° bin over 0-10°, 12 per 10° bin over 10-90°. Shared vertex,
# summed images; target_threshold 0.05 (proton default) cuts the sum.
#
# Arms (paired: same events, same seed), root pp256/, tags pp-suw1_l3-<renoise>-seed<N>, seeds 0 and 1:
#   s10_e04  final config: suw1 λ3, renoise step 1.0 -> 0.4 (shared latent)
#   none     same, no renoise (renoise.frac=0)
# The final config is passed explicitly, so a later default change can't move it. min_distance=0 (sweep
# convention; replay early stopping offline). 2 arms x 2 seeds = 4 runs. A per-track-latent variant is
# only worth writing if `none` beats `s10_e04` (ROADMAP P6).
#
# Time (ESTIMATED, no 2-track proton timing exists on the current code; check with a K=2 timing on an
# interactive node before submitting): a 2-track fit runs two DDIM chains per step, like a dual fit
# (FINDINGS §6: p+p 15.3 GiB vs dual ~17 GB). Dual proton fits at the final renoise packed 4 per A100
# took 112-115 s/event (job 892386), i.e. one A100 does ~126 dual-events/h when saturated (it is
# saturated at 2 dual fits). No renoise costs ~1.5x (photons, job 767283: 65.8 vs 43 s/event).
# Work: 512 renoised + 512 x 1.5 unrenoised = 1280 renoised-equivalents = ~10.2 GPU-h. Packed 2 per GPU
# on 2 GPUs: the worse split (both `none` runs on one GPU) is 768 / 126 = 6.1 h -> -t 0-08:00 (~1.3x,
# since the timing is estimated). If it times out, resubmit the same command: finished runs are skipped.
# --mem: 4 packed single fits peaked 8.6 GiB (job 60387188), ~2.2 GiB per run steady and 3.1 at load
# (staggered) -> 2 runs ~5.3 GiB -> 6G. -c 2: one core per run (3.9 of 4 cores used at 4 runs).
# Disk: PACK_EVENTS=0: the model-order study (submit_proton_model_order.sh) rescores pp-suw1_l3-s10_e04-seed0
# as its 2-on-2 fit, and hypothesis_rescore.py reads events/. ~65 MB of home quota per 256-event run,
# ~260 MB for the 4 (home had 39 GB free on 2026-12-13). Pack the other 3 by hand once both studies are done.
#
# Submit (2 GPUs):  sbatch studies/submit_scripts/submit_proton_pairs.sh
# Report (login node, seconds):
#   python studies/study_scripts/proton_pairs_report.py studies/results/pp256
#   -> studies/study_plots/proton_pairs/{proton_pairs.txt, plot_proton_pairs_report.png}
# The plot job below runs it automatically once both array tasks end.
#
# Shared queue, resubmission, time guard, event packing: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_pairs
N_EVENTS=256
SEED=0            # default; each run sets its own seed=N in its overrides (later key=value wins)
ROOT=pp256
PACK_EVENTS=0     # the model-order rescore reads events/ (see Disk above)
STUDY=multi_proton
DATA=datasets/multi_proton/p2_val.npz

FINAL="inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3 inference.renoise.schedule=step
       inference.renoise.frac=1.0 inference.renoise.min=0.4 inference.target_threshold=0.05
       inference.min_distance=0"

# Longest first: the unrenoised runs.
for S in 0 1; do
    add_run $ROOT pp-suw1_l3-none-seed$S    "seed=$S $(echo $FINAL) inference.renoise.frac=0"
done
for S in 0 1; do
    add_run $ROOT pp-suw1_l3-s10_e04-seed$S "seed=$S $(echo $FINAL)"
done

PLOT_CMDS+=("studies/study_scripts/proton_pairs_report.py $RESULTS/$ROOT")

run_sweep
