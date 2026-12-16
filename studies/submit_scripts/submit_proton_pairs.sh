#!/bin/bash
#SBATCH -J proton_pairs
#SBATCH -c 2
#SBATCH -t 0-05:45
#SBATCH -p iaifi_gpu
#SBATCH --mem=6G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_pairs_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Two-proton study on the final config (ROADMAP P6). Questions: how well does the 2-track fit recover
# both protons as their opening angle shrinks below 10°, and does renoising help or hurt when its clean
# latent is encoded from the summed image and shared by both tracks (protoninfer/optimize.py)? Second
# question (added 2026-12-13): does renoising each track from a latent of its own best sample
# (inference.renoise.per_track_latent=true) remove the shared-latent penalty?
#
# Events: datasets/multi_proton/p2_val.npz (build_multi_proton.py, 2026-12-13): 256 pairs of held-out val
# protons (batches 140-199, each proton used once, each reaching >= 10 px from the vertex), stratified on
# the true 3D opening angle: 16 per 1° bin over 0-10°, 12 per 10° bin over 10-90°. Shared vertex,
# summed images; target_threshold 0.05 (proton default) cuts the sum.
#
# Arms (paired: same events, same seed), root pp256/, tags pp-suw1_l3-<renoise>-seed<N>, seeds 0 and 1:
#   s10_e04    final config: suw1 λ3, renoise step 1.0 -> 0.4 (shared latent)
#   none       same, no renoise (renoise.frac=0)
#   s10_e04pt  same as s10_e04 plus inference.renoise.per_track_latent=true (added 2026-12-13): with one
#              shared LDM, each track renoises from a latent encoded from its own best sample instead of
#              the summed-image latent shared by both tracks
# The final config is passed explicitly, so a later default change can't move it. min_distance=0 (sweep
# convention; replay early stopping offline). 3 arms x 2 seeds = 6 runs. none and s10_e04 ran in job
# 2145493 (plot job 2145531): `none` beat the shared-latent `s10_e04` by 17.3 ± 2.0 MeV/c per track
# (FINDINGS §5), so the per-track arm was written (ROADMAP P6).
#
# Time. First submission (2026-12-13, job 2145493, --array=0-1 -c 2 -t 0-08:00 --mem=6G, 2 runs per
# A100-80GB), MEASURED: s10_e04 4.40-4.43 h per run (62 s/event, wall_time.txt 15851 / 15930 s), none
# 6.19-6.20 h (87 s/event); task elapsed 4:28:00 and 6:14:36. The header's 6.1 h estimate held.
# Current request is for the 2 per-track runs only (the 4 finished runs are skipped): both packed on
# one A100 (--array=0, -c 2). The per-track arm encodes 2 small latents per step instead of 1 (one VAE
# encode of a 64x64 image each, negligible), so its cost ≈ the measured s10_e04 task, 4:28:00 incl.
# the 60 s stagger and the compare_options.py --eval rescore. -t 0-05:45 = 1.29 x 4.47 h: the top of
# the 1.2-1.3x range because the per_track_latent code path hasn't run on a GPU yet, and the 'step'
# schedule picks the renoise fraction (so the DDIM steps) from |Δp| each step: if per-track renoising
# keeps the fraction higher than shared-latent renoise did, the cost moves toward the `none` arm's 6.2 h.
# Check with a K=2 timing on an interactive GPU node (s/step vs the shared-latent arm) before submitting.
# --mem=6G for 2 runs per job: 4G OOM-killed every run that started while another was fitting (jobs
# 2296816, 2296830, 2026-12-14; FINDINGS §6). Host RSS peaks at 3.1 GiB while a run loads the checkpoint and
# settles at 2.1-2.2 GiB, so one loading + one fitting run is ~5.3 GiB. Sampled MaxRSS (3.2-3.3 GiB, job
# 2145493 at 6G) misses the load peak. One run alone fits in 4G (job 2264439, 1.9 GiB).
# -c 2: one core per
# packed run; job 2145493 used 1.97 and 1.96 of 2 cores (TotalCPU / Elapsed).
# If a task times out, resubmit the same command: finished runs are skipped (a run in progress restarts).
# Disk: PACK_EVENTS=0: the model-order study (submit_proton_model_order.sh) rescores
# pp-suw1_l3-s10_e04-seed{0,1} as its 2-on-2 fit and hypothesis_rescore.py reads events/; the per-track
# runs stay unpacked too, so they can be rescored the same way if they become the model-order 2-on-2
# fits. Measured 58-69 MB of home quota per 256-event run (du, 2026-12-13): ~140 MB for the 2 new runs,
# ~400 MB for all 6 (home had 39 GB free on 2026-12-13). Pack by hand once no more rescoring is planned.
# GPU budget: 1 A100 (can run alongside submit_proton_model_order.sh at MO_SEED=1, 2 A100s: 3 in total).
#
# Submit (1 GPU, the 2 per-track runs):  sbatch studies/submit_scripts/submit_proton_pairs.sh
#   (first submission: sbatch --array=0-1 -t 0-08:00 --mem=6G ..., job 2145493)
# Check usage afterwards:  seff <jobid>_0 ; sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,TotalCPU,State
# Report (login node, ~1 min: plot job 2145531 took 54 s):
#   python studies/study_scripts/proton_pairs_report.py studies/results/pp256
#   -> studies/study_plots/proton_pairs/{proton_pairs.txt, plot_proton_pairs_report.png}
# The plot job below runs it automatically once the array task ends. It pairs every arm against
# --ref pp-suw1_l3-s10_e04 (default), so it gives s10_e04pt − s10_e04. For s10_e04pt − none, rerun with
# --ref pp-suw1_l3-none and a separate --out_dir so the default report isn't overwritten:
#   python studies/study_scripts/proton_pairs_report.py studies/results/pp256 --ref pp-suw1_l3-none \
#       --out_dir studies/study_plots/proton_pairs/ref_none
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
    # shared latent, set explicitly: per_track_latent is true by default since 2026-12-16
    add_run $ROOT pp-suw1_l3-s10_e04-seed$S "seed=$S $(echo $FINAL) inference.renoise.per_track_latent=false"
done
# Per-track renoise latent (added 2026-12-13); same events and seeds as the runs above, so it pairs.
for S in 0 1; do
    add_run $ROOT pp-suw1_l3-s10_e04pt-seed$S "seed=$S $(echo $FINAL) inference.renoise.per_track_latent=true"
done

PLOT_CMDS+=("studies/study_scripts/proton_pairs_report.py $RESULTS/$ROOT")

run_sweep
