#!/bin/bash
#SBATCH -J heldout_renoise
#SBATCH -c 4
#SBATCH -t 0-14:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_heldout_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# The "no renoising" arm of the paper's renoising table (Sec. V B), on held-out events with 2 seeds.
# Question: on the same events and seed, how much does warm-start renoising (step 1.0 -> 0.4) improve a
# single-view proton fit over starting every DDIM chain from pure noise?
#
# The renoised arm exists: single-{suw1_l3,sw}-s10_e04-seed{0,1} in the two roots below (job 1104297,
# submit_dual_vs_single.sh). This script adds single-{suw1_l3,sw}-none-seed{0,1} to the SAME roots, with
# the same events, seeds and overrides except inference.renoise.frac=0, so the arms pair event by event.
# (min_distance=0, target_threshold=0.05 and the loss are passed explicitly, as they were there.)
#   heldout_val256/     val, event_offset=512, 256 events (unused by every tuning run)
#   heldout_kinked256/  kinked, event_offset=256, 256 events (kinked512 events 256-511; the kinked512
#                       renoise sweeps saw these, so say so when quoting them)
# 2 losses x 2 seeds x 2 event sets = 8 runs. SUW1 first, so a timed-out job leaves the final-loss arm complete.
#
# Time (MEASURED): no-renoise single fits took 21007-21331 s per 256 events packed 4 per A100
# ({val256,kinked256}_joint/{sw,suw1_l3}-none/wall_time.txt, job 60387188, 2026-11-14), i.e. 5.8-5.9 h.
# Add 1-min staggered starts and ~2 min re-scoring per run (job 1104297) -> 2 waves of 4 on one GPU, 12.0 h
# -> -t 14h (1.17x). Time guard (a slot only starts a run with 1.1x the longest finished run left): the
# last run starts at ~6.1 h and needs 6.5 h left, so 14 h lets the second wave start even if runs are 10% slow.
# --mem: 4 packed single proton fits peaked at 8.6 GiB MaxRSS (job 60387188), 8.2 GiB (job 1104297) -> 10G.
# -c 4: one core per run; 3.9 of 4 cores used (jobs 60387188, 1104297). GPU memory: 4 single fits ~40 GB of 80.
# Disk: PACK_EVENTS=1 (default), ~4 MB per run, ~30 MB in all (home had 38 GB free on 2026-12-16). The
# report reads summary/summary.npz, so it doesn't need events/.
#
# GPU budget: 3 at once in total. proton_model_order_final (jobs 2925249, then 2925252) holds 2, so this
# script takes ONE GPU, and submit_heldout_em.sh must wait for it (--dependency=afterany:<this job>):
#   sbatch studies/submit_scripts/submit_heldout_renoise.sh
# Once the model-order jobs are gone, 2 GPUs do it in a single wave (~6.0 h):
#   sbatch --array=0-1 -t 0-07:00 studies/submit_scripts/submit_heldout_renoise.sh
# Resubmit: if it times out, run the same command again after the job has ended; finished runs are skipped
# (with 4 or fewer runs left, -t 0-07:00 is enough on one GPU). Don't queue the resubmission in advance:
# run_sweep exits when another job with this name is queued or running.
#
# Shared queue, time guard, event packing: see renoise_sweep_lib.sh. Per-run logs:
#   studies/logs/log_heldout_renoise_<jobid>_<root>_<TAG>.log
# No plot job: no script compares the two arms yet (dual_vs_single_report.py ignores the -none- tags, so its
# tables don't change). Until there is one, per-run summaries:
#   python studies/run_study.py --plot_only run_name=heldout_val256/single-suw1_l3-none-seed0

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=heldout_renoise
N_EVENTS=256
SEED=0            # default; each run sets its own seed=N in its overrides (later key=value wins)
VAL=heldout_val256
KNK=heldout_kinked256
VAL_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
KNK_DATA=datasets/kinked_tracks/kinked_tracks
VAL_OFFSET=512
KNK_OFFSET=256

# schedule and min are the renoised arm's; frac=0 turns renoising off, so neither has any effect
COMMON="inference.renoise.schedule=step inference.renoise.frac=0 inference.renoise.min=0.4
        inference.min_distance=0 inference.target_threshold=0.05"

loss_ovr() {   # $1 = loss tag -> overrides
    case $1 in
        sw)      echo "inference.loss.name=sw" ;;
        suw1_l*) echo "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=${1#suw1_l}" ;;
    esac
}

for L in suw1_l3 sw; do
    for S in 0 1; do
        TAG=single-$L-none-seed$S
        OVR="seed=$S $(loss_ovr $L) $(echo $COMMON)"
        STUDY=val;    DATA=$VAL_DATA; add_run $VAL $TAG "event_offset=$VAL_OFFSET $OVR"
        STUDY=kinked; DATA=$KNK_DATA; add_run $KNK $TAG "event_offset=$KNK_OFFSET $OVR"
    done
done

run_sweep
