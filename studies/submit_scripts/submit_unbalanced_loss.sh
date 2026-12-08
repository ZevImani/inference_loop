#!/bin/bash
#SBATCH -J unbalanced_loss
#SBATCH -c 4
#SBATCH -t 0-01:50
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_unbalanced_loss_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Unbalanced-loss inference study: does keeping the total deposited energy (which SW1 normalises
# away) improve the fitted momenta, mainly |p|? Losses chosen from
# paper_plots/compare_losses/unbalanced_sliced/ (2026-11-09), each against the SW1 default on the
# same events, seed 0, so every run pairs event by event:
#   sw           SW1, n_proj 64 (current default; baseline)
#   suw1_l3      sliced_uw1, lam 3 px   (best sweep agreement with exact unbalanced W1; sharpest basins)
#   suw1_l10     sliced_uw1, lam 10 px
#   swmass_l3    sw_mass, lam 3 px      (cheapest; matches exact unbalanced W1 at lam ~10)
# lam = cost per unit of created / destroyed mass, in pixels of transport (losses divided by the
# target mass). uemd is left out: geomloss loops over the 32 samples (~1 s/step, 2x the run time).
#
# Threshold: every run uses inference.min_distance=0 (never stops early); the early-stop cut is
# replayed afterwards from the saved per-step losses by studies/study_scripts/tuning_report.py
# (writes proton_tuning.txt + plots per root). The new losses' default 0.14 is a placeholder, so this
# also calibrates it.
#
# Runs (results roots under studies/results/):
#   val128_unbal_loss/     4 runs, first 128 val events
#   kinked64_unbal_loss/   4 runs, first 64 kinked events
#
# Time: 40 steps per event with no early stop. Alone a default step is ~0.43 s (job 54461293); packed 4
# per A100 it is 1.8x slower (job 55479972) -> ~0.8 s; the new losses add < 20 ms per step at batch 32.
# val: 128 x (40 x 0.8 + ~2 s) ~ 73 min; kinked ~1.7x per event (kinked64_threshold), 64 events ~ 62 min.
# 8 runs on 2 GPUs x 4 slots = one wave, ~75 min + model loads / staggering -> -t 1h30.
# Only 1 GPU free: sbatch --array=0-1%1 (two waves, ~2.5 h): resubmit after the first task times out;
# finished runs are skipped.
# Measured (job 59356039, 4 runs per GPU): kinked64 runs 2714-2805 s (~44 s/event, NOT 1.7x val);
# val128 sw 5314 s (41.7 s/event) -> the val task timed out at 1h30 with suw1_l3/suw1_l10/swmass_l3
# at 121/120/116 events. Resubmit for those 3 (they restart from scratch): 1 GPU, 3 packed
# <= 89 min -> -t 1h50, --array=0. For a full rerun of all 8 use --array=0-1 and -t ~1h50.
# MaxRSS: kinked task (4 packed) peaked 9.25 GiB of 10G, val task 6.6 GiB -> use 12G for a full rerun.
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G. GPU: 4 x 9.8 GB.
# Disk: events/ kept (PACK_EVENTS=0) for the threshold replay: ~10-15 MB per run.
#
# Shared queue, resubmission: see renoise_sweep_lib.sh.
# Per-run logs: studies/logs/log_unbalanced_loss_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/tuning_report.py studies/results/{val128,kinked64}_unbal_loss
#   python studies/study_scripts/compare_options.py studies/results/val128_unbal_loss   (and kinked64)

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=unbalanced_loss
SEED=0
PACK_EVENTS=0
VAL=val128_unbal_loss
KINK=kinked64_unbal_loss

lrun() {   # $1 = root, $2 = tag, $3 = loss overrides; no early stopping
    add_run $1 $2 "inference.min_distance=0 $3"
}

add_losses() {   # $1 = root, $2 = extra overrides
    lrun $1 sw        "inference.loss.name=sw $2"
    lrun $1 suw1_l3   "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3 $2"
    lrun $1 suw1_l10  "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=10 $2"
    lrun $1 swmass_l3 "inference.loss.name=sw_mass inference.loss.kwargs.lam=3 $2"
}

# N_EVENTS is global in the lib and comes before the overrides on the command line, so the kinked
# runs override it to 64 (their log's "s/event" line still divides by 128; wall_time.txt and the
# analysis use the real event count). Kinked first (slower per event).
N_EVENTS=128
STUDY=kinked; DATA=datasets/kinked_tracks/kinked_tracks
add_losses $KINK "n_events=64"
STUDY=val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
add_losses $VAL

PLOT_CMDS+=("studies/study_scripts/tuning_report.py $RESULTS/$VAL $RESULTS/$KINK"
            "studies/study_scripts/compare_options.py $RESULTS/$VAL"
            "studies/study_scripts/compare_options.py $RESULTS/$KINK")
run_sweep
