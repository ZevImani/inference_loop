#!/bin/bash
#SBATCH -J dual_val256_renoise
#SBATCH -c 2
#SBATCH -t 1-14:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=5G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_val256_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# dual_val256 renoise study: one track fit against both its xy and xz projections, on the first 256
# val events (edep_protons64_xy_xz: batch_mom_0-3 are byte-identical to edep_val's, so these are the
# first 256 events of val512), seed 0, current default config otherwise, at renoise.min_steps =
# MIN_STEPS. Same 101-run layout as submit_kinked512_renoise_sweep.sh:
#   dual_val256_renoise_window[_msN]/  step schedule, 45 runs end < start + 10 constant + norenoise
#   dual_val256_renoise_lr[_msN]/      lr schedule, 45 runs end < start (+ constant/norenoise linked in)
# Early stopping uses the dual default, 2 x 0.14 = 0.28 on the xy + xz loss (README, "Early
# stopping"). Replaying dual_val128_threshold/sw_old's loss paths, that cut stops events after 20.2
# steps on average instead of 33.8 at 0.14.
#
# Packing: 2 runs per A100, one core each (-c 2); 3 tasks (3 GPUs). 2 dual runs kept the GPU ~95% busy
# and used 34 GiB (job 56459723); without MPS more runs per GPU would mostly take turns. With only 2
# GPUs free, submit with --array=0-2%2: the third task starts when one ends and picks up what's left.
# Time: the default config took 1.22 s/step at 2 per GPU (dual_val128_threshold/sw_old) -> ~1.8 h per
# 256-event run at 20 steps. Scaled per config: 0.8-2.6 h per run, ~94 GPU-h; 3 tasks x 2 slots finish
# in ~31 h -> -t 38h.
# --mem: 2 packed dual runs peaked at 3.66 GiB MaxRSS (job 56459723) -> 5G.
# Shared queue, resubmission, min_steps filing, MPS and event packing: see renoise_sweep_lib.sh.
#
# Per-run logs: studies/logs/log_dual_val256_renoise_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_renoise_window.py studies/results/dual_val256_renoise_window[_msN]
#   python studies/study_scripts/plot_renoise_window.py studies/results/dual_val256_renoise_lr[_msN]

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

MIN_STEPS=2   # renoise.min_steps for every run: set from the submit_min_steps512.sh results
NAME=dual_val256_renoise
STUDY=dual_proj
DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz
N_EVENTS=256
SEED=0

add_sweep dual_val256_renoise_window dual_val256_renoise_lr
run_sweep
