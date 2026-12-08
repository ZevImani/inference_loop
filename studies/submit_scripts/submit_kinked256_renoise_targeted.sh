#!/bin/bash
#SBATCH -J kinked256_renoise
#SBATCH -c 4
#SBATCH -t 0-06:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_kinked256_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Targeted kinked renoise study: a cheap stand-in for submit_kinked512_renoise_sweep.sh (101 runs).
# 12 configs on the FIRST 256 of the 512 kinked tracks (same files, seed 0, current default config,
# renoise.min_steps 2), chosen to answer what the val512 sweep left open
# (studies/study_plots/renoising/renoise_across.txt):
#   - the high fractions that tie no renoise on val512 (constant >= 0.7; step from 1.0 to end >= 0.5)
#     have never been run on kinked, where the default step 1.0 -> 0.1 beats no renoise by 12 MeV in p_xy
#   - which end fraction is best on kinked (step 1.0 -> 0.2 / 0.3 / 0.5 / 0.7), and one lower start
#   - lr vs step head-to-head at start 1.0 (no lr run exists on the current config yet)
# Already run on all 512 (kinked512_renoise_window[_msN]/), so not repeated: no renoise, constant 0.1
# and 0.2, step 1.0 -> 0.1, each at min_steps 2 / 4 / 10.
#
# 256 events are enough here: the event order is unsorted in kink angle, length and straightness
# (|corr with index| < 0.05), and the default's paired gain is -10.9 ± 3.4 MeV on the first 256 vs
# -13.7 ± 3.5 on the last 256. The study loader takes the first n_events in order, so these runs pair
# event by event with the first 256 events of the 512-event runs, no-renoise reference included.
# Filed under their own roots, kinked512_sub256_renoise_{window,lr}/sSS_eEE, so a later full 512-event
# sweep doesn't skip them as finished. studies/study_plots/renoising/ folds them into kinked512 and
# compares every kinked512 run on the first 256 events.
#
# Packing: 12 runs = 3 tasks x 4 slots (one A100 each, one core per run), so one wave. With only 2 GPUs
# free, submit with --array=0-2%2: the third task starts when one ends and takes the last 4 runs
# (~10 h end to end instead of ~5).
# Time: s/step at 4 per GPU on kinked matches val512 at the same fraction (0.60 at 0.1, 0.79 at 0.2,
# 1.67 with no renoise); the slowest config, constant 1.0, at the 40-iteration cap is
# 256 x 41 steps x 1.67 s = 4.9 h, plus ~5 min of LDM load and re-scoring -> -t 6h (1.2x).
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G.
# Shared queue, resubmission, MPS and event packing: see renoise_sweep_lib.sh.
#
# Per-run logs: studies/logs/log_kinked256_renoise_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_plots/renoising/plot_renoise_dataset.py kinked512
#   python studies/study_plots/renoising/plot_renoise_across.py

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=kinked256_renoise
STUDY=kinked
DATA=datasets/kinked_tracks/kinked_tracks
N_EVENTS=256
SEED=0
W=kinked512_sub256_renoise_window   # constant + step
L=kinked512_sub256_renoise_lr       # lr

# Most expensive first (high fractions keep 10 DDIM steps and stop late), so the long runs start first.
add_renoise_run $W constant 1.0 1.0 2
add_renoise_run $W step     1.0 0.7 2
add_renoise_run $W constant 0.7 0.7 2
add_renoise_run $L lr       1.0 0.5 2
add_renoise_run $L lr       1.0 0.3 2
add_renoise_run $W step     1.0 0.5 2
add_renoise_run $L lr       1.0 0.1 2
add_renoise_run $W constant 0.5 0.5 2
add_renoise_run $W step     0.7 0.3 2
add_renoise_run $W step     1.0 0.3 2
add_renoise_run $W constant 0.3 0.3 2
add_renoise_run $W step     1.0 0.2 2

PLOT_CMDS+=("studies/study_plots/renoising/plot_renoise_dataset.py kinked512"
            "studies/study_plots/renoising/plot_renoise_across.py")
run_sweep
