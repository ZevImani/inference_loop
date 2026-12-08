#!/bin/bash
#SBATCH -J kinked512_renoise
#SBATCH -c 4
#SBATCH -t 2-01:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_kinked512_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# kinked512 renoise study: all 512 kinked tracks (datasets/kinked_tracks/kinked_tracks/kinked512*.npy,
# pinned so a paths.yaml change can't swap them), seed 0, current default config otherwise
# (sw loss, min_distance 0.14, scaled DDIM steps), at renoise.min_steps = MIN_STEPS.
# Start/end in {0.1, ..., 1.0}, tag sSS_eEE:
#   kinked512_renoise_window[_msN]/  step:  frac = end + (start - end) * clip(|Δp| / 50 MeV, 0, 1)
#                                    45 runs end < start, 10 constant (start == end), norenoise
#   kinked512_renoise_lr[_msN]/      lr:    frac follows the cosine LR schedule from start (step 0)
#                                    to end (iteration 40); 45 runs end < start, constant + norenoise
#                                    linked in
# 101 runs, queued most expensive first; any already made by submit_min_steps512.sh are reused.
#
# Packing: 4 runs per A100, one core each (-c 4); 3 tasks (3 GPUs). With only 2 free, submit with
# --array=0-2%2: the third task starts when one ends and picks up what's left.
# Time: the first 64 of these events took 32.5 s/event with the default config at 4 per GPU
# (kinked64_threshold/sw_old, job 56207646): 1.7x val512, with ~1.9x the optimizer steps. Scaling the
# val512_renoise_window run times that way gives 2.1-6.6 h per run, ~117 GPU-h (MIN_STEPS 2-6 changes
# it by < 3%); 3 tasks x 4 slots finish in ~41 h -> -t 49h.
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G.
# Shared queue, resubmission, min_steps filing, MPS and event packing: see renoise_sweep_lib.sh.
#
# Per-run logs: studies/logs/log_kinked512_renoise_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_renoise_window.py studies/results/kinked512_renoise_window[_msN]
#   python studies/study_scripts/plot_renoise_window.py studies/results/kinked512_renoise_lr[_msN]

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

MIN_STEPS=2   # renoise.min_steps for every run: set from the submit_min_steps512.sh results
NAME=kinked512_renoise
STUDY=kinked
DATA=datasets/kinked_tracks/kinked_tracks
N_EVENTS=512
SEED=0

add_sweep kinked512_renoise_window kinked512_renoise_lr
run_sweep
