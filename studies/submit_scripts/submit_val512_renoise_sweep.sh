#!/bin/bash
#SBATCH -J val512_renoise
#SBATCH -c 4
#SBATCH -t 0-18:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val512_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# val512 renoise study: the full start x end grid on the 512 val events of val512_renoise_window
# (seed 0, current default config otherwise), at renoise.min_steps = MIN_STEPS. Start/end in
# {0.1, ..., 1.0}, tag sSS_eEE:
#   val512_renoise_window[_msN]/  step:  frac = end + (start - end) * clip(|Δp| / 50 MeV, 0, 1)
#                                 45 runs end < start, 10 constant (start == end), norenoise
#   val512_renoise_lr[_msN]/      lr:    frac follows the cosine LR schedule from start (step 0) to
#                                 end (iteration 40); 45 runs end < start, constant + norenoise linked in
# Most val events stop early (~12 steps), by when an lr fraction has moved only ~20% of the way from
# start to end.
# Reuse: the step/constant runs and norenoise of val512_renoise_window are min_steps-2 runs, and a run
# is unchanged by min_steps <= its end fraction's DDIM steps (renoise_sweep_lib.sh), so at MIN_STEPS=2
# only the 45 lr runs are new; at 4, also the 19 window runs ending at 0.1 or 0.2. Runs already made by
# submit_min_steps512.sh are reused too.
#
# Packing: 4 runs per A100, one core each (-c 4); 3 tasks (3 GPUs). With only 2 free, submit with
# --array=0-2%2: the third task starts when one ends and picks up what's left.
# Time: val512_renoise_window runs took 1.6-4.0 h at 4 per GPU (job 55479972); an lr run costs about
# the constant run at its start. 33 GPU-h at MIN_STEPS=2 (~12 h on 3 tasks), 42 GPU-h at 4 (~15 h)
# -> -t 18h. At MIN_STEPS=6 (52 GPU-h, ~18 h) raise -t to ~22h.
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G.
# Shared queue, resubmission, min_steps filing, MPS and event packing: see renoise_sweep_lib.sh.
#
# Per-run logs: studies/logs/log_val512_renoise_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_renoise_window.py studies/results/val512_renoise_lr[_msN]

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

MIN_STEPS=2   # renoise.min_steps for every run: set from the submit_min_steps512.sh results
NAME=val512_renoise
STUDY=val
DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
N_EVENTS=512
SEED=0

add_sweep val512_renoise_window val512_renoise_lr
run_sweep
