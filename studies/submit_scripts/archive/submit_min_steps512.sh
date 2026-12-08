#!/bin/bash
#SBATCH -J min_steps512
#SBATCH -c 4
#SBATCH -t 0-10:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_min_steps512_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# min_steps study: is low-fraction renoising bad because of the noise level or because of the DDIM
# step count? With scale_steps (default) a renoised chain t -> 0 gets ~10 x frac gradient DDIM steps,
# floored at renoise.min_steps (default 2):
#   frac   0.1  0.2  0.3  0.4  0.5  0.6  0.7  0.8  0.9  1.0
#   steps    2    3    4    5    6    7    8    9   10   10      (2 = a single DDIM update)
# so on val512_renoise_window constant 0.1 (2 steps) was the worst run and 0.2 (3) next. Raising
# min_steps keeps the noise level but adds steps; min_steps 10 is the same as scale_steps=false.
#   val512     constant 0.1, 0.2, 0.3, 0.5 and step 1.0 -> 0.1 (the default schedule, which also ends
#              at 0.1) x min_steps 2, 3, 4, 6, 10. 14 new runs: the min_steps-2 runs and norenoise are
#              the val512_renoise_window runs (same events, seed 0), and a min_steps at or below a
#              constant run's own step count is that same run (it shows as an open marker).
#   kinked512  constant 0.1, 0.2 and step 1.0 -> 0.1 x min_steps 2, 4, 10, plus norenoise: 10 runs.
#              Kinked events take ~2x the steps, so the step schedule spends longer at its low end.
# Runs are filed as in the renoise sweeps (renoise_sweep_lib.sh): <dataset>_renoise_window_msN/sSS_eEE,
# so the later sweep at the chosen MIN_STEPS reuses them. Views for the plots:
#   studies/results/{val512,kinked512}_min_steps/sSS_eEE_msNN -> the run, plus norenoise
# The plot job writes plot_min_steps.png, plot_min_steps_paired.png and min_steps.txt (paired
# differences vs min_steps 2) into each view; by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_min_steps.py studies/results/val512_min_steps studies/results/kinked512_min_steps
#
# Packing: 4 runs per A100, one core each (-c 4); 3 tasks (3 GPUs). With only 2 free, submit with
# --array=0-2%2: the third task starts when one ends and picks up what's left.
# Time: s/step at 4 per GPU grows with DDIM steps, 0.61 s at 2 to 1.66 s at 10 (val512_renoise_window
# constant runs); kinked takes ~1.9x the steps of val (kinked64_threshold). Estimated 1.6-4.7 h per val
# run and 2.7-8.1 h per kinked run, ~21 GPU-h; 3 tasks x 4 slots finish in ~8.1 h (the longest run,
# kinked constant 0.1 at min_steps 10) -> -t 10h. 2 tasks would take ~12 h.
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G.
# Shared queue, resubmission, MPS and event packing: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=min_steps512
N_EVENTS=512
SEED=0

# $1 = dataset prefix, $2 = min_steps list (descending), rest = "<schedule> <start> <end>" configs
add_min_steps() {
    local P=$1 MS=($2) M CFG SCHED S E T
    shift 2
    add_run ${P}_renoise_window norenoise "inference.renoise.frac=0"
    add_link ${P}_min_steps norenoise ${P}_renoise_window norenoise
    for M in "${MS[@]}"; do
        for CFG in "$@"; do
            read SCHED S E <<< "$CFG"
            T=$(frac_tag $S $E)
            add_renoise_run ${P}_renoise_window $SCHED $S $E $M
            add_link ${P}_min_steps ${T}_ms$(printf %02d $M) $(ms_root ${P}_renoise_window $(canon_ms $E $M)) $T
        done
    done
}

STUDY=kinked; DATA=datasets/kinked_tracks/kinked_tracks   # kinked first: its runs are the longest
add_min_steps kinked512 "10 4 2" "constant 0.1 0.1" "constant 0.2 0.2" "step 1.0 0.1"
STUDY=val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
add_min_steps val512 "10 6 4 3 2" "constant 0.1 0.1" "constant 0.2 0.2" "constant 0.3 0.3" \
    "constant 0.5 0.5" "step 1.0 0.1"

PLOT_CMDS+=("studies/study_scripts/plot_min_steps.py $RESULTS/val512_min_steps $RESULTS/kinked512_min_steps")
run_sweep
