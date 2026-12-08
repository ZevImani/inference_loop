#!/bin/bash
#SBATCH -J electron_events
#SBATCH -c 4
#SBATCH -t 0-04:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_electron_events_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Per-event plots for electrons: four settings from submit_electron_tune.sh (job 58124062) rerun on the
# first 64 events of the electrons64 val set, seed 0, with save_plots=true so each event gets
# events/event_NNN/plots/ (sgd_images, momentum_2d, momentum_components, distance_evolution,
# initial_final). The plots need img_path, which runs delete after each event, so the earlier 128-event
# runs cannot be replotted and are rerun here instead.
#
# Every run writes out the full default setup (DEFAULTS below, = configs/inference/default.yaml +
# configs/inference/particles/electron.yaml as of 2026-11-05) and changes one thing:
#   default     loss sw, init vertex, renoise step 1.0 -> 0.1 (step_ref 10 MeV), lr 0.1, KE 8-110 MeV
#   norenoise   default with renoise.frac=0
#   const05     default with constant renoise 0.5
#   uemd        default with loss unbal_emd (keeps the total energy that SW1 normalises away)
# No early stopping (min_distance=0), as in electron_tune, so all 39 steps are plotted.
#
# Time: s/event measured in job 58124062 (4 runs packed per A100): default 43, const05 53,
# norenoise 83, uemd 204 (32 events). 64 events -> 0.8 / 0.9 / 1.5 / 3.6 h, one slot each on one GPU,
# so uemd sets the wall time (~3.7 h incl. model load and per-event plotting) -> -t 4.5 h (1.2x).
# --mem: the same 4-runs-per-GPU packing as electron_tune -> 10G.
# Disk: events/ is kept (PACK_EVENTS=0) for the plots: ~2.4 MB per event -> ~0.6 GB in total.
#
# Shared queue, resubmission: see renoise_sweep_lib.sh.
# Per-run logs: studies/logs/log_electron_events_<jobid>_electron_val64_events_<TAG>.log
# Plots: studies/results/electron_val64_events/<TAG>/events/event_NNN/plots/
# Task 0 queues a CPU plot job for the summaries; by hand (CPU, fine on a login node):
#   python studies/study_scripts/tuning_report.py studies/results/electron_val64_events
#   python studies/study_scripts/compare_options.py studies/results/electron_val64_events

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=electron_events
N_EVENTS=64
SEED=0
PACK_EVENTS=0
STUDY=electron_val
DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
ROOT=electron_val64_events

# The electron default setup, written out so every run states it (later overrides win)
DEFAULTS="inference.loss.name=sw
          inference.init.method=vertex
          inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.1
          inference.renoise.step_ref=10.0 inference.renoise.min_steps=2
          inference.optimizer.lr=0.1 inference.optimizer.ke_min=8.0 inference.optimizer.ke_max=110.0"

erun() {   # $1 = tag, $2 = changes from the default setup; no early stopping, per-event plots on
    add_run $ROOT $1 "$(echo $DEFAULTS) inference.min_distance=0 save_plots=true $2"
}

# Most expensive first
erun uemd       "inference.loss.name=uemd"
erun norenoise  "inference.renoise.frac=0"
erun const05    "inference.renoise.schedule=constant inference.renoise.frac=0.5"
erun default    ""

PLOT_CMDS+=("studies/study_scripts/tuning_report.py $RESULTS/$ROOT"
            "studies/study_scripts/compare_options.py $RESULTS/$ROOT")
run_sweep
