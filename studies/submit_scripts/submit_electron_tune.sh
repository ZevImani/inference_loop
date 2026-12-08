#!/bin/bash
#SBATCH -J electron_tune
#SBATCH -c 4
#SBATCH -t 0-05:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_electron_tune_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Quick electron tuning study: initial guess, SW1 early-stop threshold, renoising, and a few other
# options, each varied one at a time from the electron defaults (configs/inference/particles/electron.yaml)
# on the first 128 events of the electrons64 val set, seed 0, so every run pairs event by event.
#
# Threshold: every run uses inference.min_distance=0 (never stops early). Stopping only truncates a fit,
# so studies/study_scripts/tuning_report.py replays any threshold exactly from the saved
# per-step losses, for every run. No run is spent per threshold, and the threshold can be picked for
# whichever renoise setting wins (a renoised chain's loss is biased low, so the cut depends on it).
# The SW1 floor at the true momentum is ~1.0 for electrons (best of 32 samples; protons 0.08), so the
# proton default 0.14 almost never fires.
#
# Runs (results roots under studies/results/; `default` is run once and linked into the other roots):
#   electron_val128_init/      default (hull, pz 0, |p| from hull length), pmag (|p| from pixel sum),
#                              fixed55 (hull direction at |p| 55 MeV/c, mid-range), random,
#                              truth_pz (diagnostic: how much the unknown pz start costs)
#   electron_val128_renoise/   norenoise, constant 0.3 / 0.5 / 1.0, step 1.0 -> 0.3 / 0.5 (default is -> 0.1),
#                              lr 1.0 -> 0.1, step_ref 5 / 20 MeV (default 10)
#   electron_val128_options/   batch64 (more samples per gradient: showers are noisier than tracks),
#                              lr 0.05 / 0.2, ke 10-100 (bounds at the training range; fits above ~50 MeV
#                              ran to the 110 MeV bound), reparam_pmag (optimise |p| directly)
#   electron_val32_uemd/       uemd: unbalanced EMD keeps the total energy, which SW1 normalises away.
#                              First 32 events only (untimed, see Time); its own root so the analysis
#                              compares it with default on those 32 without cutting the other roots.
#   electron_dual128/          default on xy + xz (its threshold is on the summed loss)
# Interactions are not covered: combine the winners in a second round.
#
# Time (estimated; electron packing not measured yet): alone, an electron step took 0.54-0.68 s with the
# default renoise (job 57848280, 40 steps since nothing stopped early); packing 4 per A100 is 1.8x slower
# (proton, job 55479972) -> ~1.1 s/step, 41 steps x 128 events = 1.6-1.8 h per default-like run.
# No renoise / constant 1.0 ~2.2x that (3.5 h), dual ~2x, batch64 ~1.8x. uemd loops over the 32
# samples with geomloss and is untimed, so it runs on 32 events only. ~45 slot-hours over 3 x 4 slots,
# most expensive first -> ~4.1 h -> -t 5h (1.2x). Runs left over (or with only 2 GPUs free:
# sbatch --array=0-2%2) are finished by resubmitting this script; finished runs are skipped.
# --mem: 4 packed runs peaked at 6.5-7.9 GiB MaxRSS (job 55479972) -> 10G. GPU memory: the heaviest
# 4-run mix (batch64 18 GB + dual 16.8 + 2 x 9.8) is ~55 GB, so an 80 GB A100 is needed for that mix.
# Disk: events/ is kept (PACK_EVENTS=0) for the threshold replay: ~33 MB per run, ~0.7 GB in total.
#
# Shared queue, resubmission, MPS: see renoise_sweep_lib.sh.
# Per-run logs: studies/logs/log_electron_tune_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/tuning_report.py studies/results/electron_{val128_init,val128_renoise,val128_options,val32_uemd,dual128}
#   python studies/study_scripts/compare_options.py studies/results/electron_val128_init   (etc.)

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=electron_tune
N_EVENTS=128
SEED=0
PACK_EVENTS=0
DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
INIT=electron_val128_init
RN=electron_val128_renoise
OPT=electron_val128_options
DUAL=electron_dual128
UEMD=electron_val32_uemd

erun() {   # $1 = root, $2 = tag, $3 = overrides on top of the electron defaults, with no early stopping
    add_run $1 $2 "inference.min_distance=0 $3"
}

# Most expensive first, so the long runs start in the first wave.
STUDY=electron_val
erun $UEMD uemd       "inference.loss.name=uemd n_events=32"
erun $RN   norenoise  "inference.renoise.frac=0"
erun $RN   const10    "inference.renoise.schedule=constant inference.renoise.frac=1.0"
STUDY=electron_dual
erun $DUAL default    ""
STUDY=electron_val
erun $OPT  batch64    "inference.sampling.batch_size=64"
erun $RN   const05    "inference.renoise.schedule=constant inference.renoise.frac=0.5"
erun $RN   step_e05   "inference.renoise.min=0.5"
erun $RN   step_e03   "inference.renoise.min=0.3"
erun $INIT default    ""
erun $INIT pmag       "inference.init.use_pmag=true"
erun $INIT fixed55    "inference.init.fixed_pmag=55"
erun $INIT random     "inference.init.method=random"
erun $INIT truth_pz   "inference.init.truth_pz=true"
erun $RN   lr_e01     "inference.renoise.schedule=lr"
erun $RN   stepref05  "inference.renoise.step_ref=5"
erun $RN   stepref20  "inference.renoise.step_ref=20"
erun $OPT  lr005      "inference.optimizer.lr=0.05"
erun $OPT  lr02       "inference.optimizer.lr=0.2"
erun $OPT  ke10_100   "inference.optimizer.ke_min=10 inference.optimizer.ke_max=100"
erun $OPT  reparam    "inference.optimizer.reparam_pmag=true"
erun $RN   const03    "inference.renoise.schedule=constant inference.renoise.frac=0.3"
add_link $RN  default $INIT default
add_link $OPT default $INIT default
add_link $UEMD default $INIT default

PLOT_CMDS+=("studies/study_scripts/tuning_report.py $RESULTS/$INIT $RESULTS/$RN $RESULTS/$OPT $RESULTS/$UEMD $RESULTS/$DUAL"
            "studies/study_scripts/compare_options.py $RESULTS/$INIT"
            "studies/study_scripts/compare_options.py $RESULTS/$RN"
            "studies/study_scripts/compare_options.py $RESULTS/$OPT")
run_sweep
