#!/bin/bash
#SBATCH -J unbalanced_lambda
#SBATCH -c 4
#SBATCH -t 0-04:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_unbalanced_lambda_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# λ scan for the two unbalanced sliced losses (protoninfer.losses), on proton val and electron val.
# Follows submit_unbalanced_loss.sh (λ = 3 / 10 only, 2026-11-10), where sw_mass λ=3 and sliced_uw1 λ=3
# tied event by event and both improved proton |p| over SW on val. λ = cost per unit of created /
# destroyed mass (target-normalised), in pixels of transport:
#   sw_mass     min(r,1) SW1(normalised) + λ|r−1|: λ only weights a global energy penalty
#   sliced_uw1  exact 1D unbalanced W1 per direction: mass further than ~2λ px from its match is
#               deleted / created instead of moved, so λ also sets how local the loss is
# sw_mass at nominal λ behaves like exact unbalanced W1 at ~3λ (unbalanced_sliced/ val-pair Spearman).
#
# Grid (everything else at the particle defaults; seed 0, first 128 events, so all runs pair):
#   val128_unbal_lam/           sw, swmass_l{1,3,10,30}, suw1_l{1,3,10,30}
#                               sw, swmass_l3, suw1_l3, suw1_l10 are linked from val128_unbal_loss/ (same
#                               configs, run 2026-11-10 after the last code change), 5 new runs
#   electron_val128_unbal_lam/  sw, swmass_l{1,3,10,30,100}, suw1_l{1,3,10,30}: 10 new runs
#                               (sw is rerun: electron_val128_init/default predates the 2026-11-09
#                               optimize.py / losses.py changes)
# Electron λ goes one decade higher for sw_mass: the electron SW1 floor at truth is ~1.0 vs 0.08 for
# protons, so the energy term needs a ~10x larger λ to weigh the same against the shape term. Not for
# sliced_uw1: 2λ = 60 px at λ=30 already spans the 64 px image (≈ balanced).
# Kinked events are left out (they need renoising first). Electron lr / renoise are left at the
# defaults so λ is the only change; retune them for the winning λ afterwards.
#
# Threshold: every run uses inference.min_distance=0; tuning_report.py replays thresholds offline.
#
# Time: 128 events packed 4 per A100: proton 5550-5655 s per run (job 59356039 / val128_unbal_loss),
# electron default 44.1 s/event -> ~5650 s + load. 15 new runs on 2 GPUs x 4 slots = 2 runs per slot
# back to back (7 slots), ~2 x 1.6 h + model loads / staggering ~3.3 h -> -t 4h (1.2x).
# With 3 GPUs free use --array=0-2: still 2 waves (12 + 3 runs), same -t.
# --mem: 4 packed proton runs peaked at 9.25 GiB of 10G (job 59356039 kinked task) -> 12G.
# Disk: events/ kept (PACK_EVENTS=0) for the threshold replay: ~10-35 MB per run, ~0.4 GB.
#
# Shared queue, resubmission: see renoise_sweep_lib.sh. Finished runs are skipped on resubmission.
# Per-run logs: studies/logs/log_unbalanced_lambda_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_lambda_sweep.py studies/results/{val128,electron_val128}_unbal_lam
#   python studies/study_scripts/tuning_report.py studies/results/{val128,electron_val128}_unbal_lam
#   python studies/study_scripts/compare_options.py studies/results/val128_unbal_lam   (and electron_...)

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=unbalanced_lambda
N_EVENTS=128
SEED=0
PACK_EVENTS=0
PROT=val128_unbal_lam
ELEC=electron_val128_unbal_lam
OLD=val128_unbal_loss          # submit_unbalanced_loss.sh, same proton configs

lrun() {   # $1 = root, $2 = tag, $3 = loss overrides; no early stopping
    add_run $1 $2 "inference.min_distance=0 $3"
}
swmass() { lrun $1 swmass_l$2 "inference.loss.name=sw_mass inference.loss.kwargs.lam=$2"; }
suw1()   { lrun $1 suw1_l$2   "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=$2"; }

# Electrons first (slightly slower per event), large λ first within each family
STUDY=electron_val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
lrun $ELEC sw "inference.loss.name=sw"
for L in 100 30 10 3 1; do swmass $ELEC $L; done
for L in 30 10 3 1;     do suw1   $ELEC $L; done

STUDY=val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
for L in 30 10 1; do swmass $PROT $L; done
for L in 30 1;    do suw1   $PROT $L; done
for T in sw swmass_l3 suw1_l3 suw1_l10; do add_link $PROT $T $OLD $T; done

PLOT_CMDS+=("studies/study_scripts/plot_lambda_sweep.py $RESULTS/$PROT $RESULTS/$ELEC"
            "studies/study_scripts/tuning_report.py $RESULTS/$PROT $RESULTS/$ELEC"
            "studies/study_scripts/compare_options.py $RESULTS/$PROT"
            "studies/study_scripts/compare_options.py $RESULTS/$ELEC")
run_sweep
