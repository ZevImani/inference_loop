#!/bin/bash
#SBATCH -J unbalanced_lambda2
#SBATCH -c 3
#SBATCH -t 0-02:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=7G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_unbalanced_lambda2_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Extra λ points for the sliced_uw1 λ scan (submit_unbalanced_lambda.sh, 2026-11-11): λ = 2, 4, 5 on
# proton val128 and electron val128. sliced_uw1 only: sw_mass tied it within 1 SEM at every λ near the
# optimum (protons λ=3: -61±9 vs -58±10 MeV paired vs SW; electrons λ=10: -17.2 vs -16.4), and is
# worse only at λ=1 on protons, so a second family at these λ would add little.
#
# Runs go into the existing roots with the same configs (seed 0, first 128 events, min_distance=0,
# particle defaults otherwise), so they pair with every earlier run there:
#   val128_unbal_lam/           suw1_l{2,4,5}
#   electron_val128_unbal_lam/  suw1_l{2,4,5}
# plot_lambda_sweep.py reads every suw1_l<λ> folder and sorts by λ, so the plot job below redraws the
# λ curves with the new points; nothing else needs changing.
#
# Time: 6 runs on 2 GPUs x 3 slots = one wave. Job 59814806 (4 packed per A100): 68-96 min per run,
# electron ~93 min. 3 packed should be no slower -> ~96 min + 2 min stagger, x1.2 -> -t 2h.
# --mem: job 59814806 peaked at 7.5 GiB with 4 packed; 3 packed ~5.8 GiB -> 7G.
# With only 1 GPU free: sbatch --array=0 -c 4 --mem=9G -t 0-04:00 (2 waves).
# Disk: events/ kept (PACK_EVENTS=0) for the threshold replay, ~10-35 MB per run.
#
# Finished runs are skipped on resubmission (renoise_sweep_lib.sh).
# Plots by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_lambda_sweep.py studies/results/{val128,electron_val128}_unbal_lam
#   python studies/study_scripts/tuning_report.py studies/results/{val128,electron_val128}_unbal_lam

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=unbalanced_lambda2
N_EVENTS=128
SEED=0
PACK_EVENTS=0
PROT=val128_unbal_lam
ELEC=electron_val128_unbal_lam

suw1() {   # $1 = root, $2 = λ; no early stopping
    add_run $1 suw1_l$2 "inference.min_distance=0 inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=$2"
}

# Electrons first (slightly slower per event)
STUDY=electron_val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
for L in 5 4 2; do suw1 $ELEC $L; done

STUDY=val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
for L in 5 4 2; do suw1 $PROT $L; done

PLOT_CMDS+=("studies/study_scripts/plot_lambda_sweep.py $RESULTS/$PROT $RESULTS/$ELEC"
            "studies/study_scripts/tuning_report.py $RESULTS/$PROT $RESULTS/$ELEC"
            "studies/study_scripts/compare_options.py $RESULTS/$PROT"
            "studies/study_scripts/compare_options.py $RESULTS/$ELEC")
run_sweep
