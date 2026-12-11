#!/bin/bash
#SBATCH -J proton_joint
#SBATCH -c 4
#SBATCH -t 0-12:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_joint_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Joint proton study: one config for val AND kinked (they must share inference settings).
# Fills the gaps the one-at-a-time studies left (2026-11-13 audit of studies/results/):
#   1. loss x renoise was never crossed. Every unbalanced-loss run (val128_unbal_*, kinked64_unbal_loss)
#      used the default renoise step 1.0 -> 0.1, and every renoise sweep (val512_*, kinked512_*) used SW.
#      Yet the best renoise differs by dataset with SW (val: none ~ step 1.0 -> 0.5 / 0.7; kinked: step
#      1.0 -> 0.3, -44%), and suw1_l3 wins big on val (-61 MeV vs SW) but loses on kinked, both at
#      the default renoise. This grid tests whether better renoising lets the unbalanced loss win
#      on kinked too.
#   2. The renoise sweeps ran with min_distance 0.14 (early stopping), the loss runs with 0, so they
#      don't pair cleanly. Every run here uses min_distance=0 on the same events with the same seed, and
#      tuning_report.py replays any threshold per config afterwards.
#   3. Proton init |p| (hull, use_pmag=false) starts 24% low with 75% of tracks on the KE bound.
#      use_pmag has never been run on the current code. Tested at the middle renoise for both losses.
#   4. suw1 λ=10 at the middle renoise: the electron-preferred λ. If proton + electron events are ever
#      fit together, the loss is shared, so this measures what protons lose with the electron λ.
# Not varied (settled): min_steps (only matters for end < 0.3: canon_ms in renoise_sweep_lib.sh), sw_mass
# (ties suw1 within 1 SEM), lr schedule (lr runs on kinked sub256 lost to step at the same start/end),
# ddim_steps_gradient (10).
#
# Grid, 256 events each, seed 0 (the first 256 of val / kinked, so these also pair event-by-event with
# val512_* and kinked512_sub256_* runs; the loader takes the first n events):
#   val256_joint/  kinked256_joint/   tags <loss>-<renoise>[-pmag]
#     loss     sw, suw1_l$P_LAM (default 3)
#     renoise  none | s10_e05 | s10_e04 | s10_e03 | s10_e01 (step 1.0 -> end; s10_e01 = current default)
#     extra    sw-s10_e04-pmag, suw1_l$P_LAM-s10_e04-pmag (init.use_pmag=true), suw1_l10-s10_e04
#   13 runs per dataset, 26 in total.
# P_LAM: λ for the suw1 arm. 3 is the best finished proton λ (val128_unbal_lam). If
# submit_unbalanced_lambda2.sh (λ 2/4/5, job 60384557) shows a clearly better λ, submit with
# sbatch --export=ALL,P_LAM=4 ... (tags carry the λ, so nothing is overwritten).
#
# Time (s/event packed 4 per A100, all 40 steps since min_distance=0): none ~70 (kinked512 norenoise 67),
# s10_e05 ~56, s10_e04 ~48, s10_e03 ~42, s10_e01 ~44 (val128/kinked64 unbal runs at min_distance 0).
# 256 events -> 5.0 / 4.0 / 3.4 / 3.0 / 3.1 h per run, ~94 slot-hours in total. 3 GPUs x 4 slots,
# most expensive first: makespan ~10 h incl. loads -> -t 12h (1.2x).
# With only 2 GPUs: sbatch --array=0-1 -t 0-16:00 submit_proton_joint.sh (~13 h).
# 2026-12-10 resubmission: 20 of 26 finished (job 60387188); left are suw1_l3-s10_e03, sw-s10_e01,
# suw1_l3-s10_e01 x {val, kinked}, plus the repro run below = 7 runs, one wave on 2 GPUs (4 + 3 slots).
# Measured at 4/GPU: s10_e04 runs took 3.6-4.4 h, and e03/e01 use fewer DDIM steps -> <= 4.4 h -> 1.15x:
#   sbatch --array=0-1 -t 0-05:15 --mem=10G studies/submit_scripts/submit_proton_joint.sh
# (--mem: 4 packed runs peaked at 8.6 GiB MaxRSS, job 60387188.) The time guard counts only runs that
# finished in this submission, so the old 5.9 h runs don't block anything.
# Job 1259631 was submitted before NOCUT was added (below): it would fit cut targets. Resubmit it.
# --mem: 4 packed proton runs peaked at 9.25 GiB (job 59356039) -> 12G.
# Disk: events/ kept (PACK_EVENTS=0) for the threshold replay and the reports, ~80 MB per run, ~2 GB.
# GPU budget: lambda2 (2 GPUs, ~2 h) is queued; to stay within 3 GPUs submit with
#   sbatch --dependency=afterany:60384557 submit_proton_joint.sh
#
# Shared queue, resubmission (finished runs are skipped): see renoise_sweep_lib.sh.
# Per-run logs: studies/logs/log_proton_joint_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job that runs after every task has ended; by hand (CPU, login node is fine):
#   python studies/study_scripts/joint_proton_report.py studies/results/val256_joint studies/results/kinked256_joint
#   python studies/study_scripts/tuning_report.py studies/results/{val256_joint,kinked256_joint}

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_joint
N_EVENTS=256
SEED=0
PACK_EVENTS=0
P_LAM=${P_LAM:-3}
VAL=val256_joint
KNK=kinked256_joint
VAL_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
KNK_DATA=datasets/kinked_tracks/kinked_tracks

loss_ovr() {   # $1 = loss tag -> overrides
    case $1 in
        sw)       echo "inference.loss.name=sw" ;;
        suw1_l*)  echo "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=${1#suw1_l}" ;;
    esac
}

renoise_ovr() {   # $1 = renoise tag -> overrides
    case $1 in
        none)    echo "inference.renoise.frac=0" ;;
        s10_e*)  echo "inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.${1#s10_e0}" ;;
    esac
}

# The 20 finished runs fitted uncut targets; the proton default became target_threshold=0.05 on
# 2026-12-10 (commit 0849f2c). Keep this study uncut so the new runs and the repro pair with the old ones.
NOCUT="inference.target_threshold=null"

jrun() {   # $1 = loss tag, $2 = renoise tag, $3 = extra tag (optional: pmag); both datasets, kinked first
    local TAG=$1-$2${3:+-$3} OVR="inference.min_distance=0 $NOCUT $(loss_ovr $1) $(renoise_ovr $2)"
    [ "$3" = pmag ] && OVR+=" inference.init.use_pmag=true"
    STUDY=kinked; DATA=$KNK_DATA; add_run $KNK $TAG "$OVR"
    STUDY=val;    DATA=$VAL_DATA; add_run $VAL $TAG "$OVR"
}

# Most expensive first (no renoise and high end fractions keep 10 DDIM steps), so long runs start first.
for R in none s10_e05 s10_e04; do
    jrun sw $R
    jrun suw1_l$P_LAM $R
done
jrun sw       s10_e04 pmag
jrun suw1_l$P_LAM s10_e04 pmag
jrun suw1_l10 s10_e04
for R in s10_e03 s10_e01; do
    jrun sw $R
    jrun suw1_l$P_LAM $R
done

# Reproducibility check (added 2026-12-10): the 20 finished runs ran on the 2026-11-14 working tree, before
# a month of code was committed (c9cfe46, fd425c7, 2026-12-08); the 6 missing runs use the current code.
# Rerun one finished config into its own root and compare it event by event with
# val256_joint/suw1_l3-s10_e04 (same events, same seed): if the fits agree, the new runs pair with the old.
# Its own root keeps it out of joint_proton_report.py / tuning_report.py.
STUDY=val; DATA=$VAL_DATA
add_run val256_joint_repro suw1_l3-s10_e04 "inference.min_distance=0 $NOCUT $(loss_ovr suw1_l3) $(renoise_ovr s10_e04)"

PLOT_CMDS+=("studies/study_scripts/joint_proton_report.py $RESULTS/$VAL $RESULTS/$KNK"
            "studies/study_scripts/tuning_report.py $RESULTS/$VAL $RESULTS/$KNK")
run_sweep
