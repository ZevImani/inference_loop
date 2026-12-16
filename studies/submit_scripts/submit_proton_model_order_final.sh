#!/bin/bash
#SBATCH -J proton_model_order_final
#SBATCH -c 2
#SBATCH -t 0-08:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=6G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_model_order_final_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Proton model order on the final multi-track config (ROADMAP P9, D6): renoising with one latent per track,
# the default for multi-proton fits since 2026-12-16 (Zev). Two arms, two questions:
#   suw1  fits with suw1 λ3: does the 1 vs >= 2 proton result of submit_proton_model_order.sh (shared
#         latent) hold with per-track latents?
#   sw    fits with SW1: can the loss count protons by track shape alone? The earlier SW1 scores were
#         taken at momenta fitted with suw1, so energy still entered through the fits (FINDINGS §5,
#         2026-12-16: 96-98% of 2-track fits to a single proton had a track on the 40 MeV KE floor).
# The KE bounds (40-110 MeV) are the same in both arms: they follow the LDM's 50-100 MeV training range.
# So two tracks still carry >= 80 MeV in the sw arm; check the fraction of fits on the bounds in the review.
#
# Events: datasets/multi_proton/p{1,2,3}_val.npz, as in submit_proton_model_order.sh (256 singles, 256
# pairs, 128 triplets), so every run pairs with the older ones event by event.
# Runs p<k>-h<n> (k true protons, n fitted tracks), seed MO_SEED (default 0), under studies/results/:
#   model_order_pt_seed<S>/      fitted: p1-h2, p3-h2. Links: p2-h2 -> pp256/pp-suw1_l3-s10_e04pt-seed<S>;
#                                p1-h1, p2-h1, p3-h1 -> the shared-latent study (the latent switch does
#                                nothing with one track, so those fits have the same config)
#   model_order_sw_pt_seed<S>/   fitted: all six
# pp256 has seeds 0 and 1 only.
# Then hypothesis_rescore.py --B 64 --seed 1000+S on every run without a current rescore.npz (scores SW,
# suw1 λ3, suw1 λ10), and model_order_report.py per arm ->
#   studies/study_plots/model_order_final/{suw1,sw}_seed<S>/{model_order.txt, plot_model_order.png}
#
# Time, from runs measured at 2 per A100-80GB (jobs 2145493, 2417124): 2-track 256 events 4.4 h
# (62 s/event), 1-track 256 events 2.2 h (31 s/event), 2-track 128 events 2.1 h, 1-track 128 events 1.1 h.
# The sw arm is ASSUMED to cost the same per event (SW1 with this config hasn't been timed). 8 runs,
# ~23 run-hours, on 2 GPUs x 2 slots:
#   the first 4 runs (p3-h2 twice, p1-h1, p2-h1) end at ~2.2 h, then the three 4.4 h runs and p3-h1
#   -> fits end at ~6.6 h; 9 rescores, ~65 min in total, split over the two tasks -> ~7.3 h.
# -t 0-08:30 = 1.16x. Short runs go first on purpose: the slot time guard needs 1.1 x the task's longest
# finished run left, which would block the later runs if the 4.4 h ones went first.
# If a task times out, or one task starts hours after the other, resubmit the same command: finished fits
# and rescores are skipped.
# --mem=6G and -c 2 for 2 runs per job, as in job 2417124 (MaxRSS 3.7 GiB, no OOM; 4G was OOM-killed,
# FINDINGS §6).
# Disk: PACK_EVENTS=0 (the rescore reads events/): ~65 MB per 256-event run, ~450 MB of home quota per seed
# (38 GB free on 2026-12-16).
# GPU budget: 2 A100s, ~15 GPU-h per seed.
#
# Submit seed 0, then seed 1 once it ends (with its own job name: the lib exits if another job of the same
# name is queued or running):
#   J=$(sbatch --parsable studies/submit_scripts/submit_proton_model_order_final.sh)
#   sbatch --dependency=afterany:$J -J proton_model_order_final_s1 --export=ALL,MO_SEED=1 \
#       studies/submit_scripts/submit_proton_model_order_final.sh
# List the runs without running anything:  DRY_RUN=1 bash studies/submit_scripts/submit_proton_model_order_final.sh
# Check usage afterwards:  seff <jobid>_0 ; seff <jobid>_1
# Shared queue, resubmission, time guard: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_model_order_final
N_EVENTS=256        # p3 has 128; the loader uses all of them
MO_SEED=${MO_SEED:-0}
[[ $MO_SEED =~ ^[01]$ ]] || { echo "MO_SEED must be 0 or 1 (pp256 has no other seeds), got '$MO_SEED'"; exit 1; }
SEED=$MO_SEED       # the lib passes seed=$SEED to every run
RESCORE_SEED=$(( 1000 + MO_SEED ))
if (( MO_SEED == 0 )); then OLD=model_order; else OLD=model_order_seed$MO_SEED; fi
SUW=model_order_pt_seed$MO_SEED
SW=model_order_sw_pt_seed$MO_SEED
REPORTS=studies/study_plots/model_order_final
PACK_EVENTS=0       # hypothesis_rescore.py reads events/
STUDY=multi_proton
MP=datasets/multi_proton

COMMON="inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.4
        inference.renoise.per_track_latent=true inference.target_threshold=0.05
        inference.min_distance=0 inference.init.method=hull"
SUW_LOSS="inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3"
SW_LOSS="inference.loss.name=sw"
TRACKS=("" "[proton]" "[proton,proton]")

mo_run() {   # $1 = root, $2 = loss overrides, $3 = true protons k, $4 = fitted tracks n
    DATA=$MP/p$3_val.npz
    add_run $1 p$3-h$4 "$2 $(echo $COMMON) inference.tracks=${TRACKS[$4]}"
}

# Short runs first (time guard, see the header).
mo_run $SW  "$SW_LOSS"  3 2
mo_run $SUW "$SUW_LOSS" 3 2
mo_run $SW  "$SW_LOSS"  1 1
mo_run $SW  "$SW_LOSS"  2 1
mo_run $SW  "$SW_LOSS"  1 2
mo_run $SW  "$SW_LOSS"  2 2
mo_run $SUW "$SUW_LOSS" 1 2
mo_run $SW  "$SW_LOSS"  3 1
add_link $SUW p2-h2 pp256 pp-suw1_l3-s10_e04pt-seed$MO_SEED
for K in 1 2 3; do add_link $SUW p$K-h1 $OLD p$K-h1; done

if [ -n "$DRY_RUN" ]; then
    for k in "${!TAGS[@]}"; do echo "${ROOTS[$k]}/${TAGS[$k]} | ${DATAS[$k]} | ${OVERRIDES[$k]}"; done
    printf 'link %s\n' "${LINKS[@]}"
    exit 0
fi

run_sweep   # fits; returns when this task's slots are done

# ── rescore + reports ────────────────────────────────────────────────────────────────────────────────
RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_rescore.log
RUNS="p1-h1 p1-h2 p2-h1 p2-h2 p3-h1 p3-h2"
rescored() { [ -f $1/rescore.npz ] && [ $1/rescore.npz -nt $1/summary/summary.npz ]; }

for A in $SUW $SW; do
    for T in $RUNS; do
        R=$RESULTS/$A/$T
        rescored $R && continue
        if [ ! -f $R/summary/eval.npz ] || [ ! -d $R/events ]; then
            echo "$(date '+%m-%d %H:%M') $R not finished (or packed); skipping its rescore here"
            continue
        fi
        LEFT=$(( END_TIME - $(date +%s) ))
        if (( LEFT < 900 )); then
            echo "$(date '+%m-%d %H:%M') $(( LEFT / 60 )) min left, not starting the rescore of $R; resubmit"
            exit 0
        fi
        # one rescore per run per submission, whichever task gets here first
        mkdir $CLAIM_DIR/rescore__${A}__$T 2>/dev/null || { echo "$R: claimed by the other task"; continue; }
        echo "$(date '+%m-%d %H:%M') rescore $R  (seed $RESCORE_SEED, log $RLOG)"
        conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py \
            --B 64 --seed $RESCORE_SEED $R >> $RLOG 2>&1 \
            || { echo "rescore of $R FAILED, see $RLOG"; continue; }
    done
done

# Each arm's report needs its six runs rescored. The task that finishes an arm's last rescore sees them
# all; the claim makes sure only one task runs the report if both get here together.
report() {   # $1 = root, $2 = arm name
    local T
    for T in $RUNS; do
        rescored $RESULTS/$1/$T || { echo "no $2 report from task $SLURM_ARRAY_TASK_ID: $1/$T isn't rescored" \
            "yet (the other task runs the report if it finishes it; otherwise resubmit this script)"; return; }
    done
    mkdir $CLAIM_DIR/report__$2 2>/dev/null || { echo "$2 report: run by the other task"; return; }
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/model_order_report.py $RESULTS/$1 \
        --out_dir $REPORTS/$2_seed$MO_SEED >> $RLOG 2>&1 \
        && echo "report -> $REPORTS/$2_seed$MO_SEED/ (log $RLOG)" \
        || echo "$2 report FAILED, see $RLOG"
}
report $SUW suw1
report $SW sw
