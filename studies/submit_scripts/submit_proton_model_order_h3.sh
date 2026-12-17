#!/bin/bash
#SBATCH -J proton_model_order_h3
#SBATCH -c 2
#SBATCH -t 0-12:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=6G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_model_order_h3_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Proton model order, phase 2 (ROADMAP P9): the three-track hypothesis, one seed, for the counting test only
# (Zev, 2026-12-17; probably an appendix). Question: does a third track lower the loss on triplets and not
# on pairs?
#
# Adds p2-h3 (256 pairs) and p3-h3 (128 triplets) to the seed-0 roots of submit_proton_model_order_final.sh,
# which hold the one- and two-track fits of the same events:
#   model_order_pt_seed0/      fits with SUW1 lambda 3 (sees the total energy)
#   model_order_sw_pt_seed0/   fits with SW1 (shape only)
# Both arms, because a deposit cut alone separates pairs from triplets at 0.984. No p1-h3: the elbow rule
# stops single protons at 1 -> 2 (model_order_report.py explains why the accuracies don't need it).
#
# Start (data.init_from): the two-track fit of the same event, arm and seed, plus a third track along the
# energy that fit leaves unexplained (protoninfer.initial_guess.add_residual_track). Everything else is the
# final multi-track config.
#
# Then hypothesis_rescore.py --B 64 --seed 1000 (as for the other seed-0 runs) and model_order_report.py ->
#   studies/study_plots/model_order_final/{suw1,sw}_seed0_h3/{model_order.txt, plot_model_order.png}
#
# Time, ESTIMATED: one fit alone takes 26.9 s/event with 1 track and 53.6 with 2, two at a time 30 and 62, so
# 3 tracks two at a time should be ~92 s/event: p3-h3 3.3 h, p2-h3 6.5 h. Triplets first (both arms), then
# pairs -> fits end at ~9.8 h; 4 rescores ~45 min -> ~10.6 h. -t is 1.18x that, since 3 tracks at batch 32
# haven't been timed. Short runs go first because of the lib's time guard.
# GPU memory: 9.8 GB (1 track) and 16.8-17.2 GB (2 tracks) at batch 32 -> ~25 GB per 3-track fit, so two fit
# easily on an 80 GB A100. They do NOT fit on a 20 GB MIG slice.
# --mem=6G, -c 2: two runs per job peaked at 3.7-4.9 GiB (jobs 2417124, 2925249). Disk ~200 MB.
#
# Submit:          sbatch studies/submit_scripts/submit_proton_model_order_h3.sh
# List the runs:   DRY_RUN=1 bash studies/submit_scripts/submit_proton_model_order_h3.sh
# If it times out, resubmit the same command after it has ended: finished fits and rescores are skipped.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_model_order_h3
N_EVENTS=256        # p3 has 128; the loader uses all of them
SEED=0
RESCORE_SEED=1000
SUW=model_order_pt_seed0
SW=model_order_sw_pt_seed0
REPORTS=studies/study_plots/model_order_final
PACK_EVENTS=0       # hypothesis_rescore.py reads events/
STUDY=multi_proton
MP=datasets/multi_proton

COMMON="inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.4
        inference.renoise.per_track_latent=true inference.target_threshold=0.05
        inference.min_distance=0 inference.tracks=[proton,proton,proton]"
SUW_LOSS="inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3"
SW_LOSS="inference.loss.name=sw"

h3_run() {   # $1 = root, $2 = loss overrides, $3 = true protons k
    DATA=$MP/p$3_val.npz
    add_run $1 p$3-h3 "$2 $(echo $COMMON) data.init_from=$RESULTS/$1/p$3-h2"
}

h3_run $SW  "$SW_LOSS"  3
h3_run $SUW "$SUW_LOSS" 3
h3_run $SW  "$SW_LOSS"  2
h3_run $SUW "$SUW_LOSS" 2

if [ -n "$DRY_RUN" ]; then
    for k in "${!TAGS[@]}"; do echo "${ROOTS[$k]}/${TAGS[$k]} | ${DATAS[$k]} | ${OVERRIDES[$k]}"; done
    exit 0
fi

run_sweep   # fits; returns when the slots are done

# ── rescore + reports ────────────────────────────────────────────────────────────────────────────────
RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_rescore.log
rescored() { [ -f $1/rescore.npz ] && [ $1/rescore.npz -nt $1/summary/summary.npz ]; }

for A in "$SUW suw1" "$SW sw"; do
    set -- $A
    for T in p3-h3 p2-h3; do
        R=$RESULTS/$1/$T
        rescored $R && continue
        if [ ! -f $R/summary/eval.npz ]; then
            echo "$(date '+%m-%d %H:%M') $R not finished; resubmit this script"
            continue
        fi
        echo "$(date '+%m-%d %H:%M') rescore $R  (seed $RESCORE_SEED, log $RLOG)"
        conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py \
            --B 64 --seed $RESCORE_SEED $R >> $RLOG 2>&1 || echo "rescore of $R FAILED, see $RLOG"
    done
    if rescored $RESULTS/$1/p3-h3 && rescored $RESULTS/$1/p2-h3; then
        conda run --no-capture-output -n ldm python3 -u studies/study_scripts/model_order_report.py $RESULTS/$1 \
            --out_dir $REPORTS/$2_seed0_h3 >> $RLOG 2>&1 \
            && echo "report -> $REPORTS/$2_seed0_h3/ (log $RLOG)" || echo "$2 report FAILED, see $RLOG"
    fi
done
