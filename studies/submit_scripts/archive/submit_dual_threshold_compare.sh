#!/bin/bash
#SBATCH -c 2
#SBATCH -t 0-07:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=8G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_threshold_compare_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-3
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Dual-projection (xy + xz fit) repeat of submit_threshold_compare.sh: same 4 runs, seed, events
# and thresholds, with the dual_proj / dual_kinked study configs.
#   sw_old   loss=sw   min_distance 0.14     emd_old  loss=emd  min_distance 0.056
#   sw_new   loss=sw   min_distance 0.064    emd_new  loss=emd  min_distance 0.0165
#   val    -> studies/results/dual_val128_threshold/<TAG>/
#             edep_protons64_xy_xz: same events as edep_val (batch_mom_0 identical), so this matches
#             val128_threshold event for event.
#   kinked -> studies/results/dual_kinked64_threshold/<TAG>/
#             datasets/kinked_tracks/kinked_tracks (kinked512*.npy, first 64): the same events as
#             kinked64_threshold. Pinned explicitly so a later paths.yaml change can't swap it. NOT the
#             events of the older kinked studies (kinked_tracks_top64.npz / dual_kinked_tracks_top64.npz,
#             which also differ from each other).
# Note: in dual mode min_distance is compared with xy loss + xz loss, so each threshold is ~2x stricter
# per view than in the single-projection study -> expect fewer early stops / more steps.
#
# Tasks (one GPU each, 2 runs packed per GPU, one core per run):
#   0: val emd    1: val sw    2: kinked emd    3: kinked sw
# 4 packed single-projection runs peaked at 40.8 GB GPU (job 56207646); a dual run holds both the xy
# and xz batches, so 4 would not fit an 80 GB A100 -> 2 per GPU.
# Time: single-projection tasks took 2.0-2.2 h (4 packed, job 56207646); dual is ~2 generator passes
# per step plus fewer early stops; emd_new on val128 is the long pole (~5-6 h est.) -> -t 7h.
# --mem: 4 packed single runs peaked at 6.7 GiB, a lone dual run at 3.2 GiB (job 51701813) -> 8G for 2.
#
# A finished run (summary/eval.npz) is skipped, so a timed-out task can simply be resubmitted:
#   sbatch --array=<task> studies/submit_scripts/submit_dual_threshold_compare.sh
# Per-run logs: studies/logs/log_dual_threshold_compare_<jobid>_<ROOT>_<TAG>.log
# Whichever task of a study finishes last writes <ROOT>/comparison.txt and plot_*.png. By hand (CPU):
#   python studies/study_scripts/compare_options.py studies/results/dual_val128_threshold --baseline sw_old

cd /n/home11/zimani/inference_loop

SEED=0
LOG_DIR=studies/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per run

case $SLURM_ARRAY_TASK_ID in
    0|1) STUDY=dual_proj;   N_EVENTS=128; ROOT=dual_val128_threshold
         DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz ;;
    2|3) STUDY=dual_kinked; N_EVENTS=64;  ROOT=dual_kinked64_threshold
         DATA=datasets/kinked_tracks/kinked_tracks ;;
esac

case $SLURM_ARRAY_TASK_ID in
    0|2) TAGS=(emd_old emd_new)
         OVERRIDES=("inference.loss.name=emd inference.min_distance=0.056"
                    "inference.loss.name=emd inference.min_distance=0.0165") ;;
    1|3) TAGS=(sw_old sw_new)
         OVERRIDES=("inference.loss.name=sw inference.min_distance=0.14"
                    "inference.loss.name=sw inference.min_distance=0.064") ;;
esac

run_one() {   # $1 = tag, $2 = overrides
    local TAG=$1 OVR=$2
    local RUN_DIR=studies/results/$ROOT/$TAG
    local LOG=$LOG_DIR/log_dual_threshold_compare_${SLURM_ARRAY_JOB_ID}_${ROOT}_${TAG}.log
    if [ -f $RUN_DIR/summary/eval.npz ]; then
        echo "$ROOT/$TAG already finished, skipping"
        return
    fi
    echo "start $ROOT/$TAG  :  $OVR  (log $LOG)"
    {
        echo "========================================"
        echo "$ROOT/$TAG  :  $OVR"
        echo "========================================"
        local T0=$(date +%s)
        conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
            n_events=$N_EVENTS \
            seed=$SEED \
            run_name=$ROOT/$TAG \
            data.path=$DATA \
            save_plots=false \
            $OVR
        local ELAPSED=$(( $(date +%s) - T0 ))
        echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events, 2 runs sharing the GPU)" > $RUN_DIR/wall_time.txt
        printf "%s done in %dh %02dm %02ds  (%.1f s/event incl. model load)\n\n" \
            $ROOT/$TAG \
            $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
            $(echo "$ELAPSED / $N_EVENTS" | bc -l)
        # Re-score final images with Sinkhorn EMD as well as SW (summary/eval.npz)
        conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py --eval $RUN_DIR
    } > $LOG 2>&1
    echo "end   $ROOT/$TAG  ($(tail -n 1 $LOG))"
}

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name,compute_mode --format=csv,noheader 2>/dev/null)"
echo "task $SLURM_ARRAY_TASK_ID: $ROOT ($N_EVENTS events, $DATA), runs ${TAGS[*]}"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > $LOG_DIR/gpu_util_dual_threshold_compare_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv &
SMI_PID=$!

for k in "${!TAGS[@]}"; do
    run_one "${TAGS[$k]}" "${OVERRIDES[$k]}" &
    sleep 60   # stagger LDM loads (host RAM spike)
done
wait $(jobs -p | grep -v "^$SMI_PID$")
kill $SMI_PID 2>/dev/null

# The other task of this study may still be running: compare only once all 4 runs are scored
for TAG in emd_old emd_new sw_old sw_new; do
    if [ ! -f studies/results/$ROOT/$TAG/summary/eval.npz ]; then
        echo "$ROOT/$TAG not finished yet, leaving the comparison to the other task"
        echo "task $SLURM_ARRAY_TASK_ID finished"
        exit 0
    fi
done
conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py \
    studies/results/$ROOT --baseline sw_old
echo "task $SLURM_ARRAY_TASK_ID finished"
