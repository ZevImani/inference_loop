#!/bin/bash
#SBATCH -c 4
#SBATCH -t 0-02:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=8G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_threshold_compare_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Early-stop threshold study: old vs new min_distance defaults, for both losses.
# New defaults (protoninfer/losses.py) are the loosest best-of-batch cuts that pass < 1 % of
# momenta off by >= 5 % of |p| (ROC δ <= 1 % vs δ >= 5 %,
# paper_plots/compare_losses/slicedW_vs_emd/threshold/sw_threshold.py --offsets pct):
#   sw_old   loss=sw   min_distance 0.14     (previous default)
#   sw_new   loss=sw   min_distance 0.064    (new default, min_distance null)
#   emd_old  loss=emd  min_distance 0.056    (previous default)
#   emd_new  loss=emd  min_distance 0.0165   (new default, min_distance null)
# Everything else is the current configs/inference/default.yaml (step renoise 1 -> 0.1, scaled DDIM).
#   task 0 : val128   -> studies/results/val128_threshold/<TAG>/
#   task 1 : kinked64 -> studies/results/kinked64_threshold/<TAG>/
# Same seed and events as the renoise-window studies, so sw_old matches their s10_e01 setup.
#
# GPU packing: each task runs its 4 runs concurrently on one GPU, one CPU core each (-c 4); in
# val512_renoise_window 4 packed runs took 21.4 s/event vs 19.0 alone (val128_renoise_window/s10_e01).
# Time: the stricter thresholds rarely stop early, so assume all 39 steps. SW ~0.4-0.8 s/step
# (kinked64 s10_e01: 24 s/event) -> sw runs <= ~1 h on val128. Sinkhorn EMD adds ~1.2 s/step
# (paper_plots/timing_tests) -> ~65 s/event worst case; -t 2.5h (val512_renoise_window used 2.9-4.1 h of
# its 8 h limit, so these worst-case estimates run ~2x high).
# --mem: 4 packed runs in val512_renoise_window (job 55479972) peaked at MaxRSS 6.5-7.9 GiB -> 8G,
# with little headroom; if a task is OOM-killed, resubmit it with --mem=10G. GPU ~4 x 10 GB.
#
# A finished run (summary/eval.npz) is skipped, so a timed-out task can simply be resubmitted:
#   sbatch --array=<task> studies/submit_scripts/submit_threshold_compare.sh
# Per-run logs: studies/logs/log_threshold_compare_<jobid>_<ROOT>_<TAG>.log
# When its 4 runs end, each task writes <ROOT>/comparison.txt and plot_*.png (timing relative to sw_old).
# To re-plot by hand (CPU, fine on a login node):
#   python studies/study_scripts/compare_options.py studies/results/val128_threshold --baseline sw_old

cd /n/home11/zimani/inference_loop

SEED=0
LOG_DIR=studies/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per run

case $SLURM_ARRAY_TASK_ID in
    0) STUDY=val;    N_EVENTS=128; ROOT=val128_threshold ;;
    1) STUDY=kinked; N_EVENTS=64;  ROOT=kinked64_threshold ;;
esac

TAGS=(emd_old emd_new sw_old sw_new)          # slowest (EMD) first
OVERRIDES=("inference.loss.name=emd inference.min_distance=0.056"
           "inference.loss.name=emd inference.min_distance=null"
           "inference.loss.name=sw inference.min_distance=0.14"
           "inference.loss.name=sw inference.min_distance=null")

run_one() {   # $1 = tag, $2 = overrides
    local TAG=$1 OVR=$2
    local RUN_DIR=studies/results/$ROOT/$TAG
    local LOG=$LOG_DIR/log_threshold_compare_${SLURM_ARRAY_JOB_ID}_${ROOT}_${TAG}.log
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
            save_plots=false \
            $OVR
        local ELAPSED=$(( $(date +%s) - T0 ))
        echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events, 4 runs sharing the GPU)" > $RUN_DIR/wall_time.txt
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
echo "task $SLURM_ARRAY_TASK_ID: $ROOT ($N_EVENTS events), runs ${TAGS[*]}"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > $LOG_DIR/gpu_util_threshold_compare_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv &
SMI_PID=$!

for k in "${!TAGS[@]}"; do
    run_one "${TAGS[$k]}" "${OVERRIDES[$k]}" &
    sleep 60   # stagger LDM loads (host RAM spike)
done
wait $(jobs -p | grep -v "^$SMI_PID$")
kill $SMI_PID 2>/dev/null

conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py \
    studies/results/$ROOT --baseline sw_old
echo "task $SLURM_ARRAY_TASK_ID finished"
