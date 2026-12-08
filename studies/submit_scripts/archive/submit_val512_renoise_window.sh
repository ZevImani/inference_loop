#!/bin/bash
#SBATCH -c 4
#SBATCH -t 0-08:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=16G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val512_renoise_window_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-13%8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# val512 renoise-window study: higher-stats rerun of submit_val128_renoise_window.sh on 512 val events
# over the full start x end grid. Step renoise schedule
#   frac = end + (start - end) * clip(|Δp| / 50 MeV, 0, 1)
# with |Δp| the size of the last optimizer update. Everything else is the current
# configs/inference/default.yaml (sw loss, min_distance null -> 0.14, scaled DDIM steps, min 2).
#   runs 0-54 : start, end in {0.1, ..., 1.0} with end <= start (55 runs, tag sSS_eEE, SS/EE = x10)
#               start == end is a constant schedule; s10_e01 is the current default
#   run 55    : norenoise (renoise.frac=0), same loss/threshold, as the reference
#
# GPU packing: one run alone used ~31% of an A100 and ~10 GB of its 80 GB (job 54944327), with its
# single CPU core at 93% -- the per-step loop is launch/CPU-bound, not GPU-bound. So each array task
# runs RUNS_PER_TASK=4 runs concurrently on one GPU, one CPU core each (-c 4): 56 runs -> 14 tasks.
# Runs are ordered by start (desc), so each task groups runs of similar speed.
# Per-event plots are off (save_plots=false): they cost ~6 s/event of CPU on top of 6-16 s inference.
#
# Time: val128 inference took 6-16 s/event alone (norenoise slowest at 15.9, start 1.0 ~13), i.e.
# <= ~2.3 h for 512 events alone. Four runs sharing a GPU are slower each -- assume up to ~2-3x -> -t 8h.
# Check gpu_util_<task>.csv and the per-run wall_time.txt after the first tasks finish and
# raise RUNS_PER_TASK (GPU < ~80%) or -t accordingly.
# --mem: host RSS peaks at 3.1 GB per run while loading the LDM, ~2.2 GB during inference; runs are
# started 60 s apart so the load spikes don't overlap -> 4 x 3.1 GB worst case < 16G. GPU ~4 x 9.8 GB.
#
# Runs land in studies/results/val512_renoise_window/<TAG>/; a finished run is skipped, so the
# array can simply be resubmitted after a timeout. Per-run logs:
#   studies/logs/log_val512_renoise_window_<jobid>_<TAG>.log
# Array task 0 submits a small CPU job (test partition) that runs once all array tasks have ended
# (afterany, so it still plots whatever finished if some tasks time out); log:
#   studies/logs/log_val512_renoise_window_<jobid>_plot.log
# Plots land in studies/results/val512_renoise_window/. To re-plot by hand (CPU, fine on a login node):
#   python studies/study_scripts/plot_renoise_window.py studies/results/val512_renoise_window

cd /n/home11/zimani/inference_loop

STUDY=val
N_EVENTS=512
SEED=0
ROOT=val512_renoise_window
RUNS_PER_TASK=4
FRACS=(1.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
LOG_DIR=studies/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per run

# Run list: start descending, end ascending up to start, then norenoise
TAGS=(); ALL_OVERRIDES=()
for START_FRAC in "${FRACS[@]}"; do
    for END_FRAC in $(printf "%s\n" "${FRACS[@]}" | sort -n); do
        if (( $(echo "$END_FRAC <= $START_FRAC" | bc) )); then
            TAGS+=($(printf "s%02d_e%02d" $(echo "$START_FRAC * 10 / 1" | bc) $(echo "$END_FRAC * 10 / 1" | bc)))
            ALL_OVERRIDES+=("inference.renoise.schedule=step inference.renoise.frac=$START_FRAC inference.renoise.min=$END_FRAC")
        fi
    done
done
TAGS+=(norenoise)
ALL_OVERRIDES+=("inference.renoise.frac=0")

run_one() {   # $1 = tag, $2 = overrides
    local TAG=$1 OVERRIDES=$2
    local RUN_DIR=studies/results/$ROOT/$TAG
    local LOG=$LOG_DIR/log_${ROOT}_${SLURM_ARRAY_JOB_ID}_${TAG}.log
    if [ -f $RUN_DIR/summary/eval.npz ]; then
        echo "$ROOT/$TAG already finished, skipping"
        return
    fi
    echo "start $ROOT/$TAG  :  $OVERRIDES  (log $LOG)"
    {
        echo "========================================"
        echo "$ROOT/$TAG  :  $OVERRIDES"
        echo "========================================"
        local T0=$(date +%s)
        conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
            n_events=$N_EVENTS \
            seed=$SEED \
            run_name=$ROOT/$TAG \
            save_plots=false \
            $OVERRIDES
        local ELAPSED=$(( $(date +%s) - T0 ))
        echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events, $RUNS_PER_TASK runs sharing the GPU)" > $RUN_DIR/wall_time.txt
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
echo "${#TAGS[@]} runs total, task $SLURM_ARRAY_TASK_ID runs $RUNS_PER_TASK of them"

# Task 0 queues one CPU job that plots the whole study once every array task has ended
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    sbatch --dependency=afterany:$SLURM_ARRAY_JOB_ID -p test -c 1 --mem=4G -t 0-00:15 \
        -J plot_$ROOT -o $LOG_DIR/log_${ROOT}_${SLURM_ARRAY_JOB_ID}_plot.log \
        --mail-type=END,FAIL --mail-user=Zeviel.Imani@tufts.edu \
        --wrap "cd /n/home11/zimani/inference_loop && conda run --no-capture-output -n ldm python3 -u studies/study_scripts/plot_renoise_window.py studies/results/$ROOT"
fi

# GPU utilization / memory every 30 s, to check the packing
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > $LOG_DIR/gpu_util_${ROOT}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv &
SMI_PID=$!

FIRST=$(( SLURM_ARRAY_TASK_ID * RUNS_PER_TASK ))
for (( k = FIRST; k < FIRST + RUNS_PER_TASK && k < ${#TAGS[@]}; k++ )); do
    run_one "${TAGS[$k]}" "${ALL_OVERRIDES[$k]}" &
    sleep 60   # stagger LDM loads (host RAM spike)
done
wait $(jobs -p | grep -v "^$SMI_PID$")
kill $SMI_PID 2>/dev/null
echo "task $SLURM_ARRAY_TASK_ID finished"
