# Shared code for the renoise studies. Sourced, not submitted:
#   archive/submit_min_steps512.sh  submit_val512_renoise_sweep.sh  submit_kinked512_renoise_sweep.sh
#   submit_dual_val256_renoise_sweep.sh  (and start_mps / stop_mps for submit_renoise_mps_benchmark.sh)
#
# A study script sets NAME (= its #SBATCH -J), N_EVENTS and SEED; sets STUDY / DATA and adds runs with
# add_sweep / add_renoise_run / add_run (each run keeps the STUDY and DATA set when it was added, so
# one queue can mix datasets); adds plot commands to PLOT_CMDS; then calls run_sweep. Each array task
# gets one A100 and keeps RUNS_PER_GPU runs going on it (default: one per allocated CPU, so -c sets
# it), one CPU core each.
#
# Work queue: every task walks the same run list in order (most expensive first) and claims a run by
# mkdir-ing studies/results/.claims/<NAME>_<array job id>/<root>__<tag>; mkdir is atomic, so each run
# goes to exactly one slot. A slot that finishes takes the next unclaimed run, so no slot idles while
# runs are left, and the array size is just how many GPUs to use at once. With fewer GPUs free than
# array tasks (e.g. sbatch --array=0-2%2), the later tasks start as the first ones end and pick up
# whatever is left; a task that starts after the list is used up exits within a minute.
#   - A finished run (summary/eval.npz) is skipped, so a timed-out or crashed study is finished by
#     resubmitting the same script. A run in progress when its task dies restarts from scratch
#     (run_study.py does not resume within a run).
#   - A slot only starts a run if the task has more than 1.1x its longest finished run left.
#   - Claims are per submission, so a task exits if another array job with the same job name is
#     queued or running.
#
# min_steps: MIN_STEPS (default 2, the configs/inference/default.yaml value) is passed to every renoise
# run. A run whose fraction never drops below `end` uses max(min_steps, BASE_STEPS(frac)) DDIM steps,
# so any min_steps <= BASE_STEPS(end) gives exactly the min_steps-2 run. Each run is therefore filed
# under the min_steps it actually depends on (canon_ms): <root>/ for 2, <root>_msN/ otherwise, and
# linked into the <root>_msN/ folder of every min_steps it is requested at. Runs are never repeated
# across min_steps values or studies (submit_min_steps512.sh files its runs the same way).
#
# Disk: a 512-event run writes 3584 small files that take 132 MB of the home quota (Isilon block
# overhead; the data is ~18 MB), and home had 24 GB free on 2026-11-02. So once a run is re-scored,
# PACK_EVENTS=1 (default) packs its events/ into events.tar.gz (~0.6 MB) and deletes the folder.
# summary/ is untouched, so the plot scripts and compare_options.py work as before; only
# --plot_only's example-event panel needs the folder back: tar -xzf events.tar.gz
#
# USE_MPS=1 (sbatch --export=ALL,USE_MPS=1 ...) starts a CUDA MPS daemon for the task, so the runs'
# kernels can overlap on the GPU instead of taking turns. Check submit_renoise_mps_benchmark.sh first.
# Without MPS the GPU is already ~95% busy at 4 single / 2 dual runs, so more runs per GPU gain little.

RESULTS=studies/results
LOG_DIR=studies/logs
STAGGER=60   # s between run starts on one GPU: an LDM load briefly takes 3.1 GB of host RAM
FRACS=(1.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
# Scaled gradient DDIM steps at each of FRACS with min_steps 2 (ddim_steps_gradient 10, T_max 999;
# protoninfer.optimize._renoise_ddim_steps, matches the val512_renoise_window logs)
BASE_STEPS=(10 10 9 8 7 6 5 4 3 2)
MIN_STEPS=${MIN_STEPS:-2}
RUNS_PER_GPU=${RUNS_PER_GPU:-${SLURM_CPUS_PER_TASK:-4}}
USE_MPS=${USE_MPS:-0}
PACK_EVENTS=${PACK_EVENTS:-1}
MPS_ON=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per run

ROOTS=(); TAGS=(); OVERRIDES=(); STUDIES=(); DATAS=()
LINKS=()       # "<link root>/<name> <target root>/<tag>"
PLOT_CMDS=()   # python commands for the CPU plot job
declare -A QUEUED

add_run() {   # $1 = results root, $2 = tag, $3 = overrides; uses the current STUDY / DATA
    [ -n "${QUEUED[$1/$2]}" ] && return 0
    QUEUED[$1/$2]=1
    ROOTS+=("$1"); TAGS+=("$2"); OVERRIDES+=("$3"); STUDIES+=("$STUDY"); DATAS+=("$DATA")
}

add_link() {  # $1 = link root, $2 = link name, $3 = target root, $4 = target tag
    LINKS+=("$1/$2 $3/$4")
}

frac_tag() {  # $1 = start, $2 = end -> sSS_eEE
    printf "s%02d_e%02d" $(echo "$1 * 10 / 1" | bc) $(echo "$2 * 10 / 1" | bc)
}

base_steps() {   # $1 = fraction from FRACS -> DDIM steps at min_steps 2
    local i
    for i in "${!FRACS[@]}"; do
        [ "${FRACS[$i]}" = "$1" ] && { echo ${BASE_STEPS[$i]}; return; }
    done
}

canon_ms() {  # $1 = end fraction, $2 = min_steps -> the min_steps the run's results depend on
    local B=$(base_steps $1)
    if (( $2 <= B )); then echo 2; elif (( $2 >= 10 )); then echo 10; else echo $2; fi
}

ms_root() {   # $1 = root, $2 = min_steps -> <root> for 2 (the default), <root>_msN otherwise
    if (( $2 == 2 )); then echo $1; else echo ${1}_ms$2; fi
}

# One renoise run at min_steps $5, filed under its canonical min_steps and linked into the
# min_steps-$5 folder when that differs.
add_renoise_run() {   # $1 = root (min_steps-2 name), $2 = schedule, $3 = start, $4 = end, $5 = min_steps
    local C=$(canon_ms $4 $5) T=$(frac_tag $3 $4)
    add_run $(ms_root $1 $C) $T \
        "inference.renoise.schedule=$2 inference.renoise.frac=$3 inference.renoise.min=$4 inference.renoise.min_steps=$C"
    [ $C = $5 ] || add_link $(ms_root $1 $5) $T $(ms_root $1 $C) $T
}

# Full start x end grid for the current STUDY / DATA at MIN_STEPS, start/end in {0.1, ..., 1.0}:
#   <window>[_msN]/  step schedule (end < start), constant renoising (start == end), norenoise
#   <lr>[_msN]/      lr schedule (end < start), with the constant runs and norenoise linked in
# Order: norenoise, then start descending, end descending, lr before step (~most expensive first).
add_sweep() {   # $1 = window root, $2 = lr root (min_steps-2 names)
    local S E T W=$(ms_root $1 $MIN_STEPS) L=$(ms_root $2 $MIN_STEPS)
    add_run $1 norenoise "inference.renoise.frac=0"   # no renoising, so min_steps does not apply
    [ $W = $1 ] || add_link $W norenoise $1 norenoise
    add_link $L norenoise $1 norenoise
    for S in "${FRACS[@]}"; do
        for E in "${FRACS[@]}"; do
            (( $(echo "$E <= $S" | bc) )) || continue
            T=$(frac_tag $S $E)
            if [ $S = $E ]; then
                add_renoise_run $1 constant $S $E $MIN_STEPS
                add_link $L $T $W $T
            else
                add_renoise_run $2 lr $S $E $MIN_STEPS
                add_renoise_run $1 step $S $E $MIN_STEPS
            fi
        done
    done
    PLOT_CMDS+=("studies/study_scripts/plot_renoise_window.py $RESULTS/$W"
                "studies/study_scripts/plot_renoise_window.py $RESULTS/$L")
}

# Links dangle until their target runs finish; the plot scripts skip unfinished runs.
make_links() {
    local LK SRC DST
    for LK in "${LINKS[@]}"; do
        SRC=${LK% *}; DST=${LK#* }
        mkdir -p $RESULTS/${SRC%/*}
        [ -L $RESULTS/$SRC ] || [ -e $RESULTS/$SRC ] || ln -s ../$DST $RESULTS/$SRC 2>/dev/null
    done
}

run_one() {   # $1 = index into the run list
    local ROOT=${ROOTS[$1]} TAG=${TAGS[$1]} OVR=${OVERRIDES[$1]} RUN_STUDY=${STUDIES[$1]} RUN_DATA=${DATAS[$1]}
    local RUN_DIR=$RESULTS/$ROOT/$TAG
    local LOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_${ROOT}_${TAG}.log
    echo "$(date '+%m-%d %H:%M') start $ROOT/$TAG  :  $OVR  (log $LOG)"
    run_body > $LOG 2>&1
    echo "$(date '+%m-%d %H:%M') end   $ROOT/$TAG  ($(grep -m 1 -E ' done in |FAILED' $LOG || echo "killed? see $LOG"))"
}

run_body() {   # inference + re-score + pack for run_one's run
    echo "========================================"
    echo "$ROOT/$TAG  :  -c $RUN_STUDY  $OVR"
    echo "host $(hostname)  task $SLURM_ARRAY_TASK_ID  $RUNS_PER_GPU runs per GPU  MPS=$MPS_ON"
    echo "========================================"
    local T0=$(date +%s)
    if ! conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $RUN_STUDY \
        data.path=$RUN_DATA \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=$ROOT/$TAG \
        save_plots=false \
        $OVR; then
        echo "$ROOT/$TAG FAILED: run_study.py exited non-zero"
        return 1   # the slot moves on; the next submission retries the run
    fi
    local ELAPSED=$(( $(date +%s) - T0 ))
    echo $ELAPSED >> $TASK_TIMES
    echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events, $RUNS_PER_GPU runs per GPU, MPS=$MPS_ON)" \
        > $RUN_DIR/wall_time.txt
    printf "%s done in %dh %02dm %02ds  (%.1f s/event incl. model load)\n\n" \
        $ROOT/$TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
        $(echo "$ELAPSED / $N_EVENTS" | bc -l)
    # Re-score final images with Sinkhorn EMD as well as SW (summary/eval.npz)
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py --eval $RUN_DIR
    if (( PACK_EVENTS )) && [ -f $RUN_DIR/summary/eval.npz ]; then
        tar -czf $RUN_DIR/events.tar.gz -C $RUN_DIR events && rm -rf $RUN_DIR/events \
            && echo "packed events/ -> $RUN_DIR/events.tar.gz"
    fi
}

worker() {   # $1 = slot number
    local k LEFT LONGEST
    for (( k = 0; k < ${#TAGS[@]}; k++ )); do
        [ -f $RESULTS/${ROOTS[$k]}/${TAGS[$k]}/summary/eval.npz ] && continue
        LEFT=$(( END_TIME - $(date +%s) ))
        LONGEST=$(sort -n $TASK_TIMES 2>/dev/null | tail -n 1)
        if (( ${LONGEST:-0} > 0 && LEFT < LONGEST * 11 / 10 )); then
            echo "slot $1: $(( LEFT / 60 )) min left < 1.1 x longest run ($(( LONGEST / 60 )) min), not starting more"
            return
        fi
        mkdir $CLAIM_DIR/${ROOTS[$k]}__${TAGS[$k]} 2>/dev/null || continue
        flock $GATE sleep $STAGGER   # one run start at a time per GPU
        run_one $k
    done
    echo "slot $1: run list used up"
}

job_end_time() {   # epoch s; far future if Slurm doesn't say (disables the time check)
    local END=${SLURM_JOB_END_TIME:-}
    if [ -z "$END" ]; then
        local E=$(squeue -h -j $SLURM_JOB_ID -o %e 2>/dev/null)
        [ -n "$E" ] && END=$(date -d "$E" +%s 2>/dev/null)
    fi
    echo ${END:-$(( $(date +%s) + 365 * 86400 ))}
}

start_mps() {
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
    mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
    if nvidia-cuda-mps-control -d; then
        MPS_ON=1
        echo "MPS daemon started (pipe $CUDA_MPS_PIPE_DIRECTORY)"
    else
        echo "WARNING: MPS daemon did not start, running without MPS"
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
}

stop_mps() {
    (( MPS_ON )) || return 0
    echo quit | nvidia-cuda-mps-control
    sleep 2
    echo "MPS control log (tail):"; tail -n 5 $CUDA_MPS_LOG_DIRECTORY/control.log 2>/dev/null
    rm -rf $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    MPS_ON=0
}

n_finished() {
    local k n=0
    for (( k = 0; k < ${#TAGS[@]}; k++ )); do
        [ -f $RESULTS/${ROOTS[$k]}/${TAGS[$k]}/summary/eval.npz ] && n=$(( n + 1 ))
    done
    echo $n
}

run_sweep() {
    local OTHER=$(squeue -h -u $USER -n $SLURM_JOB_NAME -o %F 2>/dev/null | sort -u | grep -vx "$SLURM_ARRAY_JOB_ID")
    if [ -n "$OTHER" ]; then
        echo "another submission of $SLURM_JOB_NAME (job $OTHER) is queued or running; exiting"
        exit 0
    fi

    CLAIM_DIR=$RESULTS/.claims/${NAME}_${SLURM_ARRAY_JOB_ID}
    TASK_TIMES=/tmp/${NAME}_${SLURM_JOB_ID}.times
    GATE=/tmp/${NAME}_${SLURM_JOB_ID}.gate
    END_TIME=$(job_end_time)
    mkdir -p $CLAIM_DIR
    : > $TASK_TIMES
    make_links

    echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name,compute_mode --format=csv,noheader 2>/dev/null)"
    echo "task $SLURM_ARRAY_TASK_ID: ${#TAGS[@]} runs in the list, $(n_finished) finished," \
         "$RUNS_PER_GPU slots, MIN_STEPS=$MIN_STEPS, USE_MPS=$USE_MPS, job ends $(date -d @$END_TIME '+%m-%d %H:%M')"

    # Task 0 queues one CPU job that runs PLOT_CMDS once all array tasks have ended (afterany, so it
    # still plots whatever finished if some tasks time out). Plotting val512_renoise_window took 1.5 min.
    if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ] && (( ${#PLOT_CMDS[@]} )); then
        local P CMD="cd $PWD"
        for P in "${PLOT_CMDS[@]}"; do
            CMD+="; conda run --no-capture-output -n ldm python3 -u $P"
        done
        sbatch --dependency=afterany:$SLURM_ARRAY_JOB_ID -p test -c 1 --mem=2G -t 0-00:10 \
            -J plot_$NAME -o $LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_plot.log \
            --mail-type=END,FAIL --mail-user=Zeviel.Imani@tufts.edu --wrap "$CMD"
    fi

    # GPU utilization / memory every 30 s, to check the packing
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
        > $LOG_DIR/gpu_util_${NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv &
    local SMI_PID=$!

    (( USE_MPS )) && start_mps

    local s PIDS=()
    for (( s = 0; s < RUNS_PER_GPU; s++ )); do
        worker $s &
        PIDS+=($!)
    done
    wait ${PIDS[@]}

    stop_mps
    kill $SMI_PID 2>/dev/null
    rm -f $TASK_TIMES $GATE
    echo "task $SLURM_ARRAY_TASK_ID finished: $(n_finished) of ${#TAGS[@]} runs done" \
         "(any others are running in other tasks, or need a resubmission)"
}
