#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-20:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_kinked64_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1

# dual_kinked64 (xy + xz fit) renoise sweep, constant schedule (~4 h per run: two generator
# passes per step). Split over two array tasks (formerly parts _a / _b, run in parallel):
#   task 0 : default + const_01 ... const_05   (6 runs)
#   task 1 : const_06 ... const_10             (5 runs)
#   default  : configs/inference/default.yaml untouched (renoise.frac=0, no renoising)
#   const_NN : every step restarts DDIM from the previous best xy / xz images noised
#              to frac * T_max (NN = frac * 10)
# Task 0 hit the 20 h limit during const_05 (job 50701263); submit_dual_kinked64_renoise_a_resume05.sh
# finished it. Runs land in studies/results/dual_kinked64_renoise/<TAG>/

cd /n/home11/zimani/inference_loop

N_EVENTS=64
SEED=0

case $SLURM_ARRAY_TASK_ID in
    0) TAGS=(default); OVERRIDES=(""); FRACS="0.1 0.2 0.3 0.4 0.5" ;;
    1) TAGS=();        OVERRIDES=();   FRACS="0.6 0.7 0.8 0.9 1.0" ;;
esac
for FRAC in $FRACS; do
    TAGS+=($(printf "const_%02d" $(echo "$FRAC * 10 / 1" | bc)))
    OVERRIDES+=("inference.renoise.frac=$FRAC inference.renoise.schedule=constant")
done

for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}

    echo "========================================"
    echo "$TAG  :  ${OVERRIDES[$i]:-(defaults)}"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c dual_kinked \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=dual_kinked64_renoise/$TAG \
        ${OVERRIDES[$i]}

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    printf "%s done in %dh %02dm %02ds\n\n" \
        $TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
done
