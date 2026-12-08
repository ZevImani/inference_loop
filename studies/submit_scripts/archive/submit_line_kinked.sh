#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-06:00
#SBATCH -p gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_line_kinked_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2

# Line-kinked renoise sweep (formerly _default / _lo / _hi, run in parallel):
#   task 0 : default config          -> studies/results/line_kinked_default/          (~3 h)
#   task 1 : renoise.frac 0.1 - 0.5  -> studies/results/line_kinked_renoise_<NNN>/
#   task 2 : renoise.frac 0.6 - 1.0  -> studies/results/line_kinked_renoise_<NNN>/

cd /n/home11/zimani/inference_loop

N_EVENTS=64
N_ITER=40

case $SLURM_ARRAY_TASK_ID in
    0) RENOISES=(default) ;;
    1) RENOISES=(0.1 0.2 0.3 0.4 0.5) ;;
    2) RENOISES=(0.6 0.7 0.8 0.9 1.0) ;;
esac

for RENOISE in "${RENOISES[@]}"; do
    if [ $RENOISE = default ]; then
        RUN_NAME="line_kinked_default"
        OVERRIDES=""
    else
        RUN_NAME="line_kinked_renoise_$(echo $RENOISE | tr -d '.')"
        OVERRIDES="inference.renoise.frac=$RENOISE"
    fi

    echo "========================================"
    echo "renoise = $RENOISE  →  $RUN_NAME"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c kinked \
        n_events=$N_EVENTS \
        inference.n_iterations=$N_ITER \
        run_name=$RUN_NAME \
        $OVERRIDES

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    printf "renoise=%s done in %dh %02dm %02ds\n\n" \
        $RENOISE \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
done
