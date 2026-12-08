#!/bin/bash
#SBATCH -c 1
#SBATCH -t 1-01:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_kinked64_renoise_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1

# kinked64 renoise sweep (10 runs x 2.5 h per task; formerly _const / _lr, run in parallel).
#   task 0, const_<NN> : constant schedule, renoise.frac = 0.1 ... 1.0. Every step restarts DDIM
#                        from the previous best image noised to frac * T_max.
#   task 1, default    : configs/inference/default.yaml untouched (renoise.frac=0, i.e. no renoising)
#           lr_<NN>    : renoise.frac = 0.2 ... 1.0, renoise.min = 0.1. The renoise fraction follows
#                        the cosine LR schedule, rescaled so that
#                          lr = lr      (0.1,   first step) -> frac
#                          lr = lr_min  (0.001, floor)      -> renoise.min
#                        frac=0.1 is skipped because with min=0.1 it equals const_01.
# Runs land in studies/results/kinked64_renoise/<TAG>/ (NN = frac * 10).

cd /n/home11/zimani/inference_loop

DATA=/n/home11/zimani/inference_loop/datasets/kinked_tracks/kinked_tracks_top64.npz
N_EVENTS=64
SEED=0
RENOISE_MIN=0.1

case $SLURM_ARRAY_TASK_ID in
    0) TAGS=(); OVERRIDES=()
       for FRAC in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
           TAGS+=($(printf "const_%02d" $(echo "$FRAC * 10 / 1" | bc)))
           OVERRIDES+=("inference.renoise.frac=$FRAC inference.renoise.schedule=constant")
       done ;;
    1) TAGS=(default); OVERRIDES=("")
       for FRAC in 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
           TAGS+=($(printf "lr_%02d" $(echo "$FRAC * 10 / 1" | bc)))
           OVERRIDES+=("inference.renoise.frac=$FRAC inference.renoise.schedule=lr inference.renoise.min=$RENOISE_MIN")
       done ;;
esac

for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}

    echo "========================================"
    echo "$TAG  :  ${OVERRIDES[$i]:-(defaults)}"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c kinked \
        data.path=$DATA \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=kinked64_renoise/$TAG \
        ${OVERRIDES[$i]}

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    printf "%s done in %dh %02dm %02ds\n\n" \
        $TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
done
