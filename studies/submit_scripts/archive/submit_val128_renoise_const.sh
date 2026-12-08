#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-06:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val128_renoise_const_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# val128 renoise sweep, constant schedule: renoise.frac = 0.2, 0.3, 0.4 (3 runs).
# Every step restarts DDIM from the previous best image noised to frac * T_max.
# Same seed and 128 events as val128_sweep; compare against val128_sweep/default
# (no renoising). Each run lands in studies/results/val128_sweep/renoise_const_<NN>/
# (NN = frac * 10).

cd /n/home11/zimani/inference_loop

N_EVENTS=128
SEED=0

for FRAC in 0.2 0.3 0.4; do
    TAG=$(printf "renoise_const_%02d" $(echo "$FRAC * 10 / 1" | bc))

    echo "========================================"
    echo "$TAG  :  renoise.frac=$FRAC schedule=constant"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c val \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=val128_sweep/$TAG \
        inference.renoise.frac=$FRAC \
        inference.renoise.schedule=constant

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    printf "%s done in %dh %02dm %02ds\n\n" \
        $TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
done
