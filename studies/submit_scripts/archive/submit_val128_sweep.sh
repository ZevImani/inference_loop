#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-12:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val128_sweep_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-3

# val128 hyperparameter sweep. One setting changed at a time from the defaults, no renoising,
# same seed and 128 events. One array task per group of runs (formerly parts A-D, run in parallel):
#   0 (A, ~9 h)  : default, newton_pz, lr0p05
#   1 (B, ~12 h) : sgd, reparam_pmag, unbal_emd, lr0p3
#   2 (C, ~7 h)  : how much the initial guess drives the result: hull guess jitter
#   3 (D, ~10 h) : the same, with a scaled-down or random initial guess
# Tasks 2-3 perturb the hull guess (inference.init.*); compare against val128_sweep/default.
# Each run lands in studies/results/val128_sweep/<TAG>/

cd /n/home11/zimani/inference_loop

N_EVENTS=128
SEED=0

case $SLURM_ARRAY_TASK_ID in
    0) TAGS=(default newton_pz lr0p05)
       OVERRIDES=(
           ""
           "inference.optimizer.newton_pz=true"
           "inference.optimizer.lr=0.05"
       ) ;;
    1) TAGS=(sgd reparam_pmag unbal_emd lr0p3)
       OVERRIDES=(
           "inference.optimizer.name=SGD"
           "inference.optimizer.reparam_pmag=true"
           "inference.loss.name=unbal_emd"
           "inference.optimizer.lr=0.3"
       ) ;;
    2) TAGS=(init_jitter_mild init_jitter_strong)
       OVERRIDES=(
           "inference.init.pmag_jitter=0.1 inference.init.angle_jitter_deg=10"
           "inference.init.pmag_jitter=0.25 inference.init.angle_jitter_deg=30"
       ) ;;
    3) TAGS=(init_pmag0p8 init_random)
       OVERRIDES=(
           "inference.init.pmag_scale=0.8 inference.init.angle_jitter_deg=15"
           "inference.init.method=random inference.init.random_pmin=250 inference.init.random_pmax=500"
       ) ;;
esac

for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}

    echo "========================================"
    echo "$TAG  :  ${OVERRIDES[$i]:-(defaults)}"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c val \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=val128_sweep/$TAG \
        inference.renoise.frac=0.0 \
        ${OVERRIDES[$i]}

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    printf "%s done in %dh %02dm %02ds\n\n" \
        $TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
done
