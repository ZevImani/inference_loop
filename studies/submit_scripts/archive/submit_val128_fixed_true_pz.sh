#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-06:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val128_fixed_true_pz_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# val128 diagnostic: is the px/py S-curve caused by the wrong pz?
#   fixed_true_pz : start at the true pz and never update it; only px, py are optimised.
#                   If the S-curve is pz -> pT compensation it should disappear here.
#   true_pz_init  : start at the true pz but let it move. Tests whether truth is a
#                   minimum of the xy-only loss or whether pz drifts back toward 0.
# Same defaults, seed and 128 events as the val128 sweep, so compare with
# studies/results/val128_sweep/default/.

cd /n/home11/zimani/inference_loop

N_EVENTS=128
SEED=0

TAGS=(fixed_true_pz true_pz_init)
OVERRIDES=(
    "inference.init.truth_pz=true inference.optimizer.fix_pz=true"
    "inference.init.truth_pz=true"
)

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
