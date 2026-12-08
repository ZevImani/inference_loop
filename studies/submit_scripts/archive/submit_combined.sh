#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-03:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_combined_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Combined options run, follow-up to submit_options.sh (formerly submit_val128_combined.sh /
# submit_kinked64_combined.sh). Stacks three of the options studied there:
#   sliced Wasserstein loss (early stop at SW < 0.20, as in the sw run)
#   + step renoise starting at 1.0: frac = 0.1 + 0.9 * clip(|Δp| / 50 MeV, 0, 1), with |Δp| from the
#     last optimizer update, so full noise (fresh sample) while the optimizer takes big steps,
#     decaying towards 0.1 as its steps shrink
#   + DDIM steps scaled with the renoise level (10 at frac 1.0, down to 2 at frac 0.1)
#   task 0 : val128   -> studies/results/val128_options/<TAG>/   (sw run alone took 48 min)
#   task 1 : kinked64 -> studies/results/kinked64_options/<TAG>/ (sw run alone, which hit the step cap
#            on almost every event, took 61 min)
# Same seed and events as the options study; lands as one more run in its root, so comparison.txt and
# the histograms put it next to the 5 single-option runs. Skipped if summary/eval.npz already exists.

cd /n/home11/zimani/inference_loop

SEED=0
case $SLURM_ARRAY_TASK_ID in
    0) STUDY=val;    N_EVENTS=128; ROOT=val128_options ;;
    1) STUDY=kinked; N_EVENTS=64;  ROOT=kinked64_options ;;
esac
TAG=sw_renoise_step1_scaled
OVERRIDES="inference.loss.name=sw inference.min_distance=0.20 \
inference.renoise.frac=1.0 inference.renoise.schedule=step inference.renoise.min=0.1 inference.renoise.step_ref=50 \
inference.renoise.scale_steps=true inference.renoise.min_steps=2"
RUN_DIR=studies/results/$ROOT/$TAG

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

if [ -f $RUN_DIR/summary/eval.npz ]; then
    echo "$ROOT/$TAG already finished, skipping"
    exit 0
fi

echo "========================================"
echo "$ROOT/$TAG  :  $OVERRIDES"
echo "========================================"

START=$(date +%s)

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
    n_events=$N_EVENTS \
    seed=$SEED \
    run_name=$ROOT/$TAG \
    $OVERRIDES

END=$(date +%s)
ELAPSED=$(( END - START ))
echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events)" > $RUN_DIR/wall_time.txt
printf "%s done in %dh %02dm %02ds  (%.1f s/event incl. model load)\n\n" \
    $ROOT/$TAG \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
    $(echo "$ELAPSED / $N_EVENTS" | bc -l)

conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py --eval $RUN_DIR
conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py studies/results/$ROOT
